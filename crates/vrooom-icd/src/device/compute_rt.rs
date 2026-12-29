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

//! Fixed-size `ComputeArena`, `DevicePools`, `DeferredOperationState`,
//! `AccelerationStructureState`, and ray-tracing `AsCmdJob` execution.

use super::*;
use crate::state_ring::StateRing;

// ============================================================================
// Fixed-Size Zero-Alloc Compute Unit Array & Wave Execution Arena
// ============================================================================

#[repr(C, align(64))]
pub struct AlignedBytes<const N: usize>(pub [u8; N]);

impl<const N: usize> AlignedBytes<N> {
    pub fn new_zeroed_box() -> Box<Self> {
        let layout = std::alloc::Layout::new::<Self>();
        unsafe {
            let ptr = std::alloc::alloc_zeroed(layout) as *mut Self;
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr)
        }
    }
}

/// Dedicated Compute Unit (CU) exclusively owned by a single worker thread (or the CP
/// inline fallback slot), holding its own 64-byte-aligned 64 KiB LDS, coroutine spill slab,
/// and L1-resident cross-strip subgroup scratchpad.
pub struct ComputeUnit {
    pub lds: Box<AlignedBytes<CU_LDS_BYTES>>,
    pub spill: Box<AlignedBytes<CU_SPILL_BYTES>>,
    /// Double-buffered (ping-pong write/read) L1 scratchpads for cross-strip subgroup phases.
    pub sg_scratch: [Box<SubgroupScratch>; 2],
}

impl ComputeUnit {
    pub fn new() -> Self {
        Self {
            lds: AlignedBytes::<CU_LDS_BYTES>::new_zeroed_box(),
            spill: AlignedBytes::<CU_SPILL_BYTES>::new_zeroed_box(),
            sg_scratch: [
                SubgroupScratch::new_zeroed_box(),
                SubgroupScratch::new_zeroed_box(),
            ],
        }
    }
}

pub struct ComputeDispatchState {
    pub shader: Option<Arc<CompiledComputeShader>>,
    pub descriptors: DescriptorTable,
    pub populated_buf_masks: [u16; MAX_DESCRIPTOR_SETS],
    pub populated_img_masks: [u16; MAX_DESCRIPTOR_SETS],
    pub populated_samp_masks: [u16; MAX_DESCRIPTOR_SETS],
    pub ext_desc_refs: [Option<Arc<DescriptorSetExtStorage>>; MAX_DESCRIPTOR_SETS],
    pub ext_dyn_page0:
        [Option<Box<[DescriptorBufferBinding; DESC_PAGE_SIZE]>>; MAX_DESCRIPTOR_SETS],
    pub inline_ubo_refs: [Option<Arc<[u8; MAX_INLINE_UBO_SLAB_BYTES]>>; MAX_DESCRIPTOR_SETS],
    pub db_embedded_refs: [Option<Arc<[DescriptorSamplerBinding]>>; MAX_DESCRIPTOR_SETS],
    pub push_constants: [u8; MAX_PUSH_CONSTANT_BYTES],
    pub push_constants_size: u32,
    pub base_workgroups: [u32; 3],
    pub num_workgroups: [u32; 3],
    pub total_wgs: u64,
    pub wg_invocations: u32,
    pub wave_width: u32,
    pub next_wg: CachePadded<AtomicU64>,
    /// Number of in-flight CU/wave jobs referencing this state slot (`0` = safe to reuse).
    pub active_jobs: CachePadded<AtomicU32>,
}

impl ComputeDispatchState {
    /// Release retained descriptor `Arc`s and clear populated inline/extended/DB descriptor
    /// bindings at a quiescent CP point so idle-GPU `vkUpdateDescriptorSets` sees
    /// `Arc::strong_count == 1` and reused slots never carry dangling pointers.
    #[inline]
    pub fn clear_desc_refs(&mut self) {
        // Keep `ext_dyn_page0` POD scratch buffers warm across submits to avoid 4 KiB heap churn.
        clear_populated_traditional_descriptors(
            &mut self.descriptors,
            &mut self.populated_buf_masks,
            &mut self.populated_img_masks,
            &mut self.populated_samp_masks,
            &mut self.ext_desc_refs,
            &mut self.inline_ubo_refs,
        );
        clear_db_descriptors(&mut self.descriptors, &mut self.db_embedded_refs);
    }
}

impl Default for ComputeDispatchState {
    fn default() -> Self {
        Self {
            shader: None,
            descriptors: DescriptorTable::default(),
            populated_buf_masks: [0; MAX_DESCRIPTOR_SETS],
            populated_img_masks: [0; MAX_DESCRIPTOR_SETS],
            populated_samp_masks: [0; MAX_DESCRIPTOR_SETS],
            ext_desc_refs: core::array::from_fn(|_| None),
            ext_dyn_page0: core::array::from_fn(|_| None),
            inline_ubo_refs: core::array::from_fn(|_| None),
            db_embedded_refs: core::array::from_fn(|_| None),
            push_constants: [0u8; MAX_PUSH_CONSTANT_BYTES],
            push_constants_size: 0,
            base_workgroups: [0, 0, 0],
            num_workgroups: [1, 1, 1],
            total_wgs: 1,
            wg_invocations: 1,
            wave_width: 16,
            next_wg: CachePadded(AtomicU64::new(0)),
            active_jobs: CachePadded(AtomicU32::new(0)),
        }
    }
}

#[derive(Copy, Clone, Default)]
pub struct ComputeWaveJob {
    pub state_slot: u32,
    pub workgroup_id: [u32; 3],
    pub local_linear_base: u32,
    pub exec_mask: u64,
}

/// Pre-allocated fixed-size arena holding compute state snapshots, wave job slots, and
/// the fixed Compute Unit (CU) array (`num_workers + 1` CUs: one per worker + CP fallback).
/// Zero heap allocation during `vkCmdDispatch` execution across all worker threads.
pub struct ComputeArena {
    states: StateRing<ComputeDispatchState, STATE_RING_CAP>,
    pub(super) waves: Box<[UnsafeCell<ComputeWaveJob>; WAVE_RING_CAP]>,
    pub(super) free_wave_slots: BoundedRing<u32, WAVE_RING_CAP>,
    pub(super) cus: Box<[UnsafeCell<ComputeUnit>]>,
    pub(super) num_workers: usize,
}

unsafe impl Send for ComputeArena {}
unsafe impl Sync for ComputeArena {}

impl ComputeArena {
    pub fn new(num_workers: usize) -> Arc<Self> {
        let num_workers = num_workers.max(1);
        let mut waves_v: Vec<UnsafeCell<ComputeWaveJob>> = Vec::with_capacity(WAVE_RING_CAP);
        for _ in 0..WAVE_RING_CAP {
            waves_v.push(UnsafeCell::new(ComputeWaveJob::default()));
        }
        let waves_raw = Box::into_raw(waves_v.into_boxed_slice())
            as *mut [UnsafeCell<ComputeWaveJob>; WAVE_RING_CAP];

        let free_wave_slots = BoundedRing::new_boxed();
        for i in 0..WAVE_RING_CAP as u32 {
            let _ = free_wave_slots.try_push(i);
        }

        let mut cus_v = Vec::with_capacity(num_workers + 1);
        for _ in 0..=num_workers {
            cus_v.push(UnsafeCell::new(ComputeUnit::new()));
        }

        Arc::new(Self {
            states: StateRing::new(),
            waves: unsafe { Box::from_raw(waves_raw) },
            free_wave_slots,
            cus: cus_v.into_boxed_slice(),
            num_workers,
        })
    }

    #[inline]
    pub fn num_workers(&self) -> usize {
        self.num_workers
    }

    /// Returns `true` if `slot` has been initialized and still has active compute jobs.
    ///
    /// # Safety
    /// Must only be called from the CP thread (the sole thread mutating `StateRing`).
    #[inline]
    pub unsafe fn slot_in_flight(&self, slot: usize) -> bool {
        if !self.states.is_initialized(slot) {
            return false;
        }
        self.states.read(slot).active_jobs.load(Ordering::Acquire) != 0
    }

    /// Shared atomic access to a slot's in-flight job counter (safe while workers hold
    /// `&ComputeDispatchState`).
    ///
    /// # Safety
    /// `slot < STATE_RING_CAP` and `slot` must already have been initialized via `state_mut(slot)`.
    #[inline]
    pub unsafe fn slot_active_jobs(&self, slot: usize) -> &AtomicU32 {
        &self.states.read(slot).active_jobs
    }

    /// Dedicated CU index reserved exclusively for CP thread inline backpressure execution.
    #[inline]
    pub fn cp_cu_id(&self) -> usize {
        self.num_workers
    }

    /// Borrow state slot mutably for zero-stack-copy in-place population.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn state_mut(&self, slot: usize) -> &mut ComputeDispatchState {
        self.states.prepare(slot)
    }

    /// Release retained descriptor references across `0..count` at a quiescent CP point.
    ///
    /// # Safety
    /// Caller must be the CP thread with zero in-flight compute jobs reading `0..count`.
    #[inline]
    pub unsafe fn clear_desc_refs_prefix(&self, count: usize) {
        self.states.clear_prefix(count, |st| st.clear_desc_refs());
    }

    /// Acquire a free wave slot, populate it, and return its index.
    pub fn alloc_wave(&self, job: ComputeWaveJob) -> Option<u32> {
        let slot = self.free_wave_slots.try_pop()?;
        unsafe {
            *self.waves[slot as usize].get() = job;
        }
        Some(slot)
    }

    /// Dispatch a `BackendShader` job payload (either CU workgroup-pull or Tier 0 wave slot).
    #[inline]
    pub fn execute_backend_job(&self, cu_id: usize, payload_index: u32) {
        if (payload_index & CU_WORKGROUP_JOB_TAG) != 0 {
            let state_slot = (payload_index & !CU_WORKGROUP_JOB_TAG) as usize;
            self.execute_cu_workgroups(cu_id, state_slot);
        } else {
            self.execute_wave_slot(cu_id, payload_index);
        }
    }

    /// Execute workgroups on `cu_id` by atomically pulling `next_wg` until `total_wgs`.
    /// Runs an entire workgroup on one CU so 64 KiB LDS stays hot in L1/L2 cache with zero
    /// cross-core coherence traffic and full cooperative `OpControlBarrier` phase-stepping.
    pub fn execute_cu_workgroups(&self, cu_id: usize, state_slot: usize) {
        let cu = unsafe { &mut *self.cus[cu_id.min(self.cus.len() - 1)].get() };
        let state = unsafe { self.states.read(state_slot) };
        struct SlotJobGuard<'a>(&'a AtomicU32);
        impl Drop for SlotJobGuard<'_> {
            #[inline]
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        let _slot_guard = SlotJobGuard(&state.active_jobs);
        let Some(ref shader) = state.shader else {
            return;
        };

        let total_wgs = state.total_wgs;
        let wg_inv = state.wg_invocations;
        // Clamp wave_width to the workgroup's rounded-up strip count so small workgroups
        // (e.g. 32-thread GEMV) do not loop over dead strips on every barrier phase.
        let wave_width = wg_inv
            .div_ceil(4)
            .saturating_mul(4)
            .clamp(4, state.wave_width.max(4));
        let gx = state.num_workgroups[0].max(1) as u64;
        let gy = state.num_workgroups[1].max(1) as u64;
        let gxy = gx * gy;

        let lds_bytes = (shader.workgroup_mem_bytes as usize).min(CU_LDS_BYTES);
        let spill_stride = shader.spill_frame_bytes as u32;
        let needs_coro = shader.needs_coroutine();
        let sg_size = shader.subgroup_size.clamp(4, 64);
        let needed_strips = if shader.has_control_barrier {
            wg_inv.div_ceil(4) as usize
        } else if shader.has_cross_strip_subgroup_ops {
            sg_size.div_ceil(4) as usize
        } else {
            0
        };
        let needed_spill = needed_strips.saturating_mul(spill_stride as usize);

        // Zero-alloc for all shaders fitting within the pre-allocated 2 MiB CU spill slab;
        // fallback heap buffer shares `vrooom_jit::MAX_CU_OVERFLOW_SPILL` (8 MiB per CU)
        // enforced at pipeline compile time so valid compiled shaders are never silently dropped.
        let mut overflow_spill: Vec<u8> = if needs_coro && needed_spill > CU_SPILL_BYTES {
            if needed_spill > vrooom_jit::MAX_CU_OVERFLOW_SPILL {
                return;
            }
            let mut v = Vec::new();
            if v.try_reserve_exact(needed_spill).is_err() {
                return;
            }
            v.resize(needed_spill, 0);
            v
        } else {
            Vec::new()
        };
        let spill_base_ptr = if !overflow_spill.is_empty() {
            overflow_spill.as_mut_ptr()
        } else {
            cu.spill.0.as_mut_ptr()
        };

        // Guided self-scheduling: pull large contiguous chunks (up to 32 WGs) early in a
        // dispatch for L1/L2 locality and low atomic traffic, then smoothly taper down to 1 WG
        // near the tail so all 32 cores finish barriers within ~1 WG instead of leaving 31 cores
        // waiting on a 10+ WG straggler chunk.
        let num_workers = self.cus.len().max(1) as u64;
        let prof_t0 = if crate::stats::profile_enabled() {
            Some(Instant::now())
        } else {
            None
        };

        loop {
            let approx_cur = state.next_wg.load(Ordering::Relaxed);
            if approx_cur >= total_wgs {
                break;
            }
            let rem = total_wgs - approx_cur;
            let wg_chunk = (rem / (num_workers * 4)).clamp(1, 128);
            let wg_start = state.next_wg.fetch_add(wg_chunk, Ordering::AcqRel);
            if wg_start >= total_wgs {
                break;
            }
            let wg_end = (wg_start + wg_chunk).min(total_wgs);
            for wg_idx in wg_start..wg_end {
                let wz = state.base_workgroups[2].wrapping_add((wg_idx / gxy) as u32);
                let rem = wg_idx % gxy;
                let wy = state.base_workgroups[1].wrapping_add((rem / gx) as u32);
                let wx = state.base_workgroups[0].wrapping_add((rem % gx) as u32);

                if lds_bytes > 0 {
                    cu.lds.0[..lds_bytes].fill(0);
                }
                #[cfg(feature = "hardened")]
                if needs_coro && needed_spill > 0 {
                    unsafe {
                        core::ptr::write_bytes(spill_base_ptr, 0, needed_spill);
                    }
                }

                if !needs_coro {
                    // Tier 1: Barrier- and cross-strip-subgroup-free workgroup — run all waves
                    // straight through on this CU with zero coroutine overhead.
                    let mut base = 0u32;
                    while base < wg_inv {
                        let lanes = (wg_inv - base).min(wave_width);
                        let exec_mask = if lanes == 64 {
                            u64::MAX
                        } else {
                            (1u64 << lanes) - 1
                        };
                        let mut ctx = ComputeWaveContext {
                            wave_width,
                            local_linear_base: base,
                            exec_mask,
                            workgroup_id: [wx, wy, wz],
                            _pad0: 0,
                            num_workgroups: state.num_workgroups,
                            _pad1: 0,
                            local_size: shader.local_size,
                            _pad2: 0,
                            descriptors: &state.descriptors as *const DescriptorTable,
                            push_constants: state.push_constants.as_ptr(),
                            push_constants_size: state.push_constants_size,
                            resume_phase: 0,
                            workgroup_mem: cu.lds.0.as_mut_ptr(),
                            workgroup_mem_size: CU_LDS_BYTES as u32,
                            spill_stride: 0,
                            spill_ptr: core::ptr::null_mut(),
                            sg_scratch_write: core::ptr::null_mut(),
                            sg_scratch_read: core::ptr::null(),
                        };
                        unsafe {
                            (shader.entry_fn)(&mut ctx);
                        }
                        base = base.saturating_add(wave_width);
                    }
                } else if !shader.has_cross_strip_subgroup_ops {
                    // Tier 2a: Workgroup-barrier coroutine only (subgroup_size == 4 or no
                    // cross-strip subgroup ops) — step all waves uniformly per workgroup phase.
                    let mut phase = 0u32;
                    #[cfg(feature = "hardened")]
                    let mut phase_iters = 0u32;
                    loop {
                        #[cfg(feature = "hardened")]
                        {
                            phase_iters += 1;
                            if phase_iters > 1_000_000 {
                                break;
                            }
                        }
                        let mut next_phase = 0u32;
                        let mut base = 0u32;
                        while base < wg_inv {
                            let lanes = (wg_inv - base).min(wave_width);
                            let exec_mask = if lanes == 64 {
                                u64::MAX
                            } else {
                                (1u64 << lanes) - 1
                            };
                            let strip_base = (base / 4) as usize;
                            let wave_spill_ptr = if spill_stride > 0 {
                                unsafe { spill_base_ptr.add(strip_base * (spill_stride as usize)) }
                            } else {
                                core::ptr::null_mut()
                            };
                            let mut ctx = ComputeWaveContext {
                                wave_width,
                                local_linear_base: base,
                                exec_mask,
                                workgroup_id: [wx, wy, wz],
                                _pad0: 0,
                                num_workgroups: state.num_workgroups,
                                _pad1: 0,
                                local_size: shader.local_size,
                                _pad2: 0,
                                descriptors: &state.descriptors as *const DescriptorTable,
                                push_constants: state.push_constants.as_ptr(),
                                push_constants_size: state.push_constants_size,
                                resume_phase: phase,
                                workgroup_mem: cu.lds.0.as_mut_ptr(),
                                workgroup_mem_size: CU_LDS_BYTES as u32,
                                spill_stride,
                                spill_ptr: wave_spill_ptr,
                                sg_scratch_write: core::ptr::null_mut(),
                                sg_scratch_read: core::ptr::null(),
                            };
                            let yielded = unsafe { (shader.entry_fn)(&mut ctx) };
                            if yielded != 0 {
                                next_phase = yielded;
                            }
                            base = base.saturating_add(wave_width);
                        }
                        if next_phase == 0 {
                            break;
                        }
                        phase = next_phase;
                    }
                } else {
                    // Tier 2b: Per-subgroup cooperative stepper (`subgroup_size ∈ {8,16,32,64}`).
                    // Each subgroup steps its `K = sg_size / 4` strips in lockstep through any
                    // number of L1-resident `SG_PHASE_BIT` yields until it either finishes (`0`)
                    // or pauses at a workgroup-wide `OpControlBarrier` (bit 30 == 0).
                    let num_sgs = wg_inv.div_ceil(sg_size) as usize;
                    let mut sg_phases = [0u32; 256];
                    let mut sg_done = [false; 256];
                    let sg_ptrs = [
                        cu.sg_scratch[0].as_mut() as *mut SubgroupScratch,
                        cu.sg_scratch[1].as_mut() as *mut SubgroupScratch,
                    ];
                    #[cfg(feature = "hardened")]
                    let mut total_phase_iters = 0u32;
                    #[allow(unused_labels)]
                    'wg_loop: loop {
                        let mut any_wg_barrier = 0u32;
                        for sg in 0..num_sgs.min(256) {
                            if sg_done[sg] {
                                continue;
                            }
                            let sg_base = (sg as u32) * sg_size;
                            let sg_lanes = (wg_inv - sg_base).min(sg_size);
                            let sg_wave_w = (sg_lanes + 3) & !3;
                            let exec_mask = if sg_lanes == 64 {
                                u64::MAX
                            } else {
                                (1u64 << sg_lanes) - 1
                            };
                            // Clear subgroup scratch metadata before every subgroup so divergent
                            // early exits from a previous subgroup can never leak stale masks.
                            for buf in &mut cu.sg_scratch {
                                #[cfg(feature = "hardened")]
                                {
                                    unsafe {
                                        core::ptr::write_bytes(
                                            buf.as_mut() as *mut SubgroupScratch,
                                            0,
                                            1,
                                        );
                                    }
                                }
                                #[cfg(not(feature = "hardened"))]
                                {
                                    buf.strip_active = [0u64; 16];
                                    buf.strip_pred = [0u64; 16];
                                }
                            }
                            let wave_spill_ptr = if spill_stride > 0 {
                                if shader.has_control_barrier {
                                    unsafe {
                                        spill_base_ptr
                                            .add(((sg_base / 4) as usize) * (spill_stride as usize))
                                    }
                                } else {
                                    // No workgroup barrier: every subgroup reuses offset 0 in L1!
                                    spill_base_ptr
                                }
                            } else {
                                core::ptr::null_mut()
                            };
                            let mut sg_buf = 0usize;
                            loop {
                                #[cfg(feature = "hardened")]
                                {
                                    total_phase_iters += 1;
                                    if total_phase_iters > 4_000_000 {
                                        break 'wg_loop;
                                    }
                                }
                                let mut ctx = ComputeWaveContext {
                                    wave_width: sg_wave_w,
                                    local_linear_base: sg_base,
                                    exec_mask,
                                    workgroup_id: [wx, wy, wz],
                                    _pad0: 0,
                                    num_workgroups: state.num_workgroups,
                                    _pad1: 0,
                                    local_size: shader.local_size,
                                    _pad2: 0,
                                    descriptors: &state.descriptors as *const DescriptorTable,
                                    push_constants: state.push_constants.as_ptr(),
                                    push_constants_size: state.push_constants_size,
                                    resume_phase: sg_phases[sg],
                                    workgroup_mem: cu.lds.0.as_mut_ptr(),
                                    workgroup_mem_size: CU_LDS_BYTES as u32,
                                    spill_stride,
                                    spill_ptr: wave_spill_ptr,
                                    sg_scratch_write: sg_ptrs[sg_buf],
                                    sg_scratch_read: sg_ptrs[sg_buf ^ 1] as *const SubgroupScratch,
                                };
                                let yielded = unsafe { (shader.entry_fn)(&mut ctx) };
                                sg_phases[sg] = yielded;
                                if (yielded & SG_PHASE_BIT) != 0 {
                                    sg_buf ^= 1;
                                    continue;
                                }
                                if yielded == 0 {
                                    sg_done[sg] = true;
                                } else {
                                    any_wg_barrier = yielded;
                                }
                                break;
                            }
                        }
                        if any_wg_barrier == 0 {
                            break;
                        }
                    }
                }
            }
        }
        if let Some(t0) = prof_t0 {
            crate::stats::record_compute_worker_ns(
                shader.entry_fn as usize,
                t0.elapsed().as_nanos() as u64,
            );
        }
    }

    /// Execute a single Tier 0 `ComputeWaveJob` stored at `slot` and immediately recycle `slot`.
    pub fn execute_wave_slot(&self, cu_id: usize, slot: u32) {
        let job = unsafe { *self.waves[slot as usize].get() };
        // Recycle the wave slot immediately before running the shader!
        let _ = self.free_wave_slots.try_push(slot);

        let cu = unsafe { &mut *self.cus[cu_id.min(self.cus.len() - 1)].get() };
        let state = unsafe { self.states.read(job.state_slot as usize) };
        struct SlotJobGuard<'a>(&'a AtomicU32);
        impl Drop for SlotJobGuard<'_> {
            #[inline]
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        let _slot_guard = SlotJobGuard(&state.active_jobs);
        let Some(ref shader) = state.shader else {
            return;
        };

        let mut ctx = ComputeWaveContext {
            wave_width: state.wave_width,
            local_linear_base: job.local_linear_base,
            exec_mask: job.exec_mask,
            workgroup_id: job.workgroup_id,
            _pad0: 0,
            num_workgroups: state.num_workgroups,
            _pad1: 0,
            local_size: shader.local_size,
            _pad2: 0,
            descriptors: &state.descriptors as *const DescriptorTable,
            push_constants: state.push_constants.as_ptr(),
            push_constants_size: state.push_constants_size,
            resume_phase: 0,
            workgroup_mem: cu.lds.0.as_mut_ptr(),
            workgroup_mem_size: CU_LDS_BYTES as u32,
            spill_stride: 0,
            spill_ptr: core::ptr::null_mut(),
            sg_scratch_write: core::ptr::null_mut(),
            sg_scratch_read: core::ptr::null(),
        };
        unsafe {
            (shader.entry_fn)(&mut ctx);
        }
    }
}

// ============================================================================
// Device Pools Container (shared between Vulkan API and CP thread)
// ============================================================================

pub struct DevicePools {
    pub command_pools: Mutex<SlotPool<CommandPoolState, MAX_COMMAND_POOLS>>,
    pub fences: Mutex<SlotPool<Arc<FenceState>, MAX_FENCES>>,
    pub semaphores: Mutex<SlotPool<Arc<SemaphoreState>, MAX_SEMAPHORES>>,
    pub swapchains: Mutex<SlotPool<Arc<SwapchainState>, MAX_SWAPCHAINS>>,
    pub memories: Mutex<SlotPool<DeviceMemoryState, MAX_MEMORIES>>,
    pub buffers: ConcurrentSlab<BufferState, 8, 512>,
    pub buffer_views: ConcurrentSlab<BufferViewState, 8, 512>,
    pub images: ConcurrentSlab<ImageState, 8, 512>,
    pub image_views: ConcurrentSlab<ImageViewState, 8, 512>,
    pub render_passes: Mutex<SlotPool<Arc<RenderPassState>, MAX_RENDER_PASSES>>,
    pub framebuffers: Mutex<SlotPool<Arc<FramebufferState>, MAX_FRAMEBUFFERS>>,
    pub shader_modules: Mutex<SlotPool<ShaderModuleState, MAX_SHADER_MODULES>>,
    pub desc_set_layouts: Mutex<SlotPool<DescriptorSetLayoutState, MAX_DESC_SET_LAYOUTS>>,
    pub pipeline_layouts: Mutex<SlotPool<PipelineLayoutState, MAX_PIPELINE_LAYOUTS>>,
    pub desc_pools: Mutex<SlotPool<DescriptorPoolState, MAX_DESC_POOLS>>,
    pub desc_sets: ConcurrentSlab<DescriptorSetSlot, 6, 2048>,
    pub next_dsl_id: AtomicU64,
    pub desc_update_templates: ConcurrentSlab<DescriptorUpdateTemplateState, 6, 64>,
    pub samplers: ConcurrentSlab<SamplerState, 8, 512>,
    pub pipelines: Mutex<SlotPool<PipelineState, MAX_PIPELINES>>,
    pub pipeline_caches: Mutex<SlotPool<Arc<PipelineCacheState>, MAX_PIPELINE_CACHES>>,
    pub ycbcr_conversions: Mutex<SlotPool<SamplerYcbcrConversionState, MAX_YCBCR_CONVERSIONS>>,
    pub pipeline_binaries: Mutex<SlotPool<PipelineBinaryState, MAX_PIPELINE_BINARIES>>,
    pub pipeline_binary_cache: Mutex<HashMap<[u8; 32], Vec<u8>>>,
    pub next_memory_object_id: AtomicU64,
    pub query_pools: Mutex<SlotPool<Arc<QueryPoolState>, MAX_QUERY_POOLS>>,
    pub events: Mutex<SlotPool<Arc<EventState>, MAX_EVENTS>>,
    pub private_data_slots: Mutex<SlotPool<PrivateDataSlotState, MAX_PRIVATE_DATA_SLOTS>>,
    pub deferred_ops: Mutex<SlotPool<Arc<DeferredOperationState>, MAX_DEFERRED_OPS>>,
    pub accel_structs: Mutex<SlotPool<AccelerationStructureState, MAX_ACCEL_STRUCTS>>,
    /// Live `(buf_raw_handle, bound_ptr, bound_size)` entries for buffers created with
    /// `VK_BUFFER_USAGE_{RESOURCE,SAMPLER}_DESCRIPTOR_BUFFER_BIT_EXT`, queried once per
    /// `vkCmdBindDescriptorBuffersEXT` to resolve exact bounds without per-draw locks.
    pub desc_buffer_ranges: Mutex<Vec<(u64, u64, u64)>>,
    /// Bounded `VK_EXT_debug_utils` object names (`(object_type, handle) -> name`, max 4096 entries).
    pub object_names: Mutex<HashMap<(u32, u64), String>>,
    /// Fast flag so `vkDestroy*` paths skip locking `object_names` when no names were ever set.
    pub has_object_names: AtomicBool,
    /// Monotonic epoch bumped whenever a buffer's backing memory is bound or a buffer is destroyed
    /// (invalidates the CP thread's cached resolved VB/IB pointers without taking `buffers` lock).
    pub buffer_epoch: AtomicU64,
    /// Monotonic epoch bumped whenever descriptor sets, images, views, samplers, buffers, or TLAS
    /// are mutated or destroyed (invalidates CP cached `GraphicsDrawState` slots lock-free).
    pub descriptor_epoch: AtomicU64,
    /// Monotonic epoch bumped ONLY while holding `desc_sets` mutex (using a plain Relaxed load +
    /// Release store instead of a `lock xadd` RMW on every `vkUpdateDescriptorSets`).
    pub desc_sets_write_epoch: AtomicU64,
    /// Monotonic epoch bumped whenever a pipeline is destroyed (invalidates CP bound handle cache).
    pub pipeline_epoch: AtomicU64,
    /// Under `--features hardened`, host threads performing lock-free `ConcurrentSlab` reads
    /// (`vkUpdateDescriptorSets`, `vkUpdateDescriptorSetWithTemplate`,
    /// `vkCmdPushDescriptorSetWithTemplate`) hold a shared `.read()` guard while two-phase
    /// slab reclamation and `scrub_freed_memory_range` / `bind_buffer_memory` acquire an
    /// exclusive `.write()` guard to guarantee no host reader holds a `&T` across drop/mutation.
    ///
    /// Lock order (strictly acyclic):
    /// `hardened_host_read_lock` -> `{memories, desc_pools, desc_sets, buffers, desc_buffer_ranges,
    /// image_views, buffer_views, samplers, desc_update_templates}` -> `slot.inner` -> `{images,
    /// pipeline_layouts, accel_structs}`.
    #[cfg(feature = "hardened")]
    pub hardened_host_read_lock: std::sync::RwLock<()>,
}

impl DevicePools {
    /// Drain all active host-thread lock-free slab readers before finishing a detached slab
    /// retirement (`finish_detached_remove` / `finish_detached_recycle`).
    #[cfg(feature = "hardened")]
    #[inline]
    pub fn drain_hardened_host_readers(&self) {
        let _w = self.hardened_host_read_lock.write().unpoisoned();
    }

    /// Bump `desc_sets_write_epoch` without a locked RMW instruction; caller MUST hold `desc_sets`.
    #[inline(always)]
    pub fn bump_desc_sets_epoch_locked(&self) {
        let next = self
            .desc_sets_write_epoch
            .load(Ordering::Relaxed)
            .wrapping_add(1);
        self.desc_sets_write_epoch.store(next, Ordering::Release);
    }

    /// Remove a `VK_EXT_debug_utils` object name when the underlying handle is destroyed.
    #[inline]
    pub fn remove_object_name(&self, obj_type: sys::VkObjectType, handle: u64) {
        if handle != 0 && self.has_object_names.load(Ordering::Relaxed) {
            self.object_names
                .lock()
                .unpoisoned()
                .remove(&(obj_type as u32, handle));
        }
    }

    /// Combined descriptor epoch read lock-free by the CP thread.
    #[inline(always)]
    pub fn combined_descriptor_epoch(&self) -> u64 {
        self.descriptor_epoch
            .load(Ordering::Acquire)
            .wrapping_add(self.desc_sets_write_epoch.load(Ordering::Acquire))
    }
}

/// State for `VK_KHR_deferred_host_operations`.
pub struct DeferredOperationState {
    pub result: AtomicI32,
}

impl DeferredOperationState {
    pub fn new() -> Self {
        Self {
            result: AtomicI32::new(sys::VK_SUCCESS),
        }
    }
}

/// State for `VK_KHR_acceleration_structure` (`VkAccelerationStructureKHR`).
#[derive(Copy, Clone, Debug)]
pub struct AccelerationStructureState {
    pub ptr: *mut u8,
    pub size: u64,
    #[allow(dead_code)]
    pub as_type: u32,
    pub buffer: GenHandle,
    pub offset: u64,
}

unsafe impl Send for AccelerationStructureState {}
unsafe impl Sync for AccelerationStructureState {}

/// Resolve `(ptr, size)` for an acceleration structure using an already-locked `buffers` pool,
/// supporting late-bound `VkBuffer`s (`vkCreateAccelerationStructureKHR` before `vkBindBufferMemory`).
#[inline]
pub fn resolve_as_ptr_size_with_bufs(
    a: &AccelerationStructureState,
    bufs: &ConcurrentSlabGuard<'_, BufferState, 8, 512>,
) -> (*mut u8, u64) {
    if !a.ptr.is_null() {
        return (a.ptr, a.size);
    }
    if a.buffer.matches_kind(HandleKind::Buffer) {
        if let Some(buf) = bufs.get(a.buffer.slot(), a.buffer.generation()) {
            if !buf.bound_ptr.is_null() && a.offset <= buf.bound_size {
                let ptr = unsafe { buf.bound_ptr.add(a.offset as usize) };
                let avail = buf.bound_size - a.offset;
                return (ptr, a.size.min(avail));
            }
        }
    }
    (core::ptr::null_mut(), 0)
}

/// Lock-free resolution of `(ptr, size)` for an acceleration structure using `ConcurrentSlab`.
///
/// # Safety
/// Under `--features hardened`, callers MUST hold `pools.hardened_host_read_lock.read()` (which
/// prevents concurrent `buffers` slab reclamation, `scrub_freed_memory_range`, and
/// `bind_buffer_memory`). Callers on the CP thread should copy `AccelerationStructureState` out
/// of `pools.accel_structs`, drop that lock, and call `resolve_as_ptr_size` instead so lock order
/// (`buffers` -> `accel_structs`) is never inverted.
#[inline]
pub unsafe fn resolve_as_ptr_size_lockfree(
    pools: &DevicePools,
    a: &AccelerationStructureState,
) -> (*mut u8, u64) {
    if !a.ptr.is_null() {
        return (a.ptr, a.size);
    }
    if a.buffer.matches_kind(HandleKind::Buffer) {
        if let Some(buf) = pools
            .buffers
            .get_ref_lockfree(a.buffer.slot(), a.buffer.generation())
        {
            if !buf.bound_ptr.is_null() && a.offset <= buf.bound_size {
                let ptr = buf.bound_ptr.add(a.offset as usize);
                let avail = buf.bound_size - a.offset;
                return (ptr, a.size.min(avail));
            }
        }
    }
    (core::ptr::null_mut(), 0)
}

/// Resolve `(ptr, size)` for an acceleration structure (only locks `pools.buffers` if unbound at creation).
#[inline]
pub fn resolve_as_ptr_size(pools: &DevicePools, a: &AccelerationStructureState) -> (*mut u8, u64) {
    if !a.ptr.is_null() {
        return (a.ptr, a.size);
    }
    let bufs = pools.buffers.lock().unpoisoned();
    resolve_as_ptr_size_with_bufs(a, &bufs)
}

/// One recorded BLAS or TLAS build entry inside `AsCmdJob::Build`.
#[derive(Clone, Debug)]
pub struct AsBuildEntry {
    pub dst_as: GenHandle,
    pub is_tlas: bool,
    pub is_host: bool,
    pub build_flags: u32,
    pub blas_geoms: Vec<vrooom_jit::rt::BlasGeomInput>,
    pub tlas_geoms: Vec<vrooom_jit::rt::TlasGeomInput>,
    /// Optional `(indirect_device_address, indirect_stride)` for indirect builds.
    pub indirect: Option<(u64, u32)>,
}

/// Command-buffer-owned heap payload for recorded `VK_KHR_acceleration_structure` commands.
#[derive(Clone, Debug)]
pub enum AsCmdJob {
    Build {
        entries: Vec<AsBuildEntry>,
    },
    Copy {
        src: GenHandle,
        dst: GenHandle,
        #[allow(dead_code)]
        mode: u32,
    },
    CopyToMemory {
        src: GenHandle,
        dst_addr: u64,
        is_host: bool,
    },
    CopyFromMemory {
        src_addr: u64,
        dst: GenHandle,
        is_host: bool,
    },
    WriteProperties {
        accel_structs: Vec<GenHandle>,
        query_type: sys::VkQueryType,
        query_pool: GenHandle,
        first_query: u32,
    },
}

/// Execute an `AsCmdJob` synchronously (used both by the CP thread and by host AS commands).
pub fn execute_as_cmd_job(pools: &DevicePools, job: &AsCmdJob) {
    match job {
        AsCmdJob::Build { entries } => {
            for entry in entries {
                let dst_opt = {
                    let guard = pools.accel_structs.lock().unpoisoned();
                    guard
                        .get(entry.dst_as.slot(), entry.dst_as.generation())
                        .copied()
                };
                let Some(dst) = dst_opt else {
                    continue;
                };
                let (dst_ptr, dst_size) = resolve_as_ptr_size(pools, &dst);
                if dst_ptr.is_null() {
                    continue;
                }
                if dst.ptr.is_null() {
                    let mut guard = pools.accel_structs.lock().unpoisoned();
                    if let Some(a) = guard.get_mut(entry.dst_as.slot(), entry.dst_as.generation()) {
                        a.ptr = dst_ptr;
                        a.size = dst_size;
                    }
                }
                vrooom_jit::register_as_range(dst_ptr as u64, dst_size);
                if entry.is_tlas {
                    let mut tgeoms = entry.tlas_geoms.clone();
                    if let Some((ind_addr, ind_stride)) = entry.indirect {
                        if ind_addr != 0 {
                            let range_sz = core::mem::size_of::<
                                sys::VkAccelerationStructureBuildRangeInfoKHR,
                            >() as u64;
                            for (gi, g) in tgeoms.iter_mut().enumerate() {
                                let Some(r_addr) = (gi as u64)
                                    .checked_mul(ind_stride as u64)
                                    .and_then(|off| ind_addr.checked_add(off))
                                else {
                                    g.primitive_count = 0;
                                    continue;
                                };
                                if !entry.is_host
                                    && !vrooom_jit::validate_device_addr_range(r_addr, range_sz)
                                {
                                    g.primitive_count = 0;
                                    continue;
                                }
                                let r = unsafe {
                                    core::ptr::read_unaligned(
                                        r_addr
                                            as *const sys::VkAccelerationStructureBuildRangeInfoKHR,
                                    )
                                };
                                g.primitive_count = r.primitiveCount;
                                g.primitive_offset = r.primitiveOffset;
                            }
                        }
                    }
                    let mut resolved_host_insts: Vec<Vec<vrooom_jit::rt::VkAsInstanceRaw>> =
                        Vec::new();
                    if entry.is_host {
                        // Vulkan §38.2.3: For host TLAS builds (`vkBuildAccelerationStructuresKHR`),
                        // `VkAccelerationStructureInstanceKHR::accelerationStructureReference` is a
                        // `VkAccelerationStructureKHR` handle, NOT a `VkDeviceAddress`!
                        let bufs = pools.buffers.lock().unpoisoned();
                        let as_guard = pools.accel_structs.lock().unpoisoned();
                        resolved_host_insts.reserve(tgeoms.len());
                        const MAX_HOST_TLAS_INSTS: u32 = 1 << 24;
                        for g in &mut tgeoms {
                            let prim_count = g.primitive_count.min(MAX_HOST_TLAS_INSTS) as usize;
                            let mut resolved = Vec::new();
                            if prim_count > 0
                                && g.data != 0
                                && resolved.try_reserve_exact(prim_count).is_ok()
                            {
                                let base = unsafe {
                                    (g.data as *const u8).add(g.primitive_offset as usize)
                                };
                                for idx in 0..prim_count {
                                    let mut raw = unsafe {
                                        if g.array_of_pointers {
                                            let pp = core::ptr::read_unaligned(base.add(idx * 8)
                                                as *const *const vrooom_jit::rt::VkAsInstanceRaw);
                                            if pp.is_null() {
                                                vrooom_jit::rt::VkAsInstanceRaw::default()
                                            } else {
                                                core::ptr::read_unaligned(pp)
                                            }
                                        } else {
                                            core::ptr::read_unaligned(
                                                (base as *const vrooom_jit::rt::VkAsInstanceRaw)
                                                    .add(idx),
                                            )
                                        }
                                    };
                                    if raw.acceleration_structure_reference != 0 {
                                        let bh = GenHandle::from_raw_handle(
                                            raw.acceleration_structure_reference
                                                as sys::VkAccelerationStructureKHR,
                                        );
                                        raw.acceleration_structure_reference = as_guard
                                            .get(bh.slot(), bh.generation())
                                            .map(|a| {
                                                resolve_as_ptr_size_with_bufs(a, &bufs).0 as u64
                                            })
                                            .unwrap_or(0);
                                    }
                                    resolved.push(raw);
                                }
                            }
                            g.primitive_count = resolved.len() as u32;
                            g.data = if resolved.is_empty() {
                                0
                            } else {
                                resolved.as_ptr() as u64
                            };
                            g.array_of_pointers = false;
                            g.primitive_offset = 0;
                            resolved_host_insts.push(resolved);
                        }
                    }
                    unsafe {
                        vrooom_jit::rt::build_tlas_ext(
                            dst_ptr,
                            dst_size,
                            entry.build_flags,
                            &tgeoms,
                            entry.is_host,
                        );
                        vrooom_jit::rt::finalize_as_aabb_flag(dst_ptr, dst_size);
                    }
                    drop(resolved_host_insts);
                } else {
                    let mut bgeoms = entry.blas_geoms.clone();
                    if let Some((ind_addr, ind_stride)) = entry.indirect {
                        if ind_addr != 0 {
                            let range_sz = core::mem::size_of::<
                                sys::VkAccelerationStructureBuildRangeInfoKHR,
                            >() as u64;
                            for (gi, g) in bgeoms.iter_mut().enumerate() {
                                let Some(r_addr) = (gi as u64)
                                    .checked_mul(ind_stride as u64)
                                    .and_then(|off| ind_addr.checked_add(off))
                                else {
                                    match g {
                                        vrooom_jit::rt::BlasGeomInput::Triangles {
                                            primitive_count,
                                            ..
                                        }
                                        | vrooom_jit::rt::BlasGeomInput::Aabbs {
                                            primitive_count,
                                            ..
                                        } => *primitive_count = 0,
                                    }
                                    continue;
                                };
                                if !entry.is_host
                                    && !vrooom_jit::validate_device_addr_range(r_addr, range_sz)
                                {
                                    match g {
                                        vrooom_jit::rt::BlasGeomInput::Triangles {
                                            primitive_count,
                                            ..
                                        }
                                        | vrooom_jit::rt::BlasGeomInput::Aabbs {
                                            primitive_count,
                                            ..
                                        } => *primitive_count = 0,
                                    }
                                    continue;
                                }
                                let r = unsafe {
                                    core::ptr::read_unaligned(
                                        r_addr
                                            as *const sys::VkAccelerationStructureBuildRangeInfoKHR,
                                    )
                                };
                                match g {
                                    vrooom_jit::rt::BlasGeomInput::Triangles {
                                        primitive_count,
                                        primitive_offset,
                                        first_vertex,
                                        transform_offset,
                                        ..
                                    } => {
                                        *primitive_count = r.primitiveCount;
                                        *primitive_offset = r.primitiveOffset;
                                        *first_vertex = r.firstVertex;
                                        *transform_offset = r.transformOffset;
                                    }
                                    vrooom_jit::rt::BlasGeomInput::Aabbs {
                                        primitive_count,
                                        primitive_offset,
                                        ..
                                    } => {
                                        *primitive_count = r.primitiveCount;
                                        *primitive_offset = r.primitiveOffset;
                                    }
                                }
                            }
                        }
                    }
                    unsafe {
                        vrooom_jit::rt::build_blas_ext(
                            dst_ptr,
                            dst_size,
                            entry.build_flags,
                            &bgeoms,
                            entry.is_host,
                        );
                        vrooom_jit::rt::finalize_as_aabb_flag(dst_ptr, dst_size);
                    }
                }
            }
        }
        AsCmdJob::Copy { src, dst, mode: _ } => {
            let (src_opt, dst_opt) = {
                let guard = pools.accel_structs.lock().unpoisoned();
                (
                    guard.get(src.slot(), src.generation()).copied(),
                    guard.get(dst.slot(), dst.generation()).copied(),
                )
            };
            if let (Some(s), Some(d)) = (src_opt, dst_opt) {
                let (s_ptr, s_size) = resolve_as_ptr_size(pools, &s);
                let (d_ptr, d_size) = resolve_as_ptr_size(pools, &d);
                if !d_ptr.is_null() {
                    if d.ptr.is_null() {
                        let mut guard = pools.accel_structs.lock().unpoisoned();
                        if let Some(a) = guard.get_mut(dst.slot(), dst.generation()) {
                            a.ptr = d_ptr;
                            a.size = d_size;
                        }
                    }
                    vrooom_jit::register_as_range(d_ptr as u64, d_size);
                }
                unsafe {
                    vrooom_jit::rt::copy_as_bounded(s_ptr, s_size, d_ptr, d_size);
                }
            }
        }
        AsCmdJob::CopyToMemory {
            src,
            dst_addr,
            is_host,
        } => {
            if *dst_addr == 0 {
                return;
            }
            let src_opt = {
                let guard = pools.accel_structs.lock().unpoisoned();
                guard.get(src.slot(), src.generation()).copied()
            };
            if let Some(s) = src_opt {
                let (s_ptr, s_size) = resolve_as_ptr_size(pools, &s);
                let req_sz =
                    unsafe { vrooom_jit::rt::query_serialization_size_bounded(s_ptr, s_size) };
                if *is_host || vrooom_jit::validate_device_addr_range(*dst_addr, req_sz) {
                    unsafe {
                        vrooom_jit::rt::serialize_as_bounded(
                            s_ptr,
                            s_size,
                            *dst_addr as *mut u8,
                            req_sz,
                        );
                    }
                }
            }
        }
        AsCmdJob::CopyFromMemory {
            src_addr,
            dst,
            is_host,
        } => {
            if *src_addr == 0 {
                return;
            }
            let dst_opt = {
                let guard = pools.accel_structs.lock().unpoisoned();
                guard.get(dst.slot(), dst.generation()).copied()
            };
            if let Some(d) = dst_opt {
                let (d_ptr, d_size) = resolve_as_ptr_size(pools, &d);
                if !d_ptr.is_null() {
                    if d.ptr.is_null() {
                        let mut guard = pools.accel_structs.lock().unpoisoned();
                        if let Some(a) = guard.get_mut(dst.slot(), dst.generation()) {
                            a.ptr = d_ptr;
                            a.size = d_size;
                        }
                    }
                    vrooom_jit::register_as_range(d_ptr as u64, d_size);
                }
                unsafe {
                    vrooom_jit::rt::deserialize_as_ext(
                        *src_addr as *const u8,
                        d_ptr,
                        d_size,
                        *is_host,
                    );
                }
            }
        }
        AsCmdJob::WriteProperties {
            accel_structs,
            query_type,
            query_pool,
            first_query,
        } => {
            let qp_opt = {
                let guard = pools.query_pools.lock().unpoisoned();
                guard
                    .get(query_pool.slot(), query_pool.generation())
                    .cloned()
            };
            let Some(qp) = qp_opt else {
                return;
            };
            let bufs = pools.buffers.lock().unpoisoned();
            let as_guard = pools.accel_structs.lock().unpoisoned();
            for (i, as_h) in accel_structs.iter().enumerate() {
                let q = (*first_query as usize) + i;
                if q >= qp.available.len() || q >= qp.values.len() {
                    break;
                }
                let val = if let Some(a) = as_guard.get(as_h.slot(), as_h.generation()) {
                    let (a_ptr, a_size) = resolve_as_ptr_size_with_bufs(a, &bufs);
                    match *query_type {
                        sys::VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR
                        | sys::VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR => unsafe {
                            vrooom_jit::rt::query_compacted_size_bounded(a_ptr, a_size)
                        },
                        sys::VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR => unsafe {
                            vrooom_jit::rt::query_serialization_size_bounded(a_ptr, a_size)
                        },
                        sys::VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR => unsafe {
                            vrooom_jit::rt::query_serialization_blas_pointers_bounded(a_ptr, a_size)
                        },
                        _ => unsafe { vrooom_jit::rt::query_compacted_size_bounded(a_ptr, a_size) },
                    }
                } else {
                    0
                };
                qp.values[q].store(val, Ordering::Release);
                qp.available[q].store(true, Ordering::Release);
            }
        }
    }
}

impl DevicePools {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            command_pools: Mutex::new(SlotPool::new_boxed()),
            fences: Mutex::new(SlotPool::new_boxed()),
            semaphores: Mutex::new(SlotPool::new_boxed()),
            swapchains: Mutex::new(SlotPool::new_boxed()),
            memories: Mutex::new(SlotPool::new_boxed()),
            buffers: ConcurrentSlab::new_boxed(),
            buffer_views: ConcurrentSlab::new_boxed(),
            images: ConcurrentSlab::new_boxed(),
            image_views: ConcurrentSlab::new_boxed(),
            render_passes: Mutex::new(SlotPool::new_boxed()),
            framebuffers: Mutex::new(SlotPool::new_boxed()),
            shader_modules: Mutex::new(SlotPool::new_boxed()),
            desc_set_layouts: Mutex::new(SlotPool::new_boxed()),
            pipeline_layouts: Mutex::new(SlotPool::new_boxed()),
            desc_pools: Mutex::new(SlotPool::new_boxed()),
            desc_sets: ConcurrentSlab::new_boxed(),
            next_dsl_id: AtomicU64::new(1),
            desc_update_templates: ConcurrentSlab::new_boxed(),
            samplers: ConcurrentSlab::new_boxed(),
            pipelines: Mutex::new(SlotPool::new_boxed()),
            pipeline_caches: Mutex::new(SlotPool::new_boxed()),
            ycbcr_conversions: Mutex::new(SlotPool::new_boxed()),
            pipeline_binaries: Mutex::new(SlotPool::new_boxed()),
            pipeline_binary_cache: Mutex::new(HashMap::new()),
            next_memory_object_id: AtomicU64::new(0x1000_0000),
            query_pools: Mutex::new(SlotPool::new_boxed()),
            events: Mutex::new(SlotPool::new_boxed()),
            private_data_slots: Mutex::new(SlotPool::new_boxed()),
            deferred_ops: Mutex::new(SlotPool::new_boxed()),
            accel_structs: Mutex::new(SlotPool::new_boxed()),
            desc_buffer_ranges: Mutex::new(Vec::new()),
            object_names: Mutex::new(HashMap::new()),
            has_object_names: AtomicBool::new(false),
            buffer_epoch: AtomicU64::new(1),
            descriptor_epoch: AtomicU64::new(1),
            desc_sets_write_epoch: AtomicU64::new(0),
            pipeline_epoch: AtomicU64::new(1),
            #[cfg(feature = "hardened")]
            hardened_host_read_lock: std::sync::RwLock::new(()),
        })
    }
}

#[cfg(test)]
mod compute_slot_tests {
    use super::*;

    #[test]
    fn slot_in_flight_is_false_for_uninitialized_slots() {
        // Poison a matching heap allocation first so recycled pages carry non-zero bytes.
        let poison_len = core::mem::size_of::<ComputeDispatchState>() * STATE_RING_CAP;
        let poison = vec![0xAAu8; poison_len];
        std::hint::black_box(&poison);
        drop(poison);

        let arena = ComputeArena::new(1);
        unsafe {
            assert!(!arena.slot_in_flight(0));
            assert!(!arena.slot_in_flight(STATE_RING_CAP - 1));
            let _ = arena.state_mut(0);
            assert!(!arena.slot_in_flight(0));
            arena.slot_active_jobs(0).store(1, Ordering::Release);
            assert!(arena.slot_in_flight(0));
            arena.slot_active_jobs(0).fetch_sub(1, Ordering::AcqRel);
            assert!(!arena.slot_in_flight(0));
        }
    }
}
