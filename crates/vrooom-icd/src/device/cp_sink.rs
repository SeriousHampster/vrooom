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

//! Dispatchable command buffers, `SubmitPacket`, `CpShared`, `CpState`, `CpTokenSink`,
//! and `impl TokenSink for CpTokenSink`.

use super::*;
use vrooom_cmd::CmdDrawMultiPayload;

// ============================================================================
// Dispatchable Device / Queue / CommandBuffer & Per-Device CP Thread
// ============================================================================

#[repr(C)]
pub struct VrooomCommandBuffer {
    pub header: DispatchableHeader,
    pub device: *mut VrooomDevice,
    pub pool_handle: GenHandle,
    pub level: sys::VkCommandBufferLevel,
    pub recording: bool,
    /// Last `submit_seq` in which this command buffer was submitted to CP (0 if never).
    /// Checked before reset/free to prevent async UAF on in-flight token slabs / `AsCmdJob`s.
    pub last_submit_seq: AtomicU64,
    pub tokens: TokenChunk,
    pub as_jobs: Vec<Arc<AsCmdJob>>,
    /// Keeps push-descriptor `DescriptorSetLayoutState` alive for the lifetime of this CB
    /// (and propagated into `kept_secondaries`), preventing eviction while CBs are pending.
    pub kept_push_layouts: Vec<Arc<DescriptorSetLayoutState>>,
    /// Frozen immutable token snapshot populated on `vkEndCommandBuffer` for secondary CBs.
    pub secondary_snapshot: Option<Arc<TokenChunk>>,
    /// Retains secondary CB token snapshots, AS jobs, and push layouts recorded via
    /// `vkCmdExecuteCommands` so destroying/resetting a secondary CB before submitting
    /// the primary CB can never UAF.
    pub kept_secondaries: Vec<(
        Arc<TokenChunk>,
        Vec<Arc<AsCmdJob>>,
        Vec<Arc<DescriptorSetLayoutState>>,
    )>,
}

impl VrooomCommandBuffer {
    /// Pin a push-descriptor layout on this command buffer (deduped by `dsl.id`) and return its
    /// stable raw pointer for embedding in `CmdPushDescriptorSetHeader::layout_ptr`.
    pub fn retain_push_layout(&mut self, dsl: &Arc<DescriptorSetLayoutState>) -> Option<u64> {
        if let Some(existing) = self.kept_push_layouts.iter().find(|l| l.id == dsl.id) {
            return Some(Arc::as_ptr(existing) as u64);
        }
        if self.kept_push_layouts.try_reserve(1).is_err() {
            return None;
        }
        let cloned = Arc::clone(dsl);
        let ptr = Arc::as_ptr(&cloned) as u64;
        self.kept_push_layouts.push(cloned);
        Some(ptr)
    }
}

pub const SUBMIT_INLINE_CMDS: usize = 16;

pub struct SubmitPacket {
    pub epoch: u64,
    pub submit_seq: u64,
    pub queue_index: u32,
    pub cmd_buffers: [*const VrooomCommandBuffer; SUBMIT_INLINE_CMDS],
    pub cmd_count: usize,
    pub extra_cmds: Vec<*const VrooomCommandBuffer>,
    pub wait_semaphores: [Option<Arc<SemaphoreState>>; 8],
    pub wait_values: [u64; 8],
    pub wait_sem_count: usize,
    pub extra_waits: Vec<(Arc<SemaphoreState>, u64)>,
    pub signal_semaphores: [Option<Arc<SemaphoreState>>; 8],
    pub signal_values: [u64; 8],
    pub signal_sem_count: usize,
    pub extra_signals: Vec<(Arc<SemaphoreState>, u64)>,
    pub fence: Option<Arc<FenceState>>,
    pub trace_flow_id: u64,
}

unsafe impl Send for SubmitPacket {}

pub struct CpShared {
    pub submit_ring: BoundedRing<SubmitPacket, SUBMIT_RING_CAP>,
    pub shutdown: AtomicBool,
    pub next_epoch: AtomicU64,
    pub completed_epoch: AtomicU64,
    pub mem_free_epoch: AtomicU64,
    pub submitted_count: AtomicU64,
    pub completed_submit_seq: AtomicU64,
    pub idle_waiters: AtomicU32,
    pub cp_sleeping: AtomicBool,
    pub wake_notify: Arc<WakeNotify>,
    pub idle_lock: Mutex<u64>,
    pub idle_cv: Condvar,
    pub scheduler: Arc<DeviceScheduler>,
    pub arena: Arc<ComputeArena>,
    pub graphics_arena: Arc<GraphicsArena>,
    pub pools: Arc<DevicePools>,
    pub jit_arena: Arc<JitArenaPool>,
    pub sampler_cache: Arc<SamplerHelperCache>,
    pub wave_width: WaveWidth,
    pub tokens_executed: AtomicU64,
    pub clock_origin: Instant,
}

impl CpShared {
    /// Wake the CP thread only if it is parked in `wake_notify.cv.wait`, avoiding a mutex lock
    /// and futex syscall on every submit while the CP is actively draining packets.
    #[inline]
    pub fn wake_cp(&self) {
        core::sync::atomic::fence(Ordering::SeqCst);
        if self.cp_sleeping.load(Ordering::SeqCst) {
            self.wake_notify.notify_all();
        }
    }

    /// Wait until CP has retired at least submission `target_seq` (fast-path: 1 atomic load).
    #[inline]
    pub fn wait_until_seq(&self, target_seq: u64) {
        if target_seq == 0 || self.completed_submit_seq.load(Ordering::Acquire) >= target_seq {
            return;
        }
        self.idle_waiters.fetch_add(1, Ordering::SeqCst);
        core::sync::atomic::fence(Ordering::SeqCst);
        let mut g = self.idle_lock.lock().unpoisoned();
        while self.completed_submit_seq.load(Ordering::Acquire) < target_seq
            && !self.shutdown.load(Ordering::Acquire)
        {
            g = self.idle_cv.wait(g).unpoisoned();
        }
        drop(g);
        self.idle_waiters.fetch_sub(1, Ordering::Relaxed);
    }

    /// Wait until all submissions enqueued prior to this call have completed on CP.
    #[inline]
    pub fn wait_cp_idle(&self) {
        // StoreLoad barrier: order prior slab `detach` / epoch stores before sampling
        // `submitted_count` so a concurrent submit+CP execution cannot both miss each other
        // on weakly ordered architectures (e.g. ARMv8.3+ STLR -> LDAPR).
        core::sync::atomic::fence(Ordering::SeqCst);
        let target = self.submitted_count.load(Ordering::Acquire);
        self.wait_until_seq(target);
    }

    /// Drain all stage-ring jobs (compute, parallel raster shards) AND all fragment tile waves.
    pub fn wait_all_work_idle(&self) {
        let t0 = if crate::stats::enabled() {
            crate::stats::STATS
                .wait_idle_calls
                .fetch_add(1, Ordering::Relaxed);
            Some(Instant::now())
        } else {
            None
        };
        self.scheduler.wait_all_idle();
        self.graphics_arena.wait_tiles_idle();
        if let Some(t0) = t0 {
            crate::stats::STATS
                .cp_wait_idle_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
}

/// Direct-mapped post-transform vertex cache (2048 entries, zero runtime allocs).
/// Eliminates 4x-6x redundant vertex shading on indexed triangle meshes.
pub(super) const VERT_CACHE_CAP: usize = 2048;
pub(super) const VERT_CACHE_MASK: usize = VERT_CACHE_CAP - 1;

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub(super) struct CachedScreenVert {
    pub(super) fx: Fixed24_8,
    pub(super) fy: Fixed24_8,
    pub(super) z: f32,
    pub(super) q: f32,
}

pub(super) struct PostTransformCache {
    pub(super) pos: Box<[[f32; 4]; VERT_CACHE_CAP]>,
    pub(super) screen: Box<[CachedScreenVert; VERT_CACHE_CAP]>,
    pub(super) outcode: Box<[u8; VERT_CACHE_CAP]>,
    pub(super) varyings: Box<[[f32; MAX_VARYING_SCALARS]; VERT_CACHE_CAP]>,
    pub(super) tag_vidx: Box<[i64; VERT_CACHE_CAP]>,
    pub(super) tag_gen: Box<[u32; VERT_CACHE_CAP]>,
    pub(super) pin_gen: Box<[u32; VERT_CACHE_CAP]>,
    pub(super) gen: u32,
    pub(super) pin_id: u32,
}

impl PostTransformCache {
    pub(super) fn new() -> Self {
        let pos = vec![[0.0f32; 4]; VERT_CACHE_CAP]
            .into_boxed_slice()
            .try_into()
            .unwrap();
        let screen = vec![
            CachedScreenVert {
                fx: Fixed24_8(0),
                fy: Fixed24_8(0),
                z: 0.0,
                q: 0.0,
            };
            VERT_CACHE_CAP
        ]
        .into_boxed_slice()
        .try_into()
        .unwrap();
        let outcode = vec![0u8; VERT_CACHE_CAP]
            .into_boxed_slice()
            .try_into()
            .unwrap();
        let varyings = vec![[0.0f32; MAX_VARYING_SCALARS]; VERT_CACHE_CAP]
            .into_boxed_slice()
            .try_into()
            .unwrap();
        let tag_vidx = vec![0i64; VERT_CACHE_CAP]
            .into_boxed_slice()
            .try_into()
            .unwrap();
        let tag_gen = vec![0u32; VERT_CACHE_CAP]
            .into_boxed_slice()
            .try_into()
            .unwrap();
        let pin_gen = vec![0u32; VERT_CACHE_CAP]
            .into_boxed_slice()
            .try_into()
            .unwrap();
        Self {
            pos,
            screen,
            outcode,
            varyings,
            tag_vidx,
            tag_gen,
            pin_gen,
            gen: 1,
            pin_id: 1,
        }
    }

    #[inline]
    pub(super) fn begin_instance(&mut self) {
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.tag_gen.fill(0);
            self.gen = 1;
        }
    }

    #[inline]
    pub(super) fn next_pin(&mut self) -> u32 {
        self.pin_id = self.pin_id.wrapping_add(1);
        if self.pin_id == 0 {
            self.pin_gen.fill(0);
            self.pin_id = 1;
        }
        self.pin_id
    }
}

pub(super) struct CpClipScratch {
    pub(super) clip_poly: [ClipVertex; vrooom_rast::MAX_CLIP_POLY_VERTS],
    pub(super) ring_verts: [ClipVertex; 3],
    pub(super) fan_first: ClipVertex,
    pub(super) cv_tmp: ClipVertex,
}

thread_local! {
    pub(super) static CP_CLIP_SCRATCH: UnsafeCell<Option<Box<CpClipScratch>>> =
        const { UnsafeCell::new(None) };
}

#[inline]
pub(super) fn get_cp_clip_scratch() -> *mut CpClipScratch {
    CP_CLIP_SCRATCH.with(|cell| unsafe {
        let slot = &mut *cell.get();
        let b = slot.get_or_insert_with(|| {
            Box::new(CpClipScratch {
                clip_poly: [ClipVertex::default(); vrooom_rast::MAX_CLIP_POLY_VERTS],
                ring_verts: [ClipVertex::default(); 3],
                fan_first: ClipVertex::default(),
                cv_tmp: ClipVertex::default(),
            })
        });
        &mut **b as *mut CpClipScratch
    })
}

/// Reusable zero-alloc vertex-stage SOA scratch storage owned exclusively by the CP thread.
pub(super) struct VsScratch {
    pub(super) vertex_indices: AlignedI32<64>,
    pub(super) fetch_indices: [i64; 64],
    pub(super) in_attrs: Box<AlignedF32<{ MAX_VARYING_SCALARS * 64 }>>,
    pub(super) out_pos: AlignedF32<{ 4 * 64 }>,
    pub(super) out_attrs: Box<AlignedF32<{ MAX_VARYING_SCALARS * 64 }>>,
    pub(super) out_point_size: AlignedF32<64>,
    pub(super) out_clip_dist: AlignedF32<{ 8 * 64 }>,
    pub(super) out_cull_dist: AlignedF32<{ 8 * 64 }>,
    pub(super) out_viewport_index: AlignedU32<64>,
    pub(super) out_layer: AlignedU32<64>,
    /// Dedicated heap-allocated descriptor table when VS itself performs texture fetches.
    pub(super) vs_descriptors: Box<DescriptorTable>,
    /// Dedicated heap-allocated descriptor table for Geometry Shader invocations.
    pub(super) gs_descriptors: Box<DescriptorTable>,
    /// Retained extended descriptor storages referenced by `vs_descriptors`/`gs_descriptors`
    /// so multi-layer state-ring wraps cannot free them mid-draw.
    pub(super) vs_ext_desc_refs: [Option<Arc<DescriptorSetExtStorage>>; MAX_DESCRIPTOR_SETS],
    /// Independent per-set Page-0 dynamic-offset overlays (`4 KiB`) for `vs_descriptors` /
    /// `gs_descriptors` so multi-layer state-ring wraps cannot overwrite `set_ext[s].buffers_page0`
    /// mid-draw.
    pub(super) vs_ext_dyn_page0:
        [Option<Box<[DescriptorBufferBinding; DESC_PAGE_SIZE]>>; MAX_DESCRIPTOR_SETS],
    /// Retained inline UBO slabs referenced by `vs_descriptors`/`gs_descriptors`.
    pub(super) vs_inline_ubo_refs:
        [Option<Arc<[u8; MAX_INLINE_UBO_SLAB_BYTES]>>; MAX_DESCRIPTOR_SETS],
    /// Retained descriptor-buffer embedded/immutable sampler arrays for `vs_descriptors`/`gs_descriptors`.
    pub(super) vs_db_embedded_refs: [Option<Arc<[DescriptorSamplerBinding]>>; MAX_DESCRIPTOR_SETS],
    /// Reusable vertex buffer accumulating one contiguous VS output run before GS assembly.
    pub(super) gs_run_verts: Vec<GsInVertex>,
    /// Reusable output buffer populated by `OpEmitVertex` / `OpEndPrimitive` per GS invocation.
    pub(super) gs_out_verts: Vec<GsOutVertex>,
    /// Direct-mapped post-transform vertex cache for indexed draws.
    pub(super) vert_cache: PostTransformCache,
    /// Per-wave pre-transformed vertex screen geometry (AVX2 outcodes + 1/w + Fixed24_8).
    pub(super) pre_wave: Box<PretransformedWave>,
}

impl VsScratch {
    pub(super) fn new() -> Self {
        Self {
            vertex_indices: AlignedI32([0; 64]),
            fetch_indices: [0; 64],
            in_attrs: Box::new(AlignedF32([0.0; MAX_VARYING_SCALARS * 64])),
            out_pos: AlignedF32([0.0; 4 * 64]),
            out_attrs: Box::new(AlignedF32([0.0; MAX_VARYING_SCALARS * 64])),
            out_point_size: AlignedF32([1.0; 64]),
            out_clip_dist: AlignedF32([0.0; 8 * 64]),
            out_cull_dist: AlignedF32([0.0; 8 * 64]),
            out_viewport_index: AlignedU32([0; 64]),
            out_layer: AlignedU32([0; 64]),
            vs_descriptors: Box::new(DescriptorTable::default()),
            gs_descriptors: Box::new(DescriptorTable::default()),
            vs_ext_desc_refs: Default::default(),
            vs_ext_dyn_page0: core::array::from_fn(|_| None),
            vs_inline_ubo_refs: Default::default(),
            vs_db_embedded_refs: core::array::from_fn(|_| None),
            gs_run_verts: Vec::new(),
            gs_out_verts: Vec::new(),
            vert_cache: PostTransformCache::new(),
            pre_wave: Box::new(PretransformedWave::default()),
        }
    }

    #[inline]
    pub(super) fn clear_desc_refs(&mut self) {
        self.vs_ext_desc_refs = Default::default();
        self.vs_inline_ubo_refs = Default::default();
        self.vs_db_embedded_refs = core::array::from_fn(|_| None);
        // Keep `vs_ext_dyn_page0` POD scratch buffers allocated across submits to avoid
        // repeated 4 KiB heap churn; clear the raw pointers in `vs_descriptors`/`gs_descriptors`.
        for s in 0..MAX_DESCRIPTOR_SETS {
            self.vs_descriptors.set_ext[s] = vrooom_jit::DescriptorSetExt::default();
            self.vs_descriptors.db_sets[s] = DescriptorBufferSetBinding::default();
            self.vs_descriptors.db_embedded_samplers[s] = core::ptr::null();
            self.vs_descriptors.db_embedded_sampler_lens[s] = 0;
            self.gs_descriptors.set_ext[s] = vrooom_jit::DescriptorSetExt::default();
            self.gs_descriptors.db_sets[s] = DescriptorBufferSetBinding::default();
            self.gs_descriptors.db_embedded_samplers[s] = core::ptr::null();
            self.gs_descriptors.db_embedded_sampler_lens[s] = 0;
        }
    }

    #[inline]
    pub(super) fn snapshot_descriptors_from(
        &mut self,
        dst_state: &crate::graphics::GraphicsDrawState,
    ) {
        *self.vs_descriptors = dst_state.descriptors;
        self.vs_ext_desc_refs = dst_state.ext_desc_refs.clone();
        self.vs_inline_ubo_refs = dst_state.inline_ubo_refs.clone();
        self.vs_db_embedded_refs = dst_state.db_embedded_refs.clone();
        for s in 0..MAX_DESCRIPTOR_SETS {
            if !dst_state.descriptors.set_ext[s].buffers_page0.is_null() {
                if let Some(ref src_p0) = dst_state.ext_dyn_page0[s] {
                    let dst_p0 = self.vs_ext_dyn_page0[s].get_or_insert_with(|| {
                        Box::new([DescriptorBufferBinding::default(); DESC_PAGE_SIZE])
                    });
                    dst_p0.copy_from_slice(&src_p0[..]);
                    self.vs_descriptors.set_ext[s].buffers_page0 = dst_p0.as_ptr();
                }
            }
        }
    }
}

pub(super) struct CpState {
    pub(super) epoch: u64,
    pub(super) next_state_slot: usize,
    pub(super) next_gfx_state_slot: usize,
    /// Tracks whether any populated graphics/compute `StateRing` slot holds an `ext_desc_refs`,
    /// `ext_dyn_page0`, `inline_ubo_refs`, or `db_embedded_refs` snapshot, plus the high-water
    /// slot prefix to clear at quiescence so idle-GPU descriptor updates see `Arc::strong_count == 1`.
    pub(super) gfx_has_desc_refs: bool,
    pub(super) gfx_desc_ref_hwm: usize,
    pub(super) comp_has_desc_refs: bool,
    pub(super) comp_desc_ref_hwm: usize,
    /// Per-64×64-super-tile currently staging `BinBlock` index (`NONE_IDX` if closed).
    pub(super) cp_open_blocks: Box<[u32; MAX_SUPER_TILES]>,
    /// Compact dirty list of super-tile indices with an open staging block (deduped via `cp_dirty_bits`).
    pub(super) cp_dirty_sts: ZeroedArray<u16, MAX_SUPER_TILES>,
    pub(super) cp_dirty_bits: ZeroedArray<u64, { MAX_SUPER_TILES / 64 }>,
    pub(super) cp_dirty_count: usize,
    pub(super) cp_published_since_wake: u32,
    pub(super) cp_staged_tris: u32,
    /// True whenever CP has submitted async GPU work (draw/compute) since the last idle drain.
    pub(super) gpu_work_dirty: bool,
    /// True whenever an async worker task (compute dispatch or FS with SSBO/BDA/image/atomic
    /// writes) may still be writing host-visible buffer/image memory since the last idle drain.
    pub(super) async_mem_write_dirty: bool,
    /// True whenever a synchronous pre-rasterization shader (VS/GS) executed a storage/memory
    /// write whose results may alias cached external textures in `SharedCachePool`.
    pub(super) sync_tex_write_dirty: bool,
    pub(super) active_color0_discard_on_end: bool,
    pub(super) active_depth_discard_on_end: bool,
    pub(super) active_color0_direct_resolve_ok: bool,
    pub(super) active_subpass_inputs_use_dirty_mask: bool,
    pub(super) bound_compute_pipeline: Option<Arc<CompiledComputeShader>>,
    pub(super) bound_compute_is_db: bool,
    pub(super) bound_compute_db_immutable_samplers:
        [Option<Arc<[DescriptorSamplerBinding]>>; MAX_DESCRIPTOR_SETS],
    pub(super) bound_graphics_pipeline: Option<Arc<GraphicsPipelineState>>,
    pub(super) bound_compute_pipe_handle: GenHandle,
    pub(super) bound_graphics_pipe_handle: GenHandle,
    pub(super) cached_pipe_epoch: u64,
    pub(super) bound_db_addrs: [u64; 8],
    pub(super) bound_db_ranges: [u64; 8],
    pub(super) bound_db_count: usize,
    pub(super) gfx_db_sets: [DescriptorBufferSetBinding; MAX_DESCRIPTOR_SETS],
    pub(super) comp_db_sets: [DescriptorBufferSetBinding; MAX_DESCRIPTOR_SETS],
    pub(super) gfx_db_embedded: [Option<Arc<[DescriptorSamplerBinding]>>; MAX_DESCRIPTOR_SETS],
    pub(super) comp_db_embedded: [Option<Arc<[DescriptorSamplerBinding]>>; MAX_DESCRIPTOR_SETS],
    pub(super) bound_compute_sets: [GenHandle; MAX_DESCRIPTOR_SETS],
    pub(super) bound_compute_dyn_offsets: [[u32; MAX_DYNAMIC_BUFFERS_PER_SET]; MAX_DESCRIPTOR_SETS],
    pub(super) bound_compute_dyn_mask: u8,
    pub(super) bound_graphics_sets: [GenHandle; MAX_DESCRIPTOR_SETS],
    pub(super) bound_graphics_dyn_offsets:
        [[u32; MAX_DYNAMIC_BUFFERS_PER_SET]; MAX_DESCRIPTOR_SETS],
    pub(super) bound_graphics_dyn_mask: u8,
    /// Dirty tracking & ring-slot reuse for `GraphicsDrawState` across consecutive draws.
    pub(super) gfx_state_dirty: bool,
    pub(super) last_gfx_state_slot: Option<usize>,
    pub(super) last_gfx_view_index: u32,
    pub(super) last_gfx_view_ord: u32,
    pub(super) cached_desc_epoch: u64,
    pub(super) cached_desc_buf_epoch: u64,
    pub(super) cached_mem_free_epoch: u64,
    pub(super) cached_gfx_set_versions: [u64; MAX_DESCRIPTOR_SETS],
    /// Dirty tracking & idle-slot reuse for `ComputeDispatchState` across consecutive dispatches.
    pub(super) comp_state_dirty: bool,
    pub(super) last_comp_state_slot: Option<usize>,
    pub(super) cached_comp_desc_epoch: u64,
    pub(super) cached_comp_buf_epoch: u64,
    pub(super) cached_comp_set_versions: [u64; MAX_DESCRIPTOR_SETS],
    pub(super) push_desc_gfx: [DescriptorSetState; MAX_DESCRIPTOR_SETS],
    pub(super) push_desc_comp: [DescriptorSetState; MAX_DESCRIPTOR_SETS],
    pub(super) push_desc_layout_gfx: [u64; MAX_DESCRIPTOR_SETS],
    pub(super) push_desc_layout_comp: [u64; MAX_DESCRIPTOR_SETS],
    pub(super) push_desc_mask_gfx: u8,
    pub(super) push_desc_mask_comp: u8,
    pub(super) push_constants: [u8; MAX_PUSH_CONSTANT_BYTES],
    pub(super) push_constants_size: u32,
    pub(super) push_constants_compute: [u8; MAX_PUSH_CONSTANT_BYTES],
    pub(super) push_constants_compute_size: u32,
    // Graphics dynamic & active pass state
    pub(super) bound_vb_handles: [GenHandle; 16],
    pub(super) bound_vb_addrs: [u64; 16],
    pub(super) bound_vb_offsets: [u64; 16],
    pub(super) bound_vb_sizes: [u64; 16],
    pub(super) dynamic_vb_strides: [Option<u32>; 16],
    pub(super) dynamic_vertex_bindings: [Option<VertexBindingDesc>; 16],
    pub(super) dynamic_vertex_attrs: [Option<VertexAttrDesc>; 16],
    pub(super) dynamic_vertex_attr_count: usize,
    pub(super) bound_ib_handle: GenHandle,
    pub(super) bound_ib_addr: u64,
    pub(super) bound_ib_offset: u64,
    pub(super) bound_ib_size: u64,
    pub(super) bound_ib_type: u32,
    pub(super) cached_vbs: [ResolvedVertexBuffer; 16],
    pub(super) cached_ib: ResolvedVertexBuffer,
    pub(super) cached_buf_epoch: u64,
    pub(super) vb_dirty_mask: u16,
    pub(super) ib_dirty: bool,
    pub(super) dynamic_viewports: [Option<Viewport>; MAX_VIEWPORTS],
    pub(super) dynamic_viewport_count: usize,
    pub(super) dynamic_scissors: [Option<PixelRect>; MAX_VIEWPORTS],
    pub(super) dynamic_scissor_count: usize,
    pub(super) dynamic_cull_mode: Option<CullMode>,
    pub(super) dynamic_front_face: Option<FrontFace>,
    pub(super) dynamic_blend_constants: Option<[f32; 4]>,
    pub(super) dynamic_line_width: Option<f32>,
    pub(super) dynamic_line_stipple: Option<(u32, u16)>,
    pub(super) dynamic_line_stipple_enable: Option<bool>,
    pub(super) dynamic_color_att_locations: Option<[u32; MAX_COLOR_ATTACHMENTS]>,
    pub(super) dynamic_depth_bias: Option<(f32, f32, f32)>,
    pub(super) dynamic_topology: Option<sys::VkPrimitiveTopology>,
    pub(super) dynamic_depth_test_enable: Option<bool>,
    pub(super) dynamic_depth_write_enable: Option<bool>,
    pub(super) dynamic_depth_compare_op: Option<sys::VkCompareOp>,
    pub(super) dynamic_stencil_test_enable: Option<bool>,
    pub(super) dynamic_stencil_cmp_mask_front: Option<u32>,
    pub(super) dynamic_stencil_cmp_mask_back: Option<u32>,
    pub(super) dynamic_stencil_write_mask_front: Option<u32>,
    pub(super) dynamic_stencil_write_mask_back: Option<u32>,
    pub(super) dynamic_stencil_ref_front: Option<u32>,
    pub(super) dynamic_stencil_ref_back: Option<u32>,
    pub(super) dynamic_stencil_op_front: Option<(
        sys::VkStencilOp,
        sys::VkStencilOp,
        sys::VkStencilOp,
        sys::VkCompareOp,
    )>,
    pub(super) dynamic_stencil_op_back: Option<(
        sys::VkStencilOp,
        sys::VkStencilOp,
        sys::VkStencilOp,
        sys::VkCompareOp,
    )>,
    pub(super) dynamic_rasterizer_discard_enable: Option<bool>,
    pub(super) dynamic_depth_clamp_enable: Option<bool>,
    pub(super) dynamic_polygon_mode: Option<sys::VkPolygonMode>,
    /// Indexed by color attachment; `None` falls back to the pipeline value.
    pub(super) dynamic_color_write_masks: [Option<u8>; MAX_COLOR_ATTACHMENTS],
    pub(super) dynamic_sample_mask: Option<u32>,
    pub(super) dynamic_alpha_to_coverage_enable: Option<bool>,
    pub(super) dynamic_alpha_to_one_enable: Option<bool>,
    /// Bit `i` set: color writes are off for attachment `i`. Unset means on.
    pub(super) dynamic_color_write_disable: u8,
    pub(super) dynamic_color_blend_enables: [Option<u8>; MAX_COLOR_ATTACHMENTS],
    pub(super) dynamic_color_blend_equations: [Option<[u32; 6]>; MAX_COLOR_ATTACHMENTS],
    pub(super) dynamic_depth_bias_enable: Option<bool>,
    pub(super) dynamic_primitive_restart_enable: Option<bool>,
    pub(super) dynamic_logic_op: Option<sys::VkLogicOp>,
    pub(super) dynamic_logic_op_enable: Option<bool>,
    pub(super) dynamic_depth_bounds_test_enable: Option<bool>,
    pub(super) dynamic_depth_bounds: Option<(f32, f32)>,
    pub(super) dynamic_sample_locations: Option<SampleLocations>,
    pub(super) subpass_sample_locations: [Option<SampleLocations>; MAX_SUBPASSES],
    pub(super) active_colors: [ActiveAttachment; MAX_COLOR_ATTACHMENTS],
    pub(super) active_color_views: [GenHandle; MAX_COLOR_ATTACHMENTS],
    pub(super) active_color_resolves: [ActiveAttachment; MAX_COLOR_ATTACHMENTS],
    pub(super) active_color_resolve_views: [GenHandle; MAX_COLOR_ATTACHMENTS],
    pub(super) active_color_resolve_modes: [sys::VkResolveModeFlagBits; MAX_COLOR_ATTACHMENTS],
    pub(super) active_color_cache_plans: [ColorCachePlan; MAX_COLOR_ATTACHMENTS],
    pub(super) active_depth_cache_disabled: bool,
    pub(super) active_has_uncached_rt: bool,
    pub(super) active_color_count: usize,
    pub(super) active_depth: ActiveAttachment,
    pub(super) active_depth_enabled: bool,
    pub(super) active_stencil_enabled: bool,
    pub(super) active_depth_resolve: ActiveAttachment,
    pub(super) active_stencil_resolve: ActiveAttachment,
    pub(super) active_depth_resolve_mode: sys::VkResolveModeFlagBits,
    pub(super) active_stencil_resolve_mode: sys::VkResolveModeFlagBits,
    pub(super) active_rp: Option<Arc<RenderPassState>>,
    pub(super) active_fb: Option<Arc<FramebufferState>>,
    pub(super) active_fb_layers: u32,
    pub(super) active_view_mask: u32,
    pub(super) current_view_index: u32,
    pub(super) current_view_ord: u32,
    pub(super) active_subpass: usize,
    pub(super) active_occlusion_query: Option<(Arc<QueryPoolState>, u32)>,
    pub(super) active_pipe_stats_query: Option<(Arc<QueryPoolState>, u32)>,
    pub(super) active_prim_gen_queries: [Option<(Arc<QueryPoolState>, u32)>; 4],
    pub(super) active_xfb_queries: [Option<(Arc<QueryPoolState>, u32)>; 4],
    pub(super) xfb_active: bool,
    pub(super) xfb_ptrs: [*mut u8; 4],
    pub(super) xfb_sizes: [u64; 4],
    pub(super) xfb_cursors: [u64; 4],
    pub(super) render_area: PixelRect,
    pub(super) vs_scratch: VsScratch,
    pub(super) exec_cmd_depth: u32,
    pub(super) trace_rp_start_ns: u64,
    pub(super) trace_rp_draws: u64,
    pub(super) trace_rp_handle: u64,
    /// Open `vkCmdBeginDebugUtilsLabelEXT` nesting depth for the active command buffer,
    /// automatically unwound on command-buffer completion so unclosed labels never leak
    /// onto `CP::SubmitExec` (and unmatched `End` tokens never pop outer Perfetto slices).
    pub(super) debug_label_depth: u32,
}

impl CpState {
    #[inline]
    pub(super) fn has_xfb_or_pgq_queries(&self) -> bool {
        self.active_prim_gen_queries.iter().any(Option::is_some)
            || self.active_xfb_queries.iter().any(Option::is_some)
    }

    /// Clear primary-command-buffer-scoped descriptor set, push descriptor, dynamic state, and
    /// transform-feedback bindings at every primary CB boundary (Vulkan §6.2 / §14.2.7 / §21.1)
    /// so freed descriptor handles or raw pointers never leak across command buffers or submits.
    #[inline]
    pub(super) fn reset_primary_cb_transient_bindings(&mut self) {
        if self.bound_graphics_sets.iter().any(|h| !h.is_null())
            || self.bound_graphics_dyn_mask != 0
        {
            self.bound_graphics_sets = [GenHandle::NULL; MAX_DESCRIPTOR_SETS];
            self.bound_graphics_dyn_offsets =
                [[0; MAX_DYNAMIC_BUFFERS_PER_SET]; MAX_DESCRIPTOR_SETS];
            self.bound_graphics_dyn_mask = 0;
            self.cached_gfx_set_versions = [0; MAX_DESCRIPTOR_SETS];
            self.gfx_state_dirty = true;
        }
        if self.bound_compute_sets.iter().any(|h| !h.is_null()) || self.bound_compute_dyn_mask != 0
        {
            self.bound_compute_sets = [GenHandle::NULL; MAX_DESCRIPTOR_SETS];
            self.bound_compute_dyn_offsets =
                [[0; MAX_DYNAMIC_BUFFERS_PER_SET]; MAX_DESCRIPTOR_SETS];
            self.bound_compute_dyn_mask = 0;
            self.cached_comp_set_versions = [0; MAX_DESCRIPTOR_SETS];
            self.comp_state_dirty = true;
        }
        if self.push_desc_mask_gfx != 0 {
            self.push_desc_mask_gfx = 0;
            self.push_desc_layout_gfx = [0; MAX_DESCRIPTOR_SETS];
            for ds in &mut self.push_desc_gfx {
                *ds = DescriptorSetState::default();
            }
            self.gfx_state_dirty = true;
        }
        if self.push_desc_mask_comp != 0 {
            self.push_desc_mask_comp = 0;
            self.push_desc_layout_comp = [0; MAX_DESCRIPTOR_SETS];
            for ds in &mut self.push_desc_comp {
                *ds = DescriptorSetState::default();
            }
            self.comp_state_dirty = true;
        }
        if self.bound_db_count != 0
            || self.gfx_db_sets.iter().any(|b| !b.base_ptr.is_null())
            || self.gfx_db_embedded.iter().any(Option::is_some)
        {
            self.bound_db_addrs = [0; 8];
            self.bound_db_ranges = [0; 8];
            self.bound_db_count = 0;
            self.gfx_db_sets = [DescriptorBufferSetBinding::default(); MAX_DESCRIPTOR_SETS];
            self.gfx_db_embedded = core::array::from_fn(|_| None);
            self.gfx_state_dirty = true;
        }
        if self.comp_db_sets.iter().any(|b| !b.base_ptr.is_null())
            || self.comp_db_embedded.iter().any(Option::is_some)
        {
            self.comp_db_sets = [DescriptorBufferSetBinding::default(); MAX_DESCRIPTOR_SETS];
            self.comp_db_embedded = core::array::from_fn(|_| None);
            self.comp_state_dirty = true;
        }
        // EDS3 dynamic state is command-buffer scoped: a fresh primary CB
        // that never sets it falls back to the static pipeline state.
        self.dynamic_depth_clamp_enable = None;
        if self.dynamic_polygon_mode.take().is_some() {
            self.gfx_state_dirty = true;
        }
        if self.dynamic_color_write_masks.iter().any(Option::is_some) {
            self.dynamic_color_write_masks = [None; MAX_COLOR_ATTACHMENTS];
            self.gfx_state_dirty = true;
        }
        if self.dynamic_sample_mask.take().is_some() {
            self.gfx_state_dirty = true;
        }
        if self.dynamic_alpha_to_coverage_enable.take().is_some() {
            self.gfx_state_dirty = true;
        }
        if self.dynamic_alpha_to_one_enable.take().is_some() {
            self.gfx_state_dirty = true;
        }
        if self.dynamic_color_write_disable != 0 {
            self.dynamic_color_write_disable = 0;
            self.gfx_state_dirty = true;
        }
        if self.dynamic_logic_op_enable.take().is_some() {
            self.gfx_state_dirty = true;
        }
        if self.dynamic_color_blend_enables.iter().any(Option::is_some)
            || self
                .dynamic_color_blend_equations
                .iter()
                .any(Option::is_some)
        {
            self.dynamic_color_blend_enables = [None; MAX_COLOR_ATTACHMENTS];
            self.dynamic_color_blend_equations = [None; MAX_COLOR_ATTACHMENTS];
            self.gfx_state_dirty = true;
        }
        self.xfb_active = false;
        self.xfb_ptrs = [core::ptr::null_mut(); 4];
        self.xfb_sizes = [0; 4];
        self.xfb_cursors = [0; 4];
    }

    /// Invalidate all raw backing pointers cached in `CpState` whenever device memory is freed
    /// or rebound (`CpShared::mem_free_epoch` advances), preventing UAF on unclosed or suspended
    /// dynamic rendering attachments, push descriptors, XFB buffers, and vertex/index caches.
    pub(super) fn invalidate_cached_raw_ptrs(&mut self, new_epoch: u64) {
        self.cached_mem_free_epoch = new_epoch;
        self.reset_primary_cb_transient_bindings();
        self.cached_vbs = [ResolvedVertexBuffer::default(); 16];
        self.cached_ib = ResolvedVertexBuffer::default();
        self.vb_dirty_mask = 0xFFFF;
        self.ib_dirty = true;
        self.active_colors = [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS];
        self.active_color_views = [GenHandle::NULL; MAX_COLOR_ATTACHMENTS];
        self.active_color_resolves = [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS];
        self.active_color_resolve_views = [GenHandle::NULL; MAX_COLOR_ATTACHMENTS];
        self.active_color_resolve_modes = [sys::VK_RESOLVE_MODE_NONE; MAX_COLOR_ATTACHMENTS];
        self.active_color_cache_plans = [ColorCachePlan::UNCACHED; MAX_COLOR_ATTACHMENTS];
        self.active_color_count = 0;
        self.active_depth = ActiveAttachment::default();
        self.active_depth_enabled = false;
        self.active_stencil_enabled = false;
        self.active_depth_resolve = ActiveAttachment::default();
        self.active_stencil_resolve = ActiveAttachment::default();
        self.active_depth_resolve_mode = sys::VK_RESOLVE_MODE_NONE;
        self.active_stencil_resolve_mode = sys::VK_RESOLVE_MODE_NONE;
        self.active_rp = None;
        self.active_fb = None;
        self.gfx_state_dirty = true;
        self.last_gfx_state_slot = None;
        self.comp_state_dirty = true;
        self.last_comp_state_slot = None;
        self.vs_scratch.clear_desc_refs();
    }
}

pub(super) struct CpTokenSink<'a> {
    pub(super) shared: &'a CpShared,
    pub(super) state: &'a mut CpState,
    pub(super) pump_other_queues: Option<&'a mut dyn FnMut() -> bool>,
}

/// Store `values` from attachment `first` on; true if any attachment changed.
fn store_attachment_range<T: Copy + PartialEq>(
    slots: &mut [Option<T>; MAX_COLOR_ATTACHMENTS],
    first: u32,
    values: &[T],
) -> bool {
    let first = (first as usize).min(MAX_COLOR_ATTACHMENTS);
    let mut changed = false;
    for (slot, &value) in slots[first..].iter_mut().zip(values) {
        changed |= *slot != Some(value);
        *slot = Some(value);
    }
    changed
}

impl CpTokenSink<'_> {
    /// Resolve static/dynamic depth-bounds state for the current graphics pipeline.
    #[inline]
    pub(super) fn effective_depth_bounds(
        &self,
        pipe: &crate::graphics::GraphicsPipelineState,
    ) -> DepthBounds {
        let dm = pipe.dynamic_state_mask;
        let enable = if (dm & DYN_DEPTH_BOUNDS_TEST_ENABLE) != 0 {
            self.state
                .dynamic_depth_bounds_test_enable
                .unwrap_or(pipe.depth_bounds_test_enable)
        } else {
            pipe.depth_bounds_test_enable
        };
        let (min, max) = if (dm & DYN_DEPTH_BOUNDS) != 0 {
            self.state
                .dynamic_depth_bounds
                .unwrap_or((pipe.min_depth_bounds, pipe.max_depth_bounds))
        } else {
            (pipe.min_depth_bounds, pipe.max_depth_bounds)
        };
        DepthBounds {
            enable: enable
                && self.state.active_depth_enabled
                && format_has_depth(self.state.active_depth.format),
            min,
            max,
        }
    }

    /// Resolve static/dynamic `logicOpEnable` for the current graphics pipeline.
    #[inline]
    pub(super) fn effective_logic_op_enable(&self, pipe: &GraphicsPipelineState) -> bool {
        if (pipe.dynamic_state_mask & DYN_LOGIC_OP_ENABLE_EXT) != 0 {
            self.state
                .dynamic_logic_op_enable
                .unwrap_or(pipe.logic_op_enable)
        } else {
            pipe.logic_op_enable
        }
    }

    /// Pipeline blend state with the dynamic blend state, color write masks and
    /// color write enables applied. Indexed by color attachment, before any
    /// attachment location remapping.
    #[inline]
    pub(super) fn effective_color_blends(
        &self,
        pipe: &crate::graphics::GraphicsPipelineState,
    ) -> [crate::graphics::ColorBlendState; MAX_COLOR_ATTACHMENTS] {
        let mut blends = pipe.blends;
        if (pipe.dynamic_state_mask & DYN_COLOR_WRITE_MASK_EXT) != 0 {
            for (blend, mask) in blends.iter_mut().zip(self.state.dynamic_color_write_masks) {
                if let Some(mask) = mask {
                    blend.write_mask = u32::from(mask);
                }
            }
        }
        if (pipe.dynamic_state_mask & DYN_COLOR_BLEND_ENABLE_EXT) != 0 {
            for (blend, enable) in blends
                .iter_mut()
                .zip(self.state.dynamic_color_blend_enables)
            {
                if let Some(enable) = enable {
                    blend.enable = enable != 0;
                }
            }
        }
        if (pipe.dynamic_state_mask & DYN_COLOR_BLEND_EQUATION_EXT) != 0 {
            let equations = self.state.dynamic_color_blend_equations;
            for (blend, equation) in blends.iter_mut().zip(equations) {
                if let Some([src_color, dst_color, color_op, src_alpha, dst_alpha, alpha_op]) =
                    equation
                {
                    *blend = crate::graphics::ColorBlendState {
                        src_color,
                        dst_color,
                        color_op,
                        src_alpha,
                        dst_alpha,
                        alpha_op,
                        ..*blend
                    };
                }
            }
        }
        // A disabled attachment writes nothing, whatever its mask says.
        let disable = if (pipe.dynamic_state_mask & DYN_COLOR_WRITE_ENABLE_EXT) != 0 {
            self.state.dynamic_color_write_disable
        } else {
            pipe.color_write_disable
        };
        for (i, blend) in blends.iter_mut().enumerate() {
            if (disable & (1 << i)) != 0 {
                blend.write_mask = 0;
            }
        }
        blends
    }

    /// Sample mask, alpha-to-coverage and alpha-to-one of the next draw: the
    /// pipeline values with the dynamic ones applied.
    #[inline]
    pub(super) fn effective_multisample(
        &self,
        pipe: &crate::graphics::GraphicsPipelineState,
    ) -> (u32, bool, bool) {
        let dynamic = |bit| (pipe.dynamic_state_mask & bit) != 0;
        let state = &self.state;
        let mask = state
            .dynamic_sample_mask
            .filter(|_| dynamic(DYN_SAMPLE_MASK_EXT));
        let a2c = state
            .dynamic_alpha_to_coverage_enable
            .filter(|_| dynamic(DYN_ALPHA_TO_COVERAGE_ENABLE_EXT));
        let a2o = state
            .dynamic_alpha_to_one_enable
            .filter(|_| dynamic(DYN_ALPHA_TO_ONE_ENABLE_EXT));
        (
            mask.unwrap_or(pipe.sample_mask),
            a2c.unwrap_or(pipe.alpha_to_coverage_enable),
            a2o.unwrap_or(pipe.alpha_to_one_enable),
        )
    }

    #[inline(always)]
    pub(super) fn invalidate_gfx_state_slot(&mut self) {
        self.state.gfx_state_dirty = true;
        self.state.last_gfx_state_slot = None;
    }

    #[inline]
    pub(super) fn exec_bind_pipeline(&mut self, p: CmdBindPipelinePayload) {
        let prof_t0 = if crate::stats::profile_enabled() {
            Some(Instant::now())
        } else {
            None
        };
        let h = GenHandle(p.pipeline_handle);
        if h.matches_kind(HandleKind::Pipeline) {
            let cur_pe = self.shared.pools.pipeline_epoch.load(Ordering::Acquire);
            if cur_pe != self.state.cached_pipe_epoch {
                self.state.bound_compute_pipe_handle = GenHandle::NULL;
                self.state.bound_graphics_pipe_handle = GenHandle::NULL;
                self.state.cached_pipe_epoch = cur_pe;
            }
            if p.bind_point == sys::VK_PIPELINE_BIND_POINT_COMPUTE as u32 {
                if self.state.bound_compute_pipe_handle != h {
                    let (pipe, is_db, db_imm) = {
                        let guard = self.shared.pools.pipelines.lock().unpoisoned();
                        if let Some(ps) = guard.get(h.slot(), h.generation()) {
                            (
                                ps.compute.clone(),
                                ps.compute_is_descriptor_buffer,
                                ps.compute_db_immutable_samplers.clone(),
                            )
                        } else {
                            (None, false, core::array::from_fn(|_| None))
                        }
                    };
                    self.state.bound_compute_pipeline = pipe;
                    self.state.bound_compute_is_db = is_db;
                    self.state.bound_compute_db_immutable_samplers = db_imm;
                    self.state.bound_compute_pipe_handle = h;
                    self.state.comp_state_dirty = true;
                }
            } else if p.bind_point == sys::VK_PIPELINE_BIND_POINT_GRAPHICS as u32 {
                if self.state.bound_graphics_pipe_handle != h {
                    let pipe = {
                        let guard = self.shared.pools.pipelines.lock().unpoisoned();
                        guard
                            .get(h.slot(), h.generation())
                            .and_then(|ps| ps.graphics.clone())
                    };
                    self.state.bound_graphics_pipeline = pipe;
                    self.state.bound_graphics_pipe_handle = h;
                    self.state.gfx_state_dirty = true;
                }
            }
        }
        if let Some(t0) = prof_t0 {
            crate::stats::PROF
                .cp_bind_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            crate::stats::PROF
                .cp_bind_calls
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(super) fn exec_bind_descriptor_buffers(&mut self, p: &CmdBindDescriptorBuffersPayload) {
        let cnt = (p.count as usize).min(8);
        let dbr = self.shared.pools.desc_buffer_ranges.lock().unpoisoned();
        for i in 0..cnt {
            let mut addr = p.addrs[i];
            let mut range = 0u64;
            if addr != 0 && addr.is_multiple_of(vrooom_jit::DB_OFFSET_ALIGNMENT) {
                for &(_, base, sz) in dbr.iter() {
                    let end = base.saturating_add(sz);
                    if addr >= base && addr < end {
                        range = range.max(end - addr);
                    }
                }
                #[cfg(feature = "hardened")]
                if range == 0 || !vrooom_jit::validate_device_addr_range(addr, range) {
                    addr = 0;
                    range = 0;
                }
            } else {
                addr = 0;
            }
            self.state.bound_db_addrs[i] = addr;
            self.state.bound_db_ranges[i] = range;
        }
        for i in cnt..8 {
            self.state.bound_db_addrs[i] = 0;
            self.state.bound_db_ranges[i] = 0;
        }
        self.state.bound_db_count = cnt;
        // Vulkan §14.2.5: binding descriptor buffers invalidates previously set descriptor buffer
        // offsets for both graphics and compute bind points.
        self.state.gfx_db_sets = [DescriptorBufferSetBinding::default(); MAX_DESCRIPTOR_SETS];
        self.state.comp_db_sets = [DescriptorBufferSetBinding::default(); MAX_DESCRIPTOR_SETS];
        self.state.gfx_state_dirty = true;
        self.state.comp_state_dirty = true;
    }

    #[inline]
    pub(super) fn exec_set_descriptor_buffer_offsets(
        &mut self,
        p: &CmdSetDescriptorBufferOffsetsPayload,
    ) {
        let first = p.first_set as usize;
        let cnt = (p.set_count as usize).min(MAX_DESCRIPTOR_SETS.saturating_sub(first));
        let is_gfx = p.bind_point == sys::VK_PIPELINE_BIND_POINT_GRAPHICS as u32;
        let mut changed = false;
        let (target, emb_target) = if is_gfx {
            (&mut self.state.gfx_db_sets, &mut self.state.gfx_db_embedded)
        } else {
            (
                &mut self.state.comp_db_sets,
                &mut self.state.comp_db_embedded,
            )
        };
        for i in 0..cnt {
            let slot = first + i;
            let bi = p.buffer_indices[i] as usize;
            let off = p.offsets[i];
            let next = if bi < self.state.bound_db_count
                && self.state.bound_db_addrs[bi] != 0
                && off.is_multiple_of(vrooom_jit::DB_OFFSET_ALIGNMENT)
                && off < self.state.bound_db_ranges[bi]
            {
                DescriptorBufferSetBinding {
                    base_ptr: (self.state.bound_db_addrs[bi] + off) as *const u8,
                    range_bytes: self.state.bound_db_ranges[bi] - off,
                }
            } else {
                DescriptorBufferSetBinding::default()
            };
            if target[slot].base_ptr != next.base_ptr
                || target[slot].range_bytes != next.range_bytes
            {
                target[slot] = next;
                changed = true;
            }
            if emb_target[slot].take().is_some() {
                changed = true;
            }
        }
        if changed {
            if is_gfx {
                self.state.gfx_state_dirty = true;
            } else {
                self.state.comp_state_dirty = true;
            }
        }
    }

    #[inline]
    pub(super) fn exec_bind_descriptor_buffer_embedded_samplers(
        &mut self,
        p: &CmdBindDescriptorBufferEmbeddedSamplersPayload,
    ) {
        let set = p.set as usize;
        if set >= MAX_DESCRIPTOR_SETS || p.layout_ptr == 0 {
            return;
        }
        // SAFETY: `p.layout_ptr` is pinned for the lifetime of the command buffer by
        // `VrooomCommandBuffer::kept_push_layouts` (and `kept_secondaries`).
        let dsl = unsafe { &*(p.layout_ptr as *const DescriptorSetLayoutState) };
        let is_gfx = p.bind_point == sys::VK_PIPELINE_BIND_POINT_GRAPHICS as u32;
        if is_gfx {
            self.state.gfx_db_embedded[set] = dsl.db_embedded_samplers.clone();
            self.state.gfx_db_sets[set] = DescriptorBufferSetBinding::default();
            self.state.gfx_state_dirty = true;
        } else {
            self.state.comp_db_embedded[set] = dsl.db_embedded_samplers.clone();
            self.state.comp_db_sets[set] = DescriptorBufferSetBinding::default();
            self.state.comp_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_bind_descriptor_sets(&mut self, p: &CmdBindDescriptorSetsPayload) {
        let prof_t0 = if crate::stats::profile_enabled() {
            Some(Instant::now())
        } else {
            None
        };
        let first = p.first_set as usize;
        let count = (p.set_count as usize).min(MAX_DESCRIPTOR_SETS.saturating_sub(first));
        let is_gfx = p.bind_point == sys::VK_PIPELINE_BIND_POINT_GRAPHICS as u32;
        let (target_sets, target_dyns, dyn_mask, push_mask, push_layouts) = if is_gfx {
            (
                &mut self.state.bound_graphics_sets,
                &mut self.state.bound_graphics_dyn_offsets,
                &mut self.state.bound_graphics_dyn_mask,
                &mut self.state.push_desc_mask_gfx,
                &mut self.state.push_desc_layout_gfx,
            )
        } else {
            (
                &mut self.state.bound_compute_sets,
                &mut self.state.bound_compute_dyn_offsets,
                &mut self.state.bound_compute_dyn_mask,
                &mut self.state.push_desc_mask_comp,
                &mut self.state.push_desc_layout_comp,
            )
        };
        let dyn_total = (p.dynamic_offset_count as usize).min(MAX_DYNAMIC_BUFFERS_PER_SET);
        let mut changed = false;
        if dyn_total == 0 {
            // Zero dynamic offsets (~85%+ of binds): lock-free!
            for i in 0..count {
                let slot = first + i;
                let bit = 1u8 << slot;
                let set_h = GenHandle(p.sets[i]);
                let had_push = (*push_mask & bit) != 0;
                let had_dyn = (*dyn_mask & bit) != 0;
                if target_sets[slot] != set_h || had_push || had_dyn {
                    target_sets[slot] = set_h;
                    if had_dyn {
                        target_dyns[slot] = [0u32; MAX_DYNAMIC_BUFFERS_PER_SET];
                        *dyn_mask &= !bit;
                    }
                    *push_mask &= !bit;
                    push_layouts[slot] = 0;
                    changed = true;
                }
            }
        } else {
            let mut dyn_cursor = 0usize;
            let sets_guard = self.shared.pools.desc_sets.lock().unpoisoned();
            for i in 0..count {
                let slot = first + i;
                let bit = 1u8 << slot;
                let set_h = GenHandle(p.sets[i]);
                let had_push = (*push_mask & bit) != 0;
                let mut new_dyns = [0u32; MAX_DYNAMIC_BUFFERS_PER_SET];
                let mut any_nonzero = false;
                if dyn_cursor < dyn_total && set_h.matches_kind(HandleKind::DescriptorSet) {
                    if let Some(ds_slot) = sets_guard.get(set_h.slot(), set_h.generation()) {
                        let ds = ds_slot.inner.read().unpoisoned();
                        let dc = (ds.dynamic_count as usize).min(MAX_DYNAMIC_BUFFERS_PER_SET);
                        for k in 0..dc {
                            if dyn_cursor >= dyn_total {
                                break;
                            }
                            let v = p.dynamic_offsets[dyn_cursor];
                            new_dyns[k] = v;
                            any_nonzero |= v != 0;
                            dyn_cursor += 1;
                        }
                    }
                }
                let dyns_changed = if any_nonzero || (*dyn_mask & bit) != 0 {
                    target_dyns[slot] != new_dyns
                } else {
                    false
                };
                if target_sets[slot] != set_h || had_push || dyns_changed {
                    target_sets[slot] = set_h;
                    target_dyns[slot] = new_dyns;
                    if any_nonzero {
                        *dyn_mask |= bit;
                    } else {
                        *dyn_mask &= !bit;
                    }
                    *push_mask &= !bit;
                    push_layouts[slot] = 0;
                    changed = true;
                }
            }
        }
        if changed {
            if is_gfx {
                self.state.gfx_state_dirty = true;
            } else {
                self.state.comp_state_dirty = true;
            }
        }
        if let Some(t0) = prof_t0 {
            crate::stats::PROF
                .cp_bind_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            crate::stats::PROF
                .cp_bind_calls
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(super) fn exec_push_constants(&mut self, p: &CmdPushConstantsPayload) {
        let off = (p.offset as usize).min(MAX_PUSH_CONSTANT_BYTES);
        let len = (p.size as usize).min(MAX_PUSH_CONSTANT_BYTES - off);
        let end = (off + len) as u32;
        let is_gfx = p.stage_flags == 0 || (p.stage_flags & !sys::VK_SHADER_STAGE_COMPUTE_BIT) != 0;
        let is_comp = p.stage_flags == 0 || (p.stage_flags & sys::VK_SHADER_STAGE_COMPUTE_BIT) != 0;
        if is_gfx
            && (self.state.push_constants[off..off + len] != p.data[..len]
                || end > self.state.push_constants_size)
        {
            self.state.push_constants[off..off + len].copy_from_slice(&p.data[..len]);
            if end > self.state.push_constants_size {
                self.state.push_constants_size = end;
            }
            self.state.gfx_state_dirty = true;
        }
        if is_comp
            && (self.state.push_constants_compute[off..off + len] != p.data[..len]
                || end > self.state.push_constants_compute_size)
        {
            self.state.push_constants_compute[off..off + len].copy_from_slice(&p.data[..len]);
            if end > self.state.push_constants_compute_size {
                self.state.push_constants_compute_size = end;
            }
            self.state.comp_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_pipeline_barrier(
        &mut self,
        _is_barrier2: bool,
        flags: u16,
        p: CmdPipelineBarrierPayload,
    ) {
        crate::stats::STATS.barriers.fetch_add(1, Ordering::Relaxed);
        let ext_acquire = (flags & BARRIER_FLAG_EXTERNAL_ACQUIRE) != 0;
        const SYNC_ONLY_SRC_STAGES: u64 = (sys::VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT as u64)
            | (sys::VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT as u64)
            | (sys::VK_PIPELINE_STAGE_VERTEX_INPUT_BIT as u64)
            | (sys::VK_PIPELINE_STAGE_VERTEX_SHADER_BIT as u64)
            | (sys::VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT as u64)
            | (sys::VK_PIPELINE_STAGE_TRANSFER_BIT as u64)
            | (sys::VK_PIPELINE_STAGE_HOST_BIT as u64)
            | sys::VK_PIPELINE_STAGE_2_COPY_BIT
            | sys::VK_PIPELINE_STAGE_2_RESOLVE_BIT
            | sys::VK_PIPELINE_STAGE_2_BLIT_BIT
            | sys::VK_PIPELINE_STAGE_2_CLEAR_BIT
            | sys::VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT
            | sys::VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT
            | sys::VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT;
        const PRE_RAST_SRC_STAGES: u64 = (sys::VK_PIPELINE_STAGE_VERTEX_SHADER_BIT as u64)
            | (sys::VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT as u64)
            | (sys::VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT as u64)
            | (sys::VK_PIPELINE_STAGE_ALL_COMMANDS_BIT as u64)
            | sys::VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT;
        let need_drain = ext_acquire || (p.src_stage_mask & !SYNC_ONLY_SRC_STAGES) != 0;
        let had_async_writes = self.state.async_mem_write_dirty;
        let had_sync_tex_writes =
            self.state.sync_tex_write_dirty && (p.src_stage_mask & PRE_RAST_SRC_STAGES) != 0;
        if need_drain {
            self.flush_and_wait_idle();
            let cur_ep = self.shared.graphics_arena.current_track_epoch();
            if self.state.active_color_count > 0
                && self.state.active_colors[0].samples > 1
                && self.state.active_color0_discard_on_end
                && is_cached_color_32_format(self.state.active_colors[0].format)
                && self.shared.graphics_arena.color_packed.matches_owner(
                    &self.state.active_colors[0],
                    self.state.render_area,
                    cur_ep,
                )
            {
                unsafe {
                    replicate_packed_tiles_msaa4(
                        &self.state.active_colors[0],
                        self.state.render_area,
                        &self.shared.graphics_arena.color_packed,
                    );
                }
            }
            if !self.state.active_depth.ptr.is_null()
                && self.state.active_depth.samples > 1
                && self.state.active_depth_discard_on_end
                && self.shared.graphics_arena.depth_packed.matches_owner(
                    &self.state.active_depth,
                    self.state.render_area,
                    cur_ep,
                )
            {
                unsafe {
                    replicate_packed_tiles_msaa4(
                        &self.state.active_depth,
                        self.state.render_area,
                        &self.shared.graphics_arena.depth_packed,
                    );
                }
            }
            if ext_acquire || had_async_writes || had_sync_tex_writes {
                vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                self.state.sync_tex_write_dirty = false;
                if ext_acquire && vrooom_jit::SharedCachePool::discard_on_invalidate_enabled() {
                    vrooom_jit::SharedCachePool::discard_idle_textures_if_init();
                }
            }
            if ext_acquire {
                self.invalidate_gfx_state_slot();
            }
        } else if had_sync_tex_writes {
            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
            self.state.sync_tex_write_dirty = false;
        }
    }

    #[inline]
    pub(super) fn exec_set_viewport(&mut self, p: CmdSetViewportPayload) {
        if p.with_count > 0 {
            let cnt = (p.with_count as usize).min(MAX_VIEWPORTS);
            if self.state.dynamic_viewport_count != cnt {
                self.state.dynamic_viewport_count = cnt;
                self.state.gfx_state_dirty = true;
            }
        }
        let idx = p.index as usize;
        if idx >= MAX_VIEWPORTS {
            return;
        }
        let nv = Viewport {
            x: p.x,
            y: p.y,
            width: p.width,
            height: p.height,
            min_depth: p.min_depth,
            max_depth: p.max_depth,
            negative_one_to_one: false,
        };
        let same = self.state.dynamic_viewports[idx].is_some_and(|cur| {
            cur.x.to_bits() == nv.x.to_bits()
                && cur.y.to_bits() == nv.y.to_bits()
                && cur.width.to_bits() == nv.width.to_bits()
                && cur.height.to_bits() == nv.height.to_bits()
                && cur.min_depth.to_bits() == nv.min_depth.to_bits()
                && cur.max_depth.to_bits() == nv.max_depth.to_bits()
        });
        if !same {
            self.state.dynamic_viewports[idx] = Some(nv);
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_scissor(&mut self, p: CmdSetScissorPayload) {
        if p.with_count > 0 {
            let cnt = (p.with_count as usize).min(MAX_VIEWPORTS);
            if self.state.dynamic_scissor_count != cnt {
                self.state.dynamic_scissor_count = cnt;
                self.state.gfx_state_dirty = true;
            }
        }
        let idx = p.index as usize;
        if idx >= MAX_VIEWPORTS {
            return;
        }
        let nr = PixelRect {
            min_x: p.x,
            min_y: p.y,
            max_x: (p.x as i64 + p.width as i64).clamp(i32::MIN as i64, i32::MAX as i64) as i32,
            max_y: (p.y as i64 + p.height as i64).clamp(i32::MIN as i64, i32::MAX as i64) as i32,
        };
        if self.state.dynamic_scissors[idx] != Some(nr) {
            self.state.dynamic_scissors[idx] = Some(nr);
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_blend_constants(&mut self, bc: [f32; 4]) {
        let same = self.state.dynamic_blend_constants.is_some_and(|cur| {
            cur[0].to_bits() == bc[0].to_bits()
                && cur[1].to_bits() == bc[1].to_bits()
                && cur[2].to_bits() == bc[2].to_bits()
                && cur[3].to_bits() == bc[3].to_bits()
        });
        if !same {
            self.state.dynamic_blend_constants = Some(bc);
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_line_stipple(&mut self, p: CmdSetLineStipplePayload) {
        let nv = Some((p.factor.max(1), p.pattern));
        if self.state.dynamic_line_stipple != nv {
            self.state.dynamic_line_stipple = nv;
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_line_stipple_enable(&mut self, raw: u32) {
        let nv = Some(raw != 0);
        if self.state.dynamic_line_stipple_enable != nv {
            self.state.dynamic_line_stipple_enable = nv;
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_stencil_compare_mask(&mut self, p: CmdSetStencilFaceValPayload) {
        let mut changed = false;
        if (p.face_mask & sys::VK_STENCIL_FACE_FRONT_BIT) != 0
            && self.state.dynamic_stencil_cmp_mask_front != Some(p.value)
        {
            self.state.dynamic_stencil_cmp_mask_front = Some(p.value);
            changed = true;
        }
        if (p.face_mask & sys::VK_STENCIL_FACE_BACK_BIT) != 0
            && self.state.dynamic_stencil_cmp_mask_back != Some(p.value)
        {
            self.state.dynamic_stencil_cmp_mask_back = Some(p.value);
            changed = true;
        }
        if changed {
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_stencil_write_mask(&mut self, p: CmdSetStencilFaceValPayload) {
        let mut changed = false;
        if (p.face_mask & sys::VK_STENCIL_FACE_FRONT_BIT) != 0
            && self.state.dynamic_stencil_write_mask_front != Some(p.value)
        {
            self.state.dynamic_stencil_write_mask_front = Some(p.value);
            changed = true;
        }
        if (p.face_mask & sys::VK_STENCIL_FACE_BACK_BIT) != 0
            && self.state.dynamic_stencil_write_mask_back != Some(p.value)
        {
            self.state.dynamic_stencil_write_mask_back = Some(p.value);
            changed = true;
        }
        if changed {
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_stencil_reference(&mut self, p: CmdSetStencilFaceValPayload) {
        let mut changed = false;
        if (p.face_mask & sys::VK_STENCIL_FACE_FRONT_BIT) != 0
            && self.state.dynamic_stencil_ref_front != Some(p.value)
        {
            self.state.dynamic_stencil_ref_front = Some(p.value);
            changed = true;
        }
        if (p.face_mask & sys::VK_STENCIL_FACE_BACK_BIT) != 0
            && self.state.dynamic_stencil_ref_back != Some(p.value)
        {
            self.state.dynamic_stencil_ref_back = Some(p.value);
            changed = true;
        }
        if changed {
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_primitive_topology(&mut self, raw: u32) {
        let nv = Some(raw as sys::VkPrimitiveTopology);
        if self.state.dynamic_topology != nv {
            self.state.dynamic_topology = nv;
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_polygon_mode_ext(&mut self, raw: u32) {
        let nv = Some(raw as sys::VkPolygonMode);
        if self.state.dynamic_polygon_mode != nv {
            self.state.dynamic_polygon_mode = nv;
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_color_write_mask_ext(&mut self, p: CmdSetColorWriteMaskPayload) {
        let first = (p.first_attachment as usize).min(MAX_COLOR_ATTACHMENTS);
        let slots = &mut self.state.dynamic_color_write_masks[first..];
        let count = p.attachment_count as usize;
        for (slot, &mask) in slots.iter_mut().zip(&p.masks).take(count) {
            if *slot != Some(mask) {
                *slot = Some(mask);
                self.state.gfx_state_dirty = true;
            }
        }
    }

    #[inline]
    pub(super) fn exec_set_sample_mask_ext(&mut self, mask: u32) {
        if self.state.dynamic_sample_mask != Some(mask) {
            self.state.dynamic_sample_mask = Some(mask);
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_color_blend_enable_ext(&mut self, p: CmdSetColorBlendPayload<u8>) {
        let values = &p.values[..(p.attachment_count as usize).min(MAX_COLOR_ATTACHMENTS)];
        let slots = &mut self.state.dynamic_color_blend_enables;
        if store_attachment_range(slots, p.first_attachment, values) {
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_alpha_to_coverage_enable_ext(&mut self, raw: u32) {
        let nv = Some(raw != 0);
        if self.state.dynamic_alpha_to_coverage_enable != nv {
            self.state.dynamic_alpha_to_coverage_enable = nv;
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_alpha_to_one_enable_ext(&mut self, raw: u32) {
        let nv = Some(raw != 0);
        if self.state.dynamic_alpha_to_one_enable != nv {
            self.state.dynamic_alpha_to_one_enable = nv;
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_color_write_enable_ext(&mut self, p: CmdSetColorWriteEnablePayload) {
        let covered = ((1u32 << p.attachment_count.min(8)) - 1) as u8;
        let old = self.state.dynamic_color_write_disable;
        let new = (old & !covered) | (p.disable_mask as u8 & covered);
        if old != new {
            self.state.dynamic_color_write_disable = new;
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_logic_op_enable_ext(&mut self, raw: u32) {
        let nv = Some(raw != 0);
        if self.state.dynamic_logic_op_enable != nv {
            self.state.dynamic_logic_op_enable = nv;
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_color_blend_equation_ext(
        &mut self,
        p: &CmdSetColorBlendPayload<[u32; 6]>,
    ) {
        let values = &p.values[..(p.attachment_count as usize).min(MAX_COLOR_ATTACHMENTS)];
        let slots = &mut self.state.dynamic_color_blend_equations;
        if store_attachment_range(slots, p.first_attachment, values) {
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_depth_test_enable(&mut self, raw: u32) {
        let nv = Some(raw != 0);
        if self.state.dynamic_depth_test_enable != nv {
            self.state.dynamic_depth_test_enable = nv;
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_depth_write_enable(&mut self, raw: u32) {
        let nv = Some(raw != 0);
        if self.state.dynamic_depth_write_enable != nv {
            self.state.dynamic_depth_write_enable = nv;
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_sample_locations(&mut self, p: CmdSetSampleLocationsPayload) {
        let n = p.samples_per_pixel.clamp(1, 4) as u8;
        let coords = [
            (p.coords[0][0], p.coords[0][1]),
            (p.coords[1][0], p.coords[1][1]),
            (p.coords[2][0], p.coords[2][1]),
            (p.coords[3][0], p.coords[3][1]),
        ];
        let nv = Some(SampleLocations::from_f32(n, &coords[..n as usize]));
        if self.state.dynamic_sample_locations != nv {
            self.state.dynamic_sample_locations = nv;
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_depth_compare_op(&mut self, raw: u32) {
        let nv = Some(raw as sys::VkCompareOp);
        if self.state.dynamic_depth_compare_op != nv {
            self.state.dynamic_depth_compare_op = nv;
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_stencil_test_enable(&mut self, raw: u32) {
        let nv = Some(raw != 0);
        if self.state.dynamic_stencil_test_enable != nv {
            self.state.dynamic_stencil_test_enable = nv;
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_stencil_op(&mut self, p: CmdSetStencilOpPayload) {
        let ops = (
            p.fail_op as sys::VkStencilOp,
            p.pass_op as sys::VkStencilOp,
            p.depth_fail_op as sys::VkStencilOp,
            p.compare_op as sys::VkCompareOp,
        );
        let mut changed = false;
        if (p.face_mask & sys::VK_STENCIL_FACE_FRONT_BIT) != 0
            && self.state.dynamic_stencil_op_front != Some(ops)
        {
            self.state.dynamic_stencil_op_front = Some(ops);
            changed = true;
        }
        if (p.face_mask & sys::VK_STENCIL_FACE_BACK_BIT) != 0
            && self.state.dynamic_stencil_op_back != Some(ops)
        {
            self.state.dynamic_stencil_op_back = Some(ops);
            changed = true;
        }
        if changed {
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_logic_op(&mut self, raw: u32) {
        let nv = Some(raw as sys::VkLogicOp);
        if self.state.dynamic_logic_op != nv {
            self.state.dynamic_logic_op = nv;
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_depth_bounds_test_enable(&mut self, raw: u32) {
        let nv = Some(raw != 0);
        if self.state.dynamic_depth_bounds_test_enable != nv {
            self.state.dynamic_depth_bounds_test_enable = nv;
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_depth_bounds(&mut self, min: f32, max: f32) {
        let changed = match self.state.dynamic_depth_bounds {
            Some((old_min, old_max)) => {
                old_min.to_bits() != min.to_bits() || old_max.to_bits() != max.to_bits()
            }
            None => true,
        };
        if changed {
            self.state.dynamic_depth_bounds = Some((min, max));
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    pub(super) fn exec_set_vertex_input(&mut self, p: &CmdSetVertexInputPayload) {
        self.state.dynamic_vertex_bindings = [None; 16];
        let b_cnt = (p.binding_count as usize).min(16);
        for i in 0..b_cnt {
            let b = p.bindings[i];
            let slot = b.binding as usize;
            if slot < 16 {
                self.state.dynamic_vertex_bindings[slot] = Some(VertexBindingDesc {
                    binding: b.binding,
                    stride: b.stride,
                    input_rate: b.input_rate as sys::VkVertexInputRate,
                    divisor: b.divisor,
                });
                self.state.dynamic_vb_strides[slot] = Some(b.stride);
            }
        }
        self.state.dynamic_vertex_attrs = [None; 16];
        let a_cnt = (p.attr_count as usize).min(16);
        for i in 0..a_cnt {
            let a = p.attrs[i];
            self.state.dynamic_vertex_attrs[i] = Some(VertexAttrDesc {
                location: a.location,
                binding: a.binding,
                format: a.format as sys::VkFormat,
                offset: a.offset,
            });
        }
        self.state.dynamic_vertex_attr_count = a_cnt;
    }

    #[inline]
    pub(super) fn exec_bind_vertex_buffers(&mut self, p: &CmdBindVertexBuffersPayload) {
        let first = p.first_binding as usize;
        let count = (p.binding_count as usize).min(16usize.saturating_sub(first));
        for i in 0..count {
            let slot = first + i;
            let new_h = GenHandle(p.buffers[i]);
            let new_off = p.offsets[i];
            if self.state.bound_vb_handles[slot] != new_h
                || self.state.bound_vb_addrs[slot] != 0
                || self.state.bound_vb_offsets[slot] != new_off
                || self.state.bound_vb_sizes[slot] != u64::MAX
            {
                self.state.bound_vb_handles[slot] = new_h;
                self.state.bound_vb_addrs[slot] = 0;
                self.state.bound_vb_offsets[slot] = new_off;
                self.state.bound_vb_sizes[slot] = u64::MAX;
                self.state.vb_dirty_mask |= 1u16 << slot;
            }
        }
    }

    #[inline]
    pub(super) fn exec_bind_vertex_buffers2(&mut self, p: &CmdBindVertexBuffers2Payload) {
        let first = p.first_binding as usize;
        let count = (p.binding_count as usize).min(16usize.saturating_sub(first));
        for i in 0..count {
            let slot = first + i;
            let new_h = GenHandle(p.buffers[i]);
            let new_off = p.offsets[i];
            let new_sz = if p.has_sizes != 0 {
                p.sizes[i]
            } else {
                u64::MAX
            };
            if self.state.bound_vb_handles[slot] != new_h
                || self.state.bound_vb_addrs[slot] != 0
                || self.state.bound_vb_offsets[slot] != new_off
                || self.state.bound_vb_sizes[slot] != new_sz
            {
                self.state.bound_vb_handles[slot] = new_h;
                self.state.bound_vb_addrs[slot] = 0;
                self.state.bound_vb_offsets[slot] = new_off;
                self.state.bound_vb_sizes[slot] = new_sz;
                self.state.vb_dirty_mask |= 1u16 << slot;
            }
            if p.has_strides != 0 {
                let st = p.strides[i] as u32;
                self.state.dynamic_vb_strides[slot] = Some(st);
                if let Some(ref mut b) = self.state.dynamic_vertex_bindings[slot] {
                    b.stride = st;
                }
            }
        }
    }

    #[inline]
    pub(super) fn exec_bind_vertex_buffers3(&mut self, p: &CmdBindVertexBuffers3Payload) {
        let first = p.first_binding as usize;
        let count = (p.binding_count as usize).min(16usize.saturating_sub(first));
        for i in 0..count {
            let slot = first + i;
            let new_addr = p.addresses[i];
            let new_sz = p.sizes[i];
            if self.state.bound_vb_handles[slot] != GenHandle::NULL
                || self.state.bound_vb_addrs[slot] != new_addr
                || self.state.bound_vb_offsets[slot] != 0
                || self.state.bound_vb_sizes[slot] != new_sz
            {
                self.state.bound_vb_handles[slot] = GenHandle::NULL;
                self.state.bound_vb_addrs[slot] = new_addr;
                self.state.bound_vb_offsets[slot] = 0;
                self.state.bound_vb_sizes[slot] = new_sz;
                self.state.vb_dirty_mask |= 1u16 << slot;
            }
            if (p.set_stride_mask & (1u32 << i)) != 0 {
                let st = p.strides[i] as u32;
                self.state.dynamic_vb_strides[slot] = Some(st);
                if let Some(ref mut b) = self.state.dynamic_vertex_bindings[slot] {
                    b.stride = st;
                }
            }
        }
    }

    #[inline]
    pub(super) fn exec_bind_index_buffer(&mut self, p: CmdBindIndexBufferPayload) {
        let new_h = GenHandle(p.buffer);
        if self.state.bound_ib_handle != new_h
            || self.state.bound_ib_addr != 0
            || self.state.bound_ib_offset != p.offset
            || self.state.bound_ib_size != p.size
        {
            self.state.bound_ib_handle = new_h;
            self.state.bound_ib_addr = 0;
            self.state.bound_ib_offset = p.offset;
            self.state.bound_ib_size = p.size;
            self.state.ib_dirty = true;
        }
        self.state.bound_ib_type = p.index_type;
    }

    #[inline]
    pub(super) fn exec_bind_index_buffer3(&mut self, p: CmdBindIndexBuffer3Payload) {
        if self.state.bound_ib_handle != GenHandle::NULL
            || self.state.bound_ib_addr != p.address
            || self.state.bound_ib_offset != 0
            || self.state.bound_ib_size != p.size
        {
            self.state.bound_ib_handle = GenHandle::NULL;
            self.state.bound_ib_addr = p.address;
            self.state.bound_ib_offset = 0;
            self.state.bound_ib_size = p.size;
            self.state.ib_dirty = true;
        }
        self.state.bound_ib_type = p.index_type;
    }

    #[inline]
    pub(super) fn exec_execute_commands(&mut self, p: CmdExecuteCommandsPayload) {
        // Bound secondary CB nesting depth to prevent stack overflow on cyclic secondary CBs.
        if self.state.exec_cmd_depth >= 8 {
            return;
        }
        self.state.exec_cmd_depth += 1;
        let count = (p.count as usize).min(32);
        for i in 0..count {
            let chunk_ptr = p.cbs[i] as *const TokenChunk;
            if !chunk_ptr.is_null() {
                let sec_tokens = unsafe { &*chunk_ptr };
                execute_chunk_threaded(sec_tokens, self);
            }
        }
        self.state.exec_cmd_depth -= 1;
    }
}

impl TokenSink for CpTokenSink<'_> {
    fn on_token(&mut self, opcode: CmdOpcode, packet: TokenPacket<'_>) {
        match opcode {
            CmdOpcode::BindPipeline => {
                if let Some(p) = unsafe { packet.read_pod::<CmdBindPipelinePayload>() } {
                    self.exec_bind_pipeline(p);
                }
            }
            CmdOpcode::BindDescriptorSets => {
                if let Some(p) = unsafe { packet.read_pod::<CmdBindDescriptorSetsPayload>() } {
                    self.exec_bind_descriptor_sets(&p);
                }
            }
            CmdOpcode::BindDescriptorBuffersEXT => {
                if let Some(p) = unsafe { packet.read_pod::<CmdBindDescriptorBuffersPayload>() } {
                    self.exec_bind_descriptor_buffers(&p);
                }
            }
            CmdOpcode::SetDescriptorBufferOffsetsEXT
            | CmdOpcode::SetDescriptorBufferOffsets2EXT => {
                if let Some(p) =
                    unsafe { packet.read_pod::<CmdSetDescriptorBufferOffsetsPayload>() }
                {
                    self.exec_set_descriptor_buffer_offsets(&p);
                }
            }
            CmdOpcode::BindDescriptorBufferEmbeddedSamplersEXT
            | CmdOpcode::BindDescriptorBufferEmbeddedSamplers2EXT => {
                if let Some(p) =
                    unsafe { packet.read_pod::<CmdBindDescriptorBufferEmbeddedSamplersPayload>() }
                {
                    self.exec_bind_descriptor_buffer_embedded_samplers(&p);
                }
            }
            CmdOpcode::PushConstants => {
                if let Some(p) = unsafe { packet.read_pod::<CmdPushConstantsPayload>() } {
                    self.exec_push_constants(&p);
                }
            }
            CmdOpcode::PushDescriptorSet => {
                self.execute_push_descriptor_set(packet);
            }
            CmdOpcode::PipelineBarrier | CmdOpcode::PipelineBarrier2 => {
                if let Some(p) = unsafe { packet.read_pod::<CmdPipelineBarrierPayload>() } {
                    self.exec_pipeline_barrier(
                        opcode == CmdOpcode::PipelineBarrier2,
                        packet.header.flags,
                        p,
                    );
                }
            }
            CmdOpcode::CopyBuffer | CmdOpcode::CopyBuffer2 => {
                let prof_t0 = if crate::stats::profile_enabled() {
                    Some(Instant::now())
                } else {
                    None
                };
                if let Some(p) = unsafe { packet.read_pod::<CmdCopyBufferPayload>() } {
                    self.flush_and_wait_idle();
                    let src_h = GenHandle(p.src_buffer);
                    let dst_h = GenHandle(p.dst_buffer);
                    let guard = self.shared.pools.buffers.lock().unpoisoned();
                    if let (Some(src), Some(dst)) = (
                        guard.get(src_h.slot(), src_h.generation()),
                        guard.get(dst_h.slot(), dst_h.generation()),
                    ) {
                        if !src.bound_ptr.is_null() && !dst.bound_ptr.is_null() {
                            let max_src = src.bound_size.saturating_sub(p.src_offset);
                            let max_dst = dst.bound_size.saturating_sub(p.dst_offset);
                            let copy_len = p.size.min(max_src).min(max_dst) as usize;
                            if copy_len > 0 {
                                // Use `ptr::copy` (memmove) because two VkBuffers may alias the
                                // same VkDeviceMemory range.
                                unsafe {
                                    core::ptr::copy(
                                        src.bound_ptr.add(p.src_offset as usize),
                                        dst.bound_ptr.add(p.dst_offset as usize),
                                        copy_len,
                                    );
                                }
                            }
                        }
                    }
                }
                if let Some(t0) = prof_t0 {
                    crate::stats::PROF
                        .cp_copy_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    crate::stats::PROF
                        .cp_copy_calls
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
            CmdOpcode::FillBuffer => {
                if let Some(p) = unsafe { packet.read_pod::<CmdFillBufferPayload>() } {
                    self.flush_and_wait_idle();
                    let dst_h = GenHandle(p.dst_buffer);
                    let guard = self.shared.pools.buffers.lock().unpoisoned();
                    if let Some(dst) = guard.get(dst_h.slot(), dst_h.generation()) {
                        if !dst.bound_ptr.is_null() {
                            let avail = dst.bound_size.saturating_sub(p.dst_offset);
                            let bytes = if p.size == u64::MAX {
                                avail
                            } else {
                                p.size.min(avail)
                            };
                            let words = (bytes / 4) as usize;
                            if words > 0 {
                                unsafe {
                                    let ptr = dst.bound_ptr.add(p.dst_offset as usize) as *mut u32;
                                    for i in 0..words {
                                        ptr.add(i).write_unaligned(p.data);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            CmdOpcode::CopyImageToBuffer | CmdOpcode::CopyImageToBuffer2 => {
                if let Some(p) = unsafe { packet.read_pod::<CmdCopyImageToBufferPayload>() } {
                    self.flush_and_wait_idle();
                    let img_h = GenHandle(p.src_image);
                    let buf_h = GenHandle(p.dst_buffer);
                    let img_opt = {
                        let imgs = self.shared.pools.images.lock().unpoisoned();
                        imgs.get(img_h.slot(), img_h.generation()).copied()
                    };
                    let buf_opt = {
                        let bufs = self.shared.pools.buffers.lock().unpoisoned();
                        bufs.get(buf_h.slot(), buf_h.generation()).copied()
                    };
                    if let (Some(img), Some(dst)) = (img_opt, buf_opt) {
                        copy_image_to_buffer(&img, &dst, &p);
                    }
                }
            }
            CmdOpcode::CopyBufferToImage | CmdOpcode::CopyBufferToImage2 => {
                let prof_t0 = if crate::stats::profile_enabled() {
                    Some(Instant::now())
                } else {
                    None
                };
                if let Some(p) = unsafe { packet.read_pod::<CmdCopyBufferToImagePayload>() } {
                    self.flush_and_wait_idle();
                    let buf_h = GenHandle(p.src_buffer);
                    let img_h = GenHandle(p.dst_image);
                    let buf_opt = {
                        let bufs = self.shared.pools.buffers.lock().unpoisoned();
                        bufs.get(buf_h.slot(), buf_h.generation()).copied()
                    };
                    let img_opt = {
                        let imgs = self.shared.pools.images.lock().unpoisoned();
                        imgs.get(img_h.slot(), img_h.generation()).copied()
                    };
                    if let (Some(src), Some(dst)) = (buf_opt, img_opt) {
                        let t0 = if crate::stats::enabled() {
                            Some(Instant::now())
                        } else {
                            None
                        };
                        copy_buffer_to_image(&src, &dst, &p);
                        self.shared
                            .graphics_arena
                            .invalidate_tracked_ptr(dst.bound_ptr);
                        if dst.is_uncached_external {
                            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                        }
                        if let Some(t0) = t0 {
                            crate::stats::STATS.copy_b2i.fetch_add(1, Ordering::Relaxed);
                            crate::stats::STATS
                                .cp_copy_ns
                                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                    }
                }
                if let Some(t0) = prof_t0 {
                    crate::stats::PROF
                        .cp_copy_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    crate::stats::PROF
                        .cp_copy_calls
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
            CmdOpcode::CopyImage | CmdOpcode::CopyImage2 => {
                let prof_t0 = if crate::stats::profile_enabled() {
                    Some(Instant::now())
                } else {
                    None
                };
                if let Some(p) = unsafe { packet.read_pod::<CmdCopyImagePayload>() } {
                    self.flush_and_wait_idle();
                    let src_h = GenHandle(p.src_image);
                    let dst_h = GenHandle(p.dst_image);
                    let (src_opt, dst_opt) = {
                        let imgs = self.shared.pools.images.lock().unpoisoned();
                        (
                            imgs.get(src_h.slot(), src_h.generation()).copied(),
                            imgs.get(dst_h.slot(), dst_h.generation()).copied(),
                        )
                    };
                    if let (Some(src), Some(dst)) = (src_opt, dst_opt) {
                        copy_image(&src, &dst, &p);
                        self.shared
                            .graphics_arena
                            .invalidate_tracked_ptr(dst.bound_ptr);
                        if dst.is_uncached_external {
                            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                        }
                    }
                }
                if let Some(t0) = prof_t0 {
                    crate::stats::PROF
                        .cp_copy_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    crate::stats::PROF
                        .cp_copy_calls
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
            CmdOpcode::BlitImage | CmdOpcode::BlitImage2 => {
                if let Some(p) = unsafe { packet.read_pod::<CmdBlitImagePayload>() } {
                    self.flush_and_wait_idle();
                    let src_h = GenHandle(p.src_image);
                    let dst_h = GenHandle(p.dst_image);
                    let (src_opt, dst_opt) = {
                        let imgs = self.shared.pools.images.lock().unpoisoned();
                        (
                            imgs.get(src_h.slot(), src_h.generation()).copied(),
                            imgs.get(dst_h.slot(), dst_h.generation()).copied(),
                        )
                    };
                    if let (Some(src), Some(dst)) = (src_opt, dst_opt) {
                        let t0 = if crate::stats::enabled() || crate::stats::profile_enabled() {
                            Some(Instant::now())
                        } else {
                            None
                        };
                        #[cfg(feature = "workload-hist")]
                        {
                            let w =
                                (p.dst_offsets[1][0] - p.dst_offsets[0][0]).unsigned_abs() as u64;
                            let h =
                                (p.dst_offsets[1][1] - p.dst_offsets[0][1]).unsigned_abs() as u64;
                            let is_fast =
                                src.format == dst.format && is_cached_color_32_format(src.format);
                            vrooom_jit::hist::record_fb_op(
                                vrooom_jit::hist::FbOpKind::Blit,
                                if is_fast {
                                    vrooom_jit::hist::FbPath::BlitFast
                                } else {
                                    vrooom_jit::hist::FbPath::BlitGeneric
                                },
                                dst.format,
                                1,
                                (p.filter as u8) & 1,
                                dst.is_uncached_external,
                                false,
                                1,
                                w * h,
                            );
                        }
                        blit_image(&src, &dst, &p);
                        self.shared
                            .graphics_arena
                            .invalidate_tracked_ptr(dst.bound_ptr);
                        if dst.is_uncached_external {
                            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                        }
                        if let Some(t0) = t0 {
                            let elapsed = t0.elapsed().as_nanos() as u64;
                            if crate::stats::enabled() {
                                crate::stats::STATS.blits.fetch_add(1, Ordering::Relaxed);
                                crate::stats::STATS
                                    .cp_blit_ns
                                    .fetch_add(elapsed, Ordering::Relaxed);
                            }
                            if crate::stats::profile_enabled() {
                                crate::stats::record_blit_ns(
                                    src.format as u32,
                                    dst.format as u32,
                                    (p.src_offsets[1][0] - p.src_offsets[0][0]).abs(),
                                    (p.src_offsets[1][1] - p.src_offsets[0][1]).abs(),
                                    (p.dst_offsets[1][0] - p.dst_offsets[0][0]).abs(),
                                    (p.dst_offsets[1][1] - p.dst_offsets[0][1]).abs(),
                                    p.filter,
                                    elapsed,
                                );
                            }
                        }
                    }
                }
            }
            CmdOpcode::ResolveImage | CmdOpcode::ResolveImage2 => {
                let prof_t0 = if crate::stats::profile_enabled() {
                    Some(Instant::now())
                } else {
                    None
                };
                if let Some(p) = unsafe { packet.read_pod::<CmdResolveImagePayload>() } {
                    self.flush_and_wait_idle();
                    let src_h = GenHandle(p.src_image);
                    let dst_h = GenHandle(p.dst_image);
                    let (src_opt, dst_opt) = {
                        let imgs = self.shared.pools.images.lock().unpoisoned();
                        (
                            imgs.get(src_h.slot(), src_h.generation()).copied(),
                            imgs.get(dst_h.slot(), dst_h.generation()).copied(),
                        )
                    };
                    if let (Some(src), Some(dst)) = (src_opt, dst_opt) {
                        self.resolve_image_cmd_parallel(&src, &dst, &p);
                        self.shared
                            .graphics_arena
                            .invalidate_tracked_ptr(dst.bound_ptr);
                        if dst.is_uncached_external {
                            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                        }
                        if let Some(t0) = prof_t0 {
                            let el = t0.elapsed().as_nanos() as u64;
                            crate::stats::PROF
                                .cp_resolve_img_ns
                                .fetch_add(el, Ordering::Relaxed);
                            crate::stats::PROF
                                .cp_resolve_img_calls
                                .fetch_add(1, Ordering::Relaxed);
                            crate::stats::record_resolve_img_ns(
                                src.format as u32,
                                dst.format as u32,
                                src.samples,
                                p.extent[0] as usize,
                                p.extent[1] as usize,
                                el,
                            );
                        }
                    }
                }
            }
            CmdOpcode::UpdateBuffer => {
                if let Some(hdr) = unsafe { packet.read_pod::<CmdUpdateBufferHeader>() } {
                    self.flush_and_wait_idle();
                    let hdr_len = core::mem::size_of::<CmdUpdateBufferHeader>();
                    let data_len =
                        (hdr.data_size as usize).min(packet.payload.len().saturating_sub(hdr_len));
                    let dst_h = GenHandle(hdr.dst_buffer);
                    let guard = self.shared.pools.buffers.lock().unpoisoned();
                    if let Some(dst) = guard.get(dst_h.slot(), dst_h.generation()) {
                        if !dst.bound_ptr.is_null() && hdr.dst_offset <= dst.bound_size {
                            let avail = (dst.bound_size - hdr.dst_offset) as usize;
                            let copy_len = data_len.min(avail);
                            if copy_len > 0 {
                                unsafe {
                                    core::ptr::copy_nonoverlapping(
                                        packet.payload.as_ptr().add(hdr_len),
                                        dst.bound_ptr.add(hdr.dst_offset as usize),
                                        copy_len,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            CmdOpcode::CopyMemoryKHR => {
                if let Some(p) = unsafe { packet.read_pod::<CmdCopyMemoryPayload>() } {
                    self.flush_and_wait_idle();
                    if p.src_address != 0
                        && p.dst_address != 0
                        && p.size > 0
                        && vrooom_jit::validate_device_addr_range(p.src_address, p.size)
                        && vrooom_jit::validate_device_addr_range(p.dst_address, p.size)
                    {
                        unsafe {
                            core::ptr::copy(
                                p.src_address as *const u8,
                                p.dst_address as *mut u8,
                                p.size as usize,
                            );
                        }
                    }
                }
            }
            CmdOpcode::CopyMemoryToImageKHR => {
                if let Some(p) = unsafe { packet.read_pod::<CmdCopyMemoryImagePayload>() } {
                    self.flush_and_wait_idle();
                    if p.address != 0
                        && vrooom_jit::validate_device_addr_range(p.address, p.address_size)
                    {
                        let img_h = GenHandle(p.image);
                        let img_opt = {
                            let imgs = self.shared.pools.images.lock().unpoisoned();
                            imgs.get(img_h.slot(), img_h.generation()).copied()
                        };
                        if let Some(dst) = img_opt {
                            let synth_src = BufferState {
                                size: p.address_size,
                                usage: 0,
                                protected: false,
                                bound_ptr: p.address as *mut u8,
                                bound_size: p.address_size,
                            };
                            let b2i = CmdCopyBufferToImagePayload {
                                src_buffer: 0,
                                dst_image: p.image,
                                buffer_offset: 0,
                                buffer_row_length: p.row_length,
                                buffer_image_height: p.image_height,
                                image_offset: p.image_offset,
                                image_extent: p.image_extent,
                                mip_level: p.mip_level,
                                base_array_layer: p.base_array_layer,
                                layer_count: p.layer_count,
                                aspect_mask: p.aspect_mask,
                            };
                            copy_buffer_to_image(&synth_src, &dst, &b2i);
                            self.shared
                                .graphics_arena
                                .invalidate_tracked_ptr(dst.bound_ptr);
                            if dst.is_uncached_external {
                                vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                            }
                        }
                    }
                }
            }
            CmdOpcode::CopyImageToMemoryKHR => {
                if let Some(p) = unsafe { packet.read_pod::<CmdCopyMemoryImagePayload>() } {
                    self.flush_and_wait_idle();
                    if p.address != 0
                        && vrooom_jit::validate_device_addr_range(p.address, p.address_size)
                    {
                        let img_h = GenHandle(p.image);
                        let img_opt = {
                            let imgs = self.shared.pools.images.lock().unpoisoned();
                            imgs.get(img_h.slot(), img_h.generation()).copied()
                        };
                        if let Some(img) = img_opt {
                            let synth_dst = BufferState {
                                size: p.address_size,
                                usage: 0,
                                protected: false,
                                bound_ptr: p.address as *mut u8,
                                bound_size: p.address_size,
                            };
                            let i2b = CmdCopyImageToBufferPayload {
                                src_image: p.image,
                                dst_buffer: 0,
                                buffer_offset: 0,
                                buffer_row_length: p.row_length,
                                buffer_image_height: p.image_height,
                                image_offset: p.image_offset,
                                image_extent: p.image_extent,
                                mip_level: p.mip_level,
                                base_array_layer: p.base_array_layer,
                                layer_count: p.layer_count,
                                aspect_mask: p.aspect_mask,
                            };
                            copy_image_to_buffer(&img, &synth_dst, &i2b);
                        }
                    }
                }
            }
            CmdOpcode::UpdateMemoryKHR => {
                if let Some(hdr) = unsafe { packet.read_pod::<CmdUpdateMemoryHeader>() } {
                    self.flush_and_wait_idle();
                    let hdr_len = core::mem::size_of::<CmdUpdateMemoryHeader>();
                    let data_len = (hdr.data_size as usize)
                        .min(packet.payload.len().saturating_sub(hdr_len))
                        .min(hdr.dst_size as usize);
                    if hdr.dst_address != 0
                        && data_len > 0
                        && vrooom_jit::validate_device_addr_range(hdr.dst_address, data_len as u64)
                    {
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                packet.payload.as_ptr().add(hdr_len),
                                hdr.dst_address as *mut u8,
                                data_len,
                            );
                        }
                    }
                }
            }
            CmdOpcode::FillMemoryKHR => {
                if let Some(p) = unsafe { packet.read_pod::<CmdFillMemoryPayload>() } {
                    self.flush_and_wait_idle();
                    if p.dst_address != 0
                        && p.size != u64::MAX
                        && vrooom_jit::validate_device_addr_range(p.dst_address, p.size)
                    {
                        let words = (p.size / 4) as usize;
                        if words > 0 {
                            unsafe {
                                let ptr = p.dst_address as *mut u32;
                                for i in 0..words {
                                    ptr.add(i).write_unaligned(p.data);
                                }
                            }
                        }
                    }
                }
            }
            CmdOpcode::ClearColorImage => {
                if let Some(p) = unsafe { packet.read_pod::<CmdClearColorImagePayload>() } {
                    self.flush_and_wait_idle();
                    let img_h = GenHandle(p.image);
                    let img_opt = {
                        let imgs = self.shared.pools.images.lock().unpoisoned();
                        imgs.get(img_h.slot(), img_h.generation()).copied()
                    };
                    if let Some(img) = img_opt {
                        clear_color_image(&img, &p);
                        self.shared
                            .graphics_arena
                            .invalidate_tracked_ptr(img.bound_ptr);
                        if img.is_uncached_external {
                            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                        }
                    }
                }
            }
            CmdOpcode::ClearDepthStencilImage => {
                if let Some(p) = unsafe { packet.read_pod::<CmdClearDepthStencilImagePayload>() } {
                    self.flush_and_wait_idle();
                    let img_h = GenHandle(p.image);
                    let img_opt = {
                        let imgs = self.shared.pools.images.lock().unpoisoned();
                        imgs.get(img_h.slot(), img_h.generation()).copied()
                    };
                    if let Some(img) = img_opt {
                        clear_depth_stencil_image(&img, &p);
                        self.shared
                            .graphics_arena
                            .invalidate_tracked_ptr(img.bound_ptr);
                        if img.is_uncached_external {
                            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                        }
                    }
                }
            }
            CmdOpcode::ClearAttachments => {
                let prof_t0 = if crate::stats::profile_enabled() {
                    Some(Instant::now())
                } else {
                    None
                };
                if let Some(p) = unsafe { packet.read_pod::<CmdClearAttachmentsPayload>() } {
                    self.clear_attachments(p);
                    self.invalidate_gfx_state_slot();
                }
                if let Some(t0) = prof_t0 {
                    crate::stats::PROF
                        .cp_clear_att_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    crate::stats::PROF
                        .cp_clear_att_calls
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
            CmdOpcode::BeginRenderPass | CmdOpcode::BeginRenderPass2 => {
                let prof_t0 = if crate::stats::profile_enabled() {
                    Some(Instant::now())
                } else {
                    None
                };
                if let Some(p) = unsafe { packet.read_pod::<CmdBeginRenderPassPayload>() } {
                    let pod_sz = core::mem::size_of::<CmdBeginRenderPassPayload>();
                    let extra = if packet.payload.len() > pod_sz {
                        &packet.payload[pod_sz..]
                    } else {
                        &[]
                    };
                    self.begin_render_pass(p, extra);
                }
                if let Some(t0) = prof_t0 {
                    crate::stats::PROF
                        .cp_begin_rp_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    crate::stats::PROF
                        .cp_begin_rp_calls
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
            CmdOpcode::NextSubpass | CmdOpcode::NextSubpass2 => {
                self.advance_subpass();
            }
            CmdOpcode::BeginRendering => {
                let prof_t0 = if crate::stats::profile_enabled() {
                    Some(Instant::now())
                } else {
                    None
                };
                if let Some(p) = unsafe { packet.read_pod::<CmdBeginRenderingPayload>() } {
                    self.begin_rendering(p);
                }
                if let Some(t0) = prof_t0 {
                    crate::stats::PROF
                        .cp_begin_rp_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    crate::stats::PROF
                        .cp_begin_rp_calls
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
            CmdOpcode::EndRenderPass | CmdOpcode::EndRenderPass2 | CmdOpcode::EndRendering => {
                self.end_render_pass_or_rendering();
            }
            CmdOpcode::SetViewport => {
                if let Some(p) = unsafe { packet.read_pod::<CmdSetViewportPayload>() } {
                    self.exec_set_viewport(p);
                }
            }
            CmdOpcode::SetScissor => {
                if let Some(p) = unsafe { packet.read_pod::<CmdSetScissorPayload>() } {
                    self.exec_set_scissor(p);
                }
            }
            CmdOpcode::SetCullMode => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.state.dynamic_cull_mode = Some(vk_cull_mode_to_rast(raw));
                }
            }
            CmdOpcode::SetFrontFace => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.state.dynamic_front_face = Some(vk_front_face_to_rast(raw));
                }
            }
            CmdOpcode::SetBlendConstants => {
                if let Some(bc) = unsafe { packet.read_pod::<[f32; 4]>() } {
                    self.exec_set_blend_constants(bc);
                }
            }
            CmdOpcode::SetLineWidth => {
                if let Some(w) = unsafe { packet.read_pod::<f32>() } {
                    self.state.dynamic_line_width = Some(w);
                }
            }
            CmdOpcode::SetLineStipple => {
                if let Some(p) = unsafe { packet.read_pod::<CmdSetLineStipplePayload>() } {
                    self.exec_set_line_stipple(p);
                }
            }
            CmdOpcode::SetLineStippleEnableEXT => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.exec_set_line_stipple_enable(raw);
                }
            }
            CmdOpcode::SetRenderingAttachmentLocations => {
                if let Some(p) =
                    unsafe { packet.read_pod::<CmdSetRenderingAttachmentLocationsPayload>() }
                {
                    if self.state.gpu_work_dirty {
                        self.flush_and_wait_idle();
                    }
                    self.state.dynamic_color_att_locations = if p.has_locations != 0 {
                        Some(p.locations)
                    } else {
                        None
                    };
                    self.invalidate_gfx_state_slot();
                }
            }
            CmdOpcode::SetRenderingInputAttachmentIndices => {
                // Input attachment descriptors directly reference their VkImageView in VROOOM.
            }
            CmdOpcode::SetDepthBias => {
                if let Some(p) = unsafe { packet.read_pod::<CmdSetDepthBiasPayload>() } {
                    self.state.dynamic_depth_bias =
                        Some((p.constant_factor, p.clamp, p.slope_factor));
                }
            }
            CmdOpcode::SetStencilCompareMask => {
                if let Some(p) = unsafe { packet.read_pod::<CmdSetStencilFaceValPayload>() } {
                    self.exec_set_stencil_compare_mask(p);
                }
            }
            CmdOpcode::SetStencilWriteMask => {
                if let Some(p) = unsafe { packet.read_pod::<CmdSetStencilFaceValPayload>() } {
                    self.exec_set_stencil_write_mask(p);
                }
            }
            CmdOpcode::SetStencilReference => {
                if let Some(p) = unsafe { packet.read_pod::<CmdSetStencilFaceValPayload>() } {
                    self.exec_set_stencil_reference(p);
                }
            }
            CmdOpcode::SetPrimitiveTopology => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.exec_set_primitive_topology(raw);
                }
            }
            CmdOpcode::SetDepthTestEnable => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.exec_set_depth_test_enable(raw);
                }
            }
            CmdOpcode::SetDepthWriteEnable => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.exec_set_depth_write_enable(raw);
                }
            }
            CmdOpcode::SetSampleLocationsEXT => {
                if let Some(p) = unsafe { packet.read_pod::<CmdSetSampleLocationsPayload>() } {
                    self.exec_set_sample_locations(p);
                }
            }
            CmdOpcode::SetDepthCompareOp => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.exec_set_depth_compare_op(raw);
                }
            }
            CmdOpcode::SetStencilTestEnable => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.exec_set_stencil_test_enable(raw);
                }
            }
            CmdOpcode::SetStencilOp => {
                if let Some(p) = unsafe { packet.read_pod::<CmdSetStencilOpPayload>() } {
                    self.exec_set_stencil_op(p);
                }
            }
            CmdOpcode::SetRasterizerDiscardEnable => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.state.dynamic_rasterizer_discard_enable = Some(raw != 0);
                }
            }
            CmdOpcode::SetDepthBiasEnable => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.state.dynamic_depth_bias_enable = Some(raw != 0);
                }
            }
            CmdOpcode::SetDepthClampEnableEXT => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.state.dynamic_depth_clamp_enable = Some(raw != 0);
                }
            }
            CmdOpcode::SetPolygonModeEXT => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.exec_set_polygon_mode_ext(raw);
                }
            }
            CmdOpcode::SetSampleMaskEXT => {
                // SAFETY: `SetSampleMaskEXT` records a POD `u32` mask payload.
                if let Some(mask) = unsafe { packet.read_pod::<u32>() } {
                    self.exec_set_sample_mask_ext(mask);
                }
            }
            CmdOpcode::SetAlphaToCoverageEnableEXT => {
                // SAFETY: `SetAlphaToCoverageEnableEXT` records a POD `u32` boolean payload.
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.exec_set_alpha_to_coverage_enable_ext(raw);
                }
            }
            CmdOpcode::SetAlphaToOneEnableEXT => {
                // SAFETY: `SetAlphaToOneEnableEXT` records a POD `u32` boolean payload.
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.exec_set_alpha_to_one_enable_ext(raw);
                }
            }
            CmdOpcode::SetColorWriteMaskEXT => {
                // SAFETY: `SetColorWriteMaskEXT` records a POD `CmdSetColorWriteMaskPayload`.
                if let Some(p) = unsafe { packet.read_pod::<CmdSetColorWriteMaskPayload>() } {
                    self.exec_set_color_write_mask_ext(p);
                }
            }
            CmdOpcode::SetColorWriteEnableEXT => {
                // SAFETY: `SetColorWriteEnableEXT` records a POD `CmdSetColorWriteEnablePayload`.
                if let Some(p) = unsafe { packet.read_pod::<CmdSetColorWriteEnablePayload>() } {
                    self.exec_set_color_write_enable_ext(p);
                }
            }
            CmdOpcode::SetLogicOpEnableEXT => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.exec_set_logic_op_enable_ext(raw);
                }
            }
            CmdOpcode::SetColorBlendEnableEXT => {
                if let Some(p) = unsafe { packet.read_pod() } {
                    self.exec_set_color_blend_enable_ext(p);
                }
            }
            CmdOpcode::SetColorBlendEquationEXT => {
                if let Some(p) = unsafe { packet.read_pod() } {
                    self.exec_set_color_blend_equation_ext(&p);
                }
            }
            CmdOpcode::SetPrimitiveRestartEnable => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.state.dynamic_primitive_restart_enable = Some(raw != 0);
                }
            }
            CmdOpcode::SetLogicOpEXT => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.exec_set_logic_op(raw);
                }
            }
            CmdOpcode::SetDepthBoundsTestEnable => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.exec_set_depth_bounds_test_enable(raw);
                }
            }
            CmdOpcode::SetDepthBounds => {
                if let Some(p) = unsafe { packet.read_pod::<CmdSetDepthBoundsPayload>() } {
                    self.exec_set_depth_bounds(p.min_depth_bounds, p.max_depth_bounds);
                }
            }
            CmdOpcode::SetPatchControlPointsEXT => {}
            CmdOpcode::SetVertexInputEXT => {
                if let Some(p) = unsafe { packet.read_pod::<CmdSetVertexInputPayload>() } {
                    self.exec_set_vertex_input(&p);
                }
            }
            CmdOpcode::BindVertexBuffers => {
                if let Some(p) = unsafe { packet.read_pod::<CmdBindVertexBuffersPayload>() } {
                    self.exec_bind_vertex_buffers(&p);
                }
            }
            CmdOpcode::BindVertexBuffers2 => {
                if let Some(p) = unsafe { packet.read_pod::<CmdBindVertexBuffers2Payload>() } {
                    self.exec_bind_vertex_buffers2(&p);
                }
            }
            CmdOpcode::BindVertexBuffers3KHR => {
                if let Some(p) = unsafe { packet.read_pod::<CmdBindVertexBuffers3Payload>() } {
                    self.exec_bind_vertex_buffers3(&p);
                }
            }
            CmdOpcode::BindIndexBuffer | CmdOpcode::BindIndexBuffer2 => {
                if let Some(p) = unsafe { packet.read_pod::<CmdBindIndexBufferPayload>() } {
                    self.exec_bind_index_buffer(p);
                }
            }
            CmdOpcode::BindIndexBuffer3KHR => {
                if let Some(p) = unsafe { packet.read_pod::<CmdBindIndexBuffer3Payload>() } {
                    self.exec_bind_index_buffer3(p);
                }
            }
            CmdOpcode::Dispatch => {
                if let Some(p) = unsafe { packet.read_pod::<CmdDispatchPayload>() } {
                    self.dispatch_compute_base([0, 0, 0], p);
                }
            }
            CmdOpcode::DispatchBase => {
                if let Some(p) = unsafe { packet.read_pod::<CmdDispatchBasePayload>() } {
                    self.dispatch_compute_base(
                        [p.base_group_x, p.base_group_y, p.base_group_z],
                        CmdDispatchPayload {
                            group_count_x: p.group_count_x,
                            group_count_y: p.group_count_y,
                            group_count_z: p.group_count_z,
                        },
                    );
                }
            }
            CmdOpcode::DispatchIndirect => {
                if let Some(p) = unsafe { packet.read_pod::<CmdDispatchIndirectPayload>() } {
                    if self.state.async_mem_write_dirty {
                        self.flush_and_wait_idle();
                    }
                    let buf_h = GenHandle(p.buffer);
                    let cmd_opt = {
                        let bufs = self.shared.pools.buffers.lock().unpoisoned();
                        bufs.get(buf_h.slot(), buf_h.generation()).and_then(|b| {
                            if !b.bound_ptr.is_null() && p.offset.saturating_add(12) <= b.bound_size
                            {
                                let cmd = unsafe {
                                    core::ptr::read_unaligned(b.bound_ptr.add(p.offset as usize)
                                        as *const sys::VkDispatchIndirectCommand)
                                };
                                Some(cmd)
                            } else {
                                None
                            }
                        })
                    };
                    if let Some(cmd) = cmd_opt {
                        self.dispatch_compute_base(
                            [0, 0, 0],
                            CmdDispatchPayload {
                                group_count_x: cmd.x,
                                group_count_y: cmd.y,
                                group_count_z: cmd.z,
                            },
                        );
                    }
                }
            }
            CmdOpcode::DispatchIndirect2KHR => {
                if let Some(p) = unsafe { packet.read_pod::<CmdDispatchIndirect2Payload>() } {
                    if self.state.async_mem_write_dirty {
                        self.flush_and_wait_idle();
                    }
                    if p.address != 0
                        && p.size >= 12
                        && vrooom_jit::validate_device_addr_range(p.address, 12)
                    {
                        let cmd = unsafe {
                            core::ptr::read_unaligned(
                                p.address as *const sys::VkDispatchIndirectCommand,
                            )
                        };
                        self.dispatch_compute_base(
                            [0, 0, 0],
                            CmdDispatchPayload {
                                group_count_x: cmd.x,
                                group_count_y: cmd.y,
                                group_count_z: cmd.z,
                            },
                        );
                    }
                }
            }
            CmdOpcode::Draw => {
                if let Some(p) = unsafe { packet.read_pod::<CmdDrawPayload>() } {
                    self.execute_draw(
                        false,
                        p.vertex_count,
                        p.instance_count,
                        p.first_vertex,
                        0,
                        p.first_instance,
                        0,
                    );
                }
            }
            CmdOpcode::DrawIndexed => {
                if let Some(p) = unsafe { packet.read_pod::<CmdDrawIndexedPayload>() } {
                    self.execute_draw(
                        true,
                        p.index_count,
                        p.instance_count,
                        p.first_index,
                        p.vertex_offset,
                        p.first_instance,
                        0,
                    );
                }
            }
            CmdOpcode::DrawMultiEXT | CmdOpcode::DrawMultiIndexedEXT => {
                // SAFETY: `DrawMulti{,Indexed}EXT` records a POD `CmdDrawMultiPayload` header
                // followed by packed `CmdMultiDrawEntry` items validated by `p.entries(tail)`.
                if let Some(p) = unsafe { packet.read_pod::<CmdDrawMultiPayload>() } {
                    let tail = &packet.payload[core::mem::size_of::<CmdDrawMultiPayload>()..];
                    for (draw_index, e) in p.entries(tail) {
                        self.execute_draw(
                            opcode == CmdOpcode::DrawMultiIndexedEXT,
                            e.count,
                            p.instance_count,
                            e.first,
                            e.vertex_offset,
                            p.first_instance,
                            draw_index,
                        );
                    }
                }
            }
            CmdOpcode::DrawIndirect | CmdOpcode::DrawIndexedIndirect => {
                let indexed = opcode == CmdOpcode::DrawIndexedIndirect;
                if let Some(p) = unsafe { packet.read_pod::<CmdDrawIndirectPayload>() } {
                    self.execute_draw_indirect(indexed, p.buffer, p.offset, p.draw_count, p.stride);
                }
            }
            CmdOpcode::DrawIndirectCount | CmdOpcode::DrawIndexedIndirectCount => {
                let indexed = opcode == CmdOpcode::DrawIndexedIndirectCount;
                if let Some(p) = unsafe { packet.read_pod::<CmdDrawIndirectCountPayload>() } {
                    if self.state.async_mem_write_dirty {
                        self.flush_and_wait_idle();
                    }
                    let cnt_h = GenHandle(p.count_buffer);
                    let actual_count = {
                        let bufs = self.shared.pools.buffers.lock().unpoisoned();
                        bufs.get(cnt_h.slot(), cnt_h.generation())
                            .and_then(|b| {
                                if !b.bound_ptr.is_null()
                                    && p.count_buffer_offset.saturating_add(4) <= b.bound_size
                                {
                                    Some(unsafe {
                                        core::ptr::read_unaligned(
                                            b.bound_ptr.add(p.count_buffer_offset as usize)
                                                as *const u32,
                                        )
                                    })
                                } else {
                                    None
                                }
                            })
                            .unwrap_or(0)
                            .min(p.max_draw_count)
                    };
                    self.execute_draw_indirect(indexed, p.buffer, p.offset, actual_count, p.stride);
                }
            }
            CmdOpcode::DrawIndirect2KHR | CmdOpcode::DrawIndexedIndirect2KHR => {
                let indexed = opcode == CmdOpcode::DrawIndexedIndirect2KHR;
                if let Some(p) = unsafe { packet.read_pod::<CmdDrawIndirect2Payload>() } {
                    if p.draw_count > 0
                        && p.address != 0
                        && vrooom_jit::validate_device_addr_range(p.address, p.size)
                    {
                        if self.state.async_mem_write_dirty {
                            self.flush_and_wait_idle();
                        }
                        self.execute_draw_indirect_ptr(
                            indexed,
                            p.address as *const u8,
                            p.size,
                            0,
                            p.draw_count,
                            p.stride,
                        );
                    }
                }
            }
            CmdOpcode::DrawIndirectCount2KHR | CmdOpcode::DrawIndexedIndirectCount2KHR => {
                let indexed = opcode == CmdOpcode::DrawIndexedIndirectCount2KHR;
                if let Some(p) = unsafe { packet.read_pod::<CmdDrawIndirectCount2Payload>() } {
                    if self.state.async_mem_write_dirty {
                        self.flush_and_wait_idle();
                    }
                    let actual_count = if p.count_address != 0
                        && p.count_size >= 4
                        && vrooom_jit::validate_device_addr_range(p.count_address, 4)
                    {
                        unsafe { core::ptr::read_unaligned(p.count_address as *const u32) }
                            .min(p.max_draw_count)
                    } else {
                        0
                    };
                    if actual_count > 0
                        && p.address != 0
                        && vrooom_jit::validate_device_addr_range(p.address, p.size)
                    {
                        self.execute_draw_indirect_ptr(
                            indexed,
                            p.address as *const u8,
                            p.size,
                            0,
                            actual_count,
                            p.stride,
                        );
                    }
                }
            }
            CmdOpcode::BindTransformFeedbackBuffersEXT
            | CmdOpcode::BindTransformFeedbackBuffers2EXT => {
                if let Some(p) =
                    unsafe { packet.read_pod::<CmdBindTransformFeedbackBuffersPayload>() }
                {
                    let first = p.first_binding as usize;
                    let count = (p.binding_count as usize).min(4usize.saturating_sub(first));
                    let bufs = if p.is_addr == 0 {
                        Some(self.shared.pools.buffers.lock().unpoisoned())
                    } else {
                        None
                    };
                    for i in 0..count {
                        let slot = first + i;
                        let mut ptr = core::ptr::null_mut();
                        let mut sz = 0u64;
                        if p.is_addr != 0 {
                            let addr = p.buffers_or_addrs[i];
                            let req_sz = p.sizes[i];
                            if addr != 0 && vrooom_jit::validate_device_addr_range(addr, req_sz) {
                                ptr = addr as *mut u8;
                                sz = req_sz;
                            }
                        } else if let Some(ref guard) = bufs {
                            let h = GenHandle(p.buffers_or_addrs[i]);
                            if h.matches_kind(HandleKind::Buffer) {
                                if let Some(b) = guard.get(h.slot(), h.generation()) {
                                    let off = p.offsets[i];
                                    if !b.bound_ptr.is_null() && off <= b.bound_size {
                                        let avail = b.bound_size - off;
                                        let req = p.sizes[i];
                                        ptr = unsafe { b.bound_ptr.add(off as usize) };
                                        sz = if req == u64::MAX {
                                            avail
                                        } else {
                                            avail.min(req)
                                        };
                                    }
                                }
                            }
                        }
                        self.state.xfb_ptrs[slot] = ptr;
                        self.state.xfb_sizes[slot] = sz;
                        self.state.xfb_cursors[slot] = 0;
                    }
                }
            }
            CmdOpcode::BeginTransformFeedbackEXT | CmdOpcode::BeginTransformFeedback2EXT => {
                if let Some(p) = unsafe { packet.read_pod::<CmdTransformFeedbackCounterPayload>() }
                {
                    if self.state.async_mem_write_dirty {
                        self.flush_and_wait_idle();
                    }
                    self.state.xfb_cursors = [0; 4];
                    let first = p.first_counter as usize;
                    let count = (p.counter_count as usize).min(4usize.saturating_sub(first));
                    if count > 0 {
                        let bufs = if p.is_addr == 0 {
                            Some(self.shared.pools.buffers.lock().unpoisoned())
                        } else {
                            None
                        };
                        for i in 0..count {
                            let slot = first + i;
                            let val = if p.is_addr != 0 {
                                let addr = p.buffers_or_addrs[i];
                                if addr != 0 && vrooom_jit::validate_device_addr_range(addr, 4) {
                                    unsafe { core::ptr::read_unaligned(addr as *const u32) }
                                } else {
                                    0
                                }
                            } else if let Some(ref guard) = bufs {
                                let h = GenHandle(p.buffers_or_addrs[i]);
                                if h.matches_kind(HandleKind::Buffer) {
                                    guard
                                        .get(h.slot(), h.generation())
                                        .and_then(|b| {
                                            let off = p.offsets[i];
                                            if !b.bound_ptr.is_null()
                                                && off.saturating_add(4) <= b.bound_size
                                            {
                                                Some(unsafe {
                                                    core::ptr::read_unaligned(
                                                        b.bound_ptr.add(off as usize) as *const u32,
                                                    )
                                                })
                                            } else {
                                                None
                                            }
                                        })
                                        .unwrap_or(0)
                                } else {
                                    0
                                }
                            } else {
                                0
                            };
                            self.state.xfb_cursors[slot] = val as u64;
                        }
                    }
                    self.state.xfb_active = true;
                }
            }
            CmdOpcode::EndTransformFeedbackEXT | CmdOpcode::EndTransformFeedback2EXT => {
                if let Some(p) = unsafe { packet.read_pod::<CmdTransformFeedbackCounterPayload>() }
                {
                    self.flush_and_wait_idle();
                    let first = p.first_counter as usize;
                    let count = (p.counter_count as usize).min(4usize.saturating_sub(first));
                    if count > 0 {
                        let bufs = if p.is_addr == 0 {
                            Some(self.shared.pools.buffers.lock().unpoisoned())
                        } else {
                            None
                        };
                        for i in 0..count {
                            let slot = first + i;
                            let val = self.state.xfb_cursors[slot] as u32;
                            if p.is_addr != 0 {
                                let addr = p.buffers_or_addrs[i];
                                if addr != 0 && vrooom_jit::validate_device_addr_range(addr, 4) {
                                    unsafe {
                                        core::ptr::write_unaligned(addr as *mut u32, val);
                                    }
                                }
                            } else if let Some(ref guard) = bufs {
                                let h = GenHandle(p.buffers_or_addrs[i]);
                                if h.matches_kind(HandleKind::Buffer) {
                                    if let Some(b) = guard.get(h.slot(), h.generation()) {
                                        let off = p.offsets[i];
                                        if !b.bound_ptr.is_null()
                                            && off.saturating_add(4) <= b.bound_size
                                        {
                                            unsafe {
                                                core::ptr::write_unaligned(
                                                    b.bound_ptr.add(off as usize) as *mut u32,
                                                    val,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    self.state.xfb_active = false;
                }
            }
            CmdOpcode::DrawIndirectByteCountEXT | CmdOpcode::DrawIndirectByteCount2EXT => {
                if let Some(p) = unsafe { packet.read_pod::<CmdDrawIndirectByteCountPayload>() } {
                    if self.state.async_mem_write_dirty {
                        self.flush_and_wait_idle();
                    }
                    let counter_val: u32 = if p.is_addr != 0 {
                        if p.buffer_or_addr != 0
                            && vrooom_jit::validate_device_addr_range(p.buffer_or_addr, 4)
                        {
                            unsafe { core::ptr::read_unaligned(p.buffer_or_addr as *const u32) }
                        } else {
                            0
                        }
                    } else {
                        let h = GenHandle(p.buffer_or_addr);
                        let bufs = self.shared.pools.buffers.lock().unpoisoned();
                        if h.matches_kind(HandleKind::Buffer) {
                            bufs.get(h.slot(), h.generation())
                                .and_then(|b| {
                                    if !b.bound_ptr.is_null()
                                        && p.buffer_offset.saturating_add(4) <= b.bound_size
                                    {
                                        Some(unsafe {
                                            core::ptr::read_unaligned(
                                                b.bound_ptr.add(p.buffer_offset as usize)
                                                    as *const u32,
                                            )
                                        })
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or(0)
                        } else {
                            0
                        }
                    };
                    let vcount = if counter_val > p.counter_offset && p.vertex_stride > 0 {
                        (counter_val - p.counter_offset) / p.vertex_stride
                    } else {
                        0
                    };
                    if vcount > 0 && p.instance_count > 0 {
                        self.execute_draw(
                            false,
                            vcount,
                            p.instance_count,
                            0,
                            0,
                            p.first_instance,
                            0,
                        );
                    }
                }
            }
            CmdOpcode::ExecuteCommands => {
                if let Some(p) = unsafe { packet.read_pod::<CmdExecuteCommandsPayload>() } {
                    self.exec_execute_commands(p);
                }
            }
            CmdOpcode::ResetQueryPool => {
                if let Some(p) = unsafe { packet.read_pod::<CmdQueryPayload>() } {
                    self.flush_and_wait_idle();
                    let h = GenHandle(p.query_pool);
                    if h.matches_kind(HandleKind::QueryPool) {
                        let qp_opt = {
                            let guard = self.shared.pools.query_pools.lock().unpoisoned();
                            guard.get(h.slot(), h.generation()).cloned()
                        };
                        if let Some(qp) = qp_opt {
                            qp.reset(p.first_query, p.query_count);
                        }
                    }
                }
            }
            CmdOpcode::BeginQuery | CmdOpcode::BeginQueryIndexedEXT => {
                if let Some(p) = unsafe { packet.read_pod::<CmdQueryPayload>() } {
                    self.flush_and_wait_idle();
                    let h = GenHandle(p.query_pool);
                    if h.matches_kind(HandleKind::QueryPool) {
                        let qp_opt = {
                            let guard = self.shared.pools.query_pools.lock().unpoisoned();
                            guard.get(h.slot(), h.generation()).cloned()
                        };
                        if let Some(qp) = qp_opt {
                            let idx = p.first_query as usize;
                            let view_cnt = self.state.active_view_mask.count_ones().max(1);
                            if idx < qp.available.len() {
                                qp.reset(p.first_query, view_cnt);
                                match qp.query_type {
                                    sys::VK_QUERY_TYPE_OCCLUSION => {
                                        self.state.active_occlusion_query =
                                            Some((qp, p.first_query));
                                        self.state.gfx_state_dirty = true;
                                    }
                                    sys::VK_QUERY_TYPE_PIPELINE_STATISTICS => {
                                        self.state.active_pipe_stats_query =
                                            Some((qp, p.first_query));
                                        self.state.gfx_state_dirty = true;
                                    }
                                    sys::VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT => {
                                        let stream = p.index as usize;
                                        if stream < 4 {
                                            self.state.active_prim_gen_queries[stream] =
                                                Some((qp, p.first_query));
                                        }
                                    }
                                    sys::VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT => {
                                        let stream = p.index as usize;
                                        if stream < 4 {
                                            self.state.active_xfb_queries[stream] =
                                                Some((qp, p.first_query));
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            }
            CmdOpcode::EndQuery | CmdOpcode::EndQueryIndexedEXT => {
                if let Some(p) = unsafe { packet.read_pod::<CmdQueryPayload>() } {
                    self.flush_and_wait_idle();
                    let h = GenHandle(p.query_pool);
                    if h.matches_kind(HandleKind::QueryPool) {
                        let qp_opt = {
                            let guard = self.shared.pools.query_pools.lock().unpoisoned();
                            guard.get(h.slot(), h.generation()).cloned()
                        };
                        if let Some(qp) = qp_opt {
                            let idx = p.first_query as usize;
                            let view_cnt = self.state.active_view_mask.count_ones().max(1) as usize;
                            for k in 0..view_cnt {
                                if idx + k < qp.available.len() {
                                    qp.available[idx + k].store(true, Ordering::Release);
                                }
                            }
                            match qp.query_type {
                                sys::VK_QUERY_TYPE_OCCLUSION => {
                                    self.state.active_occlusion_query = None;
                                    self.state.gfx_state_dirty = true;
                                }
                                sys::VK_QUERY_TYPE_PIPELINE_STATISTICS => {
                                    self.state.active_pipe_stats_query = None;
                                    self.state.gfx_state_dirty = true;
                                }
                                sys::VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT => {
                                    let stream = p.index as usize;
                                    if stream < 4 {
                                        self.state.active_prim_gen_queries[stream] = None;
                                    }
                                }
                                sys::VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT => {
                                    let stream = p.index as usize;
                                    if stream < 4 {
                                        self.state.active_xfb_queries[stream] = None;
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            CmdOpcode::WriteTimestamp | CmdOpcode::WriteTimestamp2 => {
                if let Some(p) = unsafe { packet.read_pod::<CmdQueryPayload>() } {
                    self.flush_and_wait_idle();
                    let h = GenHandle(p.query_pool);
                    if h.matches_kind(HandleKind::QueryPool) {
                        let qp_opt = {
                            let guard = self.shared.pools.query_pools.lock().unpoisoned();
                            guard.get(h.slot(), h.generation()).cloned()
                        };
                        if let Some(qp) = qp_opt {
                            let idx = p.first_query as usize;
                            let view_cnt = self.state.active_view_mask.count_ones().max(1) as usize;
                            let ns = self.shared.clock_origin.elapsed().as_nanos() as u64;
                            for k in 0..view_cnt {
                                let q = idx + k;
                                if q < qp.available.len() && q < qp.values.len() {
                                    qp.values[q].store(ns, Ordering::Release);
                                    qp.available[q].store(true, Ordering::Release);
                                }
                            }
                        }
                    }
                }
            }
            CmdOpcode::CopyQueryPoolResults => {
                if let Some(p) = unsafe { packet.read_pod::<CmdCopyQueryPoolResultsPayload>() } {
                    self.flush_and_wait_idle();
                    let qh = GenHandle(p.query_pool);
                    let bh = GenHandle(p.dst_buffer);
                    if qh.matches_kind(HandleKind::QueryPool) && bh.matches_kind(HandleKind::Buffer)
                    {
                        let qp_opt = {
                            let guard = self.shared.pools.query_pools.lock().unpoisoned();
                            guard.get(qh.slot(), qh.generation()).cloned()
                        };
                        let buf_opt = {
                            let guard = self.shared.pools.buffers.lock().unpoisoned();
                            guard.get(bh.slot(), bh.generation()).copied()
                        };
                        if let (Some(qp), Some(buf)) = (qp_opt, buf_opt) {
                            if !buf.bound_ptr.is_null() && p.dst_offset <= buf.bound_size {
                                let dst_ptr = unsafe { buf.bound_ptr.add(p.dst_offset as usize) };
                                let dst_size = (buf.bound_size - p.dst_offset) as usize;
                                let _ = qp.write_results(
                                    p.first_query,
                                    p.query_count,
                                    dst_ptr,
                                    dst_size,
                                    p.stride,
                                    p.flags,
                                );
                            }
                        }
                    }
                }
            }
            CmdOpcode::CopyQueryPoolResultsToMemoryKHR => {
                if let Some(p) =
                    unsafe { packet.read_pod::<CmdCopyQueryPoolResultsToMemoryPayload>() }
                {
                    self.flush_and_wait_idle();
                    let qh = GenHandle(p.query_pool);
                    if qh.matches_kind(HandleKind::QueryPool)
                        && p.dst_address != 0
                        && vrooom_jit::validate_device_addr_range(p.dst_address, p.dst_size)
                    {
                        let qp_opt = {
                            let guard = self.shared.pools.query_pools.lock().unpoisoned();
                            guard.get(qh.slot(), qh.generation()).cloned()
                        };
                        if let Some(qp) = qp_opt {
                            let _ = qp.write_results(
                                p.first_query,
                                p.query_count,
                                p.dst_address as *mut u8,
                                p.dst_size as usize,
                                p.stride,
                                p.flags,
                            );
                        }
                    }
                }
            }
            CmdOpcode::SetEvent | CmdOpcode::SetEvent2 => {
                if let Some(p) = unsafe { packet.read_pod::<CmdEventPayload>() } {
                    self.flush_and_wait_idle();
                    let h = GenHandle(p.event);
                    if h.matches_kind(HandleKind::Event) {
                        let ev_opt = {
                            let guard = self.shared.pools.events.lock().unpoisoned();
                            guard.get(h.slot(), h.generation()).cloned()
                        };
                        if let Some(ev) = ev_opt {
                            ev.set();
                        }
                    }
                }
            }
            CmdOpcode::ResetEvent | CmdOpcode::ResetEvent2 => {
                if let Some(p) = unsafe { packet.read_pod::<CmdEventPayload>() } {
                    self.flush_and_wait_idle();
                    let h = GenHandle(p.event);
                    if h.matches_kind(HandleKind::Event) {
                        let ev_opt = {
                            let guard = self.shared.pools.events.lock().unpoisoned();
                            guard.get(h.slot(), h.generation()).cloned()
                        };
                        if let Some(ev) = ev_opt {
                            ev.reset();
                        }
                    }
                }
            }
            CmdOpcode::BuildAccelerationStructuresKHR
            | CmdOpcode::BuildAccelerationStructuresIndirectKHR
            | CmdOpcode::CopyAccelerationStructureKHR
            | CmdOpcode::CopyAccelerationStructureToMemoryKHR
            | CmdOpcode::CopyMemoryToAccelerationStructureKHR
            | CmdOpcode::WriteAccelerationStructuresPropertiesKHR => {
                if let Some(p) = unsafe { packet.read_pod::<CmdAsJobPayload>() } {
                    if self.state.gpu_work_dirty {
                        self.flush_and_wait_idle();
                    }
                    if p.job_ptr != 0 {
                        let job = unsafe { &*(p.job_ptr as *const AsCmdJob) };
                        execute_as_cmd_job(&self.shared.pools, job);
                    }
                }
            }
            CmdOpcode::WaitEvents | CmdOpcode::WaitEvents2 => {
                if let Some(p) = unsafe { packet.read_pod::<CmdWaitEventsPayload>() } {
                    self.flush_and_wait_idle();
                    let in_pass =
                        self.state.active_color_count > 0 || !self.state.active_depth.ptr.is_null();
                    if in_pass {
                        // Replicate packed MSAA tiles BEFORE pumping another queue, since a
                        // pumped graphics pass on another queue overwrites shared arena trackers.
                        let cur_ep = self.shared.graphics_arena.current_track_epoch();
                        if self.state.active_color_count > 0
                            && self.state.active_colors[0].samples > 1
                            && self.state.active_color0_discard_on_end
                            && is_cached_color_32_format(self.state.active_colors[0].format)
                            && self.shared.graphics_arena.color_packed.matches_owner(
                                &self.state.active_colors[0],
                                self.state.render_area,
                                cur_ep,
                            )
                        {
                            unsafe {
                                replicate_packed_tiles_msaa4(
                                    &self.state.active_colors[0],
                                    self.state.render_area,
                                    &self.shared.graphics_arena.color_packed,
                                );
                            }
                        }
                        if !self.state.active_depth.ptr.is_null()
                            && self.state.active_depth.samples > 1
                            && self.state.active_depth_discard_on_end
                            && self.shared.graphics_arena.depth_packed.matches_owner(
                                &self.state.active_depth,
                                self.state.render_area,
                                cur_ep,
                            )
                        {
                            unsafe {
                                replicate_packed_tiles_msaa4(
                                    &self.state.active_depth,
                                    self.state.render_area,
                                    &self.shared.graphics_arena.depth_packed,
                                );
                            }
                        }
                    }
                    let count = (p.event_count as usize).min(16);
                    let mut pumped_any = false;
                    for i in 0..count {
                        let h = GenHandle(p.events[i]);
                        if h.matches_kind(HandleKind::Event) {
                            let ev_opt = {
                                let guard = self.shared.pools.events.lock().unpoisoned();
                                guard.get(h.slot(), h.generation()).cloned()
                            };
                            if let Some(ev) = ev_opt {
                                while !ev.is_set() && !self.shared.shutdown.load(Ordering::Acquire)
                                {
                                    let progressed = self
                                        .pump_other_queues
                                        .as_deref_mut()
                                        .is_some_and(|pump| pump());
                                    if progressed {
                                        pumped_any = true;
                                        continue;
                                    }
                                    let _ = ev.wait_timeout_until_set(
                                        &self.shared.shutdown,
                                        Duration::from_micros(250),
                                    );
                                }
                            }
                        }
                    }
                    if pumped_any {
                        // Another queue executed while we waited; re-sync cached CP ring slots,
                        // epochs, and active render-pass arena trackers before resuming.
                        self.invalidate_gfx_state_slot();
                        self.state.next_state_slot = 0;
                        self.state.next_gfx_state_slot = 0;
                        self.state.cached_desc_epoch = 0;
                        self.state.cached_buf_epoch = 0;
                        let cur_mfe = self.shared.mem_free_epoch.load(Ordering::Acquire);
                        if cur_mfe != self.state.cached_mem_free_epoch {
                            self.state.invalidate_cached_raw_ptrs(cur_mfe);
                        }
                        if in_pass {
                            let cur_ep = self.shared.graphics_arena.current_track_epoch();
                            let area = self.state.render_area;
                            let single_layer = self.state.active_fb_layers == 1
                                && self.state.active_view_mask == 0;
                            let (c0_aliased, ds_aliased) = self.packed_attachment_aliasing();
                            self.state.active_subpass_inputs_use_dirty_mask = false;
                            self.shared.graphics_arena.subpass_dirty.invalidate_all();
                            self.shared.graphics_arena.stencil_dirty.invalidate_all();
                            if !self.state.active_depth.ptr.is_null() {
                                self.shared.graphics_arena.hiz.reset_area(
                                    area,
                                    f32::NEG_INFINITY,
                                    f32::INFINITY,
                                );
                                if single_layer && !ds_aliased {
                                    self.shared.graphics_arena.hiz.set_owner(
                                        &self.state.active_depth,
                                        area,
                                        cur_ep,
                                    );
                                } else {
                                    self.shared.graphics_arena.hiz.invalidate_all();
                                }
                                if self.state.active_depth.samples > 1 {
                                    let ds = &self.state.active_depth;
                                    self.shared
                                        .graphics_arena
                                        .depth_packed
                                        .reset_area(area, ds.width, ds.height, 0);
                                    if single_layer && !ds_aliased {
                                        self.shared
                                            .graphics_arena
                                            .depth_packed
                                            .set_owner(ds, area, cur_ep);
                                    } else {
                                        self.shared.graphics_arena.depth_packed.invalidate_all();
                                    }
                                }
                            }
                            if self.state.active_color_count > 0
                                && self.state.active_colors[0].samples > 1
                                && is_cached_color_32_format(self.state.active_colors[0].format)
                            {
                                let c0 = &self.state.active_colors[0];
                                self.shared
                                    .graphics_arena
                                    .color_packed
                                    .reset_area(area, c0.width, c0.height, 0);
                                if single_layer && !c0_aliased {
                                    self.shared
                                        .graphics_arena
                                        .color_packed
                                        .set_owner(c0, area, cur_ep);
                                } else {
                                    self.shared.graphics_arena.color_packed.invalidate_all();
                                }
                            }
                            self.shared.graphics_arena.screen_cache.clear_overflow();
                            self.shared
                                .graphics_arena
                                .screen_cache
                                .set_pass_active(self.state.active_has_uncached_rt);
                        }
                    }
                    vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                }
            }
            CmdOpcode::BeginDebugUtilsLabelEXT => {
                if let Some(p) = unsafe { packet.read_pod::<CmdDebugUtilsLabelPayload>() } {
                    if self.state.debug_label_depth < 64 {
                        self.state.debug_label_depth += 1;
                        crate::perfetto::begin_debug_label(
                            crate::perfetto::Category::Cp,
                            p.name_str(),
                        );
                    }
                }
            }
            CmdOpcode::EndDebugUtilsLabelEXT => {
                if self.state.debug_label_depth > 0 {
                    self.state.debug_label_depth -= 1;
                    crate::perfetto::end_debug_label(crate::perfetto::Category::Cp);
                }
            }
            CmdOpcode::InsertDebugUtilsLabelEXT => {
                if let Some(p) = unsafe { packet.read_pod::<CmdDebugUtilsLabelPayload>() } {
                    crate::perfetto::insert_debug_label(
                        crate::perfetto::Category::Cp,
                        p.name_str(),
                    );
                }
            }
            _ => {}
        }
    }
}
