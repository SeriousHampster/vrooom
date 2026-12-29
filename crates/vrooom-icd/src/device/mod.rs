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

//! Per-device fixed-size pools, zero-alloc compute & graphics wave arenas,
//! Command Processor token interpreter, and worker-pool executor for VROOOM.
//!
//! ## Module Map
//! - [`mod.rs`](self): Device constants, `VrooomQueue`, `DeviceMemoryReportCallback`, `VrooomDevice`
//!   lifecycle (`new` / `Drop` / worker pool), and unit tests.
//! - [`sync`]: Page-size helpers, `FenceState` (with memfd), `WakeNotify`, `SemaphoreState`
//!   (binary & timeline memfd), `EventState`, and `QueryPoolState`.
//! - [`resources`]: `CommandPoolState`, `DeviceMemoryState` (udmabuf/AHB), `BufferState`,
//!   `ShaderModuleState`, `SamplerState`, descriptor layouts/pools/sets/templates, and `PipelineState`.
//! - [`compute_rt`]: Fixed-size `ComputeArena`, `DevicePools`, `DeferredOperationState`,
//!   `AccelerationStructureState`, and ray-tracing `AsCmdJob` execution.
//! - [`cp_sink`]: `VrooomCommandBuffer`, `SubmitPacket`, `CpShared`, `CpState`, `CpTokenSink`,
//!   and `impl TokenSink for CpTokenSink`.
//! - [`cp_threaded`]: Direct-threaded command buffer interpreter (`execute_chunk_threaded`,
//!   `cp_cmd_*`) and MSAA4/attachment helpers.
//! - [`cp_renderpass`]: Render pass / dynamic rendering begin/subpass/resolve/clear and parallel
//!   transfers (`begin_render_pass`, `begin_rendering`, `clear_attachments`, `resolve_active_subpass`).
//! - [`cp_desc`]: Push descriptors, `populate_descriptor_table`, vertex input resolution,
//!   render pass end, and triangle/quad submission helpers.
//! - [`cp_draw`]: `execute_draw` and `execute_draw_one_view` (VS/clip/setup/binning + parallel shards).
//! - [`cp_gs_compute`]: Geometry shader execution, transform feedback, indirect draws, and compute dispatch.

mod compute_rt;
mod cp_desc;
mod cp_draw;
mod cp_gs_compute;
mod cp_renderpass;
mod cp_sink;
mod cp_threaded;
mod resources;
mod sync;

pub use self::compute_rt::*;
pub(crate) use self::cp_desc::{clear_db_descriptors, clear_populated_traditional_descriptors};
pub use self::cp_sink::*;
use self::cp_threaded::*;
pub use self::cp_threaded::{
    vk_cull_mode_to_rast, vk_front_face_to_rast, CP_DISPATCH_TABLE, CP_END_SLAB_FN,
};
pub use self::resources::*;
pub use self::sync::*;
use vrooom_sched::PoisonExt;

use core::cell::UnsafeCell;
use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use vrooom_cmd::{
    interpret_chunk, CmdAsJobPayload, CmdBeginRenderPassPayload, CmdBeginRenderingPayload,
    CmdBindDescriptorBufferEmbeddedSamplersPayload, CmdBindDescriptorBuffersPayload,
    CmdBindDescriptorSetsPayload, CmdBindIndexBuffer3Payload, CmdBindIndexBufferPayload,
    CmdBindPipelinePayload, CmdBindTransformFeedbackBuffersPayload, CmdBindVertexBuffers2Payload,
    CmdBindVertexBuffers3Payload, CmdBindVertexBuffersPayload, CmdBlitImagePayload,
    CmdClearAttachmentsPayload, CmdClearColorImagePayload, CmdClearDepthStencilImagePayload,
    CmdCopyBufferPayload, CmdCopyBufferToImagePayload, CmdCopyImagePayload,
    CmdCopyImageToBufferPayload, CmdCopyMemoryImagePayload, CmdCopyMemoryPayload,
    CmdCopyQueryPoolResultsPayload, CmdCopyQueryPoolResultsToMemoryPayload,
    CmdDebugUtilsLabelPayload, CmdDispatchBasePayload, CmdDispatchIndirect2Payload,
    CmdDispatchIndirectPayload, CmdDispatchPayload, CmdDrawIndexedPayload, CmdDrawIndirect2Payload,
    CmdDrawIndirectByteCountPayload, CmdDrawIndirectCount2Payload, CmdDrawIndirectCountPayload,
    CmdDrawIndirectPayload, CmdDrawPayload, CmdEventPayload, CmdExecuteCommandsPayload,
    CmdFillBufferPayload, CmdFillMemoryPayload, CmdFnPtr, CmdPipelineBarrierPayload,
    CmdPushConstantsPayload, CmdPushDescriptorSetHeader, CmdQueryPayload, CmdResolveImagePayload,
    CmdSetColorBlendPayload, CmdSetColorWriteEnablePayload, CmdSetColorWriteMaskPayload,
    CmdSetDepthBiasPayload, CmdSetDepthBoundsPayload, CmdSetDescriptorBufferOffsetsPayload,
    CmdSetLineStipplePayload, CmdSetRenderingAttachmentLocationsPayload,
    CmdSetSampleLocationsPayload, CmdSetScissorPayload, CmdSetStencilFaceValPayload,
    CmdSetStencilOpPayload, CmdSetVertexInputPayload, CmdSetViewportPayload,
    CmdTransformFeedbackCounterPayload, CmdUpdateBufferHeader, CmdUpdateMemoryHeader,
    CmdWaitEventsPayload, PushAccelPayload, PushBufferPayload, PushWriteRecordHeader, TokenChunk,
    TokenHeader, TokenPacket, TokenSink, PUSH_FLAG_HAS_IMAGE, PUSH_FLAG_HAS_SAMPLER,
    PUSH_WRITE_ACCEL_STRUCT, PUSH_WRITE_BUFFER, PUSH_WRITE_COMBINED_IMAGE_SAMPLER,
    PUSH_WRITE_IMAGE, PUSH_WRITE_INLINE_UBO, PUSH_WRITE_SAMPLER,
};
use vrooom_jit::{
    CompiledComputeShader, CompiledFragmentShader, CompiledGeometryShader, CompiledVertexShader,
    ComputeWaveContext, DbBindingDesc, DbPipelineLayoutDesc, DbSetLayoutDesc,
    DescriptorBufferBinding, DescriptorBufferSetBinding, DescriptorImageBinding,
    DescriptorSamplerBinding, DescriptorSetExt, DescriptorTable, GeometryWaveContext, GsInVertex,
    GsOutVertex, JitArenaPool, SamplerHelperCache, SubgroupScratch, VertexWaveContext, XfbLayout,
    XfbSource, DESC_PAGE_MASK, DESC_PAGE_SHIFT, DESC_PAGE_SIZE, MAX_BINDINGS_PER_SET,
    MAX_DESCRIPTOR_SETS, MAX_DYNAMIC_BUFFERS_PER_SET, MAX_PUSH_CONSTANT_BYTES, SG_PHASE_BIT,
};
use vrooom_rast::{
    clip_and_expand_line_vulkan_with_interp, clip_outcode_opts, clip_polygon_outline_vulkan,
    clip_triangle_vulkan_guard_band, clipped_polygon_depth_bias, clipped_polygon_edge_count,
    evaluate_supertile_conservative, expand_outline_edge_vulkan, expand_outline_point_vulkan,
    expand_point_vulkan, precheck_triangle, precheck_triangle_from_wave,
    precheck_triangle_pretransformed, pretransform_wave_soa, triangle_is_front_facing, ClipVertex,
    CullMode, ExpandedQuadVerts, Fixed24_8, FrontFace, PixelRect, PretransformedWave,
    RasterOptions, SampleLocations, SuperTileCover, Viewport, CLIP_DIST_VARYING_BASE,
    CULL_DIST_VARYING_BASE, MAX_VARYING_SCALARS,
};
use vrooom_sched::{
    box_zeroed_array, morton_st_idx, morton_tile_idx, BinTriRef, BoundedRing, CachePadded,
    ConcurrentSlab, ConcurrentSlabGuard, DeviceScheduler, PipelineStage, SchedulerConfig, SlotPool,
    StageJob, SuperTileSize, TileWorkerHooks, WaveWidth, WorkerPool, ZeroedArray, BIN_BLOCK_TRIS,
    CP_WORKER_ID, MAX_SUPER_TILES, NONE_IDX, QUEUE_CAP,
};
use vrooom_spirv::GeomOutputTopology;
use vrooom_vk::cmd_opcodes::CmdOpcode;
use vrooom_vk::handles::HandleKind;
use vrooom_vk::{sys, DispatchableHeader, GenHandle};

use crate::depth_stencil::{
    clear_depth_stencil_attachment, depth_stencil_bpp, format_has_depth, format_has_stencil,
    read_depth_stencil_sample, resolve_depth_stencil_attachment_msaa4, resolve_ds_wave_fn,
    resolve_early_z_fn, write_depth_stencil_sample, DepthBounds, StencilFaceState,
};
use crate::graphics::{
    blit_image, clear_color_attachment, clear_color_image, clear_depth_stencil_image,
    copy_buffer_to_image, copy_image, copy_image_to_buffer, gather_vertex_inputs_soa_descs,
    gather_vertex_inputs_soa_descs_multi_inst, note_buffer_va, note_image_va,
    plan_subpass_color_cache, ActiveAttachment, AlignedF32, AlignedI32, AlignedU32,
    BufferViewState, ColorCachePlan, DescriptorSetExtStorage, FramebufferState, GeomBatchParams,
    GraphicsArena, GraphicsPipelineLibraryPart, GraphicsPipelineState, ImageState, ImageViewState,
    MsaaPackedTable, RenderPassState, ResolvedVertexBuffer, ScreenCacheFlushOpts,
    TrackedCleanColor, TransferTask, VertexAttrDesc, VertexBindingDesc,
    DYN_ALPHA_TO_COVERAGE_ENABLE_EXT, DYN_ALPHA_TO_ONE_ENABLE_EXT, DYN_BLEND_CONSTANTS,
    DYN_COLOR_BLEND_ENABLE_EXT, DYN_COLOR_BLEND_EQUATION_EXT, DYN_COLOR_WRITE_ENABLE_EXT,
    DYN_COLOR_WRITE_MASK_EXT, DYN_CULL_MODE, DYN_DEPTH_BIAS, DYN_DEPTH_BIAS_ENABLE,
    DYN_DEPTH_BOUNDS, DYN_DEPTH_BOUNDS_TEST_ENABLE, DYN_DEPTH_CLAMP_ENABLE_EXT,
    DYN_DEPTH_COMPARE_OP, DYN_DEPTH_TEST_ENABLE, DYN_DEPTH_WRITE_ENABLE, DYN_FRONT_FACE,
    DYN_LINE_STIPPLE, DYN_LINE_STIPPLE_ENABLE_EXT, DYN_LINE_WIDTH, DYN_LOGIC_OP_ENABLE_EXT,
    DYN_LOGIC_OP_EXT, DYN_POLYGON_MODE_EXT, DYN_PRIMITIVE_RESTART_ENABLE, DYN_PRIMITIVE_TOPOLOGY,
    DYN_RASTERIZER_DISCARD_ENABLE, DYN_SAMPLE_LOCATIONS_EXT, DYN_SAMPLE_MASK_EXT, DYN_SCISSOR,
    DYN_SCISSOR_WITH_COUNT, DYN_STENCIL_COMPARE_MASK, DYN_STENCIL_OP, DYN_STENCIL_REFERENCE,
    DYN_STENCIL_TEST_ENABLE, DYN_STENCIL_WRITE_MASK, DYN_VERTEX_INPUT_BINDING_STRIDE,
    DYN_VERTEX_INPUT_EXT, DYN_VIEWPORT, DYN_VIEWPORT_WITH_COUNT, GEOM_MACRO_CHUNK_TRIS,
    GRAPHICS_STATE_RING_CAP, MAX_COLOR_ATTACHMENTS, MAX_FRAMEBUFFERS, MAX_GEOM_SHARDS,
    MAX_RENDER_PASSES, MAX_SUBPASSES, MAX_VIEWPORTS, NUM_BIN_BUCKETS, TRI_POOL_CAP,
};
use crate::rop::{
    combine_resolve_min_max, is_cached_color_32_format, read_color_pixel_fast,
    resolve_color_attachment_msaa4, resolve_image_region_msaa4, resolve_rt_tile_fn,
    resolve_rt_wave_fn, write_color_pixel_fast,
};
use crate::wsi::{SwapchainState, MAX_SWAPCHAINS};
use crate::VrooomPhysicalDevice;

pub const MAX_COMMAND_POOLS: usize = 512;
pub const MAX_FENCES: usize = 2048;
pub const MAX_SEMAPHORES: usize = 2048;
pub const MAX_MEMORIES: usize = 16384;
pub const MAX_SHADER_MODULES: usize = 2048;
pub const MAX_DESC_SET_LAYOUTS: usize = 2048;
pub const MAX_PIPELINE_LAYOUTS: usize = 2048;
pub const MAX_DESC_POOLS: usize = 1024;
pub const MAX_PRIVATE_DATA_SLOTS: usize = 256;
pub const MAX_PIPELINES: usize = 4096;
pub const MAX_PIPELINE_CACHES: usize = 256;
pub const MAX_YCBCR_CONVERSIONS: usize = 256;
pub const MAX_PIPELINE_BINARIES: usize = 1024;
pub const MAX_QUERY_POOLS: usize = 256;
pub const MAX_EVENTS: usize = 256;
pub const MAX_DEFERRED_OPS: usize = 1024;
pub const MAX_ACCEL_STRUCTS: usize = 8192;

pub const SUBMIT_RING_CAP: usize = 2048;
pub const STATE_RING_CAP: usize = 256;
pub const WAVE_RING_CAP: usize = QUEUE_CAP; // 4096
/// Per-CU 64 KiB Workgroup Local Data Share (LDS), 64-byte aligned.
pub const CU_LDS_BYTES: usize = 65536;
/// Per-CU default 2 MiB coroutine spill slab (256 strips × 8 KiB/strip at max 1024 invocations).
pub const CU_SPILL_BYTES: usize = 2 * 1024 * 1024;
/// Tag bit in `StageJob.payload_index` distinguishing CU workgroup-pull jobs from Tier 0 wave slots.
pub const CU_WORKGROUP_JOB_TAG: u32 = 0x8000_0000;

#[repr(C)]
pub struct VrooomQueue {
    pub header: DispatchableHeader,
    pub device: *mut VrooomDevice,
    pub family_index: u32,
    pub queue_index: u32,
}

pub struct DeviceMemoryReportCallback {
    pub callback: sys::PFN_vkDeviceMemoryReportCallbackEXT,
    pub user_data: *mut c_void,
}

unsafe impl Send for DeviceMemoryReportCallback {}
unsafe impl Sync for DeviceMemoryReportCallback {}

pub struct VrooomDeviceBody {
    pub physical_device: *const VrooomPhysicalDevice,
    pub queue: Box<VrooomQueue>,
    pub protected_queue: Box<VrooomQueue>,
    pub cp_shared: Arc<CpShared>,
    pub cp_thread: Option<JoinHandle<()>>,
    pub _workers: Option<WorkerPool>,
    pub pools: Arc<DevicePools>,
    pub memory_report_callbacks: Vec<DeviceMemoryReportCallback>,
    pub disable_pipeline_binary_internal_cache: bool,
    pub enabled_extensions: std::collections::HashSet<String>,
}

#[repr(C)]
pub struct VrooomDevice {
    pub header: DispatchableHeader,
    body: core::mem::ManuallyDrop<VrooomDeviceBody>,
    body_dropped: bool,
}

impl core::ops::Deref for VrooomDevice {
    type Target = VrooomDeviceBody;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        debug_assert!(!self.body_dropped);
        &self.body
    }
}

impl core::ops::DerefMut for VrooomDevice {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        debug_assert!(!self.body_dropped);
        &mut self.body
    }
}

impl CpState {
    pub(super) fn new_boxed() -> Box<Self> {
        let cp_open_blocks: Box<[u32; MAX_SUPER_TILES]> = vec![NONE_IDX; MAX_SUPER_TILES]
            .into_boxed_slice()
            .try_into()
            .unwrap();
        let cp_dirty_sts = unsafe { box_zeroed_array::<u16, MAX_SUPER_TILES>() };
        let cp_dirty_bits = unsafe { box_zeroed_array::<u64, { MAX_SUPER_TILES / 64 }>() };
        Box::new(Self {
            epoch: 0,
            next_state_slot: 0,
            next_gfx_state_slot: 0,
            cp_open_blocks,
            cp_dirty_sts,
            cp_dirty_bits,
            cp_dirty_count: 0,
            cp_published_since_wake: 0,
            cp_staged_tris: 0,
            gpu_work_dirty: false,
            async_mem_write_dirty: false,
            sync_tex_write_dirty: false,
            active_color0_discard_on_end: false,
            active_depth_discard_on_end: false,
            active_color0_direct_resolve_ok: false,
            active_subpass_inputs_use_dirty_mask: false,
            bound_compute_pipeline: None,
            bound_compute_is_db: false,
            bound_compute_db_immutable_samplers: core::array::from_fn(|_| None),
            bound_graphics_pipeline: None,
            bound_compute_pipe_handle: GenHandle::NULL,
            bound_graphics_pipe_handle: GenHandle::NULL,
            cached_pipe_epoch: 0,
            bound_db_addrs: [0; 8],
            bound_db_ranges: [0; 8],
            bound_db_count: 0,
            gfx_db_sets: [DescriptorBufferSetBinding::default(); MAX_DESCRIPTOR_SETS],
            comp_db_sets: [DescriptorBufferSetBinding::default(); MAX_DESCRIPTOR_SETS],
            gfx_db_embedded: core::array::from_fn(|_| None),
            comp_db_embedded: core::array::from_fn(|_| None),
            bound_compute_sets: [GenHandle::NULL; MAX_DESCRIPTOR_SETS],
            bound_compute_dyn_offsets: [[0; MAX_DYNAMIC_BUFFERS_PER_SET]; MAX_DESCRIPTOR_SETS],
            bound_compute_dyn_mask: 0,
            bound_graphics_sets: [GenHandle::NULL; MAX_DESCRIPTOR_SETS],
            bound_graphics_dyn_offsets: [[0; MAX_DYNAMIC_BUFFERS_PER_SET]; MAX_DESCRIPTOR_SETS],
            bound_graphics_dyn_mask: 0,
            gfx_state_dirty: true,
            last_gfx_state_slot: None,
            last_gfx_view_index: 0,
            last_gfx_view_ord: 0,
            cached_desc_epoch: 0,
            cached_desc_buf_epoch: 0,
            cached_mem_free_epoch: 0,
            cached_gfx_set_versions: [0; MAX_DESCRIPTOR_SETS],
            comp_state_dirty: true,
            last_comp_state_slot: None,
            cached_comp_desc_epoch: 0,
            cached_comp_buf_epoch: 0,
            cached_comp_set_versions: [0; MAX_DESCRIPTOR_SETS],
            push_desc_gfx: core::array::from_fn(|_| DescriptorSetState::default()),
            push_desc_comp: core::array::from_fn(|_| DescriptorSetState::default()),
            push_desc_layout_gfx: [0; MAX_DESCRIPTOR_SETS],
            push_desc_layout_comp: [0; MAX_DESCRIPTOR_SETS],
            push_desc_mask_gfx: 0,
            push_desc_mask_comp: 0,
            gfx_has_desc_refs: false,
            gfx_desc_ref_hwm: 0,
            comp_has_desc_refs: false,
            comp_desc_ref_hwm: 0,
            push_constants: [0u8; MAX_PUSH_CONSTANT_BYTES],
            push_constants_size: 0,
            push_constants_compute: [0u8; MAX_PUSH_CONSTANT_BYTES],
            push_constants_compute_size: 0,
            bound_vb_handles: [GenHandle::NULL; 16],
            bound_vb_addrs: [0; 16],
            bound_vb_offsets: [0; 16],
            bound_vb_sizes: [u64::MAX; 16],
            dynamic_vb_strides: [None; 16],
            dynamic_vertex_bindings: [None; 16],
            dynamic_vertex_attrs: [None; 16],
            dynamic_vertex_attr_count: 0,
            bound_ib_handle: GenHandle::NULL,
            bound_ib_addr: 0,
            bound_ib_offset: 0,
            bound_ib_size: u64::MAX,
            bound_ib_type: sys::VK_INDEX_TYPE_UINT32 as u32,
            cached_vbs: [ResolvedVertexBuffer::default(); 16],
            cached_ib: ResolvedVertexBuffer::default(),
            cached_buf_epoch: 0,
            vb_dirty_mask: 0,
            ib_dirty: false,
            dynamic_viewports: [None; MAX_VIEWPORTS],
            dynamic_viewport_count: 1,
            dynamic_scissors: [None; MAX_VIEWPORTS],
            dynamic_scissor_count: 1,
            dynamic_cull_mode: None,
            dynamic_front_face: None,
            dynamic_blend_constants: None,
            dynamic_line_width: None,
            dynamic_line_stipple: None,
            dynamic_line_stipple_enable: None,
            dynamic_color_att_locations: None,
            dynamic_depth_bias: None,
            dynamic_topology: None,
            dynamic_depth_test_enable: None,
            dynamic_depth_write_enable: None,
            dynamic_depth_compare_op: None,
            dynamic_stencil_test_enable: None,
            dynamic_stencil_cmp_mask_front: None,
            dynamic_stencil_cmp_mask_back: None,
            dynamic_stencil_write_mask_front: None,
            dynamic_stencil_write_mask_back: None,
            dynamic_stencil_ref_front: None,
            dynamic_stencil_ref_back: None,
            dynamic_stencil_op_front: None,
            dynamic_stencil_op_back: None,
            dynamic_rasterizer_discard_enable: None,
            dynamic_depth_clamp_enable: None,
            dynamic_polygon_mode: None,
            dynamic_color_write_masks: [None; MAX_COLOR_ATTACHMENTS],
            dynamic_sample_mask: None,
            dynamic_alpha_to_coverage_enable: None,
            dynamic_alpha_to_one_enable: None,
            dynamic_color_write_disable: 0,
            dynamic_color_blend_enables: [None; MAX_COLOR_ATTACHMENTS],
            dynamic_color_blend_equations: [None; MAX_COLOR_ATTACHMENTS],
            dynamic_depth_bias_enable: None,
            dynamic_primitive_restart_enable: None,
            dynamic_logic_op: None,
            dynamic_logic_op_enable: None,
            dynamic_depth_bounds_test_enable: None,
            dynamic_depth_bounds: None,
            dynamic_sample_locations: None,
            subpass_sample_locations: [None; MAX_SUBPASSES],
            active_colors: [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS],
            active_color_views: [GenHandle::NULL; MAX_COLOR_ATTACHMENTS],
            active_color_resolves: [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS],
            active_color_resolve_views: [GenHandle::NULL; MAX_COLOR_ATTACHMENTS],
            active_color_resolve_modes: [sys::VK_RESOLVE_MODE_NONE; MAX_COLOR_ATTACHMENTS],
            active_color_cache_plans: [ColorCachePlan::UNCACHED; MAX_COLOR_ATTACHMENTS],
            active_depth_cache_disabled: false,
            active_has_uncached_rt: false,
            active_color_count: 0,
            active_depth: ActiveAttachment::default(),
            active_depth_enabled: false,
            active_stencil_enabled: false,
            active_depth_resolve: ActiveAttachment::default(),
            active_stencil_resolve: ActiveAttachment::default(),
            active_depth_resolve_mode: sys::VK_RESOLVE_MODE_NONE,
            active_stencil_resolve_mode: sys::VK_RESOLVE_MODE_NONE,
            active_rp: None,
            active_fb: None,
            active_fb_layers: 1,
            active_view_mask: 0,
            current_view_index: 0,
            current_view_ord: 0,
            active_subpass: 0,
            active_occlusion_query: None,
            active_pipe_stats_query: None,
            active_prim_gen_queries: [None, None, None, None],
            active_xfb_queries: [None, None, None, None],
            xfb_active: false,
            xfb_ptrs: [core::ptr::null_mut(); 4],
            xfb_sizes: [0; 4],
            xfb_cursors: [0; 4],
            render_area: PixelRect::default(),
            vs_scratch: VsScratch::new(),
            exec_cmd_depth: 0,
            trace_rp_start_ns: 0,
            trace_rp_draws: 0,
            trace_rp_handle: 0,
            debug_label_depth: 0,
        })
    }
}

struct CpRunCtx {
    shared: Arc<CpShared>,
    deferred: Vec<SubmitPacket>,
    completed_seqs: std::collections::BTreeSet<u64>,
    contiguous_retired: u64,
}

impl CpRunCtx {
    fn pkt_waits_ready(pkt: &SubmitPacket) -> bool {
        for i in 0..pkt.wait_sem_count {
            if let Some(ref sem) = pkt.wait_semaphores[i] {
                if sem.is_timeline() {
                    if sem.get_counter_value() < pkt.wait_values[i] {
                        return false;
                    }
                } else if !sem.is_binary_ready_nonblocking() {
                    return false;
                }
            }
        }
        for (sem, val) in &pkt.extra_waits {
            if sem.is_timeline() {
                if sem.get_counter_value() < *val {
                    return false;
                }
            } else if !sem.is_binary_ready_nonblocking() {
                return false;
            }
        }
        true
    }

    fn pop_next_ready(&mut self, blocked_queues_mask: u64) -> Option<SubmitPacket> {
        if self.deferred.is_empty() && blocked_queues_mask == 0 {
            if let Some(pkt) = self.shared.submit_ring.try_pop() {
                if !Self::pkt_waits_ready(&pkt) {
                    self.deferred.push(pkt);
                    None
                } else {
                    Some(pkt)
                }
            } else {
                None
            }
        } else {
            while let Some(pkt) = self.shared.submit_ring.try_pop() {
                self.deferred.push(pkt);
            }
            // Strict per-queue FIFO: a later submit on the same `queue_index`
            // can NEVER leapfrog an earlier blocked submit (including submitCount==0
            // or a queue currently suspended inside `vkCmdWaitEvents`).
            let mut blocked_queues = blocked_queues_mask;
            let mut ready_idx: Option<usize> = None;
            for (idx, pkt) in self.deferred.iter().enumerate() {
                let qbit = 1u64 << (pkt.queue_index & 63);
                if (blocked_queues & qbit) != 0 {
                    continue;
                }
                if Self::pkt_waits_ready(pkt) {
                    ready_idx = Some(idx);
                    break;
                }
                blocked_queues |= qbit;
            }
            ready_idx.map(|idx| self.deferred.remove(idx))
        }
    }

    fn execute_packet(
        &mut self,
        pkt: SubmitPacket,
        cp_state: &mut CpState,
        blocked_queues_mask: u64,
        wait_depth: u32,
    ) {
        let cp_clone = Arc::clone(&self.shared);
        // Dekker StoreLoad counterpart to `wait_cp_idle()`'s `SeqCst` fence:
        // ensures any handle detached before `submitted_count` was sampled is
        // visible to this packet's lock-free `ConcurrentSlab` lookups even on
        // ARMv8.3+ (+rcpc STLR -> LDAPR).
        core::sync::atomic::fence(Ordering::SeqCst);
        let _trace_sub = crate::perfetto::scope_frame_flow(
            crate::perfetto::Category::Cp,
            crate::perfetto::EventName::SubmitExec,
            pkt.trace_flow_id,
            true,
        );
        let sub_prof_t0 = if crate::stats::profile_enabled() {
            Some(Instant::now())
        } else {
            None
        };
        let wsem_t0 = sub_prof_t0;
        for i in 0..pkt.wait_sem_count {
            if let Some(ref sem) = pkt.wait_semaphores[i] {
                if !sem.is_timeline() {
                    sem.wait_and_consume(&cp_clone.shutdown);
                }
            }
        }
        for (sem, _) in &pkt.extra_waits {
            if !sem.is_timeline() {
                sem.wait_and_consume(&cp_clone.shutdown);
            }
        }
        if let Some(t0) = wsem_t0 {
            crate::stats::PROF
                .cp_wait_sem_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        cp_state.epoch = pkt.epoch;
        let has_cmds = pkt.cmd_count > 0 || !pkt.extra_cmds.is_empty();
        let cur_mfe = cp_clone.mem_free_epoch.load(Ordering::Acquire);
        if cur_mfe != cp_state.cached_mem_free_epoch {
            cp_state.invalidate_cached_raw_ptrs(cur_mfe);
        }
        // O(1) generation bump at submission boundary so any external CPU/GPU
        // updates between vkQueueSubmit calls are always visible without stale tiles.
        if has_cmds {
            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
        }
        let mut executed = 0u64;
        if has_cmds {
            let cur_blocked = blocked_queues_mask | (1u64 << (pkt.queue_index & 63));
            let mut pump_fn = || -> bool {
                if wait_depth >= 4 {
                    return false;
                }
                if let Some(other_pkt) = self.pop_next_ready(cur_blocked) {
                    let mut nested_state = CpState::new_boxed();
                    self.execute_packet(other_pkt, &mut nested_state, cur_blocked, wait_depth + 1);
                    return true;
                }
                false
            };
            let exec_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut sink = CpTokenSink {
                    shared: &cp_clone,
                    state: cp_state,
                    pump_other_queues: Some(&mut pump_fn),
                };
                let mut count = 0u64;
                for i in 0..pkt.cmd_count {
                    let cb_ptr = pkt.cmd_buffers[i];
                    if !cb_ptr.is_null() {
                        sink.state.reset_primary_cb_transient_bindings();
                        let cb = unsafe { &*cb_ptr };
                        if !cb.tokens.is_empty() {
                            count += execute_chunk_threaded(&cb.tokens, &mut sink);
                        }
                        while sink.state.debug_label_depth > 0 {
                            sink.state.debug_label_depth -= 1;
                            crate::perfetto::end_debug_label(crate::perfetto::Category::Cp);
                        }
                    }
                }
                for &cb_ptr in &pkt.extra_cmds {
                    if !cb_ptr.is_null() {
                        sink.state.reset_primary_cb_transient_bindings();
                        let cb = unsafe { &*cb_ptr };
                        if !cb.tokens.is_empty() {
                            count += execute_chunk_threaded(&cb.tokens, &mut sink);
                        }
                        while sink.state.debug_label_depth > 0 {
                            sink.state.debug_label_depth -= 1;
                            crate::perfetto::end_debug_label(crate::perfetto::Category::Cp);
                        }
                    }
                }
                sink.state.reset_primary_cb_transient_bindings();
                sink.flush_pending_rast();
                count
            }));
            // Also unwind any debug labels left open if command replay panicked.
            while cp_state.debug_label_depth > 0 {
                cp_state.debug_label_depth -= 1;
                crate::perfetto::end_debug_label(crate::perfetto::Category::Cp);
            }
            match exec_res {
                Ok(n) => executed = n,
                Err(payload) => {
                    eprintln!(
                        "[vrooom] CP thread caught panic in submit {}: {:?}",
                        pkt.submit_seq, payload
                    );
                }
            }
        }
        if cp_state.gpu_work_dirty
            || cp_state.cp_dirty_count > 0
            || cp_state.cp_published_since_wake > 0
            || cp_clone.graphics_arena.screen_cache.has_dirty()
            || cp_clone.graphics_arena.fast_clear.color.is_active()
            || cp_clone.graphics_arena.fast_clear.depth.is_active()
        {
            cp_clone.graphics_arena.flush_worker_caches(CP_WORKER_ID);
            // Drain all compute, raster, and fragment tile waves spawned by this
            // submission before retiring the epoch and signaling semaphores/VkFence.
            let prof_t0 = if crate::stats::profile_enabled() {
                Some(Instant::now())
            } else {
                None
            };
            cp_clone.wait_all_work_idle();
            // Safe quiescent point: advance double-buffered JIT/sampler retirement epochs.
            cp_clone.sampler_cache.advance_epoch();
            cp_clone.jit_arena.advance_epoch();
            if let Some(t0) = prof_t0 {
                crate::stats::PROF
                    .cp_wait_submit_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                crate::stats::PROF
                    .cp_wait_submit_calls
                    .fetch_add(1, Ordering::Relaxed);
            }
            {
                let sink = CpTokenSink {
                    shared: &cp_clone,
                    state: cp_state,
                    pump_other_queues: None,
                };
                sink.flush_screen_tile_caches(ScreenCacheFlushOpts::default());
            }
            cp_state.active_color0_direct_resolve_ok = false;
            cp_state.active_subpass_inputs_use_dirty_mask = false;
            unsafe {
                cp_clone.graphics_arena.fast_clear.resolve_all();
            }
            cp_state.gpu_work_dirty = false;
        }
        if cp_state.async_mem_write_dirty || cp_state.sync_tex_write_dirty {
            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
            cp_state.async_mem_write_dirty = false;
            cp_state.sync_tex_write_dirty = false;
        }
        cp_state.next_state_slot = 0;
        cp_state.next_gfx_state_slot = 0;
        cp_state.gfx_state_dirty = true;
        cp_state.last_gfx_state_slot = None;
        cp_state.comp_state_dirty = true;
        cp_state.last_comp_state_slot = None;
        cp_state.vs_scratch.clear_desc_refs();
        // Release retained `Arc<DescriptorSetExtStorage>` / `Arc<[u8; ...]` snapshots
        // from arena state slots now that all GPU work in this submit has drained, so
        // next-frame `vkUpdateDescriptorSets` observes `Arc::strong_count == 1` and
        // mutates in place instead of cloning the full extended descriptor array.
        if cp_state.gfx_has_desc_refs {
            // SAFETY: All GPU work in this submit was drained above (or never spawned).
            unsafe {
                cp_clone
                    .graphics_arena
                    .clear_desc_refs_prefix(cp_state.gfx_desc_ref_hwm);
            }
            cp_state.gfx_has_desc_refs = false;
            cp_state.gfx_desc_ref_hwm = 0;
        }
        if cp_state.comp_has_desc_refs {
            // SAFETY: All GPU work in this submit was drained above (or never spawned).
            unsafe {
                cp_clone
                    .arena
                    .clear_desc_refs_prefix(cp_state.comp_desc_ref_hwm);
            }
            cp_state.comp_has_desc_refs = false;
            cp_state.comp_desc_ref_hwm = 0;
        }

        cp_clone
            .tokens_executed
            .fetch_add(executed, Ordering::Release);
        cp_clone
            .completed_epoch
            .fetch_max(pkt.epoch, Ordering::AcqRel);
        if let Some(t0) = sub_prof_t0 {
            crate::stats::PROF
                .cp_submit_wall_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            crate::stats::PROF
                .cp_submits
                .fetch_add(1, Ordering::Relaxed);
        }
        for i in 0..pkt.signal_sem_count {
            if let Some(ref sem) = pkt.signal_semaphores[i] {
                if sem.is_timeline() {
                    sem.signal_timeline(pkt.signal_values[i]);
                } else {
                    sem.signal();
                }
            }
        }
        for (sem, val) in &pkt.extra_signals {
            if sem.is_timeline() {
                sem.signal_timeline(*val);
            } else {
                sem.signal();
            }
        }
        if let Some(fence) = pkt.fence {
            fence.signal();
        }
        // Advance `idle_lock` strictly along the contiguous retired submit_seq
        // watermark so `vkDeviceWaitIdle` can never return while an earlier
        // deferred submit on another queue still holds raw command buffer ptrs.
        if pkt.submit_seq == self.contiguous_retired + 1 {
            self.contiguous_retired += 1;
            while self.completed_seqs.remove(&(self.contiguous_retired + 1)) {
                self.contiguous_retired += 1;
            }
        } else if pkt.submit_seq > self.contiguous_retired + 1 {
            self.completed_seqs.insert(pkt.submit_seq);
        }
        cp_clone
            .completed_submit_seq
            .store(self.contiguous_retired, Ordering::Release);
        core::sync::atomic::fence(Ordering::SeqCst);
        if cp_clone.idle_waiters.load(Ordering::SeqCst) > 0 {
            let mut idle = cp_clone.idle_lock.lock().unpoisoned();
            if self.contiguous_retired > *idle {
                *idle = self.contiguous_retired;
                cp_clone.idle_cv.notify_all();
            }
        }
        drop(_trace_sub);
        crate::perfetto::flush_current_thread();
    }
}

impl VrooomDevice {
    #[cfg(test)]
    pub fn create(physical_device: *const VrooomPhysicalDevice) -> Box<Self> {
        Self::try_create(physical_device).expect("failed to create VrooomDevice")
    }

    pub fn try_create(
        physical_device: *const VrooomPhysicalDevice,
    ) -> Result<Box<Self>, sys::VkResult> {
        let cfg = SchedulerConfig::default();
        let wave_width = cfg.wave_width;
        let num_workers = cfg.worker_threads;
        let scheduler = DeviceScheduler::new(cfg);
        let arena = ComputeArena::new(num_workers);
        let Some(graphics_arena) = GraphicsArena::try_new() else {
            return Err(sys::VK_ERROR_OUT_OF_HOST_MEMORY);
        };
        let pools = DevicePools::new();

        let arena_for_workers = Arc::clone(&arena);
        let gfx_for_jobs = Arc::clone(&graphics_arena);

        let gfx_for_tile_run = Arc::clone(&graphics_arena);
        let gfx_for_ready = Arc::clone(&graphics_arena);
        let gfx_for_pressure = Arc::clone(&graphics_arena);
        let gfx_for_flush = Arc::clone(&graphics_arena);

        let gfx_for_ready_relaxed = Arc::clone(&graphics_arena);
        let tile_hooks = TileWorkerHooks {
            run_one_tile: Arc::new(move |worker_id| gfx_for_tile_run.run_one_tile(worker_id)),
            has_ready_tiles: Arc::new(move || gfx_for_ready.has_ready_tiles()),
            has_ready_tiles_relaxed: Arc::new(move || {
                gfx_for_ready_relaxed.has_ready_tiles_relaxed()
            }),
            under_pressure: Arc::new(move || gfx_for_pressure.wave_pool_under_pressure()),
            flush_worker_caches: Arc::new(move |worker_id| {
                gfx_for_flush.flush_worker_caches(worker_id);
                crate::perfetto::maybe_flush_tls();
            }),
        };

        let workers = match scheduler.try_spawn_workers_with_tiles(
            Arc::new(move |worker_id: usize, job: StageJob| match job.stage {
                PipelineStage::BackendShader => {
                    let _trace_wg = crate::perfetto::scope_tile(
                        crate::perfetto::Category::Worker,
                        crate::perfetto::EventName::ComputeWg,
                        0,
                        0,
                    );
                    arena_for_workers.execute_backend_job(worker_id, job.payload_index);
                }
                PipelineStage::Geometry => {
                    let _trace_gm = crate::perfetto::scope_tile(
                        crate::perfetto::Category::Worker,
                        crate::perfetto::EventName::ParGeomShard,
                        0,
                        0,
                    );
                    let pt0 = if crate::stats::profile_enabled() {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    gfx_for_jobs.execute_geom_job(worker_id, job.payload_index);
                    if let Some(t0) = pt0 {
                        crate::stats::PROF
                            .worker_geom_ns
                            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        crate::stats::PROF
                            .worker_geom_jobs
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }
                PipelineStage::Transfer => {
                    let _trace_xf = crate::perfetto::scope_tile(
                        crate::perfetto::Category::Worker,
                        crate::perfetto::EventName::TransferBand,
                        0,
                        0,
                    );
                    let pt0 = if crate::stats::profile_enabled() {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    gfx_for_jobs.execute_transfer_job(job.payload_index);
                    if let Some(t0) = pt0 {
                        crate::stats::PROF
                            .worker_transfer_ns
                            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        crate::stats::PROF
                            .worker_transfer_jobs
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }
                _ => {}
            }),
            Some(tile_hooks),
        ) {
            Ok(w) => w,
            Err(_) => return Err(sys::VK_ERROR_OUT_OF_HOST_MEMORY),
        };

        let jit_arena = JitArenaPool::new();
        let cp_shared = Arc::new(CpShared {
            submit_ring: BoundedRing::new_boxed(),
            shutdown: AtomicBool::new(false),
            next_epoch: AtomicU64::new(1),
            completed_epoch: AtomicU64::new(0),
            mem_free_epoch: AtomicU64::new(0),
            submitted_count: AtomicU64::new(0),
            completed_submit_seq: AtomicU64::new(0),
            idle_waiters: AtomicU32::new(0),
            cp_sleeping: AtomicBool::new(false),
            wake_notify: WakeNotify::new(),
            idle_lock: Mutex::new(0),
            idle_cv: Condvar::new(),
            scheduler: Arc::clone(&scheduler),
            arena: Arc::clone(&arena),
            graphics_arena: Arc::clone(&graphics_arena),
            pools: Arc::clone(&pools),
            jit_arena: Arc::clone(&jit_arena),
            sampler_cache: SamplerHelperCache::new_with_arena(jit_arena),
            wave_width,
            tokens_executed: AtomicU64::new(0),
            clock_origin: Instant::now(),
        });

        let cp_clone = Arc::clone(&cp_shared);
        let cp_thread =
            match thread::Builder::new()
                .name("vrooom-cp".to_string())
                .spawn(move || {
                    let mut cp_state = CpState::new_boxed();
                    let mut run_ctx = CpRunCtx {
                        shared: cp_clone,
                        deferred: Vec::new(),
                        completed_seqs: std::collections::BTreeSet::new(),
                        contiguous_retired: 0,
                    };
                    while !run_ctx.shared.shutdown.load(Ordering::Acquire) {
                        if let Some(pkt) = run_ctx.pop_next_ready(0) {
                            run_ctx.execute_packet(pkt, &mut cp_state, 0, 0);
                            continue;
                        }
                        let cp_shared = &run_ctx.shared;
                        let seq = cp_shared.wake_notify.lock.lock().unpoisoned();
                        cp_shared.cp_sleeping.store(true, Ordering::SeqCst);
                        core::sync::atomic::fence(Ordering::SeqCst);
                        if !cp_shared.shutdown.load(Ordering::Acquire)
                            && cp_shared.submit_ring.approx_len() == 0
                        {
                            if run_ctx.deferred.is_empty() {
                                let guard = cp_shared.wake_notify.cv.wait(seq).unpoisoned();
                                drop(guard);
                            } else {
                                let (guard, _) = cp_shared
                                    .wake_notify
                                    .cv
                                    .wait_timeout(seq, Duration::from_millis(1))
                                    .unpoisoned();
                                drop(guard);
                            }
                        }
                        cp_shared.cp_sleeping.store(false, Ordering::Relaxed);
                    }
                }) {
                Ok(h) => h,
                Err(_) => {
                    drop(workers);
                    return Err(sys::VK_ERROR_OUT_OF_HOST_MEMORY);
                }
            };

        let queue = Box::new(VrooomQueue {
            header: DispatchableHeader::new(),
            device: core::ptr::null_mut(),
            family_index: 0,
            queue_index: 0,
        });
        let protected_queue = Box::new(VrooomQueue {
            header: DispatchableHeader::new(),
            device: core::ptr::null_mut(),
            family_index: 0,
            queue_index: 1,
        });

        let mut dev = Box::new(VrooomDevice {
            header: DispatchableHeader::new(),
            body: core::mem::ManuallyDrop::new(VrooomDeviceBody {
                physical_device,
                queue,
                protected_queue,
                cp_shared,
                cp_thread: Some(cp_thread),
                _workers: Some(workers),
                pools,
                memory_report_callbacks: Vec::new(),
                disable_pipeline_binary_internal_cache: false,
                enabled_extensions: std::collections::HashSet::new(),
            }),
            body_dropped: false,
        });
        let dev_ptr: *mut VrooomDevice = &mut *dev;
        dev.queue.device = dev_ptr;
        dev.protected_queue.device = dev_ptr;
        Ok(dev)
    }

    /// Tear down all device threads, pools, and allocations immediately, then zero the
    /// `DispatchableHeader` and briefly quarantine the empty shell in a bounded FIFO.
    ///
    /// Vulkan-Loader releases prior to 1.4.345 (PR #1866) call `icd->vkDestroyDevice` before
    /// unlinking the device from `icd_term->logical_device_list` and without holding
    /// `loader_lock` against concurrent `vkGetDeviceProcAddr` walks. Freeing the `VkDevice`
    /// allocation immediately lets glibc tcache overwrite offset 0 with a mangled next-pointer
    /// that a concurrent `vkGetDeviceProcAddr` dereferences (SIGSEGV). Storing `0` at offset 0
    /// causes the loader walk to skip the entry cleanly while keeping 100% of device resources
    /// freed immediately and bounding retired shell memory to 64 tiny inert structs.
    pub fn destroy_and_quarantine(mut dev: Box<Self>) {
        const RETIRED_DEVICE_SHELL_CAP: usize = 64;
        const _: () = assert!(
            core::mem::size_of::<sys::VK_LOADER_DATA>() == core::mem::size_of::<usize>()
                && core::mem::align_of::<sys::VK_LOADER_DATA>() == core::mem::align_of::<usize>()
        );

        struct RetiredDeviceShell {
            _shell: Box<VrooomDevice>,
        }
        // SAFETY: `body` is already dropped (`body_dropped == true`); the inert shell holds
        // only a zeroed `DispatchableHeader` and dead storage awaiting deallocation.
        unsafe impl Send for RetiredDeviceShell {}

        static RETIRED_SHELLS: std::sync::OnceLock<
            Mutex<std::collections::VecDeque<RetiredDeviceShell>>,
        > = std::sync::OnceLock::new();

        crate::stats::dump_now(&dev.pools);
        if !dev.body_dropped {
            dev.body_dropped = true;
            // SAFETY: `body_dropped` guards against double drop here and in `Drop for VrooomDevice`.
            unsafe { core::mem::ManuallyDrop::drop(&mut dev.body) };
        }
        crate::perfetto::sync_writer();
        // SAFETY: `dev.header.loader_data` has identical size and alignment to `usize` (asserted
        // above), and `dev` is exclusively owned by this `Box`. Storing 0 with Release ordering
        // ensures any racing Vulkan-Loader < 1.4.345 lookup reads NULL instead of allocator trash.
        unsafe {
            let hdr_ptr = core::ptr::addr_of_mut!(dev.header.loader_data) as *mut usize;
            core::sync::atomic::AtomicUsize::from_ptr(hdr_ptr).store(0, Ordering::Release);
        }
        let evicted = {
            let mut q = RETIRED_SHELLS
                .get_or_init(|| {
                    Mutex::new(std::collections::VecDeque::with_capacity(
                        RETIRED_DEVICE_SHELL_CAP,
                    ))
                })
                .lock()
                .unpoisoned();
            let old = if q.len() >= RETIRED_DEVICE_SHELL_CAP {
                q.pop_front()
            } else {
                None
            };
            q.push_back(RetiredDeviceShell { _shell: dev });
            old
        };
        drop(evicted);
    }
}

impl Drop for VrooomDevice {
    fn drop(&mut self) {
        if !self.body_dropped {
            self.body_dropped = true;
            // SAFETY: `body_dropped` ensures `body` is dropped at most once.
            unsafe { core::mem::ManuallyDrop::drop(&mut self.body) };
        }
    }
}

impl Drop for VrooomDeviceBody {
    fn drop(&mut self) {
        self.cp_shared.shutdown.store(true, Ordering::Release);
        self.cp_shared.wake_notify.notify_all();
        if let Some(h) = self.cp_thread.take() {
            let _ = h.join();
        }
        // Join all scheduler workers BEFORE advancing JIT retirement epochs so no worker
        // can still be executing retired shader/sampler machine code when slabs unmap.
        drop(self._workers.take());
        // Release hot shader/sampler caches and advance double-buffered retirement epochs
        // so all JIT slabs unmap cleanly on device destruction.
        self.cp_shared.sampler_cache.advance_epoch();
        self.cp_shared.sampler_cache.advance_epoch();
        self.cp_shared.jit_arena.advance_epoch();
        self.cp_shared.jit_arena.advance_epoch();
        self.cp_shared.jit_arena.clear_hot_shader_caches();
        if crate::stats::profile_enabled() {
            crate::stats::prof_touch_origin(self.cp_shared.scheduler.config.worker_threads);
            crate::stats::prof_add_sched_idle(
                self.cp_shared
                    .scheduler
                    .worker_spin_ns
                    .load(Ordering::Relaxed),
                self.cp_shared
                    .scheduler
                    .worker_sleep_ns
                    .load(Ordering::Relaxed),
                self.cp_shared
                    .scheduler
                    .worker_sleep_count
                    .load(Ordering::Relaxed),
            );
        }
        vrooom_jit::SharedCachePool::discard_idle_textures_if_init();
        crate::stats::dump_profile();
        vrooom_jit::hist::dump_workload_histograms_on_drop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fence_wait_many_any_wakes_immediately_and_shared_deadline() {
        let wake = WakeNotify::new();
        let f0 = Arc::new(FenceState::new_with_export_and_wake(
            false,
            0,
            Some(Arc::clone(&wake)),
        ));
        let f1 = Arc::new(FenceState::new_with_export_and_wake(
            false,
            0,
            Some(Arc::clone(&wake)),
        ));
        let f1_sig = Arc::clone(&f1);
        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_millis(15));
            f1_sig.signal();
        });
        let t0 = Instant::now();
        // wait_all = false MUST wake promptly when f1 signals while f0 stays unsignaled!
        let ok_any = FenceState::wait_many(
            &[Arc::clone(&f0), Arc::clone(&f1)],
            false,
            5_000_000_000,
            &wake,
        );
        let elapsed_any = t0.elapsed();
        handle.join().unwrap();
        assert!(
            ok_any,
            "wait_many(wait_all=false) must succeed when fence 1 signals"
        );
        assert!(
            elapsed_any < Duration::from_secs(2),
            "wait_many(wait_all=false) stalled waiting on fence 0: {elapsed_any:?}"
        );

        // wait_all = true with f0 still unsignaled must respect shared deadline and return false.
        let t1 = Instant::now();
        let ok_all = FenceState::wait_many(
            &[Arc::clone(&f0), Arc::clone(&f1)],
            true,
            25_000_000, // 25ms
            &wake,
        );
        assert!(!ok_all);
        assert!(t1.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn cross_queue_wait_events_does_not_deadlock_cp() {
        let dev = VrooomDevice::create(core::ptr::null());
        let ev = Arc::new(EventState::new());
        let ev_h = {
            let mut events = dev.pools.events.lock().unpoisoned();
            let (slot, gen) = events.insert(Arc::clone(&ev)).expect("insert event");
            GenHandle::pack(HandleKind::Event, slot, gen)
        };
        let fence_wait = Arc::new(FenceState::new_with_export_and_wake(
            false,
            0,
            Some(Arc::clone(&dev.cp_shared.wake_notify)),
        ));
        let fence_set = Arc::new(FenceState::new_with_export_and_wake(
            false,
            0,
            Some(Arc::clone(&dev.cp_shared.wake_notify)),
        ));

        let mut cb_wait = Box::new(VrooomCommandBuffer {
            header: DispatchableHeader::new(),
            device: core::ptr::null_mut(),
            pool_handle: GenHandle::NULL,
            level: sys::VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            recording: false,
            last_submit_seq: AtomicU64::new(0),
            tokens: TokenChunk::new_with_dispatch(&CP_DISPATCH_TABLE, CP_END_SLAB_FN),
            as_jobs: Vec::new(),
            secondary_snapshot: None,
            kept_secondaries: Vec::new(),
            kept_push_layouts: Vec::new(),
        });
        let mut wait_payload = CmdWaitEventsPayload {
            event_count: 1,
            _pad: 0,
            events: [0; 16],
        };
        wait_payload.events[0] = ev_h.0;
        let _ = cb_wait
            .tokens
            .push_pod(CmdOpcode::WaitEvents, 0, &wait_payload);

        let mut cb_set = Box::new(VrooomCommandBuffer {
            header: DispatchableHeader::new(),
            device: core::ptr::null_mut(),
            pool_handle: GenHandle::NULL,
            level: sys::VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            recording: false,
            last_submit_seq: AtomicU64::new(0),
            tokens: TokenChunk::new_with_dispatch(&CP_DISPATCH_TABLE, CP_END_SLAB_FN),
            as_jobs: Vec::new(),
            secondary_snapshot: None,
            kept_secondaries: Vec::new(),
            kept_push_layouts: Vec::new(),
        });
        let set_payload = CmdEventPayload {
            event: ev_h.0,
            stage_mask: sys::VK_PIPELINE_STAGE_ALL_COMMANDS_BIT as u64,
        };
        let _ = cb_set.tokens.push_pod(CmdOpcode::SetEvent, 0, &set_payload);

        // Submit WaitEvents FIRST on queue 0, then SetEvent SECOND on queue 1.
        // Without cooperative cross-queue pumping, queue 0 deadlocks the CP thread permanently!
        let mut pkt_wait = SubmitPacket {
            epoch: dev.cp_shared.next_epoch.fetch_add(1, Ordering::AcqRel),
            submit_seq: dev.cp_shared.submitted_count.fetch_add(1, Ordering::SeqCst) + 1,
            queue_index: 0,
            cmd_buffers: [core::ptr::null(); SUBMIT_INLINE_CMDS],
            cmd_count: 1,
            extra_cmds: Vec::new(),
            wait_semaphores: Default::default(),
            wait_values: [0; 8],
            wait_sem_count: 0,
            extra_waits: Vec::new(),
            signal_semaphores: Default::default(),
            signal_values: [0; 8],
            signal_sem_count: 0,
            extra_signals: Vec::new(),
            fence: Some(Arc::clone(&fence_wait)),
            trace_flow_id: 0,
        };
        pkt_wait.cmd_buffers[0] = &*cb_wait as *const VrooomCommandBuffer;
        assert!(dev.cp_shared.submit_ring.try_push(pkt_wait).is_ok());
        dev.cp_shared.wake_cp();

        // Give CP a brief moment to enter WaitEvents before queue 1's SetEvent arrives.
        thread::sleep(Duration::from_millis(5));

        let mut pkt_set = SubmitPacket {
            epoch: dev.cp_shared.next_epoch.fetch_add(1, Ordering::AcqRel),
            submit_seq: dev.cp_shared.submitted_count.fetch_add(1, Ordering::SeqCst) + 1,
            queue_index: 1,
            cmd_buffers: [core::ptr::null(); SUBMIT_INLINE_CMDS],
            cmd_count: 1,
            extra_cmds: Vec::new(),
            wait_semaphores: Default::default(),
            wait_values: [0; 8],
            wait_sem_count: 0,
            extra_waits: Vec::new(),
            signal_semaphores: Default::default(),
            signal_values: [0; 8],
            signal_sem_count: 0,
            extra_signals: Vec::new(),
            fence: Some(Arc::clone(&fence_set)),
            trace_flow_id: 0,
        };
        pkt_set.cmd_buffers[0] = &*cb_set as *const VrooomCommandBuffer;
        assert!(dev.cp_shared.submit_ring.try_push(pkt_set).is_ok());
        dev.cp_shared.wake_cp();

        let ok = FenceState::wait_many(
            &[fence_wait, fence_set],
            true,
            3_000_000_000, // 3s
            &dev.cp_shared.wake_notify,
        );
        assert!(ok, "cross-queue WaitEvents/SetEvent deadlocked CP thread!");
        assert!(ev.is_set());
        dev.cp_shared.wait_cp_idle();
        drop(cb_wait);
        drop(cb_set);
        VrooomDevice::destroy_and_quarantine(dev);
    }
}
