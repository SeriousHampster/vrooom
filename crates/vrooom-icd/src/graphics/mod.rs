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

//! Milestone 2 Software Graphics Pipeline Execution Engine:
//! - Vulkan graphics object states (`ImageState`, `ImageViewState`, `RenderPassState`,
//!   `FramebufferState`, `GraphicsPipelineState`)
//! - Fixed-size zero-alloc `GraphicsArena` hosting `SuperTileScheduler<65536>`,
//!   demand-zeroed `TriangleSetupPool<65536>`, and lazy `StateRing<GraphicsDrawState, 1024>`
//! - Super-tile-sharded parallel geometry, binning, and tile rasterizer
//! - Pull-model Cranelift Fragment Shader execution + ROP (depth test, alpha blend, format pack)
//! - Vertex input SOA gatherer + `vkCmdCopyImageToBuffer` + attachment clears.
//!
//! ## Module Map
//! - [`tile_cache`]: `ScreenTileCacheManager`, `SuperTileCache`, quarter pools, `SubpassDirtyTracker`,
//!   `StencilDirtyTracker`, `ColorCachePlan`, and per-worker wave scratch pools.
//! - [`state`]: Vulkan graphics object states (`ImageState`, `ImageViewState`, `BufferViewState`,
//!   `RenderPassState`, `FramebufferState`, `GraphicsPipelineState`, `GraphicsDrawState`,
//!   `GeomBatchParams`, `ParallelGeomBatch`, `TransferTask`).
//! - [`arena`]: `GraphicsArena`, `InBandClearPool`, parallel transfer bands, super-tile execution
//!   (`run_one_supertile`), in-band clears, and triangle tile rasterization.
//! - [`geom_shard`]: Parallel geometry-sharding VS/clip/setup/binning (`execute_one_geom_shard`,
//!   `execute_one_bin_bucket`).
//! - [`frag_wave`]: Inline 1× and 4× MSAA fragment wave execution (`execute_fragment_wave_inline`,
//!   `execute_fragment_wave_msaa4_inline`).
//! - [`transfer`]: Image/buffer copies, blits (`vrooom_rop::blit`), and color/depth image clears.
//! - [`vertex`]: Zero-alloc vertex input SOA gatherer, format decoders, and line stipple mask.
//! - `tests`: Graphics pipeline, tile-cache, blit, and rasterization unit tests.

mod arena;
mod frag_wave;
mod geom_shard;
mod state;
mod tile_cache;
mod transfer;
mod vertex;

#[cfg(test)]
mod tests;

pub use self::arena::*;
pub use self::state::*;
pub use self::tile_cache::*;
pub use self::transfer::*;
pub use self::vertex::*;

use core::cell::{RefCell, UnsafeCell};
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use vrooom_cmd::{
    CmdBlitImagePayload, CmdClearColorImagePayload, CmdClearDepthStencilImagePayload,
    CmdCopyBufferToImagePayload, CmdCopyImagePayload, CmdCopyImageToBufferPayload,
};
use vrooom_jit::{
    astc, bc, etc2, f16_to_f32_bits, has_write_texel, resolve_fmt_codec_id, ycbcr,
    CompiledFragmentShader, CompiledGeometryShader, CompiledVertexShader, DescriptorBufferBinding,
    DescriptorImageBinding, DescriptorSamplerBinding, DescriptorTable, FragmentWaveContext,
    SharedCachePool, VertexWaveContext, DESC_PAGE_MASK, DESC_PAGE_SHIFT, DESC_PAGE_SIZE,
    EMPTY_BUF_PAGE, EMPTY_IMG_PAGE, EMPTY_SAMP_PAGE, FS_FLAG_SKIP_DEPTH, IMG_CHROMA_UNCACHED_RO,
    IMG_LAYOUT_ASTC_LDR, IMG_LAYOUT_BC, IMG_LAYOUT_ETC2_EAC, IMG_LAYOUT_LINEAR,
    IMG_LAYOUT_YCBCR_MULTIPLANE, IMG_LAYOUT_YCBCR_PACKED422, MAX_MIP_LEVELS,
    MAX_PUSH_CONSTANT_BYTES, VIEW_TYPE_BUFFER, Z_QUAD_F32_LUT,
};
use vrooom_rast::{
    clip_triangle_vulkan_guard_band, evaluate_supertile_conservative, evaluate_supertile_generic,
    evaluate_tile_8x8, evaluate_tile_8x8_msaa4, evaluate_tile_8x8_subpixel,
    precheck_triangle_from_wave, precheck_triangle_pretransformed, pretransform_wave_soa,
    ClipVertex, CullMode, Fixed24_8, FrontFace, PixelRect, PretransformedWave, RasterOptions,
    SampleLocations, SuperTileCover, TileEvalMsaa4, TriangleSetup, TriangleSetupPool, Viewport,
    MAX_VARYING_SCALARS, Z_ORDER_QUAD_OFFSETS,
};
use vrooom_sched::{
    box_zeroed_array, morton_st_idx, morton_st_xy, morton_tile_idx, BinTriRef, CachePadded,
    MagazineIndexPool, SuperTileScheduler, SuperTileSize, ZeroedArray, BIN_BLOCK_TRIS,
    CP_WORKER_ID, MAX_SUPER_TILES, NONE_IDX, ST_L1_WORDS, TILE_GRID_DIM,
};
use vrooom_vk::formats::format_info;
use vrooom_vk::{sys, GenHandle};

use crate::depth_stencil::{
    apply_depth_bounds_attachment_1x, apply_depth_bounds_attachment_msaa4,
    apply_depth_bounds_tile_1x, apply_depth_bounds_tile_msaa4, apply_stencil_op,
    cached_depth_tile_layout, clear_depth_stencil_attachment, depth_stencil_bpp,
    ds_wave_attachment_msaa4_generic, ds_wave_tile_1x, ds_wave_tile_msaa4, ds_wave_tile_msaa4_s8,
    early_ds_tile_1x, early_z_tile_1x, early_z_tile_msaa4, format_has_depth, format_has_stencil,
    is_cached_depth_32_format, mask_stencil_write, quantize_d16, quantize_d24,
    resolve_depth_stencil_attachment_msaa4, stencil_compare, stencil_face_allows_early_z_reject,
    AttachmentTrackKey, DepthBounds, DepthTileSummary, DsWaveFn, EarlyZWaveFn, HiZResult, HiZTable,
    StencilFaceState,
};
use crate::device::BufferState;
use crate::rop::{
    all_sample_cov_full, blend_uses_src1, cached_color_tile_layout, clear_color_attachment_fast,
    fetch_tile_1x, fetch_tile_msaa4, fetch_tile_msaa4_d32s8, fetch_tile_msaa4_u8,
    flush_supertile_row_32, flush_supertile_row_64, flush_tile_1x, flush_tile_msaa4,
    flush_tile_msaa4_d32s8, flush_tile_msaa4_u8, is_cached_color_32_format,
    is_noop_alpha_over_wave, is_opaque_full_blend, read_color_pixel_fast,
    resolve_color_attachment_msaa4, resolve_image_region_msaa4, resolve_tile_msaa4_to_dst,
    resolve_tile_msaa4_to_u32, write_color_pixel_fast, write_rt_attachment_msaa4_generic,
    write_rt_tile_msaa4_u32, write_rt_tile_msaa4_u8, RtTileFn, RtWaveFn, TileMsaa4, TileMsaa4S8,
    TileU32,
};

pub const MAX_RENDER_PASSES: usize = 2048;
pub const MAX_FRAMEBUFFERS: usize = 2048;

pub const BIN_BLOCK_POOL_CAP: usize = 65536;
pub const TRI_POOL_CAP: usize = 65536;
pub const IN_BAND_CLEAR_POOL_CAP: usize = 2048;
/// Sentinel `BinTriRef::tri_idx` encoding an in-band per-supertile `vkCmdClearAttachments`
/// command (ordered strictly in FIFO submission order without a global worker drain barrier).
pub const IN_BAND_CLEAR_TRI_IDX: u32 = u32::MAX - 1;
pub const GRAPHICS_STATE_RING_CAP: usize = 1024;
pub const MAX_GEOM_SHARDS: usize = 64;
pub const GEOM_MACRO_CHUNK_TRIS: u32 = 8_192;
pub const NUM_BIN_BUCKETS: usize = 32;

pub use vrooom_rop::{
    ActiveAttachment, ColorBlendState, FastClearPlane, FastClearTable, MsaaPackedTable,
};
