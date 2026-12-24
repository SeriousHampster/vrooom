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

//! Depth / Stencil buffer formats (`D24_UNORM_S8_UINT`, `X8_D24_UNORM_PACK32`,
//! `D32_SFLOAT`, `D32_SFLOAT_S8_UINT`, `D16_UNORM`, `S8_UINT`), full Vulkan
//! stencil test/op evaluation, portable `fearless_simd` tile Early-Z/DS kernels,
//! 4× MSAA depth/stencil execution & resolve, and per-8×8-tile `HiZTable`.
//!
//! ## Module Map
//! - [`scalar`]: Format queries, D16/D24 quantization, single-pixel read/write,
//!   fast attachment clears, compare/stencil ops, and linear wave accessors.
//! - [`tile`]: Portable `fearless_simd` 1× L1-cached quad-linear Early-Z & DS tile kernels.
//! - [`msaa_hiz`]: 4× MSAA Early-Z/DS/resolve and hierarchical-Z (`HiZTable`).

mod msaa_hiz;
mod scalar;
mod tile;

#[cfg(test)]
mod tests;

pub use msaa_hiz::{
    ds_wave_attachment_msaa4_generic, ds_wave_tile_msaa4, ds_wave_tile_msaa4_s8,
    early_z_tile_msaa4, resolve_depth_stencil_attachment_msaa4, stencil_face_allows_early_z_reject,
    AttachmentTrackKey, HiZResult, HiZTable, HiZTile,
};
pub use scalar::{
    apply_stencil_op, cached_depth_tile_layout, clear_depth_stencil_attachment, depth_compare,
    depth_stencil_bpp, format_has_depth, format_has_stencil, is_cached_depth_32_format,
    mask_stencil_write, quantize_d16, quantize_d24, quantize_depth_for_format,
    read_depth_stencil_sample, resolve_ds_wave_fn, resolve_early_z_fn, stencil_compare,
    write_depth_stencil_sample, DepthTileSummary, DsWaveFn, EarlyZWaveFn, StencilFaceState,
};
#[cfg(test)]
pub use scalar::{read_depth_stencil, write_depth_stencil};
pub use tile::{
    ds_wave_tile_1x, ds_wave_tile_32, early_ds_tile_1x, early_z_tile_1x, early_z_tile_32,
};
