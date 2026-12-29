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

//! VROOOM Texture Sampling, Compressed Decoders (BC1–BC7/ASTC/ETC2), Y'CbCr Conversion,
//! Shared Tile Cache, and Descriptor ABI crate (zero Cranelift / zero WSI dependencies).
//!
//! ## Module Map
//! - [`abi`]: Descriptor table & wave/quad texture ABI (`DescriptorTable`, `TexWaveRequest`,
//!   `WaveSampleFn`, `SpecializedSampleFn`, `TexelReadFn`, `TexelWriteFn`).
//! - [`texture`]: Portable `fearless_simd` wave & quad texture samplers, format pack/unpack,
//!   storage image ops, and SSBO atomics.
//! - [`astc`]: ASTC LDR 2D block decoder + per-thread block cache.
//! - [`bc`]: BC1–BC7 (S3TC / RGTC / BPTC) 4×4 block decoder + per-thread block cache.
//! - [`etc2`]: ETC2 / EAC block decoder + per-thread block cache.
//! - [`ycbcr`]: Multi-plane & packed-422 Y'CbCr sampling and colorspace conversion.
//! - [`shared_cache`]: Lock-free shared 64 KiB read-only 2D texture tile & RT chunk cache pool.
//! - [`hist`]: Optional (`--features workload-hist`) zero-contention sampling/ROP histograms.

pub mod abi;
pub mod astc;
pub mod bc;
pub mod etc2;
pub mod hist;
pub mod shared_cache;
pub mod texture;
pub mod ycbcr;

pub use abi::{
    empty_buf_dir_ptr, empty_img_dir_ptr, empty_samp_dir_ptr, fallback_specialized_sample,
    DescriptorBufferBinding, DescriptorBufferSetBinding, DescriptorImageBinding,
    DescriptorSamplerBinding, DescriptorSetExt, DescriptorTable, ImageAuxData, ImageMipsAux,
    ImageMsaaAux, ImageYcbcrAux, SpecializedSampleFn, TexWaveRequest, TexelReadFn, TexelWriteFn,
    WaveSampleFn, DB_DESC_SIZE_AS, DB_DESC_SIZE_BUFFER, DB_DESC_SIZE_COMBINED, DB_DESC_SIZE_IMAGE,
    DB_DESC_SIZE_SAMPLER, DB_OFFSET_ALIGNMENT, DESC_PAGE_MASK, DESC_PAGE_SHIFT, DESC_PAGE_SIZE,
    EMPTY_BUF_PAGE, EMPTY_IMG_PAGE, EMPTY_SAMP_PAGE, IMG_CHROMA_UNCACHED_RO, IMG_LAYOUT_ASTC_LDR,
    IMG_LAYOUT_BC, IMG_LAYOUT_ETC2_EAC, IMG_LAYOUT_LINEAR, IMG_LAYOUT_YCBCR_MULTIPLANE,
    IMG_LAYOUT_YCBCR_PACKED422, MAX_BINDINGS_PER_SET, MAX_DESCRIPTOR_SETS,
    MAX_DYNAMIC_BUFFERS_PER_SET, MAX_MIP_LEVELS, MAX_PUSH_CONSTANT_BYTES, MAX_SAMPLE_SITES,
    MAX_WAVE_LANES, VIEW_TYPE_BUFFER,
};
pub use shared_cache::{SharedCachePool, SHARED_CHUNK_BYTES};
pub use texture::{
    f16_to_f32_bits, f32_to_f16_bits, has_write_texel, linear_to_srgb_u8, resolve_fmt_codec_id,
    resolve_texel_read_fn, resolve_texel_read_fn_with_aspect, resolve_texel_write_fn,
    srgb_u8_to_linear, TexelCodecEntry, CODEC_ID_UNRESOLVED, CODEC_ID_UNSUPPORTED, CODEC_TABLE,
};

/// Cached runtime SIMD level detected once per process via `fearless_simd::Level::new()`.
#[inline(always)]
pub fn simd_level() -> fearless_simd::Level {
    fearless_simd::Level::new()
}
