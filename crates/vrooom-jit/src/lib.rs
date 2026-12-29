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

//! Configurable wide-wave SIMD shader JIT compiler (Cranelift) for VROOOM
//! supporting Compute (including variable subgroup sizes `4/8/16/32/64`), Vertex,
//! Geometry, and Pull-Model Fragment shaders.

pub mod compiler;
pub mod jit_arena;
pub mod rt;
pub mod runtime;
pub mod sampler_jit;

pub use vrooom_tex::{astc, bc, etc2, hist, shared_cache, texture, ycbcr};

pub use compiler::{
    compile_compute_shader, compile_compute_shader_in_arena,
    compile_compute_shader_in_arena_with_db, compile_compute_shader_with_spec,
    compile_compute_shader_with_spec_and_remap, compile_compute_shader_with_subgroup_size,
    compile_fragment_shader, compile_fragment_shader_in_arena,
    compile_fragment_shader_in_arena_with_db, compile_fragment_shader_with_spec,
    compile_fragment_shader_with_spec_and_remap, compile_geometry_shader,
    compile_geometry_shader_in_arena, compile_geometry_shader_in_arena_with_db,
    compile_geometry_shader_with_spec, compile_geometry_shader_with_spec_and_remap,
    compile_vertex_shader, compile_vertex_shader_in_arena, compile_vertex_shader_in_arena_with_db,
    compile_vertex_shader_with_spec, compile_vertex_shader_with_spec_and_remap, CompileError,
    CompiledComputeShader, CompiledFragmentShader, CompiledGeometryShader, CompiledVertexShader,
    XfbLayout, XfbOutputEntry, XfbSource, MAX_CU_OVERFLOW_SPILL,
};
pub use jit_arena::{
    cached_native_isa, hash_shader_content, hash_shader_content_with_subgroup_size,
    hash_shader_content_with_subgroup_size_and_db, sha256_tagged, JitArenaPool, JitArenaStats,
    JitCodeLease, Sha256,
};
pub use runtime::{
    empty_buf_dir_ptr, empty_img_dir_ptr, empty_samp_dir_ptr, register_as_range,
    register_device_memory_range, unregister_as_range, unregister_as_ranges_in,
    unregister_device_memory_range, validate_as_ptr, validate_device_addr_range,
    ComputeWaveContext, ComputeWaveFn, DbBindingDesc, DbPipelineLayoutDesc, DbSetLayoutDesc,
    DescriptorBufferBinding, DescriptorBufferSetBinding, DescriptorImageBinding,
    DescriptorSamplerBinding, DescriptorSetExt, DescriptorTable, FragmentWaveContext,
    FragmentWaveFn, GeometryWaveContext, GeometryWaveFn, GsInVertex, GsOutVertex, SubgroupScratch,
    TexWaveRequest, TexelReadFn, TexelWriteFn, VertexWaveContext, VertexWaveFn, WaveSampleFn,
    WaveWidth, DB_DESC_SIZE_AS, DB_DESC_SIZE_BUFFER, DB_DESC_SIZE_COMBINED, DB_DESC_SIZE_IMAGE,
    DB_DESC_SIZE_SAMPLER, DB_OFFSET_ALIGNMENT, DESC_PAGE_MASK, DESC_PAGE_SHIFT, DESC_PAGE_SIZE,
    EMPTY_BUF_PAGE, EMPTY_IMG_PAGE, EMPTY_SAMP_PAGE, FS_FLAG_SKIP_DEPTH, IMG_CHROMA_UNCACHED_RO,
    IMG_LAYOUT_ASTC_LDR, IMG_LAYOUT_BC, IMG_LAYOUT_ETC2_EAC, IMG_LAYOUT_LINEAR,
    IMG_LAYOUT_YCBCR_MULTIPLANE, IMG_LAYOUT_YCBCR_PACKED422, MAX_BINDINGS_PER_SET,
    MAX_DESCRIPTOR_SETS, MAX_DYNAMIC_BUFFERS_PER_SET, MAX_MIP_LEVELS, MAX_PUSH_CONSTANT_BYTES,
    MAX_SAMPLE_SITES, MAX_WAVE_LANES, SG_PHASE_BIT, VIEW_TYPE_BUFFER, Z_QUAD_F32_LUT,
    Z_QUAD_XY_LUT,
};
pub use sampler_jit::{
    CompiledSamplerHelper, SampleSiteDesc, SamplerCacheKey, SamplerHelperCache, SpecializedSampleFn,
};
pub use shared_cache::{SharedCachePool, SHARED_CHUNK_BYTES};
pub use texture::{
    f16_to_f32_bits, f32_to_f16_bits, has_write_texel, linear_to_srgb_u8, resolve_fmt_codec_id,
    resolve_texel_read_fn, resolve_texel_read_fn_with_aspect, resolve_texel_write_fn,
    srgb_u8_to_linear,
};

use vrooom_spirv::{SpirvDecodeError, SpirvModuleView};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ShaderStage {
    Vertex,
    Geometry,
    Fragment,
    Compute,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ShaderSummary {
    pub stage: ShaderStage,
    pub wave_width: WaveWidth,
    pub spirv_major: u8,
    pub spirv_minor: u8,
    pub id_bound: u32,
    pub instruction_count: u32,
}

/// Inspect and validate a SPIR-V module without dynamic heap allocation.
pub fn inspect_spirv(
    words: &[u32],
    stage: ShaderStage,
    wave_width: WaveWidth,
) -> Result<ShaderSummary, SpirvDecodeError> {
    let view = SpirvModuleView::parse(words)?;
    let mut instruction_count = 0u32;
    for inst in view.instructions() {
        let _ = inst?;
        instruction_count += 1;
    }
    Ok(ShaderSummary {
        stage,
        wave_width,
        spirv_major: view.header.version_major,
        spirv_minor: view.header.version_minor,
        id_bound: view.header.bound,
        instruction_count,
    })
}
