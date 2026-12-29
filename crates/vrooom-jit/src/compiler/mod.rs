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

//! Cranelift wide-wave (`W = 4 | 16 | 64`) SIMD SPIR-V compiler for Compute,
//! Vertex, and Pull-Model Fragment shaders.
//!
//! Each compiled shader takes a single stage context pointer (`ComputeWaveContext`,
//! `VertexWaveContext`, or `FragmentWaveContext`) and loops over `S = wave_width / 4`
//! strips of 128-bit `F32X4`/`I32X4` SIMD vectors:
//! - Uniform wave state (workgroup IDs, descriptors, `TriangleSetup` parameters)
//!   is loaded ONCE in the wave prologue.
//! - Sparse strips (`(exec_mask >> (strip * 4)) & 0xF == 0`) are skipped immediately.
//! - Fragment shaders use **pull-model barycentric interpolation**: the prologue
//!   computes linear `(\beta_1, \beta_2)` and perspective `(I, J)` once per 2×2 quad,
//!   and every varying `OpLoad` pulls `(P0, P10, P20)` from `TriangleSetup` in 2 FMAs
//!   and zero divisions.
//!
//! ## Module Map
//! - [`mod.rs`](self): Public shader result types (`CompiledComputeShader`, `CompiledVertexShader`,
//!   `CompiledGeometryShader`, `CompiledFragmentShader`, `XfbLayout`), `compile_*_shader*` entrypoints,
//!   JIT module setup, and CLIF vconst demotion.
//! - [`prepass`]: Stage I/O slot collectors, `FsStaticInfo`, SPIR-V const folding, CFG simplification,
//!   helper inlining, small const loop unrolling, wave-tex batch planning, and FS static analysis.
//! - [`helpers`]: Runtime math & texture helper declarations/imports (`MathHelperIds`, `MathHelperRefs`).
//! - [`lower_core`]: `WaveLowerer` state, `SimdVal`/`PtrVal`/`ResourceVal`, f16 quantization,
//!   ray-query helpers, and SSA/constant evaluation.
//! - [`wave_entry`]: `emit_wave_function` (stage prologues/epilogues, pull-model FS barycentrics,
//!   barrier coroutine save/restore/dispatch) and wave-batched texture prepasses.
//! - [`structured_cf`]: PHIs, structured CF (`emit_region*`, loops, switches), helper call inlining,
//!   and cross-strip subgroup synchronization helpers.
//! - [`ptr`]: Pointer resolution, access chains, buffer base/size loaders, masked/raw memory
//!   element ops, FS pull-varying interpolation, and GS input vertex helpers.
//! - [`mem_ops`]: `emit_load`/`emit_store`, uniform RO loads, and typed/raw memory loads & stores.
//! - [`alu`]: Quad derivatives, SIMD transcendentals, lane math, GLSL.std.450 (`emit_ext_inst`),
//!   and main SPIR-V opcode dispatch (`emit_inst`).
//! - [`image`]: Image sample/gather/query/fetch/read/write, inline 2D fast paths, `OpArrayLength`,
//!   and `OpImageTexelPointer`.
//! - [`dot_atomic`]: Atomic memory ops, SIMD integer dot products (`Op*Dot`/`*AccSat`), lane
//!   packing helpers, and int/float comparisons.
//! - [`subgroup`]: Narrow (W=4) and wide (`subgroup_size ∈ {8, 16, 32, 64}`) `OpGroupNonUniform*`
//!   subgroup lowering over `SubgroupScratch`.
//! - `tests`: Unit and end-to-end JIT shader execution tests.

mod alu;
mod dot_atomic;
mod helpers;
mod image;
mod lower_core;
mod mem_ops;
mod prepass;
mod ptr;
mod structured_cf;
mod subgroup;
mod wave_entry;

#[cfg(test)]
mod tests;

use self::helpers::*;
use self::lower_core::*;
use self::prepass::*;

use std::collections::{HashMap, HashSet};
use std::mem::offset_of;
use std::sync::{Arc, Mutex};

use cranelift_codegen::cursor::{Cursor, FuncCursor};
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    types, AbiParam, Block, ConstantData, FuncRef, GlobalValueData, InstBuilder, InstructionData,
    MemFlagsData, Opcode, SigRef, Signature, StackSlot, StackSlotData, StackSlotKind, Value,
    ValueDef,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{DataDescription, FuncId, Linkage, Module, ModuleError, ModuleReloc};

use crate::jit_arena::{
    cached_native_isa, compile_profile_enabled, dump_asm_enabled, dump_clif_enabled,
    hash_shader_content_with_subgroup_size_and_db, JitArenaPool, JitCodeLease, JitLeaseReceiver,
};

use vrooom_rast::{
    TriangleSetup, WaveVaryingDst, CLIP_DIST_VARYING_BASE, CULL_DIST_VARYING_BASE,
    MAX_VARYING_SCALARS,
};
use vrooom_spirv::{
    BlockTerminator, BuiltIn, ExecutionModel, GeomInputTopology, GeomOutputTopology, GlslStd450Op,
    MergeInfo, Op, SpirvBlock, SpirvConst, SpirvDecodeError, SpirvFunction, SpirvInst, SpirvModule,
    SpirvType, SpirvValidationError, StorageClass,
};

#[cfg(not(feature = "hardened"))]
use crate::runtime::EMPTY_BUF_PAGE;
use crate::runtime::{
    empty_buf_dir_ptr, empty_img_dir_ptr, empty_samp_dir_ptr, ComputeWaveContext, ComputeWaveFn,
    DbBindingDesc, DbPipelineLayoutDesc, DbSetLayoutDesc, DescriptorBufferBinding,
    DescriptorBufferSetBinding, DescriptorImageBinding, DescriptorSamplerBinding, DescriptorSetExt,
    DescriptorTable, FragmentWaveContext, FragmentWaveFn, GeometryWaveContext, GeometryWaveFn,
    GsInVertex, SubgroupScratch, TexWaveRequest, VertexWaveContext, VertexWaveFn, DB_DESC_SIZE_AS,
    DB_DESC_SIZE_BUFFER, DB_DESC_SIZE_COMBINED, DB_DESC_SIZE_IMAGE, DB_DESC_SIZE_SAMPLER,
    DESC_PAGE_MASK, DESC_PAGE_SHIFT, EMPTY_IMG_PAGE, EMPTY_SAMP_PAGE, FS_FLAG_SKIP_DEPTH,
    MAX_BINDINGS_PER_SET, MAX_DESCRIPTOR_SETS, MAX_SAMPLE_SITES, RUNTIME_SYMBOLS, SG_PHASE_BIT,
};
use crate::sampler_jit::{
    CompiledSamplerHelper, SampleSiteDesc, SamplerCacheKey, SamplerHelperCache,
};
use crate::texture::{
    f16_to_f32_bits, ATOMIC_OP_AND, ATOMIC_OP_COMPARE_EXCHANGE, ATOMIC_OP_EXCHANGE, ATOMIC_OP_FADD,
    ATOMIC_OP_IADD, ATOMIC_OP_ISUB, ATOMIC_OP_LOAD, ATOMIC_OP_OR, ATOMIC_OP_SMAX, ATOMIC_OP_SMIN,
    ATOMIC_OP_STORE, ATOMIC_OP_UMAX, ATOMIC_OP_UMIN, ATOMIC_OP_XOR, SAMPLE_FLAG_ARRAYED,
    SAMPLE_FLAG_BIAS, SAMPLE_FLAG_CONST_OFFSET, SAMPLE_FLAG_CONST_OFFSETS, SAMPLE_FLAG_DIM_1D,
    SAMPLE_FLAG_DIM_3D, SAMPLE_FLAG_DIM_BUFFER, SAMPLE_FLAG_DIM_CUBE, SAMPLE_FLAG_DREF,
    SAMPLE_FLAG_DYN_COMP, SAMPLE_FLAG_DYN_OFFSET, SAMPLE_FLAG_EXPLICIT_LOD, SAMPLE_FLAG_HAS_GRAD,
    SAMPLE_FLAG_HAS_MIN_LOD, SAMPLE_FLAG_HAS_SAMPLE, SAMPLE_FLAG_TEXEL_64BIT,
    SAMPLE_FLAG_UNIFORM_LOD_OFFSET,
};

#[derive(Debug)]
pub enum CompileError {
    Decode(SpirvDecodeError),
    Validation(SpirvValidationError),
    MissingEntryPoint(String),
    Unsupported(String),
    Cranelift(String),
    OutOfMemory(String),
}

impl From<SpirvDecodeError> for CompileError {
    fn from(e: SpirvDecodeError) -> Self {
        Self::Decode(e)
    }
}

impl From<SpirvValidationError> for CompileError {
    fn from(e: SpirvValidationError) -> Self {
        Self::Validation(e)
    }
}

/// Maximum per-CU compute coroutine overflow spill buffer (bytes), enforced at both
/// pipeline compile time and compute dispatch time so compiled shaders never drop workgroups.
pub const MAX_CU_OVERFLOW_SPILL: usize = 8 * 1024 * 1024;

/// Owned JIT-compiled compute shader holding its shared-arena `JitCodeLease` alive
/// and refcounting every Cranelift-specialized texture sampler helper it binds.
pub struct CompiledComputeShader {
    _code: JitCodeLease,
    pub entry_fn: ComputeWaveFn,
    pub local_size: [u32; 3],
    pub subgroup_size: u32,
    pub has_control_barrier: bool,
    pub has_cross_strip_subgroup_ops: bool,
    pub has_mem_writes: bool,
    pub workgroup_mem_bytes: u32,
    pub spill_frame_bytes: usize,
    pub sample_sites: Vec<SampleSiteDesc>,
    pub bound_samplers: Mutex<HashMap<SamplerCacheKey, Arc<CompiledSamplerHelper>>>,
}

unsafe impl Send for CompiledComputeShader {}
unsafe impl Sync for CompiledComputeShader {}

impl CompiledComputeShader {
    /// True when execution requires the cooperative coroutine phase stepper (either for
    /// workgroup-scoped `OpControlBarrier` or for `subgroup_size > 4` cross-strip subgroup ops).
    #[inline]
    pub fn needs_coroutine(&self) -> bool {
        self.has_control_barrier || self.has_cross_strip_subgroup_ops
    }

    pub fn resolve_sampler_sites(
        &self,
        desc_table: &mut DescriptorTable,
        cache: &SamplerHelperCache,
    ) {
        resolve_shader_sampler_sites(&self.sample_sites, &self.bound_samplers, desc_table, cache);
    }
}

/// Source of a single captured Transform Feedback scalar output.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum XfbSource {
    Varying(u16),
    Position(u8),
    PointSize,
    ClipDistance(u8),
    CullDistance(u8),
    PrimitiveId,
    Layer,
    ViewportIndex,
}

/// Single scalar write descriptor inside a Transform Feedback vertex record.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct XfbOutputEntry {
    pub buffer: u8,
    pub stream: u8,
    pub offset: u32,
    pub size: u8,
    pub source: XfbSource,
}

/// Complete Transform Feedback capture layout extracted from SPIR-V decorations.
#[derive(Clone, Debug, Default)]
pub struct XfbLayout {
    pub active: bool,
    pub buffer_strides: [u32; 4],
    pub buffer_stream: [u8; 4],
    pub buffer_used: [bool; 4],
    pub entries: Vec<XfbOutputEntry>,
}

/// Owned JIT-compiled vertex shader.
pub struct CompiledVertexShader {
    _code: JitCodeLease,
    pub entry_fn: VertexWaveFn,
    /// Highest varying scalar slot written + 1 (tells triangle setup how many varyings to copy).
    pub output_varying_scalars: usize,
    /// Number of `BuiltIn::ClipDistance` planes written (`0..=8`).
    pub clip_distance_count: usize,
    /// Number of `BuiltIn::CullDistance` planes written (`0..=8`).
    pub cull_distance_count: usize,
    /// True if this vertex shader references `BuiltIn::InstanceIndex` (`gl_InstanceIndex`).
    pub uses_instance_index: bool,
    /// True if this vertex shader writes `BuiltIn::ViewportIndex` (`gl_ViewportIndex`).
    pub writes_viewport_index: bool,
    /// True if this vertex shader writes `BuiltIn::Layer` (`gl_Layer`; `shaderOutputLayer`).
    pub writes_layer: bool,
    /// True if this vertex shader executes storage buffer, BDA, storage image, or atomic writes.
    pub has_mem_writes: bool,
    /// Bitmask of declared vertex input attribute locations (`0..32`).
    pub input_loc_mask: u32,
    /// Subset of `input_loc_mask` whose scalar element type is integer (default W = `1u32`, not `1.0f32`).
    pub input_int_loc_mask: u32,
    pub xfb: XfbLayout,
    pub sample_sites: Vec<SampleSiteDesc>,
    pub bound_samplers: Mutex<HashMap<SamplerCacheKey, Arc<CompiledSamplerHelper>>>,
}

unsafe impl Send for CompiledVertexShader {}
unsafe impl Sync for CompiledVertexShader {}

impl CompiledVertexShader {
    pub fn resolve_sampler_sites(
        &self,
        desc_table: &mut DescriptorTable,
        cache: &SamplerHelperCache,
    ) {
        resolve_shader_sampler_sites(&self.sample_sites, &self.bound_samplers, desc_table, cache);
    }
}

/// Owned JIT-compiled geometry shader.
pub struct CompiledGeometryShader {
    _code: JitCodeLease,
    pub entry_fn: GeometryWaveFn,
    pub input_topology: GeomInputTopology,
    pub output_topology: GeomOutputTopology,
    pub max_vertices: u32,
    pub invocations: u32,
    /// Highest varying scalar slot written + 1.
    pub output_varying_scalars: usize,
    /// Number of `BuiltIn::ClipDistance` planes written (`0..=8`).
    pub clip_distance_count: usize,
    /// Number of `BuiltIn::CullDistance` planes written (`0..=8`).
    pub cull_distance_count: usize,
    pub writes_prim_id: bool,
    pub writes_layer: bool,
    pub writes_viewport_index: bool,
    pub has_mem_writes: bool,
    pub xfb: XfbLayout,
    pub sample_sites: Vec<SampleSiteDesc>,
    pub bound_samplers: Mutex<HashMap<SamplerCacheKey, Arc<CompiledSamplerHelper>>>,
}

unsafe impl Send for CompiledGeometryShader {}
unsafe impl Sync for CompiledGeometryShader {}

impl CompiledGeometryShader {
    pub fn resolve_sampler_sites(
        &self,
        desc_table: &mut DescriptorTable,
        cache: &SamplerHelperCache,
    ) {
        resolve_shader_sampler_sites(&self.sample_sites, &self.bound_samplers, desc_table, cache);
    }
}

/// Owned JIT-compiled pull-model fragment shader.
pub struct CompiledFragmentShader {
    _code: JitCodeLease,
    pub entry_fn: FragmentWaveFn,
    /// Specialized fast entrypoint for full 8×8 (`W=64`, `exec_mask=u64::MAX`, `quad_base=0`),
    /// affine (`q0 == q1 == q2 && |q0| >= 1e-20`), no-depth waves.
    pub fast_affine_nodepth_fn: Option<FragmentWaveFn>,
    /// Specialized fast entrypoint for 8×8 (`W=64`, `quad_base=0`, quad-aligned `exec_mask`),
    /// no-depth, null-centroid waves (affine or perspective) using native-SIMD wave varying
    /// pre-evaluation.
    pub fast_persp_nodepth_fn: Option<FragmentWaveFn>,
    pub input_varying_scalars: usize,
    pub uses_discard: bool,
    pub writes_depth: bool,
    pub uses_frag_coord: bool,
    pub uses_sample_id: bool,
    /// True iff `uses_sample_id` is set AND every use of `gl_SampleID` in this fragment shader
    /// goes exclusively into the `Sample` operand of `OpImageRead` on a `Dim::SubpassData` image
    /// (with no `gl_SamplePosition`, `sample`-qualified inputs, `gl_SampleMaskIn`, `gl_SampleMask`,
    /// or side-effecting memory writes). Allows safely coalescing 4× sample-rate execution to 1×
    /// on 8×8 tiles whose bound subpass input attachments are uniform across all 4 samples.
    pub sample_id_only_for_subpass_load: bool,
    pub uses_sample_pos: bool,
    pub uses_sample_mask_in: bool,
    pub writes_sample_mask: bool,
    pub writes_stencil_ref: bool,
    pub uses_sample_interp: bool,
    pub uses_centroid_interp: bool,
    pub uses_subgroup_ops: bool,
    /// True if this fragment shader reads `BuiltIn::HelperInvocation` or `OpIsHelperInvocationEXT`.
    pub reads_helper_invocation: bool,
    /// True if this fragment shader performs side-effecting memory writes (SSBO/BDA stores,
    /// storage `OpImageWrite`, or atomics). Used to avoid needless pipeline stalls on indirect draws.
    pub has_mem_writes: bool,
    /// True if SPIR-V declared `ExecutionMode::EarlyFragmentTests`.
    pub early_fragment_tests: bool,
    /// Bitmask of scalar varying slots (`0..128`) decorated with `Flat`.
    pub flat_varying_mask: u128,
    /// Bitmask of scalar varying slots (`0..128`) decorated with `NoPerspective`.
    pub nopersp_varying_mask: u128,
    /// Bitmask of fragment color attachment locations (`0..7`) written by this shader.
    pub color_output_mask: u8,
    /// Bitmask of fragment color attachment locations (`0..7`) whose all 4 components (RGBA)
    /// are unconditionally written at top-level control flow (skipping per-wave zero-init).
    pub full_color_output_mask: u8,
    /// True if this fragment shader writes dual-source blend output (`location = 0, index = 1`).
    pub writes_dual_src: bool,
    /// True if all 4 components of dual-source output (`index = 1`) are written unconditionally.
    pub full_dual_src_output: bool,
    pub sample_sites: Vec<SampleSiteDesc>,
    pub bound_samplers: Mutex<HashMap<SamplerCacheKey, Arc<CompiledSamplerHelper>>>,
}

unsafe impl Send for CompiledFragmentShader {}
unsafe impl Sync for CompiledFragmentShader {}

impl CompiledFragmentShader {
    /// True per Vulkan §27.6 when the fragment shader forces per-sample invocation rate
    /// (`gl_SampleID`, `gl_SamplePosition`, or any `sample`-qualified input varying).
    #[inline(always)]
    pub const fn forces_sample_rate(&self) -> bool {
        self.uses_sample_id || self.uses_sample_pos || self.uses_sample_interp
    }

    pub fn resolve_sampler_sites(
        &self,
        desc_table: &mut DescriptorTable,
        cache: &SamplerHelperCache,
    ) {
        resolve_shader_sampler_sites(&self.sample_sites, &self.bound_samplers, desc_table, cache);
    }
}

fn resolve_shader_sampler_sites(
    sites: &[SampleSiteDesc],
    shader_refs: &Mutex<HashMap<SamplerCacheKey, Arc<CompiledSamplerHelper>>>,
    desc_table: &mut DescriptorTable,
    cache: &SamplerHelperCache,
) {
    for (site_id, site) in sites.iter().take(MAX_SAMPLE_SITES).enumerate() {
        let iset = site.img_set as usize;
        let ibind = site.img_binding as usize;
        let sset = site.samp_set as usize;
        let sbind = site.samp_binding as usize;
        let (Some(img), Some(samp)) = (
            desc_table.lookup_image(iset, ibind),
            desc_table.lookup_sampler(sset, sbind),
        ) else {
            desc_table.site_fns[site_id] =
                crate::sampler_jit::fallback_specialized_sample as *const () as usize;
            desc_table.site_wave_fns[site_id] =
                crate::texture::vrooom_sample_wave_fallback as *const () as usize;
            continue;
        };
        let key = SamplerCacheKey::from_bindings(img, samp, site);
        let helper = cache.get_or_compile_for_shader(key, shader_refs);
        desc_table.site_fns[site_id] = helper.entry_fn as usize;
        desc_table.site_wave_fns[site_id] = helper.wave_fn as usize;
    }
}

fn map_module_err(e: ModuleError) -> CompileError {
    match e {
        ModuleError::Allocation { err } => CompileError::OutOfMemory(err.to_string()),
        other => CompileError::Cranelift(other.to_string()),
    }
}

fn create_jit_module(
    arena: &Arc<JitArenaPool>,
) -> Result<(JITModule, JitLeaseReceiver, MathHelperIds), CompileError> {
    let isa = cached_native_isa("speed")?;
    let (provider, lease_rx) = arena.make_provider();

    let mut jit_builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
    jit_builder.memory_provider(provider);
    for &(name, ptr) in RUNTIME_SYMBOLS {
        jit_builder.symbol(name, ptr);
    }
    #[cfg(feature = "workload-hist")]
    {
        jit_builder.symbol(
            "vrooom_hist_inline_sample",
            crate::hist::vrooom_hist_inline_sample as *const u8,
        );
        jit_builder.symbol(
            "vrooom_hist_inline_img_op",
            crate::hist::vrooom_hist_inline_img_op as *const u8,
        );
    }
    let mut jit_module = JITModule::new(jit_builder);
    let math_helpers = declare_math_helpers(&mut jit_module)?;
    Ok((jit_module, lease_rx, math_helpers))
}

struct StageCompileOut {
    code_lease: JitCodeLease,
    code_ptr: *const u8,
    fast_code_ptr: Option<*const u8>,
    fast_persp_code_ptr: Option<*const u8>,
    local_size: [u32; 3],
    geom_input: Option<GeomInputTopology>,
    geom_output: Option<GeomOutputTopology>,
    geom_max_vertices: u32,
    geom_invocations: u32,
    gs_writes_prim_id: bool,
    gs_writes_layer: bool,
    gs_writes_viewport_index: bool,
    has_control_barrier: bool,
    has_cross_strip_subgroup_ops: bool,
    workgroup_mem_bytes: u32,
    spill_frame_bytes: usize,
    max_varying_scalars: usize,
    clip_distance_count: usize,
    cull_distance_count: usize,
    vs_uses_instance_index: bool,
    vs_input_loc_mask: u32,
    vs_input_int_loc_mask: u32,
    uses_discard: bool,
    writes_depth: bool,
    fs_uses_frag_coord: bool,
    fs_uses_sample_id: bool,
    fs_sample_id_only_for_subpass_load: bool,
    fs_uses_sample_pos: bool,
    fs_uses_sample_mask_in: bool,
    fs_writes_sample_mask: bool,
    fs_writes_stencil_ref: bool,
    fs_uses_sample_interp: bool,
    fs_uses_centroid_interp: bool,
    fs_uses_subgroup_ops: bool,
    fs_reads_helper_invocation: bool,
    has_mem_writes: bool,
    fs_early_fragment_tests: bool,
    fs_flat_varying_mask: u128,
    fs_nopersp_varying_mask: u128,
    color_output_mask: u8,
    full_color_output_mask: u8,
    fs_writes_dual_src: bool,
    fs_full_dual_src_output: bool,
    xfb: XfbLayout,
    sample_sites: Vec<SampleSiteDesc>,
}

fn emit_xfb_builtin(
    spv: &SpirvModule,
    bi: BuiltIn,
    ty_id: u32,
    buf: u8,
    stream: u8,
    byte_off: u32,
    out: &mut Vec<XfbOutputEntry>,
) {
    match bi {
        BuiltIn::Position => {
            for c in 0..4u8 {
                out.push(XfbOutputEntry {
                    buffer: buf,
                    stream,
                    offset: byte_off + (c as u32) * 4,
                    size: 4,
                    source: XfbSource::Position(c),
                });
            }
        }
        BuiltIn::PointSize => {
            out.push(XfbOutputEntry {
                buffer: buf,
                stream,
                offset: byte_off,
                size: 4,
                source: XfbSource::PointSize,
            });
        }
        BuiltIn::ClipDistance | BuiltIn::CullDistance => {
            let len = match spv.types.get(&ty_id) {
                Some(SpirvType::Array { len_const_id, .. }) => match spv.consts.get(len_const_id) {
                    Some(SpirvConst::Scalar { bits, .. }) => (*bits as usize).clamp(1, 8),
                    _ => 1,
                },
                _ => 1,
            };
            for c in 0..len {
                out.push(XfbOutputEntry {
                    buffer: buf,
                    stream,
                    offset: byte_off + (c as u32) * 4,
                    size: 4,
                    source: if bi == BuiltIn::ClipDistance {
                        XfbSource::ClipDistance(c as u8)
                    } else {
                        XfbSource::CullDistance(c as u8)
                    },
                });
            }
        }
        BuiltIn::PrimitiveId => {
            out.push(XfbOutputEntry {
                buffer: buf,
                stream,
                offset: byte_off,
                size: 4,
                source: XfbSource::PrimitiveId,
            });
        }
        BuiltIn::Layer => {
            out.push(XfbOutputEntry {
                buffer: buf,
                stream,
                offset: byte_off,
                size: 4,
                source: XfbSource::Layer,
            });
        }
        BuiltIn::ViewportIndex => {
            out.push(XfbOutputEntry {
                buffer: buf,
                stream,
                offset: byte_off,
                size: 4,
                source: XfbSource::ViewportIndex,
            });
        }
        _ => {}
    }
}

fn emit_xfb_varying(
    spv: &SpirvModule,
    ty_id: u32,
    base_slot: usize,
    buf: u8,
    stream: u8,
    byte_off: u32,
    out: &mut Vec<XfbOutputEntry>,
) -> u32 {
    match spv.types.get(&ty_id) {
        Some(SpirvType::Vector { elem_ty, count }) => {
            let mut cur = 0u32;
            for i in 0..(*count as usize) {
                cur += emit_xfb_varying(
                    spv,
                    *elem_ty,
                    base_slot + i,
                    buf,
                    stream,
                    byte_off + cur,
                    out,
                );
            }
            cur
        }
        Some(SpirvType::Matrix { col_ty, col_count }) => {
            let col_locs = stage_io_type_locations(spv, *col_ty).max(1);
            let mut cur = 0u32;
            for c in 0..(*col_count as usize) {
                cur += emit_xfb_varying(
                    spv,
                    *col_ty,
                    base_slot + c * col_locs * 4,
                    buf,
                    stream,
                    byte_off + cur,
                    out,
                );
            }
            cur
        }
        Some(SpirvType::Array {
            elem_ty,
            len_const_id,
            ..
        }) => {
            let len = match spv.consts.get(len_const_id) {
                Some(SpirvConst::Scalar { bits, .. }) => (*bits as u32).max(1) as usize,
                _ => 1,
            };
            let elem_locs = stage_io_type_locations(spv, *elem_ty).max(1);
            let mut cur = 0u32;
            for i in 0..len {
                cur += emit_xfb_varying(
                    spv,
                    *elem_ty,
                    base_slot + i * elem_locs * 4,
                    buf,
                    stream,
                    byte_off + cur,
                    out,
                );
            }
            cur
        }
        Some(SpirvType::Struct { member_tys, .. }) => {
            let mut cur = 0u32;
            for (m, &mty) in member_tys.iter().enumerate() {
                if spv.member_builtins.contains_key(&(ty_id, m as u32)) {
                    continue;
                }
                let mslot = stage_io_member_slot(spv, ty_id, m, base_slot);
                let off = spv
                    .member_offsets
                    .get(&(ty_id, m as u32))
                    .map(|&mo| byte_off + mo)
                    .unwrap_or(byte_off + cur);
                let sz = emit_xfb_varying(spv, mty, mslot, buf, stream, off, out);
                cur = (off - byte_off) + sz;
            }
            cur
        }
        Some(SpirvType::Int { width, .. }) | Some(SpirvType::Float { width }) => {
            let sz = (*width / 8).clamp(2, 4) as u8;
            if base_slot < MAX_VARYING_SCALARS {
                out.push(XfbOutputEntry {
                    buffer: buf,
                    stream,
                    offset: byte_off,
                    size: sz,
                    source: XfbSource::Varying(base_slot as u16),
                });
            }
            sz as u32
        }
        Some(SpirvType::Bool) => {
            if base_slot < MAX_VARYING_SCALARS {
                out.push(XfbOutputEntry {
                    buffer: buf,
                    stream,
                    offset: byte_off,
                    size: 4,
                    source: XfbSource::Varying(base_slot as u16),
                });
            }
            4
        }
        _ => 0,
    }
}

fn extract_xfb_layout(spv: &SpirvModule, ep: &vrooom_spirv::EntryPoint) -> XfbLayout {
    let mut layout = XfbLayout::default();
    if !ep.uses_xfb {
        return layout;
    }
    let out_vars: Vec<&vrooom_spirv::SpirvVar> = if !ep.interface_vars.is_empty() {
        ep.interface_vars
            .iter()
            .filter_map(|id| spv.global_vars.get(id))
            .filter(|v| v.storage_class == StorageClass::Output)
            .collect()
    } else {
        spv.global_vars
            .values()
            .filter(|v| v.storage_class == StorageClass::Output)
            .collect()
    };

    for gv in out_vars {
        let var_buf = gv.decorations.xfb_buffer;
        let var_stride = gv.decorations.xfb_stride;
        let var_stream = gv.decorations.stream.unwrap_or(0);
        let var_off = gv.decorations.offset;
        if let (Some(b), Some(st)) = (var_buf, var_stride) {
            if (b as usize) < 4 {
                layout.buffer_strides[b as usize] = layout.buffer_strides[b as usize].max(st);
            }
        }
        let var_base_slot = gv.decorations.location.unwrap_or(0) as usize * 4
            + gv.decorations.component.unwrap_or(0) as usize;
        // Handle both single interface Block (`out Block { ... } b;`) and arrayed
        // interface Block (`out Block { ... } b[N];`, where instance `i` captures into
        // `xfb_buffer + i` with the same `xfb_stride` and member offsets).
        let block_inst_info: Option<(u32, usize, usize)> = match spv.types.get(&gv.pointee_ty) {
            Some(SpirvType::Struct { is_block: true, .. }) => Some((gv.pointee_ty, 1, 0)),
            Some(SpirvType::Array {
                elem_ty,
                len_const_id,
                ..
            }) => match spv.types.get(elem_ty) {
                Some(SpirvType::Struct { is_block: true, .. }) => {
                    let len = match spv.consts.get(len_const_id) {
                        Some(SpirvConst::Scalar { bits, .. }) => (*bits as u32).max(1) as usize,
                        _ => 1,
                    };
                    let elem_locs = stage_io_type_locations(spv, *elem_ty).max(1);
                    Some((*elem_ty, len, elem_locs * 4))
                }
                _ => None,
            },
            _ => None,
        };
        if let Some((sid, inst_count, inst_slot_stride)) = block_inst_info {
            let member_tys = match spv.types.get(&sid) {
                Some(SpirvType::Struct { member_tys, .. }) => member_tys.clone(),
                _ => Vec::new(),
            };
            for inst_idx in 0..inst_count {
                let inst_base_slot = var_base_slot + inst_idx * inst_slot_stride;
                let inst_var_buf = var_buf.map(|b| b.saturating_add(inst_idx as u32));
                if let (Some(b), Some(st)) = (inst_var_buf, var_stride) {
                    if (b as usize) < 4 {
                        layout.buffer_strides[b as usize] =
                            layout.buffer_strides[b as usize].max(st);
                    }
                }
                for (m, &mty) in member_tys.iter().enumerate() {
                    let mi = m as u32;
                    let mbuf = spv
                        .member_xfb_buffers
                        .get(&(sid, mi))
                        .copied()
                        .map(|b| b.saturating_add(inst_idx as u32))
                        .or(inst_var_buf);
                    let mstride = spv
                        .member_xfb_strides
                        .get(&(sid, mi))
                        .copied()
                        .or(var_stride);
                    let mstream = spv
                        .member_streams
                        .get(&(sid, mi))
                        .copied()
                        .unwrap_or(var_stream)
                        .min(3) as u8;
                    if let (Some(b), Some(st)) = (mbuf, mstride) {
                        if (b as usize) < 4 {
                            layout.buffer_strides[b as usize] =
                                layout.buffer_strides[b as usize].max(st);
                        }
                    }
                    if let (Some(b), Some(&mo)) = (mbuf, spv.member_offsets.get(&(sid, mi))) {
                        if (b as usize) < 4 {
                            let eff_off = var_off.unwrap_or(0) + mo;
                            layout.buffer_used[b as usize] = true;
                            layout.buffer_stream[b as usize] = mstream;
                            if let Some(&bi) = spv.member_builtins.get(&(sid, mi)) {
                                emit_xfb_builtin(
                                    spv,
                                    bi,
                                    mty,
                                    b as u8,
                                    mstream,
                                    eff_off,
                                    &mut layout.entries,
                                );
                            } else {
                                let mslot = stage_io_member_slot(spv, sid, m, inst_base_slot);
                                emit_xfb_varying(
                                    spv,
                                    mty,
                                    mslot,
                                    b as u8,
                                    mstream,
                                    eff_off,
                                    &mut layout.entries,
                                );
                            }
                        }
                    }
                }
            }
        } else if let (Some(b), Some(off)) = (var_buf, var_off) {
            if (b as usize) < 4 {
                let stream = var_stream.min(3) as u8;
                layout.buffer_used[b as usize] = true;
                layout.buffer_stream[b as usize] = stream;
                if let Some(bi) = gv.decorations.builtin {
                    emit_xfb_builtin(
                        spv,
                        bi,
                        gv.pointee_ty,
                        b as u8,
                        stream,
                        off,
                        &mut layout.entries,
                    );
                } else {
                    emit_xfb_varying(
                        spv,
                        gv.pointee_ty,
                        var_base_slot,
                        b as u8,
                        stream,
                        off,
                        &mut layout.entries,
                    );
                }
            }
        }
    }

    for b in 0..4usize {
        if layout.buffer_used[b] && layout.buffer_strides[b] == 0 {
            let max_end = layout
                .entries
                .iter()
                .filter(|e| e.buffer as usize == b)
                .map(|e| e.offset + e.size as u32)
                .max()
                .unwrap_or(0);
            layout.buffer_strides[b] = (max_end + 3) & !3;
        }
    }
    layout.active = layout.buffer_used.iter().any(|&u| u);
    layout
}

/// 64-byte-aligned read-only zero page used as the branchless OOB/null fallback target
/// for uniform read-only UBO and PushConstant loads (robustBufferAccess zero-fill semantics).
#[repr(align(64))]
struct AlignedZeroPage([u8; 4096]);
static ZERO_UBO_PAGE: AlignedZeroPage = AlignedZeroPage([0u8; 4096]);

/// Maximum Cranelift SSA value count for which we keep a `(Context, FunctionBuilderContext)`
/// cached in thread-local storage; compilations exceeding this drop their buffers afterward so
/// huge shaders never pin `regalloc2::Ctx` RSS.
const MAX_TLS_CLIF_REUSE_VALUES: usize = 32_768;

thread_local! {
    static TLS_CLIF_SCRATCH: std::cell::RefCell<
        Option<(cranelift_codegen::Context, FunctionBuilderContext)>,
    > = const { std::cell::RefCell::new(None) };
}

fn take_clif_scratch() -> (cranelift_codegen::Context, FunctionBuilderContext) {
    TLS_CLIF_SCRATCH.with(|cell| {
        cell.borrow_mut().take().unwrap_or_else(|| {
            (
                cranelift_codegen::Context::new(),
                FunctionBuilderContext::new(),
            )
        })
    })
}

fn return_clif_scratch(
    mut ctx: cranelift_codegen::Context,
    fb_ctx: FunctionBuilderContext,
    peak_values: usize,
) {
    if peak_values > MAX_TLS_CLIF_REUSE_VALUES {
        drop(ctx);
        drop(fb_ctx);
        return;
    }
    ctx.clear();
    TLS_CLIF_SCRATCH.with(|cell| {
        *cell.borrow_mut() = Some((ctx, fb_ctx));
    });
}

fn isa_has_hw_fma(isa: &dyn cranelift_codegen::isa::TargetIsa) -> bool {
    if cfg!(target_arch = "aarch64") {
        return true;
    }
    if cfg!(target_arch = "x86_64") {
        let mut has_avx = false;
        let mut has_fma = false;
        for f in isa.isa_flags() {
            if f.name == "has_avx" && f.as_bool() == Some(true) {
                has_avx = true;
            } else if f.name == "has_fma" && f.as_bool() == Some(true) {
                has_fma = true;
            }
        }
        return has_avx && has_fma;
    }
    false
}

/// Cranelift's `remat.isle` does not mark `vconst` as rematerializable, so egraph LICM hoists
/// every 128-bit vector constant out of the strip loop into `entry_blk`, exhausting vector
/// registers and turning uses into stack spill reloads. Running `ctx.optimize` first preserves
/// full constant folding and invariant hoisting (e.g., constant `normalize(...)`), then any loop
/// consuming `>= 5` distinct hoisted 128-bit `vconst`s reloads each operand from a 16-byte-aligned
/// read-only pool using `trusted + readonly` (no `can_move`) so the load stays pinned in-block as
/// a single-use `sinkable_load` (folding into `fmul`/`fadd`/`vfmadd*` memory operands on x86-64
/// and rematerializing cleanly via indexed `ldr q` without stack spills on AArch64).
fn demote_loop_hoisted_vconsts(
    jit_module: &mut JITModule,
    ctx: &mut cranelift_codegen::Context,
    ptr_ty: types::Type,
    uses_float_controls: bool,
) -> Result<(), CompileError> {
    const MIN_HOISTED_VCONSTS: usize = 5;

    let prof = compile_profile_enabled();
    let t_opt = prof.then(std::time::Instant::now);
    ctx.optimize(jit_module.isa(), &mut Default::default())
        .map_err(|e| CompileError::Cranelift(format!("optimize failed: {e:?}")))?;
    if let Some(t0) = t_opt {
        eprintln!(
            "[vrooom-prof]   optimize(speed): {:.2} ms | blocks={} vals={}",
            t0.elapsed().as_secs_f64() * 1000.0,
            ctx.func.layout.blocks().count(),
            ctx.func.dfg.num_values(),
        );
    }

    let Some(entry_blk) = ctx.func.layout.entry_block() else {
        return Ok(());
    };
    let Some(first_entry_inst) = ctx.func.layout.first_inst(entry_blk) else {
        return Ok(());
    };

    // `ctx.optimize` already recomputed `ctx.cfg` and `ctx.domtree` at the end of `egraph_pass`;
    // reuse them directly and populate `ctx.loop_analysis` in-place (zero extra allocations).
    ctx.compute_loop_analysis();
    let loops = &ctx.loop_analysis;

    let mut vconst_bytes: HashMap<Value, (usize, types::Type, [u8; 16])> = HashMap::new();
    for blk in ctx.func.layout.blocks() {
        let lvl = loops.loop_level(blk).level();
        for inst in ctx.func.layout.block_insts(blk) {
            if let InstructionData::UnaryConst {
                opcode: Opcode::Vconst,
                constant_handle,
            } = ctx.func.dfg.insts[inst]
            {
                let res = ctx.func.dfg.first_result(inst);
                let ty = ctx.func.dfg.value_type(res);
                let raw = ctx.func.dfg.constants.get(constant_handle).as_slice();
                if ty.is_vector() && ty.bytes() == 16 && raw.len() == 16 {
                    let mut arr = [0u8; 16];
                    arr.copy_from_slice(raw);
                    vconst_bytes.insert(res, (lvl, ty, arr));
                }
            }
        }
    }
    // Rewrite `fdiv.f32x4(x, vconst_c)` into `fmul.f32x4(x, vconst_(1/c))` whenever all 4 lanes
    // and their reciprocals are normal finite floats (<= 1.0 ULP error vs. Vulkan's 2.5 ULP
    // OpFDiv bound). Skip completely under `VK_KHR_shader_float_controls` (`uses_float_controls`)
    // and never rewrite an `Fdiv` feeding `Trunc` or `Floor` (`OpFRem`/`OpFMod` require exact
    // `x / c` so `41.0 / 41.0` never rounds down to `0.99999994` and truncates to `0.0`).
    let mut fdiv_rewrites: Vec<(cranelift_codegen::ir::Inst, Value, [u8; 16])> = Vec::new();
    if !uses_float_controls {
        let mut trunc_or_floor_args: HashSet<Value> = HashSet::new();
        for blk in ctx.func.layout.blocks() {
            for inst in ctx.func.layout.block_insts(blk) {
                if matches!(
                    ctx.func.dfg.insts[inst].opcode(),
                    Opcode::Trunc | Opcode::Floor
                ) {
                    for &arg in ctx.func.dfg.inst_args(inst) {
                        trunc_or_floor_args.insert(ctx.func.dfg.resolve_aliases(arg));
                    }
                }
            }
        }
        for blk in ctx.func.layout.blocks() {
            for inst in ctx.func.layout.block_insts(blk) {
                if ctx.func.dfg.insts[inst].opcode() != Opcode::Fdiv {
                    continue;
                }
                let res = ctx
                    .func
                    .dfg
                    .resolve_aliases(ctx.func.dfg.first_result(inst));
                if trunc_or_floor_args.contains(&res) {
                    continue;
                }
                let args = ctx.func.dfg.inst_args(inst);
                if args.len() != 2 {
                    continue;
                }
                let lhs = args[0];
                let rhs = ctx.func.dfg.resolve_aliases(args[1]);
                if let Some(&(_, types::F32X4, bytes)) = vconst_bytes.get(&rhs) {
                    let mut inv_bytes = [0u8; 16];
                    let mut all_ok = true;
                    for lane in 0..4 {
                        let c =
                            f32::from_le_bytes(bytes[lane * 4..lane * 4 + 4].try_into().unwrap());
                        let inv = 1.0f32 / c;
                        if !c.is_normal() || !inv.is_normal() {
                            all_ok = false;
                            break;
                        }
                        inv_bytes[lane * 4..lane * 4 + 4].copy_from_slice(&inv.to_le_bytes());
                    }
                    if all_ok {
                        fdiv_rewrites.push((inst, lhs, inv_bytes));
                    }
                }
            }
        }
    }
    let mut inv_vconst_cache: HashMap<[u8; 16], Value> = HashMap::new();
    let rewrote_fdiv = !fdiv_rewrites.is_empty();
    for (inst, lhs, inv_bytes) in fdiv_rewrites {
        let inv_v = *inv_vconst_cache.entry(inv_bytes).or_insert_with(|| {
            let handle = ctx
                .func
                .dfg
                .constants
                .insert(ConstantData::from(inv_bytes.as_slice()));
            let v = {
                let mut pos = FuncCursor::new(&mut ctx.func).at_inst(first_entry_inst);
                pos.ins().vconst(types::F32X4, handle)
            };
            vconst_bytes.insert(v, (0, types::F32X4, inv_bytes));
            v
        });
        ctx.func.dfg.insts[inst] = InstructionData::Binary {
            opcode: Opcode::Fmul,
            args: [lhs, inv_v],
        };
    }
    let loops = &ctx.loop_analysis;

    // Also collect loop-invariant `splat(load(readonly + notrap, base, off))` values (e.g.
    // `TriangleSetup.varyings`, `db1_dx..db2_dy`, UBO uniforms, push constants) that Cranelift's
    // egraph hoisted out of the quad loop. Under high XMM pressure, demoting these back into the
    // loop as `splat(load(trusted+readonly+can_move))` folds into single `vbroadcastss off(reg)`
    // instructions on x86-64 AVX (`ld1r` on AArch64) with zero stack spills.
    #[derive(Copy, Clone)]
    struct HoistedSplatLoad {
        def_lvl: usize,
        splat_inst: cranelift_codegen::ir::Inst,
        load_inst: cranelift_codegen::ir::Inst,
        vec_ty: types::Type,
        scalar_ty: types::Type,
        base_ptr: Value,
        offset: i32,
    }
    let mut hoisted_splats: HashMap<Value, HoistedSplatLoad> = HashMap::new();
    for blk in ctx.func.layout.blocks() {
        let lvl = loops.loop_level(blk).level();
        for inst in ctx.func.layout.block_insts(blk) {
            if ctx.func.dfg.insts[inst].opcode() != Opcode::Splat {
                continue;
            }
            let res = ctx.func.dfg.first_result(inst);
            let vec_ty = ctx.func.dfg.value_type(res);
            if !vec_ty.is_vector() || vec_ty.bytes() != 16 {
                continue;
            }
            let src_scalar = ctx
                .func
                .dfg
                .resolve_aliases(ctx.func.dfg.inst_args(inst)[0]);
            let ValueDef::Result(load_inst, 0) = ctx.func.dfg.value_def(src_scalar) else {
                continue;
            };
            let load_info = match ctx.func.dfg.insts[load_inst] {
                InstructionData::Load {
                    opcode: Opcode::Load,
                    arg,
                    flags,
                    offset,
                } => Some((arg, flags, i32::from(offset))),
                InstructionData::LoadNoOffset {
                    opcode: Opcode::Load,
                    arg,
                    flags,
                } => Some((arg, flags, 0i32)),
                _ => None,
            };
            let Some((raw_base, load_flags, offset)) = load_info else {
                continue;
            };
            let mf_data = ctx.func.dfg.mem_flags[load_flags];
            if !(mf_data.readonly() && mf_data.notrap()) {
                continue;
            }
            let scalar_ty = ctx.func.dfg.value_type(src_scalar);
            let base_ptr = ctx.func.dfg.resolve_aliases(raw_base);
            let base_lvl = match ctx.func.dfg.value_def(base_ptr) {
                ValueDef::Result(bi, _) => ctx
                    .func
                    .layout
                    .inst_block(bi)
                    .map(|b| loops.loop_level(b).level())
                    .unwrap_or(0),
                ValueDef::Param(pb, _) => loops.loop_level(pb).level(),
                ValueDef::Union(_, _) => continue,
            };
            if base_lvl <= lvl {
                hoisted_splats.insert(
                    res,
                    HoistedSplatLoad {
                        def_lvl: lvl,
                        splat_inst: inst,
                        load_inst,
                        vec_ty,
                        scalar_ty,
                        base_ptr,
                        offset,
                    },
                );
            }
        }
    }

    if vconst_bytes.len() + hoisted_splats.len() < MIN_HOISTED_VCONSTS {
        if rewrote_fdiv {
            let mut live_vals: HashSet<Value> = HashSet::new();
            for blk in ctx.func.layout.blocks() {
                for inst in ctx.func.layout.block_insts(blk) {
                    for v in ctx.func.dfg.inst_values(inst) {
                        live_vals.insert(ctx.func.dfg.resolve_aliases(v));
                    }
                }
            }
            for &res in vconst_bytes.keys() {
                if !live_vals.contains(&res) {
                    if let ValueDef::Result(def_inst, _) = ctx.func.dfg.value_def(res) {
                        if ctx.func.layout.inst_block(def_inst).is_some() {
                            ctx.func.layout.remove_inst(def_inst);
                        }
                    }
                }
            }
        }
        return Ok(());
    }

    // Detect `bitselect(bitcast(fcmp(lt|gt, x, y)), x, y)` pairs emitted by `fast_fmin_vec` /
    // `fast_fmax_vec` so both instructions keep the same operand `Value` (preserving single-insn
    // `vminps` / `vmaxps` lowering instead of breaking into `vcmpltps` + `vpblendvb`).
    let mut minmax_paired_bs: HashSet<(cranelift_codegen::ir::Inst, usize)> = HashSet::new();
    let mut minmax_fcmp_to_bs: HashMap<
        (cranelift_codegen::ir::Inst, usize),
        (cranelift_codegen::ir::Inst, usize),
    > = HashMap::new();
    for blk in ctx.func.layout.blocks() {
        if loops.innermost_loop(blk).is_none() {
            continue;
        }
        for bs_inst in ctx.func.layout.block_insts(blk) {
            if ctx.func.dfg.insts[bs_inst].opcode() != Opcode::Bitselect {
                continue;
            }
            let bs_args = ctx.func.dfg.inst_args(bs_inst);
            if bs_args.len() != 3 {
                continue;
            }
            let mask_v = ctx.func.dfg.resolve_aliases(bs_args[0]);
            let cmp_v = match ctx.func.dfg.value_def(mask_v) {
                ValueDef::Result(bc_inst, 0)
                    if ctx.func.dfg.insts[bc_inst].opcode() == Opcode::Bitcast =>
                {
                    ctx.func
                        .dfg
                        .resolve_aliases(ctx.func.dfg.inst_args(bc_inst)[0])
                }
                _ => continue,
            };
            let ValueDef::Result(cmp_inst, 0) = ctx.func.dfg.value_def(cmp_v) else {
                continue;
            };
            if ctx.func.dfg.insts[cmp_inst].opcode() != Opcode::Fcmp
                || ctx.func.layout.inst_block(cmp_inst) != Some(blk)
            {
                continue;
            }
            let cmp_args = ctx.func.dfg.inst_args(cmp_inst);
            let ca = ctx.func.dfg.resolve_aliases(cmp_args[0]);
            let cb = ctx.func.dfg.resolve_aliases(cmp_args[1]);
            let ba = ctx.func.dfg.resolve_aliases(bs_args[1]);
            let bb = ctx.func.dfg.resolve_aliases(bs_args[2]);
            if (ca == ba && cb == bb) || (ca == bb && cb == ba) {
                for (ci, &cv) in [ca, cb].iter().enumerate() {
                    if vconst_bytes.contains_key(&cv) || hoisted_splats.contains_key(&cv) {
                        let bi = if ba == cv { 1 } else { 2 };
                        minmax_fcmp_to_bs.insert((cmp_inst, ci), (bs_inst, bi));
                        minmax_paired_bs.insert((bs_inst, bi));
                    }
                }
            }
        }
    }

    let mut loop_distinct: HashMap<cranelift_codegen::loop_analysis::Loop, HashSet<Value>> =
        HashMap::new();
    let mut sites: Vec<(
        cranelift_codegen::loop_analysis::Loop,
        cranelift_codegen::ir::Inst,
        usize,
        types::Type,
        [u8; 16],
    )> = Vec::new();
    let mut splat_sites: Vec<(
        cranelift_codegen::loop_analysis::Loop,
        cranelift_codegen::ir::Inst,
        usize,
        Value,
        HoistedSplatLoad,
    )> = Vec::new();
    for blk in ctx.func.layout.blocks() {
        let Some(lp) = loops.innermost_loop(blk) else {
            continue;
        };
        let use_lvl = loops.loop_level(blk).level();
        for inst in ctx.func.layout.block_insts(blk) {
            if ctx.func.dfg.insts[inst].opcode().is_terminator() {
                continue;
            }
            for (arg_idx, &arg) in ctx.func.dfg.inst_args(inst).iter().enumerate() {
                if minmax_paired_bs.contains(&(inst, arg_idx)) {
                    continue;
                }
                let rv = ctx.func.dfg.resolve_aliases(arg);
                if let Some(&(def_lvl, ty, bytes)) = vconst_bytes.get(&rv) {
                    // Never demote all-zero (`vxorps`/`movi #0`) or all-ones (`vpcmpeqd`/`movi #-1`)
                    // constants to memory loads — hardware materializes them in 0-1 cycles with
                    // zero memory traffic.
                    if def_lvl < use_lvl
                        && bytes != [0u8; 16]
                        && bytes != [0xFFu8; 16]
                        && matches!(ctx.func.dfg.value_def(rv), ValueDef::Result(_, 0))
                    {
                        loop_distinct.entry(lp).or_default().insert(rv);
                        sites.push((lp, inst, arg_idx, ty, bytes));
                    }
                } else if let Some(&hs) = hoisted_splats.get(&rv) {
                    if hs.def_lvl < use_lvl {
                        loop_distinct.entry(lp).or_default().insert(rv);
                        splat_sites.push((lp, inst, arg_idx, rv, hs));
                    }
                }
            }
        }
    }

    let mut freq: HashMap<[u8; 16], usize> = HashMap::new();
    sites.retain(|(lp, _, _, _, bytes)| {
        let keep = loop_distinct
            .get(lp)
            .is_some_and(|s| s.len() >= MIN_HOISTED_VCONSTS);
        if keep {
            *freq.entry(*bytes).or_insert(0) += 1;
        }
        keep
    });
    splat_sites.retain(|(lp, _, _, _, _)| {
        loop_distinct
            .get(lp)
            .is_some_and(|s| s.len() >= MIN_HOISTED_VCONSTS)
    });
    let mut demoted_any = false;
    if !sites.is_empty() {
        // Place the hottest constants first so the top 8 use compact 1-byte `disp8` offsets on x86-64.
        let mut ordered: Vec<([u8; 16], usize)> = freq.into_iter().collect();
        ordered.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut offsets: HashMap<[u8; 16], i32> = HashMap::with_capacity(ordered.len());
        let mut pool = Vec::with_capacity(ordered.len() * 16);
        let mut pool_fits = true;
        for (bytes, _) in ordered {
            let Ok(off) = i32::try_from(pool.len()) else {
                pool_fits = false;
                break;
            };
            offsets.insert(bytes, off);
            pool.extend_from_slice(&bytes);
        }
        if pool_fits {
            let data_id = jit_module
                .declare_anonymous_data(false, false)
                .map_err(|e| CompileError::Cranelift(format!("declare const pool failed: {e}")))?;
            let mut data_desc = DataDescription::new();
            data_desc.set_align(16);
            data_desc.define(pool.into_boxed_slice());
            jit_module
                .define_data(data_id, &data_desc)
                .map_err(|e| CompileError::Cranelift(format!("define const pool failed: {e}")))?;
            let gv = jit_module.declare_data_in_func(data_id, &mut ctx.func);
            // Force `Reloc::Abs8` (`movabs`) instead of `Reloc::X86PCRel4` because `cranelift-jit`
            // allocates code and data via independent `mmap`s that ASLR can place > 2 GiB apart.
            if let GlobalValueData::Symbol { colocated, .. } = &mut ctx.func.global_values[gv] {
                *colocated = false;
            }

            let cp_ptr = {
                let mut pos = FuncCursor::new(&mut ctx.func).at_inst(first_entry_inst);
                pos.ins().symbol_value(ptr_ty, gv)
            };
            // `with_can_move()` is safe post-`ctx.optimize()` (`emit_isa` uses `opt_level="none"`)
            // and enables Cranelift x64 ISLE `sinkable_load` memory-operand folding into ALU/FMA.
            let flags = MemFlagsData::trusted().with_readonly().with_can_move();
            for (_, inst, arg_idx, ty, bytes) in sites {
                let off = offsets[&bytes];
                let loaded = {
                    let mut pos = FuncCursor::new(&mut ctx.func).at_inst(inst);
                    pos.ins().load(ty, flags, cp_ptr, off)
                };
                ctx.func.dfg.inst_args_mut(inst)[arg_idx] = loaded;
                if let Some(&(bs_inst, bs_arg_idx)) = minmax_fcmp_to_bs.get(&(inst, arg_idx)) {
                    ctx.func.dfg.inst_args_mut(bs_inst)[bs_arg_idx] = loaded;
                }
            }
            demoted_any = true;
        }
    }

    if !splat_sites.is_empty() {
        // Preserve unaligned safety: do NOT upgrade original loads to `aligned()` via `trusted()`.
        let reload_flags = MemFlagsData::new()
            .with_notrap()
            .with_readonly()
            .with_can_move();
        let mut per_inst_cache: HashMap<(cranelift_codegen::ir::Inst, Value), Value> =
            HashMap::new();
        for (_, inst, arg_idx, rv, hs) in splat_sites {
            let reloaded = *per_inst_cache.entry((inst, rv)).or_insert_with(|| {
                let mut pos = FuncCursor::new(&mut ctx.func).at_inst(inst);
                let s = pos
                    .ins()
                    .load(hs.scalar_ty, reload_flags, hs.base_ptr, hs.offset);
                pos.ins().splat(hs.vec_ty, s)
            });
            ctx.func.dfg.inst_args_mut(inst)[arg_idx] = reloaded;
            if let Some(&(bs_inst, bs_arg_idx)) = minmax_fcmp_to_bs.get(&(inst, arg_idx)) {
                ctx.func.dfg.inst_args_mut(bs_inst)[bs_arg_idx] = reloaded;
            }
        }
        demoted_any = true;
    }

    // Drop `vconst` and hoisted `splat(load)` instructions made dead by fdiv folding or demotion
    // since `emit_isa` skips a second egraph pass.
    if demoted_any || rewrote_fdiv {
        let mut live_vals: HashSet<Value> = HashSet::new();
        for blk in ctx.func.layout.blocks() {
            for inst in ctx.func.layout.block_insts(blk) {
                for v in ctx.func.dfg.inst_values(inst) {
                    live_vals.insert(ctx.func.dfg.resolve_aliases(v));
                }
            }
        }
        for &res in vconst_bytes.keys() {
            if !live_vals.contains(&res) {
                if let ValueDef::Result(def_inst, _) = ctx.func.dfg.value_def(res) {
                    if ctx.func.layout.inst_block(def_inst).is_some() {
                        ctx.func.layout.remove_inst(def_inst);
                    }
                }
            }
        }
        let mut candidate_dead_loads: Vec<(cranelift_codegen::ir::Inst, Value)> = Vec::new();
        for (&res, hs) in &hoisted_splats {
            if !live_vals.contains(&res) {
                if ctx.func.layout.inst_block(hs.splat_inst).is_some() {
                    ctx.func.layout.remove_inst(hs.splat_inst);
                    let load_res = ctx.func.dfg.first_result(hs.load_inst);
                    candidate_dead_loads.push((hs.load_inst, load_res));
                }
            }
        }
        if !candidate_dead_loads.is_empty() {
            live_vals.clear();
            for blk in ctx.func.layout.blocks() {
                for inst in ctx.func.layout.block_insts(blk) {
                    for v in ctx.func.dfg.inst_values(inst) {
                        live_vals.insert(ctx.func.dfg.resolve_aliases(v));
                    }
                }
            }
            for (load_inst, load_res) in candidate_dead_loads {
                if !live_vals.contains(&load_res) && ctx.func.layout.inst_block(load_inst).is_some()
                {
                    ctx.func.layout.remove_inst(load_inst);
                }
            }
        }
    }
    Ok(())
}

fn build_native_isa(
    opt_level: &str,
) -> Result<std::sync::Arc<dyn cranelift_codegen::isa::TargetIsa>, CompileError> {
    cached_native_isa(opt_level)
}

fn define_optimized_function(
    jit_module: &mut JITModule,
    func_id: FuncId,
    ctx: &mut cranelift_codegen::Context,
    ptr_ty: types::Type,
    uses_float_controls: bool,
    label: &str,
) -> Result<(), CompileError> {
    let prof = compile_profile_enabled();
    let t_demote = prof.then(std::time::Instant::now);
    demote_loop_hoisted_vconsts(jit_module, ctx, ptr_ty, uses_float_controls)?;
    if let Some(t0) = t_demote {
        eprintln!(
            "[vrooom-prof]   demote+opt total ({label}): {:.2} ms",
            t0.elapsed().as_secs_f64() * 1000.0
        );
    }
    #[cfg(test)]
    tests::shader_clock::record_block_params(&ctx.func);
    if dump_clif_enabled() {
        eprintln!("=== VROOOM CLIF: {label} ===\n{}", ctx.func.display());
    }
    let emit_isa = build_native_isa("none")?;
    let mut ctrl_plane = Default::default();
    let t_cmp = prof.then(std::time::Instant::now);
    let alignment = ctx
        .compile(emit_isa.as_ref(), &mut ctrl_plane)
        .map_err(|e| CompileError::Cranelift(format!("compile({label}) failed: {e:?}")))?
        .buffer
        .alignment as u64;
    if let Some(t0) = t_cmp {
        let code_len = ctx
            .compiled_code()
            .map(|c| c.code_buffer().len())
            .unwrap_or(0);
        eprintln!(
            "[vrooom-prof]   compile(isel+ra2+emit) ({label}): {:.2} ms | code={} B",
            t0.elapsed().as_secs_f64() * 1000.0,
            code_len
        );
    }
    let compiled = ctx.compiled_code().unwrap();
    let align = alignment
        .max(emit_isa.function_alignment().minimum as u64)
        .max(emit_isa.symbol_alignment());
    let relocs: Vec<ModuleReloc> = compiled
        .buffer
        .relocs()
        .iter()
        .map(|reloc| ModuleReloc::from_mach_reloc(reloc, &ctx.func, func_id))
        .collect();
    jit_module
        .define_function_bytes(func_id, align, compiled.code_buffer(), &relocs)
        .map_err(|e| CompileError::Cranelift(format!("define_function({label}) failed: {e:?}")))
}

fn compile_stage_internal(
    arena: &Arc<JitArenaPool>,
    spirv_words: &[u32],
    entry_point_name: &str,
    model: ExecutionModel,
    stage: CompileStage,
    export_name: &str,
    spec_overrides: &HashMap<u32, u64>,
    binding_remap: &[(u32, u32, u32)],
    subgroup_size: u32,
    db_layout: Option<&DbPipelineLayoutDesc>,
) -> Result<StageCompileOut, CompileError> {
    let mut spv = SpirvModule::from_words_with_spec(spirv_words, spec_overrides)?;
    spv.validate_for_jit()?;
    if !binding_remap.is_empty() {
        let mut rewritten: Vec<(u32, u32)> = Vec::new();
        for gv in spv.global_vars.values_mut() {
            if let Some(vk_b) = gv.decorations.binding {
                let s = gv.decorations.descriptor_set.unwrap_or(0);
                // Descriptor-buffer sets look up bindings directly by `vk_binding` in
                // `DbSetLayoutDesc`; only remap traditional/push-descriptor sets.
                let is_db_set = db_layout.is_some_and(|dl| {
                    dl.sets
                        .get(s as usize)
                        .and_then(|o| o.as_ref())
                        .is_some_and(|ds| !ds.is_push_descriptor)
                });
                if is_db_set {
                    continue;
                }
                if let Some(&(_, _, dense_b)) = binding_remap
                    .iter()
                    .find(|&&(rs, rb, _)| rs == s && rb == vk_b)
                {
                    gv.decorations.binding = Some(dense_b);
                    rewritten.push((gv.id, dense_b));
                }
            }
        }
        for (id, dense_b) in rewritten {
            spv.decorations.entry(id).or_default().binding = Some(dense_b);
        }
    }
    let ep = spv
        .find_entry_point(model, entry_point_name)
        .ok_or_else(|| CompileError::MissingEntryPoint(entry_point_name.to_string()))?;
    let local_size = ep.local_size;
    let derivative_group_quads = ep.derivative_group_quads;
    let rounding_mode_rtz_16 = ep.rounding_mode_rtz_16;
    let fs_early_fragment_tests = ep.early_fragment_tests;
    let geom_input = ep.geom_input;
    let geom_output = ep.geom_output;
    let geom_max_vertices = ep
        .geom_max_vertices
        .min(vrooom_spirv::MAX_GEOMETRY_OUTPUT_VERTICES);
    let geom_invocations = ep
        .geom_invocations
        .clamp(1, vrooom_spirv::MAX_GEOMETRY_INVOCATIONS);
    let xfb_layout = if stage == CompileStage::Vertex || stage == CompileStage::Geometry {
        extract_xfb_layout(&spv, ep)
    } else {
        XfbLayout::default()
    };
    let func_id_spv = ep.func_id;
    // Vulkan §26.5: static use of SampleId / SamplePosition / `sample`-qualified inputs
    // implicitly enables per-sample shading even when only referenced in dead/const-folded branches.
    let pre_opt_sr = if stage == CompileStage::Fragment {
        let pre = analyze_fragment_shader(&spv, func_id_spv);
        (
            pre.uses_sample_id,
            pre.uses_sample_pos,
            pre.uses_sample_interp,
        )
    } else {
        (false, false, false)
    };
    let subgroup_size = if stage == CompileStage::Compute {
        match subgroup_size {
            4 | 8 | 16 | 32 | 64 => subgroup_size,
            _ => {
                return Err(CompileError::Unsupported(format!(
                    "unsupported compute subgroup_size {subgroup_size} (expected 4|8|16|32|64)"
                )));
            }
        }
    } else {
        4
    };
    let pre_has_cross_strip_sg = stage == CompileStage::Compute
        && subgroup_size > 4
        && spv
            .functions
            .get(&func_id_spv)
            .is_some_and(|f| func_has_cross_strip_subgroup_ops(&spv, f, 0));
    if !spv.has_control_barrier && !pre_has_cross_strip_sg {
        let mut func_ids: Vec<u32> = spv.functions.keys().copied().collect();
        func_ids.sort_unstable();
        for fid in func_ids {
            simplify_const_cfg(&mut spv, fid);
        }
        inline_single_exit_helpers(&mut spv, func_id_spv);
        simplify_const_cfg(&mut spv, func_id_spv);
    }
    if stage == CompileStage::Fragment && !spv.has_control_barrier {
        unroll_small_const_loops(&mut spv, func_id_spv);
    }
    let func = spv
        .functions
        .get(&func_id_spv)
        .ok_or_else(|| CompileError::MissingEntryPoint(entry_point_name.to_string()))?;
    let mut fs_static = if stage == CompileStage::Fragment {
        analyze_fragment_shader(&spv, func_id_spv)
    } else {
        FsStaticInfo::default()
    };
    if stage == CompileStage::Fragment && (pre_opt_sr.0 || pre_opt_sr.1 || pre_opt_sr.2) {
        if pre_opt_sr.0 && !fs_static.uses_sample_id {
            fs_static.uses_sample_id = true;
            fs_static.sample_id_only_for_subpass_load = false;
        }
        if pre_opt_sr.1 {
            fs_static.uses_sample_pos = true;
            fs_static.sample_id_only_for_subpass_load = false;
        }
        if pre_opt_sr.2 {
            fs_static.uses_sample_interp = true;
            fs_static.sample_id_only_for_subpass_load = false;
        }
        fs_static.can_compile_fast_variant = false;
    }
    let has_mem_writes = if matches!(
        stage,
        CompileStage::Vertex | CompileStage::Geometry | CompileStage::Compute
    ) {
        analyze_fragment_shader(&spv, func_id_spv).has_mem_writes
    } else {
        fs_static.has_mem_writes
    };

    let (mut jit_module, lease_rx, math_helpers) = create_jit_module(arena)?;
    let ptr_ty = jit_module.target_config().pointer_type();
    let mut sig = jit_module.make_signature();
    sig.params.push(AbiParam::new(ptr_ty));
    if stage == CompileStage::Compute {
        sig.returns.push(AbiParam::new(types::I32));
    }

    let clif_func_id = jit_module
        .declare_function(export_name, Linkage::Export, &sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;

    let has_hw_fma = isa_has_hw_fma(jit_module.isa());
    let (mut ctx, mut fb_ctx) = take_clif_scratch();
    let mut peak_clif_values: usize = 0;

    // Plan and pre-compile pure multi-called helper functions once into the same `JITModule`
    // using `CallConv::Tail` (up to 8 SIMD register args/returns on both x86-64 and AArch64).
    let entry_has_barrier_coroutine = stage == CompileStage::Compute
        && ((spv.has_control_barrier && count_barriers_in_func(&spv, func, 0) > 0)
            || (subgroup_size > 4 && func_has_cross_strip_subgroup_ops(&spv, func, 0)));
    let outlined_plan = Arc::new(plan_outlined_helpers(
        &spv,
        func_id_spv,
        entry_has_barrier_coroutine,
    ));
    let mut outlined_func_ids: HashMap<u32, cranelift_module::FuncId> =
        HashMap::with_capacity(outlined_plan.order.len());
    let dump_asm = dump_asm_enabled();
    for &hfid in &outlined_plan.order {
        let Some(spec) = outlined_plan.specs.get(&hfid) else {
            continue;
        };
        let Some(hfunc) = spv.functions.get(&hfid) else {
            continue;
        };
        let mut hsig =
            cranelift_codegen::ir::Signature::new(cranelift_codegen::isa::CallConv::Tail);
        hsig.params.push(AbiParam::new(types::I32X4));
        #[cfg(feature = "hardened")]
        hsig.params.push(AbiParam::new(types::I32));
        for (_, _, kind) in &spec.params {
            let comps = match kind {
                OutlinedParamKind::Value { comp_tys }
                | OutlinedParamKind::FunctionPtrCopyIn { comp_tys, .. } => comp_tys,
            };
            for &ty in comps {
                hsig.params.push(AbiParam::new(ty));
            }
        }
        for &ty in &spec.ret_comp_tys {
            hsig.returns.push(AbiParam::new(ty));
        }
        #[cfg(feature = "hardened")]
        hsig.returns.push(AbiParam::new(types::I32));

        let hname = format!("{export_name}_h{hfid}");
        ctx.func.signature = hsig.clone();
        if dump_asm {
            ctx.set_disasm(true);
        }
        let lower_res = {
            let fb = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
            let math_refs = import_math_helpers(&mut jit_module, fb.func, &math_helpers);
            let mut h_refs = HashMap::with_capacity(outlined_func_ids.len());
            for (&prev_spv_id, &prev_clif_id) in &outlined_func_ids {
                h_refs.insert(
                    prev_spv_id,
                    jit_module.declare_func_in_func(prev_clif_id, fb.func),
                );
            }
            let target_cfg = jit_module.target_config();
            let mut lowerer = WaveLowerer::new(
                &spv,
                hfunc,
                stage,
                FsVariant::General,
                FsStaticInfo::default(),
                local_size,
                subgroup_size,
                derivative_group_quads,
                rounding_mode_rtz_16,
                ptr_ty,
                fb,
                math_refs,
                outlined_plan.clone(),
                h_refs,
                true,
                has_hw_fma,
                db_layout,
            );
            let prof = compile_profile_enabled();
            let t_lower = prof.then(std::time::Instant::now);
            let res = lowerer.emit_outlined_helper(spec);
            if res.is_ok() {
                if let Some(t0) = t_lower {
                    eprintln!(
                        "[vrooom-prof]   lower helper ({hname}): {:.2} ms | blocks={} vals={}",
                        t0.elapsed().as_secs_f64() * 1000.0,
                        lowerer.fb.func.layout.blocks().count(),
                        lowerer.fb.func.dfg.num_values(),
                    );
                }
                lowerer.fb.finalize(target_cfg);
            }
            res
        };
        match lower_res {
            Ok(()) => {}
            Err(e @ CompileError::OutOfMemory(_)) => return Err(e),
            Err(_) => {
                // Outlining is purely an optimization; fall back to standard inline emission
                // for this helper if outlined lowering fails (e.g. dead/unreachable helper or
                // outlining-only restriction) instead of aborting the whole shader.
                jit_module.clear_context(&mut ctx);
                fb_ctx = FunctionBuilderContext::new();
                continue;
            }
        }
        let h_clif_id = jit_module
            .declare_function(&hname, Linkage::Local, &hsig)
            .map_err(|e| CompileError::Cranelift(e.to_string()))?;
        peak_clif_values = peak_clif_values.max(ctx.func.dfg.num_values());
        match define_optimized_function(
            &mut jit_module,
            h_clif_id,
            &mut ctx,
            ptr_ty,
            spv.uses_float_controls,
            &hname,
        ) {
            Ok(()) => {}
            Err(e @ CompileError::OutOfMemory(_)) => return Err(e),
            Err(_) => {
                jit_module.clear_context(&mut ctx);
                fb_ctx = FunctionBuilderContext::new();
                continue;
            }
        }
        if dump_asm {
            if let Some(vcode) = ctx.compiled_code().and_then(|c| c.vcode.as_deref()) {
                eprintln!("=== VROOOM ASM: {hname} ===\n{vcode}");
            }
        }
        jit_module.clear_context(&mut ctx);
        outlined_func_ids.insert(hfid, h_clif_id);
    }

    ctx.func.signature = sig.clone();

    let (
        max_varying_scalars,
        clip_distance_count,
        cull_distance_count,
        gs_writes_prim_id,
        gs_writes_layer,
        gs_writes_viewport_index,
        uses_discard,
        writes_depth,
        color_output_mask,
        full_color_output_mask,
        fs_writes_dual_src,
        fs_full_dual_src_output,
        has_workgroup_barriers,
        has_cross_strip_subgroup_ops,
        workgroup_mem_bytes,
        spill_frame_bytes,
        sample_sites,
    ) = {
        let fb = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
        let math_refs = import_math_helpers(&mut jit_module, fb.func, &math_helpers);
        let mut h_refs = HashMap::with_capacity(outlined_func_ids.len());
        for (&spv_hid, &clif_hid) in &outlined_func_ids {
            h_refs.insert(spv_hid, jit_module.declare_func_in_func(clif_hid, fb.func));
        }
        let target_cfg = jit_module.target_config();

        let mut lowerer = WaveLowerer::new(
            &spv,
            func,
            stage,
            FsVariant::General,
            fs_static.clone(),
            local_size,
            subgroup_size,
            derivative_group_quads,
            rounding_mode_rtz_16,
            ptr_ty,
            fb,
            math_refs,
            outlined_plan.clone(),
            h_refs,
            false,
            has_hw_fma,
            db_layout,
        );
        let prof = compile_profile_enabled();
        let t_lower = prof.then(std::time::Instant::now);
        lowerer.emit_wave_function()?;
        if let Some(t0) = t_lower {
            let direct_cnt: usize = lowerer
                .func_ssa_plans
                .values()
                .map(|p| p.direct_ok_ids.len())
                .sum();
            let esc_cnt: usize = lowerer
                .func_ssa_plans
                .values()
                .map(|p| p.loop_escaping_ids.len())
                .sum();
            eprintln!(
                "[vrooom-prof]   lower ({export_name}): {:.2} ms | blocks={} vals={} direct_ok={} lh_esc={}",
                t0.elapsed().as_secs_f64() * 1000.0,
                lowerer.fb.func.layout.blocks().count(),
                lowerer.fb.func.dfg.num_values(),
                direct_cnt,
                esc_cnt,
            );
        }
        let spill_bytes = if lowerer.has_barrier_coroutine {
            ((lowerer.spill_next_off as usize) + 15) & !15
        } else {
            0
        };
        if stage == CompileStage::Compute && spill_bytes > 0 {
            let wg_inv = (local_size[0].max(1) as usize)
                .saturating_mul(local_size[1].max(1) as usize)
                .saturating_mul(local_size[2].max(1) as usize);
            let needed_strips = if lowerer.total_barriers_in_func > 0 {
                wg_inv.div_ceil(4)
            } else if lowerer.has_cross_strip_subgroup_ops {
                (subgroup_size.clamp(4, 64) as usize).div_ceil(4)
            } else {
                0
            };
            if needed_strips.saturating_mul(spill_bytes) > MAX_CU_OVERFLOW_SPILL {
                return Err(CompileError::Unsupported(format!(
                    "compute workgroup coroutine spill ({} strips * {} B) exceeds {} B per-CU cap",
                    needed_strips, spill_bytes, MAX_CU_OVERFLOW_SPILL
                )));
            }
        }
        let mut full_color_mask = 0u8;
        for loc in 0..8usize {
            if lowerer.fs_uncond_color_comp_mask[loc] == 0xF {
                full_color_mask |= 1u8 << (loc as u8);
            }
        }
        let full_dual_src = lowerer.fs_uncond_color_comp_mask[8] == 0xF;
        let stats = (
            lowerer.max_varying_scalars,
            lowerer.vs_clip_dist_count,
            lowerer.vs_cull_dist_count,
            lowerer.gs_writes_prim_id,
            lowerer.gs_writes_layer,
            lowerer.gs_writes_viewport_index,
            lowerer.uses_discard,
            lowerer.writes_depth,
            lowerer.fs_color_output_mask,
            full_color_mask,
            lowerer.fs_writes_dual_src,
            full_dual_src,
            lowerer.total_barriers_in_func > 0,
            lowerer.has_cross_strip_subgroup_ops,
            lowerer.workgroup_mem_bytes,
            spill_bytes,
            core::mem::take(&mut lowerer.sample_sites),
        );
        lowerer.fb.finalize(target_cfg);
        stats
    };

    if dump_asm {
        ctx.set_disasm(true);
    }
    peak_clif_values = peak_clif_values.max(ctx.func.dfg.num_values());
    define_optimized_function(
        &mut jit_module,
        clif_func_id,
        &mut ctx,
        ptr_ty,
        spv.uses_float_controls,
        export_name,
    )?;
    if dump_asm {
        if let Some(vcode) = ctx.compiled_code().and_then(|c| c.vcode.as_deref()) {
            eprintln!("=== VROOOM ASM: {export_name} ===\n{vcode}");
        }
    }
    jit_module.clear_context(&mut ctx);

    // Compile specialized fast full-8×8 affine no-depth fragment variant into the same JITModule!
    let fast_func_id = if stage == CompileStage::Fragment
        && fs_static.can_compile_fast_variant
        && !uses_discard
        && !writes_depth
    {
        let fast_name = format!("{export_name}_fast");
        let fid = jit_module
            .declare_function(&fast_name, Linkage::Export, &sig)
            .map_err(|e| CompileError::Cranelift(e.to_string()))?;
        ctx.func.signature = sig.clone();
        if dump_asm {
            ctx.set_disasm(true);
        }
        {
            let fb = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
            let math_refs = import_math_helpers(&mut jit_module, fb.func, &math_helpers);
            let mut h_refs = HashMap::with_capacity(outlined_func_ids.len());
            for (&spv_hid, &clif_hid) in &outlined_func_ids {
                h_refs.insert(spv_hid, jit_module.declare_func_in_func(clif_hid, fb.func));
            }
            let target_cfg = jit_module.target_config();
            let mut lowerer = WaveLowerer::new(
                &spv,
                func,
                stage,
                FsVariant::FullAffineNoDepth,
                fs_static.clone(),
                local_size,
                4,
                derivative_group_quads,
                rounding_mode_rtz_16,
                ptr_ty,
                fb,
                math_refs,
                outlined_plan.clone(),
                h_refs,
                false,
                has_hw_fma,
                db_layout,
            );
            let prof = compile_profile_enabled();
            let t_lower = prof.then(std::time::Instant::now);
            lowerer.emit_wave_function()?;
            if let Some(t0) = t_lower {
                let direct_cnt: usize = lowerer
                    .func_ssa_plans
                    .values()
                    .map(|p| p.direct_ok_ids.len())
                    .sum();
                let esc_cnt: usize = lowerer
                    .func_ssa_plans
                    .values()
                    .map(|p| p.loop_escaping_ids.len())
                    .sum();
                eprintln!(
                "[vrooom-prof]   lower ({export_name}): {:.2} ms | blocks={} vals={} direct_ok={} lh_esc={}",
                t0.elapsed().as_secs_f64() * 1000.0,
                lowerer.fb.func.layout.blocks().count(),
                lowerer.fb.func.dfg.num_values(),
                direct_cnt,
                esc_cnt,
            );
            }
            debug_assert_eq!(lowerer.sample_sites.len(), sample_sites.len());
            lowerer.fb.finalize(target_cfg);
        }
        peak_clif_values = peak_clif_values.max(ctx.func.dfg.num_values());
        define_optimized_function(
            &mut jit_module,
            fid,
            &mut ctx,
            ptr_ty,
            spv.uses_float_controls,
            &fast_name,
        )?;
        if dump_asm {
            if let Some(vcode) = ctx.compiled_code().and_then(|c| c.vcode.as_deref()) {
                eprintln!("=== VROOOM ASM: {fast_name} ===\n{vcode}");
            }
        }
        jit_module.clear_context(&mut ctx);
        Some(fid)
    } else {
        None
    };

    // Compile specialized fast 8×8 perspective/partial no-depth fragment variant into the same JITModule!
    let fast_persp_func_id = if stage == CompileStage::Fragment
        && fs_static.can_compile_fast_variant
        && !uses_discard
        && !writes_depth
        && !fs_static.uses_subgroup_ops
    {
        let fast_name = format!("{export_name}_fast_persp");
        let fid = jit_module
            .declare_function(&fast_name, Linkage::Export, &sig)
            .map_err(|e| CompileError::Cranelift(e.to_string()))?;
        ctx.func.signature = sig;
        if dump_asm {
            ctx.set_disasm(true);
        }
        {
            let fb = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
            let math_refs = import_math_helpers(&mut jit_module, fb.func, &math_helpers);
            let mut h_refs = HashMap::with_capacity(outlined_func_ids.len());
            for (&spv_hid, &clif_hid) in &outlined_func_ids {
                h_refs.insert(spv_hid, jit_module.declare_func_in_func(clif_hid, fb.func));
            }
            let target_cfg = jit_module.target_config();
            let mut lowerer = WaveLowerer::new(
                &spv,
                func,
                stage,
                FsVariant::FastPerspNoDepth,
                fs_static.clone(),
                local_size,
                4,
                derivative_group_quads,
                rounding_mode_rtz_16,
                ptr_ty,
                fb,
                math_refs,
                outlined_plan.clone(),
                h_refs,
                false,
                has_hw_fma,
                db_layout,
            );
            let prof = compile_profile_enabled();
            let t_lower = prof.then(std::time::Instant::now);
            lowerer.emit_wave_function()?;
            if let Some(t0) = t_lower {
                let direct_cnt: usize = lowerer
                    .func_ssa_plans
                    .values()
                    .map(|p| p.direct_ok_ids.len())
                    .sum();
                let esc_cnt: usize = lowerer
                    .func_ssa_plans
                    .values()
                    .map(|p| p.loop_escaping_ids.len())
                    .sum();
                eprintln!(
                "[vrooom-prof]   lower ({export_name}): {:.2} ms | blocks={} vals={} direct_ok={} lh_esc={}",
                t0.elapsed().as_secs_f64() * 1000.0,
                lowerer.fb.func.layout.blocks().count(),
                lowerer.fb.func.dfg.num_values(),
                direct_cnt,
                esc_cnt,
            );
            }
            debug_assert_eq!(lowerer.sample_sites.len(), sample_sites.len());
            lowerer.fb.finalize(target_cfg);
        }
        peak_clif_values = peak_clif_values.max(ctx.func.dfg.num_values());
        define_optimized_function(
            &mut jit_module,
            fid,
            &mut ctx,
            ptr_ty,
            spv.uses_float_controls,
            &fast_name,
        )?;
        if dump_asm {
            if let Some(vcode) = ctx.compiled_code().and_then(|c| c.vcode.as_deref()) {
                eprintln!("=== VROOOM ASM: {fast_name} ===\n{vcode}");
            }
        }
        jit_module.clear_context(&mut ctx);
        Some(fid)
    } else {
        None
    };

    return_clif_scratch(ctx, fb_ctx, peak_clif_values);
    jit_module.finalize_definitions().map_err(map_module_err)?;

    let code_ptr = jit_module.get_finalized_function(clif_func_id);
    let fast_code_ptr = fast_func_id.map(|fid| jit_module.get_finalized_function(fid));
    let fast_persp_code_ptr = fast_persp_func_id.map(|fid| jit_module.get_finalized_function(fid));
    let code_lease = lease_rx.take(arena);
    // Drop JITModule immediately so Cranelift's host-heap declaration/reloc tables are freed
    // right away; executable/rodata pages stay alive strictly via `code_lease`.
    drop(jit_module);
    let mut final_max_varying_scalars = max_varying_scalars;
    let mut final_clip_dist = clip_distance_count;
    let mut final_cull_dist = cull_distance_count;
    if xfb_layout.active {
        for e in &xfb_layout.entries {
            match e.source {
                XfbSource::Varying(s) => {
                    final_max_varying_scalars =
                        final_max_varying_scalars.max((s as usize + 1).min(MAX_VARYING_SCALARS));
                }
                XfbSource::ClipDistance(c) => {
                    final_clip_dist = final_clip_dist.max((c as usize + 1).min(8));
                }
                XfbSource::CullDistance(c) => {
                    final_cull_dist = final_cull_dist.max((c as usize + 1).min(8));
                }
                _ => {}
            }
        }
    }
    let vs_uses_instance_index = stage == CompileStage::Vertex
        && (spv
            .global_vars
            .values()
            .any(|g| g.decorations.builtin == Some(BuiltIn::InstanceIndex))
            || spv
                .member_builtins
                .values()
                .any(|&b| b == BuiltIn::InstanceIndex));
    let (mut vs_input_loc_mask, mut vs_input_int_loc_mask) = (0u32, 0u32);
    if stage == CompileStage::Vertex {
        fn scalar_is_int(spv: &SpirvModule, ty_id: u32) -> bool {
            match spv.types.get(&ty_id) {
                Some(SpirvType::Int { .. }) => true,
                Some(SpirvType::Vector { elem_ty, .. })
                | Some(SpirvType::Matrix {
                    col_ty: elem_ty, ..
                })
                | Some(SpirvType::Array { elem_ty, .. }) => scalar_is_int(spv, *elem_ty),
                _ => false,
            }
        }
        fn count_locs(spv: &SpirvModule, ty_id: u32) -> u32 {
            match spv.types.get(&ty_id) {
                Some(SpirvType::Matrix { col_count, .. }) => *col_count,
                Some(SpirvType::Array {
                    elem_ty,
                    len_const_id,
                    ..
                }) => {
                    let len = match spv.consts.get(len_const_id) {
                        Some(SpirvConst::Scalar { bits, .. }) => (*bits as u32).min(32),
                        _ => 1,
                    };
                    len.saturating_mul(count_locs(spv, *elem_ty))
                }
                _ => 1,
            }
        }
        for g in spv.global_vars.values() {
            if g.storage_class == StorageClass::Input && g.decorations.builtin.is_none() {
                if let Some(loc) = g.decorations.location {
                    let is_int = scalar_is_int(&spv, g.pointee_ty);
                    let n_locs = count_locs(&spv, g.pointee_ty).max(1);
                    for k in 0..n_locs {
                        let l = loc.saturating_add(k);
                        if l < 32 {
                            vs_input_loc_mask |= 1u32 << l;
                            if is_int {
                                vs_input_int_loc_mask |= 1u32 << l;
                            }
                        }
                    }
                }
            }
        }
    }
    let mut fs_flat_varying_mask = 0u128;
    let mut fs_nopersp_varying_mask = 0u128;
    for &(slot, is_flat, is_nopersp) in &fs_static.pulled_input_slots {
        if slot < 128 {
            if is_flat {
                fs_flat_varying_mask |= 1u128 << slot;
            } else if is_nopersp {
                fs_nopersp_varying_mask |= 1u128 << slot;
            }
        }
    }
    Ok(StageCompileOut {
        code_lease,
        code_ptr,
        fast_code_ptr,
        fast_persp_code_ptr,
        local_size,
        geom_input,
        geom_output,
        geom_max_vertices,
        geom_invocations,
        gs_writes_prim_id,
        gs_writes_layer,
        gs_writes_viewport_index,
        has_control_barrier: has_workgroup_barriers,
        has_cross_strip_subgroup_ops,
        workgroup_mem_bytes,
        spill_frame_bytes,
        max_varying_scalars: final_max_varying_scalars,
        clip_distance_count: final_clip_dist,
        cull_distance_count: final_cull_dist,
        vs_uses_instance_index,
        vs_input_loc_mask,
        vs_input_int_loc_mask,
        uses_discard,
        writes_depth,
        fs_uses_frag_coord: fs_static.uses_frag_coord,
        fs_uses_sample_id: fs_static.uses_sample_id,
        fs_sample_id_only_for_subpass_load: fs_static.sample_id_only_for_subpass_load,
        fs_uses_sample_pos: fs_static.uses_sample_pos,
        fs_uses_sample_mask_in: fs_static.uses_sample_mask_in,
        fs_writes_sample_mask: fs_static.writes_sample_mask,
        fs_writes_stencil_ref: fs_static.writes_stencil_ref,
        fs_uses_sample_interp: fs_static.uses_sample_interp,
        fs_uses_centroid_interp: fs_static.uses_centroid_interp,
        fs_uses_subgroup_ops: fs_static.uses_subgroup_ops,
        fs_reads_helper_invocation: fs_static.reads_helper_invocation,
        has_mem_writes,
        fs_early_fragment_tests,
        fs_flat_varying_mask,
        fs_nopersp_varying_mask,
        color_output_mask,
        full_color_output_mask,
        fs_writes_dual_src,
        fs_full_dual_src_output,
        xfb: xfb_layout,
        sample_sites,
    })
}

/// Compile a SPIR-V compute shader to native wide-wave SIMD machine code via Cranelift.
pub fn compile_compute_shader(
    spirv_words: &[u32],
    entry_point_name: &str,
) -> Result<CompiledComputeShader, CompileError> {
    compile_compute_shader_with_spec(spirv_words, entry_point_name, &HashMap::new())
}

/// Compile a SPIR-V compute shader with `VkSpecializationInfo` overrides.
pub fn compile_compute_shader_with_spec(
    spirv_words: &[u32],
    entry_point_name: &str,
    spec_overrides: &HashMap<u32, u64>,
) -> Result<CompiledComputeShader, CompileError> {
    compile_compute_shader_with_spec_and_remap(spirv_words, entry_point_name, spec_overrides, &[])
}

/// Compile a SPIR-V compute shader with specialization overrides and sparse descriptor binding remapping.
pub fn compile_compute_shader_with_spec_and_remap(
    spirv_words: &[u32],
    entry_point_name: &str,
    spec_overrides: &HashMap<u32, u64>,
    binding_remap: &[(u32, u32, u32)],
) -> Result<CompiledComputeShader, CompileError> {
    compile_compute_shader_with_subgroup_size(
        spirv_words,
        entry_point_name,
        spec_overrides,
        binding_remap,
        4,
    )
}

/// Compile a SPIR-V compute shader for a specific subgroup size (`4 | 8 | 16 | 32 | 64`).
pub fn compile_compute_shader_with_subgroup_size(
    spirv_words: &[u32],
    entry_point_name: &str,
    spec_overrides: &HashMap<u32, u64>,
    binding_remap: &[(u32, u32, u32)],
    subgroup_size: u32,
) -> Result<CompiledComputeShader, CompileError> {
    compile_compute_shader_uncached(
        JitArenaPool::default_global(),
        spirv_words,
        entry_point_name,
        spec_overrides,
        binding_remap,
        subgroup_size,
        None,
    )
}

fn compile_compute_shader_uncached(
    arena: &Arc<JitArenaPool>,
    spirv_words: &[u32],
    entry_point_name: &str,
    spec_overrides: &HashMap<u32, u64>,
    binding_remap: &[(u32, u32, u32)],
    subgroup_size: u32,
    db_layout: Option<&DbPipelineLayoutDesc>,
) -> Result<CompiledComputeShader, CompileError> {
    let out = compile_stage_internal(
        arena,
        spirv_words,
        entry_point_name,
        ExecutionModel::GLCompute,
        CompileStage::Compute,
        "vrooom_compute_wave",
        spec_overrides,
        binding_remap,
        subgroup_size,
        db_layout,
    )?;
    let entry_fn: ComputeWaveFn = unsafe { core::mem::transmute(out.code_ptr) };
    Ok(CompiledComputeShader {
        _code: out.code_lease,
        entry_fn,
        local_size: out.local_size,
        subgroup_size,
        has_control_barrier: out.has_control_barrier,
        has_cross_strip_subgroup_ops: out.has_cross_strip_subgroup_ops,
        has_mem_writes: out.has_mem_writes,
        workgroup_mem_bytes: out.workgroup_mem_bytes,
        spill_frame_bytes: out.spill_frame_bytes,
        sample_sites: out.sample_sites,
        bound_samplers: Mutex::new(HashMap::new()),
    })
}

/// Compile or reuse a SHA-256 content-hashed compute shader in the shared multi-buffered `arena`.
pub fn compile_compute_shader_in_arena(
    arena: &Arc<JitArenaPool>,
    spirv_words: &[u32],
    entry_point_name: &str,
    spec_overrides: &HashMap<u32, u64>,
    binding_remap: &[(u32, u32, u32)],
    subgroup_size: u32,
) -> Result<Arc<CompiledComputeShader>, CompileError> {
    compile_compute_shader_in_arena_with_db(
        arena,
        spirv_words,
        entry_point_name,
        spec_overrides,
        binding_remap,
        subgroup_size,
        None,
    )
}

/// Compile or reuse a SHA-256 content-hashed compute shader with optional
/// `VK_EXT_descriptor_buffer` layout specialization.
pub fn compile_compute_shader_in_arena_with_db(
    arena: &Arc<JitArenaPool>,
    spirv_words: &[u32],
    entry_point_name: &str,
    spec_overrides: &HashMap<u32, u64>,
    binding_remap: &[(u32, u32, u32)],
    subgroup_size: u32,
    db_layout: Option<&DbPipelineLayoutDesc>,
) -> Result<Arc<CompiledComputeShader>, CompileError> {
    let hash = hash_shader_content_with_subgroup_size_and_db(
        0,
        spirv_words,
        entry_point_name,
        spec_overrides,
        binding_remap,
        subgroup_size,
        db_layout,
    );
    arena.get_or_compile_compute(hash, || {
        compile_compute_shader_uncached(
            arena,
            spirv_words,
            entry_point_name,
            spec_overrides,
            binding_remap,
            subgroup_size,
            db_layout,
        )
    })
}

/// Compile a SPIR-V vertex shader to native wide-wave SIMD machine code via Cranelift.
pub fn compile_vertex_shader(
    spirv_words: &[u32],
    entry_point_name: &str,
) -> Result<CompiledVertexShader, CompileError> {
    compile_vertex_shader_with_spec(spirv_words, entry_point_name, &HashMap::new())
}

/// Compile a SPIR-V vertex shader with `VkSpecializationInfo` overrides.
pub fn compile_vertex_shader_with_spec(
    spirv_words: &[u32],
    entry_point_name: &str,
    spec_overrides: &HashMap<u32, u64>,
) -> Result<CompiledVertexShader, CompileError> {
    compile_vertex_shader_with_spec_and_remap(spirv_words, entry_point_name, spec_overrides, &[])
}

/// Compile a SPIR-V vertex shader with specialization overrides and sparse descriptor binding remapping.
pub fn compile_vertex_shader_with_spec_and_remap(
    spirv_words: &[u32],
    entry_point_name: &str,
    spec_overrides: &HashMap<u32, u64>,
    binding_remap: &[(u32, u32, u32)],
) -> Result<CompiledVertexShader, CompileError> {
    compile_vertex_shader_uncached(
        JitArenaPool::default_global(),
        spirv_words,
        entry_point_name,
        spec_overrides,
        binding_remap,
        None,
    )
}

fn compile_vertex_shader_uncached(
    arena: &Arc<JitArenaPool>,
    spirv_words: &[u32],
    entry_point_name: &str,
    spec_overrides: &HashMap<u32, u64>,
    binding_remap: &[(u32, u32, u32)],
    db_layout: Option<&DbPipelineLayoutDesc>,
) -> Result<CompiledVertexShader, CompileError> {
    let out = compile_stage_internal(
        arena,
        spirv_words,
        entry_point_name,
        ExecutionModel::Vertex,
        CompileStage::Vertex,
        "vrooom_vertex_wave",
        spec_overrides,
        binding_remap,
        4,
        db_layout,
    )?;
    let entry_fn: VertexWaveFn = unsafe { core::mem::transmute(out.code_ptr) };
    Ok(CompiledVertexShader {
        _code: out.code_lease,
        entry_fn,
        output_varying_scalars: out.max_varying_scalars,
        clip_distance_count: out.clip_distance_count,
        cull_distance_count: out.cull_distance_count,
        uses_instance_index: out.vs_uses_instance_index,
        writes_viewport_index: out.gs_writes_viewport_index,
        writes_layer: out.gs_writes_layer,
        has_mem_writes: out.has_mem_writes,
        input_loc_mask: out.vs_input_loc_mask,
        input_int_loc_mask: out.vs_input_int_loc_mask,
        xfb: out.xfb,
        sample_sites: out.sample_sites,
        bound_samplers: Mutex::new(HashMap::new()),
    })
}

/// Compile or reuse a SHA-256 content-hashed vertex shader in the shared multi-buffered `arena`.
pub fn compile_vertex_shader_in_arena(
    arena: &Arc<JitArenaPool>,
    spirv_words: &[u32],
    entry_point_name: &str,
    spec_overrides: &HashMap<u32, u64>,
    binding_remap: &[(u32, u32, u32)],
) -> Result<Arc<CompiledVertexShader>, CompileError> {
    compile_vertex_shader_in_arena_with_db(
        arena,
        spirv_words,
        entry_point_name,
        spec_overrides,
        binding_remap,
        None,
    )
}

pub fn compile_vertex_shader_in_arena_with_db(
    arena: &Arc<JitArenaPool>,
    spirv_words: &[u32],
    entry_point_name: &str,
    spec_overrides: &HashMap<u32, u64>,
    binding_remap: &[(u32, u32, u32)],
    db_layout: Option<&DbPipelineLayoutDesc>,
) -> Result<Arc<CompiledVertexShader>, CompileError> {
    let hash = hash_shader_content_with_subgroup_size_and_db(
        1,
        spirv_words,
        entry_point_name,
        spec_overrides,
        binding_remap,
        4,
        db_layout,
    );
    arena.get_or_compile_vertex(hash, || {
        compile_vertex_shader_uncached(
            arena,
            spirv_words,
            entry_point_name,
            spec_overrides,
            binding_remap,
            db_layout,
        )
    })
}

/// Compile a SPIR-V geometry shader to native machine code via Cranelift.
pub fn compile_geometry_shader(
    spirv_words: &[u32],
    entry_point_name: &str,
) -> Result<CompiledGeometryShader, CompileError> {
    compile_geometry_shader_with_spec(spirv_words, entry_point_name, &HashMap::new())
}

/// Compile a SPIR-V geometry shader with `VkSpecializationInfo` overrides.
pub fn compile_geometry_shader_with_spec(
    spirv_words: &[u32],
    entry_point_name: &str,
    spec_overrides: &HashMap<u32, u64>,
) -> Result<CompiledGeometryShader, CompileError> {
    compile_geometry_shader_with_spec_and_remap(spirv_words, entry_point_name, spec_overrides, &[])
}

/// Compile a SPIR-V geometry shader with specialization overrides and sparse descriptor binding remapping.
pub fn compile_geometry_shader_with_spec_and_remap(
    spirv_words: &[u32],
    entry_point_name: &str,
    spec_overrides: &HashMap<u32, u64>,
    binding_remap: &[(u32, u32, u32)],
) -> Result<CompiledGeometryShader, CompileError> {
    compile_geometry_shader_uncached(
        JitArenaPool::default_global(),
        spirv_words,
        entry_point_name,
        spec_overrides,
        binding_remap,
        None,
    )
}

fn compile_geometry_shader_uncached(
    arena: &Arc<JitArenaPool>,
    spirv_words: &[u32],
    entry_point_name: &str,
    spec_overrides: &HashMap<u32, u64>,
    binding_remap: &[(u32, u32, u32)],
    db_layout: Option<&DbPipelineLayoutDesc>,
) -> Result<CompiledGeometryShader, CompileError> {
    let out = compile_stage_internal(
        arena,
        spirv_words,
        entry_point_name,
        ExecutionModel::Geometry,
        CompileStage::Geometry,
        "vrooom_geometry_wave",
        spec_overrides,
        binding_remap,
        4,
        db_layout,
    )?;
    let entry_fn: GeometryWaveFn = unsafe { core::mem::transmute(out.code_ptr) };
    Ok(CompiledGeometryShader {
        _code: out.code_lease,
        entry_fn,
        input_topology: out.geom_input.unwrap_or(GeomInputTopology::Triangles),
        output_topology: out.geom_output.unwrap_or(GeomOutputTopology::TriangleStrip),
        max_vertices: out
            .geom_max_vertices
            .min(vrooom_spirv::MAX_GEOMETRY_OUTPUT_VERTICES),
        invocations: out
            .geom_invocations
            .clamp(1, vrooom_spirv::MAX_GEOMETRY_INVOCATIONS),
        output_varying_scalars: out.max_varying_scalars,
        clip_distance_count: out.clip_distance_count,
        cull_distance_count: out.cull_distance_count,
        writes_prim_id: out.gs_writes_prim_id,
        writes_layer: out.gs_writes_layer,
        writes_viewport_index: out.gs_writes_viewport_index,
        has_mem_writes: out.has_mem_writes,
        xfb: out.xfb,
        sample_sites: out.sample_sites,
        bound_samplers: Mutex::new(HashMap::new()),
    })
}

/// Compile or reuse a SHA-256 content-hashed geometry shader in the shared multi-buffered `arena`.
pub fn compile_geometry_shader_in_arena(
    arena: &Arc<JitArenaPool>,
    spirv_words: &[u32],
    entry_point_name: &str,
    spec_overrides: &HashMap<u32, u64>,
    binding_remap: &[(u32, u32, u32)],
) -> Result<Arc<CompiledGeometryShader>, CompileError> {
    compile_geometry_shader_in_arena_with_db(
        arena,
        spirv_words,
        entry_point_name,
        spec_overrides,
        binding_remap,
        None,
    )
}

pub fn compile_geometry_shader_in_arena_with_db(
    arena: &Arc<JitArenaPool>,
    spirv_words: &[u32],
    entry_point_name: &str,
    spec_overrides: &HashMap<u32, u64>,
    binding_remap: &[(u32, u32, u32)],
    db_layout: Option<&DbPipelineLayoutDesc>,
) -> Result<Arc<CompiledGeometryShader>, CompileError> {
    let hash = hash_shader_content_with_subgroup_size_and_db(
        2,
        spirv_words,
        entry_point_name,
        spec_overrides,
        binding_remap,
        4,
        db_layout,
    );
    arena.get_or_compile_geometry(hash, || {
        compile_geometry_shader_uncached(
            arena,
            spirv_words,
            entry_point_name,
            spec_overrides,
            binding_remap,
            db_layout,
        )
    })
}

/// Compile a SPIR-V pull-model fragment shader to native wide-wave SIMD machine code via Cranelift.
pub fn compile_fragment_shader(
    spirv_words: &[u32],
    entry_point_name: &str,
) -> Result<CompiledFragmentShader, CompileError> {
    compile_fragment_shader_with_spec(spirv_words, entry_point_name, &HashMap::new())
}

/// Compile a SPIR-V pull-model fragment shader with `VkSpecializationInfo` overrides.
pub fn compile_fragment_shader_with_spec(
    spirv_words: &[u32],
    entry_point_name: &str,
    spec_overrides: &HashMap<u32, u64>,
) -> Result<CompiledFragmentShader, CompileError> {
    compile_fragment_shader_with_spec_and_remap(spirv_words, entry_point_name, spec_overrides, &[])
}

/// Compile a SPIR-V pull-model fragment shader with specialization overrides and sparse descriptor binding remapping.
pub fn compile_fragment_shader_with_spec_and_remap(
    spirv_words: &[u32],
    entry_point_name: &str,
    spec_overrides: &HashMap<u32, u64>,
    binding_remap: &[(u32, u32, u32)],
) -> Result<CompiledFragmentShader, CompileError> {
    compile_fragment_shader_uncached(
        JitArenaPool::default_global(),
        spirv_words,
        entry_point_name,
        spec_overrides,
        binding_remap,
        None,
    )
}

fn compile_fragment_shader_uncached(
    arena: &Arc<JitArenaPool>,
    spirv_words: &[u32],
    entry_point_name: &str,
    spec_overrides: &HashMap<u32, u64>,
    binding_remap: &[(u32, u32, u32)],
    db_layout: Option<&DbPipelineLayoutDesc>,
) -> Result<CompiledFragmentShader, CompileError> {
    let out = compile_stage_internal(
        arena,
        spirv_words,
        entry_point_name,
        ExecutionModel::Fragment,
        CompileStage::Fragment,
        "vrooom_fragment_wave",
        spec_overrides,
        binding_remap,
        4,
        db_layout,
    )?;
    let entry_fn: FragmentWaveFn = unsafe { core::mem::transmute(out.code_ptr) };
    let fast_affine_nodepth_fn: Option<FragmentWaveFn> = out
        .fast_code_ptr
        .map(|p| unsafe { core::mem::transmute(p) });
    let fast_persp_nodepth_fn: Option<FragmentWaveFn> = out
        .fast_persp_code_ptr
        .map(|p| unsafe { core::mem::transmute(p) });
    Ok(CompiledFragmentShader {
        _code: out.code_lease,
        entry_fn,
        fast_affine_nodepth_fn,
        fast_persp_nodepth_fn,
        input_varying_scalars: out.max_varying_scalars,
        uses_discard: out.uses_discard,
        writes_depth: out.writes_depth,
        uses_frag_coord: out.fs_uses_frag_coord,
        uses_sample_id: out.fs_uses_sample_id,
        sample_id_only_for_subpass_load: out.fs_sample_id_only_for_subpass_load,
        uses_sample_pos: out.fs_uses_sample_pos,
        uses_sample_mask_in: out.fs_uses_sample_mask_in,
        writes_sample_mask: out.fs_writes_sample_mask,
        writes_stencil_ref: out.fs_writes_stencil_ref,
        uses_sample_interp: out.fs_uses_sample_interp,
        uses_centroid_interp: out.fs_uses_centroid_interp,
        uses_subgroup_ops: out.fs_uses_subgroup_ops,
        reads_helper_invocation: out.fs_reads_helper_invocation,
        has_mem_writes: out.has_mem_writes,
        early_fragment_tests: out.fs_early_fragment_tests,
        flat_varying_mask: out.fs_flat_varying_mask,
        nopersp_varying_mask: out.fs_nopersp_varying_mask,
        color_output_mask: out.color_output_mask,
        full_color_output_mask: out.full_color_output_mask,
        writes_dual_src: out.fs_writes_dual_src,
        full_dual_src_output: out.fs_full_dual_src_output,
        sample_sites: out.sample_sites,
        bound_samplers: Mutex::new(HashMap::new()),
    })
}

/// Compile or reuse a SHA-256 content-hashed fragment shader in the shared multi-buffered `arena`.
pub fn compile_fragment_shader_in_arena(
    arena: &Arc<JitArenaPool>,
    spirv_words: &[u32],
    entry_point_name: &str,
    spec_overrides: &HashMap<u32, u64>,
    binding_remap: &[(u32, u32, u32)],
) -> Result<Arc<CompiledFragmentShader>, CompileError> {
    compile_fragment_shader_in_arena_with_db(
        arena,
        spirv_words,
        entry_point_name,
        spec_overrides,
        binding_remap,
        None,
    )
}

pub fn compile_fragment_shader_in_arena_with_db(
    arena: &Arc<JitArenaPool>,
    spirv_words: &[u32],
    entry_point_name: &str,
    spec_overrides: &HashMap<u32, u64>,
    binding_remap: &[(u32, u32, u32)],
    db_layout: Option<&DbPipelineLayoutDesc>,
) -> Result<Arc<CompiledFragmentShader>, CompileError> {
    let hash = hash_shader_content_with_subgroup_size_and_db(
        3,
        spirv_words,
        entry_point_name,
        spec_overrides,
        binding_remap,
        4,
        db_layout,
    );
    arena.get_or_compile_fragment(hash, || {
        compile_fragment_shader_uncached(
            arena,
            spirv_words,
            entry_point_name,
            spec_overrides,
            binding_remap,
            db_layout,
        )
    })
}
