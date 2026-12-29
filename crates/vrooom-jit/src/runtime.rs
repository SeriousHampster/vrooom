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

//! Runtime ABI structs and vectorized math helpers callable from Cranelift JIT code.

use vrooom_rast::{TriangleSetup, MAX_VARYING_SCALARS, Z_ORDER_QUAD_OFFSETS};
pub use vrooom_sched::WaveWidth;
pub use vrooom_tex::abi::{
    empty_buf_dir_ptr, empty_img_dir_ptr, empty_samp_dir_ptr, DescriptorBufferBinding,
    DescriptorBufferSetBinding, DescriptorImageBinding, DescriptorSamplerBinding, DescriptorSetExt,
    DescriptorTable, TexWaveRequest, TexelReadFn, TexelWriteFn, WaveSampleFn, DB_DESC_SIZE_AS,
    DB_DESC_SIZE_BUFFER, DB_DESC_SIZE_COMBINED, DB_DESC_SIZE_IMAGE, DB_DESC_SIZE_SAMPLER,
    DB_OFFSET_ALIGNMENT, DESC_PAGE_MASK, DESC_PAGE_SHIFT, DESC_PAGE_SIZE, EMPTY_BUF_PAGE,
    EMPTY_IMG_PAGE, EMPTY_SAMP_PAGE, IMG_CHROMA_UNCACHED_RO, IMG_LAYOUT_ASTC_LDR, IMG_LAYOUT_BC,
    IMG_LAYOUT_ETC2_EAC, IMG_LAYOUT_LINEAR, IMG_LAYOUT_YCBCR_MULTIPLANE,
    IMG_LAYOUT_YCBCR_PACKED422, MAX_BINDINGS_PER_SET, MAX_DESCRIPTOR_SETS,
    MAX_DYNAMIC_BUFFERS_PER_SET, MAX_MIP_LEVELS, MAX_PUSH_CONSTANT_BYTES, MAX_SAMPLE_SITES,
    MAX_WAVE_LANES, VIEW_TYPE_BUFFER,
};

/// Compile-time metadata for one Vulkan binding inside a `VK_EXT_descriptor_buffer` set layout.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DbBindingDesc {
    pub vk_binding: u32,
    pub byte_offset: u64,
    /// Per-element byte stride (16 B buffer, 128 B image/texel, 64 B sampler, 192 B combined,
    /// 8 B AS, `max(allowed)` for mutable, `0` for inline uniform block).
    pub stride: u32,
    /// Declared descriptor count (or byte size for inline uniform blocks).
    pub count: u32,
    pub is_inline_ubo: bool,
    pub is_combined: bool,
    pub is_accel_struct: bool,
    pub has_imm_samplers: bool,
    /// Base index into `DescriptorTable::db_embedded_samplers[set]` when `has_imm_samplers`.
    pub imm_sampler_base: u32,
}

/// Compile-time metadata for one set slot of a `VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT` pipeline.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct DbSetLayoutDesc {
    /// True for `VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT` sets
    /// (`bufferlessPushDescriptors = VK_TRUE`: uses traditional `DescriptorTable` lookup).
    pub is_push_descriptor: bool,
    /// True for `VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT`.
    pub is_embedded_samplers: bool,
    /// Bindings sorted ascending by `vk_binding`.
    pub bindings: Vec<DbBindingDesc>,
}

impl DbSetLayoutDesc {
    #[inline]
    pub fn find_binding(&self, vk_binding: u32) -> Option<&DbBindingDesc> {
        self.bindings
            .binary_search_by_key(&vk_binding, |b| b.vk_binding)
            .ok()
            .map(|i| &self.bindings[i])
    }
}

/// Full pipeline-level `VK_EXT_descriptor_buffer` layout passed to Option-A JIT specialization.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct DbPipelineLayoutDesc {
    pub sets: [Option<DbSetLayoutDesc>; MAX_DESCRIPTOR_SETS],
}

/// Flattened 32-byte Z-order quad offset LUT `[ox0, oy0, ox1, oy1, ...]` for FS JIT.
pub static Z_QUAD_XY_LUT: [u8; 32] = {
    let mut out = [0u8; 32];
    let mut i = 0;
    while i < 16 {
        out[i * 2] = Z_ORDER_QUAD_OFFSETS[i].0;
        out[i * 2 + 1] = Z_ORDER_QUAD_OFFSETS[i].1;
        i += 1;
    }
    out
};

/// Aligned 128-byte f32 Z-order quad offset LUT `[ox0, oy0, ox1, oy1, ...]` for FS JIT
/// (`vbroadcastss` directly into `F32X4` with zero `u8->i32->f32` conversions or `insertlane`s!).
#[repr(C, align(64))]
pub struct AlignedZQuadF32Lut(pub [f32; 32]);

pub static Z_QUAD_F32_LUT: AlignedZQuadF32Lut = {
    let mut out = [0.0f32; 32];
    let mut i = 0;
    while i < 16 {
        out[i * 2] = Z_ORDER_QUAD_OFFSETS[i].0 as f32;
        out[i * 2 + 1] = Z_ORDER_QUAD_OFFSETS[i].1 as f32;
        i += 1;
    }
    AlignedZQuadF32Lut(out)
};

/// `FragmentWaveContext::flags` bit 0: caller will not read `out_depth`, so the FS
/// may skip per-quad `frag_z` interpolation and `out_depth` stores when unused.
pub const FS_FLAG_SKIP_DEPTH: u32 = 1 << 0;

/// Bit 30 of a compute wave return phase ID: distinguishes a subgroup-local sync phase
/// (`G > 4` cross-strip subgroup op / subgroup barrier / divergent-branch sync) from a
/// workgroup-wide `OpControlBarrier` phase (bit 30 == 0). Fits cleanly in positive `i32`.
pub const SG_PHASE_BIT: u32 = 1u32 << 30;

/// Per-CU L1-resident scratchpad for cross-strip compute subgroup ops (`G ∈ {8, 16, 32, 64}`).
/// Only one subgroup (`<= 64` lanes, `<= 16` SIMD4 strips) steps through a subgroup phase at a
/// time, so 3.25 KiB stays permanently L1-hot with zero inter-subgroup interference.
#[repr(C, align(64))]
pub struct SubgroupScratch {
    /// Per-strip shifted 4-bit active lane mask: strip `s` writes `(active_4bits as u64) << (s*4)`.
    pub strip_active: [u64; 16],
    /// Per-strip shifted 4-bit predicate mask (for Ballot/All/Any) or branch-any flag bitmask.
    pub strip_pred: [u64; 16],
    /// 32-bit lane/strip payloads (`comp ∈ 0..4`, `lane_or_strip ∈ 0..64`, 16-byte aligned per strip).
    pub data32: [[u32; 64]; 4],
    /// 64-bit lane/strip payloads (`comp ∈ 0..4`, `lane_or_strip ∈ 0..64`).
    pub data64: [[u64; 64]; 4],
}

impl SubgroupScratch {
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

/// Context struct passed to JIT-compiled Compute Shader waves (`W = 4 | 16 | 64`).
#[repr(C, align(64))]
pub struct ComputeWaveContext {
    pub wave_width: u32,
    pub local_linear_base: u32,
    pub exec_mask: u64,
    pub workgroup_id: [u32; 3],
    pub _pad0: u32,
    pub num_workgroups: [u32; 3],
    pub _pad1: u32,
    pub local_size: [u32; 3],
    pub _pad2: u32,
    pub descriptors: *const DescriptorTable,
    pub push_constants: *const u8,
    pub push_constants_size: u32,
    pub resume_phase: u32,
    /// Per-CU 64 KiB Workgroup shared memory (LDS) owned exclusively by this CU.
    pub workgroup_mem: *mut u8,
    pub workgroup_mem_size: u32,
    pub spill_stride: u32,
    /// Per-wave coroutine spill buffer on this CU for live SSA/locals across `OpControlBarrier`.
    pub spill_ptr: *mut u8,
    /// Per-CU L1 scratchpads (ping-pong write/read pair) for cross-strip subgroup ops (`G > 4`).
    pub sg_scratch_write: *mut SubgroupScratch,
    pub sg_scratch_read: *const SubgroupScratch,
}

/// Context struct passed to JIT-compiled Vertex Shader waves (`W = 4 | 16 | 64`).
///
/// All SOA arrays use stride `64` floats per scalar slot (`[slot * 64 + lane]`), so every
/// 4-lane SIMD strip (`strip*4 .. strip*4+4`) is a single 16-byte aligned `F32X4` load/store!
#[repr(C, align(64))]
pub struct VertexWaveContext {
    pub wave_width: u32,
    pub instance_index: u32,
    pub exec_mask: u64,
    /// Per-lane `gl_VertexIndex` values (`[i32; 64]`, 16-byte aligned).
    pub vertex_indices: *const i32,
    /// Gathered SOA vertex input attributes (`[MAX_VARYING_SCALARS * 64]`).
    pub in_attrs: *const f32,
    /// Output clip-space `gl_Position` SOA (`[4 * 64]`: X[64], Y[64], Z[64], W[64]).
    pub out_pos: *mut f32,
    /// Output vertex varyings SOA (`[MAX_VARYING_SCALARS * 64]`).
    pub out_attrs: *mut f32,
    pub descriptors: *const DescriptorTable,
    pub push_constants: *const u8,
    pub push_constants_size: u32,
    pub base_vertex: i32,
    pub base_instance: u32,
    pub draw_index: u32,
    /// Optional output `gl_PointSize` SOA (`[64]`, null-safe).
    pub out_point_size: *mut f32,
    /// Optional output `gl_ClipDistance` SOA (`[8 * 64]`, null-safe).
    pub out_clip_dist: *mut f32,
    /// Optional output `gl_CullDistance` SOA (`[8 * 64]`, null-safe).
    pub out_cull_dist: *mut f32,
    /// Optional output `gl_ViewportIndex` SOA (`[64]`, null-safe; `shaderOutputViewportIndex`).
    pub out_viewport_index: *mut u32,
    /// Optional output `gl_Layer` SOA (`[64]`, null-safe; `shaderOutputLayer`).
    pub out_layer: *mut u32,
    /// Active multiview `ViewIndex` (`0` when non-multiview).
    pub view_index: u32,
}

/// Context struct passed to JIT-compiled pull-model Fragment Shader waves (`W = 4 | 16 | 64`).
///
/// Every 4-lane strip is one Z-order 2×2 pixel quad `(ox, oy)` inside an 8×8 tile.
/// Varying inputs are pulled directly from `tri: *const TriangleSetup` via 2 FMAs and 0 divs!
#[repr(C, align(64))]
pub struct FragmentWaveContext {
    pub wave_width: u32,
    pub quad_base: u32,
    pub tile_px_x: i32,
    pub tile_px_y: i32,
    pub exec_mask: u64,
    /// Covered pixels (`live_mask`), updated in-place if shader executes `discard`/`OpKill`.
    pub live_mask: u64,
    /// Read-only reference to `TriangleSetup` inside `TriangleSetupPool`.
    pub tri: *const TriangleSetup,
    /// Pointer to `Z_QUAD_F32_LUT.0` (128 bytes: 16 `(ox, oy)` f32 pairs).
    pub z_lut: *const f32,
    /// Output color attachment 0 SOA (`[4 * 64]`: R[64], G[64], B[64], A[64]).
    pub out_color: *mut f32,
    /// Output fragment depth (`[64]`, initialized to interpolated `frag_z` unless `FS_FLAG_SKIP_DEPTH`).
    pub out_depth: *mut f32,
    pub descriptors: *const DescriptorTable,
    pub push_constants: *const u8,
    pub push_constants_size: u32,
    /// Bitmask of `FS_FLAG_*` wave hints (0 = default, always writes `out_depth`).
    pub flags: u32,
    /// Active sample index (`0..3`) for per-sample shading passes (`0` for pixel-rate).
    pub sample_id: u32,
    /// Active evaluation X/Y offset inside the pixel (`0.5, 0.5` for pixel-rate; `(sx, sy)` for sample-rate).
    pub sample_pos_x: f32,
    pub sample_pos_y: f32,
    /// Active MSAA sample positions `[x0, y0, x1, y1, x2, y2, x3, y3]` in `[0.0, 1.0)` (for `interpolateAtSample`).
    pub sample_locs_xy: [f32; 8],
    /// Optional per-lane `gl_SampleMaskIn[0]` (`[u32; 64]`, null -> `1 << sample_id`).
    pub sample_mask_in: *const u32,
    /// Optional per-lane `gl_SampleMask[0]` output (`[u32; 64]`, null-safe).
    pub sample_mask_out: *mut u32,
    /// Optional per-lane centroid X/Y delta relative to `(sample_pos_x, sample_pos_y)` (`[f32; 64]`, null -> `0.0`).
    pub centroid_dx: *const f32,
    pub centroid_dy: *const f32,
    /// Optional per-lane `FragStencilRefEXT` output (`[u32; 64]`, null-safe; `VK_EXT_shader_stencil_export`).
    pub out_stencil_ref: *mut u32,
    /// Active multiview `ViewIndex` (`0` when non-multiview).
    pub view_index: u32,
}

impl Default for FragmentWaveContext {
    fn default() -> Self {
        Self {
            wave_width: 64,
            quad_base: 0,
            tile_px_x: 0,
            tile_px_y: 0,
            exec_mask: 0,
            live_mask: 0,
            tri: core::ptr::null(),
            z_lut: Z_QUAD_F32_LUT.0.as_ptr(),
            out_color: core::ptr::null_mut(),
            out_depth: core::ptr::null_mut(),
            descriptors: core::ptr::null(),
            push_constants: core::ptr::null(),
            push_constants_size: 0,
            flags: 0,
            sample_id: 0,
            sample_pos_x: 0.5,
            sample_pos_y: 0.5,
            sample_locs_xy: [0.375, 0.125, 0.875, 0.375, 0.125, 0.625, 0.625, 0.875],
            sample_mask_in: core::ptr::null(),
            sample_mask_out: core::ptr::null_mut(),
            centroid_dx: core::ptr::null(),
            centroid_dy: core::ptr::null(),
            out_stencil_ref: core::ptr::null_mut(),
            view_index: 0,
        }
    }
}

/// Single input vertex fed into a JIT-compiled Geometry Shader invocation.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GsInVertex {
    pub pos: [f32; 4],
    pub attrs: [f32; MAX_VARYING_SCALARS],
    pub clip_dist: [f32; 8],
    pub cull_dist: [f32; 8],
    pub point_size: f32,
    /// `gl_Layer` written by the vertex shader (`shaderOutputLayer`); `0` otherwise.
    pub layer: u32,
    pub _pad: [u32; 2],
}

impl Default for GsInVertex {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0, 0.0, 1.0],
            attrs: [0.0; MAX_VARYING_SCALARS],
            clip_dist: [0.0; 8],
            cull_dist: [0.0; 8],
            point_size: 1.0,
            layer: 0,
            _pad: [0; 2],
        }
    }
}

/// Single output vertex (or `EndPrimitive` strip-break marker when `is_end_prim != 0`)
/// emitted by a JIT-compiled Geometry Shader invocation.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GsOutVertex {
    pub pos: [f32; 4],
    pub attrs: [f32; MAX_VARYING_SCALARS],
    pub clip_dist: [f32; 8],
    pub cull_dist: [f32; 8],
    pub point_size: f32,
    pub prim_id: u32,
    pub layer: u32,
    pub viewport_index: u32,
    pub is_end_prim: u32,
    pub stream: u32,
    pub _pad: [u32; 2],
}

impl Default for GsOutVertex {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0, 0.0, 1.0],
            attrs: [0.0; MAX_VARYING_SCALARS],
            clip_dist: [0.0; 8],
            cull_dist: [0.0; 8],
            point_size: 1.0,
            prim_id: 0,
            layer: 0,
            viewport_index: 0,
            is_end_prim: 0,
            stream: 0,
            _pad: [0; 2],
        }
    }
}

/// Context struct passed to JIT-compiled Geometry Shader invocations (1 invocation per call).
#[repr(C, align(64))]
pub struct GeometryWaveContext {
    pub in_verts: *const GsInVertex,
    pub in_vert_count: u32,
    pub in_prim_id: u32,
    pub invocation_id: u32,
    pub max_vertices: u32,
    pub out_varying_count: u32,
    pub out_buf: *mut GsOutVertex,
    pub out_cap: u32,
    pub out_len: u32,
    pub emitted_verts: u32,
    pub _pad0: u32,
    pub descriptors: *const DescriptorTable,
    pub push_constants: *const u8,
    pub push_constants_size: u32,
    pub _pad1: u32,
    pub cur_pos: [f32; 4],
    pub cur_attrs: [f32; MAX_VARYING_SCALARS],
    pub cur_clip_dist: [f32; 8],
    pub cur_cull_dist: [f32; 8],
    pub cur_point_size: f32,
    pub cur_prim_id: u32,
    pub cur_layer: u32,
    pub cur_viewport_index: u32,
    pub view_index: u32,
}

impl Default for GeometryWaveContext {
    fn default() -> Self {
        Self {
            in_verts: core::ptr::null(),
            in_vert_count: 0,
            in_prim_id: 0,
            invocation_id: 0,
            max_vertices: 0,
            out_varying_count: 0,
            out_buf: core::ptr::null_mut(),
            out_cap: 0,
            out_len: 0,
            emitted_verts: 0,
            _pad0: 0,
            descriptors: core::ptr::null(),
            push_constants: core::ptr::null(),
            push_constants_size: 0,
            _pad1: 0,
            cur_pos: [0.0, 0.0, 0.0, 1.0],
            cur_attrs: [0.0; MAX_VARYING_SCALARS],
            cur_clip_dist: [0.0; 8],
            cur_cull_dist: [0.0; 8],
            cur_point_size: 1.0,
            cur_prim_id: 0,
            cur_layer: 0,
            cur_viewport_index: 0,
            view_index: 0,
        }
    }
}

/// Compute wave entrypoint: returns `0` when the wave completed, or `phase_id > 0`
/// when all strips in the wave yielded at `OpControlBarrier` #`phase_id`.
pub type ComputeWaveFn = unsafe extern "C" fn(ctx: *mut ComputeWaveContext) -> u32;
pub type VertexWaveFn = unsafe extern "C" fn(ctx: *mut VertexWaveContext);
pub type GeometryWaveFn = unsafe extern "C" fn(ctx: *mut GeometryWaveContext);
pub type FragmentWaveFn = unsafe extern "C" fn(ctx: *mut FragmentWaveContext);

/// Runtime helper invoked by JIT-compiled Geometry Shaders on `OpEmitVertex` / `OpEmitStreamVertex`.
pub extern "C" fn vrooom_gs_emit_vertex(ctx: *mut GeometryWaveContext, stream: u32) {
    if stream >= 4 || ctx.is_null() {
        return;
    }
    unsafe {
        let c = &mut *ctx;
        if c.emitted_verts >= c.max_vertices || c.out_len >= c.out_cap || c.out_buf.is_null() {
            return;
        }
        let dst = &mut *c.out_buf.add(c.out_len as usize);
        dst.pos = c.cur_pos;
        let n = (c.out_varying_count as usize).min(MAX_VARYING_SCALARS);
        if n > 0 {
            dst.attrs[..n].copy_from_slice(&c.cur_attrs[..n]);
        }
        dst.clip_dist = c.cur_clip_dist;
        dst.cull_dist = c.cur_cull_dist;
        dst.point_size = c.cur_point_size;
        dst.prim_id = c.cur_prim_id;
        dst.layer = c.cur_layer;
        dst.viewport_index = c.cur_viewport_index;
        dst.is_end_prim = 0;
        dst.stream = stream;
        c.out_len += 1;
        c.emitted_verts += 1;
    }
}

/// Runtime helper invoked by JIT-compiled Geometry Shaders on `OpEndPrimitive` / `OpEndStreamPrimitive`.
pub extern "C" fn vrooom_gs_end_primitive(ctx: *mut GeometryWaveContext, stream: u32) {
    if stream >= 4 || ctx.is_null() {
        return;
    }
    unsafe {
        let c = &mut *ctx;
        if c.out_len == 0 || c.out_len >= c.out_cap || c.out_buf.is_null() {
            return;
        }
        let prev = &*c.out_buf.add((c.out_len - 1) as usize);
        if prev.is_end_prim != 0 && prev.stream == stream {
            return;
        }
        let dst = &mut *c.out_buf.add(c.out_len as usize);
        dst.is_end_prim = 1;
        dst.stream = stream;
        c.out_len += 1;
    }
}

// ============================================================================
// Runtime Math Intrinsics Registered with Cranelift JITBuilder
// ============================================================================

pub extern "C" fn vrooom_sin_f32(x: f32) -> f32 {
    x.sin()
}
pub extern "C" fn vrooom_cos_f32(x: f32) -> f32 {
    x.cos()
}
pub extern "C" fn vrooom_tan_f32(x: f32) -> f32 {
    x.tan()
}
pub extern "C" fn vrooom_asin_f32(x: f32) -> f32 {
    x.asin()
}
pub extern "C" fn vrooom_acos_f32(x: f32) -> f32 {
    x.acos()
}
pub extern "C" fn vrooom_atan_f32(x: f32) -> f32 {
    x.atan()
}
pub extern "C" fn vrooom_atan2_f32(y: f32, x: f32) -> f32 {
    y.atan2(x)
}
pub extern "C" fn vrooom_exp_f32(x: f32) -> f32 {
    x.exp()
}
pub extern "C" fn vrooom_exp2_f32(x: f32) -> f32 {
    x.exp2()
}
pub extern "C" fn vrooom_log_f32(x: f32) -> f32 {
    x.ln()
}
pub extern "C" fn vrooom_log2_f32(x: f32) -> f32 {
    x.log2()
}
pub extern "C" fn vrooom_pow_f32(x: f32, y: f32) -> f32 {
    x.powf(y)
}
pub extern "C" fn vrooom_sinh_f32(x: f32) -> f32 {
    // Match GLSL spec reference `(exp(x) - exp(-x)) / 2` overflow threshold for `|x| > ln(FLT_MAX)`
    // while preserving full precision near zero via `f32::sinh`.
    if x.abs() > 88.722839 {
        (x.exp() - (-x).exp()) * 0.5
    } else {
        x.sinh()
    }
}
pub extern "C" fn vrooom_cosh_f32(x: f32) -> f32 {
    // Match GLSL spec reference `(exp(x) + exp(-x)) / 2` so `|x| > ln(FLT_MAX)` overflows to +Inf.
    (x.exp() + (-x).exp()) * 0.5
}
pub extern "C" fn vrooom_tanh_f32(x: f32) -> f32 {
    x.tanh()
}
pub extern "C" fn vrooom_asinh_f32(x: f32) -> f32 {
    x.asinh()
}
pub extern "C" fn vrooom_acosh_f32(x: f32) -> f32 {
    x.acosh()
}
pub extern "C" fn vrooom_atanh_f32(x: f32) -> f32 {
    // Compute in f64 to avoid std `f32::atanh` cancellation error near x = -1 + eps.
    (x as f64).atanh() as f32
}
pub extern "C" fn vrooom_round_f32(x: f32) -> f32 {
    x.round()
}
pub extern "C" fn vrooom_round_even_f32(x: f32) -> f32 {
    x.round_ties_even()
}
pub extern "C" fn vrooom_frexp_sig_f32(x: f32) -> f32 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let mut bits = x.to_bits();
    let exp_raw = (bits >> 23) & 0xFF;
    if exp_raw == 0 {
        bits = (x * 16_777_216.0f32).to_bits();
    }
    f32::from_bits((bits & 0x807F_FFFF) | (126u32 << 23))
}
pub extern "C" fn vrooom_frexp_exp_f32(x: f32) -> i32 {
    if x == 0.0 || !x.is_finite() {
        return 0;
    }
    let bits = x.to_bits();
    let exp_raw = ((bits >> 23) & 0xFF) as i32;
    if exp_raw == 0 {
        let nb = (x * 16_777_216.0f32).to_bits();
        (((nb >> 23) & 0xFF) as i32) - 126 - 24
    } else {
        exp_raw - 126
    }
}
pub extern "C" fn vrooom_ldexp_f32(x: f32, exp: i32) -> f32 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    if exp > 278 {
        return if x.is_sign_negative() {
            f32::NEG_INFINITY
        } else {
            f32::INFINITY
        };
    }
    if exp < -278 {
        return if x.is_sign_negative() { -0.0 } else { 0.0 };
    }
    ((x as f64) * (exp as f64).exp2()) as f32
}

/// Exact 192-bit saturating integer dot product with accumulate for one lane
/// (`OpSDotAccSat`, `OpUDotAccSat`, `OpSUDotAccSat` across 8/16/32/64-bit widths).
///
/// `flags`:
/// - bit 0: `a_signed`
/// - bit 1: `b_signed`
/// - bit 2: `acc_signed`
/// - bits 8..15: `res_width` (`8`, `16`, `32`, or `64`)
pub extern "C" fn vrooom_idot_accsat_64(
    a_ptr: *const u64,
    b_ptr: *const u64,
    acc: u64,
    count: u32,
    flags: u32,
) -> u64 {
    #[inline]
    fn add_u192(hi: &mut u64, lo: &mut u128, val: u128) {
        let (new_lo, carry) = lo.overflowing_add(val);
        *lo = new_lo;
        if carry {
            *hi = hi.wrapping_add(1);
        }
    }
    #[inline]
    fn sub_u192(a_hi: u64, a_lo: u128, b_hi: u64, b_lo: u128) -> (u64, u128) {
        let (lo, borrow) = a_lo.overflowing_sub(b_lo);
        let hi = a_hi.wrapping_sub(b_hi).wrapping_sub(u64::from(borrow));
        (hi, lo)
    }

    let a_signed = (flags & 1) != 0;
    let b_signed = (flags & 2) != 0;
    let acc_signed = (flags & 4) != 0;
    let res_w = ((flags >> 8) & 0xFF).clamp(8, 64);

    let mut pos_hi = 0u64;
    let mut pos_lo = 0u128;
    let mut neg_hi = 0u64;
    let mut neg_lo = 0u128;

    let n = (count as usize).min(16);
    for i in 0..n {
        let a = unsafe { *a_ptr.add(i) };
        let b = unsafe { *b_ptr.add(i) };
        let a_neg = a_signed && (a as i64) < 0;
        let b_neg = b_signed && (b as i64) < 0;
        let a_abs = if a_neg {
            (a as i64).unsigned_abs() as u128
        } else {
            a as u128
        };
        let b_abs = if b_neg {
            (b as i64).unsigned_abs() as u128
        } else {
            b as u128
        };
        let prod = a_abs * b_abs;
        if a_neg != b_neg {
            add_u192(&mut neg_hi, &mut neg_lo, prod);
        } else {
            add_u192(&mut pos_hi, &mut pos_lo, prod);
        }
    }

    if acc_signed && (acc as i64) < 0 {
        add_u192(
            &mut neg_hi,
            &mut neg_lo,
            (acc as i64).unsigned_abs() as u128,
        );
    } else {
        add_u192(&mut pos_hi, &mut pos_lo, acc as u128);
    }

    if (pos_hi, pos_lo) >= (neg_hi, neg_lo) {
        let (d_hi, d_lo) = sub_u192(pos_hi, pos_lo, neg_hi, neg_lo);
        let max_v: u128 = if acc_signed {
            (1u128 << (res_w - 1)) - 1
        } else if res_w == 64 {
            u64::MAX as u128
        } else {
            (1u128 << res_w) - 1
        };
        if d_hi > 0 || d_lo >= max_v {
            max_v as u64
        } else {
            d_lo as u64
        }
    } else {
        if !acc_signed {
            return 0;
        }
        let (d_hi, d_lo) = sub_u192(neg_hi, neg_lo, pos_hi, pos_lo);
        let min_mag: u128 = 1u128 << (res_w - 1);
        let clamped = if d_hi > 0 || d_lo >= min_mag {
            min_mag
        } else {
            d_lo
        };
        let neg = (clamped as u64).wrapping_neg();
        if res_w < 64 {
            let shift = 64 - res_w;
            (((neg as i64) << shift) >> shift) as u64
        } else {
            neg
        }
    }
}

/// Backs `OpReadClockKHR` for both `Subgroup` and `Device` scope: nanoseconds of the host
/// monotonic clock since the first shader read in this process. One origin for every thread
/// keeps reads comparable across subgroups and never decreasing. The count starts at `2^32` so
/// both words of the `uvec2` form carry data from the first read.
pub extern "C" fn vrooom_read_clock() -> u64 {
    static ORIGIN: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let elapsed = ORIGIN.get_or_init(std::time::Instant::now).elapsed();
    (1u64 << 32).wrapping_add(elapsed.as_nanos() as u64)
}

pub const RUNTIME_SYMBOLS: &[(&str, *const u8)] = &[
    ("vrooom_read_clock", vrooom_read_clock as *const u8),
    ("vrooom_sin_f32", vrooom_sin_f32 as *const u8),
    ("vrooom_cos_f32", vrooom_cos_f32 as *const u8),
    ("vrooom_tan_f32", vrooom_tan_f32 as *const u8),
    ("vrooom_asin_f32", vrooom_asin_f32 as *const u8),
    ("vrooom_acos_f32", vrooom_acos_f32 as *const u8),
    ("vrooom_atan_f32", vrooom_atan_f32 as *const u8),
    ("vrooom_atan2_f32", vrooom_atan2_f32 as *const u8),
    ("vrooom_exp_f32", vrooom_exp_f32 as *const u8),
    ("vrooom_exp2_f32", vrooom_exp2_f32 as *const u8),
    ("vrooom_log_f32", vrooom_log_f32 as *const u8),
    ("vrooom_log2_f32", vrooom_log2_f32 as *const u8),
    ("vrooom_pow_f32", vrooom_pow_f32 as *const u8),
    ("vrooom_sinh_f32", vrooom_sinh_f32 as *const u8),
    ("vrooom_cosh_f32", vrooom_cosh_f32 as *const u8),
    ("vrooom_tanh_f32", vrooom_tanh_f32 as *const u8),
    ("vrooom_asinh_f32", vrooom_asinh_f32 as *const u8),
    ("vrooom_acosh_f32", vrooom_acosh_f32 as *const u8),
    ("vrooom_atanh_f32", vrooom_atanh_f32 as *const u8),
    ("vrooom_round_f32", vrooom_round_f32 as *const u8),
    ("vrooom_round_even_f32", vrooom_round_even_f32 as *const u8),
    ("vrooom_frexp_sig_f32", vrooom_frexp_sig_f32 as *const u8),
    ("vrooom_frexp_exp_f32", vrooom_frexp_exp_f32 as *const u8),
    ("vrooom_ldexp_f32", vrooom_ldexp_f32 as *const u8),
    (
        "vrooom_sample_2d_quad",
        crate::texture::vrooom_sample_2d_quad as *const u8,
    ),
    (
        "vrooom_image_fetch_quad",
        crate::texture::vrooom_image_fetch_quad as *const u8,
    ),
    (
        "vrooom_image_write_quad",
        crate::texture::vrooom_image_write_quad as *const u8,
    ),
    (
        "vrooom_image_query_size",
        crate::texture::vrooom_image_query_size as *const u8,
    ),
    (
        "vrooom_image_query_samples",
        crate::texture::vrooom_image_query_samples as *const u8,
    ),
    (
        "vrooom_image_gather_quad",
        crate::texture::vrooom_image_gather_quad as *const u8,
    ),
    (
        "vrooom_image_query_lod_quad",
        crate::texture::vrooom_image_query_lod_quad as *const u8,
    ),
    (
        "vrooom_sample_2d_quad_nu",
        crate::texture::vrooom_sample_2d_quad_nu as *const u8,
    ),
    (
        "vrooom_sample_2d_quad_uniform_dyn",
        crate::texture::vrooom_sample_2d_quad_uniform_dyn as *const u8,
    ),
    (
        "vrooom_sample_2d_quad_fast_ptr",
        crate::texture::vrooom_sample_2d_quad_fast_ptr as *const u8,
    ),
    (
        "vrooom_sample_wave_dynamic",
        crate::texture::vrooom_sample_wave_dynamic as *const u8,
    ),
    (
        "vrooom_image_gather_quad_nu",
        crate::texture::vrooom_image_gather_quad_nu as *const u8,
    ),
    (
        "vrooom_image_query_lod_quad_nu",
        crate::texture::vrooom_image_query_lod_quad_nu as *const u8,
    ),
    (
        "vrooom_image_fetch_quad_nu",
        crate::texture::vrooom_image_fetch_quad_nu as *const u8,
    ),
    (
        "vrooom_image_write_quad_nu",
        crate::texture::vrooom_image_write_quad_nu as *const u8,
    ),
    (
        "vrooom_atomic_u32",
        crate::texture::vrooom_atomic_u32 as *const u8,
    ),
    (
        "vrooom_atomic_u64",
        crate::texture::vrooom_atomic_u64 as *const u8,
    ),
    (
        "vrooom_image_texel_ptr",
        crate::texture::vrooom_image_texel_ptr as *const u8,
    ),
    (
        "vrooom_f16_to_f32",
        crate::texture::vrooom_f16_to_f32 as *const u8,
    ),
    (
        "vrooom_f32_to_f16",
        crate::texture::vrooom_f32_to_f16 as *const u8,
    ),
    (
        "vrooom_f32_to_f16_rtz",
        crate::texture::vrooom_f32_to_f16_rtz as *const u8,
    ),
    ("vrooom_gs_emit_vertex", vrooom_gs_emit_vertex as *const u8),
    (
        "vrooom_gs_end_primitive",
        vrooom_gs_end_primitive as *const u8,
    ),
    ("vrooom_idot_accsat_64", vrooom_idot_accsat_64 as *const u8),
    (
        "vrooom_eval_wave_persp_varyings",
        vrooom_rast::eval_wave_persp_varyings as *const u8,
    ),
    (
        "vrooom_ray_query_zero_quad",
        crate::rt::vrooom_ray_query_zero_quad as *const u8,
    ),
    (
        "vrooom_ray_query_init_quad",
        crate::rt::vrooom_ray_query_init_quad as *const u8,
    ),
    (
        "vrooom_copy_memory_sized",
        vrooom_copy_memory_sized as *const u8,
    ),
    #[cfg(feature = "hardened")]
    (
        "vrooom_hardened_check_bda",
        vrooom_hardened_check_bda as *const u8,
    ),
    #[cfg(feature = "hardened")]
    (
        "vrooom_hardened_check_as",
        vrooom_hardened_check_as as *const u8,
    ),
    #[cfg(feature = "hardened")]
    (
        "vrooom_hardened_load_db_buf",
        vrooom_hardened_load_db_buf as *const u8,
    ),
    #[cfg(feature = "hardened")]
    (
        "vrooom_hardened_load_db_as",
        vrooom_hardened_load_db_as as *const u8,
    ),
    (
        "vrooom_sample_2d_quad_db",
        vrooom_sample_2d_quad_db as *const u8,
    ),
    (
        "vrooom_sample_2d_quad_nu_db",
        vrooom_sample_2d_quad_nu_db as *const u8,
    ),
    ("vrooom_sample_wave_db", vrooom_sample_wave_db as *const u8),
    (
        "vrooom_image_gather_quad_db",
        vrooom_image_gather_quad_db as *const u8,
    ),
    (
        "vrooom_image_gather_quad_nu_db",
        vrooom_image_gather_quad_nu_db as *const u8,
    ),
    (
        "vrooom_image_query_lod_quad_db",
        vrooom_image_query_lod_quad_db as *const u8,
    ),
    (
        "vrooom_image_query_lod_quad_nu_db",
        vrooom_image_query_lod_quad_nu_db as *const u8,
    ),
    (
        "vrooom_image_query_size_db",
        vrooom_image_query_size_db as *const u8,
    ),
    (
        "vrooom_image_query_samples_db",
        vrooom_image_query_samples_db as *const u8,
    ),
    (
        "vrooom_image_fetch_quad_db",
        vrooom_image_fetch_quad_db as *const u8,
    ),
    (
        "vrooom_image_fetch_quad_nu_db",
        vrooom_image_fetch_quad_nu_db as *const u8,
    ),
    (
        "vrooom_image_write_quad_db",
        vrooom_image_write_quad_db as *const u8,
    ),
    (
        "vrooom_image_write_quad_nu_db",
        vrooom_image_write_quad_nu_db as *const u8,
    ),
    (
        "vrooom_image_texel_ptr_db",
        vrooom_image_texel_ptr_db as *const u8,
    ),
    (
        "vrooom_ray_query_proceed_quad",
        crate::rt::vrooom_ray_query_proceed_quad as *const u8,
    ),
    (
        "vrooom_ray_query_terminate_quad",
        crate::rt::vrooom_ray_query_terminate_quad as *const u8,
    ),
    (
        "vrooom_ray_query_confirm_quad",
        crate::rt::vrooom_ray_query_confirm_quad as *const u8,
    ),
    (
        "vrooom_ray_query_generate_quad",
        crate::rt::vrooom_ray_query_generate_quad as *const u8,
    ),
    (
        "vrooom_ray_query_get_quad",
        crate::rt::vrooom_ray_query_get_quad as *const u8,
    ),
];

// ============================================================================
// Hardened Mode (`--features hardened`): Live Device Memory & AS Registries
// ============================================================================
//
// When compiled without `--features hardened`, all functions collapse to zero-cost
// no-ops (or `true` for range checks) for trusted local games/CTS/benchmarks.
// When compiled with `--features hardened`, BDA commands, PhysicalStorageBuffer
// loads/stores/atomics, and BVH/RayQuery traversals validate every raw pointer
// against the live device allocations owned by this process.

#[cfg(not(feature = "hardened"))]
mod hardened_reg {
    #[inline(always)]
    pub fn register_device_memory_range(_base: u64, _len: u64) {}
    #[inline(always)]
    pub fn unregister_device_memory_range(_base: u64, _len: u64) {}
    #[inline(always)]
    pub fn validate_device_addr_range(_addr: u64, _size: u64) -> bool {
        true
    }
    #[inline(always)]
    pub fn register_as_range(_ptr: u64, _size: u64) {}
    #[inline(always)]
    pub fn unregister_as_range(_ptr: u64) {}
    #[inline(always)]
    pub fn unregister_as_ranges_in(_base: u64, _len: u64) {}
    #[inline(always)]
    pub fn validate_as_ptr(_ptr: u64) -> Option<u64> {
        Some(u64::MAX)
    }
}

#[cfg(feature = "hardened")]
mod hardened_reg {
    use std::collections::HashMap;
    use std::sync::{OnceLock, RwLock};

    static MEM_RANGES: OnceLock<RwLock<Vec<(u64, u64)>>> = OnceLock::new();
    static AS_RANGES: OnceLock<RwLock<HashMap<u64, u64>>> = OnceLock::new();

    #[inline]
    fn mem_ranges() -> &'static RwLock<Vec<(u64, u64)>> {
        MEM_RANGES.get_or_init(|| RwLock::new(Vec::new()))
    }

    #[inline]
    fn as_ranges() -> &'static RwLock<HashMap<u64, u64>> {
        AS_RANGES.get_or_init(|| RwLock::new(HashMap::new()))
    }

    pub fn register_device_memory_range(base: u64, len: u64) {
        if base == 0 || len == 0 {
            return;
        }
        let end = base.saturating_add(len);
        if let Ok(mut g) = mem_ranges().write() {
            let pos = g.partition_point(|&(b, _)| b < base);
            g.insert(pos, (base, end));
        }
    }

    pub fn unregister_device_memory_range(base: u64, len: u64) {
        if base == 0 || len == 0 {
            return;
        }
        let end = base.saturating_add(len);
        if let Ok(mut g) = mem_ranges().write() {
            if let Some(pos) = g.iter().position(|&(b, e)| b == base && e == end) {
                g.remove(pos);
            }
        }
        // Also prune any AS entries whose backing buffer resided in this freed memory range.
        if let Ok(mut g) = as_ranges().write() {
            g.retain(|&ptr, _| ptr < base || ptr >= end);
        }
    }

    #[inline]
    pub fn validate_device_addr_range(addr: u64, size: u64) -> bool {
        if addr == 0 {
            return false;
        }
        let Some(end) = addr.checked_add(size) else {
            return false;
        };
        let Ok(g) = mem_ranges().read() else {
            return false;
        };
        // Find the last interval with start <= addr; scan backwards slightly if overlapping.
        let idx = g.partition_point(|&(b, _)| b <= addr);
        for &(b, e) in g[..idx].iter().rev() {
            if addr >= b && end <= e {
                return true;
            }
            if b < addr.saturating_sub(1 << 34) {
                break;
            }
        }
        false
    }

    pub fn register_as_range(ptr: u64, size: u64) {
        if ptr == 0 || size == 0 {
            return;
        }
        if let Ok(mut g) = as_ranges().write() {
            g.insert(ptr, size);
        }
    }

    pub fn unregister_as_range(ptr: u64) {
        if ptr == 0 {
            return;
        }
        if let Ok(mut g) = as_ranges().write() {
            g.remove(&ptr);
        }
    }

    pub fn unregister_as_ranges_in(base: u64, len: u64) {
        if base == 0 || len == 0 {
            return;
        }
        let end = base.saturating_add(len);
        if let Ok(mut g) = as_ranges().write() {
            g.retain(|&ptr, _| ptr < base || ptr >= end);
        }
    }

    #[inline]
    pub fn validate_as_ptr(ptr: u64) -> Option<u64> {
        if ptr == 0 {
            return None;
        }
        as_ranges().read().ok()?.get(&ptr).copied()
    }
}

pub use hardened_reg::{
    register_as_range, register_device_memory_range, unregister_as_range, unregister_as_ranges_in,
    unregister_device_memory_range, validate_as_ptr, validate_device_addr_range,
};

/// Bytes one unit of `hardened` loop fuel pays for in [`vrooom_copy_memory_sized`]: one cache
/// line, about what one iteration of a copy loop moves.
#[cfg(feature = "hardened")]
pub(crate) const COPY_BYTES_PER_FUEL: u64 = 64;

/// `(copied, zeroed)` byte counts of [`vrooom_copy_memory_sized`], both starting at the target.
/// `dst` and `src` are `[address, lo, hi]`.
fn plan_sized_copy(dst: [u64; 3], src: [u64; 3], len: u64, budget: u64) -> (usize, usize) {
    let in_bounds = |[addr, lo, hi]: [u64; 3], n: u64| {
        if n == 0 || addr == 0 || addr < lo {
            return 0;
        }
        #[cfg(feature = "hardened")]
        if hi == u64::MAX && !validate_device_addr_range(addr, n) {
            return 0;
        }
        n.min(hi.saturating_sub(addr))
    };
    // `ptr::copy` and `write_bytes` are undefined past `isize::MAX` bytes. Only a target without
    // bounds can get there, and no allocation is that large, so nothing is written.
    let Ok(dst_len) = isize::try_from(in_bounds(dst, len)) else {
        return (0, 0);
    };
    let dst_len = (dst_len as u64).min(budget);
    let src_len = in_bounds(src, dst_len);
    (src_len as usize, (dst_len - src_len) as usize)
}

/// `OpCopyMemorySized` for one invocation; returns the number of target bytes written. Each
/// pointer may touch `[lo, hi)`, where a device address has no bounds and passes `0..u64::MAX`.
/// As with a robust load and store of the same range, bytes past the target bounds are discarded
/// and bytes past the source bounds read as zero. Under `hardened`, a device address range outside
/// the live allocations is out of bounds as a whole; the source range is only as long as what the
/// target can take. At most `budget` bytes are written.
pub extern "C" fn vrooom_copy_memory_sized(
    dst: u64,
    dst_lo: u64,
    dst_hi: u64,
    src: u64,
    src_lo: u64,
    src_hi: u64,
    len: u64,
    budget: u64,
) -> u64 {
    let (copied, zeroed) =
        plan_sized_copy([dst, dst_lo, dst_hi], [src, src_lo, src_hi], len, budget);
    if copied != 0 {
        // `copy`, not `copy_nonoverlapping`: SPIR-V does not forbid overlapping ranges.
        unsafe { core::ptr::copy(src as *const u8, dst as *mut u8, copied) };
    }
    if zeroed != 0 {
        unsafe { core::ptr::write_bytes((dst as *mut u8).add(copied), 0, zeroed) };
    }
    (copied + zeroed) as u64
}

#[cfg(feature = "hardened")]
pub extern "C" fn vrooom_hardened_check_bda(addr: u64, size: u64) -> u64 {
    if validate_device_addr_range(addr, size) {
        addr
    } else {
        0
    }
}

#[cfg(feature = "hardened")]
pub extern "C" fn vrooom_hardened_check_as(addr: u64) -> u64 {
    if validate_as_ptr(addr).is_some() {
        addr
    } else {
        0
    }
}

/// Race-free atomic 64-bit load from app-writable `VK_EXT_descriptor_buffer` memory
/// (immune to concurrent host-thread writes / TSan).
#[cfg(feature = "hardened")]
#[inline]
unsafe fn atomic_load_u64_db(ptr: *const u8) -> u64 {
    use core::sync::atomic::{AtomicU64, AtomicU8, Ordering};
    if (ptr as usize).is_multiple_of(8) {
        (*(ptr as *const AtomicU64)).load(Ordering::Relaxed)
    } else {
        let mut bytes = [0u8; 8];
        let b = ptr as *const AtomicU8;
        for (i, dst) in bytes.iter_mut().enumerate() {
            *dst = (*b.add(i)).load(Ordering::Relaxed);
        }
        u64::from_ne_bytes(bytes)
    }
}

/// Hardened race-free + TOCTOU-safe loader for an app-writable 16 B `VK_EXT_descriptor_buffer`
/// buffer descriptor `(raw_ptr, raw_size)`. Atomically snapshots both words, validates
/// `[raw_ptr, raw_ptr + clamped)` against registered device memory, writes `raw_ptr` (or `0`)
/// to `*out_ptr`, and returns the validated clamped byte size (or `0`).
#[cfg(feature = "hardened")]
pub unsafe extern "C" fn vrooom_hardened_load_db_buf(
    elem_addr: *const u8,
    out_ptr: *mut u64,
) -> u64 {
    if elem_addr.is_null() {
        if !out_ptr.is_null() {
            *out_ptr = 0;
        }
        return 0;
    }
    let raw_ptr =
        atomic_load_u64_db(elem_addr.add(core::mem::offset_of!(DescriptorBufferBinding, ptr)));
    let raw_size =
        atomic_load_u64_db(elem_addr.add(core::mem::offset_of!(DescriptorBufferBinding, size)));
    let clamped = raw_size.min(u32::MAX as u64);
    if raw_ptr != 0 && clamped != 0 && validate_device_addr_range(raw_ptr, clamped) {
        if !out_ptr.is_null() {
            *out_ptr = raw_ptr;
        }
        clamped
    } else {
        if !out_ptr.is_null() {
            *out_ptr = 0;
        }
        0
    }
}

/// Hardened race-free + TOCTOU-safe loader for an app-writable 8 B `VK_EXT_descriptor_buffer`
/// acceleration structure descriptor. Returns the validated AS VA, or `0` if invalid.
#[cfg(feature = "hardened")]
pub unsafe extern "C" fn vrooom_hardened_load_db_as(elem_addr: *const u8) -> u64 {
    if elem_addr.is_null() {
        return 0;
    }
    let raw_as = atomic_load_u64_db(elem_addr);
    if raw_as != 0 && validate_as_ptr(raw_as).is_some() {
        raw_as
    } else {
        0
    }
}

// ============================================================================
// `VK_EXT_descriptor_buffer` Runtime Shims (TOCTOU-Safe Stack-Copy under `hardened`)
// ============================================================================

#[cfg(feature = "hardened")]
#[inline]
unsafe fn sanitize_db_img_slot(raw: *const DescriptorImageBinding) -> DescriptorImageBinding {
    crate::texture::sanitize_db_image_copy(raw, validate_device_addr_range).unwrap_or_default()
}

/// Deduplicated hardened stack-copy of 4 image descriptors so identical raw pointers across
/// lanes share one sanitized stack slot (preserving `waterfall_quad_nu_ptr` pointer-equality
/// fast paths).
#[cfg(feature = "hardened")]
#[inline]
unsafe fn sanitize_db_img_quad(
    ips: [*const DescriptorImageBinding; 4],
    m4: [i32; 4],
    storage: &mut [DescriptorImageBinding; 4],
) -> [*const DescriptorImageBinding; 4] {
    let mut slot_idx = [0usize; 4];
    for l in 0..4usize {
        if m4[l] == 0 {
            slot_idx[l] = l;
            continue;
        }
        if let Some(p) = (0..l).find(|&prev| m4[prev] != 0 && ips[prev] == ips[l]) {
            slot_idx[l] = p;
        } else {
            storage[l] = sanitize_db_img_slot(ips[l]);
            slot_idx[l] = l;
        }
    }
    let base = storage.as_ptr();
    [
        base.add(slot_idx[0]),
        base.add(slot_idx[1]),
        base.add(slot_idx[2]),
        base.add(slot_idx[3]),
    ]
}

/// Deduplicated hardened stack-copy of 4 sampler descriptors.
#[cfg(feature = "hardened")]
#[inline]
unsafe fn sanitize_db_samp_quad(
    sps: [*const DescriptorSamplerBinding; 4],
    m4: [i32; 4],
    storage: &mut [DescriptorSamplerBinding; 4],
) -> [*const DescriptorSamplerBinding; 4] {
    let mut slot_idx = [0usize; 4];
    for l in 0..4usize {
        if m4[l] == 0 {
            slot_idx[l] = l;
            continue;
        }
        if let Some(p) = (0..l).find(|&prev| m4[prev] != 0 && sps[prev] == sps[l]) {
            slot_idx[l] = p;
        } else {
            storage[l] = crate::texture::sanitize_db_sampler_copy(sps[l]);
            slot_idx[l] = l;
        }
    }
    let base = storage.as_ptr();
    [
        base.add(slot_idx[0]),
        base.add(slot_idx[1]),
        base.add(slot_idx[2]),
        base.add(slot_idx[3]),
    ]
}

pub unsafe extern "C" fn vrooom_sample_2d_quad_db(
    img: *const DescriptorImageBinding,
    samp: *const DescriptorSamplerBinding,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    #[cfg(feature = "hardened")]
    {
        let img_c = sanitize_db_img_slot(img);
        let samp_c = crate::texture::sanitize_db_sampler_copy(samp);
        crate::texture::vrooom_sample_2d_quad_fast_ptr(
            &img_c, &samp_c, u4, v4, extra4, flags, out_rgba4,
        );
    }
    #[cfg(not(feature = "hardened"))]
    {
        crate::texture::vrooom_sample_2d_quad_fast_ptr(img, samp, u4, v4, extra4, flags, out_rgba4);
    }
}

pub unsafe extern "C" fn vrooom_sample_2d_quad_nu_db(
    img_ptrs4: *const *const DescriptorImageBinding,
    samp_ptrs4: *const *const DescriptorSamplerBinding,
    mask4: *const i32,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    #[cfg(feature = "hardened")]
    {
        if img_ptrs4.is_null() || samp_ptrs4.is_null() || mask4.is_null() {
            if !out_rgba4.is_null() {
                core::ptr::write_bytes(out_rgba4, 0, 16);
            }
            return;
        }
        let ips = *(img_ptrs4 as *const [*const DescriptorImageBinding; 4]);
        let sps = *(samp_ptrs4 as *const [*const DescriptorSamplerBinding; 4]);
        let m4 = *(mask4 as *const [i32; 4]);
        let mut imgs = [DescriptorImageBinding::default(); 4];
        let mut samps = [DescriptorSamplerBinding::default(); 4];
        let ip_arr = sanitize_db_img_quad(ips, m4, &mut imgs);
        let sp_arr = sanitize_db_samp_quad(sps, m4, &mut samps);
        crate::texture::vrooom_sample_2d_quad_nu_ptr(
            ip_arr.as_ptr(),
            sp_arr.as_ptr(),
            mask4,
            u4,
            v4,
            extra4,
            flags,
            out_rgba4,
        );
    }
    #[cfg(not(feature = "hardened"))]
    {
        crate::texture::vrooom_sample_2d_quad_nu_ptr(
            img_ptrs4, samp_ptrs4, mask4, u4, v4, extra4, flags, out_rgba4,
        );
    }
}

pub unsafe extern "C" fn vrooom_sample_wave_db(req: *mut TexWaveRequest) {
    #[cfg(feature = "hardened")]
    {
        if req.is_null() {
            return;
        }
        let orig_img = (*req).img;
        let orig_samp = (*req).samp;
        let img_c = sanitize_db_img_slot(orig_img);
        let samp_c = crate::texture::sanitize_db_sampler_copy(orig_samp);
        (*req).img = &img_c;
        (*req).samp = &samp_c;
        crate::texture::vrooom_sample_wave_dynamic(req);
        (*req).img = orig_img;
        (*req).samp = orig_samp;
    }
    #[cfg(not(feature = "hardened"))]
    {
        crate::texture::vrooom_sample_wave_dynamic(req);
    }
}

pub unsafe extern "C" fn vrooom_image_gather_quad_db(
    img: *const DescriptorImageBinding,
    samp: *const DescriptorSamplerBinding,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    #[cfg(feature = "hardened")]
    {
        let img_c = sanitize_db_img_slot(img);
        let samp_c = crate::texture::sanitize_db_sampler_copy(samp);
        crate::texture::vrooom_image_gather_quad_ptr(
            &img_c, &samp_c, u4, v4, extra4, flags, out_rgba4,
        );
    }
    #[cfg(not(feature = "hardened"))]
    {
        crate::texture::vrooom_image_gather_quad_ptr(img, samp, u4, v4, extra4, flags, out_rgba4);
    }
}

pub unsafe extern "C" fn vrooom_image_gather_quad_nu_db(
    img_ptrs4: *const *const DescriptorImageBinding,
    samp_ptrs4: *const *const DescriptorSamplerBinding,
    mask4: *const i32,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    #[cfg(feature = "hardened")]
    {
        if img_ptrs4.is_null() || samp_ptrs4.is_null() || mask4.is_null() {
            if !out_rgba4.is_null() {
                core::ptr::write_bytes(out_rgba4, 0, 16);
            }
            return;
        }
        let ips = *(img_ptrs4 as *const [*const DescriptorImageBinding; 4]);
        let sps = *(samp_ptrs4 as *const [*const DescriptorSamplerBinding; 4]);
        let m4 = *(mask4 as *const [i32; 4]);
        let mut imgs = [DescriptorImageBinding::default(); 4];
        let mut samps = [DescriptorSamplerBinding::default(); 4];
        let ip_arr = sanitize_db_img_quad(ips, m4, &mut imgs);
        let sp_arr = sanitize_db_samp_quad(sps, m4, &mut samps);
        crate::texture::vrooom_image_gather_quad_nu_ptr(
            ip_arr.as_ptr(),
            sp_arr.as_ptr(),
            mask4,
            u4,
            v4,
            extra4,
            flags,
            out_rgba4,
        );
    }
    #[cfg(not(feature = "hardened"))]
    {
        crate::texture::vrooom_image_gather_quad_nu_ptr(
            img_ptrs4, samp_ptrs4, mask4, u4, v4, extra4, flags, out_rgba4,
        );
    }
}

pub unsafe extern "C" fn vrooom_image_query_lod_quad_db(
    img: *const DescriptorImageBinding,
    samp: *const DescriptorSamplerBinding,
    u4: *const f32,
    v4: *const f32,
    out_xy4: *mut f32,
) {
    #[cfg(feature = "hardened")]
    {
        let img_c = sanitize_db_img_slot(img);
        let samp_c = crate::texture::sanitize_db_sampler_copy(samp);
        crate::texture::vrooom_image_query_lod_quad_ptr(&img_c, &samp_c, u4, v4, out_xy4);
    }
    #[cfg(not(feature = "hardened"))]
    {
        crate::texture::vrooom_image_query_lod_quad_ptr(img, samp, u4, v4, out_xy4);
    }
}

pub unsafe extern "C" fn vrooom_image_query_lod_quad_nu_db(
    img_ptrs4: *const *const DescriptorImageBinding,
    samp_ptrs4: *const *const DescriptorSamplerBinding,
    mask4: *const i32,
    u4: *const f32,
    v4: *const f32,
    out_xy4: *mut f32,
) {
    #[cfg(feature = "hardened")]
    {
        if img_ptrs4.is_null() || samp_ptrs4.is_null() || mask4.is_null() {
            if !out_xy4.is_null() {
                core::ptr::write_bytes(out_xy4, 0, 8);
            }
            return;
        }
        let ips = *(img_ptrs4 as *const [*const DescriptorImageBinding; 4]);
        let sps = *(samp_ptrs4 as *const [*const DescriptorSamplerBinding; 4]);
        let m4 = *(mask4 as *const [i32; 4]);
        let mut imgs = [DescriptorImageBinding::default(); 4];
        let mut samps = [DescriptorSamplerBinding::default(); 4];
        let ip_arr = sanitize_db_img_quad(ips, m4, &mut imgs);
        let sp_arr = sanitize_db_samp_quad(sps, m4, &mut samps);
        crate::texture::vrooom_image_query_lod_quad_nu_ptr(
            ip_arr.as_ptr(),
            sp_arr.as_ptr(),
            mask4,
            u4,
            v4,
            out_xy4,
        );
    }
    #[cfg(not(feature = "hardened"))]
    {
        crate::texture::vrooom_image_query_lod_quad_nu_ptr(
            img_ptrs4, samp_ptrs4, mask4, u4, v4, out_xy4,
        );
    }
}

pub unsafe extern "C" fn vrooom_image_query_size_db(
    img: *const DescriptorImageBinding,
    lod: i32,
    out_whdl: *mut i32,
) {
    #[cfg(feature = "hardened")]
    {
        let img_c = sanitize_db_img_slot(img);
        crate::texture::vrooom_image_query_size_ptr(&img_c, lod, out_whdl);
    }
    #[cfg(not(feature = "hardened"))]
    {
        crate::texture::vrooom_image_query_size_ptr(img, lod, out_whdl);
    }
}

pub unsafe extern "C" fn vrooom_image_query_samples_db(img: *const DescriptorImageBinding) -> i32 {
    #[cfg(feature = "hardened")]
    {
        let img_c = sanitize_db_img_slot(img);
        crate::texture::vrooom_image_query_samples_ptr(&img_c)
    }
    #[cfg(not(feature = "hardened"))]
    {
        crate::texture::vrooom_image_query_samples_ptr(img)
    }
}

pub unsafe extern "C" fn vrooom_image_fetch_quad_db(
    img: *const DescriptorImageBinding,
    x4: *const i32,
    y4: *const i32,
    lod_or_layer4: *const i32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    #[cfg(feature = "hardened")]
    {
        let img_c = sanitize_db_img_slot(img);
        crate::texture::vrooom_image_fetch_quad_ptr(
            &img_c,
            x4,
            y4,
            lod_or_layer4,
            flags,
            out_rgba4,
        );
    }
    #[cfg(not(feature = "hardened"))]
    {
        crate::texture::vrooom_image_fetch_quad_ptr(img, x4, y4, lod_or_layer4, flags, out_rgba4);
    }
}

pub unsafe extern "C" fn vrooom_image_fetch_quad_nu_db(
    img_ptrs4: *const *const DescriptorImageBinding,
    mask4: *const i32,
    x4: *const i32,
    y4: *const i32,
    lod_or_layer4: *const i32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    #[cfg(feature = "hardened")]
    {
        if img_ptrs4.is_null() || mask4.is_null() {
            if !out_rgba4.is_null() {
                core::ptr::write_bytes(out_rgba4, 0, 16);
            }
            return;
        }
        let ips = *(img_ptrs4 as *const [*const DescriptorImageBinding; 4]);
        let m4 = *(mask4 as *const [i32; 4]);
        let mut imgs = [DescriptorImageBinding::default(); 4];
        let ip_arr = sanitize_db_img_quad(ips, m4, &mut imgs);
        crate::texture::vrooom_image_fetch_quad_nu_ptr(
            ip_arr.as_ptr(),
            mask4,
            x4,
            y4,
            lod_or_layer4,
            flags,
            out_rgba4,
        );
    }
    #[cfg(not(feature = "hardened"))]
    {
        crate::texture::vrooom_image_fetch_quad_nu_ptr(
            img_ptrs4,
            mask4,
            x4,
            y4,
            lod_or_layer4,
            flags,
            out_rgba4,
        );
    }
}

pub unsafe extern "C" fn vrooom_image_write_quad_db(
    img: *const DescriptorImageBinding,
    x4: *const i32,
    y4: *const i32,
    mask4: *const i32,
    rgba4: *const f32,
    layer_or_z4: *const i32,
    sample4: *const i32,
) {
    #[cfg(feature = "hardened")]
    {
        let img_c = sanitize_db_img_slot(img);
        crate::texture::vrooom_image_write_quad_ptr(
            &img_c,
            x4,
            y4,
            mask4,
            rgba4,
            layer_or_z4,
            sample4,
        );
    }
    #[cfg(not(feature = "hardened"))]
    {
        crate::texture::vrooom_image_write_quad_ptr(
            img,
            x4,
            y4,
            mask4,
            rgba4,
            layer_or_z4,
            sample4,
        );
    }
}

pub unsafe extern "C" fn vrooom_image_write_quad_nu_db(
    img_ptrs4: *const *const DescriptorImageBinding,
    x4: *const i32,
    y4: *const i32,
    mask4: *const i32,
    rgba4: *const f32,
    layer_or_z4: *const i32,
    sample4: *const i32,
) {
    #[cfg(feature = "hardened")]
    {
        if img_ptrs4.is_null() || mask4.is_null() {
            return;
        }
        let ips = *(img_ptrs4 as *const [*const DescriptorImageBinding; 4]);
        let m4 = *(mask4 as *const [i32; 4]);
        let mut imgs = [DescriptorImageBinding::default(); 4];
        let ip_arr = sanitize_db_img_quad(ips, m4, &mut imgs);
        crate::texture::vrooom_image_write_quad_nu_ptr(
            ip_arr.as_ptr(),
            x4,
            y4,
            mask4,
            rgba4,
            layer_or_z4,
            sample4,
        );
    }
    #[cfg(not(feature = "hardened"))]
    {
        crate::texture::vrooom_image_write_quad_nu_ptr(
            img_ptrs4,
            x4,
            y4,
            mask4,
            rgba4,
            layer_or_z4,
            sample4,
        );
    }
}

pub unsafe extern "C" fn vrooom_image_texel_ptr_db(
    img: *const DescriptorImageBinding,
    x: i32,
    y: i32,
    z_or_layer: i32,
    sample: i32,
    flags: u32,
) -> *mut u8 {
    #[cfg(feature = "hardened")]
    {
        let img_c = sanitize_db_img_slot(img);
        crate::texture::vrooom_image_texel_ptr_raw(&img_c, x, y, z_or_layer, sample, flags)
    }
    #[cfg(not(feature = "hardened"))]
    {
        crate::texture::vrooom_image_texel_ptr_raw(img, x, y, z_or_layer, sample, flags)
    }
}

#[cfg(all(test, feature = "hardened"))]
mod hardened_tests {
    use super::*;

    #[test]
    fn bda_and_as_registries_enforce_exact_bounds() {
        let base = 0x7000_1000_0000u64;
        let len = 4096u64;
        assert!(!validate_device_addr_range(base, 16));
        register_device_memory_range(base, len);
        assert!(validate_device_addr_range(base, 4096));
        assert!(validate_device_addr_range(base + 4088, 8));
        assert!(!validate_device_addr_range(base + 4092, 8));
        assert!(!validate_device_addr_range(base - 8, 16));
        assert!(!validate_device_addr_range(u64::MAX - 4, 8));
        assert_eq!(vrooom_hardened_check_bda(base + 64, 8), base + 64);
        assert_eq!(vrooom_hardened_check_bda(base + 4096, 8), 0);
        unregister_device_memory_range(base, len);
        assert!(!validate_device_addr_range(base, 16));

        let as_va = 0x7000_2000_0000u64;
        assert_eq!(validate_as_ptr(as_va), None);
        register_as_range(as_va, 1024);
        assert_eq!(validate_as_ptr(as_va), Some(1024));
        assert_eq!(vrooom_hardened_check_as(as_va), as_va);
        assert_eq!(vrooom_hardened_check_as(as_va + 64), 0);
        unregister_as_range(as_va);
        assert_eq!(validate_as_ptr(as_va), None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const UNBOUNDED: u64 = u64::MAX;

    #[test]
    fn sized_copy_plan() {
        let plan = |dst, src, len| plan_sized_copy(dst, src, len, u64::MAX);
        let bounded = |room: u64| [0x1000, 0x1000, 0x1000 + room];
        // (target room, source room, length) to (copied, zeroed).
        for (dst, src, len, expected) in [
            (64, 64, 16, (16, 0)),
            (10, 64, 16, (10, 0)),
            (64, 6, 16, (6, 10)),
            (10, 6, 16, (6, 4)),
            // Nothing to zero once the source covers the target, however long the copy is.
            (16, 16, u64::MAX, (16, 0)),
            (0, 64, 16, (0, 0)),
            (64, 0, 16, (0, 16)),
            (64, 64, 0, (0, 0)),
        ] {
            let got = plan(bounded(dst), bounded(src), len);
            assert_eq!(got, expected, "{dst} <- {src}, {len} bytes");
        }
        // Null, and below the lower bound.
        assert_eq!(plan([0, 0, 0], bounded(64), 16), (0, 0));
        assert_eq!(plan([0xfff, 0x1000, 0x2000], bounded(64), 16), (0, 0));
        assert_eq!(plan(bounded(64), [0xfff, 0x1000, 0x2000], 16), (0, 16));
        // The budget cuts the copy short; it does not zero the rest.
        assert_eq!(plan_sized_copy(bounded(64), bounded(64), 32, 20), (20, 0));
        assert_eq!(plan_sized_copy(bounded(64), bounded(8), 32, 20), (8, 12));
        assert_eq!(plan_sized_copy(bounded(64), bounded(64), 32, 0), (0, 0));
    }

    #[test]
    fn sized_copy_plan_never_exceeds_isize_max() {
        let past = isize::MAX as u64 + 1;
        for len in [past, u64::MAX - 0x1000, u64::MAX] {
            let target = [0x1000, 0, UNBOUNDED];
            assert_eq!(plan_sized_copy(target, target, len, u64::MAX), (0, 0));
        }
        // Bounds of that size are not real either, but must not be trusted.
        let huge = [0x1000, 0x1000, u64::MAX - 1];
        assert_eq!(plan_sized_copy(huge, huge, u64::MAX, u64::MAX), (0, 0));
    }

    #[cfg(feature = "hardened")]
    #[test]
    fn sized_copy_plan_validates_the_clamped_source_range() {
        let block = [0u8; 64];
        let base = block.as_ptr() as u64;
        register_device_memory_range(base, 64);
        let src = [base, 0, UNBOUNDED];
        let dst = |room: u64| [0x1000, 0x1000, 0x1000 + room];
        assert_eq!(plan_sized_copy(dst(64), src, 4096, u64::MAX), (64, 0));
        assert_eq!(plan_sized_copy(dst(65), src, 4096, u64::MAX), (0, 65));
        // A device address target has nothing to clamp to: all of it or nothing.
        assert_eq!(plan_sized_copy(src, src, 64, u64::MAX), (64, 0));
        assert_eq!(plan_sized_copy(src, src, 65, u64::MAX), (0, 0));
        unregister_device_memory_range(base, 64);
    }
}
