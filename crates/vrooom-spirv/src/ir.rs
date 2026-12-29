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

//! Structured SPIR-V Module IR lifted from the zero-allocation binary decoder.
//!
//! Used at pipeline creation time (`vkCreateComputePipelines` / `vkCreateGraphicsPipelines`)
//! to feed VROOOM's Cranelift wide-wave SIMD JIT compiler.

use std::collections::{HashMap, HashSet};

use crate::{
    BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, GlslStd450Op, Op,
    SpirvDecodeError, SpirvHeader, SpirvModuleView, StorageClass,
};

mod untyped;

/// Native storage reserved per `OpTypeRayQueryKHR` value by the JIT.
pub const RAY_QUERY_KHR_STORAGE_BYTES: u64 = 3520;
/// Scalar-equivalents charged for one `OpTypeRayQueryKHR` value against the local budget.
pub const RAY_QUERY_KHR_STORAGE_SCALARS: u64 = 880;

#[derive(Clone, Debug)]
pub enum SpirvType {
    Void,
    Bool,
    Int {
        width: u32,
        signed: bool,
    },
    Float {
        width: u32,
    },
    Vector {
        elem_ty: u32,
        count: u32,
    },
    Matrix {
        col_ty: u32,
        col_count: u32,
    },
    Array {
        elem_ty: u32,
        len_const_id: u32,
        stride: u32,
    },
    RuntimeArray {
        elem_ty: u32,
        stride: u32,
    },
    Struct {
        member_tys: Vec<u32>,
        member_offsets: Vec<u32>,
        is_block: bool,
        is_buffer_block: bool,
    },
    /// `pointee_ty` is 0 for `OpTypeUntypedPointerKHR`.
    Pointer {
        storage_class: StorageClass,
        pointee_ty: u32,
    },
    Function {
        ret_ty: u32,
        param_tys: Vec<u32>,
    },
    Image {
        sampled_ty: u32,
        dim: u32,
        depth: u32,
        arrayed: u32,
        ms: u32,
        sampled: u32,
        format: u32,
    },
    Sampler,
    SampledImage {
        image_ty: u32,
    },
    AccelerationStructureKHR,
    RayQueryKHR,
}

#[derive(Clone, Debug)]
pub enum SpirvConst {
    Bool(bool),
    Scalar { ty_id: u32, bits: u64 },
    Composite { ty_id: u32, constituents: Vec<u32> },
    Null { ty_id: u32 },
    Undef { ty_id: u32 },
}

impl SpirvConst {
    pub fn ty_id(&self, bool_ty: Option<u32>) -> Option<u32> {
        match self {
            Self::Bool(_) => bool_ty,
            Self::Scalar { ty_id, .. }
            | Self::Composite { ty_id, .. }
            | Self::Null { ty_id }
            | Self::Undef { ty_id } => Some(*ty_id),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Decorations {
    pub builtin: Option<BuiltIn>,
    pub descriptor_set: Option<u32>,
    pub binding: Option<u32>,
    pub location: Option<u32>,
    pub component: Option<u32>,
    pub index: Option<u32>,
    pub array_stride: Option<u32>,
    pub spec_id: Option<u32>,
    pub fp_rounding_mode: Option<u32>,
    pub xfb_buffer: Option<u32>,
    pub xfb_stride: Option<u32>,
    pub offset: Option<u32>,
    pub stream: Option<u32>,
    pub block: bool,
    pub buffer_block: bool,
    pub aliased: bool,
    pub flat: bool,
    pub no_perspective: bool,
    pub centroid: bool,
    pub sample: bool,
    pub non_uniform: bool,
}

#[derive(Clone, Debug)]
pub struct SpirvVar {
    pub id: u32,
    pub ptr_ty: u32,
    pub pointee_ty: u32,
    pub storage_class: StorageClass,
    pub initializer: Option<u32>,
    pub decorations: Decorations,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GeomInputTopology {
    Points,
    Lines,
    LinesAdjacency,
    Triangles,
    TrianglesAdjacency,
}

impl GeomInputTopology {
    #[inline]
    pub const fn vertex_count(self) -> usize {
        match self {
            Self::Points => 1,
            Self::Lines => 2,
            Self::LinesAdjacency => 4,
            Self::Triangles => 3,
            Self::TrianglesAdjacency => 6,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GeomOutputTopology {
    Points,
    LineStrip,
    TriangleStrip,
}

#[derive(Clone, Debug)]
pub struct EntryPoint {
    pub model: ExecutionModel,
    pub func_id: u32,
    pub name: String,
    pub interface_vars: Vec<u32>,
    pub local_size: [u32; 3],
    pub geom_input: Option<GeomInputTopology>,
    pub geom_output: Option<GeomOutputTopology>,
    pub geom_max_vertices: u32,
    pub geom_invocations: u32,
    pub derivative_group_quads: bool,
    pub rounding_mode_rtz_16: bool,
    pub uses_xfb: bool,
    pub early_fragment_tests: bool,
}

#[derive(Copy, Clone)]
enum TypeMemoState<T> {
    Visiting,
    Cyclic,
    Exact(T),
    DepthTrunc(u32, T),
}

#[derive(Copy, Clone, Default)]
struct TypeTrunc {
    cyclic: bool,
    depth_trunc: bool,
}

impl TypeTrunc {
    #[inline]
    fn any(self) -> bool {
        self.cyclic || self.depth_trunc
    }
}

#[derive(Clone, Debug)]
pub struct SpirvInst {
    pub op: Op,
    pub result_type: Option<u32>,
    pub result_id: Option<u32>,
    pub operands: Vec<u32>,
}

impl SpirvInst {
    /// Return `(result_type, result_id)` when both are present on this instruction.
    #[inline]
    pub const fn result_pair(&self) -> Option<(u32, u32)> {
        match (self.result_type, self.result_id) {
            (Some(rt), Some(rid)) => Some((rt, rid)),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MergeInfo {
    Selection {
        merge_block: u32,
    },
    Loop {
        merge_block: u32,
        continue_block: u32,
    },
}

#[derive(Clone, Debug)]
pub enum BlockTerminator {
    Branch(u32),
    BranchConditional {
        cond_id: u32,
        true_block: u32,
        false_block: u32,
    },
    Switch {
        selector_id: u32,
        default_block: u32,
        targets: Vec<(u64, u32)>,
    },
    Return,
    ReturnValue(u32),
    Kill,
    Unreachable,
}

#[derive(Clone, Debug)]
pub struct SpirvBlock {
    pub label_id: u32,
    pub instructions: Vec<SpirvInst>,
    pub merge: Option<MergeInfo>,
    pub terminator: BlockTerminator,
}

#[derive(Clone, Debug)]
pub struct SpirvFunction {
    pub id: u32,
    pub ret_ty: u32,
    pub params: Vec<(u32, u32)>,
    pub local_vars: Vec<SpirvVar>,
    pub blocks: Vec<SpirvBlock>,
}

#[derive(Clone, Debug)]
pub struct SpirvModule {
    pub header: SpirvHeader,
    pub glsl_std_450_id: Option<u32>,
    pub non_semantic_ext_ids: HashSet<u32>,
    pub entry_points: Vec<EntryPoint>,
    pub types: HashMap<u32, SpirvType>,
    pub consts: HashMap<u32, SpirvConst>,
    pub global_vars: HashMap<u32, SpirvVar>,
    pub decorations: HashMap<u32, Decorations>,
    pub member_offsets: HashMap<(u32, u32), u32>,
    pub member_builtins: HashMap<(u32, u32), BuiltIn>,
    pub member_locations: HashMap<(u32, u32), u32>,
    pub member_components: HashMap<(u32, u32), u32>,
    pub member_flat: HashSet<(u32, u32)>,
    pub member_no_perspective: HashSet<(u32, u32)>,
    pub member_centroid: HashSet<(u32, u32)>,
    pub member_sample: HashSet<(u32, u32)>,
    pub member_matrix_strides: HashMap<(u32, u32), u32>,
    pub member_row_major: HashMap<(u32, u32), bool>,
    pub member_xfb_buffers: HashMap<(u32, u32), u32>,
    pub member_xfb_strides: HashMap<(u32, u32), u32>,
    pub member_streams: HashMap<(u32, u32), u32>,
    pub functions: HashMap<u32, SpirvFunction>,
    pub has_control_barrier: bool,
    pub uses_float_controls: bool,
    /// The module declares the `UntypedPointersKHR` capability.
    pub untyped_pointers: bool,
}

/// Convert IEEE-754 binary16 bits to `f32`.
fn f16_to_f32_bits(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h as u32) >> 10) & 0x1F;
    let mant = (h as u32) & 0x03FF;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal half-float
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x03FF) << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Convert `f64` directly to IEEE-754 binary16 bits (single round-to-nearest-even,
/// avoiding double rounding through `f32`).
fn f64_to_f16_bits(v: f64) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let mant = bits & 0x000F_FFFF_FFFF_FFFF;
    if exp == 0x7FF {
        return if mant != 0 {
            sign | 0x7E00 | ((mant >> 42) as u16)
        } else {
            sign | 0x7C00
        };
    }
    let unbiased = exp - 1023;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -25 {
        return sign;
    }
    if unbiased < -14 {
        // Subnormal binary16 (including exact midpoint 2^-25 -> 0 and > 2^-25 -> 0x0001).
        let shift = (-14 - unbiased) as u32;
        let full_mant = mant | (1u64 << 52);
        let total_shift = 42 + shift;
        let half = 1u64 << (total_shift - 1);
        let rem_mask = (1u64 << total_shift) - 1;
        let rem = full_mant & rem_mask;
        let mut hmant = full_mant >> total_shift;
        if rem > half || (rem == half && (hmant & 1) != 0) {
            hmant += 1;
        }
        return sign | (hmant as u16);
    }
    let hexp = (unbiased + 15) as u32;
    let rem_mask = (1u64 << 42) - 1;
    let half = 1u64 << 41;
    let rem = mant & rem_mask;
    let mut hmant = mant >> 42;
    if rem > half || (rem == half && (hmant & 1) != 0) {
        hmant += 1;
        if hmant == 0x0400 {
            if hexp + 1 >= 31 {
                return sign | 0x7C00;
            }
            return sign | (((hexp + 1) << 10) as u16);
        }
    }
    sign | ((hexp << 10) as u16) | (hmant as u16)
}

/// Convert `f32` to IEEE-754 binary16 bits (round-to-nearest-even).
#[cfg(test)]
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return if mant != 0 {
            sign | 0x7E00 | ((mant >> 13) as u16)
        } else {
            sign | 0x7C00
        };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -25 {
        return sign;
    }
    if unbiased < -14 {
        // Subnormal half-float with round-to-nearest-even.
        let shift = (-14 - unbiased) as u32;
        let full_mant = mant | 0x0080_0000;
        let total_shift = 13 + shift;
        let half = 1u32 << (total_shift - 1);
        let rem_mask = (1u32 << total_shift) - 1;
        let rem = full_mant & rem_mask;
        let mut hmant = full_mant >> total_shift;
        if rem > half || (rem == half && (hmant & 1) != 0) {
            hmant += 1;
        }
        return sign | (hmant as u16);
    }
    let hexp = (unbiased + 15) as u32;
    let rem = mant & 0x1FFF;
    let mut hmant = mant >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (hmant & 1) != 0) {
        hmant += 1;
        if hmant == 0x0400 {
            if hexp + 1 >= 31 {
                return sign | 0x7C00;
            }
            return sign | (((hexp + 1) << 10) as u16);
        }
    }
    sign | ((hexp << 10) as u16) | (hmant as u16)
}

/// Quantize raw IEEE-754 FP32 bits to FP16 precision and range per SPIR-V `OpQuantizeToF16`:
/// preserves `NaN` as quiet `NaN`, flushes magnitudes `< 2^-14` (FP16 subnormals) to signed
/// zero, rounds normal significands to 10 bits (RTE), and overflows beyond FP16 max to signed `±Inf`.
fn quantize_f32_to_f16_bits(bits: u32) -> u32 {
    let sign = bits & 0x8000_0000;
    let abs_b = bits & 0x7FFF_FFFF;
    if abs_b > 0x7F80_0000 {
        return bits | 0x0040_0000;
    }
    if abs_b < 0x3880_0000 {
        return sign;
    }
    let lsb = (abs_b >> 13) & 1;
    let rounded = abs_b.wrapping_add(0x0FFF + lsb) & !0x1FFF;
    if rounded >= 0x4780_0000 {
        return sign | 0x7F80_0000;
    }
    sign | rounded
}

fn decode_spirv_string(words: &[u32]) -> (String, usize) {
    let mut bytes = Vec::new();
    for (idx, &w) in words.iter().enumerate() {
        for b in w.to_le_bytes() {
            if b == 0 {
                return (String::from_utf8_lossy(&bytes).into_owned(), idx + 1);
            }
            bytes.push(b);
        }
    }
    (String::from_utf8_lossy(&bytes).into_owned(), words.len())
}

impl SpirvModule {
    fn apply_decorate(&mut self, target: u32, dec_args: &[u32]) {
        if dec_args.is_empty() {
            return;
        }
        let entry = self.decorations.entry(target).or_default();
        if let Some(dec) = Decoration::from_u32(dec_args[0]) {
            match dec {
                Decoration::BuiltIn if dec_args.len() >= 2 => {
                    entry.builtin = BuiltIn::from_u32(dec_args[1]);
                }
                Decoration::DescriptorSet if dec_args.len() >= 2 => {
                    entry.descriptor_set = Some(dec_args[1]);
                }
                Decoration::Binding if dec_args.len() >= 2 => {
                    entry.binding = Some(dec_args[1]);
                }
                Decoration::Location if dec_args.len() >= 2 => {
                    entry.location = Some(dec_args[1]);
                }
                Decoration::Component if dec_args.len() >= 2 => {
                    entry.component = Some(dec_args[1]);
                }
                Decoration::Index if dec_args.len() >= 2 => {
                    entry.index = Some(dec_args[1]);
                }
                Decoration::ArrayStride if dec_args.len() >= 2 => {
                    entry.array_stride = Some(dec_args[1]);
                }
                Decoration::SpecId if dec_args.len() >= 2 => {
                    entry.spec_id = Some(dec_args[1]);
                }
                Decoration::FPRoundingMode if dec_args.len() >= 2 => {
                    entry.fp_rounding_mode = Some(dec_args[1]);
                    self.uses_float_controls = true;
                }
                Decoration::FPFastMathMode => {
                    self.uses_float_controls = true;
                }
                Decoration::XfbBuffer if dec_args.len() >= 2 => {
                    entry.xfb_buffer = Some(dec_args[1]);
                }
                Decoration::XfbStride if dec_args.len() >= 2 => {
                    entry.xfb_stride = Some(dec_args[1]);
                }
                Decoration::Offset if dec_args.len() >= 2 => {
                    entry.offset = Some(dec_args[1]);
                }
                Decoration::Stream if dec_args.len() >= 2 => {
                    entry.stream = Some(dec_args[1]);
                }
                Decoration::NonUniform => {
                    entry.non_uniform = true;
                }
                Decoration::Block => entry.block = true,
                Decoration::BufferBlock => entry.buffer_block = true,
                Decoration::Aliased => entry.aliased = true,
                Decoration::Flat => entry.flat = true,
                Decoration::NoPerspective => entry.no_perspective = true,
                Decoration::Centroid => entry.centroid = true,
                Decoration::Sample => entry.sample = true,
                _ => {}
            }
        }
    }

    fn apply_member_decorate(&mut self, struct_id: u32, member_idx: u32, dec_args: &[u32]) {
        if dec_args.is_empty() {
            return;
        }
        if let Some(dec) = Decoration::from_u32(dec_args[0]) {
            match dec {
                Decoration::Offset if dec_args.len() >= 2 => {
                    self.member_offsets
                        .insert((struct_id, member_idx), dec_args[1]);
                }
                Decoration::BuiltIn if dec_args.len() >= 2 => {
                    if let Some(bi) = BuiltIn::from_u32(dec_args[1]) {
                        self.member_builtins.insert((struct_id, member_idx), bi);
                    }
                }
                Decoration::Location if dec_args.len() >= 2 => {
                    self.member_locations
                        .insert((struct_id, member_idx), dec_args[1]);
                }
                Decoration::Component if dec_args.len() >= 2 => {
                    self.member_components
                        .insert((struct_id, member_idx), dec_args[1]);
                }
                Decoration::Flat => {
                    self.member_flat.insert((struct_id, member_idx));
                }
                Decoration::NoPerspective => {
                    self.member_no_perspective.insert((struct_id, member_idx));
                }
                Decoration::Centroid => {
                    self.member_centroid.insert((struct_id, member_idx));
                }
                Decoration::Sample => {
                    self.member_sample.insert((struct_id, member_idx));
                }
                Decoration::MatrixStride if dec_args.len() >= 2 => {
                    self.member_matrix_strides
                        .insert((struct_id, member_idx), dec_args[1]);
                }
                Decoration::RowMajor => {
                    self.member_row_major.insert((struct_id, member_idx), true);
                }
                Decoration::ColMajor => {
                    self.member_row_major.insert((struct_id, member_idx), false);
                }
                Decoration::XfbBuffer if dec_args.len() >= 2 => {
                    self.member_xfb_buffers
                        .insert((struct_id, member_idx), dec_args[1]);
                }
                Decoration::XfbStride if dec_args.len() >= 2 => {
                    self.member_xfb_strides
                        .insert((struct_id, member_idx), dec_args[1]);
                }
                Decoration::Stream if dec_args.len() >= 2 => {
                    self.member_streams
                        .insert((struct_id, member_idx), dec_args[1]);
                }
                _ => {}
            }
        }
    }

    pub fn from_words(words: &[u32]) -> Result<Self, SpirvDecodeError> {
        Self::from_words_with_spec(words, &HashMap::new())
    }

    /// Lift a SPIR-V binary stream into structured IR, applying `VkSpecializationInfo`
    /// overrides keyed by `SpecId` and evaluating all `OpSpecConstantOp` expressions.
    pub fn from_words_with_spec(
        words: &[u32],
        spec_overrides: &HashMap<u32, u64>,
    ) -> Result<Self, SpirvDecodeError> {
        let view = SpirvModuleView::parse(words)?;
        let mut module = Self {
            header: view.header,
            glsl_std_450_id: None,
            non_semantic_ext_ids: HashSet::new(),
            entry_points: Vec::new(),
            types: HashMap::new(),
            consts: HashMap::new(),
            global_vars: HashMap::new(),
            decorations: HashMap::new(),
            member_offsets: HashMap::new(),
            member_builtins: HashMap::new(),
            member_locations: HashMap::new(),
            member_components: HashMap::new(),
            member_flat: HashSet::new(),
            member_no_perspective: HashSet::new(),
            member_centroid: HashSet::new(),
            member_sample: HashSet::new(),
            member_matrix_strides: HashMap::new(),
            member_row_major: HashMap::new(),
            member_xfb_buffers: HashMap::new(),
            member_xfb_strides: HashMap::new(),
            member_streams: HashMap::new(),
            functions: HashMap::new(),
            has_control_barrier: false,
            uses_float_controls: false,
            untyped_pointers: false,
        };

        let mut local_sizes: HashMap<u32, [u32; 3]> = HashMap::new();
        let mut local_size_ids: HashMap<u32, [u32; 3]> = HashMap::new();
        let mut geom_inputs: HashMap<u32, GeomInputTopology> = HashMap::new();
        let mut geom_outputs: HashMap<u32, GeomOutputTopology> = HashMap::new();
        let mut geom_max_verts: HashMap<u32, u32> = HashMap::new();
        let mut geom_invocs: HashMap<u32, u32> = HashMap::new();
        let mut deriv_group_quads: HashSet<u32> = HashSet::new();
        let mut rtz_16_eps: HashSet<u32> = HashSet::new();
        let mut xfb_eps: HashSet<u32> = HashSet::new();
        let mut early_frag_eps: HashSet<u32> = HashSet::new();
        let mut spec_const_ids: Vec<u32> = Vec::new();
        let mut spec_ops: Vec<(u32, u32, u32, Vec<u32>)> = Vec::new();
        let mut raw_decorations: HashMap<u32, Vec<Vec<u32>>> = HashMap::new();
        const MAX_GROUP_DECORATE_APPS: usize = 262_144;
        let mut group_decorate_apps: usize = 0;
        let mut val_types: HashMap<u32, u32> = HashMap::new();
        let mut cur_func: Option<SpirvFunction> = None;
        let mut cur_block: Option<SpirvBlock> = None;
        let mut untyped_ptr_types: HashSet<u32> = HashSet::new();
        let mut has_untyped_ops = false;
        let mut max_seen_id: u32 = 0;

        for inst_res in view.instructions() {
            let inst = inst_res?;
            let ops = inst.operands();
            let info = inst.op.info();
            if info.has_result_id {
                let rid_idx = usize::from(info.has_result_type);
                if let Some(&rid) = ops.get(rid_idx) {
                    if rid < u32::MAX {
                        max_seen_id = max_seen_id.max(rid);
                    }
                }
            }
            match inst.op {
                Op::Capability => {
                    if ops.first() == Some(&(Capability::UntypedPointersKHR as u32)) {
                        module.untyped_pointers = true;
                    }
                }
                Op::ExtInstImport => {
                    if ops.len() >= 2 {
                        let id = ops[0];
                        let (name, _) = decode_spirv_string(&ops[1..]);
                        if name == "GLSL.std.450" {
                            module.glsl_std_450_id = Some(id);
                        } else if name.starts_with("NonSemantic.") {
                            module.non_semantic_ext_ids.insert(id);
                        }
                    }
                }
                Op::EntryPoint => {
                    if ops.len() >= 3 {
                        if let Some(model) = ExecutionModel::from_u32(ops[0]) {
                            let func_id = ops[1];
                            let (name, used) = decode_spirv_string(&ops[2..]);
                            let iface = ops[2 + used..].to_vec();
                            module.entry_points.push(EntryPoint {
                                model,
                                func_id,
                                name,
                                interface_vars: iface,
                                local_size: [1, 1, 1],
                                geom_input: None,
                                geom_output: None,
                                geom_max_vertices: 0,
                                geom_invocations: 1,
                                derivative_group_quads: false,
                                rounding_mode_rtz_16: false,
                                uses_xfb: false,
                                early_fragment_tests: false,
                            });
                        }
                    }
                }
                Op::ExecutionMode | Op::ExecutionModeId => {
                    if ops.len() >= 2 {
                        let ep_id = ops[0];
                        if let Some(mode) = ExecutionMode::from_u32(ops[1]) {
                            match mode {
                                ExecutionMode::LocalSize if ops.len() >= 5 => {
                                    local_sizes.insert(ep_id, [ops[2], ops[3], ops[4]]);
                                }
                                ExecutionMode::LocalSizeId if ops.len() >= 5 => {
                                    local_size_ids.insert(ep_id, [ops[2], ops[3], ops[4]]);
                                }
                                ExecutionMode::InputPoints => {
                                    geom_inputs.insert(ep_id, GeomInputTopology::Points);
                                }
                                ExecutionMode::InputLines => {
                                    geom_inputs.insert(ep_id, GeomInputTopology::Lines);
                                }
                                ExecutionMode::InputLinesAdjacency => {
                                    geom_inputs.insert(ep_id, GeomInputTopology::LinesAdjacency);
                                }
                                ExecutionMode::Triangles => {
                                    geom_inputs.insert(ep_id, GeomInputTopology::Triangles);
                                }
                                ExecutionMode::InputTrianglesAdjacency => {
                                    geom_inputs
                                        .insert(ep_id, GeomInputTopology::TrianglesAdjacency);
                                }
                                ExecutionMode::OutputPoints => {
                                    geom_outputs.insert(ep_id, GeomOutputTopology::Points);
                                }
                                ExecutionMode::OutputLineStrip => {
                                    geom_outputs.insert(ep_id, GeomOutputTopology::LineStrip);
                                }
                                ExecutionMode::OutputTriangleStrip => {
                                    geom_outputs.insert(ep_id, GeomOutputTopology::TriangleStrip);
                                }
                                ExecutionMode::OutputVertices if ops.len() >= 3 => {
                                    geom_max_verts.insert(ep_id, ops[2]);
                                }
                                ExecutionMode::Invocations if ops.len() >= 3 => {
                                    geom_invocs.insert(ep_id, ops[2].max(1));
                                }
                                ExecutionMode::DerivativeGroupQuadsKHR => {
                                    deriv_group_quads.insert(ep_id);
                                }
                                ExecutionMode::RoundingModeRTZ => {
                                    if ops.len() >= 3 && ops[2] == 16 {
                                        rtz_16_eps.insert(ep_id);
                                    }
                                    module.uses_float_controls = true;
                                }
                                ExecutionMode::SignedZeroInfNanPreserve
                                | ExecutionMode::RoundingModeRTE
                                | ExecutionMode::DenormPreserve
                                | ExecutionMode::FPFastMathDefault => {
                                    module.uses_float_controls = true;
                                }
                                ExecutionMode::Xfb => {
                                    xfb_eps.insert(ep_id);
                                }
                                ExecutionMode::EarlyFragmentTests => {
                                    early_frag_eps.insert(ep_id);
                                }
                                _ => {}
                            }
                        }
                    }
                }
                Op::Decorate => {
                    if ops.len() >= 2 {
                        let target = ops[0];
                        let dec_args = &ops[1..];
                        module.apply_decorate(target, dec_args);
                        raw_decorations
                            .entry(target)
                            .or_default()
                            .push(dec_args.to_vec());
                    }
                }
                Op::MemberDecorate => {
                    if ops.len() >= 3 {
                        module.apply_member_decorate(ops[0], ops[1], &ops[2..]);
                    }
                }
                Op::GroupDecorate => {
                    if ops.len() >= 2 {
                        if let Some(decs) = raw_decorations.get(&ops[0]) {
                            let n_apps = ops[1..].len().saturating_mul(decs.len());
                            group_decorate_apps = group_decorate_apps.saturating_add(n_apps);
                            if group_decorate_apps > MAX_GROUP_DECORATE_APPS {
                                return Err(SpirvDecodeError::DecorationBudgetExceeded {
                                    offset: inst.offset,
                                });
                            }
                            for &target in &ops[1..] {
                                for dec_args in decs {
                                    module.apply_decorate(target, dec_args);
                                }
                            }
                        }
                    }
                }
                Op::GroupMemberDecorate => {
                    if ops.len() >= 3 {
                        if let Some(decs) = raw_decorations.get(&ops[0]) {
                            let n_pairs = ops[1..].len() / 2;
                            let n_apps = n_pairs.saturating_mul(decs.len());
                            group_decorate_apps = group_decorate_apps.saturating_add(n_apps);
                            if group_decorate_apps > MAX_GROUP_DECORATE_APPS {
                                return Err(SpirvDecodeError::DecorationBudgetExceeded {
                                    offset: inst.offset,
                                });
                            }
                            for pair in ops[1..].as_chunks::<2>().0 {
                                for dec_args in decs {
                                    module.apply_member_decorate(pair[0], pair[1], dec_args);
                                }
                            }
                        }
                    }
                }
                Op::TypeVoid if !ops.is_empty() => {
                    module.types.insert(ops[0], SpirvType::Void);
                }
                Op::TypeBool if !ops.is_empty() => {
                    module.types.insert(ops[0], SpirvType::Bool);
                }
                Op::TypeInt if ops.len() >= 3 => {
                    module.types.insert(
                        ops[0],
                        SpirvType::Int {
                            width: ops[1],
                            signed: ops[2] != 0,
                        },
                    );
                }
                Op::TypeFloat if ops.len() >= 2 => {
                    module
                        .types
                        .insert(ops[0], SpirvType::Float { width: ops[1] });
                }
                Op::TypeVector if ops.len() >= 3 => {
                    module.types.insert(
                        ops[0],
                        SpirvType::Vector {
                            elem_ty: ops[1],
                            count: ops[2],
                        },
                    );
                }
                Op::TypeMatrix if ops.len() >= 3 => {
                    module.types.insert(
                        ops[0],
                        SpirvType::Matrix {
                            col_ty: ops[1],
                            col_count: ops[2],
                        },
                    );
                }
                Op::TypeArray if ops.len() >= 3 => {
                    module.types.insert(
                        ops[0],
                        SpirvType::Array {
                            elem_ty: ops[1],
                            len_const_id: ops[2],
                            stride: 0,
                        },
                    );
                }
                Op::TypeRuntimeArray if ops.len() >= 2 => {
                    module.types.insert(
                        ops[0],
                        SpirvType::RuntimeArray {
                            elem_ty: ops[1],
                            stride: 0,
                        },
                    );
                }
                Op::TypeStruct if !ops.is_empty() => {
                    let member_tys = ops[1..].to_vec();
                    let member_offsets = vec![0; member_tys.len()];
                    module.types.insert(
                        ops[0],
                        SpirvType::Struct {
                            member_tys,
                            member_offsets,
                            is_block: false,
                            is_buffer_block: false,
                        },
                    );
                }
                // Pointee 0 is invalid here and stands for an untyped pointer in `SpirvType`.
                Op::TypePointer if ops.len() >= 3 && ops[2] != untyped::UNTYPED_POINTEE => {
                    if let Some(sc) = StorageClass::from_u32(ops[1]) {
                        module.types.insert(
                            ops[0],
                            SpirvType::Pointer {
                                storage_class: sc,
                                pointee_ty: ops[2],
                            },
                        );
                    }
                }
                Op::TypeUntypedPointerKHR if ops.len() >= 2 => {
                    if !module.untyped_pointers {
                        return Err(SpirvDecodeError::InvalidUntypedPointer {
                            id: ops[0],
                            reason:
                                "OpTypeUntypedPointerKHR requires UntypedPointersKHR capability",
                        });
                    }
                    let Some(sc) = StorageClass::from_u32(ops[1]) else {
                        return Err(SpirvDecodeError::InvalidUntypedPointer {
                            id: ops[0],
                            reason: "unknown storage class",
                        });
                    };
                    module.types.insert(
                        ops[0],
                        SpirvType::Pointer {
                            storage_class: sc,
                            pointee_ty: untyped::UNTYPED_POINTEE,
                        },
                    );
                    untyped_ptr_types.insert(ops[0]);
                }
                Op::TypeFunction if ops.len() >= 2 => {
                    module.types.insert(
                        ops[0],
                        SpirvType::Function {
                            ret_ty: ops[1],
                            param_tys: ops[2..].to_vec(),
                        },
                    );
                }
                Op::TypeImage if ops.len() >= 8 => {
                    module.types.insert(
                        ops[0],
                        SpirvType::Image {
                            sampled_ty: ops[1],
                            dim: ops[2],
                            depth: ops[3],
                            arrayed: ops[4],
                            ms: ops[5],
                            sampled: ops[6],
                            format: ops[7],
                        },
                    );
                }
                Op::TypeSampler if !ops.is_empty() => {
                    module.types.insert(ops[0], SpirvType::Sampler);
                }
                Op::TypeSampledImage if ops.len() >= 2 => {
                    module
                        .types
                        .insert(ops[0], SpirvType::SampledImage { image_ty: ops[1] });
                }
                Op::TypeAccelerationStructureKHR if !ops.is_empty() => {
                    module
                        .types
                        .insert(ops[0], SpirvType::AccelerationStructureKHR);
                }
                Op::TypeRayQueryKHR if !ops.is_empty() => {
                    module.types.insert(ops[0], SpirvType::RayQueryKHR);
                }
                Op::ConstantTrue if ops.len() >= 2 => {
                    module.consts.insert(ops[1], SpirvConst::Bool(true));
                }
                Op::ConstantFalse if ops.len() >= 2 => {
                    module.consts.insert(ops[1], SpirvConst::Bool(false));
                }
                Op::SpecConstantTrue if ops.len() >= 2 => {
                    module.consts.insert(ops[1], SpirvConst::Bool(true));
                    spec_const_ids.push(ops[1]);
                }
                Op::SpecConstantFalse if ops.len() >= 2 => {
                    module.consts.insert(ops[1], SpirvConst::Bool(false));
                    spec_const_ids.push(ops[1]);
                }
                Op::Constant | Op::SpecConstant if ops.len() >= 3 => {
                    let ty_id = ops[0];
                    let id = ops[1];
                    let bits = if ops.len() >= 4 {
                        (ops[2] as u64) | ((ops[3] as u64) << 32)
                    } else {
                        ops[2] as u64
                    };
                    module.consts.insert(id, SpirvConst::Scalar { ty_id, bits });
                    if inst.op == Op::SpecConstant {
                        spec_const_ids.push(id);
                    }
                }
                Op::ConstantComposite | Op::SpecConstantComposite if ops.len() >= 2 => {
                    if ops[2..].contains(&0) {
                        return Err(SpirvDecodeError::InvalidConstituentId {
                            offset: inst.offset,
                        });
                    }
                    module.consts.insert(
                        ops[1],
                        SpirvConst::Composite {
                            ty_id: ops[0],
                            constituents: ops[2..].to_vec(),
                        },
                    );
                }
                Op::SpecConstantOp if ops.len() >= 3 => {
                    spec_ops.push((ops[0], ops[1], ops[2], ops[3..].to_vec()));
                }
                Op::ConstantNull if ops.len() >= 2 => {
                    module
                        .consts
                        .insert(ops[1], SpirvConst::Null { ty_id: ops[0] });
                }
                Op::Undef if ops.len() >= 2 => {
                    module
                        .consts
                        .insert(ops[1], SpirvConst::Undef { ty_id: ops[0] });
                }
                Op::Variable | Op::UntypedVariableKHR if ops.len() >= 3 => {
                    let ptr_ty = ops[0];
                    let id = ops[1];
                    let sc = StorageClass::from_u32(ops[2]).unwrap_or(StorageClass::Function);
                    // An untyped variable has its Data Type before the initializer.
                    let (pointee_ty, init) = if inst.op == Op::UntypedVariableKHR {
                        if !module.untyped_pointers {
                            return Err(SpirvDecodeError::InvalidUntypedPointer {
                                id,
                                reason:
                                    "OpUntypedVariableKHR requires UntypedPointersKHR capability",
                            });
                        }
                        if !untyped_ptr_types.contains(&ptr_ty) {
                            return Err(SpirvDecodeError::InvalidUntypedPointer {
                                id,
                                reason: "an untyped variable needs an untyped pointer type",
                            });
                        }
                        (ops.get(3).copied().unwrap_or(0), ops.get(4).copied())
                    } else {
                        let pointee_ty = match module.types.get(&ptr_ty) {
                            Some(SpirvType::Pointer { pointee_ty, .. }) => *pointee_ty,
                            _ => 0,
                        };
                        (pointee_ty, ops.get(3).copied())
                    };
                    let var = SpirvVar {
                        id,
                        ptr_ty,
                        pointee_ty,
                        storage_class: sc,
                        initializer: init,
                        decorations: module.decorations.get(&id).cloned().unwrap_or_default(),
                    };
                    if let Some(ref mut func) = cur_func {
                        func.local_vars.push(var);
                    } else {
                        module.global_vars.insert(id, var);
                    }
                }
                Op::Function if ops.len() >= 4 => {
                    cur_func = Some(SpirvFunction {
                        id: ops[1],
                        ret_ty: ops[0],
                        params: Vec::new(),
                        local_vars: Vec::new(),
                        blocks: Vec::new(),
                    });
                }
                Op::FunctionParameter if ops.len() >= 2 => {
                    if let Some(ref mut f) = cur_func {
                        f.params.push((ops[0], ops[1]));
                    }
                    val_types.insert(ops[1], ops[0]);
                }
                Op::Label if !ops.is_empty() => {
                    if let (Some(ref mut f), Some(b)) = (&mut cur_func, cur_block.take()) {
                        f.blocks.push(b);
                    }
                    cur_block = Some(SpirvBlock {
                        label_id: ops[0],
                        instructions: Vec::new(),
                        merge: None,
                        terminator: BlockTerminator::Unreachable,
                    });
                }
                Op::SelectionMerge if !ops.is_empty() => {
                    if let Some(ref mut b) = cur_block {
                        b.merge = Some(MergeInfo::Selection {
                            merge_block: ops[0],
                        });
                    }
                }
                Op::LoopMerge if ops.len() >= 2 => {
                    if let Some(ref mut b) = cur_block {
                        b.merge = Some(MergeInfo::Loop {
                            merge_block: ops[0],
                            continue_block: ops[1],
                        });
                    }
                }
                Op::Branch if !ops.is_empty() => {
                    if let Some(ref mut b) = cur_block {
                        b.terminator = BlockTerminator::Branch(ops[0]);
                    }
                }
                Op::BranchConditional if ops.len() >= 3 => {
                    if let Some(ref mut b) = cur_block {
                        b.terminator = BlockTerminator::BranchConditional {
                            cond_id: ops[0],
                            true_block: ops[1],
                            false_block: ops[2],
                        };
                    }
                }
                Op::Switch if ops.len() >= 2 => {
                    if let Some(ref mut b) = cur_block {
                        let sel_id = ops[0];
                        let sel_ty = val_types.get(&sel_id).copied().or_else(|| {
                            match module.consts.get(&sel_id) {
                                Some(SpirvConst::Scalar { ty_id, .. }) => Some(*ty_id),
                                _ => None,
                            }
                        });
                        let is_64bit = sel_ty.is_some_and(|tid| {
                            matches!(
                                module.types.get(&tid),
                                Some(SpirvType::Int { width: 64, .. })
                            )
                        });
                        let mut targets = Vec::new();
                        let mut i = 2;
                        if is_64bit {
                            while i + 2 < ops.len() {
                                let lit = (ops[i] as u64) | ((ops[i + 1] as u64) << 32);
                                targets.push((lit, ops[i + 2]));
                                i += 3;
                            }
                        } else {
                            while i + 1 < ops.len() {
                                targets.push((ops[i] as u64, ops[i + 1]));
                                i += 2;
                            }
                        }
                        b.terminator = BlockTerminator::Switch {
                            selector_id: sel_id,
                            default_block: ops[1],
                            targets,
                        };
                    }
                }
                Op::Return => {
                    if let Some(ref mut b) = cur_block {
                        b.terminator = BlockTerminator::Return;
                    }
                }
                Op::ReturnValue if !ops.is_empty() => {
                    if let Some(ref mut b) = cur_block {
                        b.terminator = BlockTerminator::ReturnValue(ops[0]);
                    }
                }
                Op::Kill | Op::TerminateInvocation => {
                    if let Some(ref mut b) = cur_block {
                        b.terminator = BlockTerminator::Kill;
                    }
                }
                Op::Unreachable => {
                    if let Some(ref mut b) = cur_block {
                        b.terminator = BlockTerminator::Unreachable;
                    }
                }
                Op::FunctionEnd => {
                    if let Some(mut f) = cur_func.take() {
                        if let Some(b) = cur_block.take() {
                            f.blocks.push(b);
                        }
                        module.functions.insert(f.id, f);
                    }
                }
                _ => {
                    if matches!(
                        inst.op,
                        Op::UntypedAccessChainKHR
                            | Op::UntypedInBoundsAccessChainKHR
                            | Op::UntypedPtrAccessChainKHR
                            | Op::UntypedInBoundsPtrAccessChainKHR
                            | Op::UntypedArrayLengthKHR
                    ) {
                        has_untyped_ops = true;
                    }
                    if let (Some(rid), Some(rty)) = (inst.result_id(), inst.result_type()) {
                        val_types.insert(rid, rty);
                    }
                    if let Some(ref mut b) = cur_block {
                        b.instructions.push(SpirvInst {
                            op: inst.op,
                            result_type: inst.result_type(),
                            result_id: inst.result_id(),
                            operands: ops.to_vec(),
                        });
                    }
                }
            }
        }

        // Apply specialization constant overrides (`SpecId`) before evaluating `OpSpecConstantOp`
        // and before resolving `LocalSizeId` / `BuiltIn::WorkgroupSize` / array lengths!
        for sc_id in spec_const_ids {
            if let Some(spec_id) = module.decorations.get(&sc_id).and_then(|d| d.spec_id) {
                if let Some(&override_bits) = spec_overrides.get(&spec_id) {
                    if let Some(c) = module.consts.get_mut(&sc_id) {
                        match c {
                            SpirvConst::Bool(b) => {
                                *b = override_bits != 0;
                            }
                            SpirvConst::Scalar { ty_id, bits } => {
                                let mask = match module.types.get(ty_id) {
                                    Some(SpirvType::Int { width: 8, .. }) => 0xFFu64,
                                    Some(SpirvType::Int { width: 16, .. })
                                    | Some(SpirvType::Float { width: 16 }) => 0xFFFFu64,
                                    Some(SpirvType::Int { width: 64, .. })
                                    | Some(SpirvType::Float { width: 64 }) => u64::MAX,
                                    _ => 0xFFFF_FFFFu64,
                                };
                                *bits = override_bits & mask;
                            }
                            _ => {}
                        }
                    }
                }
            }
        }

        // Evaluate `OpSpecConstantOp` expressions in definition order with cumulative
        // constituent and synthetic-ID budgets so chained CompositeInsert ops cannot
        // amplify heap usage or collide with SSA/global IDs even if `header.bound` is spoofed.
        const MAX_TOTAL_SPEC_CONSTITUENTS: usize = 262_144;
        const MAX_SYNTHETIC_SPEC_IDS: usize = 65_536;
        let mut spec_constituent_budget = MAX_TOTAL_SPEC_CONSTITUENTS;
        let mut next_syn_id = module
            .header
            .bound
            .max(max_seen_id.saturating_add(1))
            .max(1);
        let mut syn_id_budget = MAX_SYNTHETIC_SPEC_IDS;
        let spec_bool_ty = module
            .types
            .iter()
            .find_map(|(&id, t)| matches!(t, SpirvType::Bool).then_some(id));
        for (res_ty, res_id, raw_op, op_args) in spec_ops {
            if let Some(val) = module.eval_spec_constant_op(
                res_ty,
                raw_op,
                &op_args,
                spec_bool_ty,
                &mut spec_constituent_budget,
                &mut next_syn_id,
                &mut syn_id_budget,
            ) {
                module.consts.insert(res_id, val);
            } else {
                module
                    .consts
                    .insert(res_id, SpirvConst::Null { ty_id: res_ty });
            }
        }

        // Re-evaluate `has_control_barrier` AFTER specialization overrides and `OpSpecConstantOp`
        // so an `OpControlBarrier` whose execution scope specializes to Workgroup/Device/CrossDevice
        // (<= 2) is never missed during coroutine lowering.
        module.has_control_barrier = false;
        'cb_scan: for func in module.functions.values() {
            for blk in &func.blocks {
                for inst in &blk.instructions {
                    if inst.op == Op::ControlBarrier {
                        let is_wg_scope = inst
                            .operands
                            .first()
                            .and_then(|id| module.consts.get(id))
                            .and_then(|c| match c {
                                SpirvConst::Scalar { bits, .. } => Some((*bits as u32) <= 2),
                                _ => None,
                            })
                            .unwrap_or(true);
                        if is_wg_scope {
                            module.has_control_barrier = true;
                            break 'cb_scan;
                        }
                    }
                }
            }
        }

        // Resolve WorkgroupSize builtin constant (used by `layout(local_size_*_id = N) in;`).
        let mut wg_size_builtin: Option<[u32; 3]> = None;
        for (&cid, dec) in &module.decorations {
            if dec.builtin == Some(BuiltIn::WorkgroupSize) {
                match module.consts.get(&cid) {
                    Some(SpirvConst::Composite { constituents, .. }) if constituents.len() >= 3 => {
                        let x = module.const_as_u32(constituents[0]).unwrap_or(0);
                        let y = module.const_as_u32(constituents[1]).unwrap_or(0);
                        let z = module.const_as_u32(constituents[2]).unwrap_or(0);
                        wg_size_builtin = Some([x, y, z]);
                    }
                    Some(SpirvConst::Null { .. }) => {
                        wg_size_builtin = Some([0, 0, 0]);
                    }
                    _ => {}
                }
            }
        }

        // Resolve LocalSizeId entries before mutably iterating `entry_points`.
        let resolved_ls_ids: HashMap<u32, [u32; 3]> = local_size_ids
            .into_iter()
            .map(|(ep_id, [x_id, y_id, z_id])| {
                let x = module.const_as_u32(x_id).unwrap_or(0);
                let y = module.const_as_u32(y_id).unwrap_or(0);
                let z = module.const_as_u32(z_id).unwrap_or(0);
                (ep_id, [x, y, z])
            })
            .collect();

        // Apply post-parse decorations to types, global variables, and entry points.
        for ep in &mut module.entry_points {
            if let Some(&ls) = local_sizes.get(&ep.func_id) {
                ep.local_size = ls;
            }
            if let Some(&ls) = resolved_ls_ids.get(&ep.func_id) {
                ep.local_size = ls;
            }
            if ep.model == ExecutionModel::GLCompute {
                if let Some(ls) = wg_size_builtin {
                    ep.local_size = ls;
                }
            }
            if let Some(&gi) = geom_inputs.get(&ep.func_id) {
                ep.geom_input = Some(gi);
            }
            if let Some(&go) = geom_outputs.get(&ep.func_id) {
                ep.geom_output = Some(go);
            }
            if let Some(&mv) = geom_max_verts.get(&ep.func_id) {
                ep.geom_max_vertices = mv;
            }
            if let Some(&inv) = geom_invocs.get(&ep.func_id) {
                ep.geom_invocations = inv;
            }
            if deriv_group_quads.contains(&ep.func_id) {
                ep.derivative_group_quads = true;
            }
            if rtz_16_eps.contains(&ep.func_id) {
                ep.rounding_mode_rtz_16 = true;
            }
            if xfb_eps.contains(&ep.func_id) {
                ep.uses_xfb = true;
            }
            if early_frag_eps.contains(&ep.func_id) {
                ep.early_fragment_tests = true;
            }
        }
        let type_ids: Vec<u32> = module.types.keys().copied().collect();
        for tid in type_ids {
            let dec = module.decorations.get(&tid).cloned();
            if let Some(ty) = module.types.get_mut(&tid) {
                match ty {
                    SpirvType::Array { stride, .. } | SpirvType::RuntimeArray { stride, .. } => {
                        if let Some(d) = &dec {
                            if let Some(s) = d.array_stride {
                                *stride = s;
                            }
                        }
                    }
                    SpirvType::Struct {
                        member_tys,
                        member_offsets,
                        is_block,
                        is_buffer_block,
                    } => {
                        if let Some(d) = &dec {
                            *is_block = d.block;
                            *is_buffer_block = d.buffer_block;
                        }
                        let mut any_explicit = false;
                        for (idx, slot) in
                            member_offsets.iter_mut().enumerate().take(member_tys.len())
                        {
                            if let Some(&off) = module.member_offsets.get(&(tid, idx as u32)) {
                                *slot = off;
                                any_explicit = true;
                            }
                        }
                        if !any_explicit && member_tys.len() > 1 {
                            // Defer natural layout computation until all types are populated below.
                        }
                    }
                    _ => {}
                }
            }
        }
        // Compute natural C-aligned offsets for undecorated structs (e.g. `shared struct`).
        // Sort by type ID ascending (and iterate to a fixed point) so nested inner structs
        // are always laid out before any enclosing outer struct queries their size/alignment.
        let mut undecorated_structs: Vec<(u32, Vec<u32>)> = Vec::new();
        for (&tid, ty) in &module.types {
            if let SpirvType::Struct {
                member_tys,
                is_block,
                is_buffer_block,
                ..
            } = ty
            {
                if !*is_block && !*is_buffer_block && !member_tys.is_empty() {
                    let has_explicit = (0..member_tys.len())
                        .any(|i| module.member_offsets.contains_key(&(tid, i as u32)));
                    if !has_explicit {
                        undecorated_structs.push((tid, member_tys.clone()));
                    }
                }
            }
        }
        undecorated_structs.sort_unstable_by_key(|&(tid, _)| tid);
        let max_passes = undecorated_structs.len().clamp(1, 65);
        let mut size_memo: HashMap<u32, TypeMemoState<u32>> =
            HashMap::with_capacity(module.types.len());
        let mut align_memo: HashMap<u32, TypeMemoState<u32>> =
            HashMap::with_capacity(module.types.len());
        for _pass in 0..max_passes {
            size_memo.clear();
            align_memo.clear();
            let mut changed = false;
            for (tid, member_tys) in &undecorated_structs {
                let mut offsets = Vec::with_capacity(member_tys.len());
                let mut cur = 0u32;
                for &mty in member_tys {
                    let mut trunc = TypeTrunc::default();
                    let align = module
                        .type_alignment_memo(mty, 0, &mut size_memo, &mut align_memo, &mut trunc)
                        .max(1);
                    cur = cur.saturating_add(align - 1) & !(align - 1);
                    offsets.push(cur);
                    let mut trunc_sz = TypeTrunc::default();
                    cur = cur.saturating_add(
                        module
                            .type_byte_size_memo(
                                mty,
                                0,
                                &mut size_memo,
                                &mut align_memo,
                                &mut trunc_sz,
                            )
                            .max(1),
                    );
                }
                if let Some(SpirvType::Struct { member_offsets, .. }) = module.types.get_mut(tid) {
                    if *member_offsets != offsets {
                        *member_offsets = offsets;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        for (vid, var) in &mut module.global_vars {
            if let Some(d) = module.decorations.get(vid) {
                var.decorations = d.clone();
            }
        }
        untyped::lower_untyped_pointers(
            &mut module,
            &untyped_ptr_types,
            has_untyped_ops,
            max_seen_id,
        )?;

        Ok(module)
    }

    /// Compute natural alignment of a scalar/vector/array/struct type.
    pub fn type_alignment(&self, ty_id: u32) -> u32 {
        let mut size_memo = HashMap::new();
        let mut align_memo = HashMap::new();
        let mut trunc = TypeTrunc::default();
        self.type_alignment_memo(ty_id, 0, &mut size_memo, &mut align_memo, &mut trunc)
    }

    fn type_alignment_memo(
        &self,
        ty_id: u32,
        depth: u32,
        size_memo: &mut HashMap<u32, TypeMemoState<u32>>,
        align_memo: &mut HashMap<u32, TypeMemoState<u32>>,
        trunc: &mut TypeTrunc,
    ) -> u32 {
        if depth > 64 {
            trunc.depth_trunc = true;
            return 4;
        }
        match align_memo.get(&ty_id).copied() {
            Some(TypeMemoState::Exact(cached)) => return cached,
            Some(TypeMemoState::Visiting | TypeMemoState::Cyclic) => {
                trunc.cyclic = true;
                return 4;
            }
            Some(TypeMemoState::DepthTrunc(min_d, cached)) if depth >= min_d => {
                trunc.depth_trunc = true;
                return cached;
            }
            _ => {}
        }
        align_memo.insert(ty_id, TypeMemoState::Visiting);
        let mut sub = TypeTrunc::default();
        let res = match self.types.get(&ty_id) {
            Some(SpirvType::Int { width, .. }) | Some(SpirvType::Float { width }) => {
                (width / 8).clamp(1, 16)
            }
            Some(SpirvType::Bool) => 4,
            Some(SpirvType::Pointer {
                storage_class: StorageClass::PhysicalStorageBuffer,
                ..
            }) => 8,
            Some(SpirvType::Vector { elem_ty, count }) => {
                let esz = self
                    .type_byte_size_memo(*elem_ty, depth + 1, size_memo, align_memo, &mut sub)
                    .max(1);
                let n = if *count == 3 { 4 } else { *count };
                esz.saturating_mul(n).clamp(1, 16)
            }
            Some(SpirvType::Matrix { col_ty, .. }) => {
                self.type_alignment_memo(*col_ty, depth + 1, size_memo, align_memo, &mut sub)
            }
            Some(SpirvType::Array { elem_ty, .. }) => {
                self.type_alignment_memo(*elem_ty, depth + 1, size_memo, align_memo, &mut sub)
            }
            Some(SpirvType::Struct { member_tys, .. }) => member_tys
                .iter()
                .map(|&m| self.type_alignment_memo(m, depth + 1, size_memo, align_memo, &mut sub))
                .max()
                .unwrap_or(4),
            _ => 4,
        };
        if sub.cyclic {
            trunc.cyclic = true;
            align_memo.insert(ty_id, TypeMemoState::Cyclic);
        } else if sub.depth_trunc {
            trunc.depth_trunc = true;
            align_memo.insert(ty_id, TypeMemoState::DepthTrunc(depth, res));
        } else {
            align_memo.insert(ty_id, TypeMemoState::Exact(res));
        }
        res
    }

    /// Compute byte size of a scalar/vector/array/struct type (0 for unsized `RuntimeArray`).
    pub fn type_byte_size(&self, ty_id: u32) -> u32 {
        let mut size_memo = HashMap::new();
        let mut align_memo = HashMap::new();
        let mut trunc = TypeTrunc::default();
        self.type_byte_size_memo(ty_id, 0, &mut size_memo, &mut align_memo, &mut trunc)
    }

    // The JIT allocates nested ray-query arrays as a flat sequence of native records.
    fn is_ray_query_storage(&self, mut ty: u32, depth: u32) -> bool {
        for _ in depth..=64 {
            match self.types.get(&ty) {
                Some(SpirvType::RayQueryKHR) => return true,
                Some(SpirvType::Array { elem_ty, .. }) => ty = *elem_ty,
                _ => return false,
            }
        }
        false
    }

    fn type_byte_size_memo(
        &self,
        ty_id: u32,
        depth: u32,
        size_memo: &mut HashMap<u32, TypeMemoState<u32>>,
        align_memo: &mut HashMap<u32, TypeMemoState<u32>>,
        trunc: &mut TypeTrunc,
    ) -> u32 {
        if depth > 64 {
            trunc.depth_trunc = true;
            return 0;
        }
        match size_memo.get(&ty_id).copied() {
            Some(TypeMemoState::Exact(cached)) => return cached,
            Some(TypeMemoState::Visiting | TypeMemoState::Cyclic) => {
                trunc.cyclic = true;
                return 0;
            }
            Some(TypeMemoState::DepthTrunc(min_d, cached)) if depth >= min_d => {
                trunc.depth_trunc = true;
                return cached;
            }
            _ => {}
        }
        size_memo.insert(ty_id, TypeMemoState::Visiting);
        let mut sub = TypeTrunc::default();
        let res = match self.types.get(&ty_id) {
            Some(SpirvType::Int { width, .. }) | Some(SpirvType::Float { width }) => width / 8,
            Some(SpirvType::Bool) => 4,
            Some(SpirvType::RayQueryKHR) => RAY_QUERY_KHR_STORAGE_BYTES as u32,
            Some(SpirvType::Pointer {
                storage_class: StorageClass::PhysicalStorageBuffer,
                ..
            }) => 8,
            Some(SpirvType::Vector { elem_ty, count }) => self
                .type_byte_size_memo(*elem_ty, depth + 1, size_memo, align_memo, &mut sub)
                .saturating_mul(*count),
            Some(SpirvType::Matrix { col_ty, col_count }) => self
                .type_byte_size_memo(*col_ty, depth + 1, size_memo, align_memo, &mut sub)
                .saturating_mul(*col_count),
            Some(SpirvType::Array {
                elem_ty,
                len_const_id,
                stride,
            }) => {
                // Scalar block layout may pack a struct more tightly than its rounded size.
                let elem_sz = if *stride != 0 && !self.is_ray_query_storage(*elem_ty, depth + 1) {
                    *stride
                } else {
                    (*stride).max(self.type_byte_size_memo(
                        *elem_ty,
                        depth + 1,
                        size_memo,
                        align_memo,
                        &mut sub,
                    ))
                };
                let len = match self.consts.get(len_const_id) {
                    Some(SpirvConst::Scalar { bits, .. }) => *bits as u32,
                    _ => 0,
                };
                elem_sz.saturating_mul(len)
            }
            Some(SpirvType::Struct {
                member_tys,
                member_offsets,
                is_block,
                is_buffer_block,
            }) => {
                let mut max_end = 0u32;
                for (i, &mty) in member_tys.iter().enumerate() {
                    let off = member_offsets.get(i).copied().unwrap_or(0);
                    let end = off.saturating_add(self.type_byte_size_memo(
                        mty,
                        depth + 1,
                        size_memo,
                        align_memo,
                        &mut sub,
                    ));
                    max_end = max_end.max(end);
                }
                if !*is_block && !*is_buffer_block {
                    let align = self
                        .type_alignment_memo(ty_id, depth, size_memo, align_memo, &mut sub)
                        .max(1);
                    max_end.saturating_add(align - 1) & !(align - 1)
                } else {
                    max_end
                }
            }
            _ => 0,
        };
        if sub.cyclic {
            trunc.cyclic = true;
            size_memo.insert(ty_id, TypeMemoState::Cyclic);
        } else if sub.depth_trunc {
            trunc.depth_trunc = true;
            size_memo.insert(ty_id, TypeMemoState::DepthTrunc(depth, res));
        } else {
            size_memo.insert(ty_id, TypeMemoState::Exact(res));
        }
        res
    }

    fn type_scalar_count_memo(
        &self,
        ty_id: u32,
        depth: u32,
        memo: &mut HashMap<u32, TypeMemoState<u64>>,
        trunc: &mut TypeTrunc,
    ) -> u64 {
        if depth > 64 {
            trunc.depth_trunc = true;
            return 0;
        }
        match memo.get(&ty_id).copied() {
            Some(TypeMemoState::Exact(cached)) => return cached,
            Some(TypeMemoState::Visiting | TypeMemoState::Cyclic) => {
                trunc.cyclic = true;
                return 0;
            }
            Some(TypeMemoState::DepthTrunc(min_d, cached)) if depth >= min_d => {
                trunc.depth_trunc = true;
                return cached;
            }
            _ => {}
        }
        memo.insert(ty_id, TypeMemoState::Visiting);
        let mut sub = TypeTrunc::default();
        let res = match self.types.get(&ty_id) {
            Some(SpirvType::Int { .. })
            | Some(SpirvType::Float { .. })
            | Some(SpirvType::Bool)
            | Some(SpirvType::Pointer { .. }) => 1,
            Some(SpirvType::RayQueryKHR) => RAY_QUERY_KHR_STORAGE_SCALARS,
            Some(SpirvType::Vector { elem_ty, count }) => self
                .type_scalar_count_memo(*elem_ty, depth + 1, memo, &mut sub)
                .saturating_mul(*count as u64),
            Some(SpirvType::Matrix { col_ty, col_count }) => self
                .type_scalar_count_memo(*col_ty, depth + 1, memo, &mut sub)
                .saturating_mul(*col_count as u64),
            Some(SpirvType::Array {
                elem_ty,
                len_const_id,
                ..
            }) => {
                let len = self.const_as_u32(*len_const_id).unwrap_or(0).max(1) as u64;
                self.type_scalar_count_memo(*elem_ty, depth + 1, memo, &mut sub)
                    .saturating_mul(len)
            }
            // Count empty `OpTypeStruct {}` as weight 1 so exponential binary diamonds
            // or huge arrays of empty structs cannot bypass `validate_for_jit()`.
            Some(SpirvType::Struct { member_tys, .. }) => member_tys
                .iter()
                .fold(0u64, |acc, &m| {
                    acc.saturating_add(self.type_scalar_count_memo(m, depth + 1, memo, &mut sub))
                })
                .max(1),
            _ => 0,
        };
        if sub.cyclic {
            trunc.cyclic = true;
            memo.insert(ty_id, TypeMemoState::Cyclic);
        } else if sub.depth_trunc {
            trunc.depth_trunc = true;
            memo.insert(ty_id, TypeMemoState::DepthTrunc(depth, res));
        } else {
            memo.insert(ty_id, TypeMemoState::Exact(res));
        }
        res
    }

    pub fn find_entry_point(&self, model: ExecutionModel, name: &str) -> Option<&EntryPoint> {
        self.entry_points
            .iter()
            .find(|ep| ep.model == model && ep.name == name)
    }

    /// Whether a Workgroup variable starts at offset 0 of the workgroup memory, on top of the
    /// other such variables (VK_KHR_workgroup_memory_explicit_layout), instead of owning a range.
    /// Several Block variables always alias, except that `SPV_KHR_untyped_pointers` lets modules
    /// leave out `Aliased` on those that do not.
    pub fn workgroup_var_aliases(&self, var: &SpirvVar) -> bool {
        matches!(
            self.types.get(&var.pointee_ty),
            Some(SpirvType::Struct { is_block: true, .. })
        ) && (var.decorations.aliased || !self.untyped_pointers)
    }

    pub fn const_as_u32(&self, id: u32) -> Option<u32> {
        match self.consts.get(&id)? {
            SpirvConst::Scalar { bits, .. } => Some(*bits as u32),
            SpirvConst::Bool(b) => Some(if *b { 1 } else { 0 }),
            SpirvConst::Null { .. } => Some(0),
            _ => None,
        }
    }

    fn const_as_u64(&self, id: u32) -> Option<u64> {
        // A zero constituent represents a null lane in a folded composite.
        if id == 0 {
            return Some(0);
        }
        match self.consts.get(&id)? {
            SpirvConst::Scalar { ty_id, bits } => Some(match self.types.get(ty_id) {
                Some(SpirvType::Int { width: 8, .. }) => *bits & 0xFF,
                Some(SpirvType::Int { width: 16, .. }) => *bits & 0xFFFF,
                Some(SpirvType::Int { width: 32, .. }) => *bits & 0xFFFF_FFFF,
                _ => *bits,
            }),
            SpirvConst::Bool(b) => Some(if *b { 1 } else { 0 }),
            SpirvConst::Null { .. } | SpirvConst::Undef { .. } => Some(0),
            _ => None,
        }
    }

    fn const_as_i64(&self, id: u32) -> Option<i64> {
        if id == 0 {
            return Some(0);
        }
        match self.consts.get(&id)? {
            SpirvConst::Scalar { ty_id, bits } => Some(match self.types.get(ty_id) {
                Some(SpirvType::Int { width: 8, .. }) => (*bits as i8) as i64,
                Some(SpirvType::Int { width: 16, .. }) => (*bits as i16) as i64,
                Some(SpirvType::Int { width: 32, .. }) => (*bits as i32) as i64,
                _ => *bits as i64,
            }),
            SpirvConst::Bool(b) => Some(if *b { 1 } else { 0 }),
            SpirvConst::Null { .. } | SpirvConst::Undef { .. } => Some(0),
            _ => None,
        }
    }

    fn const_as_f64(&self, id: u32) -> Option<f64> {
        if id == 0 {
            return Some(0.0);
        }
        match self.consts.get(&id)? {
            SpirvConst::Scalar { ty_id, bits } => Some(match self.types.get(ty_id) {
                Some(SpirvType::Float { width: 16 }) => f16_to_f32_bits(*bits as u16) as f64,
                Some(SpirvType::Float { width: 64 }) => f64::from_bits(*bits),
                _ => f32::from_bits(*bits as u32) as f64,
            }),
            SpirvConst::Null { .. } | SpirvConst::Undef { .. } => Some(0.0),
            _ => None,
        }
    }

    fn clone_const_budgeted(&self, c: &SpirvConst, budget: &mut usize) -> Option<SpirvConst> {
        match c {
            SpirvConst::Composite {
                ty_id,
                constituents,
            } => {
                let len = constituents.len();
                if len > *budget {
                    return None;
                }
                let mut copy = Vec::new();
                if copy.try_reserve_exact(len).is_err() {
                    return None;
                }
                copy.extend_from_slice(constituents);
                *budget -= len;
                Some(SpirvConst::Composite {
                    ty_id: *ty_id,
                    constituents: copy,
                })
            }
            other => Some(other.clone()),
        }
    }

    fn composite_len_and_elem_ty(&self, ty_id: u32, idx: usize) -> Option<(usize, u32)> {
        match self.types.get(&ty_id) {
            Some(SpirvType::Vector { elem_ty, count }) => Some((*count as usize, *elem_ty)),
            Some(SpirvType::Matrix { col_ty, col_count }) => Some((*col_count as usize, *col_ty)),
            Some(SpirvType::Array {
                elem_ty,
                len_const_id,
                ..
            }) => Some((self.const_as_u32(*len_const_id)? as usize, *elem_ty)),
            Some(SpirvType::Struct { member_tys, .. }) => {
                Some((member_tys.len(), *member_tys.get(idx)?))
            }
            _ => None,
        }
    }

    /// Pure scalar evaluator shared by scalar `OpSpecConstantOp`s and per-lane
    /// `eval_spec_vector_op` folding. Taking `&self` guarantees failed lane evaluations
    /// cannot mutate `self.consts`, `header.bound`, or budgets.
    fn eval_spec_scalar_op(&self, res_ty: u32, op: Op, args: &[u32]) -> Option<SpirvConst> {
        let res_type = self.types.get(&res_ty)?;
        let res_is_bool = matches!(res_type, SpirvType::Bool);
        let res_is_int = matches!(res_type, SpirvType::Int { .. });
        let res_is_float = matches!(res_type, SpirvType::Float { .. });
        let res_is_f32 = matches!(res_type, SpirvType::Float { width: 32 });
        let res_mask = match res_type {
            SpirvType::Int { width: 8, .. } => 0xFFu64,
            SpirvType::Int { width: 16, .. } | SpirvType::Float { width: 16 } => 0xFFFFu64,
            SpirvType::Int { width: 64, .. } | SpirvType::Float { width: 64 } => u64::MAX,
            _ => 0xFFFF_FFFFu64,
        };
        let make_int = |v: u64| SpirvConst::Scalar {
            ty_id: res_ty,
            bits: v & res_mask,
        };
        let make_float = |v: f64| {
            let bits = match res_type {
                SpirvType::Float { width: 16 } => f64_to_f16_bits(v) as u64,
                SpirvType::Float { width: 64 } => v.to_bits(),
                _ => (v as f32).to_bits() as u64,
            };
            SpirvConst::Scalar {
                ty_id: res_ty,
                bits,
            }
        };

        match op {
            Op::SConvert | Op::UConvert if !args.is_empty() && res_is_int => {
                let v = if op == Op::SConvert {
                    self.const_as_i64(args[0])? as u64
                } else {
                    self.const_as_u64(args[0])?
                };
                Some(make_int(v))
            }
            Op::Bitcast if !args.is_empty() && (res_is_int || res_is_float) => {
                Some(make_int(self.const_as_u64(args[0])?))
            }
            Op::FConvert if !args.is_empty() && res_is_float => {
                Some(make_float(self.const_as_f64(args[0])?))
            }
            Op::QuantizeToF16 if !args.is_empty() && res_is_f32 => {
                let raw_bits = if args[0] == 0 {
                    0u32
                } else {
                    match self.consts.get(&args[0])? {
                        SpirvConst::Scalar { ty_id, bits }
                            if matches!(
                                self.types.get(ty_id),
                                Some(SpirvType::Float { width: 32 })
                            ) =>
                        {
                            *bits as u32
                        }
                        SpirvConst::Null { ty_id } | SpirvConst::Undef { ty_id }
                            if matches!(
                                self.types.get(ty_id),
                                Some(SpirvType::Float { width: 32 })
                            ) =>
                        {
                            0u32
                        }
                        _ => return None,
                    }
                };
                let q = quantize_f32_to_f16_bits(raw_bits);
                Some(SpirvConst::Scalar {
                    ty_id: res_ty,
                    bits: q as u64,
                })
            }
            Op::ConvertFToS if !args.is_empty() && res_is_int => {
                Some(make_int((self.const_as_f64(args[0])? as i64) as u64))
            }
            Op::ConvertFToU if !args.is_empty() && res_is_int => {
                Some(make_int(self.const_as_f64(args[0])? as u64))
            }
            Op::ConvertSToF if !args.is_empty() && res_is_float => {
                let v = self.const_as_i64(args[0])?;
                let bits = match res_type {
                    SpirvType::Float { width: 16 } => f64_to_f16_bits(v as f64) as u64,
                    SpirvType::Float { width: 64 } => (v as f64).to_bits(),
                    _ => (v as f32).to_bits() as u64,
                };
                Some(SpirvConst::Scalar {
                    ty_id: res_ty,
                    bits,
                })
            }
            Op::ConvertUToF if !args.is_empty() && res_is_float => {
                let v = self.const_as_u64(args[0])?;
                let bits = match res_type {
                    SpirvType::Float { width: 16 } => f64_to_f16_bits(v as f64) as u64,
                    SpirvType::Float { width: 64 } => (v as f64).to_bits(),
                    _ => (v as f32).to_bits() as u64,
                };
                Some(SpirvConst::Scalar {
                    ty_id: res_ty,
                    bits,
                })
            }
            Op::SNegate if !args.is_empty() && res_is_int => {
                Some(make_int(self.const_as_i64(args[0])?.wrapping_neg() as u64))
            }
            Op::Not if !args.is_empty() && res_is_int => {
                Some(make_int(!self.const_as_u64(args[0])?))
            }
            Op::LogicalNot if !args.is_empty() && res_is_bool => {
                Some(SpirvConst::Bool(self.const_as_u64(args[0])? == 0))
            }
            Op::FNegate if !args.is_empty() && res_is_float => {
                Some(make_float(-self.const_as_f64(args[0])?))
            }
            Op::IAdd if args.len() >= 2 && res_is_int => Some(make_int(
                self.const_as_u64(args[0])?
                    .wrapping_add(self.const_as_u64(args[1])?),
            )),
            Op::ISub if args.len() >= 2 && res_is_int => Some(make_int(
                self.const_as_u64(args[0])?
                    .wrapping_sub(self.const_as_u64(args[1])?),
            )),
            Op::IMul if args.len() >= 2 && res_is_int => Some(make_int(
                self.const_as_u64(args[0])?
                    .wrapping_mul(self.const_as_u64(args[1])?),
            )),
            Op::UDiv if args.len() >= 2 && res_is_int => {
                let d = self.const_as_u64(args[1])?;
                Some(make_int(
                    self.const_as_u64(args[0])?.checked_div(d).unwrap_or(0),
                ))
            }
            Op::SDiv if args.len() >= 2 && res_is_int => {
                let d = self.const_as_i64(args[1])?;
                Some(make_int(if d == 0 {
                    0
                } else {
                    self.const_as_i64(args[0])?.wrapping_div(d) as u64
                }))
            }
            Op::UMod if args.len() >= 2 && res_is_int => {
                let d = self.const_as_u64(args[1])?;
                Some(make_int(
                    self.const_as_u64(args[0])?.checked_rem(d).unwrap_or(0),
                ))
            }
            Op::SRem if args.len() >= 2 && res_is_int => {
                let d = self.const_as_i64(args[1])?;
                Some(make_int(if d == 0 {
                    0
                } else {
                    self.const_as_i64(args[0])?.wrapping_rem(d) as u64
                }))
            }
            Op::SMod if args.len() >= 2 && res_is_int => {
                let a = self.const_as_i64(args[0])?;
                let b = self.const_as_i64(args[1])?;
                let r = if b == 0 {
                    0
                } else {
                    let rem = a.wrapping_rem(b);
                    if rem != 0 && ((rem < 0) != (b < 0)) {
                        rem.wrapping_add(b)
                    } else {
                        rem
                    }
                };
                Some(make_int(r as u64))
            }
            Op::ShiftLeftLogical if args.len() >= 2 && res_is_int => {
                let sh = (self.const_as_u64(args[1])? & 63) as u32;
                Some(make_int(self.const_as_u64(args[0])?.wrapping_shl(sh)))
            }
            Op::ShiftRightLogical if args.len() >= 2 && res_is_int => {
                let sh = (self.const_as_u64(args[1])? & 63) as u32;
                Some(make_int(self.const_as_u64(args[0])?.wrapping_shr(sh)))
            }
            Op::ShiftRightArithmetic if args.len() >= 2 && res_is_int => {
                let sh = (self.const_as_u64(args[1])? & 63) as u32;
                Some(make_int(self.const_as_i64(args[0])?.wrapping_shr(sh) as u64))
            }
            Op::BitwiseOr if args.len() >= 2 && res_is_int => Some(make_int(
                self.const_as_u64(args[0])? | self.const_as_u64(args[1])?,
            )),
            Op::BitwiseXor if args.len() >= 2 && res_is_int => Some(make_int(
                self.const_as_u64(args[0])? ^ self.const_as_u64(args[1])?,
            )),
            Op::BitwiseAnd if args.len() >= 2 && res_is_int => Some(make_int(
                self.const_as_u64(args[0])? & self.const_as_u64(args[1])?,
            )),
            Op::LogicalOr if args.len() >= 2 && res_is_bool => Some(SpirvConst::Bool(
                (self.const_as_u64(args[0])? != 0) || (self.const_as_u64(args[1])? != 0),
            )),
            Op::LogicalAnd if args.len() >= 2 && res_is_bool => Some(SpirvConst::Bool(
                (self.const_as_u64(args[0])? != 0) && (self.const_as_u64(args[1])? != 0),
            )),
            Op::LogicalEqual
            | Op::LogicalNotEqual
            | Op::IEqual
            | Op::INotEqual
            | Op::ULessThan
            | Op::ULessThanEqual
            | Op::UGreaterThan
            | Op::UGreaterThanEqual
            | Op::SLessThan
            | Op::SLessThanEqual
            | Op::SGreaterThan
            | Op::SGreaterThanEqual
                if args.len() >= 2 && res_is_bool =>
            {
                let cmp = match op {
                    Op::LogicalEqual | Op::IEqual => {
                        self.const_as_u64(args[0])? == self.const_as_u64(args[1])?
                    }
                    Op::LogicalNotEqual | Op::INotEqual => {
                        self.const_as_u64(args[0])? != self.const_as_u64(args[1])?
                    }
                    Op::ULessThan => self.const_as_u64(args[0])? < self.const_as_u64(args[1])?,
                    Op::ULessThanEqual => {
                        self.const_as_u64(args[0])? <= self.const_as_u64(args[1])?
                    }
                    Op::UGreaterThan => self.const_as_u64(args[0])? > self.const_as_u64(args[1])?,
                    Op::UGreaterThanEqual => {
                        self.const_as_u64(args[0])? >= self.const_as_u64(args[1])?
                    }
                    Op::SLessThan => self.const_as_i64(args[0])? < self.const_as_i64(args[1])?,
                    Op::SLessThanEqual => {
                        self.const_as_i64(args[0])? <= self.const_as_i64(args[1])?
                    }
                    Op::SGreaterThan => self.const_as_i64(args[0])? > self.const_as_i64(args[1])?,
                    Op::SGreaterThanEqual => {
                        self.const_as_i64(args[0])? >= self.const_as_i64(args[1])?
                    }
                    _ => return None,
                };
                Some(SpirvConst::Bool(cmp))
            }
            Op::FAdd if args.len() >= 2 && res_is_float => Some(make_float(
                self.const_as_f64(args[0])? + self.const_as_f64(args[1])?,
            )),
            Op::FSub if args.len() >= 2 && res_is_float => Some(make_float(
                self.const_as_f64(args[0])? - self.const_as_f64(args[1])?,
            )),
            Op::FMul if args.len() >= 2 && res_is_float => Some(make_float(
                self.const_as_f64(args[0])? * self.const_as_f64(args[1])?,
            )),
            Op::FDiv if args.len() >= 2 && res_is_float => Some(make_float(
                self.const_as_f64(args[0])? / self.const_as_f64(args[1])?,
            )),
            Op::FRem if args.len() >= 2 && res_is_float => Some(make_float(
                self.const_as_f64(args[0])? % self.const_as_f64(args[1])?,
            )),
            Op::FMod if args.len() >= 2 && res_is_float => {
                let a = self.const_as_f64(args[0])?;
                let b = self.const_as_f64(args[1])?;
                Some(make_float(a - b * (a / b).floor()))
            }
            _ => None,
        }
    }

    /// Folds a component-wise op with a vector result by evaluating all lanes into a
    /// stack array before allocating synthetic output IDs or mutating module state.
    #[allow(clippy::too_many_arguments)]
    fn eval_spec_vector_op(
        &mut self,
        res_ty: u32,
        op: Op,
        args: &[u32],
        constituent_budget: &mut usize,
        next_syn_id: &mut u32,
        syn_id_budget: &mut usize,
    ) -> Option<SpirvConst> {
        let &SpirvType::Vector { elem_ty, count } = self.types.get(&res_ty)? else {
            return None;
        };
        let count_usize = count as usize;
        // Types are not validated yet: reject out-of-range widths and nested vector elements.
        if !(2..=4).contains(&count)
            || matches!(self.types.get(&elem_ty), Some(SpirvType::Vector { .. }))
            || count_usize > *constituent_budget
            || count_usize > *syn_id_budget
        {
            return None;
        }
        let end = next_syn_id.checked_add(count)?;
        if args.is_empty() || args.len() > 2 {
            return None;
        }
        let mut lanes: [Option<SpirvConst>; 4] = [None, None, None, None];
        for (i, slot) in lanes[..count_usize].iter_mut().enumerate() {
            let mut lane_args = [0u32; 2];
            let lane_args = &mut lane_args[..args.len()];
            for (lane_arg, &id) in lane_args.iter_mut().zip(args) {
                *lane_arg = match self.consts.get(&id)? {
                    SpirvConst::Composite { constituents, .. }
                        if constituents.len() == count_usize =>
                    {
                        constituents[i]
                    }
                    SpirvConst::Null { ty_id } | SpirvConst::Undef { ty_id }
                        if matches!(
                            self.types.get(ty_id),
                            Some(SpirvType::Vector { count: c, .. }) if *c == count
                        ) =>
                    {
                        0
                    }
                    _ => return None,
                };
            }
            *slot = Some(self.eval_spec_scalar_op(elem_ty, op, lane_args)?);
        }
        // All lanes succeeded: atomically commit the `count` synthetic output constants.
        let mut constituents = Vec::with_capacity(count_usize);
        for (id, lane) in (*next_syn_id..end).zip(lanes.into_iter().take(count_usize)) {
            if let Some(c) = lane {
                self.consts.insert(id, c);
                constituents.push(id);
            }
        }
        *next_syn_id = end;
        self.header.bound = self.header.bound.max(end);
        *syn_id_budget -= count_usize;
        *constituent_budget -= count_usize;
        Some(SpirvConst::Composite {
            ty_id: res_ty,
            constituents,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_spec_composite(
        &mut self,
        comp_id: u32,
        obj_id: u32,
        expected_ty: u32,
        indices: &[u32],
        depth: u32,
        bool_ty: Option<u32>,
        budget: &mut usize,
        next_syn_id: &mut u32,
        syn_id_budget: &mut usize,
    ) -> Option<SpirvConst> {
        const MAX_SPEC_COMPOSITE_LEN: usize = 65536;
        if depth > 64 || indices.is_empty() {
            return None;
        }
        let idx = indices[0] as usize;
        let (expected_len, child_ty) = self.composite_len_and_elem_ty(expected_ty, idx)?;
        if idx >= expected_len
            || expected_len == 0
            || expected_len > MAX_SPEC_COMPOSITE_LEN
            || expected_len > *budget
        {
            return None;
        }
        let mut next = Vec::new();
        if comp_id == 0 {
            if next.try_reserve_exact(expected_len).is_err() {
                return None;
            }
            next.resize(expected_len, 0u32);
            *budget -= expected_len;
        } else {
            match self.consts.get(&comp_id) {
                Some(SpirvConst::Composite {
                    ty_id,
                    constituents,
                }) if *ty_id == expected_ty && constituents.len() == expected_len => {
                    if next.try_reserve_exact(expected_len).is_err() {
                        return None;
                    }
                    next.extend_from_slice(constituents);
                    *budget -= expected_len;
                }
                Some(SpirvConst::Null { ty_id } | SpirvConst::Undef { ty_id })
                    if *ty_id == expected_ty =>
                {
                    if next.try_reserve_exact(expected_len).is_err() {
                        return None;
                    }
                    next.resize(expected_len, 0u32);
                    *budget -= expected_len;
                }
                _ => return None,
            }
        }
        if indices.len() == 1 {
            if self.consts.get(&obj_id).and_then(|c| c.ty_id(bool_ty)) != Some(child_ty) {
                return None;
            }
            next[idx] = obj_id;
        } else {
            let child_comp_id = next[idx];
            let updated_child = self.insert_spec_composite(
                child_comp_id,
                obj_id,
                child_ty,
                &indices[1..],
                depth + 1,
                bool_ty,
                budget,
                next_syn_id,
                syn_id_budget,
            )?;
            if *syn_id_budget == 0 || *next_syn_id == u32::MAX {
                return None;
            }
            let syn_id = *next_syn_id;
            *next_syn_id = syn_id.saturating_add(1);
            *syn_id_budget -= 1;
            self.header.bound = self.header.bound.max(*next_syn_id);
            self.consts.insert(syn_id, updated_child);
            next[idx] = syn_id;
        }
        Some(SpirvConst::Composite {
            ty_id: expected_ty,
            constituents: next,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_spec_constant_op(
        &mut self,
        res_ty: u32,
        raw_op: u32,
        args: &[u32],
        bool_ty: Option<u32>,
        constituent_budget: &mut usize,
        next_syn_id: &mut u32,
        syn_id_budget: &mut usize,
    ) -> Option<SpirvConst> {
        let op = Op::from_u16(raw_op as u16)?;
        if matches!(self.types.get(&res_ty), Some(SpirvType::Vector { .. }))
            && matches!(
                op,
                Op::SConvert
                    | Op::UConvert
                    | Op::FConvert
                    | Op::QuantizeToF16
                    | Op::SNegate
                    | Op::Not
                    | Op::LogicalNot
                    | Op::IAdd
                    | Op::ISub
                    | Op::IMul
                    | Op::UDiv
                    | Op::SDiv
                    | Op::UMod
                    | Op::SRem
                    | Op::SMod
                    | Op::ShiftLeftLogical
                    | Op::ShiftRightLogical
                    | Op::ShiftRightArithmetic
                    | Op::BitwiseOr
                    | Op::BitwiseXor
                    | Op::BitwiseAnd
                    | Op::LogicalOr
                    | Op::LogicalAnd
                    | Op::LogicalEqual
                    | Op::LogicalNotEqual
                    | Op::IEqual
                    | Op::INotEqual
                    | Op::ULessThan
                    | Op::ULessThanEqual
                    | Op::UGreaterThan
                    | Op::UGreaterThanEqual
                    | Op::SLessThan
                    | Op::SLessThanEqual
                    | Op::SGreaterThan
                    | Op::SGreaterThanEqual
            )
        {
            return self.eval_spec_vector_op(
                res_ty,
                op,
                args,
                constituent_budget,
                next_syn_id,
                syn_id_budget,
            );
        }
        let res_is_bool = matches!(self.types.get(&res_ty), Some(SpirvType::Bool));

        match op {
            Op::CompositeExtract if args.len() >= 2 => {
                let mut cur = self.consts.get(&args[0])?;
                for &idx in &args[1..] {
                    match cur {
                        SpirvConst::Composite { constituents, .. } => {
                            let cid = *constituents.get(idx as usize)?;
                            if cid == 0 {
                                return Some(if res_is_bool {
                                    SpirvConst::Bool(false)
                                } else {
                                    SpirvConst::Null { ty_id: res_ty }
                                });
                            }
                            cur = self.consts.get(&cid)?;
                        }
                        SpirvConst::Null { .. } | SpirvConst::Undef { .. } => {
                            return Some(if res_is_bool {
                                SpirvConst::Bool(false)
                            } else {
                                SpirvConst::Null { ty_id: res_ty }
                            });
                        }
                        _ => return None,
                    }
                }
                if cur.ty_id(bool_ty) != Some(res_ty) {
                    return None;
                }
                self.clone_const_budgeted(cur, constituent_budget)
            }
            Op::CompositeInsert if args.len() >= 3 => {
                let obj_id = args[0];
                let comp_id = args[1];
                self.insert_spec_composite(
                    comp_id,
                    obj_id,
                    res_ty,
                    &args[2..],
                    0,
                    bool_ty,
                    constituent_budget,
                    next_syn_id,
                    syn_id_budget,
                )
            }
            Op::VectorShuffle if args.len() >= 3 => {
                let out_len = args.len() - 2;
                if out_len > 16 || out_len > *constituent_budget {
                    return None;
                }
                enum VecRef<'a> {
                    Slice(&'a [u32]),
                    Zeros(usize),
                }
                impl<'a> VecRef<'a> {
                    fn len(&self) -> usize {
                        match self {
                            Self::Slice(s) => s.len(),
                            Self::Zeros(n) => *n,
                        }
                    }
                    fn get(&self, idx: usize) -> Option<u32> {
                        match self {
                            Self::Slice(s) => s.get(idx).copied(),
                            Self::Zeros(n) => (idx < *n).then_some(0),
                        }
                    }
                    fn first_nonzero(&self) -> Option<u32> {
                        match self {
                            Self::Slice(s) => s.iter().copied().find(|&id| id != 0),
                            Self::Zeros(_) => None,
                        }
                    }
                }
                let vec_constituents = |id: u32| -> Option<VecRef<'_>> {
                    match self.consts.get(&id) {
                        Some(SpirvConst::Composite {
                            ty_id,
                            constituents,
                        }) if constituents.len() <= 16
                            && matches!(self.types.get(ty_id), Some(SpirvType::Vector { .. })) =>
                        {
                            Some(VecRef::Slice(constituents.as_slice()))
                        }
                        Some(SpirvConst::Null { ty_id } | SpirvConst::Undef { ty_id }) => {
                            match self.types.get(ty_id) {
                                Some(SpirvType::Vector { count, .. }) if *count <= 16 => {
                                    Some(VecRef::Zeros(*count as usize))
                                }
                                _ => None,
                            }
                        }
                        _ => None,
                    }
                };
                let c1 = vec_constituents(args[0])?;
                let c2 = vec_constituents(args[1])?;
                *constituent_budget -= out_len;
                let n1 = c1.len();
                let fallback = c1
                    .first_nonzero()
                    .or_else(|| c2.first_nonzero())
                    .unwrap_or(0);
                let mut out = Vec::with_capacity(out_len);
                for &sel in &args[2..] {
                    if sel == u32::MAX {
                        out.push(fallback);
                        continue;
                    }
                    let s = sel as usize;
                    if s < n1 {
                        out.push(c1.get(s)?);
                    } else if s - n1 < c2.len() {
                        out.push(c2.get(s - n1)?);
                    } else {
                        out.push(fallback);
                    }
                }
                Some(SpirvConst::Composite {
                    ty_id: res_ty,
                    constituents: out,
                })
            }
            Op::Select if args.len() >= 3 => {
                let vec_mask: Option<Option<&[u32]>> = match self.consts.get(&args[0]) {
                    Some(SpirvConst::Composite {
                        ty_id,
                        constituents,
                    }) if matches!(self.types.get(ty_id), Some(SpirvType::Vector { .. })) => {
                        Some(Some(constituents.as_slice()))
                    }
                    Some(SpirvConst::Null { ty_id } | SpirvConst::Undef { ty_id })
                        if matches!(self.types.get(ty_id), Some(SpirvType::Vector { .. })) =>
                    {
                        Some(None)
                    }
                    _ => None,
                };
                if let Some(mask_opt) = vec_mask {
                    let SpirvType::Vector { count, .. } = *self.types.get(&res_ty)? else {
                        return None;
                    };
                    let count_usize = count as usize;
                    if !(2..=4).contains(&count) || count_usize > *constituent_budget {
                        return None;
                    }
                    if let Some(mask) = mask_opt {
                        if mask.len() != count_usize {
                            return None;
                        }
                    } else if let Some(SpirvConst::Null { ty_id } | SpirvConst::Undef { ty_id }) =
                        self.consts.get(&args[0])
                    {
                        if !matches!(
                            self.types.get(ty_id),
                            Some(SpirvType::Vector { count: c, .. }) if *c == count
                        ) {
                            return None;
                        }
                    }
                    // Validate BOTH true and false vector operands upfront regardless of mask bits.
                    let get_vec_lane = |arg_id: u32| -> Option<Option<&[u32]>> {
                        match self.consts.get(&arg_id)? {
                            SpirvConst::Composite {
                                ty_id,
                                constituents,
                            } if *ty_id == res_ty && constituents.len() == count_usize => {
                                Some(Some(constituents.as_slice()))
                            }
                            SpirvConst::Null { ty_id } | SpirvConst::Undef { ty_id }
                                if *ty_id == res_ty =>
                            {
                                Some(None)
                            }
                            _ => None,
                        }
                    };
                    let true_lanes = get_vec_lane(args[1])?;
                    let false_lanes = get_vec_lane(args[2])?;
                    let mut constituents = Vec::with_capacity(count_usize);
                    for i in 0..count_usize {
                        let take_true = match mask_opt {
                            Some(mask) => mask[i] != 0 && self.const_as_u64(mask[i])? != 0,
                            None => false,
                        };
                        let lanes = if take_true { true_lanes } else { false_lanes };
                        constituents.push(lanes.map_or(0, |s| s[i]));
                    }
                    *constituent_budget -= count_usize;
                    return Some(SpirvConst::Composite {
                        ty_id: res_ty,
                        constituents,
                    });
                }
                let cond = self.const_as_u64(args[0])? != 0;
                let chosen = if cond { args[1] } else { args[2] };
                let c = self.consts.get(&chosen)?;
                if c.ty_id(bool_ty) != Some(res_ty) {
                    return None;
                }
                self.clone_const_budgeted(c, constituent_budget)
            }
            _ => self.eval_spec_scalar_op(res_ty, op, args),
        }
    }

    /// Structural pre-compile validation pass run once before Cranelift lowering.
    /// Rejects cyclic types/constants, invalid vector widths, excessive local/LDS
    /// allocations, reserved IDs (`0` / `u32::MAX`), and malformed CFGs with zero
    /// runtime cost.
    pub fn validate_for_jit(&self) -> Result<(), SpirvValidationError> {
        const MAX_TYPE_DEPTH: u32 = 64;
        const MAX_LOCAL_VAR_BYTES: u64 = 4 * 1024 * 1024;
        const MAX_LOCAL_SCALARS: u64 = 131_072;
        const MAX_LDS_BYTES: u64 = 256 * 1024;

        const MAX_VALID_SPIRV_ID: u32 = u32::MAX - 65_536;
        let check_id = |id: u32| -> Result<(), SpirvValidationError> {
            if id == 0 || id >= MAX_VALID_SPIRV_ID {
                return Err(SpirvValidationError::InvalidId(id));
            }
            Ok(())
        };

        if self.header.bound >= MAX_VALID_SPIRV_ID {
            return Err(SpirvValidationError::InvalidId(self.header.bound));
        }

        // 1. Validate IDs & vector/matrix component bounds (prevents tex_scratch_slot stack overflow).
        // Per Vulkan SPIR-V §2.16.1, OpTypeVector component count and OpTypeMatrix column count
        // must be 2, 3, or 4.
        const MAX_VEC_COUNT: u32 = 4;
        for (&tid, ty) in &self.types {
            check_id(tid)?;
            match ty {
                SpirvType::Vector { count, .. } if *count < 2 || *count > MAX_VEC_COUNT => {
                    return Err(SpirvValidationError::InvalidVectorCount {
                        ty_id: tid,
                        count: *count,
                    });
                }
                SpirvType::Matrix { col_count, .. }
                    if *col_count < 2 || *col_count > MAX_VEC_COUNT =>
                {
                    return Err(SpirvValidationError::InvalidMatrixCount {
                        ty_id: tid,
                        count: *col_count,
                    });
                }
                _ => {}
            }
        }
        for &cid in self.consts.keys() {
            check_id(cid)?;
        }

        // 2. Acyclic type graph & exact bounded subtree height (prevents DAG depth bypass
        //    and `size_memo`/`scalar_memo` zero-poisoning at depth >= 64).
        #[derive(Copy, Clone)]
        enum DfsState {
            Visiting,
            Done(u32),
        }
        let mut ty_state: HashMap<u32, DfsState> = HashMap::with_capacity(self.types.len());
        fn dfs_type(
            types: &HashMap<u32, SpirvType>,
            tid: u32,
            depth: u32,
            state: &mut HashMap<u32, DfsState>,
        ) -> Result<u32, SpirvValidationError> {
            if depth > MAX_TYPE_DEPTH {
                return Err(SpirvValidationError::TypeNestingTooDeep(tid));
            }
            match state.get(&tid).copied() {
                Some(DfsState::Done(h)) => {
                    if depth.saturating_add(h) > MAX_TYPE_DEPTH {
                        return Err(SpirvValidationError::TypeNestingTooDeep(tid));
                    }
                    return Ok(h);
                }
                Some(DfsState::Visiting) => return Err(SpirvValidationError::CyclicType(tid)),
                None => {}
            }
            state.insert(tid, DfsState::Visiting);
            let mut max_h = 0u32;
            let Some(ty) = types.get(&tid) else {
                return Err(SpirvValidationError::UndefinedType(tid));
            };
            match ty {
                SpirvType::Vector { elem_ty, .. } => {
                    if !matches!(
                        types.get(elem_ty),
                        Some(SpirvType::Bool | SpirvType::Int { .. } | SpirvType::Float { .. })
                    ) {
                        return Err(SpirvValidationError::InvalidType(tid));
                    }
                    let ch = dfs_type(types, *elem_ty, depth + 1, state)?;
                    max_h = max_h.max(ch.saturating_add(1));
                }
                SpirvType::Array { elem_ty, .. } | SpirvType::RuntimeArray { elem_ty, .. } => {
                    let ch = dfs_type(types, *elem_ty, depth + 1, state)?;
                    max_h = max_h.max(ch.saturating_add(1));
                }
                SpirvType::Matrix { col_ty, .. } => {
                    let valid_col = matches!(
                        types.get(col_ty),
                        Some(SpirvType::Vector { elem_ty, .. })
                            if matches!(types.get(elem_ty), Some(SpirvType::Float { .. }))
                    );
                    if !valid_col {
                        return Err(SpirvValidationError::InvalidType(tid));
                    }
                    let ch = dfs_type(types, *col_ty, depth + 1, state)?;
                    max_h = max_h.max(ch.saturating_add(1));
                }
                SpirvType::Struct { member_tys, .. } => {
                    for &mty in member_tys {
                        let ch = dfs_type(types, mty, depth + 1, state)?;
                        max_h = max_h.max(ch.saturating_add(1));
                    }
                }
                SpirvType::SampledImage { image_ty } => {
                    if !matches!(types.get(image_ty), Some(SpirvType::Image { .. })) {
                        return Err(SpirvValidationError::InvalidType(tid));
                    }
                    let ch = dfs_type(types, *image_ty, depth + 1, state)?;
                    max_h = max_h.max(ch.saturating_add(1));
                }
                SpirvType::Image { sampled_ty, .. } => {
                    let ch = dfs_type(types, *sampled_ty, depth + 1, state)?;
                    max_h = max_h.max(ch.saturating_add(1));
                }
                SpirvType::Pointer { pointee_ty, .. } => {
                    // Pointer types may legally form self-referential physical storage structs
                    // (e.g. linked lists via BDA), so verify existence without recursing.
                    // An untyped pointer has no pointee to verify.
                    if *pointee_ty != untyped::UNTYPED_POINTEE && !types.contains_key(pointee_ty) {
                        return Err(SpirvValidationError::UndefinedType(*pointee_ty));
                    }
                }
                SpirvType::Function { ret_ty, param_tys } => {
                    if !types.contains_key(ret_ty) {
                        return Err(SpirvValidationError::UndefinedType(*ret_ty));
                    }
                    for &pty in param_tys {
                        if !types.contains_key(&pty) {
                            return Err(SpirvValidationError::UndefinedType(pty));
                        }
                    }
                }
                _ => {}
            }
            if depth.saturating_add(max_h) > MAX_TYPE_DEPTH {
                return Err(SpirvValidationError::TypeNestingTooDeep(tid));
            }
            state.insert(tid, DfsState::Done(max_h));
            Ok(max_h)
        }
        for (&tid, ty) in &self.types {
            // S6: Validate scalar bit widths up front so width==0 or unsupported widths
            // can never trigger division-by-zero or shift overflow in layout/JIT lowering.
            match ty {
                SpirvType::Int { width, .. } if !matches!(*width, 8 | 16 | 32 | 64) => {
                    return Err(SpirvValidationError::InvalidScalarWidth(tid, *width));
                }
                SpirvType::Float { width } if !matches!(*width, 16 | 32 | 64) => {
                    return Err(SpirvValidationError::InvalidScalarWidth(tid, *width));
                }
                _ => {}
            }
            dfs_type(&self.types, tid, 0, &mut ty_state)?;
        }

        // 3. Acyclic constant composite graph & exact bounded subtree height.
        let mut c_state: HashMap<u32, DfsState> = HashMap::with_capacity(self.consts.len());
        fn dfs_const(
            consts: &HashMap<u32, SpirvConst>,
            cid: u32,
            depth: u32,
            state: &mut HashMap<u32, DfsState>,
        ) -> Result<u32, SpirvValidationError> {
            if depth > MAX_TYPE_DEPTH {
                return Err(SpirvValidationError::CyclicConstant(cid));
            }
            match state.get(&cid).copied() {
                Some(DfsState::Done(h)) => {
                    if depth.saturating_add(h) > MAX_TYPE_DEPTH {
                        return Err(SpirvValidationError::CyclicConstant(cid));
                    }
                    return Ok(h);
                }
                Some(DfsState::Visiting) => return Err(SpirvValidationError::CyclicConstant(cid)),
                None => {}
            }
            state.insert(cid, DfsState::Visiting);
            let mut max_h = 0u32;
            if let Some(SpirvConst::Composite { constituents, .. }) = consts.get(&cid) {
                for &sub in constituents {
                    if sub != 0 {
                        let ch = dfs_const(consts, sub, depth + 1, state)?;
                        max_h = max_h.max(ch.saturating_add(1));
                    }
                }
            }
            if depth.saturating_add(max_h) > MAX_TYPE_DEPTH {
                return Err(SpirvValidationError::CyclicConstant(cid));
            }
            state.insert(cid, DfsState::Done(max_h));
            Ok(max_h)
        }
        for &cid in self.consts.keys() {
            dfs_const(&self.consts, cid, 0, &mut c_state)?;
        }

        // 4. Bounded Workgroup, Private, Buffer, and ConstantNull/Undef byte/scalar budgets.
        const MAX_BUFFER_SCALARS: u64 = 262_144;
        let mut size_memo = HashMap::with_capacity(self.types.len());
        let mut align_memo = HashMap::with_capacity(self.types.len());
        let mut scalar_memo = HashMap::with_capacity(self.types.len());
        let mut max_block_lds: u64 = 0;
        let mut non_block_lds: u64 = 0;
        let mut max_block_lds_scalars: u64 = 0;
        let mut non_block_lds_scalars: u64 = 0;
        let mut total_private: u64 = 0;
        let mut total_private_scalars: u64 = 0;
        let mut comp_const_memo: HashMap<u32, u64> = HashMap::new();
        fn composite_const_scalars(
            module: &SpirvModule,
            cid: u32,
            depth: u32,
            scalar_memo: &mut HashMap<u32, TypeMemoState<u64>>,
            memo: &mut HashMap<u32, u64>,
        ) -> u64 {
            if depth > 64 {
                return u64::MAX;
            }
            if let Some(&n) = memo.get(&cid) {
                return n;
            }
            let n = match module.consts.get(&cid) {
                Some(SpirvConst::Composite {
                    ty_id,
                    constituents,
                }) => {
                    let mut total = 0u64;
                    for (i, &e) in constituents.iter().enumerate() {
                        let sub_n = if e == 0 {
                            if let Some((_, slot_ty)) = module.composite_len_and_elem_ty(*ty_id, i)
                            {
                                let mut trunc = TypeTrunc::default();
                                let sc = module.type_scalar_count_memo(
                                    slot_ty,
                                    0,
                                    scalar_memo,
                                    &mut trunc,
                                );
                                if trunc.any() {
                                    u64::MAX
                                } else {
                                    sc.max(1)
                                }
                            } else {
                                1
                            }
                        } else {
                            match module.consts.get(&e) {
                                Some(
                                    SpirvConst::Null { ty_id: nt }
                                    | SpirvConst::Undef { ty_id: nt },
                                ) => {
                                    let mut trunc = TypeTrunc::default();
                                    let sc = module.type_scalar_count_memo(
                                        *nt,
                                        0,
                                        scalar_memo,
                                        &mut trunc,
                                    );
                                    if trunc.any() {
                                        u64::MAX
                                    } else {
                                        sc.max(1)
                                    }
                                }
                                Some(SpirvConst::Composite { .. }) => {
                                    composite_const_scalars(module, e, depth + 1, scalar_memo, memo)
                                }
                                _ => 1,
                            }
                        };
                        total = total.saturating_add(sub_n);
                    }
                    total.max(1)
                }
                _ => 1,
            };
            memo.insert(cid, n);
            n
        }
        let bool_ty = self
            .types
            .iter()
            .find_map(|(&id, t)| matches!(t, SpirvType::Bool).then_some(id));
        for (&cid, c) in &self.consts {
            if let Some(tid) = c.ty_id(None) {
                if !self.types.contains_key(&tid) {
                    return Err(SpirvValidationError::UndefinedType(tid));
                }
            }
            match c {
                SpirvConst::Scalar { ty_id, .. } => {
                    if !matches!(
                        self.types.get(ty_id),
                        Some(SpirvType::Int { .. } | SpirvType::Float { .. })
                    ) {
                        return Err(SpirvValidationError::InvalidType(*ty_id));
                    }
                }
                SpirvConst::Null { ty_id } | SpirvConst::Undef { ty_id } => {
                    let mut trunc = TypeTrunc::default();
                    let sc = self.type_scalar_count_memo(*ty_id, 0, &mut scalar_memo, &mut trunc);
                    if trunc.any() || sc > MAX_LOCAL_SCALARS {
                        return Err(SpirvValidationError::LocalMemoryTooLarge(sc));
                    }
                }
                SpirvConst::Composite {
                    ty_id,
                    constituents,
                } => {
                    let expected_len = match self.types.get(ty_id) {
                        Some(SpirvType::Vector { count, .. }) => Some(*count as usize),
                        Some(SpirvType::Matrix { col_count, .. }) => Some(*col_count as usize),
                        Some(SpirvType::Array { len_const_id, .. }) => {
                            self.const_as_u32(*len_const_id).map(|n| n as usize)
                        }
                        Some(SpirvType::Struct { member_tys, .. }) => Some(member_tys.len()),
                        _ => None,
                    };
                    if expected_len != Some(constituents.len()) {
                        return Err(SpirvValidationError::InvalidCompositeConstant(cid));
                    }
                    for (i, &e) in constituents.iter().enumerate() {
                        if e == 0 {
                            continue;
                        }
                        let Some((_, expected_slot_ty)) = self.composite_len_and_elem_ty(*ty_id, i)
                        else {
                            return Err(SpirvValidationError::InvalidCompositeConstant(cid));
                        };
                        let Some(elem_c) = self.consts.get(&e) else {
                            return Err(SpirvValidationError::InvalidCompositeConstant(cid));
                        };
                        if elem_c.ty_id(bool_ty) != Some(expected_slot_ty) {
                            return Err(SpirvValidationError::InvalidCompositeConstant(cid));
                        }
                    }
                    let mut trunc = TypeTrunc::default();
                    let sc = self.type_scalar_count_memo(*ty_id, 0, &mut scalar_memo, &mut trunc);
                    let expanded = composite_const_scalars(
                        self,
                        cid,
                        0,
                        &mut scalar_memo,
                        &mut comp_const_memo,
                    );
                    if trunc.any() || sc > MAX_LOCAL_SCALARS || expanded > MAX_LOCAL_SCALARS {
                        return Err(SpirvValidationError::LocalMemoryTooLarge(sc.max(expanded)));
                    }
                }
                _ => {}
            }
        }
        let check_var_initializer = |var_id: u32,
                                     pointee: u32,
                                     init_opt: Option<u32>|
         -> Result<(), SpirvValidationError> {
            let Some(init_id) = init_opt else {
                return Ok(());
            };
            if let Some(c) = self.consts.get(&init_id) {
                let c_ty = c.ty_id(bool_ty);
                let ok = c_ty == Some(pointee)
                    || matches!(
                        (
                            c_ty.and_then(|t| self.types.get(&t)),
                            self.types.get(&pointee),
                        ),
                        (
                            Some(SpirvType::Pointer {
                                storage_class: sc1,
                                pointee_ty: pt1,
                            }),
                            Some(SpirvType::Pointer {
                                storage_class: sc2,
                                pointee_ty: pt2,
                            }),
                        ) if sc1 == sc2
                            && (pt1 == pt2
                                || (*pt2 == untyped::UNTYPED_POINTEE && self.untyped_pointers))
                    );
                if !ok {
                    return Err(SpirvValidationError::TypeMismatch {
                        op: Op::Variable,
                        id: var_id,
                    });
                }
                return Ok(());
            }
            if let Some(init_gv) = self.global_vars.get(&init_id) {
                let ok = init_gv.ptr_ty == pointee
                    || matches!(
                        (self.types.get(&init_gv.ptr_ty), self.types.get(&pointee)),
                        (
                            Some(SpirvType::Pointer {
                                storage_class: sc1,
                                pointee_ty: pt1,
                            }),
                            Some(SpirvType::Pointer {
                                storage_class: sc2,
                                pointee_ty: pt2,
                            }),
                        ) if sc1 == sc2
                            && (pt1 == pt2
                                || (*pt2 == untyped::UNTYPED_POINTEE && self.untyped_pointers))
                    );
                if !ok {
                    return Err(SpirvValidationError::TypeMismatch {
                        op: Op::Variable,
                        id: var_id,
                    });
                }
                return Ok(());
            }
            Err(SpirvValidationError::TypeMismatch {
                op: Op::Variable,
                id: var_id,
            })
        };
        for (&gid, gv) in &self.global_vars {
            check_id(gid)?;
            // Not the pointee of `ptr_ty`, which an untyped variable does not have.
            let pointee = match self.types.get(&gv.ptr_ty) {
                Some(SpirvType::Pointer { .. }) => gv.pointee_ty,
                _ => return Err(SpirvValidationError::InvalidType(gv.ptr_ty)),
            };
            check_var_initializer(gid, pointee, gv.initializer)?;
            match gv.storage_class {
                StorageClass::Workgroup => {
                    let mut trunc = TypeTrunc::default();
                    let sz = self.type_byte_size_memo(
                        pointee,
                        0,
                        &mut size_memo,
                        &mut align_memo,
                        &mut trunc,
                    ) as u64;
                    let is_block_struct = self.workgroup_var_aliases(gv);
                    if is_block_struct {
                        max_block_lds = max_block_lds.max(sz);
                    } else {
                        non_block_lds = non_block_lds.saturating_add(sz);
                    }
                    let total_lds = max_block_lds.saturating_add(non_block_lds);
                    if trunc.any() || total_lds > MAX_LDS_BYTES {
                        return Err(SpirvValidationError::WorkgroupMemoryTooLarge(total_lds));
                    }
                    let mut sc_trunc = TypeTrunc::default();
                    let sc =
                        self.type_scalar_count_memo(pointee, 0, &mut scalar_memo, &mut sc_trunc);
                    if is_block_struct {
                        max_block_lds_scalars = max_block_lds_scalars.max(sc);
                    } else {
                        non_block_lds_scalars = non_block_lds_scalars.saturating_add(sc);
                    }
                    let total_lds_scalars =
                        max_block_lds_scalars.saturating_add(non_block_lds_scalars);
                    if sc_trunc.any() || total_lds_scalars > MAX_LDS_BYTES {
                        return Err(SpirvValidationError::WorkgroupMemoryTooLarge(
                            total_lds_scalars,
                        ));
                    }
                }
                StorageClass::Private => {
                    let mut trunc = TypeTrunc::default();
                    let sz = self.type_byte_size_memo(
                        pointee,
                        0,
                        &mut size_memo,
                        &mut align_memo,
                        &mut trunc,
                    ) as u64;
                    total_private = total_private.saturating_add(sz);
                    if trunc.any() || total_private > MAX_LOCAL_VAR_BYTES {
                        return Err(SpirvValidationError::LocalMemoryTooLarge(total_private));
                    }
                    let mut sc_trunc = TypeTrunc::default();
                    let sc =
                        self.type_scalar_count_memo(pointee, 0, &mut scalar_memo, &mut sc_trunc);
                    total_private_scalars = total_private_scalars.saturating_add(sc);
                    if sc_trunc.any() || total_private_scalars > MAX_LOCAL_SCALARS {
                        return Err(SpirvValidationError::LocalMemoryTooLarge(
                            total_private_scalars,
                        ));
                    }
                }
                StorageClass::StorageBuffer
                | StorageClass::Uniform
                | StorageClass::PushConstant => {
                    // Unwrap outer descriptor array (bindless StorageBuffer/Uniform array)
                    // so large fixed-size descriptor arrays (e.g. up to 500_000 runtime-array blocks)
                    // check the inner block scalar count instead of multiplying by descriptor count.
                    let block_ty = if matches!(
                        gv.storage_class,
                        StorageClass::StorageBuffer | StorageClass::Uniform
                    ) {
                        match self.types.get(&pointee) {
                            Some(SpirvType::Array { elem_ty, .. })
                            | Some(SpirvType::RuntimeArray { elem_ty, .. }) => *elem_ty,
                            _ => pointee,
                        }
                    } else {
                        pointee
                    };
                    let mut sc_trunc = TypeTrunc::default();
                    let sc =
                        self.type_scalar_count_memo(block_ty, 0, &mut scalar_memo, &mut sc_trunc);
                    if sc_trunc.any() || sc > MAX_BUFFER_SCALARS {
                        return Err(SpirvValidationError::LocalMemoryTooLarge(sc));
                    }
                }
                StorageClass::Input | StorageClass::Output => {
                    let mut sc_trunc = TypeTrunc::default();
                    let sc =
                        self.type_scalar_count_memo(pointee, 0, &mut scalar_memo, &mut sc_trunc);
                    if sc_trunc.any() || sc > MAX_LOCAL_SCALARS {
                        return Err(SpirvValidationError::LocalMemoryTooLarge(sc));
                    }
                }
                _ => {}
            }
        }

        // 5. Function local variable budgets, param/return/Phi type budgets, CFG validity,
        //    and operand-vs-opcode type-kind consistency.
        #[derive(Copy, Clone, PartialEq, Eq)]
        enum ScalarKind {
            Bool,
            Int(u32),
            Float(u32),
        }
        fn scalar_kind(types: &HashMap<u32, SpirvType>, ty_id: u32) -> Option<(ScalarKind, u32)> {
            match types.get(&ty_id)? {
                SpirvType::Bool => Some((ScalarKind::Bool, 1)),
                SpirvType::Int { width, .. } => Some((ScalarKind::Int(*width), 1)),
                SpirvType::Float { width } => Some((ScalarKind::Float(*width), 1)),
                SpirvType::Vector { elem_ty, count } => {
                    let (k, _) = scalar_kind(types, *elem_ty)?;
                    Some((k, *count))
                }
                SpirvType::Matrix { col_ty, col_count } => {
                    let (k, rows) = scalar_kind(types, *col_ty)?;
                    Some((k, rows.saturating_mul(*col_count)))
                }
                _ => None,
            }
        }
        let mut seen_def_ids: HashSet<u32> = HashSet::new();
        for &cid in self.consts.keys() {
            seen_def_ids.insert(cid);
        }
        for &gid in self.global_vars.keys() {
            if !seen_def_ids.insert(gid) {
                return Err(SpirvValidationError::DuplicateId(gid));
            }
        }
        let mut func_ids: Vec<u32> = self.functions.keys().copied().collect();
        func_ids.sort_unstable();
        for fid in func_ids {
            let Some(func) = self.functions.get(&fid) else {
                continue;
            };
            check_id(fid)?;
            if !seen_def_ids.insert(fid) {
                return Err(SpirvValidationError::DuplicateId(fid));
            }
            if !self.types.contains_key(&func.ret_ty) {
                return Err(SpirvValidationError::UndefinedType(func.ret_ty));
            }
            {
                let mut ret_trunc = TypeTrunc::default();
                let ret_sc =
                    self.type_scalar_count_memo(func.ret_ty, 0, &mut scalar_memo, &mut ret_trunc);
                if ret_trunc.any() || ret_sc > MAX_LOCAL_SCALARS {
                    return Err(SpirvValidationError::LocalMemoryTooLarge(ret_sc));
                }
            }
            for &(pty, pid) in &func.params {
                check_id(pid)?;
                if !seen_def_ids.insert(pid) {
                    return Err(SpirvValidationError::DuplicateId(pid));
                }
                if !self.types.contains_key(&pty) {
                    return Err(SpirvValidationError::UndefinedType(pty));
                }
                let mut p_trunc = TypeTrunc::default();
                let p_sc = self.type_scalar_count_memo(pty, 0, &mut scalar_memo, &mut p_trunc);
                if p_trunc.any() || p_sc > MAX_LOCAL_SCALARS {
                    return Err(SpirvValidationError::LocalMemoryTooLarge(p_sc));
                }
            }
            let mut total_fn_local: u64 = 0;
            let mut total_fn_scalars: u64 = 0;
            for lv in &func.local_vars {
                check_id(lv.id)?;
                if !seen_def_ids.insert(lv.id) {
                    return Err(SpirvValidationError::DuplicateId(lv.id));
                }
                if !matches!(self.types.get(&lv.ptr_ty), Some(SpirvType::Pointer { .. })) {
                    return Err(SpirvValidationError::InvalidType(lv.ptr_ty));
                }
                let pointee_ty = lv.pointee_ty;
                check_var_initializer(lv.id, pointee_ty, lv.initializer)?;
                {
                    let mut trunc = TypeTrunc::default();
                    let sz = self.type_byte_size_memo(
                        pointee_ty,
                        0,
                        &mut size_memo,
                        &mut align_memo,
                        &mut trunc,
                    ) as u64;
                    total_fn_local = total_fn_local.saturating_add(sz);
                    if trunc.any() || total_fn_local > MAX_LOCAL_VAR_BYTES {
                        return Err(SpirvValidationError::LocalMemoryTooLarge(total_fn_local));
                    }
                    let mut sc_trunc = TypeTrunc::default();
                    let sc =
                        self.type_scalar_count_memo(pointee_ty, 0, &mut scalar_memo, &mut sc_trunc);
                    total_fn_scalars = total_fn_scalars.saturating_add(sc);
                    if sc_trunc.any() || total_fn_scalars > MAX_LOCAL_SCALARS {
                        return Err(SpirvValidationError::LocalMemoryTooLarge(total_fn_scalars));
                    }
                }
            }

            let mut block_labels: std::collections::HashSet<u32> =
                std::collections::HashSet::with_capacity(func.blocks.len());
            let mut val_types: HashMap<u32, u32> = HashMap::new();
            for (&cid, c) in &self.consts {
                if let Some(ty) = c.ty_id(bool_ty) {
                    val_types.insert(cid, ty);
                }
            }
            for (&gid, gv) in &self.global_vars {
                val_types.insert(gid, gv.ptr_ty);
            }
            for &(pty, pid) in &func.params {
                val_types.insert(pid, pty);
            }
            for lv in &func.local_vars {
                val_types.insert(lv.id, lv.ptr_ty);
            }
            for blk in &func.blocks {
                check_id(blk.label_id)?;
                if !block_labels.insert(blk.label_id) {
                    return Err(SpirvValidationError::DuplicateBlockLabel(blk.label_id));
                }
                if !seen_def_ids.insert(blk.label_id) {
                    return Err(SpirvValidationError::DuplicateId(blk.label_id));
                }
                for inst in &blk.instructions {
                    if let Some(rid) = inst.result_id {
                        check_id(rid)?;
                        if !seen_def_ids.insert(rid) {
                            return Err(SpirvValidationError::DuplicateId(rid));
                        }
                        if let Some(rt) = inst.result_type {
                            val_types.insert(rid, rt);
                        }
                    }
                }
            }

            let require_block = |lbl: u32| -> Result<(), SpirvValidationError> {
                if !block_labels.contains(&lbl) {
                    return Err(SpirvValidationError::MissingBlockTarget(lbl));
                }
                Ok(())
            };

            for blk in &func.blocks {
                match blk.merge {
                    Some(MergeInfo::Selection { merge_block }) => {
                        require_block(merge_block)?;
                        if merge_block == blk.label_id {
                            return Err(SpirvValidationError::InvalidSelfMerge(blk.label_id));
                        }
                    }
                    Some(MergeInfo::Loop {
                        merge_block,
                        continue_block,
                    }) => {
                        require_block(merge_block)?;
                        require_block(continue_block)?;
                    }
                    None => {}
                }
                match &blk.terminator {
                    BlockTerminator::Branch(t) => require_block(*t)?,
                    BlockTerminator::BranchConditional {
                        cond_id,
                        true_block,
                        false_block,
                    } => {
                        require_block(*true_block)?;
                        require_block(*false_block)?;
                        if let Some(&cty) = val_types.get(cond_id) {
                            if scalar_kind(&self.types, cty) != Some((ScalarKind::Bool, 1)) {
                                return Err(SpirvValidationError::TypeMismatch {
                                    op: Op::BranchConditional,
                                    id: blk.label_id,
                                });
                            }
                        }
                    }
                    BlockTerminator::Switch {
                        selector_id,
                        default_block,
                        targets,
                    } => {
                        require_block(*default_block)?;
                        for &(_, target) in targets {
                            require_block(target)?;
                        }
                        if let Some(&sty) = val_types.get(selector_id) {
                            if !matches!(
                                scalar_kind(&self.types, sty),
                                Some((ScalarKind::Int(_), 1))
                            ) {
                                return Err(SpirvValidationError::TypeMismatch {
                                    op: Op::Switch,
                                    id: blk.label_id,
                                });
                            }
                        }
                    }
                    BlockTerminator::Return
                    | BlockTerminator::ReturnValue(_)
                    | BlockTerminator::Kill
                    | BlockTerminator::Unreachable => {}
                }
                for inst in &blk.instructions {
                    // Reject any instruction referencing an undefined result type or materializing
                    // a non-pointer value larger than MAX_LOCAL_SCALARS (blocks diamond-struct DoS).
                    if let Some(rt) = inst.result_type {
                        if !self.types.contains_key(&rt) {
                            return Err(SpirvValidationError::UndefinedType(rt));
                        }
                        if !matches!(self.types.get(&rt), Some(SpirvType::Pointer { .. })) {
                            let mut inst_trunc = TypeTrunc::default();
                            let inst_sc = self.type_scalar_count_memo(
                                rt,
                                0,
                                &mut scalar_memo,
                                &mut inst_trunc,
                            );
                            if inst_trunc.any() || inst_sc > MAX_LOCAL_SCALARS {
                                return Err(SpirvValidationError::LocalMemoryTooLarge(inst_sc));
                            }
                        }
                    }
                    // Also bound pointee types on memory-writing instructions (OpStore,
                    // OpCopyMemory, OpCopyMemorySized) that carry no result_type.
                    let check_ptr_op_ids: &[Option<&u32>] = match inst.op {
                        Op::Store => &[inst.operands.first()],
                        Op::CopyMemory | Op::CopyMemorySized => {
                            &[inst.operands.first(), inst.operands.get(1)]
                        }
                        _ => &[],
                    };
                    for &ptr_id in check_ptr_op_ids.iter().flatten() {
                        if let Some(&ptr_ty) = val_types.get(ptr_id) {
                            if let Some(SpirvType::Pointer { pointee_ty, .. }) =
                                self.types.get(&ptr_ty)
                            {
                                if !matches!(
                                    self.types.get(pointee_ty),
                                    Some(SpirvType::Pointer { .. })
                                ) {
                                    let mut pt_trunc = TypeTrunc::default();
                                    let pt_sc = self.type_scalar_count_memo(
                                        *pointee_ty,
                                        0,
                                        &mut scalar_memo,
                                        &mut pt_trunc,
                                    );
                                    if pt_trunc.any() || pt_sc > MAX_LOCAL_SCALARS {
                                        return Err(SpirvValidationError::LocalMemoryTooLarge(
                                            pt_sc,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                    if inst.op == Op::Phi {
                        let pairs = inst.operands.get(2..).unwrap_or(&[]);
                        if !pairs.len().is_multiple_of(2) {
                            return Err(SpirvValidationError::MalformedPhi(blk.label_id));
                        }
                        for &[in_val, pred_lbl] in pairs.as_chunks::<2>().0 {
                            require_block(pred_lbl)?;
                            if let (Some(rt), Some(&in_ty)) =
                                (inst.result_type, val_types.get(&in_val))
                            {
                                if in_ty != rt {
                                    return Err(SpirvValidationError::TypeMismatch {
                                        op: Op::Phi,
                                        id: inst.result_id.unwrap_or(blk.label_id),
                                    });
                                }
                            }
                        }
                    }

                    // Validate result-less memory/image/GS ops whose malformed operand types
                    // would otherwise hit Cranelift verifier failures or panics during lowering.
                    match inst.op {
                        Op::Store if inst.operands.len() >= 2 => {
                            let ptr_id = inst.operands[0];
                            let val_id = inst.operands[1];
                            let ptr_ty_ok = val_types
                                .get(&ptr_id)
                                .and_then(|t| self.types.get(t))
                                .and_then(|t| match t {
                                    SpirvType::Pointer { pointee_ty, .. } => Some(*pointee_ty),
                                    _ => None,
                                });
                            if let (Some(pointee_ty), Some(&vty)) =
                                (ptr_ty_ok, val_types.get(&val_id))
                            {
                                let untyped_ok =
                                    pointee_ty == untyped::UNTYPED_POINTEE && self.untyped_pointers;
                                if !untyped_ok && vty != pointee_ty {
                                    return Err(SpirvValidationError::TypeMismatch {
                                        op: Op::Store,
                                        id: ptr_id,
                                    });
                                }
                            } else if val_types.contains_key(&ptr_id) {
                                return Err(SpirvValidationError::TypeMismatch {
                                    op: Op::Store,
                                    id: ptr_id,
                                });
                            }
                        }
                        Op::ImageWrite if inst.operands.len() >= 3 => {
                            let coord_ok = val_types
                                .get(&inst.operands[1])
                                .and_then(|t| scalar_kind(&self.types, *t))
                                .is_some_and(|(k, _)| matches!(k, ScalarKind::Int(_)));
                            let texel_ok = val_types
                                .get(&inst.operands[2])
                                .and_then(|t| scalar_kind(&self.types, *t))
                                .is_some_and(|(k, _)| {
                                    matches!(k, ScalarKind::Int(_) | ScalarKind::Float(_))
                                });
                            if !coord_ok || !texel_ok {
                                return Err(SpirvValidationError::TypeMismatch {
                                    op: Op::ImageWrite,
                                    id: inst.operands[0],
                                });
                            }
                        }
                        Op::EmitStreamVertex | Op::EndStreamPrimitive
                            if !inst.operands.is_empty() =>
                        {
                            let ok = val_types
                                .get(&inst.operands[0])
                                .and_then(|t| scalar_kind(&self.types, *t))
                                .is_some_and(|(k, l)| matches!(k, ScalarKind::Int(_)) && l == 1);
                            if !ok {
                                return Err(SpirvValidationError::TypeMismatch {
                                    op: inst.op,
                                    id: inst.operands[0],
                                });
                            }
                        }
                        Op::AtomicStore if inst.operands.len() >= 4 => {
                            let ptr_ty_ok = val_types
                                .get(&inst.operands[0])
                                .and_then(|t| self.types.get(t))
                                .and_then(|t| match t {
                                    SpirvType::Pointer { pointee_ty, .. } => Some(*pointee_ty),
                                    _ => None,
                                });
                            if let (Some(pointee_ty), Some(&vty)) =
                                (ptr_ty_ok, val_types.get(&inst.operands[3]))
                            {
                                let eff_ty = if pointee_ty == untyped::UNTYPED_POINTEE
                                    && self.untyped_pointers
                                {
                                    vty
                                } else {
                                    pointee_ty
                                };
                                let ok_kind = matches!(
                                    scalar_kind(&self.types, eff_ty),
                                    Some((ScalarKind::Int(32 | 64) | ScalarKind::Float(32), 1))
                                );
                                if !ok_kind || vty != eff_ty {
                                    return Err(SpirvValidationError::TypeMismatch {
                                        op: Op::AtomicStore,
                                        id: inst.operands[0],
                                    });
                                }
                            } else {
                                return Err(SpirvValidationError::TypeMismatch {
                                    op: Op::AtomicStore,
                                    id: inst.operands[0],
                                });
                            }
                        }
                        Op::CopyMemory if inst.operands.len() >= 2 => {
                            let dst_pt = val_types
                                .get(&inst.operands[0])
                                .and_then(|t| self.types.get(t))
                                .and_then(|t| match t {
                                    SpirvType::Pointer { pointee_ty, .. } => Some(*pointee_ty),
                                    _ => None,
                                });
                            let src_pt = val_types
                                .get(&inst.operands[1])
                                .and_then(|t| self.types.get(t))
                                .and_then(|t| match t {
                                    SpirvType::Pointer { pointee_ty, .. } => Some(*pointee_ty),
                                    _ => None,
                                });
                            let ok = match (dst_pt, src_pt) {
                                (Some(d), Some(s)) if d != untyped::UNTYPED_POINTEE && d == s => {
                                    true
                                }
                                (Some(d), Some(s))
                                    if self.untyped_pointers
                                        && ((d == untyped::UNTYPED_POINTEE)
                                            ^ (s == untyped::UNTYPED_POINTEE)) =>
                                {
                                    true
                                }
                                _ => false,
                            };
                            if !ok {
                                return Err(SpirvValidationError::TypeMismatch {
                                    op: Op::CopyMemory,
                                    id: inst.operands[0],
                                });
                            }
                        }
                        _ => {}
                    }

                    // Validate ALU / conversion / select / GLSL.std.450 operand type kinds so
                    // malformed SPIR-V cannot feed int operands into float Cranelift ops or vice
                    // versa (preventing Cranelift IR verifier failures and ISLE backend panics).
                    if let (Some(rt), Some(rid)) = (inst.result_type, inst.result_id) {
                        let ops = &inst.operands;
                        let mismatch = || {
                            Err(SpirvValidationError::TypeMismatch {
                                op: inst.op,
                                id: rid,
                            })
                        };
                        let op_kind = |idx: usize| -> Option<(ScalarKind, u32)> {
                            let id = *ops.get(idx)?;
                            let ty = *val_types.get(&id)?;
                            scalar_kind(&self.types, ty)
                        };
                        let rt_kind = scalar_kind(&self.types, rt);
                        match inst.op {
                            Op::FunctionCall => {
                                let Some(&callee_id) = ops.get(2) else {
                                    return mismatch();
                                };
                                let Some(callee) = self.functions.get(&callee_id) else {
                                    return mismatch();
                                };
                                let args = &ops[3..];
                                if callee.ret_ty != rt || args.len() != callee.params.len() {
                                    return mismatch();
                                }
                                for (&(param_ty, _), &arg_id) in
                                    callee.params.iter().zip(args.iter())
                                {
                                    if val_types.get(&arg_id) != Some(&param_ty) {
                                        return mismatch();
                                    }
                                }
                            }
                            Op::FNegate
                            | Op::DPdx
                            | Op::DPdxCoarse
                            | Op::DPdxFine
                            | Op::DPdy
                            | Op::DPdyCoarse
                            | Op::DPdyFine
                            | Op::Fwidth
                            | Op::FwidthCoarse
                            | Op::FwidthFine => {
                                let Some((ScalarKind::Float(w), lanes)) = rt_kind else {
                                    return mismatch();
                                };
                                if op_kind(2) != Some((ScalarKind::Float(w), lanes)) {
                                    return mismatch();
                                }
                            }
                            Op::FAdd | Op::FSub | Op::FMul | Op::FDiv | Op::FRem | Op::FMod => {
                                let Some((ScalarKind::Float(w), lanes)) = rt_kind else {
                                    return mismatch();
                                };
                                if op_kind(2) != Some((ScalarKind::Float(w), lanes))
                                    || op_kind(3) != Some((ScalarKind::Float(w), lanes))
                                {
                                    return mismatch();
                                }
                            }
                            Op::Dot => {
                                let Some((ScalarKind::Float(w), 1)) = rt_kind else {
                                    return mismatch();
                                };
                                let (
                                    Some((ScalarKind::Float(wa), la)),
                                    Some((ScalarKind::Float(wb), lb)),
                                ) = (op_kind(2), op_kind(3))
                                else {
                                    return mismatch();
                                };
                                if wa != w || wb != w || la != lb || la < 2 {
                                    return mismatch();
                                }
                            }
                            Op::VectorTimesScalar | Op::MatrixTimesScalar => {
                                let Some((ScalarKind::Float(w), lanes)) = rt_kind else {
                                    return mismatch();
                                };
                                if op_kind(2) != Some((ScalarKind::Float(w), lanes))
                                    || op_kind(3) != Some((ScalarKind::Float(w), 1))
                                {
                                    return mismatch();
                                }
                            }
                            Op::OuterProduct
                            | Op::MatrixTimesVector
                            | Op::VectorTimesMatrix
                            | Op::MatrixTimesMatrix => {
                                let Some((ScalarKind::Float(w), _)) = rt_kind else {
                                    return mismatch();
                                };
                                if !matches!(op_kind(2), Some((ScalarKind::Float(wa), _)) if wa == w)
                                    || !matches!(op_kind(3), Some((ScalarKind::Float(wb), _)) if wb == w)
                                {
                                    return mismatch();
                                }
                            }
                            Op::Transpose => {
                                let Some((ScalarKind::Float(w), lanes)) = rt_kind else {
                                    return mismatch();
                                };
                                if op_kind(2) != Some((ScalarKind::Float(w), lanes)) {
                                    return mismatch();
                                }
                            }
                            Op::FOrdEqual
                            | Op::FUnordEqual
                            | Op::FOrdNotEqual
                            | Op::FUnordNotEqual
                            | Op::FOrdLessThan
                            | Op::FUnordLessThan
                            | Op::FOrdGreaterThan
                            | Op::FUnordGreaterThan
                            | Op::FOrdLessThanEqual
                            | Op::FUnordLessThanEqual
                            | Op::FOrdGreaterThanEqual
                            | Op::FUnordGreaterThanEqual => {
                                let Some((ScalarKind::Bool, lanes)) = rt_kind else {
                                    return mismatch();
                                };
                                let (
                                    Some((ScalarKind::Float(wa), la)),
                                    Some((ScalarKind::Float(wb), lb)),
                                ) = (op_kind(2), op_kind(3))
                                else {
                                    return mismatch();
                                };
                                if wa != wb || la != lanes || lb != lanes {
                                    return mismatch();
                                }
                            }
                            Op::IsNan | Op::IsInf => {
                                let Some((ScalarKind::Bool, lanes)) = rt_kind else {
                                    return mismatch();
                                };
                                if !matches!(op_kind(2), Some((ScalarKind::Float(_), la)) if la == lanes)
                                {
                                    return mismatch();
                                }
                            }
                            Op::ConvertFToS | Op::ConvertFToU => {
                                let Some((ScalarKind::Int(_), lanes)) = rt_kind else {
                                    return mismatch();
                                };
                                if !matches!(op_kind(2), Some((ScalarKind::Float(_), la)) if la == lanes)
                                {
                                    return mismatch();
                                }
                            }
                            Op::ConvertSToF | Op::ConvertUToF => {
                                let Some((ScalarKind::Float(_), lanes)) = rt_kind else {
                                    return mismatch();
                                };
                                if !matches!(op_kind(2), Some((ScalarKind::Int(_), la)) if la == lanes)
                                {
                                    return mismatch();
                                }
                            }
                            Op::FConvert => {
                                let Some((ScalarKind::Float(_), lanes)) = rt_kind else {
                                    return mismatch();
                                };
                                if !matches!(op_kind(2), Some((ScalarKind::Float(_), la)) if la == lanes)
                                {
                                    return mismatch();
                                }
                            }
                            Op::SConvert | Op::UConvert => {
                                let Some((ScalarKind::Int(_), lanes)) = rt_kind else {
                                    return mismatch();
                                };
                                if !matches!(op_kind(2), Some((ScalarKind::Int(_), la)) if la == lanes)
                                {
                                    return mismatch();
                                }
                            }
                            Op::SNegate | Op::Not | Op::BitReverse => {
                                let Some((ScalarKind::Int(w), lanes)) = rt_kind else {
                                    return mismatch();
                                };
                                if op_kind(2) != Some((ScalarKind::Int(w), lanes)) {
                                    return mismatch();
                                }
                            }
                            Op::BitCount => {
                                let Some((ScalarKind::Int(_), lanes)) = rt_kind else {
                                    return mismatch();
                                };
                                if !matches!(op_kind(2), Some((ScalarKind::Int(_), la)) if la == lanes)
                                {
                                    return mismatch();
                                }
                            }
                            Op::IAdd
                            | Op::ISub
                            | Op::IMul
                            | Op::SDiv
                            | Op::UDiv
                            | Op::SRem
                            | Op::UMod
                            | Op::SMod
                            | Op::BitwiseOr
                            | Op::BitwiseXor
                            | Op::BitwiseAnd => {
                                let Some((ScalarKind::Int(w), lanes)) = rt_kind else {
                                    return mismatch();
                                };
                                if op_kind(2) != Some((ScalarKind::Int(w), lanes))
                                    || op_kind(3) != Some((ScalarKind::Int(w), lanes))
                                {
                                    return mismatch();
                                }
                            }
                            Op::ShiftRightLogical
                            | Op::ShiftRightArithmetic
                            | Op::ShiftLeftLogical => {
                                let Some((ScalarKind::Int(w), lanes)) = rt_kind else {
                                    return mismatch();
                                };
                                if op_kind(2) != Some((ScalarKind::Int(w), lanes))
                                    || !matches!(op_kind(3), Some((ScalarKind::Int(_), lb)) if lb == lanes)
                                {
                                    return mismatch();
                                }
                            }
                            Op::IEqual
                            | Op::INotEqual
                            | Op::UGreaterThan
                            | Op::SGreaterThan
                            | Op::UGreaterThanEqual
                            | Op::SGreaterThanEqual
                            | Op::ULessThan
                            | Op::SLessThan
                            | Op::ULessThanEqual
                            | Op::SLessThanEqual => {
                                let Some((ScalarKind::Bool, lanes)) = rt_kind else {
                                    return mismatch();
                                };
                                let (
                                    Some((ScalarKind::Int(wa), la)),
                                    Some((ScalarKind::Int(wb), lb)),
                                ) = (op_kind(2), op_kind(3))
                                else {
                                    return mismatch();
                                };
                                if wa != wb || la != lanes || lb != lanes {
                                    return mismatch();
                                }
                            }
                            Op::IAddCarry | Op::ISubBorrow => {
                                let (
                                    Some((ScalarKind::Int(wa), la)),
                                    Some((ScalarKind::Int(wb), lb)),
                                ) = (op_kind(2), op_kind(3))
                                else {
                                    return mismatch();
                                };
                                if !matches!(wa, 8 | 16 | 32 | 64) || wa != wb || la != lb {
                                    return mismatch();
                                }
                                let struct_ok = matches!(
                                    self.types.get(&rt),
                                    Some(SpirvType::Struct { member_tys, .. })
                                        if member_tys.len() == 2
                                            && scalar_kind(&self.types, member_tys[0])
                                                == Some((ScalarKind::Int(wa), la))
                                            && scalar_kind(&self.types, member_tys[1])
                                                == Some((ScalarKind::Int(wa), la))
                                );
                                if !struct_ok {
                                    return mismatch();
                                }
                            }
                            Op::UMulExtended | Op::SMulExtended => {
                                let (
                                    Some((ScalarKind::Int(wa), la)),
                                    Some((ScalarKind::Int(wb), lb)),
                                ) = (op_kind(2), op_kind(3))
                                else {
                                    return mismatch();
                                };
                                if wa != wb || la != lb {
                                    return mismatch();
                                }
                                let struct_ok = matches!(
                                    self.types.get(&rt),
                                    Some(SpirvType::Struct { member_tys, .. })
                                        if member_tys.len() == 2
                                            && scalar_kind(&self.types, member_tys[0])
                                                == Some((ScalarKind::Int(wa), la))
                                            && scalar_kind(&self.types, member_tys[1])
                                                == Some((ScalarKind::Int(wa), la))
                                );
                                if !struct_ok {
                                    return mismatch();
                                }
                            }
                            // VUID-StandaloneSpirv-OpReadClockKHR-04652: Subgroup or Device.
                            Op::ReadClockKHR => {
                                // `scalar_kind` drops signedness and flattens matrices, so look
                                // at the types themselves.
                                let is_uint = |ty: u32, bits: u32| {
                                    matches!(
                                        self.types.get(&ty),
                                        Some(SpirvType::Int { width, signed: false }) if *width == bits
                                    )
                                };
                                let result_ok = match self.types.get(&rt) {
                                    Some(SpirvType::Vector { elem_ty, count: 2 }) => {
                                        is_uint(*elem_ty, 32)
                                    }
                                    _ => is_uint(rt, 64),
                                };
                                let scope_ok = matches!(
                                    ops.get(2).and_then(|id| self.consts.get(id)),
                                    Some(SpirvConst::Scalar { ty_id, bits: 1 | 3 })
                                        if matches!(
                                            self.types.get(ty_id),
                                            Some(SpirvType::Int { width: 32, .. })
                                        )
                                );
                                if ops.len() != 3 || !result_ok || !scope_ok {
                                    return mismatch();
                                }
                            }
                            Op::CopyObject => {
                                if ops.get(2).and_then(|id| val_types.get(id)) != Some(&rt) {
                                    return mismatch();
                                }
                            }
                            Op::ExpectKHR => {
                                if ops.get(2).and_then(|id| val_types.get(id)) != Some(&rt)
                                    || ops.get(3).and_then(|id| val_types.get(id)) != Some(&rt)
                                {
                                    return mismatch();
                                }
                            }
                            Op::CompositeConstruct => {
                                let comps = ops.get(2..).unwrap_or(&[]);
                                match self.types.get(&rt) {
                                    Some(SpirvType::Vector { elem_ty, count }) => {
                                        let mut total_lanes = 0u32;
                                        for &cid in comps {
                                            let Some(&cty) = val_types.get(&cid) else {
                                                return mismatch();
                                            };
                                            if cty == *elem_ty {
                                                total_lanes = total_lanes.saturating_add(1);
                                            } else if let Some(SpirvType::Vector {
                                                elem_ty: sub_elem,
                                                count: sub_cnt,
                                            }) = self.types.get(&cty)
                                            {
                                                if *sub_elem != *elem_ty {
                                                    return mismatch();
                                                }
                                                total_lanes = total_lanes.saturating_add(*sub_cnt);
                                            } else {
                                                return mismatch();
                                            }
                                        }
                                        if total_lanes != *count {
                                            return mismatch();
                                        }
                                    }
                                    Some(SpirvType::Matrix { col_ty, col_count }) => {
                                        if comps.len() != *col_count as usize
                                            || comps
                                                .iter()
                                                .any(|id| val_types.get(id) != Some(col_ty))
                                        {
                                            return mismatch();
                                        }
                                    }
                                    Some(SpirvType::Array {
                                        elem_ty,
                                        len_const_id,
                                        ..
                                    }) => {
                                        let Some(exp_len) = self.const_as_u32(*len_const_id) else {
                                            return mismatch();
                                        };
                                        if comps.len() != exp_len as usize
                                            || comps
                                                .iter()
                                                .any(|id| val_types.get(id) != Some(elem_ty))
                                        {
                                            return mismatch();
                                        }
                                    }
                                    Some(SpirvType::Struct { member_tys, .. }) => {
                                        if comps.len() != member_tys.len()
                                            || comps
                                                .iter()
                                                .zip(member_tys.iter())
                                                .any(|(id, mty)| val_types.get(id) != Some(mty))
                                        {
                                            return mismatch();
                                        }
                                    }
                                    _ => return mismatch(),
                                }
                            }
                            Op::BitFieldInsert => {
                                let Some((ScalarKind::Int(w), lanes)) = rt_kind else {
                                    return mismatch();
                                };
                                if op_kind(2) != Some((ScalarKind::Int(w), lanes))
                                    || op_kind(3) != Some((ScalarKind::Int(w), lanes))
                                    || !matches!(op_kind(4), Some((ScalarKind::Int(_), 1)))
                                    || !matches!(op_kind(5), Some((ScalarKind::Int(_), 1)))
                                {
                                    return mismatch();
                                }
                            }
                            Op::BitFieldSExtract | Op::BitFieldUExtract => {
                                let Some((ScalarKind::Int(w), lanes)) = rt_kind else {
                                    return mismatch();
                                };
                                if op_kind(2) != Some((ScalarKind::Int(w), lanes))
                                    || !matches!(op_kind(3), Some((ScalarKind::Int(_), 1)))
                                    || !matches!(op_kind(4), Some((ScalarKind::Int(_), 1)))
                                {
                                    return mismatch();
                                }
                            }
                            Op::LogicalNot => {
                                let Some((ScalarKind::Bool, lanes)) = rt_kind else {
                                    return mismatch();
                                };
                                if op_kind(2) != Some((ScalarKind::Bool, lanes)) {
                                    return mismatch();
                                }
                            }
                            Op::LogicalEqual
                            | Op::LogicalNotEqual
                            | Op::LogicalOr
                            | Op::LogicalAnd => {
                                let Some((ScalarKind::Bool, lanes)) = rt_kind else {
                                    return mismatch();
                                };
                                if op_kind(2) != Some((ScalarKind::Bool, lanes))
                                    || op_kind(3) != Some((ScalarKind::Bool, lanes))
                                {
                                    return mismatch();
                                }
                            }
                            Op::Any | Op::All => {
                                if rt_kind != Some((ScalarKind::Bool, 1))
                                    || !matches!(op_kind(2), Some((ScalarKind::Bool, l)) if l >= 2)
                                {
                                    return mismatch();
                                }
                            }
                            Op::Select => {
                                let cond_ok = match op_kind(2) {
                                    Some((ScalarKind::Bool, 1)) => true,
                                    Some((ScalarKind::Bool, cl)) => {
                                        matches!(rt_kind, Some((_, rl)) if cl == rl)
                                    }
                                    _ => false,
                                };
                                let t1 = ops.get(3).and_then(|id| val_types.get(id)).copied();
                                let t2 = ops.get(4).and_then(|id| val_types.get(id)).copied();
                                if !cond_ok || t1 != Some(rt) || t2 != Some(rt) {
                                    return mismatch();
                                }
                            }
                            Op::ConvertUToPtr => {
                                if !matches!(self.types.get(&rt), Some(SpirvType::Pointer { .. }))
                                    || !matches!(op_kind(2), Some((ScalarKind::Int(_), 1)))
                                {
                                    return mismatch();
                                }
                            }
                            Op::ConvertPtrToU => {
                                let ptr_ok = ops
                                    .get(2)
                                    .and_then(|id| val_types.get(id))
                                    .and_then(|t| self.types.get(t))
                                    .is_some_and(|t| matches!(t, SpirvType::Pointer { .. }));
                                if !ptr_ok || !matches!(rt_kind, Some((ScalarKind::Int(_), 1))) {
                                    return mismatch();
                                }
                            }
                            Op::ConvertUToAccelerationStructureKHR => {
                                let ok = matches!(
                                    op_kind(2),
                                    Some((ScalarKind::Int(64), 1)) | Some((ScalarKind::Int(32), 2))
                                );
                                if !ok {
                                    return mismatch();
                                }
                            }
                            Op::VectorShuffle => {
                                let Some(SpirvType::Vector {
                                    elem_ty: r_elem,
                                    count: r_cnt,
                                }) = self.types.get(&rt)
                                else {
                                    return mismatch();
                                };
                                let v1_ty = ops.get(2).and_then(|id| val_types.get(id));
                                let v2_ty = ops.get(3).and_then(|id| val_types.get(id));
                                let (
                                    Some(SpirvType::Vector { elem_ty: e1, .. }),
                                    Some(SpirvType::Vector { elem_ty: e2, .. }),
                                ) = (
                                    v1_ty.and_then(|t| self.types.get(t)),
                                    v2_ty.and_then(|t| self.types.get(t)),
                                )
                                else {
                                    return mismatch();
                                };
                                if e1 != r_elem
                                    || e2 != r_elem
                                    || ops.len().saturating_sub(4) != *r_cnt as usize
                                {
                                    return mismatch();
                                }
                            }
                            Op::VectorExtractDynamic => {
                                let v_ty = ops
                                    .get(2)
                                    .and_then(|id| val_types.get(id))
                                    .and_then(|t| self.types.get(t));
                                let Some(SpirvType::Vector { elem_ty, .. }) = v_ty else {
                                    return mismatch();
                                };
                                if *elem_ty != rt
                                    || !matches!(op_kind(3), Some((ScalarKind::Int(_), 1)))
                                {
                                    return mismatch();
                                }
                            }
                            Op::VectorInsertDynamic => {
                                let Some(SpirvType::Vector { elem_ty, .. }) = self.types.get(&rt)
                                else {
                                    return mismatch();
                                };
                                if ops.get(2).and_then(|id| val_types.get(id)) != Some(&rt)
                                    || ops.get(3).and_then(|id| val_types.get(id)) != Some(elem_ty)
                                    || !matches!(op_kind(4), Some((ScalarKind::Int(_), 1)))
                                {
                                    return mismatch();
                                }
                            }
                            Op::AtomicLoad
                            | Op::AtomicIIncrement
                            | Op::AtomicIDecrement
                            | Op::AtomicExchange
                            | Op::AtomicCompareExchange
                            | Op::AtomicCompareExchangeWeak
                            | Op::AtomicIAdd
                            | Op::AtomicISub
                            | Op::AtomicSMin
                            | Op::AtomicUMin
                            | Op::AtomicSMax
                            | Op::AtomicUMax
                            | Op::AtomicAnd
                            | Op::AtomicOr
                            | Op::AtomicXor
                            | Op::AtomicFAddEXT
                            | Op::AtomicFMinEXT
                            | Op::AtomicFMaxEXT => {
                                let ptr_ty = ops
                                    .get(2)
                                    .and_then(|id| val_types.get(id))
                                    .and_then(|t| self.types.get(t));
                                let Some(SpirvType::Pointer { pointee_ty, .. }) = ptr_ty else {
                                    return mismatch();
                                };
                                if *pointee_ty != rt
                                    && !(*pointee_ty == untyped::UNTYPED_POINTEE
                                        && self.untyped_pointers)
                                {
                                    return mismatch();
                                }
                                let is_float_atomic = matches!(
                                    inst.op,
                                    Op::AtomicFAddEXT | Op::AtomicFMinEXT | Op::AtomicFMaxEXT
                                );
                                let ok_rt = if is_float_atomic {
                                    matches!(rt_kind, Some((ScalarKind::Float(32 | 64), 1)))
                                } else if matches!(inst.op, Op::AtomicLoad | Op::AtomicExchange) {
                                    matches!(
                                        rt_kind,
                                        Some((
                                            ScalarKind::Int(32 | 64) | ScalarKind::Float(32 | 64),
                                            1
                                        ))
                                    )
                                } else {
                                    matches!(rt_kind, Some((ScalarKind::Int(32 | 64), 1)))
                                };
                                if !ok_rt {
                                    return mismatch();
                                }
                                let val_indices: &[usize] = match inst.op {
                                    Op::AtomicLoad
                                    | Op::AtomicIIncrement
                                    | Op::AtomicIDecrement => &[],
                                    Op::AtomicCompareExchange | Op::AtomicCompareExchangeWeak => {
                                        &[6, 7]
                                    }
                                    _ => &[5],
                                };
                                for &vi in val_indices {
                                    if ops.get(vi).and_then(|id| val_types.get(id)) != Some(&rt) {
                                        return mismatch();
                                    }
                                }
                            }
                            Op::QuantizeToF16 => {
                                let Some((ScalarKind::Float(32), lanes)) = rt_kind else {
                                    return mismatch();
                                };
                                if op_kind(2) != Some((ScalarKind::Float(32), lanes)) {
                                    return mismatch();
                                }
                            }
                            Op::Ordered | Op::Unordered => {
                                let Some((ScalarKind::Bool, lanes)) = rt_kind else {
                                    return mismatch();
                                };
                                let (
                                    Some((ScalarKind::Float(wa), la)),
                                    Some((ScalarKind::Float(wb), lb)),
                                ) = (op_kind(2), op_kind(3))
                                else {
                                    return mismatch();
                                };
                                if wa != wb || la != lanes || lb != lanes {
                                    return mismatch();
                                }
                            }
                            Op::SDot
                            | Op::UDot
                            | Op::SUDot
                            | Op::SDotAccSat
                            | Op::UDotAccSat
                            | Op::SUDotAccSat => {
                                if !matches!(rt_kind, Some((ScalarKind::Int(8 | 16 | 32 | 64), 1)))
                                {
                                    return mismatch();
                                }
                                let (
                                    Some((ScalarKind::Int(wa), la)),
                                    Some((ScalarKind::Int(wb), lb)),
                                ) = (op_kind(2), op_kind(3))
                                else {
                                    return mismatch();
                                };
                                let pair_ok = wa == wb
                                    && la == lb
                                    && ((la >= 2 && matches!(wa, 8 | 16 | 32 | 64))
                                        || (la == 1 && wa == 32));
                                if !pair_ok {
                                    return mismatch();
                                }
                                let is_accsat = matches!(
                                    inst.op,
                                    Op::SDotAccSat | Op::UDotAccSat | Op::SUDotAccSat
                                );
                                if is_accsat
                                    && ops.get(4).and_then(|id| val_types.get(id)) != Some(&rt)
                                {
                                    return mismatch();
                                }
                                let packed_idx = if is_accsat { 5 } else { 4 };
                                // SPV_KHR_integer_dot_product: PackedVectorFormat is only valid
                                // for scalar 32-bit packed inputs (`la == 1 && wa == 32`).
                                if la >= 2 && ops.len() > packed_idx {
                                    return mismatch();
                                }
                            }
                            Op::GroupNonUniformElect => {
                                if rt_kind != Some((ScalarKind::Bool, 1)) || ops.len() < 3 {
                                    return mismatch();
                                }
                            }
                            Op::GroupNonUniformAll | Op::GroupNonUniformAny => {
                                if rt_kind != Some((ScalarKind::Bool, 1))
                                    || op_kind(3) != Some((ScalarKind::Bool, 1))
                                {
                                    return mismatch();
                                }
                            }
                            Op::GroupNonUniformQuadAllKHR | Op::GroupNonUniformQuadAnyKHR => {
                                if rt_kind != Some((ScalarKind::Bool, 1))
                                    || op_kind(2) != Some((ScalarKind::Bool, 1))
                                {
                                    return mismatch();
                                }
                            }
                            Op::GroupNonUniformAllEqual => {
                                if rt_kind != Some((ScalarKind::Bool, 1))
                                    || ops.get(3).and_then(|id| val_types.get(id)).is_none()
                                {
                                    return mismatch();
                                }
                            }
                            Op::GroupNonUniformBallot => {
                                if rt_kind != Some((ScalarKind::Int(32), 4))
                                    || op_kind(3) != Some((ScalarKind::Bool, 1))
                                {
                                    return mismatch();
                                }
                            }
                            Op::GroupNonUniformBroadcastFirst => {
                                if ops.get(3).and_then(|id| val_types.get(id)) != Some(&rt) {
                                    return mismatch();
                                }
                            }
                            Op::GroupNonUniformBroadcast
                            | Op::GroupNonUniformQuadBroadcast
                            | Op::GroupNonUniformShuffle
                            | Op::GroupNonUniformShuffleXor
                            | Op::GroupNonUniformShuffleUp
                            | Op::GroupNonUniformShuffleDown
                            | Op::GroupNonUniformRotateKHR => {
                                if ops.get(3).and_then(|id| val_types.get(id)) != Some(&rt)
                                    || !matches!(op_kind(4), Some((ScalarKind::Int(8 | 16 | 32), 1)))
                                {
                                    return mismatch();
                                }
                            }
                            Op::GroupNonUniformQuadSwap => {
                                if ops.get(3).and_then(|id| val_types.get(id)) != Some(&rt)
                                    || !matches!(op_kind(4), Some((ScalarKind::Int(_), 1)))
                                {
                                    return mismatch();
                                }
                            }
                            Op::GroupNonUniformIAdd
                            | Op::GroupNonUniformIMul
                            | Op::GroupNonUniformSMin
                            | Op::GroupNonUniformUMin
                            | Op::GroupNonUniformSMax
                            | Op::GroupNonUniformUMax
                            | Op::GroupNonUniformBitwiseAnd
                            | Op::GroupNonUniformBitwiseOr
                            | Op::GroupNonUniformBitwiseXor => {
                                let Some((ScalarKind::Int(w), lanes)) = rt_kind else {
                                    return mismatch();
                                };
                                if op_kind(4) != Some((ScalarKind::Int(w), lanes)) {
                                    return mismatch();
                                }
                            }
                            Op::GroupNonUniformFAdd
                            | Op::GroupNonUniformFMul
                            | Op::GroupNonUniformFMin
                            | Op::GroupNonUniformFMax => {
                                let Some((ScalarKind::Float(w), lanes)) = rt_kind else {
                                    return mismatch();
                                };
                                if op_kind(4) != Some((ScalarKind::Float(w), lanes)) {
                                    return mismatch();
                                }
                            }
                            Op::GroupNonUniformLogicalAnd
                            | Op::GroupNonUniformLogicalOr
                            | Op::GroupNonUniformLogicalXor => {
                                let Some((ScalarKind::Bool, lanes)) = rt_kind else {
                                    return mismatch();
                                };
                                if op_kind(4) != Some((ScalarKind::Bool, lanes)) {
                                    return mismatch();
                                }
                            }
                            Op::GroupNonUniformBallotBitCount => {
                                if !matches!(rt_kind, Some((ScalarKind::Int(32), 1)))
                                    || !matches!(op_kind(4), Some((ScalarKind::Int(32), 4)))
                                {
                                    return mismatch();
                                }
                            }
                            Op::GroupNonUniformBallotFindLSB | Op::GroupNonUniformBallotFindMSB => {
                                if !matches!(rt_kind, Some((ScalarKind::Int(32), 1)))
                                    || !matches!(op_kind(3), Some((ScalarKind::Int(32), 4)))
                                {
                                    return mismatch();
                                }
                            }
                            Op::GroupNonUniformBallotBitExtract => {
                                if rt_kind != Some((ScalarKind::Bool, 1))
                                    || !matches!(op_kind(3), Some((ScalarKind::Int(32), 4)))
                                    || !matches!(op_kind(4), Some((ScalarKind::Int(_), 1)))
                                {
                                    return mismatch();
                                }
                            }
                            Op::GroupNonUniformInverseBallot => {
                                if rt_kind != Some((ScalarKind::Bool, 1))
                                    || !matches!(op_kind(3), Some((ScalarKind::Int(32), 4)))
                                {
                                    return mismatch();
                                }
                            }
                            Op::ImageSampleImplicitLod
                            | Op::ImageSampleExplicitLod
                            | Op::ImageSampleDrefImplicitLod
                            | Op::ImageSampleDrefExplicitLod
                            | Op::ImageSampleProjImplicitLod
                            | Op::ImageSampleProjExplicitLod
                            | Op::ImageSampleProjDrefImplicitLod
                            | Op::ImageSampleProjDrefExplicitLod
                            | Op::ImageGather
                            | Op::ImageDrefGather => {
                                if !matches!(op_kind(3), Some((ScalarKind::Float(32), _))) {
                                    return mismatch();
                                }
                                let is_dref = matches!(
                                    inst.op,
                                    Op::ImageSampleDrefImplicitLod
                                        | Op::ImageSampleDrefExplicitLod
                                        | Op::ImageSampleProjDrefImplicitLod
                                        | Op::ImageSampleProjDrefExplicitLod
                                        | Op::ImageDrefGather
                                );
                                let is_dref_scalar = is_dref && inst.op != Op::ImageDrefGather;
                                let rt_ok = if is_dref_scalar {
                                    matches!(rt_kind, Some((ScalarKind::Float(16 | 32), 1)))
                                } else {
                                    matches!(
                                        rt_kind,
                                        Some((
                                            ScalarKind::Float(16 | 32)
                                                | ScalarKind::Int(8 | 16 | 32),
                                            1..=4
                                        ))
                                    )
                                };
                                if !rt_ok {
                                    return mismatch();
                                }
                                let is_gather = inst.op == Op::ImageGather;
                                if is_dref
                                    && !matches!(op_kind(4), Some((ScalarKind::Float(32), 1)))
                                {
                                    return mismatch();
                                }
                                if is_gather
                                    && !matches!(op_kind(4), Some((ScalarKind::Int(8 | 16 | 32), 1)))
                                {
                                    return mismatch();
                                }
                                let mask_idx = if is_dref || is_gather { 5 } else { 4 };
                                if let Some(&mask) = ops.get(mask_idx) {
                                    let mut cursor = mask_idx + 1;
                                    if (mask & 0x0001) != 0 {
                                        if !matches!(
                                            op_kind(cursor),
                                            Some((ScalarKind::Float(32), 1))
                                        ) {
                                            return mismatch();
                                        }
                                        cursor += 1;
                                    }
                                    if (mask & 0x0002) != 0 {
                                        if !matches!(
                                            op_kind(cursor),
                                            Some((ScalarKind::Float(32), 1))
                                        ) {
                                            return mismatch();
                                        }
                                        cursor += 1;
                                    }
                                    if (mask & 0x0004) != 0 {
                                        if !matches!(
                                            op_kind(cursor),
                                            Some((ScalarKind::Float(32), _))
                                        ) || !matches!(
                                            op_kind(cursor + 1),
                                            Some((ScalarKind::Float(32), _))
                                        ) {
                                            return mismatch();
                                        }
                                        cursor += 2;
                                    }
                                    if (mask & 0x0008) != 0 {
                                        if !matches!(
                                            op_kind(cursor),
                                            Some((ScalarKind::Int(8 | 16 | 32), 1..=4))
                                        ) {
                                            return mismatch();
                                        }
                                        cursor += 1;
                                    }
                                    if (mask & 0x0010) != 0 {
                                        if !matches!(
                                            op_kind(cursor),
                                            Some((ScalarKind::Int(8 | 16 | 32), 1..=4))
                                        ) {
                                            return mismatch();
                                        }
                                        cursor += 1;
                                    }
                                    if (mask & 0x0020) != 0 {
                                        if ops.get(cursor).is_none() {
                                            return mismatch();
                                        }
                                        cursor += 1;
                                    }
                                    if (mask & 0x0040) != 0 {
                                        if !matches!(
                                            op_kind(cursor),
                                            Some((ScalarKind::Int(8 | 16 | 32), 1))
                                        ) {
                                            return mismatch();
                                        }
                                        cursor += 1;
                                    }
                                    if (mask & 0x0080) != 0
                                        && !matches!(
                                            op_kind(cursor),
                                            Some((ScalarKind::Float(32), 1))
                                        )
                                    {
                                        return mismatch();
                                    }
                                }
                            }
                            Op::RayQueryProceedKHR
                            | Op::RayQueryGetRayTMinKHR
                            | Op::RayQueryGetRayFlagsKHR
                            | Op::RayQueryGetWorldRayOriginKHR
                            | Op::RayQueryGetWorldRayDirectionKHR
                            | Op::RayQueryGetIntersectionCandidateAABBOpaqueKHR
                            | Op::RayQueryGetIntersectionTypeKHR
                            | Op::RayQueryGetIntersectionTKHR
                            | Op::RayQueryGetIntersectionInstanceCustomIndexKHR
                            | Op::RayQueryGetIntersectionInstanceIdKHR
                            | Op::RayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR
                            | Op::RayQueryGetIntersectionGeometryIndexKHR
                            | Op::RayQueryGetIntersectionPrimitiveIndexKHR
                            | Op::RayQueryGetIntersectionBarycentricsKHR
                            | Op::RayQueryGetIntersectionFrontFaceKHR
                            | Op::RayQueryGetIntersectionObjectRayOriginKHR
                            | Op::RayQueryGetIntersectionObjectRayDirectionKHR
                            | Op::RayQueryGetIntersectionObjectToWorldKHR
                            | Op::RayQueryGetIntersectionWorldToObjectKHR
                            | Op::RayQueryGetIntersectionTriangleVertexPositionsKHR => {
                                let rq_ptr_ok = ops
                                    .get(2)
                                    .and_then(|id| val_types.get(id))
                                    .and_then(|t| self.types.get(t))
                                    .is_some_and(|t| {
                                        matches!(
                                            t,
                                            SpirvType::Pointer { pointee_ty, .. }
                                                if matches!(
                                                    self.types.get(pointee_ty),
                                                    Some(SpirvType::RayQueryKHR)
                                                )
                                        )
                                    });
                                if !rq_ptr_ok {
                                    return mismatch();
                                }
                                let has_inter = !matches!(
                                    inst.op,
                                    Op::RayQueryProceedKHR
                                        | Op::RayQueryGetRayTMinKHR
                                        | Op::RayQueryGetRayFlagsKHR
                                        | Op::RayQueryGetWorldRayOriginKHR
                                        | Op::RayQueryGetWorldRayDirectionKHR
                                        | Op::RayQueryGetIntersectionCandidateAABBOpaqueKHR
                                );
                                if has_inter && !matches!(op_kind(3), Some((ScalarKind::Int(32), 1)))
                                {
                                    return mismatch();
                                }
                                let rt_ok = match inst.op {
                                    Op::RayQueryProceedKHR
                                    | Op::RayQueryGetIntersectionCandidateAABBOpaqueKHR
                                    | Op::RayQueryGetIntersectionFrontFaceKHR => {
                                        rt_kind == Some((ScalarKind::Bool, 1))
                                    }
                                    Op::RayQueryGetRayTMinKHR | Op::RayQueryGetIntersectionTKHR => {
                                        rt_kind == Some((ScalarKind::Float(32), 1))
                                    }
                                    Op::RayQueryGetRayFlagsKHR
                                    | Op::RayQueryGetIntersectionTypeKHR
                                    | Op::RayQueryGetIntersectionInstanceCustomIndexKHR
                                    | Op::RayQueryGetIntersectionInstanceIdKHR
                                    | Op::RayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR
                                    | Op::RayQueryGetIntersectionGeometryIndexKHR
                                    | Op::RayQueryGetIntersectionPrimitiveIndexKHR => {
                                        rt_kind == Some((ScalarKind::Int(32), 1))
                                    }
                                    Op::RayQueryGetIntersectionBarycentricsKHR => {
                                        rt_kind == Some((ScalarKind::Float(32), 2))
                                    }
                                    Op::RayQueryGetWorldRayOriginKHR
                                    | Op::RayQueryGetWorldRayDirectionKHR
                                    | Op::RayQueryGetIntersectionObjectRayOriginKHR
                                    | Op::RayQueryGetIntersectionObjectRayDirectionKHR => {
                                        rt_kind == Some((ScalarKind::Float(32), 3))
                                    }
                                    Op::RayQueryGetIntersectionObjectToWorldKHR
                                    | Op::RayQueryGetIntersectionWorldToObjectKHR => matches!(
                                        self.types.get(&rt),
                                        Some(SpirvType::Matrix { col_ty, col_count: 4 })
                                            if scalar_kind(&self.types, *col_ty)
                                                == Some((ScalarKind::Float(32), 3))
                                    ),
                                    Op::RayQueryGetIntersectionTriangleVertexPositionsKHR => {
                                        matches!(
                                            self.types.get(&rt),
                                            Some(SpirvType::Array { elem_ty, len_const_id, .. })
                                                if self.const_as_u32(*len_const_id) == Some(3)
                                                    && scalar_kind(&self.types, *elem_ty)
                                                        == Some((ScalarKind::Float(32), 3))
                                        )
                                    }
                                    _ => false,
                                };
                                if !rt_ok {
                                    return mismatch();
                                }
                            }
                            Op::ImageFetch | Op::ImageRead => {
                                if !matches!(
                                    rt_kind,
                                    Some((
                                        ScalarKind::Float(16 | 32) | ScalarKind::Int(8 | 16 | 32),
                                        1..=4
                                    ))
                                ) || !matches!(op_kind(3), Some((ScalarKind::Int(8 | 16 | 32), 1..=4)))
                                {
                                    return mismatch();
                                }
                                if let Some(&mask) = ops.get(4) {
                                    let mut cursor = 5;
                                    if (mask & 0x0001) != 0 {
                                        if ops.get(cursor).is_none() {
                                            return mismatch();
                                        }
                                        cursor += 1;
                                    }
                                    if (mask & 0x0002) != 0 {
                                        if !matches!(
                                            op_kind(cursor),
                                            Some((ScalarKind::Int(8 | 16 | 32), 1))
                                        ) {
                                            return mismatch();
                                        }
                                        cursor += 1;
                                    }
                                    if (mask & 0x0004) != 0 {
                                        if ops.get(cursor + 1).is_none() {
                                            return mismatch();
                                        }
                                        cursor += 2;
                                    }
                                    if (mask & 0x0008) != 0 {
                                        if !matches!(
                                            op_kind(cursor),
                                            Some((ScalarKind::Int(8 | 16 | 32), 1..=4))
                                        ) {
                                            return mismatch();
                                        }
                                        cursor += 1;
                                    }
                                    if (mask & 0x0010) != 0 {
                                        if !matches!(
                                            op_kind(cursor),
                                            Some((ScalarKind::Int(8 | 16 | 32), 1..=4))
                                        ) {
                                            return mismatch();
                                        }
                                        cursor += 1;
                                    }
                                    if (mask & 0x0020) != 0 {
                                        if ops.get(cursor).is_none() {
                                            return mismatch();
                                        }
                                        cursor += 1;
                                    }
                                    if (mask & 0x0040) != 0
                                        && !matches!(
                                            op_kind(cursor),
                                            Some((ScalarKind::Int(8 | 16 | 32), 1))
                                        )
                                    {
                                        return mismatch();
                                    }
                                }
                            }
                            Op::ExtInst
                                if ops.len() >= 4 && Some(ops[2]) == self.glsl_std_450_id =>
                            {
                                if let Some(ext_op) = GlslStd450Op::from_u32(ops[3]) {
                                    match ext_op {
                                        GlslStd450Op::Round
                                        | GlslStd450Op::RoundEven
                                        | GlslStd450Op::Trunc
                                        | GlslStd450Op::FAbs
                                        | GlslStd450Op::FSign
                                        | GlslStd450Op::Floor
                                        | GlslStd450Op::Ceil
                                        | GlslStd450Op::Fract
                                        | GlslStd450Op::Radians
                                        | GlslStd450Op::Degrees
                                        | GlslStd450Op::Sin
                                        | GlslStd450Op::Cos
                                        | GlslStd450Op::Tan
                                        | GlslStd450Op::Asin
                                        | GlslStd450Op::Acos
                                        | GlslStd450Op::Atan
                                        | GlslStd450Op::Sinh
                                        | GlslStd450Op::Cosh
                                        | GlslStd450Op::Tanh
                                        | GlslStd450Op::Asinh
                                        | GlslStd450Op::Acosh
                                        | GlslStd450Op::Atanh
                                        | GlslStd450Op::Exp
                                        | GlslStd450Op::Log
                                        | GlslStd450Op::Exp2
                                        | GlslStd450Op::Log2
                                        | GlslStd450Op::Sqrt
                                        | GlslStd450Op::InverseSqrt
                                        | GlslStd450Op::Normalize
                                        | GlslStd450Op::MatrixInverse => {
                                            let Some((ScalarKind::Float(w), lanes)) = rt_kind
                                            else {
                                                return mismatch();
                                            };
                                            if op_kind(4) != Some((ScalarKind::Float(w), lanes)) {
                                                return mismatch();
                                            }
                                        }
                                        GlslStd450Op::Atan2
                                        | GlslStd450Op::Pow
                                        | GlslStd450Op::FMin
                                        | GlslStd450Op::FMax
                                        | GlslStd450Op::NMin
                                        | GlslStd450Op::NMax
                                        | GlslStd450Op::Cross
                                        | GlslStd450Op::Reflect => {
                                            let Some((ScalarKind::Float(w), lanes)) = rt_kind
                                            else {
                                                return mismatch();
                                            };
                                            if op_kind(4) != Some((ScalarKind::Float(w), lanes))
                                                || op_kind(5) != Some((ScalarKind::Float(w), lanes))
                                            {
                                                return mismatch();
                                            }
                                        }
                                        GlslStd450Op::Step => {
                                            let Some((ScalarKind::Float(w), lanes)) = rt_kind
                                            else {
                                                return mismatch();
                                            };
                                            if !matches!(op_kind(4), Some((ScalarKind::Float(w0), l0)) if w0 == w && (l0 == lanes || l0 == 1))
                                                || op_kind(5) != Some((ScalarKind::Float(w), lanes))
                                            {
                                                return mismatch();
                                            }
                                        }
                                        GlslStd450Op::FClamp
                                        | GlslStd450Op::NClamp
                                        | GlslStd450Op::FMix
                                        | GlslStd450Op::SmoothStep
                                        | GlslStd450Op::Fma
                                        | GlslStd450Op::FaceForward => {
                                            let Some((ScalarKind::Float(w), _)) = rt_kind else {
                                                return mismatch();
                                            };
                                            for arg_i in 4..7 {
                                                if !matches!(op_kind(arg_i), Some((ScalarKind::Float(wa), _)) if wa == w)
                                                {
                                                    return mismatch();
                                                }
                                            }
                                        }
                                        GlslStd450Op::Refract => {
                                            // Per GLSL 4.50 §8.5, `eta` may be any floating-point
                                            // scalar (e.g. `f32` when `I` and `N` are `dvecN`).
                                            let Some((ScalarKind::Float(w), lanes)) = rt_kind
                                            else {
                                                return mismatch();
                                            };
                                            if op_kind(4) != Some((ScalarKind::Float(w), lanes))
                                                || op_kind(5) != Some((ScalarKind::Float(w), lanes))
                                                || !matches!(
                                                    op_kind(6),
                                                    Some((ScalarKind::Float(_), 1))
                                                )
                                            {
                                                return mismatch();
                                            }
                                        }
                                        GlslStd450Op::Modf => {
                                            let Some((ScalarKind::Float(w), lanes)) = rt_kind
                                            else {
                                                return mismatch();
                                            };
                                            let ptr_ok = ops
                                                .get(5)
                                                .and_then(|id| val_types.get(id))
                                                .and_then(|pty| self.types.get(pty))
                                                .is_some_and(|t| matches!(
                                                    t,
                                                    SpirvType::Pointer { pointee_ty, .. }
                                                        if scalar_kind(&self.types, *pointee_ty)
                                                            == Some((ScalarKind::Float(w), lanes))
                                                ));
                                            if op_kind(4) != Some((ScalarKind::Float(w), lanes))
                                                || !ptr_ok
                                            {
                                                return mismatch();
                                            }
                                        }
                                        GlslStd450Op::ModfStruct => {
                                            let Some((ScalarKind::Float(w), lanes)) = op_kind(4)
                                            else {
                                                return mismatch();
                                            };
                                            let struct_ok = matches!(
                                                self.types.get(&rt),
                                                Some(SpirvType::Struct { member_tys, .. })
                                                    if member_tys.len() == 2
                                                        && scalar_kind(&self.types, member_tys[0])
                                                            == Some((ScalarKind::Float(w), lanes))
                                                        && scalar_kind(&self.types, member_tys[1])
                                                            == Some((ScalarKind::Float(w), lanes))
                                            );
                                            if !struct_ok {
                                                return mismatch();
                                            }
                                        }
                                        GlslStd450Op::Frexp => {
                                            let Some((ScalarKind::Float(w), lanes)) = rt_kind
                                            else {
                                                return mismatch();
                                            };
                                            let ptr_ok = ops
                                                .get(5)
                                                .and_then(|id| val_types.get(id))
                                                .and_then(|pty| self.types.get(pty))
                                                .is_some_and(|t| matches!(
                                                    t,
                                                    SpirvType::Pointer { pointee_ty, .. }
                                                        if scalar_kind(&self.types, *pointee_ty)
                                                            == Some((ScalarKind::Int(32), lanes))
                                                ));
                                            if op_kind(4) != Some((ScalarKind::Float(w), lanes))
                                                || !ptr_ok
                                            {
                                                return mismatch();
                                            }
                                        }
                                        GlslStd450Op::FrexpStruct => {
                                            let Some((ScalarKind::Float(w), lanes)) = op_kind(4)
                                            else {
                                                return mismatch();
                                            };
                                            let struct_ok = matches!(
                                                self.types.get(&rt),
                                                Some(SpirvType::Struct { member_tys, .. })
                                                    if member_tys.len() == 2
                                                        && scalar_kind(&self.types, member_tys[0])
                                                            == Some((ScalarKind::Float(w), lanes))
                                                        && scalar_kind(&self.types, member_tys[1])
                                                            == Some((ScalarKind::Int(32), lanes))
                                            );
                                            if !struct_ok {
                                                return mismatch();
                                            }
                                        }
                                        GlslStd450Op::Ldexp => {
                                            let Some((ScalarKind::Float(w), lanes)) = rt_kind
                                            else {
                                                return mismatch();
                                            };
                                            if op_kind(4) != Some((ScalarKind::Float(w), lanes))
                                                || !matches!(
                                                    op_kind(5),
                                                    Some((ScalarKind::Int(_), l)) if l == lanes
                                                )
                                            {
                                                return mismatch();
                                            }
                                        }
                                        GlslStd450Op::IMix => {
                                            let Some((ScalarKind::Int(w), lanes)) = rt_kind else {
                                                return mismatch();
                                            };
                                            if op_kind(4) != Some((ScalarKind::Int(w), lanes))
                                                || op_kind(5) != Some((ScalarKind::Int(w), lanes))
                                                || op_kind(6) != Some((ScalarKind::Int(w), lanes))
                                            {
                                                return mismatch();
                                            }
                                        }
                                        GlslStd450Op::Length | GlslStd450Op::Determinant => {
                                            let Some((ScalarKind::Float(w), 1)) = rt_kind else {
                                                return mismatch();
                                            };
                                            if !matches!(op_kind(4), Some((ScalarKind::Float(wa), _)) if wa == w)
                                            {
                                                return mismatch();
                                            }
                                        }
                                        GlslStd450Op::Distance => {
                                            let Some((ScalarKind::Float(w), 1)) = rt_kind else {
                                                return mismatch();
                                            };
                                            let (
                                                Some((ScalarKind::Float(wa), la)),
                                                Some((ScalarKind::Float(wb), lb)),
                                            ) = (op_kind(4), op_kind(5))
                                            else {
                                                return mismatch();
                                            };
                                            if wa != w || wb != w || la != lb {
                                                return mismatch();
                                            }
                                        }
                                        GlslStd450Op::PackSnorm4x8
                                        | GlslStd450Op::PackUnorm4x8
                                        | GlslStd450Op::PackSnorm2x16
                                        | GlslStd450Op::PackUnorm2x16
                                        | GlslStd450Op::PackHalf2x16 => {
                                            if !matches!(rt_kind, Some((ScalarKind::Int(32), 1)))
                                                || !matches!(
                                                    op_kind(4),
                                                    Some((ScalarKind::Float(32), _))
                                                )
                                            {
                                                return mismatch();
                                            }
                                        }
                                        GlslStd450Op::UnpackSnorm2x16
                                        | GlslStd450Op::UnpackUnorm2x16
                                        | GlslStd450Op::UnpackHalf2x16
                                        | GlslStd450Op::UnpackSnorm4x8
                                        | GlslStd450Op::UnpackUnorm4x8 => {
                                            if !matches!(rt_kind, Some((ScalarKind::Float(32), _)))
                                                || !matches!(
                                                    op_kind(4),
                                                    Some((ScalarKind::Int(32), 1))
                                                )
                                            {
                                                return mismatch();
                                            }
                                        }
                                        GlslStd450Op::SAbs | GlslStd450Op::SSign => {
                                            let Some((ScalarKind::Int(w), lanes)) = rt_kind else {
                                                return mismatch();
                                            };
                                            if op_kind(4) != Some((ScalarKind::Int(w), lanes)) {
                                                return mismatch();
                                            }
                                        }
                                        GlslStd450Op::FindILsb
                                        | GlslStd450Op::FindSMsb
                                        | GlslStd450Op::FindUMsb => {
                                            let Some((ScalarKind::Int(32), lanes)) = rt_kind else {
                                                return mismatch();
                                            };
                                            if op_kind(4) != Some((ScalarKind::Int(32), lanes)) {
                                                return mismatch();
                                            }
                                        }
                                        GlslStd450Op::SMin
                                        | GlslStd450Op::SMax
                                        | GlslStd450Op::UMin
                                        | GlslStd450Op::UMax => {
                                            let Some((ScalarKind::Int(w), lanes)) = rt_kind else {
                                                return mismatch();
                                            };
                                            if op_kind(4) != Some((ScalarKind::Int(w), lanes))
                                                || op_kind(5) != Some((ScalarKind::Int(w), lanes))
                                            {
                                                return mismatch();
                                            }
                                        }
                                        GlslStd450Op::SClamp | GlslStd450Op::UClamp => {
                                            let Some((ScalarKind::Int(w), lanes)) = rt_kind else {
                                                return mismatch();
                                            };
                                            if op_kind(4) != Some((ScalarKind::Int(w), lanes))
                                                || op_kind(5) != Some((ScalarKind::Int(w), lanes))
                                                || op_kind(6) != Some((ScalarKind::Int(w), lanes))
                                            {
                                                return mismatch();
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            _ => {}
                        }
                    } else {
                        let ops = &inst.operands;
                        let is_rq_ptr = |idx: usize| -> bool {
                            ops.get(idx)
                                .and_then(|id| val_types.get(id))
                                .and_then(|t| self.types.get(t))
                                .is_some_and(|t| {
                                    matches!(
                                        t,
                                        SpirvType::Pointer { pointee_ty, .. }
                                            if matches!(
                                                self.types.get(pointee_ty),
                                                Some(SpirvType::RayQueryKHR)
                                            )
                                    )
                                })
                        };
                        let void_op_kind = |idx: usize| -> Option<(ScalarKind, u32)> {
                            let id = *ops.get(idx)?;
                            let tid = *val_types.get(&id)?;
                            scalar_kind(&self.types, tid)
                        };
                        let bad_void_rq = match inst.op {
                            Op::RayQueryInitializeKHR => {
                                let is_accel = ops
                                    .get(1)
                                    .and_then(|id| val_types.get(id))
                                    .and_then(|tid| self.types.get(tid))
                                    .is_some_and(|t| {
                                        matches!(t, SpirvType::AccelerationStructureKHR)
                                    });
                                ops.len() < 8
                                    || !is_rq_ptr(0)
                                    || !is_accel
                                    || !matches!(void_op_kind(2), Some((ScalarKind::Int(32), 1)))
                                    || !matches!(void_op_kind(3), Some((ScalarKind::Int(32), 1)))
                                    || !matches!(void_op_kind(4), Some((ScalarKind::Float(32), 3)))
                                    || !matches!(void_op_kind(5), Some((ScalarKind::Float(32), 1)))
                                    || !matches!(void_op_kind(6), Some((ScalarKind::Float(32), 3)))
                                    || !matches!(void_op_kind(7), Some((ScalarKind::Float(32), 1)))
                            }
                            Op::RayQueryTerminateKHR | Op::RayQueryConfirmIntersectionKHR => {
                                ops.is_empty() || !is_rq_ptr(0)
                            }
                            Op::RayQueryGenerateIntersectionKHR => {
                                ops.len() < 2
                                    || !is_rq_ptr(0)
                                    || !matches!(void_op_kind(1), Some((ScalarKind::Float(32), 1)))
                            }
                            Op::ImageWrite => {
                                let base_bad = ops.len() < 3
                                    || !matches!(
                                        void_op_kind(1),
                                        Some((ScalarKind::Int(8 | 16 | 32), 1..=4))
                                    )
                                    || !matches!(
                                        void_op_kind(2),
                                        Some((
                                            ScalarKind::Float(16 | 32)
                                                | ScalarKind::Int(8 | 16 | 32),
                                            1..=4
                                        ))
                                    );
                                let mut sample_bad = false;
                                if !base_bad {
                                    if let Some(&mask) = ops.get(3) {
                                        let mut cursor = 4;
                                        if (mask & 0x0001) != 0 {
                                            cursor += 1;
                                        }
                                        if (mask & 0x0002) != 0 {
                                            cursor += 1;
                                        }
                                        if (mask & 0x0004) != 0 {
                                            cursor += 2;
                                        }
                                        if (mask & 0x0008) != 0 {
                                            cursor += 1;
                                        }
                                        if (mask & 0x0010) != 0 {
                                            cursor += 1;
                                        }
                                        if (mask & 0x0020) != 0 {
                                            cursor += 1;
                                        }
                                        if (mask & 0x0040) != 0
                                            && !matches!(
                                                void_op_kind(cursor),
                                                Some((ScalarKind::Int(8 | 16 | 32), 1))
                                            )
                                        {
                                            sample_bad = true;
                                        }
                                    }
                                }
                                base_bad || sample_bad
                            }
                            _ => false,
                        };
                        if bad_void_rq {
                            return Err(SpirvValidationError::TypeMismatch {
                                op: inst.op,
                                id: ops.first().copied().unwrap_or(0),
                            });
                        }
                    }
                }
            }
        }

        // 6. Entry-point limits (matching VkPhysicalDeviceLimits).
        for ep in &self.entry_points {
            if ep.model == ExecutionModel::Geometry
                && (ep.geom_max_vertices > MAX_GEOMETRY_OUTPUT_VERTICES
                    || ep.geom_invocations > MAX_GEOMETRY_INVOCATIONS)
            {
                return Err(SpirvValidationError::GeometryLimitsExceeded {
                    max_vertices: ep.geom_max_vertices,
                    invocations: ep.geom_invocations,
                });
            }
            if ep.model == ExecutionModel::GLCompute {
                let [lx, ly, lz] = ep.local_size;
                let inv = (lx as u64)
                    .saturating_mul(ly as u64)
                    .saturating_mul(lz as u64);
                if lx == 0
                    || ly == 0
                    || lz == 0
                    || lx > MAX_COMPUTE_WORKGROUP_SIZE[0]
                    || ly > MAX_COMPUTE_WORKGROUP_SIZE[1]
                    || lz > MAX_COMPUTE_WORKGROUP_SIZE[2]
                    || inv > MAX_COMPUTE_WORKGROUP_INVOCATIONS as u64
                {
                    return Err(SpirvValidationError::ComputeWorkgroupSizeExceeded {
                        local_size: ep.local_size,
                    });
                }
            }
        }

        Ok(())
    }
}

/// Maximum `OutputVertices` allowed for Geometry shaders (matches `maxGeometryOutputVertices`).
pub const MAX_GEOMETRY_OUTPUT_VERTICES: u32 = 256;
/// Maximum `Invocations` allowed for Geometry shaders (matches `maxGeometryShaderInvocations`).
pub const MAX_GEOMETRY_INVOCATIONS: u32 = 128;
/// Maximum compute `LocalSize` per axis (matches `maxComputeWorkGroupSize`).
pub const MAX_COMPUTE_WORKGROUP_SIZE: [u32; 3] = [1024, 1024, 64];
/// Maximum total compute workgroup invocations (matches `maxComputeWorkGroupInvocations`).
pub const MAX_COMPUTE_WORKGROUP_INVOCATIONS: u32 = 1024;

/// Errors reported by [`SpirvModule::validate_for_jit`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpirvValidationError {
    InvalidId(u32),
    DuplicateId(u32),
    InvalidScalarWidth(u32, u32),
    InvalidVectorCount { ty_id: u32, count: u32 },
    InvalidMatrixCount { ty_id: u32, count: u32 },
    CyclicType(u32),
    TypeNestingTooDeep(u32),
    CyclicConstant(u32),
    WorkgroupMemoryTooLarge(u64),
    LocalMemoryTooLarge(u64),
    DuplicateBlockLabel(u32),
    MissingBlockTarget(u32),
    InvalidSelfMerge(u32),
    MalformedPhi(u32),
    InvalidCompositeConstant(u32),
    UndefinedType(u32),
    InvalidType(u32),
    TypeMismatch { op: Op, id: u32 },
    GeometryLimitsExceeded { max_vertices: u32, invocations: u32 },
    ComputeWorkgroupSizeExceeded { local_size: [u32; 3] },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_inst(op: Op, ops: &[u32]) -> Vec<u32> {
        let wc = (ops.len() + 1) as u32;
        let mut v = vec![(wc << 16) | (op as u16 as u32)];
        v.extend_from_slice(ops);
        v
    }

    fn base_header(bound: u32) -> Vec<u32> {
        vec![crate::SPIRV_MAGIC, 0x0001_0600, 0, bound, 0]
    }

    #[test]
    fn read_clock_requires_subgroup_or_device_scope_and_an_unsigned_64_bit_result() {
        // `scope_const` is the `OpConstant` operands after the result id 6; `extra` follows Scope.
        let validate_words = |result_ty: u32, scope_ty: u32, scope_const: &[u32], extra: &[u32]| {
            let mut w = base_header(20);
            w.extend(mk_inst(Op::TypeVoid, &[1]));
            w.extend(mk_inst(Op::TypeFunction, &[2, 1]));
            w.extend(mk_inst(Op::TypeInt, &[3, 32, 0]));
            w.extend(mk_inst(Op::TypeInt, &[4, 64, 0]));
            w.extend(mk_inst(Op::TypeVector, &[5, 3, 2]));
            w.extend(mk_inst(Op::TypeInt, &[10, 64, 1]));
            w.extend(mk_inst(Op::TypeInt, &[11, 32, 1]));
            w.extend(mk_inst(Op::TypeVector, &[12, 11, 2]));
            w.extend(mk_inst(Op::TypeFloat, &[14, 32]));
            w.extend(mk_inst(Op::TypeInt, &[15, 16, 0]));
            w.extend(mk_inst(Op::TypeVector, &[16, 3, 3]));
            w.extend(mk_inst(Op::TypeFloat, &[17, 64]));
            if result_ty == 13 {
                w.extend(mk_inst(Op::TypeMatrix, &[13, 3, 2]));
            }
            w.extend(mk_inst(
                Op::Constant,
                &[&[scope_ty, 6][..], scope_const].concat(),
            ));
            w.extend(mk_inst(Op::Function, &[1, 7, 0, 2]));
            w.extend(mk_inst(Op::Label, &[8]));
            w.extend(mk_inst(
                Op::ReadClockKHR,
                &[&[result_ty, 9, 6][..], extra].concat(),
            ));
            w.extend(mk_inst(Op::Return, &[]));
            w.extend(mk_inst(Op::FunctionEnd, &[]));
            SpirvModule::from_words(&w).unwrap().validate_for_jit()
        };
        let validate = |result_ty, scope| validate_words(result_ty, 3, &[scope], &[]);
        // Scope 1 is Device and 3 is Subgroup (VUID-StandaloneSpirv-OpReadClockKHR-04652).
        for result_ty in [4, 5] {
            for scope in [1, 3] {
                assert!(validate(result_ty, scope).is_ok(), "{result_ty} {scope}");
            }
            for scope in [0, 2, 4] {
                assert!(validate(result_ty, scope).is_err(), "{result_ty} {scope}");
            }
        }
        // `OpTypeMatrix %u32 2` never gets as far as the read: its columns must be float vectors.
        assert_eq!(validate(13, 3), Err(SpirvValidationError::InvalidType(13)));
        // A signed 32-bit Scope constant is still a 32-bit integer.
        assert!(validate_words(4, 11, &[3], &[]).is_ok());

        let mut accepted = Vec::new();
        for (what, ty) in [
            ("u32", 3),
            ("i64", 10),
            ("ivec2", 12),
            ("uvec3", 16),
            ("f64", 17),
        ] {
            if validate(ty, 3).is_ok() {
                accepted.push(format!("result type {what}"));
            }
        }
        for scope in [1, 3] {
            for (what, ty, words) in [
                ("f32", 14, &[scope][..]),
                ("u64", 4, &[scope, 0]),
                ("u16", 15, &[scope]),
            ] {
                if validate_words(4, ty, words, &[]).is_ok() {
                    accepted.push(format!("{what} Scope constant with the bits of {scope}"));
                }
            }
        }
        if validate_words(4, 3, &[3], &[6]).is_ok() {
            accepted.push("operand after Scope".into());
        }
        assert!(accepted.is_empty(), "accepted: {accepted:#?}");
    }

    #[test]
    fn specialization_select_handles_null_lanes_and_scalar_conditions() {
        let mut w = base_header(13);
        w.extend(mk_inst(Op::TypeBool, &[1]));
        w.extend(mk_inst(Op::TypeInt, &[2, 32, 0]));
        w.extend(mk_inst(Op::TypeVector, &[3, 1, 2]));
        w.extend(mk_inst(Op::TypeVector, &[4, 2, 2]));
        w.extend(mk_inst(Op::SpecConstantTrue, &[1, 5]));
        w.extend(mk_inst(Op::ConstantFalse, &[1, 6]));
        w.extend(mk_inst(Op::SpecConstantComposite, &[3, 7, 5, 6]));
        w.extend(mk_inst(Op::Constant, &[2, 8, 42]));
        w.extend(mk_inst(Op::ConstantComposite, &[4, 9, 8, 8]));
        w.extend(mk_inst(Op::ConstantNull, &[4, 10]));
        w.extend(mk_inst(
            Op::SpecConstantOp,
            &[4, 11, Op::Select as u32, 7, 10, 9],
        ));
        w.extend(mk_inst(
            Op::SpecConstantOp,
            &[4, 12, Op::Select as u32, 5, 9, 10],
        ));

        let module = SpirvModule::from_words(&w).unwrap();
        for (id, expected) in [(11, [0, 8]), (12, [8, 8])] {
            let SpirvConst::Composite { constituents, .. } = &module.consts[&id] else {
                panic!("expected a vector");
            };
            assert_eq!(constituents.as_slice(), expected);
        }
    }

    #[test]
    fn specialization_comparison_drives_workgroup_size() {
        let mut w = base_header(16);
        w.extend(mk_inst(Op::EntryPoint, &[5, 1, 0x6e69616d, 0]));
        w.extend(mk_inst(
            Op::ExecutionModeId,
            &[1, ExecutionMode::LocalSizeId as u32, 14, 15, 6],
        ));
        w.extend(mk_inst(Op::Decorate, &[8, Decoration::SpecId as u32, 0]));
        w.extend(mk_inst(Op::TypeBool, &[2]));
        w.extend(mk_inst(Op::TypeInt, &[3, 32, 0]));
        w.extend(mk_inst(Op::TypeVector, &[4, 2, 2]));
        w.extend(mk_inst(Op::TypeVector, &[5, 3, 2]));
        w.extend(mk_inst(Op::Constant, &[3, 6, 1]));
        w.extend(mk_inst(Op::Constant, &[3, 7, 64]));
        w.extend(mk_inst(Op::SpecConstant, &[3, 8, 64]));
        w.extend(mk_inst(Op::SpecConstantComposite, &[5, 9, 8, 6]));
        w.extend(mk_inst(Op::ConstantComposite, &[5, 10, 6, 6]));
        w.extend(mk_inst(Op::ConstantComposite, &[5, 11, 7, 7]));
        w.extend(mk_inst(
            Op::SpecConstantOp,
            &[4, 12, Op::UGreaterThan as u32, 9, 10],
        ));
        w.extend(mk_inst(
            Op::SpecConstantOp,
            &[5, 13, Op::Select as u32, 12, 11, 10],
        ));
        w.extend(mk_inst(
            Op::SpecConstantOp,
            &[3, 14, Op::CompositeExtract as u32, 13, 0],
        ));
        w.extend(mk_inst(
            Op::SpecConstantOp,
            &[3, 15, Op::CompositeExtract as u32, 13, 1],
        ));

        let default = SpirvModule::from_words(&w).unwrap();
        assert_eq!(default.entry_points[0].local_size, [64, 1, 1]);
        let changed = SpirvModule::from_words_with_spec(&w, &HashMap::from([(0, 1)])).unwrap();
        assert_eq!(changed.entry_points[0].local_size, [1, 1, 1]);
    }

    #[test]
    fn signed_and_unsigned_vector_comparisons_against_zero() {
        let mut w = base_header(14);
        w.extend(mk_inst(Op::TypeBool, &[1]));
        w.extend(mk_inst(Op::TypeInt, &[2, 16, 1]));
        w.extend(mk_inst(Op::TypeVector, &[3, 1, 3]));
        w.extend(mk_inst(Op::TypeVector, &[4, 2, 3]));
        w.extend(mk_inst(Op::Constant, &[2, 5, u32::MAX]));
        w.extend(mk_inst(Op::Constant, &[2, 6, 0]));
        w.extend(mk_inst(Op::Constant, &[2, 7, 1]));
        w.extend(mk_inst(Op::ConstantComposite, &[4, 8, 5, 6, 7]));
        w.extend(mk_inst(Op::ConstantNull, &[4, 9]));
        w.extend(mk_inst(
            Op::SpecConstantOp,
            &[3, 10, Op::SLessThan as u32, 8, 9],
        ));
        w.extend(mk_inst(
            Op::SpecConstantOp,
            &[3, 11, Op::UGreaterThan as u32, 8, 9],
        ));
        w.extend(mk_inst(
            Op::SpecConstantOp,
            &[3, 12, Op::IEqual as u32, 8, 9],
        ));
        w.extend(mk_inst(
            Op::SpecConstantOp,
            &[3, 13, Op::LogicalNotEqual as u32, 10, 11],
        ));
        let m = SpirvModule::from_words(&w).unwrap();
        for (id, expected) in [
            (10, [1, 0, 0]),
            (11, [1, 0, 1]),
            (12, [0, 1, 0]),
            (13, [0, 0, 1]),
        ] {
            let SpirvConst::Composite { constituents, .. } = &m.consts[&id] else {
                panic!("expected a comparison vector");
            };
            let lanes: Vec<_> = constituents
                .iter()
                .map(|&id| m.const_as_u32(id).unwrap())
                .collect();
            assert_eq!(lanes, expected);
        }
    }

    #[test]
    fn vector_select_specializes_each_workgroup_dimension() {
        let mut w = base_header(18);
        w.extend(mk_inst(Op::EntryPoint, &[5, 1, 0x6e69616d, 0]));
        w.extend(mk_inst(
            Op::ExecutionModeId,
            &[1, ExecutionMode::LocalSizeId as u32, 2, 17, 3],
        ));
        w.extend(mk_inst(Op::Decorate, &[4, Decoration::SpecId as u32, 0]));
        w.extend(mk_inst(Op::TypeBool, &[7]));
        w.extend(mk_inst(Op::TypeInt, &[8, 32, 0]));
        w.extend(mk_inst(Op::TypeVector, &[9, 7, 2]));
        w.extend(mk_inst(Op::TypeVector, &[10, 8, 2]));
        w.extend(mk_inst(Op::Constant, &[8, 3, 1]));
        w.extend(mk_inst(Op::Constant, &[8, 11, 4]));
        w.extend(mk_inst(Op::ConstantFalse, &[7, 12]));
        w.extend(mk_inst(Op::SpecConstantTrue, &[7, 4]));
        w.extend(mk_inst(Op::SpecConstantComposite, &[9, 13, 4, 12]));
        w.extend(mk_inst(Op::ConstantComposite, &[10, 14, 11, 3]));
        w.extend(mk_inst(Op::ConstantComposite, &[10, 15, 3, 11]));
        w.extend(mk_inst(
            Op::SpecConstantOp,
            &[10, 16, Op::Select as u32, 13, 14, 15],
        ));
        w.extend(mk_inst(
            Op::SpecConstantOp,
            &[8, 2, Op::CompositeExtract as u32, 16, 0],
        ));
        w.extend(mk_inst(
            Op::SpecConstantOp,
            &[8, 17, Op::CompositeExtract as u32, 16, 1],
        ));

        let default = SpirvModule::from_words(&w).unwrap();
        assert_eq!(default.entry_points[0].local_size, [4, 4, 1]);
        let changed = SpirvModule::from_words_with_spec(&w, &HashMap::from([(0, 0)])).unwrap();
        assert_eq!(changed.entry_points[0].local_size, [1, 4, 1]);
    }

    #[test]
    fn vector_arithmetic_specializes_each_workgroup_dimension() {
        // glslang emits `gl_WorkGroupSize / 2u` as this `OpSpecConstantOp %v3uint UDiv`.
        let mut w = base_header(16);
        w.extend(mk_inst(Op::EntryPoint, &[5, 1, 0x6e69616d, 0]));
        w.extend(mk_inst(
            Op::ExecutionModeId,
            &[1, ExecutionMode::LocalSizeId as u32, 11, 12, 13],
        ));
        w.extend(mk_inst(Op::Decorate, &[4, Decoration::SpecId as u32, 0]));
        w.extend(mk_inst(Op::TypeInt, &[2, 32, 0]));
        w.extend(mk_inst(Op::TypeVector, &[3, 2, 3]));
        w.extend(mk_inst(Op::SpecConstant, &[2, 4, 16]));
        w.extend(mk_inst(Op::Constant, &[2, 5, 8]));
        w.extend(mk_inst(Op::Constant, &[2, 6, 2]));
        w.extend(mk_inst(Op::SpecConstantComposite, &[3, 7, 4, 5, 6]));
        w.extend(mk_inst(Op::ConstantComposite, &[3, 8, 6, 6, 6]));
        w.extend(mk_inst(Op::SpecConstantOp, &[3, 9, Op::UDiv as u32, 7, 8]));
        for (id, lane) in [(11, 0), (12, 1), (13, 2)] {
            w.extend(mk_inst(
                Op::SpecConstantOp,
                &[2, id, Op::CompositeExtract as u32, 9, lane],
            ));
        }

        let default = SpirvModule::from_words(&w).unwrap();
        assert_eq!(default.entry_points[0].local_size, [8, 4, 1]);
        let changed = SpirvModule::from_words_with_spec(&w, &HashMap::from([(0, 64)])).unwrap();
        assert_eq!(changed.entry_points[0].local_size, [32, 4, 1]);
    }

    #[test]
    fn specialization_fconvert_rounds_at_the_smallest_half_subnormal() {
        let mut w = base_header(5);
        w.extend(mk_inst(Op::Decorate, &[3, Decoration::SpecId as u32, 0]));
        w.extend(mk_inst(Op::TypeFloat, &[1, 32]));
        w.extend(mk_inst(Op::TypeFloat, &[2, 16]));
        w.extend(mk_inst(Op::SpecConstant, &[1, 3, 0]));
        w.extend(mk_inst(Op::SpecConstantOp, &[2, 4, Op::FConvert as u32, 3]));

        // The midpoint between zero and the smallest half subnormal is 2^-25.
        for (input, expected) in [
            (0x32ff_ffff, 0),
            (0x3300_0000, 0),
            (0x3300_0001, 1),
            (0x337f_ffff, 1),
            (0x3380_0000, 1),
            (0x33c0_0000, 2),
        ] {
            for sign in [0, 0x8000_0000u32] {
                let bits = input | sign;
                let spec = HashMap::from([(0, u64::from(bits))]);
                let m = SpirvModule::from_words_with_spec(&w, &spec).unwrap();
                assert_eq!(
                    m.const_as_u32(4),
                    Some(expected | (sign >> 16)),
                    "{bits:#x}"
                );
            }
        }
    }

    #[test]
    fn specialization_vector_ops_fold_each_lane() {
        const I32: u32 = 2;
        const F32: u32 = 3;
        const BOOL_V: u32 = 5;
        const I32_V: u32 = 6;
        const I16_V: u32 = 7;
        const F32_V: u32 = 8;
        const F16_V: u32 = 9;
        const A: u32 = 20; // (-7, 9, 0), with a null last lane
        const B: u32 = 21; // (3, -4, 5)
        const NULL: u32 = 22;
        const F: u32 = 23; // (1.0, 0.1, -2.0)
        const P: u32 = 24; // (true, true, false)
        const Q: u32 = 25; // (true, false, false)
        const UNDEF: u32 = 28;
        let cases: &[(Op, u32, &[u32], [i32; 3])] = &[
            (Op::IAdd, I32_V, &[A, B], [-4, 5, 5]),
            (Op::IAdd, I32_V, &[B, NULL], [3, -4, 5]),
            (Op::IAdd, I32_V, &[UNDEF, B], [3, -4, 5]),
            (Op::ISub, I32_V, &[A, B], [-10, 13, -5]),
            (Op::IMul, I32_V, &[A, B], [-21, -36, 0]),
            (Op::UDiv, I32_V, &[A, B], [0x5555_5553, 0, 0]),
            (Op::SDiv, I32_V, &[A, B], [-2, -2, 0]),
            (Op::UMod, I32_V, &[A, B], [0, 9, 0]),
            (Op::SRem, I32_V, &[A, B], [-1, 1, 0]),
            (Op::SMod, I32_V, &[A, B], [2, -3, 0]),
            (Op::SNegate, I32_V, &[A], [7, -9, 0]),
            (Op::Not, I32_V, &[A], [6, !9, !0]),
            (Op::BitwiseAnd, I32_V, &[A, B], [1, 8, 0]),
            (Op::BitwiseOr, I32_V, &[A, B], [-5, -3, 5]),
            (Op::BitwiseXor, I32_V, &[A, B], [-6, -11, 5]),
            (Op::ShiftLeftLogical, I32_V, &[A, 26], [-14, 36, 0]),
            (Op::ShiftRightLogical, I32_V, &[A, 26], [0x7FFF_FFFC, 2, 0]),
            (Op::ShiftRightArithmetic, I32_V, &[A, 26], [-4, 2, 0]),
            (Op::SConvert, I16_V, &[A], [0xFFF9, 9, 0]),
            (Op::UConvert, I16_V, &[A], [0xFFF9, 9, 0]),
            (Op::FConvert, F16_V, &[F], [0x3C00, 0x2E66, 0xC000]),
            (
                Op::QuantizeToF16,
                F32_V,
                &[F],
                [0x3F80_0000, 0x3DCC_C000, 0xC000_0000u32 as i32],
            ),
            (Op::LogicalAnd, BOOL_V, &[P, Q], [1, 0, 0]),
            (Op::LogicalOr, BOOL_V, &[P, Q], [1, 1, 0]),
            (Op::LogicalNot, BOOL_V, &[P], [0, 0, 1]),
        ];
        let mut w = base_header(100);
        w.extend(mk_inst(Op::TypeBool, &[1]));
        w.extend(mk_inst(Op::TypeInt, &[I32, 32, 1]));
        w.extend(mk_inst(Op::TypeFloat, &[F32, 32]));
        w.extend(mk_inst(Op::TypeInt, &[4, 16, 1]));
        w.extend(mk_inst(Op::TypeFloat, &[10, 16]));
        for (vec_ty, elem_ty) in [
            (BOOL_V, 1),
            (I32_V, I32),
            (I16_V, 4),
            (F32_V, F32),
            (F16_V, 10),
        ] {
            w.extend(mk_inst(Op::TypeVector, &[vec_ty, elem_ty, 3]));
        }
        for (id, v) in [
            (11, -7i32),
            (12, 9),
            (13, 3),
            (14, -4),
            (15, 5),
            (16, 1),
            (17, 2),
        ] {
            w.extend(mk_inst(Op::Constant, &[I32, id, v as u32]));
        }
        for (id, v) in [(30, 1.0f32), (31, 0.1), (32, -2.0)] {
            w.extend(mk_inst(Op::Constant, &[F32, id, v.to_bits()]));
        }
        w.extend(mk_inst(Op::ConstantTrue, &[1, 18]));
        w.extend(mk_inst(Op::ConstantFalse, &[1, 19]));
        w.extend(mk_inst(Op::ConstantNull, &[I32_V, NULL]));
        w.extend(mk_inst(Op::Undef, &[I32_V, UNDEF]));
        w.extend(mk_inst(Op::ConstantComposite, &[I32_V, 27, 11, 12, 15]));
        w.extend(mk_inst(
            Op::SpecConstantOp,
            &[I32_V, A, Op::VectorShuffle as u32, 27, NULL, 0, 1, 3],
        ));
        w.extend(mk_inst(Op::ConstantComposite, &[I32_V, B, 13, 14, 15]));
        w.extend(mk_inst(Op::ConstantComposite, &[I32_V, 26, 16, 17, 16]));
        w.extend(mk_inst(Op::ConstantComposite, &[F32_V, F, 30, 31, 32]));
        w.extend(mk_inst(Op::ConstantComposite, &[BOOL_V, P, 18, 18, 19]));
        w.extend(mk_inst(Op::ConstantComposite, &[BOOL_V, Q, 18, 19, 19]));
        for (i, (op, res_ty, args, _)) in cases.iter().enumerate() {
            let mut ops = vec![*res_ty, 40 + i as u32, *op as u32];
            ops.extend_from_slice(args);
            w.extend(mk_inst(Op::SpecConstantOp, &ops));
        }

        let m = SpirvModule::from_words(&w).unwrap();
        assert!(m.validate_for_jit().is_ok());
        assert!(m.consts.keys().all(|&id| id < m.header.bound));
        for (i, (op, res_ty, _, expected)) in cases.iter().enumerate() {
            let Some(SpirvConst::Composite {
                ty_id,
                constituents,
            }) = m.consts.get(&(40 + i as u32))
            else {
                panic!("{op:?}: expected a vector");
            };
            let lanes: Vec<_> = constituents
                .iter()
                .map(|&id| m.const_as_u32(id).unwrap() as i32)
                .collect();
            assert_eq!(
                (ty_id, lanes.as_slice()),
                (res_ty, expected.as_slice()),
                "{op:?}"
            );
        }
    }

    #[test]
    fn specialization_vector_ops_reject_invalid_vector_types() {
        let mut w = base_header(8);
        w.extend(mk_inst(Op::TypeInt, &[1, 32, 0]));
        w.extend(mk_inst(Op::TypeVector, &[2, 2, 2])); // its own element type
        w.extend(mk_inst(Op::TypeVector, &[3, 1, 5]));
        for ty in [2, 3] {
            w.extend(mk_inst(Op::ConstantNull, &[ty, ty + 2]));
            w.extend(mk_inst(
                Op::SpecConstantOp,
                &[ty, ty + 4, Op::Not as u32, ty + 2],
            ));
        }
        let m = SpirvModule::from_words(&w).expect("parse");
        assert!(matches!(m.consts[&6], SpirvConst::Null { ty_id: 2 }));
        assert!(matches!(m.consts[&7], SpirvConst::Null { ty_id: 3 }));
    }

    #[test]
    fn specialization_vector_ops_stop_at_synthetic_id_budget() {
        // MAX_SYNTHETIC_SPEC_IDS = 65_536; each vec4 op consumes exactly 4 synthetic IDs
        // (even on Null operands, with zero dead input Null constants), so 16_384 ops succeed
        // and the 16_385th falls back cleanly to Null.
        let mut w = base_header(16_390);
        w.extend(mk_inst(Op::TypeInt, &[1, 32, 0]));
        w.extend(mk_inst(Op::TypeVector, &[2, 1, 4]));
        w.extend(mk_inst(Op::ConstantNull, &[2, 3]));
        for id in 4..16_390 {
            w.extend(mk_inst(Op::SpecConstantOp, &[2, id, Op::Not as u32, 3]));
        }
        let m = SpirvModule::from_words(&w).expect("parse");
        assert!(matches!(m.consts[&4], SpirvConst::Composite { .. }));
        assert!(matches!(m.consts[&16_387], SpirvConst::Composite { .. }));
        assert!(matches!(m.consts[&16_388], SpirvConst::Null { ty_id: 2 }));
        assert!(matches!(m.consts[&16_389], SpirvConst::Null { ty_id: 2 }));
    }

    #[test]
    fn specialization_vector_ops_null_budget_no_orphans_and_mismatched_len() {
        // 1. Null/Undef vector ops (int, float QuantizeToF16, comparison) consume ONLY `count`
        //    synthetic IDs (3 each) and never insert dead input Null constants.
        let mut w = base_header(20);
        w.extend(mk_inst(Op::TypeBool, &[1]));
        w.extend(mk_inst(Op::TypeInt, &[2, 32, 0]));
        w.extend(mk_inst(Op::TypeFloat, &[3, 32]));
        w.extend(mk_inst(Op::TypeVector, &[4, 1, 3])); // bvec3
        w.extend(mk_inst(Op::TypeVector, &[5, 2, 3])); // uvec3
        w.extend(mk_inst(Op::TypeVector, &[6, 3, 3])); // vec3
        w.extend(mk_inst(Op::ConstantNull, &[5, 7]));
        w.extend(mk_inst(Op::Undef, &[5, 8]));
        w.extend(mk_inst(Op::ConstantNull, &[6, 9]));
        w.extend(mk_inst(Op::SpecConstantOp, &[5, 10, Op::IAdd as u32, 7, 8]));
        w.extend(mk_inst(
            Op::SpecConstantOp,
            &[6, 11, Op::QuantizeToF16 as u32, 9],
        ));
        w.extend(mk_inst(
            Op::SpecConstantOp,
            &[4, 12, Op::IEqual as u32, 7, 8],
        ));
        let m = SpirvModule::from_words(&w).expect("parse null/undef vector ops");
        assert!(m.validate_for_jit().is_ok());
        // 6 declared constants (7..=12) + 3*3 = 9 synthetic output lanes = 15 total.
        assert_eq!(m.consts.len(), 15);
        assert_eq!(m.header.bound, 29);
        assert!(
            matches!(m.consts[&10], SpirvConst::Composite { ref constituents, .. } if constituents.len() == 3)
        );
        assert!(
            matches!(m.consts[&11], SpirvConst::Composite { ref constituents, .. } if constituents.len() == 3)
        );
        assert!(
            matches!(m.consts[&12], SpirvConst::Composite { ref constituents, .. } if constituents.len() == 3)
        );

        // 2. Mismatched-length vector operands (vec2 / vec4 fed into vec3 arithmetic, comparison,
        //    and Select) and mid-vector failing lanes must fall back cleanly to Null with ZERO
        //    orphaned synthetic constants.
        let mut w_bad = base_header(30);
        w_bad.extend(mk_inst(Op::TypeBool, &[1]));
        w_bad.extend(mk_inst(Op::TypeInt, &[2, 32, 0]));
        w_bad.extend(mk_inst(Op::TypeVector, &[3, 2, 2])); // uvec2
        w_bad.extend(mk_inst(Op::TypeVector, &[4, 2, 3])); // uvec3
        w_bad.extend(mk_inst(Op::TypeVector, &[5, 2, 4])); // uvec4
        w_bad.extend(mk_inst(Op::TypeVector, &[6, 1, 3])); // bvec3
        w_bad.extend(mk_inst(Op::Constant, &[2, 7, 1]));
        w_bad.extend(mk_inst(Op::ConstantTrue, &[1, 8]));
        w_bad.extend(mk_inst(Op::ConstantComposite, &[3, 9, 7, 7])); // len 2
        w_bad.extend(mk_inst(Op::ConstantComposite, &[5, 10, 7, 7, 7, 7])); // len 4
        w_bad.extend(mk_inst(Op::ConstantComposite, &[6, 11, 8, 8, 8])); // bvec3 mask
                                                                         // Malformed vec3 whose lane 0 is valid scalar %7 but lane 1 is composite %9 (fails lane 1).
        w_bad.extend(mk_inst(Op::ConstantComposite, &[4, 12, 7, 9, 7]));
        // Mismatched lengths on IAdd, IEqual, Select, and failing mid-lane IAdd:
        w_bad.extend(mk_inst(Op::SpecConstantOp, &[4, 13, Op::IAdd as u32, 9, 9]));
        w_bad.extend(mk_inst(
            Op::SpecConstantOp,
            &[4, 14, Op::IAdd as u32, 10, 10],
        ));
        w_bad.extend(mk_inst(
            Op::SpecConstantOp,
            &[6, 15, Op::IEqual as u32, 10, 10],
        ));
        w_bad.extend(mk_inst(
            Op::SpecConstantOp,
            &[4, 16, Op::Select as u32, 11, 10, 10],
        ));
        w_bad.extend(mk_inst(
            Op::SpecConstantOp,
            &[4, 17, Op::IAdd as u32, 12, 12],
        ));
        let m_bad = SpirvModule::from_words(&w_bad).expect("parse malformed vector ops");
        for (id, ty) in [(13, 4), (14, 4), (15, 6), (16, 4), (17, 4)] {
            assert!(
                matches!(m_bad.consts.get(&id), Some(SpirvConst::Null { ty_id }) if *ty_id == ty),
                "expected Null for id={id}, got {:?}",
                m_bad.consts.get(&id)
            );
        }
        // Only declared constants 7..=17 (11 total); zero orphaned synthetic constants & bound unchanged!
        assert_eq!(m_bad.consts.len(), 11);
        assert_eq!(m_bad.header.bound, 30);
    }

    #[test]
    fn rejects_invalid_vector_component_count() {
        let mut w = base_header(10);
        w.extend(mk_inst(Op::TypeFloat, &[1, 32]));
        w.extend(mk_inst(Op::TypeVector, &[2, 1, 100])); // overflow > 4
        let m = SpirvModule::from_words(&w).expect("parse");
        assert_eq!(
            m.validate_for_jit(),
            Err(SpirvValidationError::InvalidVectorCount {
                ty_id: 2,
                count: 100
            })
        );
    }

    #[test]
    fn rejects_cyclic_struct_type() {
        let mut w = base_header(10);
        w.extend(mk_inst(Op::TypeStruct, &[1, 1])); // %1 = struct { %1 }
        let m = SpirvModule::from_words(&w).expect("parse");
        assert_eq!(
            m.validate_for_jit(),
            Err(SpirvValidationError::CyclicType(1))
        );
    }

    #[test]
    fn rejects_cyclic_constant_composite() {
        let mut w = base_header(10);
        w.extend(mk_inst(Op::TypeInt, &[1, 32, 0]));
        w.extend(mk_inst(Op::TypeVector, &[2, 1, 2]));
        w.extend(mk_inst(Op::ConstantComposite, &[2, 3, 3, 3]));
        let m = SpirvModule::from_words(&w).expect("parse");
        assert_eq!(
            m.validate_for_jit(),
            Err(SpirvValidationError::CyclicConstant(3))
        );
    }

    #[test]
    fn rejects_missing_cfg_branch_target() {
        let mut w = base_header(20);
        w.extend(mk_inst(Op::TypeVoid, &[1]));
        w.extend(mk_inst(Op::TypeFunction, &[2, 1]));
        w.extend(mk_inst(Op::Function, &[1, 3, 0, 2]));
        w.extend(mk_inst(Op::Label, &[4]));
        w.extend(mk_inst(Op::Branch, &[99])); // %99 does not exist
        w.extend(mk_inst(Op::FunctionEnd, &[]));
        let m = SpirvModule::from_words(&w).expect("parse");
        assert_eq!(
            m.validate_for_jit(),
            Err(SpirvValidationError::MissingBlockTarget(99))
        );
    }

    #[test]
    fn rejects_truncated_instruction_operands_in_decoder() {
        let mut w = base_header(10);
        // OpFAdd requires 4 fixed operands (min 5 words), supply only 3 words.
        w.extend(mk_inst(Op::FAdd, &[1, 2]));
        let res = SpirvModule::from_words(&w);
        assert!(matches!(
            res,
            Err(SpirvDecodeError::TooFewOperands { op: Op::FAdd, .. })
        ));
    }

    #[test]
    fn accepts_valid_minimal_compute_module() {
        let mut w = base_header(20);
        w.extend(mk_inst(Op::Capability, &[crate::Capability::Shader as u32]));
        w.extend(mk_inst(Op::TypeVoid, &[1]));
        w.extend(mk_inst(Op::TypeFunction, &[2, 1]));
        w.extend(mk_inst(Op::TypeFloat, &[5, 32]));
        w.extend(mk_inst(Op::TypeVector, &[6, 5, 4]));
        w.extend(mk_inst(Op::Function, &[1, 3, 0, 2]));
        w.extend(mk_inst(Op::Label, &[4]));
        w.extend(mk_inst(Op::Return, &[]));
        w.extend(mk_inst(Op::FunctionEnd, &[]));
        let m = SpirvModule::from_words(&w).expect("parse");
        assert_eq!(m.validate_for_jit(), Ok(()));
    }

    #[test]
    fn diamond_struct_dag_layout_and_size_do_not_hang() {
        // S7 regression: depth-40 binary diamond DAG would take 2^40 unmemoized steps.
        let mut w = base_header(60);
        w.extend(mk_inst(Op::TypeInt, &[1, 32, 0]));
        for i in 2..=42u32 {
            w.extend(mk_inst(Op::TypeStruct, &[i, i - 1, i - 1]));
        }
        let m = SpirvModule::from_words(&w).expect("parse diamond DAG");
        assert!(m.type_byte_size(42) > 0);
        assert_eq!(m.validate_for_jit(), Ok(()));
    }

    #[test]
    fn rejects_invalid_matrix_cols_and_reserved_param_or_bound_ids() {
        let mut w = base_header(10);
        w.extend(mk_inst(Op::TypeFloat, &[1, 32]));
        w.extend(mk_inst(Op::TypeVector, &[2, 1, 4]));
        w.extend(mk_inst(Op::TypeMatrix, &[3, 2, 16]));
        let m = SpirvModule::from_words(&w).expect("parse");
        assert_eq!(
            m.validate_for_jit(),
            Err(SpirvValidationError::InvalidMatrixCount {
                ty_id: 3,
                count: 16
            })
        );

        let w_max_bound = base_header(u32::MAX);
        let m2 = SpirvModule::from_words(&w_max_bound).expect("parse");
        assert_eq!(
            m2.validate_for_jit(),
            Err(SpirvValidationError::InvalidId(u32::MAX))
        );

        let mut w_param = base_header(20);
        w_param.extend(mk_inst(Op::TypeVoid, &[1]));
        w_param.extend(mk_inst(Op::TypeInt, &[2, 32, 0]));
        w_param.extend(mk_inst(Op::TypeFunction, &[3, 1, 2]));
        w_param.extend(mk_inst(Op::Function, &[1, 4, 0, 3]));
        w_param.extend(mk_inst(Op::FunctionParameter, &[2, u32::MAX]));
        w_param.extend(mk_inst(Op::Label, &[5]));
        w_param.extend(mk_inst(Op::Return, &[]));
        w_param.extend(mk_inst(Op::FunctionEnd, &[]));
        let m3 = SpirvModule::from_words(&w_param).expect("parse");
        assert_eq!(
            m3.validate_for_jit(),
            Err(SpirvValidationError::InvalidId(u32::MAX))
        );
    }

    #[test]
    fn rejects_oversized_flattened_local_scalar_count() {
        // S7 regression: u8[1_000_000] fits under 4 MiB byte cap but exceeds scalar var cap.
        let mut w = base_header(20);
        w.extend(mk_inst(Op::TypeInt, &[1, 8, 0]));
        w.extend(mk_inst(Op::TypeInt, &[2, 32, 0]));
        w.extend(mk_inst(Op::Constant, &[2, 3, 1_000_000]));
        w.extend(mk_inst(Op::TypeArray, &[4, 1, 3]));
        w.extend(mk_inst(
            Op::TypePointer,
            &[5, StorageClass::Private as u32, 4],
        ));
        w.extend(mk_inst(Op::Variable, &[5, 6, StorageClass::Private as u32]));
        let m = SpirvModule::from_words(&w).expect("parse");
        assert!(matches!(
            m.validate_for_jit(),
            Err(SpirvValidationError::LocalMemoryTooLarge(_))
        ));
    }

    #[test]
    fn rejects_deep_type_dag_exceeding_max_height_regardless_of_visit_order() {
        // S7 regression: a 70-deep type chain must be rejected even if the mid-chain node is
        // visited first at depth 0 (which previously poisoned 3-color DFS state=2).
        let mut w = base_header(120);
        w.extend(mk_inst(Op::TypeInt, &[1, 32, 0]));
        for i in 2..=72u32 {
            w.extend(mk_inst(Op::TypeStruct, &[i, i - 1]));
        }
        let m = SpirvModule::from_words(&w).expect("parse deep chain");
        assert!(matches!(
            m.validate_for_jit(),
            Err(SpirvValidationError::TypeNestingTooDeep(_))
        ));

        // S7 regression: OpConstantNull on a huge array/struct must be rejected by scalar budget.
        let mut w2 = base_header(20);
        w2.extend(mk_inst(Op::TypeInt, &[1, 32, 0]));
        w2.extend(mk_inst(Op::Constant, &[1, 2, 500_000]));
        w2.extend(mk_inst(Op::TypeArray, &[3, 1, 2]));
        w2.extend(mk_inst(Op::ConstantNull, &[3, 4]));
        let m2 = SpirvModule::from_words(&w2).expect("parse huge null");
        assert!(matches!(
            m2.validate_for_jit(),
            Err(SpirvValidationError::LocalMemoryTooLarge(_))
        ));
    }

    #[test]
    fn cyclic_and_deep_diamond_structs_do_not_hang_from_words() {
        // 1. 4-word 2-member self-cyclic undecorated struct: %1 = OpTypeStruct %1 %1
        let mut w_cyc = base_header(10);
        w_cyc.extend(mk_inst(Op::TypeStruct, &[1, 1, 1]));
        let m_cyc = SpirvModule::from_words(&w_cyc).expect("cyclic struct parse must not hang");
        assert!(matches!(
            m_cyc.validate_for_jit(),
            Err(SpirvValidationError::CyclicType(_))
        ));

        // 2. Depth-65 binary diamond undecorated struct (%66 -> %65,%65 -> ... -> %1)
        let mut w_dia = base_header(100);
        w_dia.extend(mk_inst(Op::TypeInt, &[1, 32, 0]));
        for i in 2..=67u32 {
            w_dia.extend(mk_inst(Op::TypeStruct, &[i, i - 1, i - 1]));
        }
        let m_dia = SpirvModule::from_words(&w_dia).expect("deep diamond parse must not hang");
        assert!(matches!(
            m_dia.validate_for_jit(),
            Err(SpirvValidationError::TypeNestingTooDeep(_))
        ));

        // 3. Reversed-ID depth-67 diamond (%2 -> %3,%3 -> ... -> %68)
        let mut w_rev = base_header(100);
        w_rev.extend(mk_inst(Op::TypeInt, &[68, 32, 0]));
        for i in 2..=67u32 {
            w_rev.extend(mk_inst(Op::TypeStruct, &[i, i + 1, i + 1]));
        }
        let m_rev = SpirvModule::from_words(&w_rev).expect("reversed diamond parse must not hang");
        assert!(matches!(
            m_rev.validate_for_jit(),
            Err(SpirvValidationError::TypeNestingTooDeep(_))
        ));

        // 4. Complete cyclic graph K_16 (16 structs each referencing all 16)
        let mut w_k16 = base_header(32);
        for i in 1..=16u32 {
            let mut ops = Vec::with_capacity(17);
            ops.push(i);
            for j in 1..=16u32 {
                ops.push(j);
            }
            w_k16.extend(mk_inst(Op::TypeStruct, &ops));
        }
        let m_k16 = SpirvModule::from_words(&w_k16).expect("K_16 cyclic parse must not hang");
        assert!(matches!(
            m_k16.validate_for_jit(),
            Err(SpirvValidationError::CyclicType(_))
        ));
    }

    #[test]
    fn v5_empty_struct_diamond_and_composite_dos_rejected() {
        // 40-level binary diamond over an empty OpTypeStruct {} in a Private global
        // must be rejected cleanly by validate_for_jit() without exponential hang.
        let mut w_dia = base_header(60);
        w_dia.extend(mk_inst(Op::TypeStruct, &[1])); // empty struct {}
        for i in 2..=42u32 {
            w_dia.extend(mk_inst(Op::TypeStruct, &[i, i - 1, i - 1]));
        }
        w_dia.extend(mk_inst(
            Op::TypePointer,
            &[43, StorageClass::Private as u32, 42],
        ));
        w_dia.extend(mk_inst(
            Op::Variable,
            &[43, 44, StorageClass::Private as u32],
        ));
        let m_dia = SpirvModule::from_words(&w_dia).expect("parse empty-struct diamond");
        assert!(matches!(
            m_dia.validate_for_jit(),
            Err(SpirvValidationError::LocalMemoryTooLarge(_))
        ));

        // OpTypeArray %EmptyStruct 1_000_000_000 in Private must be rejected.
        let mut w_arr = base_header(20);
        w_arr.extend(mk_inst(Op::TypeStruct, &[1]));
        w_arr.extend(mk_inst(Op::TypeInt, &[2, 32, 0]));
        w_arr.extend(mk_inst(Op::Constant, &[2, 3, 1_000_000_000]));
        w_arr.extend(mk_inst(Op::TypeArray, &[4, 1, 3]));
        w_arr.extend(mk_inst(
            Op::TypePointer,
            &[5, StorageClass::Private as u32, 4],
        ));
        w_arr.extend(mk_inst(Op::Variable, &[5, 6, StorageClass::Private as u32]));
        let m_arr = SpirvModule::from_words(&w_arr).expect("parse empty-struct huge array");
        assert!(matches!(
            m_arr.validate_for_jit(),
            Err(SpirvValidationError::LocalMemoryTooLarge(_))
        ));

        // SpirvConst::Composite 32-level binary diamond must be rejected.
        let mut w_cmp = base_header(120);
        w_cmp.extend(mk_inst(Op::TypeInt, &[1, 32, 0]));
        w_cmp.extend(mk_inst(Op::Constant, &[1, 2, 7]));
        // Struct types %10..=%42, constant composites %50..=%82
        w_cmp.extend(mk_inst(Op::TypeStruct, &[10, 1, 1]));
        w_cmp.extend(mk_inst(Op::ConstantComposite, &[10, 50, 2, 2]));
        for k in 1..=30u32 {
            w_cmp.extend(mk_inst(Op::TypeStruct, &[10 + k, 10 + k - 1, 10 + k - 1]));
            w_cmp.extend(mk_inst(
                Op::ConstantComposite,
                &[10 + k, 50 + k, 50 + k - 1, 50 + k - 1],
            ));
        }
        let m_cmp = SpirvModule::from_words(&w_cmp).expect("parse composite diamond");
        assert!(matches!(
            m_cmp.validate_for_jit(),
            Err(SpirvValidationError::LocalMemoryTooLarge(_))
        ));

        // Huge Input global and huge OpPhi result type must be rejected.
        let mut w_io = base_header(20);
        w_io.extend(mk_inst(Op::TypeInt, &[1, 32, 0]));
        w_io.extend(mk_inst(Op::Constant, &[1, 2, 500_000]));
        w_io.extend(mk_inst(Op::TypeArray, &[3, 1, 2]));
        w_io.extend(mk_inst(
            Op::TypePointer,
            &[4, StorageClass::Input as u32, 3],
        ));
        w_io.extend(mk_inst(Op::Variable, &[4, 5, StorageClass::Input as u32]));
        let m_io = SpirvModule::from_words(&w_io).expect("parse huge Input");
        assert!(matches!(
            m_io.validate_for_jit(),
            Err(SpirvValidationError::LocalMemoryTooLarge(_))
        ));

        let mut w_phi = base_header(30);
        w_phi.extend(mk_inst(Op::TypeVoid, &[1]));
        w_phi.extend(mk_inst(Op::TypeFunction, &[2, 1]));
        w_phi.extend(mk_inst(Op::TypeInt, &[3, 32, 0]));
        w_phi.extend(mk_inst(Op::Constant, &[3, 4, 500_000]));
        w_phi.extend(mk_inst(Op::TypeArray, &[5, 3, 4]));
        w_phi.extend(mk_inst(Op::Function, &[1, 6, 0, 2]));
        w_phi.extend(mk_inst(Op::Label, &[7]));
        w_phi.extend(mk_inst(Op::Branch, &[8]));
        w_phi.extend(mk_inst(Op::Label, &[8]));
        w_phi.extend(mk_inst(Op::Phi, &[5, 9, 4, 7]));
        w_phi.extend(mk_inst(Op::Return, &[]));
        w_phi.extend(mk_inst(Op::FunctionEnd, &[]));
        let m_phi = SpirvModule::from_words(&w_phi).expect("parse huge OpPhi");
        assert!(matches!(
            m_phi.validate_for_jit(),
            Err(SpirvValidationError::LocalMemoryTooLarge(_))
        ));
    }

    #[test]
    fn v5_scalar_width_and_float_controls_validation() {
        // S6: Invalid integer/float scalar bit widths rejected by validate_for_jit().
        let mut w_int0 = base_header(10);
        w_int0.extend(mk_inst(Op::TypeInt, &[1, 0, 0]));
        let m_int0 = SpirvModule::from_words(&w_int0).expect("parse int0");
        assert_eq!(
            m_int0.validate_for_jit(),
            Err(SpirvValidationError::InvalidScalarWidth(1, 0))
        );

        let mut w_flt128 = base_header(10);
        w_flt128.extend(mk_inst(Op::TypeFloat, &[1, 128]));
        let m_flt128 = SpirvModule::from_words(&w_flt128).expect("parse float128");
        assert_eq!(
            m_flt128.validate_for_jit(),
            Err(SpirvValidationError::InvalidScalarWidth(1, 128))
        );

        // ExecutionMode::RoundingModeRTE and DenormPreserve set uses_float_controls.
        for &mode in &[
            crate::ExecutionMode::RoundingModeRTE as u32,
            crate::ExecutionMode::DenormPreserve as u32,
        ] {
            let mut w = base_header(20);
            w.extend(mk_inst(Op::EntryPoint, &[5, 10, 0x6e69_616d, 0]));
            w.extend(mk_inst(Op::ExecutionMode, &[10, mode, 16]));
            let m = SpirvModule::from_words(&w).expect("parse float control mode");
            assert!(
                m.uses_float_controls,
                "ExecutionMode {mode} must enable uses_float_controls"
            );
        }

        // Large fixed-size StorageBuffer descriptor array (> MAX_BUFFER_SCALARS) of
        // runtime-array blocks must unwrap the outer descriptor array and pass validate_for_jit().
        let mut w_desc = base_header(20);
        w_desc.extend(mk_inst(Op::TypeInt, &[1, 32, 0]));
        w_desc.extend(mk_inst(Op::TypeRuntimeArray, &[2, 1]));
        w_desc.extend(mk_inst(Op::TypeStruct, &[3, 2]));
        w_desc.extend(mk_inst(Op::Constant, &[1, 4, 300_000]));
        w_desc.extend(mk_inst(Op::TypeArray, &[5, 3, 4]));
        w_desc.extend(mk_inst(
            Op::TypePointer,
            &[6, StorageClass::StorageBuffer as u32, 5],
        ));
        w_desc.extend(mk_inst(
            Op::Variable,
            &[6, 7, StorageClass::StorageBuffer as u32],
        ));
        let m_desc = SpirvModule::from_words(&w_desc).expect("parse large SSBO descriptor array");
        assert_eq!(m_desc.validate_for_jit(), Ok(()));

        // Instruction result/pointee validation: a depth-40 diamond struct loaded via
        // PhysicalStorageBuffer OpConvertUToPtr + OpLoad (or OpCopyMemory) must be rejected
        // by validate_for_jit() rather than triggering exponential JIT lowering.
        let mut w_load_dia = base_header(120);
        w_load_dia.extend(mk_inst(Op::TypeVoid, &[1]));
        w_load_dia.extend(mk_inst(Op::TypeFunction, &[2, 1]));
        w_load_dia.extend(mk_inst(Op::TypeInt, &[3, 64, 0]));
        w_load_dia.extend(mk_inst(Op::Constant, &[3, 4, 0, 0]));
        w_load_dia.extend(mk_inst(Op::TypeStruct, &[10])); // empty base struct
        for lvl in 1..=40u32 {
            let prev = 10 + lvl - 1;
            let cur = 10 + lvl;
            w_load_dia.extend(mk_inst(Op::TypeStruct, &[cur, prev, prev]));
        }
        let top_dia = 50u32;
        w_load_dia.extend(mk_inst(
            Op::TypePointer,
            &[60, StorageClass::PhysicalStorageBuffer as u32, top_dia],
        ));
        w_load_dia.extend(mk_inst(Op::Function, &[1, 70, 0, 2]));
        w_load_dia.extend(mk_inst(Op::Label, &[71]));
        w_load_dia.extend(mk_inst(Op::ConvertUToPtr, &[60, 72, 4]));
        w_load_dia.extend(mk_inst(Op::Load, &[top_dia, 73, 72]));
        w_load_dia.extend(mk_inst(Op::Return, &[]));
        w_load_dia.extend(mk_inst(Op::FunctionEnd, &[]));
        let m_load_dia =
            SpirvModule::from_words(&w_load_dia).expect("parse diamond OpLoad via BDA");
        assert!(
            matches!(
                m_load_dia.validate_for_jit(),
                Err(SpirvValidationError::LocalMemoryTooLarge(_))
            ),
            "OpLoad of depth-40 diamond struct via BDA must be rejected"
        );

        // OpConstantNull pointer to depth-40 diamond struct in OpCopyMemory must also be
        // rejected (val_types must include self.consts).
        let mut w_copy_null = base_header(120);
        w_copy_null.extend(mk_inst(Op::TypeVoid, &[1]));
        w_copy_null.extend(mk_inst(Op::TypeFunction, &[2, 1]));
        w_copy_null.extend(mk_inst(Op::TypeStruct, &[10]));
        for lvl in 1..=40u32 {
            let prev = 10 + lvl - 1;
            let cur = 10 + lvl;
            w_copy_null.extend(mk_inst(Op::TypeStruct, &[cur, prev, prev]));
        }
        let top_dia = 50u32;
        w_copy_null.extend(mk_inst(
            Op::TypePointer,
            &[60, StorageClass::PhysicalStorageBuffer as u32, top_dia],
        ));
        w_copy_null.extend(mk_inst(Op::ConstantNull, &[60, 61]));
        w_copy_null.extend(mk_inst(Op::Function, &[1, 70, 0, 2]));
        w_copy_null.extend(mk_inst(Op::Label, &[71]));
        w_copy_null.extend(mk_inst(Op::CopyMemory, &[61, 61]));
        w_copy_null.extend(mk_inst(Op::Return, &[]));
        w_copy_null.extend(mk_inst(Op::FunctionEnd, &[]));
        let m_copy_null = SpirvModule::from_words(&w_copy_null)
            .expect("parse OpConstantNull diamond OpCopyMemory");
        assert!(
            matches!(
                m_copy_null.validate_for_jit(),
                Err(SpirvValidationError::LocalMemoryTooLarge(_))
            ),
            "OpCopyMemory on OpConstantNull diamond pointer must be rejected"
        );
    }

    #[test]
    fn group_decorate_and_workgroup_block_aliasing() {
        fn mk_inst(op: Op, ops: &[u32]) -> Vec<u32> {
            let mut v = Vec::with_capacity(1 + ops.len());
            v.push((((1 + ops.len()) as u32) << 16) | (op as u32));
            v.extend_from_slice(ops);
            v
        }
        fn base_header(bound: u32) -> Vec<u32> {
            vec![crate::SPIRV_MAGIC, 0x0001_0300, 0, bound, 0]
        }

        // 1. OpDecorationGroup + OpGroupDecorate (BufferBlock) + OpGroupMemberDecorate (Offset).
        let mut w_grp = base_header(64);
        w_grp.extend(mk_inst(Op::Decorate, &[1, Decoration::BufferBlock as u32]));
        w_grp.extend(mk_inst(Op::DecorationGroup, &[1]));
        w_grp.extend(mk_inst(Op::Decorate, &[2, Decoration::Offset as u32, 16]));
        w_grp.extend(mk_inst(Op::DecorationGroup, &[2]));
        w_grp.extend(mk_inst(Op::GroupDecorate, &[1, 10]));
        w_grp.extend(mk_inst(Op::GroupMemberDecorate, &[2, 10, 1]));
        w_grp.extend(mk_inst(Op::TypeInt, &[3, 32, 0]));
        w_grp.extend(mk_inst(Op::TypeStruct, &[10, 3, 3]));
        let m_grp = SpirvModule::from_words(&w_grp).expect("parse decoration group");
        assert!(matches!(
            m_grp.types.get(&10),
            Some(SpirvType::Struct {
                is_buffer_block: true,
                member_offsets,
                ..
            }) if member_offsets == &[0, 16]
        ));

        // 2. Six 64 KiB Block-decorated Workgroup globals share offset 0 (max = 64 KiB <= 256 KiB),
        //    whereas six non-Block 64 KiB Workgroup globals sum to 384 KiB > 256 KiB and fail.
        let mut w_wg = base_header(64);
        w_wg.extend(mk_inst(Op::Decorate, &[5, Decoration::Block as u32]));
        w_wg.extend(mk_inst(
            Op::Decorate,
            &[4, Decoration::ArrayStride as u32, 4],
        ));
        w_wg.extend(mk_inst(
            Op::MemberDecorate,
            &[5, 0, Decoration::Offset as u32, 0],
        ));
        w_wg.extend(mk_inst(Op::TypeInt, &[1, 32, 0]));
        w_wg.extend(mk_inst(Op::Constant, &[1, 2, 16384])); // 64 KiB
        w_wg.extend(mk_inst(Op::TypeArray, &[4, 1, 2]));
        w_wg.extend(mk_inst(Op::TypeStruct, &[5, 4]));
        w_wg.extend(mk_inst(
            Op::TypePointer,
            &[6, StorageClass::Workgroup as u32, 5],
        ));
        for gid in 10..16u32 {
            w_wg.extend(mk_inst(
                Op::Variable,
                &[6, gid, StorageClass::Workgroup as u32],
            ));
        }
        let m_wg = SpirvModule::from_words(&w_wg).expect("parse aliased block workgroup");
        assert_eq!(m_wg.validate_for_jit(), Ok(()));

        let mut w_wg_nonblock = base_header(64);
        w_wg_nonblock.extend(mk_inst(Op::TypeInt, &[1, 32, 0]));
        w_wg_nonblock.extend(mk_inst(Op::Constant, &[1, 2, 16384]));
        w_wg_nonblock.extend(mk_inst(Op::TypeArray, &[4, 1, 2]));
        w_wg_nonblock.extend(mk_inst(
            Op::TypePointer,
            &[6, StorageClass::Workgroup as u32, 4],
        ));
        for gid in 10..16u32 {
            w_wg_nonblock.extend(mk_inst(
                Op::Variable,
                &[6, gid, StorageClass::Workgroup as u32],
            ));
        }
        let m_wg_nb = SpirvModule::from_words(&w_wg_nonblock).expect("parse non-block workgroup");
        assert!(matches!(
            m_wg_nb.validate_for_jit(),
            Err(SpirvValidationError::WorkgroupMemoryTooLarge(_))
        ));

        // 3. Quadratic OpGroupDecorate fan-out exceeding MAX_GROUP_DECORATE_APPS must error fast.
        let mut w_dos = base_header(1024);
        w_dos.extend(mk_inst(Op::DecorationGroup, &[1]));
        for _ in 0..1024 {
            w_dos.extend(mk_inst(Op::Decorate, &[1, Decoration::NonWritable as u32]));
        }
        let mut grp_ops = vec![1u32];
        grp_ops.extend(2u32..300u32); // 1024 * 298 = 305,152 > 262,144
        w_dos.extend(mk_inst(Op::GroupDecorate, &grp_ops));
        let res_dos = SpirvModule::from_words(&w_dos);
        assert!(matches!(
            res_dos,
            Err(SpirvDecodeError::DecorationBudgetExceeded { .. })
        ));
    }

    #[test]
    fn spec_const_op_composite_insert_budget_and_control_barrier_spec() {
        fn mk_inst(op: Op, ops: &[u32]) -> Vec<u32> {
            let mut v = Vec::with_capacity(1 + ops.len());
            v.push((((1 + ops.len()) as u32) << 16) | (op as u32));
            v.extend_from_slice(ops);
            v
        }

        // 1. Chained OpSpecConstantOp CompositeInsert amplifying a large OpConstantNull array
        //    must stop gracefully at MAX_TOTAL_SPEC_CONSTITUENTS without OOM.
        let mut w_bomb = vec![crate::SPIRV_MAGIC, 0x0001_0300, 0, 200, 0];
        w_bomb.extend(mk_inst(Op::TypeInt, &[1, 32, 0]));
        w_bomb.extend(mk_inst(Op::Constant, &[1, 2, 16384])); // array length
        w_bomb.extend(mk_inst(Op::Constant, &[1, 3, 7])); // element value
        w_bomb.extend(mk_inst(Op::TypeArray, &[4, 1, 2]));
        w_bomb.extend(mk_inst(Op::ConstantNull, &[4, 5]));
        // 24 chained CompositeInserts * 16,384 = 393,216 > MAX_TOTAL_SPEC_CONSTITUENTS (262,144).
        let mut prev = 5u32;
        for step in 0..24u32 {
            let id = 10 + step;
            w_bomb.extend(mk_inst(
                Op::SpecConstantOp,
                &[4, id, Op::CompositeInsert as u32, 3, prev, step],
            ));
            prev = id;
        }
        let m_bomb = SpirvModule::from_words(&w_bomb).expect("bounded parse without OOM");
        // First 16 succeed (16 * 16384 = 262,144); the 17th+ exceed the cumulative budget
        // and fall back cleanly to zero-alloc `SpirvConst::Null`.
        assert!(matches!(
            m_bomb.consts.get(&10),
            Some(SpirvConst::Composite { .. })
        ));
        assert!(matches!(
            m_bomb.consts.get(&25),
            Some(SpirvConst::Composite { .. })
        ));
        assert!(matches!(
            m_bomb.consts.get(&26),
            Some(SpirvConst::Null { .. })
        ));

        // 2. OpControlBarrier whose execution scope is a SpecConstant (default Subgroup=3,
        //    overridden to Workgroup=2) must recompute `has_control_barrier` post-specialization.
        let mut w_bar = vec![crate::SPIRV_MAGIC, 0x0001_0300, 0, 32, 0];
        w_bar.extend(mk_inst(Op::Decorate, &[4, Decoration::SpecId as u32, 0]));
        w_bar.extend(mk_inst(Op::TypeVoid, &[1]));
        w_bar.extend(mk_inst(Op::TypeFunction, &[2, 1]));
        w_bar.extend(mk_inst(Op::TypeInt, &[3, 32, 0]));
        w_bar.extend(mk_inst(Op::SpecConstant, &[3, 4, 3])); // default scope = 3 (Subgroup)
        w_bar.extend(mk_inst(Op::Constant, &[3, 5, 0])); // semantics = None
        w_bar.extend(mk_inst(Op::Function, &[1, 10, 0, 2]));
        w_bar.extend(mk_inst(Op::Label, &[11]));
        w_bar.extend(mk_inst(Op::ControlBarrier, &[4, 4, 5]));
        w_bar.extend(mk_inst(Op::Return, &[]));
        w_bar.extend(mk_inst(Op::FunctionEnd, &[]));

        let m_default = SpirvModule::from_words(&w_bar).expect("default parse");
        assert!(
            !m_default.has_control_barrier,
            "Subgroup-only barrier should not set has_control_barrier"
        );
        let mut overrides = HashMap::new();
        overrides.insert(0u32, 2u64); // override SpecId 0 -> Scope::Workgroup (2)
        let m_spec =
            SpirvModule::from_words_with_spec(&w_bar, &overrides).expect("specialized parse");
        assert!(
            m_spec.has_control_barrier,
            "specialized Workgroup barrier must set has_control_barrier"
        );

        // 3. Unbounded GS OutputVertices / Invocations must be rejected by validate_for_jit.
        for &(mode, val, expect_max_v, expect_inv) in &[
            (
                ExecutionMode::OutputVertices,
                0x1000_0000u32,
                0x1000_0000u32,
                1u32,
            ),
            (ExecutionMode::Invocations, u32::MAX, 0u32, u32::MAX),
        ] {
            let mut w_gs = vec![crate::SPIRV_MAGIC, 0x0001_0300, 0, 32, 0];
            w_gs.extend(mk_inst(
                Op::EntryPoint,
                &[ExecutionModel::Geometry as u32, 10, 0x6e69_616d, 0],
            ));
            w_gs.extend(mk_inst(Op::ExecutionMode, &[10, mode as u32, val]));
            w_gs.extend(mk_inst(Op::TypeVoid, &[1]));
            w_gs.extend(mk_inst(Op::TypeFunction, &[2, 1]));
            w_gs.extend(mk_inst(Op::Function, &[1, 10, 0, 2]));
            w_gs.extend(mk_inst(Op::Label, &[11]));
            w_gs.extend(mk_inst(Op::Return, &[]));
            w_gs.extend(mk_inst(Op::FunctionEnd, &[]));
            let m_gs = SpirvModule::from_words(&w_gs).expect("parse gs limits");
            assert_eq!(
                m_gs.validate_for_jit(),
                Err(SpirvValidationError::GeometryLimitsExceeded {
                    max_vertices: expect_max_v,
                    invocations: expect_inv,
                })
            );
        }
    }

    #[test]
    fn spec_const_select_extract_shuffle_budget_multi_index_insert_and_composite_validation() {
        // 1. Repeated OpSpecConstantOp Select / CompositeExtract on a 65536-elem composite
        //    must honor MAX_TOTAL_SPEC_CONSTITUENTS without heap blowup, and VectorShuffle
        //    must reject non-vector huge composites without cloning them.
        let mut w = base_header(200);
        w.extend(mk_inst(Op::TypeInt, &[1, 32, 0]));
        w.extend(mk_inst(Op::TypeBool, &[2]));
        w.extend(mk_inst(Op::Constant, &[1, 3, 65536]));
        w.extend(mk_inst(Op::TypeArray, &[4, 1, 3])); // uint[65536]
        w.extend(mk_inst(Op::ConstantNull, &[4, 5]));
        w.extend(mk_inst(Op::Constant, &[1, 6, 42]));
        w.extend(mk_inst(Op::ConstantTrue, &[2, 7]));
        // Create 1-element-modified 65536 array (uses 65536 of 262144 budget).
        w.extend(mk_inst(
            Op::SpecConstantOp,
            &[4, 10, Op::CompositeInsert as u32, 6, 5, 0],
        ));
        // 8 repeated Select ops cloning %10 -> budget allows 3 more (total 4*65536 = 262144),
        // then subsequent Selects must fall back cleanly to Null.
        for i in 0..8u32 {
            w.extend(mk_inst(
                Op::SpecConstantOp,
                &[4, 20 + i, Op::Select as u32, 7, 10, 10],
            ));
        }
        // VectorShuffle with huge array operand must return None -> Null (not clone 65536 elems).
        w.extend(mk_inst(
            Op::SpecConstantOp,
            &[4, 40, Op::VectorShuffle as u32, 10, 10, 0],
        ));
        // CompositeExtract on scalar index 0 must NOT need budget and returns Scalar(42).
        w.extend(mk_inst(
            Op::SpecConstantOp,
            &[1, 41, Op::CompositeExtract as u32, 10, 0],
        ));
        // Bool CompositeExtract from null slot returns Bool(false), not Null.
        w.extend(mk_inst(Op::TypeArray, &[42, 2, 3]));
        w.extend(mk_inst(Op::ConstantNull, &[42, 43]));
        w.extend(mk_inst(
            Op::SpecConstantOp,
            &[2, 44, Op::CompositeExtract as u32, 43, 0],
        ));
        let m = SpirvModule::from_words(&w).expect("bounded spec const parse");
        assert!(matches!(
            m.consts.get(&10),
            Some(SpirvConst::Composite { .. })
        ));
        assert!(matches!(
            m.consts.get(&22),
            Some(SpirvConst::Composite { .. })
        ));
        assert!(matches!(m.consts.get(&23), Some(SpirvConst::Null { .. })));
        assert!(matches!(m.consts.get(&40), Some(SpirvConst::Null { .. })));
        assert!(matches!(
            m.consts.get(&41),
            Some(SpirvConst::Scalar { bits: 42, .. })
        ));
        assert!(matches!(m.consts.get(&44), Some(SpirvConst::Bool(false))));

        // 2. Multi-index OpSpecConstantOp CompositeInsert into mat4 must preserve 4 columns of vec4.
        let mut w_mat = base_header(32);
        w_mat.extend(mk_inst(Op::TypeFloat, &[1, 32]));
        w_mat.extend(mk_inst(Op::TypeVector, &[2, 1, 4]));
        w_mat.extend(mk_inst(Op::TypeMatrix, &[3, 2, 4]));
        w_mat.extend(mk_inst(Op::ConstantNull, &[3, 4]));
        w_mat.extend(mk_inst(Op::Constant, &[1, 5, 1.0f32.to_bits()]));
        w_mat.extend(mk_inst(
            Op::SpecConstantOp,
            &[3, 6, Op::CompositeInsert as u32, 5, 4, 1, 2],
        ));
        let m_mat = SpirvModule::from_words(&w_mat).expect("mat4 multi-index insert");
        assert!(m_mat.validate_for_jit().is_ok());
        match m_mat.consts.get(&6) {
            Some(SpirvConst::Composite {
                ty_id: 3,
                constituents,
            }) => {
                assert_eq!(constituents.len(), 4);
                assert_eq!(constituents[0], 0);
                let col1_id = constituents[1];
                assert_ne!(col1_id, 0);
                match m_mat.consts.get(&col1_id) {
                    Some(SpirvConst::Composite {
                        ty_id: 2,
                        constituents: col,
                    }) => {
                        assert_eq!(col, &[0, 0, 5, 0]);
                    }
                    other => panic!("expected synthetic vec4 column, got {other:?}"),
                }
            }
            other => panic!("expected mat4 composite, got {other:?}"),
        }

        // 3. Raw 0 constituent in OpConstantComposite must be rejected at parse time.
        let mut w_zero = base_header(16);
        w_zero.extend(mk_inst(Op::TypeFloat, &[1, 32]));
        w_zero.extend(mk_inst(Op::TypeVector, &[2, 1, 2]));
        w_zero.extend(mk_inst(Op::ConstantComposite, &[2, 3, 0, 0]));
        assert!(SpirvModule::from_words(&w_zero).is_err());

        // 4. Mismatched OpConstantComposite length and null-amplification must be rejected by validate_for_jit.
        let mut w_amp = base_header(32);
        w_amp.extend(mk_inst(Op::TypeInt, &[1, 32, 0]));
        w_amp.extend(mk_inst(Op::TypeFloat, &[2, 32]));
        w_amp.extend(mk_inst(Op::Constant, &[1, 3, 100_000]));
        w_amp.extend(mk_inst(Op::Constant, &[1, 4, 1]));
        w_amp.extend(mk_inst(Op::TypeArray, &[5, 2, 3])); // float[100000]
        w_amp.extend(mk_inst(Op::TypeArray, &[6, 5, 4])); // float[100000][1]
        w_amp.extend(mk_inst(Op::ConstantNull, &[5, 7]));
        let mut ops = vec![6u32, 8u32];
        ops.extend(std::iter::repeat_n(7u32, 1000)); // 1000 elements for a len-1 array!
        w_amp.extend(mk_inst(Op::ConstantComposite, &ops));
        let m_amp = SpirvModule::from_words(&w_amp).expect("parse mismatched composite");
        assert_eq!(
            m_amp.validate_for_jit(),
            Err(SpirvValidationError::InvalidCompositeConstant(8))
        );

        // Even with matching declared length (2 * 100_000 > MAX_LOCAL_SCALARS), must reject!
        let mut w_amp2 = base_header(32);
        w_amp2.extend(mk_inst(Op::TypeInt, &[1, 32, 0]));
        w_amp2.extend(mk_inst(Op::TypeFloat, &[2, 32]));
        w_amp2.extend(mk_inst(Op::Constant, &[1, 3, 100_000]));
        w_amp2.extend(mk_inst(Op::Constant, &[1, 4, 2]));
        w_amp2.extend(mk_inst(Op::TypeArray, &[5, 2, 3]));
        w_amp2.extend(mk_inst(Op::TypeArray, &[6, 5, 4]));
        w_amp2.extend(mk_inst(Op::ConstantNull, &[5, 7]));
        w_amp2.extend(mk_inst(Op::ConstantComposite, &[6, 8, 7, 7]));
        let m_amp2 = SpirvModule::from_words(&w_amp2).expect("parse big composite");
        assert!(matches!(
            m_amp2.validate_for_jit(),
            Err(SpirvValidationError::LocalMemoryTooLarge(_))
        ));

        // 5. has_control_barrier via OpSpecConstantOp scope inside a helper callee.
        let mut w_cb = base_header(32);
        w_cb.extend(mk_inst(Op::Decorate, &[4, Decoration::SpecId as u32, 0]));
        w_cb.extend(mk_inst(Op::TypeVoid, &[1]));
        w_cb.extend(mk_inst(Op::TypeFunction, &[2, 1]));
        w_cb.extend(mk_inst(Op::TypeInt, &[3, 32, 0]));
        w_cb.extend(mk_inst(Op::SpecConstant, &[3, 4, 1])); // default 1
        w_cb.extend(mk_inst(Op::Constant, &[3, 5, 2]));
        w_cb.extend(mk_inst(Op::SpecConstantOp, &[3, 6, Op::IAdd as u32, 4, 5])); // 1+2=3 (Subgroup)
        w_cb.extend(mk_inst(Op::Constant, &[3, 7, 0]));
        // Helper function containing the barrier.
        w_cb.extend(mk_inst(Op::Function, &[1, 10, 0, 2]));
        w_cb.extend(mk_inst(Op::Label, &[11]));
        w_cb.extend(mk_inst(Op::ControlBarrier, &[6, 6, 7]));
        w_cb.extend(mk_inst(Op::Return, &[]));
        w_cb.extend(mk_inst(Op::FunctionEnd, &[]));
        let m_cb_def = SpirvModule::from_words(&w_cb).expect("parse specop barrier default");
        assert!(!m_cb_def.has_control_barrier);
        let mut ov = HashMap::new();
        ov.insert(0u32, 0u64); // 0 + 2 = 2 (Workgroup!)
        let m_cb_wg =
            SpirvModule::from_words_with_spec(&w_cb, &ov).expect("parse specop barrier wg");
        assert!(m_cb_wg.has_control_barrier);
    }

    #[test]
    fn rejects_undefined_types_and_alu_operand_type_mismatches() {
        // 1. OpTypeVector referencing undefined element type ID must fail validation.
        let mut w_undef = base_header(16);
        w_undef.extend(mk_inst(Op::TypeVector, &[7, 6, 4])); // %6 not declared
        let m_undef = SpirvModule::from_words(&w_undef).expect("parse");
        assert!(matches!(
            m_undef.validate_for_jit(),
            Err(SpirvValidationError::InvalidType(7) | SpirvValidationError::UndefinedType(6))
        ));

        // 2. OpFAdd with integer operands must fail validation before JIT lowering.
        let mut w_fadd = base_header(32);
        w_fadd.extend(mk_inst(Op::TypeVoid, &[1]));
        w_fadd.extend(mk_inst(Op::TypeFunction, &[2, 1]));
        w_fadd.extend(mk_inst(Op::TypeInt, &[3, 32, 0]));
        w_fadd.extend(mk_inst(Op::TypeFloat, &[4, 32]));
        w_fadd.extend(mk_inst(Op::Constant, &[3, 5, 7]));
        w_fadd.extend(mk_inst(Op::Function, &[1, 10, 0, 2]));
        w_fadd.extend(mk_inst(Op::Label, &[11]));
        w_fadd.extend(mk_inst(Op::FAdd, &[4, 12, 5, 5])); // int %5 fed to OpFAdd!
        w_fadd.extend(mk_inst(Op::Return, &[]));
        w_fadd.extend(mk_inst(Op::FunctionEnd, &[]));
        let m_fadd = SpirvModule::from_words(&w_fadd).expect("parse");
        assert_eq!(
            m_fadd.validate_for_jit(),
            Err(SpirvValidationError::TypeMismatch {
                op: Op::FAdd,
                id: 12
            })
        );

        // 3. OpIAdd with float operands must fail validation.
        let mut w_iadd = base_header(32);
        w_iadd.extend(mk_inst(Op::TypeVoid, &[1]));
        w_iadd.extend(mk_inst(Op::TypeFunction, &[2, 1]));
        w_iadd.extend(mk_inst(Op::TypeInt, &[3, 32, 0]));
        w_iadd.extend(mk_inst(Op::TypeFloat, &[4, 32]));
        w_iadd.extend(mk_inst(Op::Constant, &[4, 5, 1.0f32.to_bits()]));
        w_iadd.extend(mk_inst(Op::Function, &[1, 10, 0, 2]));
        w_iadd.extend(mk_inst(Op::Label, &[11]));
        w_iadd.extend(mk_inst(Op::IAdd, &[3, 12, 5, 5])); // float %5 fed to OpIAdd!
        w_iadd.extend(mk_inst(Op::Return, &[]));
        w_iadd.extend(mk_inst(Op::FunctionEnd, &[]));
        let m_iadd = SpirvModule::from_words(&w_iadd).expect("parse");
        assert_eq!(
            m_iadd.validate_for_jit(),
            Err(SpirvValidationError::TypeMismatch {
                op: Op::IAdd,
                id: 12
            })
        );

        // 4. OpPhi with mismatched incoming type must fail validation.
        let mut w_phi = base_header(32);
        w_phi.extend(mk_inst(Op::TypeVoid, &[1]));
        w_phi.extend(mk_inst(Op::TypeFunction, &[2, 1]));
        w_phi.extend(mk_inst(Op::TypeInt, &[3, 32, 0]));
        w_phi.extend(mk_inst(Op::TypeFloat, &[4, 32]));
        w_phi.extend(mk_inst(Op::Constant, &[3, 5, 1]));
        w_phi.extend(mk_inst(Op::Function, &[1, 10, 0, 2]));
        w_phi.extend(mk_inst(Op::Label, &[11]));
        w_phi.extend(mk_inst(Op::Branch, &[12]));
        w_phi.extend(mk_inst(Op::Label, &[12]));
        w_phi.extend(mk_inst(Op::Phi, &[4, 13, 5, 11])); // int %5 into float Phi!
        w_phi.extend(mk_inst(Op::Return, &[]));
        w_phi.extend(mk_inst(Op::FunctionEnd, &[]));
        let m_phi = SpirvModule::from_words(&w_phi).expect("parse");
        assert_eq!(
            m_phi.validate_for_jit(),
            Err(SpirvValidationError::TypeMismatch {
                op: Op::Phi,
                id: 13
            })
        );

        // 5. Spoofed `header.bound = 1` with multi-index `OpSpecConstantOp CompositeInsert`
        //    must allocate synthetic IDs strictly above all existing SSA/module IDs.
        let mut w_spoof = base_header(1);
        w_spoof.extend(mk_inst(Op::TypeVoid, &[1]));
        w_spoof.extend(mk_inst(Op::TypeFunction, &[2, 1]));
        w_spoof.extend(mk_inst(Op::TypeFloat, &[3, 32]));
        w_spoof.extend(mk_inst(Op::TypeVector, &[4, 3, 4]));
        w_spoof.extend(mk_inst(Op::TypeMatrix, &[5, 4, 4]));
        w_spoof.extend(mk_inst(Op::ConstantNull, &[5, 6]));
        w_spoof.extend(mk_inst(Op::Constant, &[3, 7, 1.0f32.to_bits()]));
        w_spoof.extend(mk_inst(
            Op::SpecConstantOp,
            &[5, 8, Op::CompositeInsert as u32, 7, 6, 1, 2],
        ));
        w_spoof.extend(mk_inst(Op::Function, &[1, 10, 0, 2]));
        w_spoof.extend(mk_inst(Op::Label, &[11]));
        w_spoof.extend(mk_inst(Op::FAdd, &[3, 25, 7, 7])); // SSA ID %25 > header.bound=1
        w_spoof.extend(mk_inst(Op::Return, &[]));
        w_spoof.extend(mk_inst(Op::FunctionEnd, &[]));
        let m_spoof = SpirvModule::from_words(&w_spoof).expect("parse spoofed bound");
        assert!(m_spoof.validate_for_jit().is_ok());
        if let Some(SpirvConst::Composite { constituents, .. }) = m_spoof.consts.get(&8) {
            assert!(
                constituents[1] > 25,
                "synthetic ID {} must not collide with SSA ID 25",
                constituents[1]
            );
        } else {
            panic!("expected mat4 composite for spoofed bound");
        }

        // 6. Large valid `header.bound = 300_000` must still support multi-index CompositeInsert.
        let mut w_big_bound = base_header(300_000);
        w_big_bound.extend(mk_inst(Op::TypeFloat, &[1, 32]));
        w_big_bound.extend(mk_inst(Op::TypeVector, &[2, 1, 4]));
        w_big_bound.extend(mk_inst(Op::TypeMatrix, &[3, 2, 4]));
        w_big_bound.extend(mk_inst(Op::ConstantNull, &[3, 4]));
        w_big_bound.extend(mk_inst(Op::Constant, &[1, 5, 1.0f32.to_bits()]));
        w_big_bound.extend(mk_inst(
            Op::SpecConstantOp,
            &[3, 6, Op::CompositeInsert as u32, 5, 4, 0, 1],
        ));
        let m_big = SpirvModule::from_words(&w_big_bound).expect("parse big bound");
        assert!(m_big.validate_for_jit().is_ok());
        assert!(matches!(
            m_big.consts.get(&6),
            Some(SpirvConst::Composite { constituents, .. }) if constituents[0] >= 300_000
        ));

        // 7. OpConstantComposite with mismatched constituent types must be rejected.
        let mut w_bad_cc = base_header(16);
        w_bad_cc.extend(mk_inst(Op::TypeInt, &[1, 32, 0]));
        w_bad_cc.extend(mk_inst(Op::TypeFloat, &[2, 32]));
        w_bad_cc.extend(mk_inst(Op::TypeVector, &[3, 2, 2]));
        w_bad_cc.extend(mk_inst(Op::Constant, &[1, 4, 7])); // i32
        w_bad_cc.extend(mk_inst(Op::ConstantComposite, &[3, 5, 4, 4])); // i32 inside vec2<f32>
        let m_bad_cc = SpirvModule::from_words(&w_bad_cc).expect("parse bad composite");
        assert_eq!(
            m_bad_cc.validate_for_jit(),
            Err(SpirvValidationError::InvalidCompositeConstant(5))
        );

        // 8. OpCompositeConstruct accepts valid vector concatenation `vec4(vec2, f32, f32)`
        //    and rejects int constituents; OpCopyObject rejects mismatched types.
        let mut w_cc_ok = base_header(32);
        w_cc_ok.extend(mk_inst(Op::TypeVoid, &[1]));
        w_cc_ok.extend(mk_inst(Op::TypeFunction, &[2, 1]));
        w_cc_ok.extend(mk_inst(Op::TypeFloat, &[3, 32]));
        w_cc_ok.extend(mk_inst(Op::TypeVector, &[4, 3, 2]));
        w_cc_ok.extend(mk_inst(Op::TypeVector, &[5, 3, 4]));
        w_cc_ok.extend(mk_inst(Op::Constant, &[3, 6, 1.0f32.to_bits()]));
        w_cc_ok.extend(mk_inst(Op::ConstantNull, &[4, 7]));
        w_cc_ok.extend(mk_inst(Op::Function, &[1, 10, 0, 2]));
        w_cc_ok.extend(mk_inst(Op::Label, &[11]));
        w_cc_ok.extend(mk_inst(Op::CompositeConstruct, &[5, 12, 7, 6, 6]));
        w_cc_ok.extend(mk_inst(Op::Return, &[]));
        w_cc_ok.extend(mk_inst(Op::FunctionEnd, &[]));
        assert!(SpirvModule::from_words(&w_cc_ok)
            .unwrap()
            .validate_for_jit()
            .is_ok());

        let mut w_copy_bad = base_header(32);
        w_copy_bad.extend(mk_inst(Op::TypeVoid, &[1]));
        w_copy_bad.extend(mk_inst(Op::TypeFunction, &[2, 1]));
        w_copy_bad.extend(mk_inst(Op::TypeInt, &[3, 32, 0]));
        w_copy_bad.extend(mk_inst(Op::TypeFloat, &[4, 32]));
        w_copy_bad.extend(mk_inst(Op::Constant, &[3, 5, 1]));
        w_copy_bad.extend(mk_inst(Op::Function, &[1, 10, 0, 2]));
        w_copy_bad.extend(mk_inst(Op::Label, &[11]));
        w_copy_bad.extend(mk_inst(Op::CopyObject, &[4, 12, 5]));
        w_copy_bad.extend(mk_inst(Op::Return, &[]));
        w_copy_bad.extend(mk_inst(Op::FunctionEnd, &[]));
        assert_eq!(
            SpirvModule::from_words(&w_copy_bad)
                .unwrap()
                .validate_for_jit(),
            Err(SpirvValidationError::TypeMismatch {
                op: Op::CopyObject,
                id: 12
            })
        );

        // 9. Valid GLSL 4.50 `refract(dvec3, dvec3, float)` must be accepted;
        //    64-bit `FindILsb` and float-exponent `Ldexp` must be rejected.
        let mut w_refract = base_header(32);
        let glsl_words: [u32; 4] = [
            u32::from_le_bytes(*b"GLSL"),
            u32::from_le_bytes(*b".std"),
            u32::from_le_bytes(*b".450"),
            0,
        ];
        w_refract.extend(mk_inst(
            Op::ExtInstImport,
            &[
                9,
                glsl_words[0],
                glsl_words[1],
                glsl_words[2],
                glsl_words[3],
            ],
        ));
        w_refract.extend(mk_inst(Op::TypeVoid, &[1]));
        w_refract.extend(mk_inst(Op::TypeFunction, &[2, 1]));
        w_refract.extend(mk_inst(Op::TypeFloat, &[3, 64]));
        w_refract.extend(mk_inst(Op::TypeVector, &[4, 3, 3]));
        w_refract.extend(mk_inst(Op::TypeFloat, &[5, 32]));
        w_refract.extend(mk_inst(Op::ConstantNull, &[4, 6]));
        w_refract.extend(mk_inst(Op::Constant, &[5, 7, 1.0f32.to_bits()]));
        w_refract.extend(mk_inst(Op::Function, &[1, 10, 0, 2]));
        w_refract.extend(mk_inst(Op::Label, &[11]));
        w_refract.extend(mk_inst(
            Op::ExtInst,
            &[4, 12, 9, GlslStd450Op::Refract as u32, 6, 6, 7],
        ));
        w_refract.extend(mk_inst(Op::Return, &[]));
        w_refract.extend(mk_inst(Op::FunctionEnd, &[]));
        assert!(SpirvModule::from_words(&w_refract)
            .unwrap()
            .validate_for_jit()
            .is_ok());

        let mut w_find64 = base_header(32);
        w_find64.extend(mk_inst(
            Op::ExtInstImport,
            &[
                9,
                glsl_words[0],
                glsl_words[1],
                glsl_words[2],
                glsl_words[3],
            ],
        ));
        w_find64.extend(mk_inst(Op::TypeVoid, &[1]));
        w_find64.extend(mk_inst(Op::TypeFunction, &[2, 1]));
        w_find64.extend(mk_inst(Op::TypeInt, &[3, 64, 0]));
        w_find64.extend(mk_inst(Op::ConstantNull, &[3, 4]));
        w_find64.extend(mk_inst(Op::Function, &[1, 10, 0, 2]));
        w_find64.extend(mk_inst(Op::Label, &[11]));
        w_find64.extend(mk_inst(
            Op::ExtInst,
            &[3, 12, 9, GlslStd450Op::FindILsb as u32, 4],
        ));
        w_find64.extend(mk_inst(Op::Return, &[]));
        w_find64.extend(mk_inst(Op::FunctionEnd, &[]));
        assert_eq!(
            SpirvModule::from_words(&w_find64)
                .unwrap()
                .validate_for_jit(),
            Err(SpirvValidationError::TypeMismatch {
                op: Op::ExtInst,
                id: 12
            })
        );
    }

    #[test]
    fn rejects_unbounded_compute_local_size() {
        for bad_ls in [
            [0u32, 1, 1],
            [1, 0, 1],
            [1, 1, 0],
            [65536, 65536, 1],
            [32, 32, 2],
            [1, 1, 65],
            [1025, 1, 1],
        ] {
            let mut w = base_header(16);
            w.extend(mk_inst(Op::EntryPoint, &[5, 3, 0x6e69616d, 0]));
            w.extend(mk_inst(
                Op::ExecutionMode,
                &[
                    3,
                    ExecutionMode::LocalSize as u32,
                    bad_ls[0],
                    bad_ls[1],
                    bad_ls[2],
                ],
            ));
            w.extend(mk_inst(Op::TypeVoid, &[1]));
            w.extend(mk_inst(Op::TypeFunction, &[2, 1]));
            w.extend(mk_inst(Op::Function, &[1, 3, 0, 2]));
            w.extend(mk_inst(Op::Label, &[4]));
            w.extend(mk_inst(Op::Return, &[]));
            w.extend(mk_inst(Op::FunctionEnd, &[]));
            let m = SpirvModule::from_words(&w).unwrap();
            assert_eq!(
                m.validate_for_jit(),
                Err(SpirvValidationError::ComputeWorkgroupSizeExceeded { local_size: bad_ls })
            );
        }

        // LocalSizeId with a zero-valued constant must also be rejected (not clamped to 1).
        let mut w_id = base_header(16);
        w_id.extend(mk_inst(Op::EntryPoint, &[5, 3, 0x6e69616d, 0]));
        w_id.extend(mk_inst(
            Op::ExecutionModeId,
            &[3, ExecutionMode::LocalSizeId as u32, 6, 7, 7],
        ));
        w_id.extend(mk_inst(Op::TypeVoid, &[1]));
        w_id.extend(mk_inst(Op::TypeFunction, &[2, 1]));
        w_id.extend(mk_inst(Op::TypeInt, &[5, 32, 0]));
        w_id.extend(mk_inst(Op::Constant, &[5, 6, 0]));
        w_id.extend(mk_inst(Op::Constant, &[5, 7, 1]));
        w_id.extend(mk_inst(Op::Function, &[1, 3, 0, 2]));
        w_id.extend(mk_inst(Op::Label, &[4]));
        w_id.extend(mk_inst(Op::Return, &[]));
        w_id.extend(mk_inst(Op::FunctionEnd, &[]));
        let m_id = SpirvModule::from_words(&w_id).unwrap();
        assert_eq!(
            m_id.validate_for_jit(),
            Err(SpirvValidationError::ComputeWorkgroupSizeExceeded {
                local_size: [0, 1, 1]
            })
        );

        // BuiltIn::WorkgroupSize constant with a zero component must also be rejected.
        let mut w_wg = base_header(16);
        w_wg.extend(mk_inst(Op::EntryPoint, &[5, 3, 0x6e69616d, 0]));
        w_wg.extend(mk_inst(
            Op::Decorate,
            &[9, Decoration::BuiltIn as u32, BuiltIn::WorkgroupSize as u32],
        ));
        w_wg.extend(mk_inst(Op::TypeVoid, &[1]));
        w_wg.extend(mk_inst(Op::TypeFunction, &[2, 1]));
        w_wg.extend(mk_inst(Op::TypeInt, &[5, 32, 0]));
        w_wg.extend(mk_inst(Op::TypeVector, &[8, 5, 3]));
        w_wg.extend(mk_inst(Op::Constant, &[5, 6, 0]));
        w_wg.extend(mk_inst(Op::Constant, &[5, 7, 1]));
        w_wg.extend(mk_inst(Op::ConstantComposite, &[8, 9, 7, 6, 7]));
        w_wg.extend(mk_inst(Op::Function, &[1, 3, 0, 2]));
        w_wg.extend(mk_inst(Op::Label, &[4]));
        w_wg.extend(mk_inst(Op::Return, &[]));
        w_wg.extend(mk_inst(Op::FunctionEnd, &[]));
        let m_wg = SpirvModule::from_words(&w_wg).unwrap();
        assert_eq!(
            m_wg.validate_for_jit(),
            Err(SpirvValidationError::ComputeWorkgroupSizeExceeded {
                local_size: [1, 0, 1]
            })
        );

        // BuiltIn::WorkgroupSize decorated on OpConstantNull %uvec3 must also be rejected.
        let mut w_wg_null = base_header(16);
        w_wg_null.extend(mk_inst(Op::EntryPoint, &[5, 3, 0x6e69616d, 0]));
        w_wg_null.extend(mk_inst(
            Op::Decorate,
            &[9, Decoration::BuiltIn as u32, BuiltIn::WorkgroupSize as u32],
        ));
        w_wg_null.extend(mk_inst(Op::TypeVoid, &[1]));
        w_wg_null.extend(mk_inst(Op::TypeFunction, &[2, 1]));
        w_wg_null.extend(mk_inst(Op::TypeInt, &[5, 32, 0]));
        w_wg_null.extend(mk_inst(Op::TypeVector, &[8, 5, 3]));
        w_wg_null.extend(mk_inst(Op::ConstantNull, &[8, 9]));
        w_wg_null.extend(mk_inst(Op::Function, &[1, 3, 0, 2]));
        w_wg_null.extend(mk_inst(Op::Label, &[4]));
        w_wg_null.extend(mk_inst(Op::Return, &[]));
        w_wg_null.extend(mk_inst(Op::FunctionEnd, &[]));
        let m_wg_null = SpirvModule::from_words(&w_wg_null).unwrap();
        assert_eq!(
            m_wg_null.validate_for_jit(),
            Err(SpirvValidationError::ComputeWorkgroupSizeExceeded {
                local_size: [0, 0, 0]
            })
        );
    }

    #[test]
    fn spec_const_scalar_type_checks_and_iaddcarry_widths() {
        // 1. Direct OpConstant with non-scalar (vec4) type must fail validate_for_jit().
        let mut w_bad_const = base_header(16);
        w_bad_const.extend(mk_inst(Op::TypeVoid, &[1]));
        w_bad_const.extend(mk_inst(Op::TypeFunction, &[2, 1]));
        w_bad_const.extend(mk_inst(Op::TypeFloat, &[3, 32]));
        w_bad_const.extend(mk_inst(Op::TypeVector, &[4, 3, 4]));
        w_bad_const.extend(mk_inst(Op::Constant, &[4, 5, 1])); // invalid: Scalar with Vector type!
        w_bad_const.extend(mk_inst(Op::Function, &[1, 10, 0, 2]));
        w_bad_const.extend(mk_inst(Op::Label, &[11]));
        w_bad_const.extend(mk_inst(Op::Return, &[]));
        w_bad_const.extend(mk_inst(Op::FunctionEnd, &[]));
        assert_eq!(
            SpirvModule::from_words(&w_bad_const)
                .unwrap()
                .validate_for_jit(),
            Err(SpirvValidationError::InvalidType(4))
        );

        // 2. SpecConstantOp type & width discipline:
        //    - %vec4 FAdd %f1 %f1 must fall back to Null (never Scalar { ty_id: %vec4 })
        //    - LogicalNot with non-bool res_ty must fall back to Null
        //    - QuantizeToF16 with non-f32 res_ty must fall back to Null
        //    - Vector IAdd with Null %uvec4 (mismatched width) for %uvec3 must fall back to Null
        //    - Vector Select with Null %bvec3 mask and mismatched unchosen arm must fall back to Null
        //    - ConvertUToF u64 -> f32 must not double-round through f64
        let mut w_spec = base_header(64);
        w_spec.extend(mk_inst(Op::TypeBool, &[1]));
        w_spec.extend(mk_inst(Op::TypeInt, &[2, 32, 0])); // u32
        w_spec.extend(mk_inst(Op::TypeInt, &[3, 64, 0])); // u64
        w_spec.extend(mk_inst(Op::TypeFloat, &[4, 32])); // f32
        w_spec.extend(mk_inst(Op::TypeVector, &[5, 4, 4])); // vec4
        w_spec.extend(mk_inst(Op::TypeVector, &[6, 2, 3])); // uvec3
        w_spec.extend(mk_inst(Op::TypeVector, &[7, 2, 4])); // uvec4
        w_spec.extend(mk_inst(Op::TypeVector, &[8, 1, 3])); // bvec3
        w_spec.extend(mk_inst(Op::Constant, &[4, 10, 1.0f32.to_bits()]));
        w_spec.extend(mk_inst(Op::Constant, &[2, 11, 1]));
        let dbl_round_u64: u64 = (1u64 << 63) + (1u64 << 39) + 1;
        w_spec.extend(mk_inst(
            Op::Constant,
            &[3, 12, dbl_round_u64 as u32, (dbl_round_u64 >> 32) as u32],
        ));
        w_spec.extend(mk_inst(Op::ConstantNull, &[7, 13])); // Null %uvec4
        w_spec.extend(mk_inst(Op::ConstantNull, &[6, 14])); // Null %uvec3
        w_spec.extend(mk_inst(Op::ConstantNull, &[8, 15])); // Null %bvec3
        w_spec.extend(mk_inst(
            Op::SpecConstantOp,
            &[5, 20, Op::FAdd as u32, 10, 10],
        ));
        w_spec.extend(mk_inst(
            Op::SpecConstantOp,
            &[2, 21, Op::LogicalNot as u32, 11],
        ));
        w_spec.extend(mk_inst(
            Op::SpecConstantOp,
            &[2, 22, Op::QuantizeToF16 as u32, 10],
        ));
        w_spec.extend(mk_inst(
            Op::SpecConstantOp,
            &[6, 23, Op::IAdd as u32, 14, 13],
        ));
        w_spec.extend(mk_inst(
            Op::SpecConstantOp,
            &[6, 24, Op::Select as u32, 15, 13, 14],
        ));
        w_spec.extend(mk_inst(
            Op::SpecConstantOp,
            &[4, 25, Op::ConvertUToF as u32, 12],
        ));
        let m_spec = SpirvModule::from_words(&w_spec).unwrap();
        assert!(matches!(
            m_spec.consts.get(&20),
            Some(SpirvConst::Null { ty_id: 5 })
        ));
        assert!(matches!(
            m_spec.consts.get(&21),
            Some(SpirvConst::Null { ty_id: 2 })
        ));
        assert!(matches!(
            m_spec.consts.get(&22),
            Some(SpirvConst::Null { ty_id: 2 })
        ));
        assert!(matches!(
            m_spec.consts.get(&23),
            Some(SpirvConst::Null { ty_id: 6 })
        ));
        assert!(matches!(
            m_spec.consts.get(&24),
            Some(SpirvConst::Null { ty_id: 6 })
        ));
        assert!(
            matches!(
                m_spec.consts.get(&25),
                Some(SpirvConst::Scalar { ty_id: 4, bits })
                    if *bits == (dbl_round_u64 as f32).to_bits() as u64
            ),
            "ConvertUToF u64->f32 must avoid f64 intermediate double-rounding: {:?}",
            m_spec.consts.get(&25)
        );
        assert!(m_spec.validate_for_jit().is_ok());

        // 3. OpIAddCarry / OpISubBorrow accept 8/16/32/64-bit unsigned ints in validate_for_jit().
        for width in [8u32, 16, 32, 64] {
            let mut w_c = base_header(32);
            w_c.extend(mk_inst(Op::TypeVoid, &[1]));
            w_c.extend(mk_inst(Op::TypeFunction, &[2, 1]));
            w_c.extend(mk_inst(Op::TypeInt, &[3, width, 0]));
            w_c.extend(mk_inst(Op::TypeStruct, &[4, 3, 3]));
            w_c.extend(mk_inst(Op::ConstantNull, &[3, 5]));
            w_c.extend(mk_inst(Op::Function, &[1, 10, 0, 2]));
            w_c.extend(mk_inst(Op::Label, &[11]));
            w_c.extend(mk_inst(Op::IAddCarry, &[4, 12, 5, 5]));
            w_c.extend(mk_inst(Op::ISubBorrow, &[4, 13, 5, 5]));
            w_c.extend(mk_inst(Op::Return, &[]));
            w_c.extend(mk_inst(Op::FunctionEnd, &[]));
            assert!(
                SpirvModule::from_words(&w_c)
                    .unwrap()
                    .validate_for_jit()
                    .is_ok(),
                "OpIAddCarry/OpISubBorrow must validate cleanly for u{width}"
            );
        }
    }

    #[test]
    fn rejects_malformed_subgroup_dot_quantize_ordered_image_lod_atomic_and_ray_query() {
        let wrap = |extra_types: &[Vec<u32>], body: &[Vec<u32>]| -> Vec<u32> {
            let mut w = base_header(64);
            w.extend(mk_inst(Op::TypeVoid, &[1]));
            w.extend(mk_inst(Op::TypeFunction, &[2, 1]));
            w.extend(mk_inst(Op::TypeBool, &[3]));
            w.extend(mk_inst(Op::TypeInt, &[4, 32, 0])); // u32
            w.extend(mk_inst(Op::TypeFloat, &[5, 32])); // f32
            w.extend(mk_inst(Op::TypeInt, &[6, 64, 0])); // u64
            w.extend(mk_inst(Op::TypeVector, &[7, 4, 4])); // uvec4
            w.extend(mk_inst(Op::TypeVector, &[8, 5, 4])); // vec4
            w.extend(mk_inst(Op::Constant, &[4, 10, 3])); // scope/u32 3
            w.extend(mk_inst(Op::Constant, &[5, 11, 1.0f32.to_bits()])); // f32 1.0
            w.extend(mk_inst(Op::ConstantNull, &[7, 12])); // uvec4 0
            w.extend(mk_inst(Op::ConstantNull, &[8, 13])); // vec4 0
            w.extend(mk_inst(Op::ConstantNull, &[3, 14])); // false
            for t in extra_types {
                w.extend(t);
            }
            w.extend(mk_inst(Op::Function, &[1, 20, 0, 2]));
            w.extend(mk_inst(Op::Label, &[21]));
            for b in body {
                w.extend(b);
            }
            w.extend(mk_inst(Op::Return, &[]));
            w.extend(mk_inst(Op::FunctionEnd, &[]));
            w
        };

        // 1. Subgroup All/Ballot/Shuffle with float predicate or float lane ID
        assert!(SpirvModule::from_words(&wrap(
            &[],
            &[mk_inst(Op::GroupNonUniformAll, &[3, 30, 10, 11])],
        ))
        .unwrap()
        .validate_for_jit()
        .is_err());
        assert!(SpirvModule::from_words(&wrap(
            &[],
            &[mk_inst(Op::GroupNonUniformBallot, &[7, 30, 10, 11])],
        ))
        .unwrap()
        .validate_for_jit()
        .is_err());
        assert!(SpirvModule::from_words(&wrap(
            &[],
            &[mk_inst(Op::GroupNonUniformShuffle, &[4, 30, 10, 10, 11])],
        ))
        .unwrap()
        .validate_for_jit()
        .is_err());

        // 2. OpSDot / OpSDotAccSat with float operands
        assert!(
            SpirvModule::from_words(&wrap(&[], &[mk_inst(Op::SDot, &[4, 30, 13, 13])],))
                .unwrap()
                .validate_for_jit()
                .is_err()
        );
        assert!(SpirvModule::from_words(&wrap(
            &[],
            &[mk_inst(Op::SDotAccSat, &[4, 30, 12, 12, 11])],
        ))
        .unwrap()
        .validate_for_jit()
        .is_err());

        // 3. OpQuantizeToF16 / OpOrdered / OpUnordered with integer operands
        assert!(
            SpirvModule::from_words(&wrap(&[], &[mk_inst(Op::QuantizeToF16, &[4, 30, 10])],))
                .unwrap()
                .validate_for_jit()
                .is_err()
        );
        assert!(
            SpirvModule::from_words(&wrap(&[], &[mk_inst(Op::Ordered, &[3, 30, 10, 10])],))
                .unwrap()
                .validate_for_jit()
                .is_err()
        );
        assert!(
            SpirvModule::from_words(&wrap(&[], &[mk_inst(Op::Unordered, &[3, 30, 10, 10])],))
                .unwrap()
                .validate_for_jit()
                .is_err()
        );

        // 4. OpImageSampleExplicitLod with non-float Lod operand (mask 0x02, operand u32 10)
        assert!(SpirvModule::from_words(&wrap(
            &[
                mk_inst(Op::TypeImage, &[15, 5, 1, 0, 0, 0, 1, 0]),
                mk_inst(Op::TypeSampledImage, &[16, 15]),
                mk_inst(Op::ConstantNull, &[16, 17]),
            ],
            &[mk_inst(
                Op::ImageSampleExplicitLod,
                &[8, 30, 17, 13, 0x0002, 10],
            )],
        ))
        .unwrap()
        .validate_for_jit()
        .is_err());

        // 5. OpAtomicCompareExchangeWeak with float compare/value operands on u32 pointer
        assert!(SpirvModule::from_words(&wrap(
            &[
                mk_inst(Op::TypePointer, &[15, 7, 4]),
                mk_inst(Op::Variable, &[15, 16, 7]),
            ],
            &[mk_inst(
                Op::AtomicCompareExchangeWeak,
                &[4, 30, 16, 10, 10, 10, 11, 11],
            )],
        ))
        .unwrap()
        .validate_for_jit()
        .is_err());

        // 6. OpRayQueryGetRayTMinKHR with u64 result type, truncated OpRayQueryInitializeKHR,
        //    and 8-operand OpRayQueryInitializeKHR with non-AccelerationStructure operand 1.
        assert!(SpirvModule::from_words(&wrap(
            &[
                mk_inst(Op::TypeRayQueryKHR, &[15]),
                mk_inst(Op::TypePointer, &[16, 7, 15]),
                mk_inst(Op::Variable, &[16, 17, 7]),
            ],
            &[mk_inst(Op::RayQueryGetRayTMinKHR, &[6, 30, 17])],
        ))
        .unwrap()
        .validate_for_jit()
        .is_err());
        assert!(SpirvModule::from_words(&wrap(
            &[
                mk_inst(Op::TypeRayQueryKHR, &[15]),
                mk_inst(Op::TypePointer, &[16, 7, 15]),
                mk_inst(Op::Variable, &[16, 17, 7]),
            ],
            &[mk_inst(Op::RayQueryInitializeKHR, &[17, 10])],
        ))
        .is_err());
        assert!(SpirvModule::from_words(&wrap(
            &[
                mk_inst(Op::TypeRayQueryKHR, &[15]),
                mk_inst(Op::TypePointer, &[16, 7, 15]),
                mk_inst(Op::Variable, &[16, 17, 7]),
                mk_inst(Op::TypeVector, &[18, 5, 3]),
                mk_inst(Op::ConstantNull, &[18, 19]),
            ],
            &[mk_inst(
                Op::RayQueryInitializeKHR,
                &[17, 11, 10, 10, 19, 11, 19, 11],
            )],
        ))
        .unwrap()
        .validate_for_jit()
        .is_err());

        // 7. OpSDot with 64-bit vector inputs + trailing PackedVectorFormat operand,
        //    OpGroupNonUniformElect with non-bool result type,
        //    OpImageSampleDrefExplicitLod with u64 result type, and
        //    OpImageFetch with f32 Offset / i64 Coord.
        assert!(SpirvModule::from_words(&wrap(
            &[
                mk_inst(Op::TypeVector, &[15, 6, 2]),
                mk_inst(Op::ConstantNull, &[15, 16]),
            ],
            &[mk_inst(Op::SDot, &[6, 30, 16, 16, 0])],
        ))
        .unwrap()
        .validate_for_jit()
        .is_err());
        assert!(SpirvModule::from_words(&wrap(
            &[],
            &[mk_inst(Op::GroupNonUniformElect, &[6, 30, 10])],
        ))
        .unwrap()
        .validate_for_jit()
        .is_err());
        assert!(SpirvModule::from_words(&wrap(
            &[
                mk_inst(Op::TypeImage, &[15, 5, 1, 0, 0, 0, 1, 0]),
                mk_inst(Op::TypeSampledImage, &[16, 15]),
                mk_inst(Op::ConstantNull, &[16, 17]),
            ],
            &[mk_inst(
                Op::ImageSampleDrefExplicitLod,
                &[6, 30, 17, 13, 11, 0x0002, 11],
            )],
        ))
        .unwrap()
        .validate_for_jit()
        .is_err());
        assert!(SpirvModule::from_words(&wrap(
            &[
                mk_inst(Op::TypeImage, &[15, 5, 1, 0, 0, 0, 1, 0]),
                mk_inst(Op::ConstantNull, &[15, 16]),
                mk_inst(Op::TypeVector, &[22, 4, 2]),
                mk_inst(Op::ConstantNull, &[22, 23]),
            ],
            &[mk_inst(Op::ImageFetch, &[8, 30, 16, 23, 0x0010, 13])],
        ))
        .unwrap()
        .validate_for_jit()
        .is_err());
        assert!(SpirvModule::from_words(&wrap(
            &[
                mk_inst(Op::TypeImage, &[15, 5, 1, 0, 0, 0, 1, 0]),
                mk_inst(Op::ConstantNull, &[15, 16]),
                mk_inst(Op::TypeVector, &[22, 6, 2]),
                mk_inst(Op::ConstantNull, &[22, 23]),
            ],
            &[mk_inst(Op::ImageFetch, &[8, 30, 16, 23])],
        ))
        .unwrap()
        .validate_for_jit()
        .is_err());
    }
    #[test]
    fn scalar_layout_preserves_explicit_struct_array_stride() {
        let mut words = base_header(8);
        words.extend(mk_inst(
            Op::Decorate,
            &[6, Decoration::ArrayStride as u32, 12],
        ));
        words.extend(mk_inst(Op::TypeFloat, &[1, 32]));
        words.extend(mk_inst(Op::TypeVector, &[2, 1, 3]));
        words.extend(mk_inst(Op::TypeStruct, &[3, 2]));
        words.extend(mk_inst(Op::TypeInt, &[4, 32, 0]));
        words.extend(mk_inst(Op::Constant, &[4, 5, 2]));
        words.extend(mk_inst(Op::TypeArray, &[6, 3, 5]));
        let m = SpirvModule::from_words(&words).unwrap();
        assert_eq!(m.type_byte_size(3), 16);
        assert_eq!(m.type_byte_size(6), 24);
    }

    #[test]
    fn ray_query_khr_is_charged_in_private_and_local_budgets() {
        assert_eq!(RAY_QUERY_KHR_STORAGE_BYTES, 3520);
        assert_eq!(
            RAY_QUERY_KHR_STORAGE_SCALARS * 4,
            RAY_QUERY_KHR_STORAGE_BYTES
        );
        let build_private = |count: u32, stride: Option<u32>| -> Vec<u32> {
            let mut w = base_header(10);
            if let Some(st) = stride {
                w.extend(mk_inst(
                    Op::Decorate,
                    &[4, Decoration::ArrayStride as u32, st],
                ));
            }
            w.extend(mk_inst(Op::TypeRayQueryKHR, &[1]));
            w.extend(mk_inst(Op::TypeInt, &[2, 32, 0]));
            w.extend(mk_inst(Op::Constant, &[2, 3, count]));
            w.extend(mk_inst(Op::TypeArray, &[4, 1, 3]));
            w.extend(mk_inst(
                Op::TypePointer,
                &[5, StorageClass::Private as u32, 4],
            ));
            w.extend(mk_inst(Op::Variable, &[5, 6, StorageClass::Private as u32]));
            w
        };
        for count in [1u32, 8, 148] {
            let m = SpirvModule::from_words(&build_private(count, None)).expect("parse rq private");
            assert_eq!(
                m.validate_for_jit(),
                Ok(()),
                "rq[{count}] should fit local budgets"
            );
        }
        let m_scalar = SpirvModule::from_words(&build_private(150, None)).expect("parse rq 150");
        assert_eq!(
            m_scalar.validate_for_jit(),
            Err(SpirvValidationError::LocalMemoryTooLarge(132_000))
        );
        let m = SpirvModule::from_words(&build_private(18000, None)).expect("parse rq 18000");
        assert_eq!(
            m.type_byte_size(4),
            18000 * RAY_QUERY_KHR_STORAGE_BYTES as u32
        );
        assert_eq!(
            m.validate_for_jit(),
            Err(SpirvValidationError::LocalMemoryTooLarge(63_360_000))
        );
        let m_stride =
            SpirvModule::from_words(&build_private(18000, Some(8))).expect("parse rq stride");
        assert_eq!(
            m_stride.validate_for_jit(),
            Err(SpirvValidationError::LocalMemoryTooLarge(63_360_000))
        );
        let build_local = |count: u32| -> Vec<u32> {
            let mut w = base_header(16);
            w.extend(mk_inst(Op::TypeVoid, &[1]));
            w.extend(mk_inst(Op::TypeFunction, &[2, 1]));
            w.extend(mk_inst(Op::TypeRayQueryKHR, &[5]));
            w.extend(mk_inst(Op::TypeInt, &[6, 32, 0]));
            w.extend(mk_inst(Op::Constant, &[6, 7, count]));
            w.extend(mk_inst(Op::TypeArray, &[8, 5, 7]));
            w.extend(mk_inst(
                Op::TypePointer,
                &[9, StorageClass::Function as u32, 8],
            ));
            w.extend(mk_inst(Op::Function, &[1, 3, 0, 2]));
            w.extend(mk_inst(Op::Label, &[4]));
            w.extend(mk_inst(
                Op::Variable,
                &[9, 10, StorageClass::Function as u32],
            ));
            w.extend(mk_inst(Op::Return, &[]));
            w.extend(mk_inst(Op::FunctionEnd, &[]));
            w
        };
        let m_local = SpirvModule::from_words(&build_local(18000)).expect("parse local rq 18000");
        assert_eq!(
            m_local.validate_for_jit(),
            Err(SpirvValidationError::LocalMemoryTooLarge(63_360_000))
        );
        let m_local_small = SpirvModule::from_words(&build_local(2)).expect("parse local rq 2");
        assert_eq!(m_local_small.validate_for_jit(), Ok(()));
    }

    #[test]
    fn f64_to_f16_spec_const_single_rounds_without_double_rounding() {
        // Double-rounding traps where `v as f32` rounds to an f16 midpoint, causing
        // `f32_to_f16_bits(v as f32)` to round a second time into the wrong half-float:
        // 1. `1.0 + 2^-10 + 2^-11 - 2^-35`: strictly < midpoint between 0x3C01 and 0x3C02 -> 0x3C01.
        let trap_normal = f64::from_bits(0x3FF0_05FF_FFFF_F000);
        assert_eq!(f32_to_f16_bits(trap_normal as f32), 0x3C02);
        assert_eq!(f64_to_f16_bits(trap_normal), 0x3C01);
        // 2. `2^-25 + 2^-77`: strictly > subnormal midpoint 2^-25 -> 0x0001 (not 0x0000).
        let trap_sub = f64::from_bits(0x3E60_0000_0000_0001);
        assert_eq!(f32_to_f16_bits(trap_sub as f32), 0x0000);
        assert_eq!(f64_to_f16_bits(trap_sub), 0x0001);
        // 3. Exact subnormal midpoint `2^-25` ties to even -> 0x0000; max subnormal + half ULP -> 0x0400.
        assert_eq!(f64_to_f16_bits(2.0f64.powi(-25)), 0x0000);
        assert_eq!(f64_to_f16_bits(2.0f64.powi(-14) - 2.0f64.powi(-25)), 0x0400);
        // 4. `65520.0 - 2^-30`: strictly < overflow threshold 65520 -> 0x7BFF (not +Inf 0x7C00).
        let trap_max = f64::from_bits(0x40EF_FDFF_FFFF_FFFF);
        assert_eq!(f32_to_f16_bits(trap_max as f32), 0x7C00);
        assert_eq!(f64_to_f16_bits(trap_max), 0x7BFF);

        // End-to-end SpecConstantOp OpFConvert f64 -> f16.
        let mut w = base_header(16);
        w.extend(mk_inst(Op::TypeFloat, &[1, 64]));
        w.extend(mk_inst(Op::TypeFloat, &[2, 16]));
        let lo = trap_normal.to_bits() as u32;
        let hi = (trap_normal.to_bits() >> 32) as u32;
        w.extend(mk_inst(Op::SpecConstant, &[1, 3, lo, hi]));
        w.extend(mk_inst(Op::SpecConstantOp, &[2, 4, Op::FConvert as u32, 3]));
        let m = SpirvModule::from_words(&w).expect("parse f64->f16 spec op");
        assert!(matches!(
            m.consts.get(&4),
            Some(SpirvConst::Scalar {
                ty_id: 2,
                bits: 0x3C01
            })
        ));
    }

    #[test]
    fn untyped_pointer_ops_require_capability_and_reject_orphan_access_chains() {
        // 1. OpTypeUntypedPointerKHR without OpCapability UntypedPointersKHR must be rejected.
        let mut w_no_cap = base_header(16);
        w_no_cap.extend(mk_inst(
            Op::TypeUntypedPointerKHR,
            &[1, StorageClass::StorageBuffer as u32],
        ));
        assert!(matches!(
            SpirvModule::from_words(&w_no_cap),
            Err(SpirvDecodeError::InvalidUntypedPointer { .. })
        ));

        // 2. OpUntypedAccessChainKHR without any OpTypeUntypedPointerKHR must still be rejected
        //    (must not early-return when `untyped_types.is_empty()`).
        let mut w_orphan = base_header(20);
        w_orphan.extend(mk_inst(
            Op::Capability,
            &[Capability::UntypedPointersKHR as u32],
        ));
        w_orphan.extend(mk_inst(Op::TypeVoid, &[1]));
        w_orphan.extend(mk_inst(Op::TypeFunction, &[2, 1]));
        w_orphan.extend(mk_inst(Op::TypeInt, &[3, 32, 0]));
        w_orphan.extend(mk_inst(
            Op::TypePointer,
            &[4, StorageClass::StorageBuffer as u32, 3],
        ));
        w_orphan.extend(mk_inst(Op::Constant, &[3, 5, 0]));
        w_orphan.extend(mk_inst(
            Op::Variable,
            &[4, 6, StorageClass::StorageBuffer as u32],
        ));
        w_orphan.extend(mk_inst(Op::Function, &[1, 7, 0, 2]));
        w_orphan.extend(mk_inst(Op::Label, &[8]));
        w_orphan.extend(mk_inst(Op::UntypedAccessChainKHR, &[4, 9, 3, 6]));
        w_orphan.extend(mk_inst(Op::Return, &[]));
        w_orphan.extend(mk_inst(Op::FunctionEnd, &[]));
        assert!(matches!(
            SpirvModule::from_words(&w_orphan),
            Err(SpirvDecodeError::InvalidUntypedPointer { .. })
        ));
    }
}
