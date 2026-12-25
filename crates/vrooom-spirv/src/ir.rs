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
    BuiltIn, Decoration, ExecutionMode, ExecutionModel, Op, SpirvDecodeError, SpirvHeader,
    SpirvModuleView, StorageClass,
};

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
    Selection { merge_block: u32 },
    Loop { merge_block: u32, continue_block: u32 },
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

/// Convert `f32` to IEEE-754 binary16 bits (round-to-nearest-even).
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
    if unbiased < -24 {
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
        let mut val_types: HashMap<u32, u32> = HashMap::new();
        let mut cur_func: Option<SpirvFunction> = None;
        let mut cur_block: Option<SpirvBlock> = None;

        for inst_res in view.instructions() {
            let inst = inst_res?;
            let ops = inst.operands();
            match inst.op {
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
                                    local_sizes.insert(
                                        ep_id,
                                        [ops[2].max(1), ops[3].max(1), ops[4].max(1)],
                                    );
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
                                ExecutionMode::RoundingModeRTZ if ops.len() >= 3 && ops[2] == 16 => {
                                    rtz_16_eps.insert(ep_id);
                                    module.uses_float_controls = true;
                                }
                                ExecutionMode::SignedZeroInfNanPreserve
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
                        let entry = module.decorations.entry(target).or_default();
                        if let Some(dec) = Decoration::from_u32(ops[1]) {
                            match dec {
                                Decoration::BuiltIn if ops.len() >= 3 => {
                                    entry.builtin = BuiltIn::from_u32(ops[2]);
                                }
                                Decoration::DescriptorSet if ops.len() >= 3 => {
                                    entry.descriptor_set = Some(ops[2]);
                                }
                                Decoration::Binding if ops.len() >= 3 => {
                                    entry.binding = Some(ops[2]);
                                }
                                Decoration::Location if ops.len() >= 3 => {
                                    entry.location = Some(ops[2]);
                                }
                                Decoration::Component if ops.len() >= 3 => {
                                    entry.component = Some(ops[2]);
                                }
                                Decoration::Index if ops.len() >= 3 => {
                                    entry.index = Some(ops[2]);
                                }
                                Decoration::ArrayStride if ops.len() >= 3 => {
                                    entry.array_stride = Some(ops[2]);
                                }
                                Decoration::SpecId if ops.len() >= 3 => {
                                    entry.spec_id = Some(ops[2]);
                                }
                                Decoration::FPRoundingMode if ops.len() >= 3 => {
                                    entry.fp_rounding_mode = Some(ops[2]);
                                }
                                Decoration::FPFastMathMode => {
                                    module.uses_float_controls = true;
                                }
                                Decoration::XfbBuffer if ops.len() >= 3 => {
                                    entry.xfb_buffer = Some(ops[2]);
                                }
                                Decoration::XfbStride if ops.len() >= 3 => {
                                    entry.xfb_stride = Some(ops[2]);
                                }
                                Decoration::Offset if ops.len() >= 3 => {
                                    entry.offset = Some(ops[2]);
                                }
                                Decoration::Stream if ops.len() >= 3 => {
                                    entry.stream = Some(ops[2]);
                                }
                                Decoration::NonUniform => {
                                    entry.non_uniform = true;
                                }
                                Decoration::Block => entry.block = true,
                                Decoration::BufferBlock => entry.buffer_block = true,
                                Decoration::Flat => entry.flat = true,
                                Decoration::NoPerspective => entry.no_perspective = true,
                                Decoration::Centroid => entry.centroid = true,
                                Decoration::Sample => entry.sample = true,
                                _ => {}
                            }
                        }
                    }
                }
                Op::MemberDecorate => {
                    if ops.len() >= 3 {
                        let struct_id = ops[0];
                        let member_idx = ops[1];
                        if let Some(dec) = Decoration::from_u32(ops[2]) {
                            match dec {
                                Decoration::Offset if ops.len() >= 4 => {
                                    module.member_offsets.insert((struct_id, member_idx), ops[3]);
                                }
                                Decoration::BuiltIn if ops.len() >= 4 => {
                                    if let Some(bi) = BuiltIn::from_u32(ops[3]) {
                                        module.member_builtins.insert((struct_id, member_idx), bi);
                                    }
                                }
                                Decoration::Location if ops.len() >= 4 => {
                                    module
                                        .member_locations
                                        .insert((struct_id, member_idx), ops[3]);
                                }
                                Decoration::Component if ops.len() >= 4 => {
                                    module
                                        .member_components
                                        .insert((struct_id, member_idx), ops[3]);
                                }
                                Decoration::Flat => {
                                    module.member_flat.insert((struct_id, member_idx));
                                }
                                Decoration::NoPerspective => {
                                    module.member_no_perspective.insert((struct_id, member_idx));
                                }
                                Decoration::Centroid => {
                                    module.member_centroid.insert((struct_id, member_idx));
                                }
                                Decoration::Sample => {
                                    module.member_sample.insert((struct_id, member_idx));
                                }
                                Decoration::MatrixStride if ops.len() >= 4 => {
                                    module
                                        .member_matrix_strides
                                        .insert((struct_id, member_idx), ops[3]);
                                }
                                Decoration::RowMajor => {
                                    module.member_row_major.insert((struct_id, member_idx), true);
                                }
                                Decoration::ColMajor => {
                                    module.member_row_major.insert((struct_id, member_idx), false);
                                }
                                Decoration::XfbBuffer if ops.len() >= 4 => {
                                    module
                                        .member_xfb_buffers
                                        .insert((struct_id, member_idx), ops[3]);
                                }
                                Decoration::XfbStride if ops.len() >= 4 => {
                                    module
                                        .member_xfb_strides
                                        .insert((struct_id, member_idx), ops[3]);
                                }
                                Decoration::Stream if ops.len() >= 4 => {
                                    module
                                        .member_streams
                                        .insert((struct_id, member_idx), ops[3]);
                                }
                                _ => {}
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
                Op::TypePointer if ops.len() >= 3 => {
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
                    module.types.insert(
                        ops[0],
                        SpirvType::SampledImage { image_ty: ops[1] },
                    );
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
                Op::Variable if ops.len() >= 3 => {
                    let ptr_ty = ops[0];
                    let id = ops[1];
                    let sc = StorageClass::from_u32(ops[2]).unwrap_or(StorageClass::Function);
                    let init = ops.get(3).copied();
                    let pointee_ty = match module.types.get(&ptr_ty) {
                        Some(SpirvType::Pointer { pointee_ty, .. }) => *pointee_ty,
                        _ => 0,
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
                            matches!(module.types.get(&tid), Some(SpirvType::Int { width: 64, .. }))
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
                    if inst.op == Op::ControlBarrier {
                        // Only CrossDevice(0), Device(1), or Workgroup(2) execution scopes require
                        // workgroup-wide coroutine suspension; Subgroup(3)/Invocation(4) stay inline.
                        let is_wg_scope = ops
                            .first()
                            .and_then(|&id| module.consts.get(&id))
                            .and_then(|c| match c {
                                SpirvConst::Scalar { bits, .. } => Some((*bits as u32) <= 2),
                                _ => None,
                            })
                            .unwrap_or(true);
                        if is_wg_scope {
                            module.has_control_barrier = true;
                        }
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

        // Evaluate `OpSpecConstantOp` expressions in definition order.
        for (res_ty, res_id, raw_op, op_args) in spec_ops {
            if let Some(val) = module.eval_spec_constant_op(res_ty, raw_op, &op_args) {
                module.consts.insert(res_id, val);
            } else {
                module.consts.insert(res_id, SpirvConst::Null { ty_id: res_ty });
            }
        }

        // Resolve WorkgroupSize builtin constant (used by `layout(local_size_*_id = N) in;`).
        let mut wg_size_builtin: Option<[u32; 3]> = None;
        for (&cid, dec) in &module.decorations {
            if dec.builtin == Some(BuiltIn::WorkgroupSize) {
                if let Some(SpirvConst::Composite { constituents, .. }) = module.consts.get(&cid) {
                    if constituents.len() >= 3 {
                        let x = module.const_as_u32(constituents[0]).unwrap_or(1).max(1);
                        let y = module.const_as_u32(constituents[1]).unwrap_or(1).max(1);
                        let z = module.const_as_u32(constituents[2]).unwrap_or(1).max(1);
                        wg_size_builtin = Some([x, y, z]);
                    }
                }
            }
        }

        // Resolve LocalSizeId entries before mutably iterating `entry_points`.
        let resolved_ls_ids: HashMap<u32, [u32; 3]> = local_size_ids
            .into_iter()
            .map(|(ep_id, [x_id, y_id, z_id])| {
                let x = module.const_as_u32(x_id).unwrap_or(1).max(1);
                let y = module.const_as_u32(y_id).unwrap_or(1).max(1);
                let z = module.const_as_u32(z_id).unwrap_or(1).max(1);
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
                    ep.local_size = [ls[0].max(1), ls[1].max(1), ls[2].max(1)];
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
                        for idx in 0..member_tys.len() {
                            if let Some(&off) = module.member_offsets.get(&(tid, idx as u32)) {
                                member_offsets[idx] = off;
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
                let elem_sz = if *stride != 0 {
                    *stride
                } else {
                    self.type_byte_size_memo(*elem_ty, depth + 1, size_memo, align_memo, &mut sub)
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
                let len = self.const_as_u32(*len_const_id).unwrap_or(0) as u64;
                self.type_scalar_count_memo(*elem_ty, depth + 1, memo, &mut sub)
                    .saturating_mul(len)
            }
            Some(SpirvType::Struct { member_tys, .. }) => member_tys.iter().fold(0u64, |acc, &m| {
                acc.saturating_add(self.type_scalar_count_memo(m, depth + 1, memo, &mut sub))
            }),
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

    pub fn const_as_u32(&self, id: u32) -> Option<u32> {
        match self.consts.get(&id)? {
            SpirvConst::Scalar { bits, .. } => Some(*bits as u32),
            SpirvConst::Bool(b) => Some(if *b { 1 } else { 0 }),
            SpirvConst::Null { .. } => Some(0),
            _ => None,
        }
    }

    fn const_as_u64(&self, id: u32) -> Option<u64> {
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

    fn eval_spec_constant_op(&self, res_ty: u32, raw_op: u32, args: &[u32]) -> Option<SpirvConst> {
        let op = Op::from_u16(raw_op as u16)?;
        let res_is_bool = matches!(self.types.get(&res_ty), Some(SpirvType::Bool));
        let res_mask = match self.types.get(&res_ty) {
            Some(SpirvType::Int { width: 8, .. }) => 0xFFu64,
            Some(SpirvType::Int { width: 16, .. }) | Some(SpirvType::Float { width: 16 }) => {
                0xFFFFu64
            }
            Some(SpirvType::Int { width: 64, .. }) | Some(SpirvType::Float { width: 64 }) => {
                u64::MAX
            }
            _ => 0xFFFF_FFFFu64,
        };
        let make_int = |v: u64| SpirvConst::Scalar {
            ty_id: res_ty,
            bits: v & res_mask,
        };
        let make_float = |v: f64| {
            let bits = match self.types.get(&res_ty) {
                Some(SpirvType::Float { width: 16 }) => f32_to_f16_bits(v as f32) as u64,
                Some(SpirvType::Float { width: 64 }) => v.to_bits(),
                _ => (v as f32).to_bits() as u64,
            };
            SpirvConst::Scalar { ty_id: res_ty, bits }
        };

        match op {
            Op::CompositeExtract if args.len() >= 2 => {
                let mut cur = self.consts.get(&args[0])?.clone();
                for &idx in &args[1..] {
                    match cur {
                        SpirvConst::Composite { constituents, .. } => {
                            let cid = *constituents.get(idx as usize)?;
                            cur = if cid == 0 {
                                SpirvConst::Null { ty_id: res_ty }
                            } else {
                                self.consts.get(&cid)?.clone()
                            };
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
                Some(cur)
            }
            Op::CompositeInsert if args.len() >= 3 => {
                let obj_id = args[0];
                let comp_id = args[1];
                let idx = args[2] as usize;
                match self.consts.get(&comp_id).cloned() {
                    Some(SpirvConst::Composite {
                        ty_id,
                        mut constituents,
                    }) => {
                        if idx < constituents.len() {
                            constituents[idx] = obj_id;
                        }
                        Some(SpirvConst::Composite { ty_id, constituents })
                    }
                    Some(SpirvConst::Null { ty_id } | SpirvConst::Undef { ty_id }) => {
                        let len = match self.types.get(&ty_id) {
                            Some(SpirvType::Vector { count, .. }) => *count as usize,
                            Some(SpirvType::Array { len_const_id, .. }) => {
                                self.const_as_u32(*len_const_id).unwrap_or(0) as usize
                            }
                            Some(SpirvType::Struct { member_tys, .. }) => member_tys.len(),
                            _ => 0,
                        };
                        const MAX_SPEC_COMPOSITE_LEN: usize = 65536;
                        if len == 0 || len > MAX_SPEC_COMPOSITE_LEN {
                            return None;
                        }
                        let mut constituents = vec![0u32; len];
                        if idx < constituents.len() {
                            constituents[idx] = obj_id;
                        }
                        Some(SpirvConst::Composite { ty_id, constituents })
                    }
                    _ => None,
                }
            }
            Op::VectorShuffle if args.len() >= 3 => {
                let vec_constituents = |id: u32| -> Option<Vec<u32>> {
                    match self.consts.get(&id) {
                        Some(SpirvConst::Composite { constituents, .. }) => {
                            Some(constituents.clone())
                        }
                        Some(SpirvConst::Null { ty_id } | SpirvConst::Undef { ty_id }) => {
                            match self.types.get(ty_id) {
                                Some(SpirvType::Vector { count, .. }) if *count <= 16 => {
                                    Some(vec![0u32; *count as usize])
                                }
                                _ => None,
                            }
                        }
                        _ => None,
                    }
                };
                let c1 = vec_constituents(args[0])?;
                let c2 = vec_constituents(args[1])?;
                let n1 = c1.len();
                let fallback = c1
                    .iter()
                    .chain(c2.iter())
                    .copied()
                    .find(|&id| id != 0)
                    .unwrap_or(0);
                let mut out = Vec::with_capacity(args.len() - 2);
                for &sel in &args[2..] {
                    if sel == u32::MAX {
                        out.push(fallback);
                        continue;
                    }
                    let s = sel as usize;
                    if s < n1 {
                        out.push(c1[s]);
                    } else if s - n1 < c2.len() {
                        out.push(c2[s - n1]);
                    } else {
                        out.push(fallback);
                    }
                }
                Some(SpirvConst::Composite {
                    ty_id: res_ty,
                    constituents: out,
                })
            }
            Op::SConvert | Op::UConvert | Op::Bitcast if !args.is_empty() => {
                let v = if op == Op::SConvert {
                    self.const_as_i64(args[0])? as u64
                } else {
                    self.const_as_u64(args[0])?
                };
                Some(make_int(v))
            }
            Op::FConvert if !args.is_empty() => Some(make_float(self.const_as_f64(args[0])?)),
            Op::QuantizeToF16 if !args.is_empty() => {
                let raw_bits = match self.consts.get(&args[0])? {
                    SpirvConst::Scalar { bits, .. } => *bits as u32,
                    SpirvConst::Null { .. } => 0u32,
                    _ => return None,
                };
                let q = quantize_f32_to_f16_bits(raw_bits);
                Some(SpirvConst::Scalar {
                    ty_id: res_ty,
                    bits: q as u64,
                })
            }
            Op::ConvertFToS if !args.is_empty() => {
                Some(make_int((self.const_as_f64(args[0])? as i64) as u64))
            }
            Op::ConvertFToU if !args.is_empty() => {
                Some(make_int(self.const_as_f64(args[0])? as u64))
            }
            Op::ConvertSToF if !args.is_empty() => {
                Some(make_float(self.const_as_i64(args[0])? as f64))
            }
            Op::ConvertUToF if !args.is_empty() => {
                Some(make_float(self.const_as_u64(args[0])? as f64))
            }
            Op::SNegate if !args.is_empty() => {
                Some(make_int(self.const_as_i64(args[0])?.wrapping_neg() as u64))
            }
            Op::Not if !args.is_empty() => Some(make_int(!self.const_as_u64(args[0])?)),
            Op::LogicalNot if !args.is_empty() => {
                Some(SpirvConst::Bool(self.const_as_u64(args[0])? == 0))
            }
            Op::FNegate if !args.is_empty() => Some(make_float(-self.const_as_f64(args[0])?)),
            Op::IAdd if args.len() >= 2 => Some(make_int(
                self.const_as_u64(args[0])?.wrapping_add(self.const_as_u64(args[1])?),
            )),
            Op::ISub if args.len() >= 2 => Some(make_int(
                self.const_as_u64(args[0])?.wrapping_sub(self.const_as_u64(args[1])?),
            )),
            Op::IMul if args.len() >= 2 => Some(make_int(
                self.const_as_u64(args[0])?.wrapping_mul(self.const_as_u64(args[1])?),
            )),
            Op::UDiv if args.len() >= 2 => {
                let d = self.const_as_u64(args[1])?;
                Some(make_int(if d == 0 { 0 } else { self.const_as_u64(args[0])? / d }))
            }
            Op::SDiv if args.len() >= 2 => {
                let d = self.const_as_i64(args[1])?;
                Some(make_int(if d == 0 {
                    0
                } else {
                    self.const_as_i64(args[0])?.wrapping_div(d) as u64
                }))
            }
            Op::UMod if args.len() >= 2 => {
                let d = self.const_as_u64(args[1])?;
                Some(make_int(if d == 0 { 0 } else { self.const_as_u64(args[0])? % d }))
            }
            Op::SRem if args.len() >= 2 => {
                let d = self.const_as_i64(args[1])?;
                Some(make_int(if d == 0 {
                    0
                } else {
                    self.const_as_i64(args[0])?.wrapping_rem(d) as u64
                }))
            }
            Op::SMod if args.len() >= 2 => {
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
            Op::ShiftLeftLogical if args.len() >= 2 => {
                let sh = (self.const_as_u64(args[1])? & 63) as u32;
                Some(make_int(self.const_as_u64(args[0])?.wrapping_shl(sh)))
            }
            Op::ShiftRightLogical if args.len() >= 2 => {
                let sh = (self.const_as_u64(args[1])? & 63) as u32;
                Some(make_int(self.const_as_u64(args[0])?.wrapping_shr(sh)))
            }
            Op::ShiftRightArithmetic if args.len() >= 2 => {
                let sh = (self.const_as_u64(args[1])? & 63) as u32;
                Some(make_int(self.const_as_i64(args[0])?.wrapping_shr(sh) as u64))
            }
            Op::BitwiseOr if args.len() >= 2 => Some(make_int(
                self.const_as_u64(args[0])? | self.const_as_u64(args[1])?,
            )),
            Op::BitwiseXor if args.len() >= 2 => Some(make_int(
                self.const_as_u64(args[0])? ^ self.const_as_u64(args[1])?,
            )),
            Op::BitwiseAnd if args.len() >= 2 => Some(make_int(
                self.const_as_u64(args[0])? & self.const_as_u64(args[1])?,
            )),
            Op::LogicalOr if args.len() >= 2 => Some(SpirvConst::Bool(
                (self.const_as_u64(args[0])? != 0) || (self.const_as_u64(args[1])? != 0),
            )),
            Op::LogicalAnd if args.len() >= 2 => Some(SpirvConst::Bool(
                (self.const_as_u64(args[0])? != 0) && (self.const_as_u64(args[1])? != 0),
            )),
            Op::LogicalEqual | Op::IEqual if args.len() >= 2 => {
                Some(SpirvConst::Bool(self.const_as_u64(args[0])? == self.const_as_u64(args[1])?))
            }
            Op::LogicalNotEqual | Op::INotEqual if args.len() >= 2 => {
                Some(SpirvConst::Bool(self.const_as_u64(args[0])? != self.const_as_u64(args[1])?))
            }
            Op::ULessThan if args.len() >= 2 => {
                Some(SpirvConst::Bool(self.const_as_u64(args[0])? < self.const_as_u64(args[1])?))
            }
            Op::ULessThanEqual if args.len() >= 2 => {
                Some(SpirvConst::Bool(self.const_as_u64(args[0])? <= self.const_as_u64(args[1])?))
            }
            Op::UGreaterThan if args.len() >= 2 => {
                Some(SpirvConst::Bool(self.const_as_u64(args[0])? > self.const_as_u64(args[1])?))
            }
            Op::UGreaterThanEqual if args.len() >= 2 => {
                Some(SpirvConst::Bool(self.const_as_u64(args[0])? >= self.const_as_u64(args[1])?))
            }
            Op::SLessThan if args.len() >= 2 => {
                Some(SpirvConst::Bool(self.const_as_i64(args[0])? < self.const_as_i64(args[1])?))
            }
            Op::SLessThanEqual if args.len() >= 2 => {
                Some(SpirvConst::Bool(self.const_as_i64(args[0])? <= self.const_as_i64(args[1])?))
            }
            Op::SGreaterThan if args.len() >= 2 => {
                Some(SpirvConst::Bool(self.const_as_i64(args[0])? > self.const_as_i64(args[1])?))
            }
            Op::SGreaterThanEqual if args.len() >= 2 => {
                Some(SpirvConst::Bool(self.const_as_i64(args[0])? >= self.const_as_i64(args[1])?))
            }
            Op::Select if args.len() >= 3 => {
                let cond = self.const_as_u64(args[0])? != 0;
                let chosen = if cond { args[1] } else { args[2] };
                self.consts.get(&chosen).cloned()
            }
            Op::FAdd if args.len() >= 2 => {
                Some(make_float(self.const_as_f64(args[0])? + self.const_as_f64(args[1])?))
            }
            Op::FSub if args.len() >= 2 => {
                Some(make_float(self.const_as_f64(args[0])? - self.const_as_f64(args[1])?))
            }
            Op::FMul if args.len() >= 2 => {
                Some(make_float(self.const_as_f64(args[0])? * self.const_as_f64(args[1])?))
            }
            Op::FDiv if args.len() >= 2 => {
                Some(make_float(self.const_as_f64(args[0])? / self.const_as_f64(args[1])?))
            }
            Op::FRem if args.len() >= 2 => {
                Some(make_float(self.const_as_f64(args[0])? % self.const_as_f64(args[1])?))
            }
            Op::FMod if args.len() >= 2 => {
                let a = self.const_as_f64(args[0])?;
                let b = self.const_as_f64(args[1])?;
                Some(make_float(a - b * (a / b).floor()))
            }
            _ => None,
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

        let check_id = |id: u32| -> Result<(), SpirvValidationError> {
            if id == 0 || id == u32::MAX {
                return Err(SpirvValidationError::InvalidId(id));
            }
            Ok(())
        };

        if self.header.bound == u32::MAX {
            return Err(SpirvValidationError::InvalidId(u32::MAX));
        }

        // 1. Validate IDs & vector/matrix component bounds (prevents tex_scratch_slot stack overflow).
        // Per Vulkan SPIR-V §2.16.1, OpTypeVector component count and OpTypeMatrix column count
        // must be 2, 3, or 4.
        const MAX_VEC_COUNT: u32 = 4;
        for (&tid, ty) in &self.types {
            check_id(tid)?;
            match ty {
                SpirvType::Vector { count, .. } => {
                    if *count < 2 || *count > MAX_VEC_COUNT {
                        return Err(SpirvValidationError::InvalidVectorCount {
                            ty_id: tid,
                            count: *count,
                        });
                    }
                }
                SpirvType::Matrix { col_count, .. } => {
                    if *col_count < 2 || *col_count > MAX_VEC_COUNT {
                        return Err(SpirvValidationError::InvalidMatrixCount {
                            ty_id: tid,
                            count: *col_count,
                        });
                    }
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
            if let Some(ty) = types.get(&tid) {
                match ty {
                    SpirvType::Vector { elem_ty, .. }
                    | SpirvType::Array { elem_ty, .. }
                    | SpirvType::RuntimeArray { elem_ty, .. } => {
                        let ch = dfs_type(types, *elem_ty, depth + 1, state)?;
                        max_h = max_h.max(ch.saturating_add(1));
                    }
                    SpirvType::Matrix { col_ty, .. } => {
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
                        let ch = dfs_type(types, *image_ty, depth + 1, state)?;
                        max_h = max_h.max(ch.saturating_add(1));
                    }
                    SpirvType::Image { sampled_ty, .. } => {
                        let ch = dfs_type(types, *sampled_ty, depth + 1, state)?;
                        max_h = max_h.max(ch.saturating_add(1));
                    }
                    // Pointer types may legally form self-referential physical storage structs
                    // (e.g. linked lists via BDA), so do not recurse across Pointer edges.
                    _ => {}
                }
            }
            if depth.saturating_add(max_h) > MAX_TYPE_DEPTH {
                return Err(SpirvValidationError::TypeNestingTooDeep(tid));
            }
            state.insert(tid, DfsState::Done(max_h));
            Ok(max_h)
        }
        for &tid in self.types.keys() {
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
        let mut total_lds: u64 = 0;
        let mut total_lds_scalars: u64 = 0;
        let mut total_private: u64 = 0;
        let mut total_private_scalars: u64 = 0;
        for c in self.consts.values() {
            if let SpirvConst::Null { ty_id } | SpirvConst::Undef { ty_id } = c {
                let mut trunc = TypeTrunc::default();
                let sc = self.type_scalar_count_memo(*ty_id, 0, &mut scalar_memo, &mut trunc);
                if trunc.any() || sc > MAX_LOCAL_SCALARS {
                    return Err(SpirvValidationError::LocalMemoryTooLarge(sc));
                }
            }
        }
        for (&gid, gv) in &self.global_vars {
            check_id(gid)?;
            let pointee = match self.types.get(&gv.ptr_ty) {
                Some(SpirvType::Pointer { pointee_ty, .. }) => *pointee_ty,
                _ => continue,
            };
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
                    total_lds = total_lds.saturating_add(sz);
                    if trunc.any() || total_lds > MAX_LDS_BYTES {
                        return Err(SpirvValidationError::WorkgroupMemoryTooLarge(total_lds));
                    }
                    let mut sc_trunc = TypeTrunc::default();
                    let sc = self.type_scalar_count_memo(pointee, 0, &mut scalar_memo, &mut sc_trunc);
                    total_lds_scalars = total_lds_scalars.saturating_add(sc);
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
                StorageClass::StorageBuffer | StorageClass::Uniform | StorageClass::PushConstant => {
                    let mut sc_trunc = TypeTrunc::default();
                    let sc =
                        self.type_scalar_count_memo(pointee, 0, &mut scalar_memo, &mut sc_trunc);
                    if sc_trunc.any() || sc > MAX_BUFFER_SCALARS {
                        return Err(SpirvValidationError::LocalMemoryTooLarge(sc));
                    }
                }
                _ => {}
            }
        }

        // 5. Function local variable budgets & CFG structural validity.
        for (&fid, func) in &self.functions {
            check_id(fid)?;
            for &(_, pid) in &func.params {
                check_id(pid)?;
            }
            let mut total_fn_local: u64 = 0;
            let mut total_fn_scalars: u64 = 0;
            for lv in &func.local_vars {
                check_id(lv.id)?;
                if let Some(SpirvType::Pointer { pointee_ty, .. }) = self.types.get(&lv.ptr_ty) {
                    let mut trunc = TypeTrunc::default();
                    let sz = self.type_byte_size_memo(
                        *pointee_ty,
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
                    let sc = self.type_scalar_count_memo(
                        *pointee_ty,
                        0,
                        &mut scalar_memo,
                        &mut sc_trunc,
                    );
                    total_fn_scalars = total_fn_scalars.saturating_add(sc);
                    if sc_trunc.any() || total_fn_scalars > MAX_LOCAL_SCALARS {
                        return Err(SpirvValidationError::LocalMemoryTooLarge(total_fn_scalars));
                    }
                }
            }

            let mut block_labels: std::collections::HashSet<u32> =
                std::collections::HashSet::with_capacity(func.blocks.len());
            for blk in &func.blocks {
                check_id(blk.label_id)?;
                if !block_labels.insert(blk.label_id) {
                    return Err(SpirvValidationError::DuplicateBlockLabel(blk.label_id));
                }
                for inst in &blk.instructions {
                    if let Some(rid) = inst.result_id {
                        check_id(rid)?;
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
                        true_block,
                        false_block,
                        ..
                    } => {
                        require_block(*true_block)?;
                        require_block(*false_block)?;
                    }
                    BlockTerminator::Switch {
                        default_block,
                        targets,
                        ..
                    } => {
                        require_block(*default_block)?;
                        for &(_, target) in targets {
                            require_block(target)?;
                        }
                    }
                    BlockTerminator::Return
                    | BlockTerminator::ReturnValue(_)
                    | BlockTerminator::Kill
                    | BlockTerminator::Unreachable => {}
                }
                for inst in &blk.instructions {
                    if inst.op == Op::Phi {
                        let pairs = inst.operands.get(2..).unwrap_or(&[]);
                        if pairs.len() % 2 != 0 {
                            return Err(SpirvValidationError::MalformedPhi(blk.label_id));
                        }
                        for pair in pairs.chunks_exact(2) {
                            require_block(pair[1])?;
                        }
                    }
                }
            }
        }

        Ok(())
    }
}

/// Errors reported by [`SpirvModule::validate_for_jit`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpirvValidationError {
    InvalidId(u32),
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
    fn rejects_invalid_vector_component_count() {
        let mut w = base_header(10);
        w.extend(mk_inst(Op::TypeFloat, &[1, 32]));
        w.extend(mk_inst(Op::TypeVector, &[2, 1, 100])); // overflow > 4
        let m = SpirvModule::from_words(&w).expect("parse");
        assert_eq!(
            m.validate_for_jit(),
            Err(SpirvValidationError::InvalidVectorCount { ty_id: 2, count: 100 })
        );
    }

    #[test]
    fn rejects_cyclic_struct_type() {
        let mut w = base_header(10);
        w.extend(mk_inst(Op::TypeStruct, &[1, 1])); // %1 = struct { %1 }
        let m = SpirvModule::from_words(&w).expect("parse");
        assert_eq!(m.validate_for_jit(), Err(SpirvValidationError::CyclicType(1)));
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
        assert!(matches!(res, Err(SpirvDecodeError::TooFewOperands { op: Op::FAdd, .. })));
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
            Err(SpirvValidationError::InvalidMatrixCount { ty_id: 3, count: 16 })
        );

        let w_max_bound = base_header(u32::MAX);
        let m2 = SpirvModule::from_words(&w_max_bound).expect("parse");
        assert_eq!(m2.validate_for_jit(), Err(SpirvValidationError::InvalidId(u32::MAX)));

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
        assert_eq!(m3.validate_for_jit(), Err(SpirvValidationError::InvalidId(u32::MAX)));
    }

    #[test]
    fn rejects_oversized_flattened_local_scalar_count() {
        // S7 regression: u8[1_000_000] fits under 4 MiB byte cap but exceeds scalar var cap.
        let mut w = base_header(20);
        w.extend(mk_inst(Op::TypeInt, &[1, 8, 0]));
        w.extend(mk_inst(Op::TypeInt, &[2, 32, 0]));
        w.extend(mk_inst(Op::Constant, &[2, 3, 1_000_000]));
        w.extend(mk_inst(Op::TypeArray, &[4, 1, 3]));
        w.extend(mk_inst(Op::TypePointer, &[5, StorageClass::Private as u32, 4]));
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
}
