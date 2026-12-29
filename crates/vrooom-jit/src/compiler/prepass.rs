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

//! SPIR-V pre-passes: stage I/O slot mapping, constant folding, CFG simplification,
//! helper inlining, small loop unrolling, wave-tex batching, and fragment shader static analysis.
//!
//! ## Sections
//! - Stage I/O Slot Layout: `stage_io_*`, `collect_fs_input_slots`, `uses_pixel_xy`.
//! - Operand & Opcode Classification: `is_image_sample_op`, `is_pure_wave_tex_op`, `spirv_inst_*`, `spirv_terminator_targets`.
//! - Constant Folding & CFG Simplification: `try_fold_spirv_const`, `coalesce_straight_line_blocks`, `simplify_const_cfg`.
//! - Helper Inlining & Small Const Loop Unrolling: `callee_can_inline_ir`, `inline_single_exit_helpers`, `unroll_small_const_loops`.
//! - Wave-Tex Batch Planning & FS Static Analysis: `plan_wave_tex_batches`, `analyze_fragment_shader`.

use super::*;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum CompileStage {
    Compute,
    Vertex,
    Geometry,
    Fragment,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum FsVariant {
    General,
    FullAffineNoDepth,
    FastPerspNoDepth,
}

#[derive(Copy, Clone, Debug)]
pub(super) enum HoistedVarying {
    Flat(Value),
}

#[derive(Clone, Debug, Default)]
pub(super) struct FsStaticInfo {
    pub(super) needs_live_mask: bool,
    pub(super) reads_helper_invocation: bool,
    pub(super) has_mem_writes: bool,
    pub(super) uses_frag_coord: bool,
    pub(super) uses_point_coord: bool,
    pub(super) uses_front_facing: bool,
    pub(super) uses_prim_id: bool,
    pub(super) uses_layer: bool,
    pub(super) uses_viewport_index: bool,
    pub(super) uses_subpass_data: bool,
    pub(super) writes_frag_depth: bool,
    pub(super) uses_sample_id: bool,
    pub(super) sample_id_only_for_subpass_load: bool,
    pub(super) uses_sample_pos: bool,
    pub(super) uses_sample_mask_in: bool,
    pub(super) writes_sample_mask: bool,
    pub(super) writes_stencil_ref: bool,
    pub(super) uses_sample_interp: bool,
    pub(super) uses_centroid_interp: bool,
    pub(super) uses_interp_at: bool,
    pub(super) uses_subgroup_ops: bool,
    pub(super) uses_smooth_varyings: bool,
    pub(super) uses_nopersp_varyings: bool,
    pub(super) uses_dynamic_fs_input: bool,
    pub(super) has_oob_input_slot: bool,
    /// Deduplicated `(scalar_slot, flat, no_perspective)` for actually-referenced `StorageClass::Input` globals.
    pub(super) pulled_input_slots: Vec<(usize, bool, bool)>,
    pub(super) can_compile_fast_variant: bool,
}

#[inline]
pub(super) fn is_first_class_ptr_sc(sc: StorageClass) -> bool {
    matches!(
        sc,
        StorageClass::PhysicalStorageBuffer
            | StorageClass::StorageBuffer
            | StorageClass::Workgroup
            | StorageClass::Uniform
    )
}

pub(super) fn spv_clif_scalar_vec_ty(spv: &SpirvModule, ty_id: u32) -> types::Type {
    match spv.types.get(&ty_id) {
        Some(SpirvType::Float { .. }) => types::F32X4,
        Some(SpirvType::Int { width: 64, .. }) => types::I64,
        Some(SpirvType::Pointer { storage_class, .. }) if is_first_class_ptr_sc(*storage_class) => {
            types::I64
        }
        _ => types::I32X4,
    }
}

/// Number of Vulkan `Location` slots (each 4 scalars = 16 bytes) consumed by an interface type
/// per Vulkan Spec §15.1.4 ("Location Assignment").
pub(super) fn stage_io_type_locations(spv: &SpirvModule, ty_id: u32) -> usize {
    match spv.types.get(&ty_id) {
        Some(SpirvType::Matrix { col_ty, col_count }) => {
            stage_io_type_locations(spv, *col_ty) * (*col_count as usize)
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
            stage_io_type_locations(spv, *elem_ty) * len
        }
        Some(SpirvType::Struct { member_tys, .. }) => {
            let mut total = 0usize;
            for (m, &mty) in member_tys.iter().enumerate() {
                if spv.member_builtins.contains_key(&(ty_id, m as u32)) {
                    continue;
                }
                total += stage_io_type_locations(spv, mty);
            }
            total
        }
        Some(SpirvType::Vector { elem_ty, count }) => {
            let is_64 = matches!(
                spv.types.get(elem_ty),
                Some(SpirvType::Float { width: 64 } | SpirvType::Int { width: 64, .. })
            );
            if is_64 && *count >= 3 {
                2
            } else {
                1
            }
        }
        Some(SpirvType::Void) | None => 0,
        _ => 1,
    }
}

/// Scalar varying slot (`location * 4 + component`) for member `member_idx` of `struct_ty`
/// given the enclosing variable's `base_slot`.
pub(super) fn stage_io_member_slot(
    spv: &SpirvModule,
    struct_ty: u32,
    member_idx: usize,
    base_slot: usize,
) -> usize {
    if let Some(&mloc) = spv.member_locations.get(&(struct_ty, member_idx as u32)) {
        let mcomp = spv
            .member_components
            .get(&(struct_ty, member_idx as u32))
            .copied()
            .unwrap_or(0);
        return (mloc as usize) * 4 + (mcomp as usize);
    }
    let Some(SpirvType::Struct { member_tys, .. }) = spv.types.get(&struct_ty) else {
        return base_slot;
    };
    let mut cur_loc = base_slot / 4;
    let mut cur_comp = base_slot % 4;
    for (k, &mty) in member_tys.iter().enumerate() {
        if spv.member_builtins.contains_key(&(struct_ty, k as u32)) {
            continue;
        }
        if let Some(&mloc) = spv.member_locations.get(&(struct_ty, k as u32)) {
            let mcomp = spv
                .member_components
                .get(&(struct_ty, k as u32))
                .copied()
                .unwrap_or(0);
            if k == member_idx {
                return (mloc as usize) * 4 + (mcomp as usize);
            }
            cur_loc = (mloc as usize) + stage_io_type_locations(spv, mty);
            cur_comp = 0;
        } else {
            if k == member_idx {
                return cur_loc * 4 + cur_comp;
            }
            cur_loc += stage_io_type_locations(spv, mty);
            cur_comp = 0;
        }
    }
    cur_loc * 4 + cur_comp
}

/// Collects every flattened scalar varying `(scalar_slot, clif_vec_ty)` for an interface type
/// starting at `base_slot`, matching `WaveLowerer::type_component_types` order 1-to-1.
pub(super) fn collect_stage_io_leaf_slots(
    spv: &SpirvModule,
    ty_id: u32,
    base_slot: usize,
    out: &mut Vec<(usize, types::Type)>,
) {
    match spv.types.get(&ty_id) {
        Some(SpirvType::Vector { elem_ty, count }) => {
            let vty = spv_clif_scalar_vec_ty(spv, *elem_ty);
            for i in 0..(*count as usize) {
                out.push((base_slot + i, vty));
            }
        }
        Some(SpirvType::Matrix { col_ty, col_count }) => {
            let col_locs = stage_io_type_locations(spv, *col_ty).max(1);
            for c in 0..(*col_count as usize) {
                collect_stage_io_leaf_slots(spv, *col_ty, base_slot + c * col_locs * 4, out);
            }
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
            for i in 0..len {
                collect_stage_io_leaf_slots(spv, *elem_ty, base_slot + i * elem_locs * 4, out);
            }
        }
        Some(SpirvType::Struct { member_tys, .. }) => {
            for (m, &mty) in member_tys.iter().enumerate() {
                if spv.member_builtins.contains_key(&(ty_id, m as u32)) {
                    continue;
                }
                let mslot = stage_io_member_slot(spv, ty_id, m, base_slot);
                collect_stage_io_leaf_slots(spv, mty, mslot, out);
            }
        }
        Some(SpirvType::Void) | None => {}
        _ => {
            out.push((base_slot, spv_clif_scalar_vec_ty(spv, ty_id)));
        }
    }
}

pub(super) fn stage_io_max_scalar_slot(spv: &SpirvModule, ty_id: u32, base_slot: usize) -> usize {
    let mut leaves = Vec::new();
    collect_stage_io_leaf_slots(spv, ty_id, base_slot, &mut leaves);
    leaves
        .iter()
        .map(|&(s, _)| s + 1)
        .max()
        .unwrap_or(0)
        .min(MAX_VARYING_SCALARS)
}

pub(super) fn collect_fs_input_slots(
    spv: &SpirvModule,
    ty_id: u32,
    base_slot: usize,
    flat: bool,
    no_persp: bool,
    info: &mut FsStaticInfo,
    slot_map: &mut HashMap<usize, (bool, bool)>,
) {
    if let Some(SpirvType::Struct { member_tys, .. }) = spv.types.get(&ty_id) {
        for (m, &mty) in member_tys.iter().enumerate() {
            if let Some(&bi) = spv.member_builtins.get(&(ty_id, m as u32)) {
                match bi {
                    BuiltIn::FragCoord => info.uses_frag_coord = true,
                    BuiltIn::PointCoord => info.uses_point_coord = true,
                    BuiltIn::FrontFacing => info.uses_front_facing = true,
                    BuiltIn::PrimitiveId => info.uses_prim_id = true,
                    BuiltIn::Layer => info.uses_layer = true,
                    BuiltIn::ViewportIndex => info.uses_viewport_index = true,
                    BuiltIn::HelperInvocation => {
                        info.needs_live_mask = true;
                        info.reads_helper_invocation = true;
                    }
                    BuiltIn::SampleId => info.uses_sample_id = true,
                    BuiltIn::SamplePosition => info.uses_sample_pos = true,
                    BuiltIn::SampleMask => info.uses_sample_mask_in = true,
                    BuiltIn::ClipDistance | BuiltIn::CullDistance => {
                        let base = if bi == BuiltIn::ClipDistance {
                            CLIP_DIST_VARYING_BASE
                        } else {
                            CULL_DIST_VARYING_BASE
                        };
                        let arr_len = match spv.types.get(&mty) {
                            Some(SpirvType::Array { len_const_id, .. }) => {
                                match spv.consts.get(len_const_id) {
                                    Some(SpirvConst::Scalar { bits, .. }) => {
                                        (*bits as u32).clamp(1, 8) as usize
                                    }
                                    _ => 8,
                                }
                            }
                            _ => 1,
                        };
                        info.uses_smooth_varyings = true;
                        for c in 0..arr_len {
                            slot_map.entry(base + c).or_insert((false, false));
                        }
                    }
                    _ => {}
                }
                continue;
            }
            let mslot = stage_io_member_slot(spv, ty_id, m, base_slot);
            let m_flat = flat || spv.member_flat.contains(&(ty_id, m as u32));
            let m_nopersp = no_persp || spv.member_no_perspective.contains(&(ty_id, m as u32));
            if spv.member_centroid.contains(&(ty_id, m as u32)) {
                info.uses_centroid_interp = true;
            }
            if spv.member_sample.contains(&(ty_id, m as u32)) {
                info.uses_sample_interp = true;
            }
            collect_fs_input_slots(spv, mty, mslot, m_flat, m_nopersp, info, slot_map);
        }
        return;
    }
    let mut leaves = Vec::new();
    collect_stage_io_leaf_slots(spv, ty_id, base_slot, &mut leaves);
    if !leaves.is_empty() && !flat {
        if no_persp {
            info.uses_nopersp_varyings = true;
        } else {
            info.uses_smooth_varyings = true;
        }
    }
    for (slot, _) in leaves {
        if slot < MAX_VARYING_SCALARS {
            slot_map.entry(slot).or_insert((flat, no_persp));
        } else {
            info.has_oob_input_slot = true;
        }
    }
}

impl FsStaticInfo {
    pub(super) fn uses_pixel_xy(&self) -> bool {
        self.uses_frag_coord || self.uses_point_coord || self.uses_subpass_data
    }
}

pub(super) const MAX_WAVE_TEX_BATCH_SAMPLES: usize = 25;

#[derive(Clone, Debug)]
pub(super) struct WaveTexSamplePlan {
    pub(super) inst_idx: usize,
    pub(super) result_id: u32,
    pub(super) level: usize,
    pub(super) img_set: u8,
    pub(super) img_binding: u32,
    pub(super) samp_set: u8,
    pub(super) samp_binding: u32,
    pub(super) samp_is_combined: bool,
    pub(super) site_desc: SampleSiteDesc,
    pub(super) flags: u32,
    pub(super) uniform_lod_offset: Option<f32>,
    pub(super) is_dref: bool,
    pub(super) is_proj: bool,
    pub(super) is_explicit: bool,
}

#[derive(Clone, Debug, Default)]
pub(super) struct WaveTexPlan {
    pub(super) samples: Vec<WaveTexSamplePlan>,
    pub(super) levels_insts: Vec<Vec<usize>>,
    pub(super) levels_samples: Vec<Vec<usize>>,
    pub(super) load_alias: HashMap<usize, u32>,
    pub(super) skip_in_entry_block: HashSet<usize>,
    /// True if any non-skipped main-loop instruction reads a perspective-correct FS input.
    pub(super) main_needs_persp: bool,
    /// True if any non-skipped main-loop instruction needs linear barycentrics (`nopersp`,
    /// `centroid` slow path, `InterpolateAt*`, or dynamic FS input).
    pub(super) main_needs_linear_bary: bool,
    /// True if main-loop input analysis was conservative (calls / InterpolateAt*).
    pub(super) main_conservative: bool,
    /// Sorted smooth (non-flat, non-nopersp) scalar slots needed by the non-skipped main loop.
    pub(super) main_smooth_slots: Vec<usize>,
}

#[derive(Copy, Clone, Debug)]
pub(super) struct WaveTexSlotInfo {
    pub(super) slot: StackSlot,
    pub(super) is_dref: bool,
}

pub(super) fn is_image_sample_op(op: Op) -> Option<(bool, bool, bool)> {
    match op {
        Op::ImageSampleImplicitLod => Some((false, false, false)),
        Op::ImageSampleExplicitLod => Some((true, false, false)),
        Op::ImageSampleDrefImplicitLod => Some((false, true, false)),
        Op::ImageSampleDrefExplicitLod => Some((true, true, false)),
        Op::ImageSampleProjImplicitLod => Some((false, false, true)),
        Op::ImageSampleProjExplicitLod => Some((true, false, true)),
        Op::ImageSampleProjDrefImplicitLod => Some((false, true, true)),
        Op::ImageSampleProjDrefExplicitLod => Some((true, true, true)),
        _ => None,
    }
}

pub(super) fn is_pure_wave_tex_op(spv: &SpirvModule, inst: &SpirvInst) -> bool {
    match inst.op {
        Op::AccessChain
        | Op::InBoundsAccessChain
        | Op::SampledImage
        | Op::Image
        | Op::CompositeConstruct
        | Op::CompositeExtract
        | Op::CompositeInsert
        | Op::VectorShuffle
        | Op::VectorTimesScalar
        | Op::MatrixTimesVector
        | Op::VectorTimesMatrix
        | Op::MatrixTimesScalar
        | Op::Transpose
        | Op::Dot
        | Op::CopyObject
        | Op::ExpectKHR
        | Op::SDot
        | Op::UDot
        | Op::SUDot
        | Op::PtrEqual
        | Op::PtrNotEqual
        | Op::PtrDiff
        | Op::FAdd
        | Op::FSub
        | Op::FMul
        | Op::FDiv
        | Op::FRem
        | Op::FMod
        | Op::FNegate
        | Op::IAdd
        | Op::ISub
        | Op::IMul
        | Op::SDiv
        | Op::UDiv
        | Op::SRem
        | Op::UMod
        | Op::SNegate
        | Op::ConvertFToS
        | Op::ConvertFToU
        | Op::ConvertSToF
        | Op::ConvertUToF
        | Op::Bitcast
        | Op::FConvert
        | Op::Select
        | Op::FOrdEqual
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
        | Op::FUnordGreaterThanEqual
        | Op::IEqual
        | Op::INotEqual
        | Op::SLessThan
        | Op::SLessThanEqual
        | Op::SGreaterThan
        | Op::SGreaterThanEqual
        | Op::ULessThan
        | Op::ULessThanEqual
        | Op::UGreaterThan
        | Op::UGreaterThanEqual
        | Op::LogicalAnd
        | Op::LogicalOr
        | Op::LogicalNot
        | Op::LogicalEqual
        | Op::LogicalNotEqual
        | Op::ShiftLeftLogical
        | Op::ShiftRightLogical
        | Op::ShiftRightArithmetic
        | Op::BitwiseAnd
        | Op::BitwiseOr
        | Op::BitwiseXor
        | Op::Not
        | Op::DPdx
        | Op::DPdy
        | Op::Fwidth
        | Op::DPdxFine
        | Op::DPdyFine
        | Op::DPdxCoarse
        | Op::DPdyCoarse => true,
        Op::ExtInst => {
            if inst.operands.len() < 4 || Some(inst.operands[2]) != spv.glsl_std_450_id {
                return false;
            }
            !matches!(
                GlslStd450Op::from_u32(inst.operands[3]),
                Some(
                    GlslStd450Op::Modf
                        | GlslStd450Op::Frexp
                        | GlslStd450Op::InterpolateAtCentroid
                        | GlslStd450Op::InterpolateAtSample
                        | GlslStd450Op::InterpolateAtOffset
                ) | None
            )
        }
        _ => false,
    }
}

pub(super) fn spirv_inst_input_ids(inst: &SpirvInst, out: &mut Vec<u32>) {
    out.clear();
    let ops = &inst.operands;
    let start = if inst.result_type.is_some() {
        2
    } else if inst.result_id.is_some() {
        1
    } else {
        0
    };
    if let Some((_, is_dref, _)) = is_image_sample_op(inst.op) {
        if ops.len() > 2 {
            out.push(ops[2]);
        }
        if ops.len() > 3 {
            out.push(ops[3]);
        }
        if is_dref && ops.len() > 4 {
            out.push(ops[4]);
        }
        let mask_idx = if is_dref { 5 } else { 4 };
        if ops.len() > mask_idx {
            let mask = ops[mask_idx];
            let mut c = mask_idx + 1;
            for bit in [
                0x0001u32, 0x0002, 0x0004, 0x0008, 0x0010, 0x0020, 0x0040, 0x0080,
            ] {
                if (mask & bit) != 0 {
                    let cnt = if bit == 0x0004 { 2 } else { 1 };
                    for _ in 0..cnt {
                        if c < ops.len() {
                            out.push(ops[c]);
                            c += 1;
                        }
                    }
                }
            }
        }
        return;
    }
    match inst.op {
        Op::ExtInst => {
            if ops.len() > 4 {
                out.extend_from_slice(&ops[4..]);
            }
        }
        Op::VectorShuffle => {
            if ops.len() > 3 {
                out.push(ops[2]);
                out.push(ops[3]);
            }
        }
        Op::CompositeExtract => {
            if ops.len() > 2 {
                out.push(ops[2]);
            }
        }
        Op::CompositeInsert => {
            if ops.len() > 3 {
                out.push(ops[2]);
                out.push(ops[3]);
            }
        }
        Op::Load => {
            if ops.len() > 2 {
                out.push(ops[2]);
            }
        }
        // Only the leading operands are ids: memory operand masks and alignments are literals.
        Op::Store | Op::CopyMemory => out.extend(ops.iter().take(2)),
        Op::CopyMemorySized => out.extend(ops.iter().take(3)),
        Op::ArrayLength => out.extend(ops.get(2)),
        Op::FunctionCall => {
            if ops.len() > 3 {
                out.extend_from_slice(&ops[3..]);
            }
        }
        Op::SDot | Op::UDot | Op::SUDot => {
            if ops.len() > 3 {
                out.push(ops[2]);
                out.push(ops[3]);
            }
        }
        Op::SDotAccSat | Op::UDotAccSat | Op::SUDotAccSat => {
            if ops.len() > 4 {
                out.push(ops[2]);
                out.push(ops[3]);
                out.push(ops[4]);
            }
        }
        _ => {
            if ops.len() > start {
                out.extend_from_slice(&ops[start..]);
            }
        }
    }
}

pub(super) fn spirv_image_mask_operand_indices(
    ops: &[u32],
    mask_idx: usize,
    out: &mut Vec<usize>,
) -> bool {
    if ops.len() <= mask_idx {
        return true;
    }
    let mask = ops[mask_idx];
    // Reject unfamiliar extended image-operand mask bits conservatively.
    if (mask & !0x00FF) != 0 {
        return false;
    }
    let mut c = mask_idx + 1;
    for bit in [
        0x0001u32, 0x0002, 0x0004, 0x0008, 0x0010, 0x0020, 0x0040, 0x0080,
    ] {
        if (mask & bit) != 0 {
            let cnt = if bit == 0x0004 { 2 } else { 1 };
            for _ in 0..cnt {
                if c >= ops.len() {
                    return false;
                }
                out.push(c);
                c += 1;
            }
        }
    }
    c == ops.len()
}

pub(super) fn spirv_inst_id_operand_indices(inst: &SpirvInst, out: &mut Vec<usize>) -> bool {
    out.clear();
    let ops = &inst.operands;
    let start = if inst.result_type.is_some() {
        2
    } else if inst.result_id.is_some() {
        1
    } else {
        0
    };
    if let Some((_, is_dref, _)) = is_image_sample_op(inst.op) {
        if ops.len() < 4 || (is_dref && ops.len() < 5) {
            return false;
        }
        out.push(2);
        out.push(3);
        if is_dref {
            out.push(4);
        }
        return spirv_image_mask_operand_indices(ops, if is_dref { 5 } else { 4 }, out);
    }
    match inst.op {
        Op::Phi
        | Op::Label
        | Op::ControlBarrier
        | Op::MemoryBarrier
        | Op::LifetimeStart
        | Op::LifetimeStop => return false,
        Op::CopyMemorySized => {
            if ops.len() < 3 {
                return false;
            }
            out.extend(0..3);
        }
        Op::ImageFetch | Op::ImageRead | Op::ImageSparseFetch | Op::ImageSparseRead => {
            if ops.len() < 4 {
                return false;
            }
            out.push(2);
            out.push(3);
            return spirv_image_mask_operand_indices(ops, 4, out);
        }
        Op::ImageGather
        | Op::ImageDrefGather
        | Op::ImageSparseGather
        | Op::ImageSparseDrefGather => {
            if ops.len() < 5 {
                return false;
            }
            out.push(2);
            out.push(3);
            out.push(4);
            return spirv_image_mask_operand_indices(ops, 5, out);
        }
        Op::ImageWrite => {
            if ops.len() < 3 {
                return false;
            }
            out.push(0);
            out.push(1);
            out.push(2);
            return spirv_image_mask_operand_indices(ops, 3, out);
        }
        Op::ImageQueryLod => {
            if ops.len() < 4 {
                return false;
            }
            out.push(2);
            out.push(3);
        }
        Op::ExtInst => {
            if ops.len() < 4 {
                return false;
            }
            out.extend(4..ops.len());
        }
        Op::VectorShuffle => {
            if ops.len() < 4 {
                return false;
            }
            out.push(2);
            out.push(3);
        }
        Op::CompositeExtract => {
            if ops.len() < 3 {
                return false;
            }
            out.push(2);
        }
        Op::CompositeInsert => {
            if ops.len() < 4 {
                return false;
            }
            out.push(2);
            out.push(3);
        }
        Op::Load => {
            if ops.len() < 3 {
                return false;
            }
            out.push(2);
        }
        Op::Store | Op::CopyMemory => {
            if ops.len() < 2 {
                return false;
            }
            out.push(0);
            out.push(1);
        }
        // The member index is a literal, not an id to renumber.
        Op::ArrayLength => {
            if ops.len() < 4 {
                return false;
            }
            out.push(2);
        }
        Op::FunctionCall => {
            if ops.len() < 3 {
                return false;
            }
            out.extend(3..ops.len());
        }
        Op::SDot | Op::UDot | Op::SUDot => {
            if ops.len() < 4 {
                return false;
            }
            out.push(2);
            out.push(3);
        }
        Op::SDotAccSat | Op::UDotAccSat | Op::SUDotAccSat => {
            if ops.len() < 5 {
                return false;
            }
            out.push(2);
            out.push(3);
            out.push(4);
        }
        _ => {
            let name = inst.op.info().name;
            if name.starts_with("OpGroup") || name.starts_with("OpSubgroup") {
                return false;
            }
            if ops.len() > start {
                out.extend(start..ops.len());
            }
        }
    }
    true
}

pub(super) fn spirv_terminator_targets(term: &BlockTerminator, out: &mut Vec<u32>) {
    out.clear();
    match term {
        BlockTerminator::Branch(t) => out.push(*t),
        BlockTerminator::BranchConditional {
            true_block,
            false_block,
            ..
        } => {
            out.push(*true_block);
            out.push(*false_block);
        }
        BlockTerminator::Switch {
            default_block,
            targets,
            ..
        } => {
            out.push(*default_block);
            for &(_, t) in targets {
                out.push(t);
            }
        }
        BlockTerminator::Return
        | BlockTerminator::ReturnValue(_)
        | BlockTerminator::Kill
        | BlockTerminator::Unreachable => {}
    }
}

pub(super) fn spirv_const_u32(spv: &SpirvModule, id: u32) -> Option<(u32, u32)> {
    match spv.consts.get(&id)? {
        SpirvConst::Scalar { ty_id, bits } => match spv.types.get(ty_id) {
            Some(SpirvType::Int { width: 32, .. }) => Some((*ty_id, *bits as u32)),
            _ => None,
        },
        SpirvConst::Null { ty_id } => match spv.types.get(ty_id) {
            Some(SpirvType::Int { width: 32, .. }) => Some((*ty_id, 0)),
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn spirv_const_f32(spv: &SpirvModule, id: u32) -> Option<f32> {
    match spv.consts.get(&id)? {
        SpirvConst::Scalar { ty_id, bits } => match spv.types.get(ty_id) {
            Some(SpirvType::Float { width: 32 }) => Some(f32::from_bits(*bits as u32)),
            _ => None,
        },
        SpirvConst::Null { ty_id } => match spv.types.get(ty_id) {
            Some(SpirvType::Float { width: 32 }) => Some(0.0),
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn spirv_const_f32_vec(spv: &SpirvModule, id: u32) -> Option<(u32, Vec<f32>)> {
    match spv.consts.get(&id)? {
        SpirvConst::Composite {
            ty_id,
            constituents,
        } => {
            let Some(SpirvType::Vector { elem_ty, count }) = spv.types.get(ty_id) else {
                return None;
            };
            if !matches!(spv.types.get(elem_ty), Some(SpirvType::Float { width: 32 }))
                || constituents.len() != *count as usize
            {
                return None;
            }
            let mut vals = Vec::with_capacity(constituents.len());
            for &c in constituents {
                vals.push(spirv_const_f32(spv, c)?);
            }
            Some((*elem_ty, vals))
        }
        SpirvConst::Null { ty_id } => {
            let Some(SpirvType::Vector { elem_ty, count }) = spv.types.get(ty_id) else {
                return None;
            };
            if !matches!(spv.types.get(elem_ty), Some(SpirvType::Float { width: 32 })) {
                return None;
            }
            Some((*elem_ty, vec![0.0; *count as usize]))
        }
        _ => None,
    }
}

#[inline]
pub(super) fn alloc_spirv_id(next_id: &mut u32) -> Option<u32> {
    let id = *next_id;
    let next = id.checked_add(1)?;
    *next_id = next;
    Some(id)
}

pub(super) fn intern_scalar_const(
    spv: &mut SpirvModule,
    intern: &mut HashMap<(u32, u64), u32>,
    next_id: &mut u32,
    ty_id: u32,
    bits: u64,
) -> Option<u32> {
    if let Some(&id) = intern.get(&(ty_id, bits)) {
        return Some(id);
    }
    let id = alloc_spirv_id(next_id)?;
    spv.consts.insert(id, SpirvConst::Scalar { ty_id, bits });
    intern.insert((ty_id, bits), id);
    Some(id)
}

pub(super) fn try_fold_spirv_const(
    spv: &mut SpirvModule,
    inst: &SpirvInst,
    intern: &mut HashMap<(u32, u64), u32>,
    next_id: &mut u32,
) -> Option<u32> {
    let ty_id = inst.result_type?;
    let ops = &inst.operands;
    match inst.op {
        Op::CopyObject => {
            let src = *ops.get(2)?;
            spv.consts.contains_key(&src).then_some(src)
        }
        Op::ConvertSToF | Op::ConvertUToF => {
            if !matches!(spv.types.get(&ty_id), Some(SpirvType::Float { width: 32 })) {
                return None;
            }
            let (_, v) = spirv_const_u32(spv, *ops.get(2)?)?;
            let f = if inst.op == Op::ConvertSToF {
                v as i32 as f32
            } else {
                v as f32
            };
            intern_scalar_const(spv, intern, next_id, ty_id, f.to_bits() as u64)
        }
        Op::SNegate => {
            if !matches!(
                spv.types.get(&ty_id),
                Some(SpirvType::Int { width: 32, .. })
            ) {
                return None;
            }
            let (_, v) = spirv_const_u32(spv, *ops.get(2)?)?;
            intern_scalar_const(spv, intern, next_id, ty_id, 0u32.wrapping_sub(v) as u64)
        }
        Op::IAdd | Op::ISub | Op::IMul => {
            if !matches!(
                spv.types.get(&ty_id),
                Some(SpirvType::Int { width: 32, .. })
            ) {
                return None;
            }
            let (_, a) = spirv_const_u32(spv, *ops.get(2)?)?;
            let (_, b) = spirv_const_u32(spv, *ops.get(3)?)?;
            let r = match inst.op {
                Op::IAdd => a.wrapping_add(b),
                Op::ISub => a.wrapping_sub(b),
                _ => a.wrapping_mul(b),
            };
            intern_scalar_const(spv, intern, next_id, ty_id, r as u64)
        }
        Op::FNegate => {
            if matches!(spv.types.get(&ty_id), Some(SpirvType::Float { width: 32 })) {
                let a = spirv_const_f32(spv, *ops.get(2)?)?;
                return intern_scalar_const(spv, intern, next_id, ty_id, (-a).to_bits() as u64);
            }
            None
        }
        Op::FAdd | Op::FSub | Op::FMul => {
            if matches!(spv.types.get(&ty_id), Some(SpirvType::Float { width: 32 })) {
                let a = spirv_const_f32(spv, *ops.get(2)?)?;
                let b = spirv_const_f32(spv, *ops.get(3)?)?;
                let r = match inst.op {
                    Op::FAdd => a + b,
                    Op::FSub => a - b,
                    _ => a * b,
                };
                if !r.is_finite() {
                    return None;
                }
                return intern_scalar_const(spv, intern, next_id, ty_id, r.to_bits() as u64);
            }
            let (elem_ty, va) = spirv_const_f32_vec(spv, *ops.get(2)?)?;
            let (_, vb) = spirv_const_f32_vec(spv, *ops.get(3)?)?;
            if va.len() != vb.len() {
                return None;
            }
            let mut elems = Vec::with_capacity(va.len());
            for (a, b) in va.into_iter().zip(vb) {
                let r = match inst.op {
                    Op::FAdd => a + b,
                    Op::FSub => a - b,
                    _ => a * b,
                };
                if !r.is_finite() {
                    return None;
                }
                elems.push(intern_scalar_const(
                    spv,
                    intern,
                    next_id,
                    elem_ty,
                    r.to_bits() as u64,
                )?);
            }
            let id = alloc_spirv_id(next_id)?;
            spv.consts.insert(
                id,
                SpirvConst::Composite {
                    ty_id,
                    constituents: elems,
                },
            );
            Some(id)
        }
        Op::VectorTimesScalar => {
            let (elem_ty, va) = spirv_const_f32_vec(spv, *ops.get(2)?)?;
            let s = spirv_const_f32(spv, *ops.get(3)?)?;
            let mut elems = Vec::with_capacity(va.len());
            for a in va {
                let r = a * s;
                if !r.is_finite() {
                    return None;
                }
                elems.push(intern_scalar_const(
                    spv,
                    intern,
                    next_id,
                    elem_ty,
                    r.to_bits() as u64,
                )?);
            }
            let id = alloc_spirv_id(next_id)?;
            spv.consts.insert(
                id,
                SpirvConst::Composite {
                    ty_id,
                    constituents: elems,
                },
            );
            Some(id)
        }
        Op::CompositeConstruct => {
            if ops.len() <= 2 || !ops[2..].iter().all(|id| spv.consts.contains_key(id)) {
                return None;
            }
            let id = alloc_spirv_id(next_id)?;
            spv.consts.insert(
                id,
                SpirvConst::Composite {
                    ty_id,
                    constituents: ops[2..].to_vec(),
                },
            );
            Some(id)
        }
        _ => None,
    }
}

pub(super) fn eval_int_cmp_u32(op: Op, lhs: u32, rhs: u32) -> Option<bool> {
    Some(match op {
        Op::SLessThan => (lhs as i32) < (rhs as i32),
        Op::SLessThanEqual => (lhs as i32) <= (rhs as i32),
        Op::SGreaterThan => (lhs as i32) > (rhs as i32),
        Op::SGreaterThanEqual => (lhs as i32) >= (rhs as i32),
        Op::ULessThan => lhs < rhs,
        Op::ULessThanEqual => lhs <= rhs,
        Op::UGreaterThan => lhs > rhs,
        Op::UGreaterThanEqual => lhs >= rhs,
        Op::IEqual => lhs == rhs,
        Op::INotEqual => lhs != rhs,
        _ => return None,
    })
}

pub(super) fn flip_int_cmp(op: Op) -> Option<Op> {
    Some(match op {
        Op::SLessThan => Op::SGreaterThan,
        Op::SLessThanEqual => Op::SGreaterThanEqual,
        Op::SGreaterThan => Op::SLessThan,
        Op::SGreaterThanEqual => Op::SLessThanEqual,
        Op::ULessThan => Op::UGreaterThan,
        Op::ULessThanEqual => Op::UGreaterThanEqual,
        Op::UGreaterThan => Op::ULessThan,
        Op::UGreaterThanEqual => Op::ULessThanEqual,
        Op::IEqual => Op::IEqual,
        Op::INotEqual => Op::INotEqual,
        _ => return None,
    })
}

pub(super) fn coalesce_straight_line_blocks(func: &mut SpirvFunction) {
    let mut targets = Vec::new();
    loop {
        let entry_label = match func.blocks.first() {
            Some(b) => b.label_id,
            None => return,
        };
        let mut pred_count: HashMap<u32, usize> = HashMap::new();
        let mut merge_refs: HashSet<u32> = HashSet::new();
        let mut has_phi: HashSet<u32> = HashSet::new();
        for blk in &func.blocks {
            if blk.instructions.iter().any(|i| i.op == Op::Phi) {
                has_phi.insert(blk.label_id);
            }
            if let Some(m) = blk.merge {
                match m {
                    MergeInfo::Selection { merge_block } => {
                        merge_refs.insert(merge_block);
                    }
                    MergeInfo::Loop {
                        merge_block,
                        continue_block,
                    } => {
                        merge_refs.insert(merge_block);
                        merge_refs.insert(continue_block);
                    }
                }
            }
            spirv_terminator_targets(&blk.terminator, &mut targets);
            for &t in &targets {
                *pred_count.entry(t).or_insert(0) += 1;
            }
        }
        let mut pair = None;
        for (a_idx, a) in func.blocks.iter().enumerate() {
            if a.merge.is_some() {
                continue;
            }
            let BlockTerminator::Branch(b_lbl) = a.terminator else {
                continue;
            };
            if b_lbl == a.label_id
                || b_lbl == entry_label
                || merge_refs.contains(&b_lbl)
                || has_phi.contains(&b_lbl)
                || pred_count.get(&b_lbl).copied().unwrap_or(0) != 1
            {
                continue;
            }
            let Some(b_idx) = func.blocks.iter().position(|blk| blk.label_id == b_lbl) else {
                continue;
            };
            let a_lbl = a.label_id;
            spirv_terminator_targets(&func.blocks[b_idx].terminator, &mut targets);
            let phi_conflict = targets.iter().any(|t| {
                has_phi.contains(t)
                    && func.blocks.iter().any(|blk| {
                        blk.label_id == *t
                            && blk.instructions.iter().any(|i| {
                                i.op == Op::Phi
                                    && i.operands
                                        .iter()
                                        .skip(3)
                                        .step_by(2)
                                        .any(|&lbl| lbl == a_lbl)
                            })
                    })
            });
            if phi_conflict {
                continue;
            }
            pair = Some((a_idx, b_idx, a_lbl, b_lbl));
            break;
        }
        let Some((a_idx, b_idx, a_lbl, b_lbl)) = pair else {
            break;
        };
        let b_blk = func.blocks.remove(b_idx);
        let adj_a = if b_idx < a_idx { a_idx - 1 } else { a_idx };
        func.blocks[adj_a].instructions.extend(b_blk.instructions);
        func.blocks[adj_a].merge = b_blk.merge;
        func.blocks[adj_a].terminator = b_blk.terminator;
        for blk in &mut func.blocks {
            for inst in &mut blk.instructions {
                if inst.op == Op::Phi {
                    let mut i = 3;
                    while i < inst.operands.len() {
                        if inst.operands[i] == b_lbl {
                            inst.operands[i] = a_lbl;
                        }
                        i += 2;
                    }
                }
            }
        }
    }
}

pub(super) fn compute_next_spirv_id(spv: &SpirvModule) -> u32 {
    let mut next_id = if spv.header.bound == u32::MAX {
        1
    } else {
        spv.header.bound.max(1)
    };
    for &id in spv
        .types
        .keys()
        .chain(spv.consts.keys())
        .chain(spv.global_vars.keys())
    {
        next_id = next_id.max(id.saturating_add(1));
    }
    for f in spv.functions.values() {
        next_id = next_id.max(f.id.saturating_add(1));
        for &(_, pid) in &f.params {
            next_id = next_id.max(pid.saturating_add(1));
        }
        for v in &f.local_vars {
            next_id = next_id.max(v.id.saturating_add(1));
        }
        for blk in &f.blocks {
            next_id = next_id.max(blk.label_id.saturating_add(1));
            for inst in &blk.instructions {
                if let Some(rid) = inst.result_id {
                    next_id = next_id.max(rid.saturating_add(1));
                }
            }
        }
    }
    next_id
}

pub(super) fn intern_bool_const(
    spv: &mut SpirvModule,
    bool_ids: &mut [Option<u32>; 2],
    next_id: &mut u32,
    val: bool,
) -> Option<u32> {
    let slot = usize::from(val);
    if let Some(id) = bool_ids[slot] {
        return Some(id);
    }
    let id = alloc_spirv_id(next_id)?;
    spv.consts.insert(id, SpirvConst::Bool(val));
    bool_ids[slot] = Some(id);
    Some(id)
}

#[inline]
pub(super) fn resolve_id_remap(remap: &HashMap<u32, u32>, mut id: u32) -> u32 {
    for _ in 0..64 {
        match remap.get(&id) {
            Some(&next) if next != id => id = next,
            _ => break,
        }
    }
    id
}

pub(super) fn substitute_ids_in_func(func: &mut SpirvFunction, remap: &HashMap<u32, u32>) {
    if remap.is_empty() {
        return;
    }
    let mut id_slots = Vec::new();
    for blk in &mut func.blocks {
        for inst in &mut blk.instructions {
            if inst.op == Op::Phi {
                let mut i = 2;
                while i + 1 < inst.operands.len() {
                    let cur = inst.operands[i];
                    let mapped = resolve_id_remap(remap, cur);
                    if mapped != cur {
                        inst.operands[i] = mapped;
                    }
                    i += 2;
                }
            } else if spirv_inst_id_operand_indices(inst, &mut id_slots) {
                for &slot in &id_slots {
                    let cur = inst.operands[slot];
                    let mapped = resolve_id_remap(remap, cur);
                    if mapped != cur {
                        inst.operands[slot] = mapped;
                    }
                }
            }
        }
        match &mut blk.terminator {
            BlockTerminator::BranchConditional { cond_id, .. } => {
                *cond_id = resolve_id_remap(remap, *cond_id);
            }
            BlockTerminator::Switch { selector_id, .. } => {
                *selector_id = resolve_id_remap(remap, *selector_id);
            }
            BlockTerminator::ReturnValue(v) => {
                *v = resolve_id_remap(remap, *v);
            }
            BlockTerminator::Branch(_)
            | BlockTerminator::Return
            | BlockTerminator::Kill
            | BlockTerminator::Unreachable => {}
        }
    }
}

/// Folds compile-time & specialization-constant expressions, `OpSelect`, `OpBranchConditional`,
/// and `OpSwitch` terminators, prunes unreachable blocks (including dead `OpKill` arms), simplifies
/// single-predecessor `OpPhi` nodes, and coalesces straight-line blocks back into the entry block.
pub(super) fn simplify_const_cfg(spv: &mut SpirvModule, func_id: u32) {
    const MAX_ITERS: usize = 32;

    let mut next_id = compute_next_spirv_id(spv);
    let mut const_intern: HashMap<(u32, u64), u32> = HashMap::new();
    let mut bool_ids: [Option<u32>; 2] = [None, None];
    for (&id, c) in &spv.consts {
        match *c {
            SpirvConst::Scalar { ty_id, bits } => {
                const_intern.entry((ty_id, bits)).or_insert(id);
            }
            SpirvConst::Bool(b) => {
                bool_ids[usize::from(b)].get_or_insert(id);
            }
            _ => {}
        }
    }

    let Some(mut func) = spv.functions.remove(&func_id) else {
        return;
    };
    if func.blocks.is_empty() {
        spv.functions.insert(func_id, func);
        return;
    }

    // Collect IDs appearing in instructions whose operand-ID positions aren't enumerated by
    // `spirv_inst_id_operand_indices`; never erase definitions of those IDs.
    let mut id_slots = Vec::new();
    let mut pinned_ids: HashSet<u32> = HashSet::new();
    for blk in &func.blocks {
        for inst in &blk.instructions {
            if inst.op != Op::Phi && !spirv_inst_id_operand_indices(inst, &mut id_slots) {
                for &op in &inst.operands {
                    pinned_ids.insert(op);
                }
            }
        }
    }

    let mut targets = Vec::new();
    let mut any_changed = false;
    for _ in 0..MAX_ITERS {
        let mut changed = false;
        let mut id_remap: HashMap<u32, u32> = HashMap::new();

        // 1. Fold pure constant / boolean / select expressions inside blocks.
        for blk in &mut func.blocks {
            let mut kept = Vec::with_capacity(blk.instructions.len());
            for inst in blk.instructions.drain(..) {
                let mut folded: Option<u32> = None;
                if let (Some(ty_id), Some(rid)) = (inst.result_type, inst.result_id) {
                    if !pinned_ids.contains(&rid) {
                        let ops = &inst.operands;
                        let is_bool_ty = matches!(spv.types.get(&ty_id), Some(SpirvType::Bool));
                        folded = match inst.op {
                            Op::LogicalNot if is_bool_ty && ops.len() >= 3 => {
                                if let Some(SpirvConst::Bool(a)) = spv.consts.get(&ops[2]) {
                                    intern_bool_const(spv, &mut bool_ids, &mut next_id, !*a)
                                } else {
                                    None
                                }
                            }
                            Op::LogicalAnd if is_bool_ty && ops.len() >= 4 => {
                                let ca = match spv.consts.get(&ops[2]) {
                                    Some(SpirvConst::Bool(b)) => Some(*b),
                                    _ => None,
                                };
                                let cb = match spv.consts.get(&ops[3]) {
                                    Some(SpirvConst::Bool(b)) => Some(*b),
                                    _ => None,
                                };
                                match (ca, cb) {
                                    (Some(false), _) | (_, Some(false)) => {
                                        intern_bool_const(spv, &mut bool_ids, &mut next_id, false)
                                    }
                                    (Some(true), _) => Some(ops[3]),
                                    (_, Some(true)) => Some(ops[2]),
                                    _ => None,
                                }
                            }
                            Op::LogicalOr if is_bool_ty && ops.len() >= 4 => {
                                let ca = match spv.consts.get(&ops[2]) {
                                    Some(SpirvConst::Bool(b)) => Some(*b),
                                    _ => None,
                                };
                                let cb = match spv.consts.get(&ops[3]) {
                                    Some(SpirvConst::Bool(b)) => Some(*b),
                                    _ => None,
                                };
                                match (ca, cb) {
                                    (Some(true), _) | (_, Some(true)) => {
                                        intern_bool_const(spv, &mut bool_ids, &mut next_id, true)
                                    }
                                    (Some(false), _) => Some(ops[3]),
                                    (_, Some(false)) => Some(ops[2]),
                                    _ => None,
                                }
                            }
                            Op::LogicalEqual | Op::LogicalNotEqual
                                if is_bool_ty && ops.len() >= 4 =>
                            {
                                match (spv.consts.get(&ops[2]), spv.consts.get(&ops[3])) {
                                    (Some(SpirvConst::Bool(a)), Some(SpirvConst::Bool(b))) => {
                                        let r = if inst.op == Op::LogicalEqual {
                                            *a == *b
                                        } else {
                                            *a != *b
                                        };
                                        intern_bool_const(spv, &mut bool_ids, &mut next_id, r)
                                    }
                                    _ => None,
                                }
                            }
                            Op::Select if ops.len() >= 5 => {
                                if let Some(SpirvConst::Bool(c)) = spv.consts.get(&ops[2]) {
                                    Some(if *c { ops[3] } else { ops[4] })
                                } else {
                                    None
                                }
                            }
                            Op::IEqual
                            | Op::INotEqual
                            | Op::SLessThan
                            | Op::SLessThanEqual
                            | Op::SGreaterThan
                            | Op::SGreaterThanEqual
                            | Op::ULessThan
                            | Op::ULessThanEqual
                            | Op::UGreaterThan
                            | Op::UGreaterThanEqual
                                if is_bool_ty && ops.len() >= 4 =>
                            {
                                match (spirv_const_u32(spv, ops[2]), spirv_const_u32(spv, ops[3])) {
                                    (Some((_, a)), Some((_, b))) => eval_int_cmp_u32(inst.op, a, b)
                                        .and_then(|r| {
                                            intern_bool_const(spv, &mut bool_ids, &mut next_id, r)
                                        }),
                                    _ => None,
                                }
                            }
                            Op::BitwiseAnd | Op::BitwiseOr | Op::BitwiseXor
                                if ops.len() >= 4
                                    && matches!(
                                        spv.types.get(&ty_id),
                                        Some(SpirvType::Int { width: 32, .. })
                                    ) =>
                            {
                                match (spirv_const_u32(spv, ops[2]), spirv_const_u32(spv, ops[3])) {
                                    (Some((_, a)), Some((_, b))) => {
                                        let r = match inst.op {
                                            Op::BitwiseAnd => a & b,
                                            Op::BitwiseOr => a | b,
                                            _ => a ^ b,
                                        };
                                        intern_scalar_const(
                                            spv,
                                            &mut const_intern,
                                            &mut next_id,
                                            ty_id,
                                            r as u64,
                                        )
                                    }
                                    _ => None,
                                }
                            }
                            _ => try_fold_spirv_const(spv, &inst, &mut const_intern, &mut next_id),
                        };
                    }
                    if let Some(repl) = folded {
                        if repl != rid {
                            id_remap.insert(rid, repl);
                            changed = true;
                            continue;
                        }
                    }
                }
                kept.push(inst);
            }
            blk.instructions = kept;
        }

        if !id_remap.is_empty() {
            substitute_ids_in_func(&mut func, &id_remap);
            id_remap.clear();
        }

        // 2. Fold constant `OpBranchConditional` and `OpSwitch` terminators.
        for blk in &mut func.blocks {
            match &blk.terminator {
                BlockTerminator::BranchConditional {
                    cond_id,
                    true_block,
                    false_block,
                } => {
                    if let Some(SpirvConst::Bool(b)) = spv.consts.get(cond_id) {
                        let target = if *b { *true_block } else { *false_block };
                        blk.terminator = BlockTerminator::Branch(target);
                        match blk.merge {
                            Some(MergeInfo::Selection { .. }) => {
                                blk.merge = None;
                            }
                            Some(MergeInfo::Loop { merge_block, .. }) if target == merge_block => {
                                blk.merge = None;
                            }
                            _ => {}
                        }
                        changed = true;
                    }
                }
                BlockTerminator::Switch {
                    selector_id,
                    default_block,
                    targets: sw_targets,
                } if blk.merge.is_none() => {
                    if let Some((_, val)) = spirv_const_u32(spv, *selector_id) {
                        let target = sw_targets
                            .iter()
                            .find(|&&(lit, _)| lit == val as u64)
                            .map(|&(_, b)| b)
                            .unwrap_or(*default_block);
                        blk.terminator = BlockTerminator::Branch(target);
                        changed = true;
                    }
                }
                _ => {}
            }
        }

        // 3. Prune unreachable blocks from entry, retaining structural `MergeInfo` targets
        //    (`merge_block` / `continue_block`, e.g. `OpUnreachable` merge blocks) of live blocks.
        //    Any structural target not reachable via CFG terminators is emptied and marked
        //    `OpUnreachable` so it cannot reference pruned SSA IDs or emit dead `OpPhi` edges.
        let label_to_idx: HashMap<u32, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.label_id, i))
            .collect();
        let entry_lbl = func.blocks[0].label_id;
        let mut cfg_reachable: HashSet<u32> = HashSet::new();
        let mut work = vec![entry_lbl];
        cfg_reachable.insert(entry_lbl);
        while let Some(lbl) = work.pop() {
            if let Some(&idx) = label_to_idx.get(&lbl) {
                spirv_terminator_targets(&func.blocks[idx].terminator, &mut targets);
                for &t in &targets {
                    if cfg_reachable.insert(t) {
                        work.push(t);
                    }
                }
            }
        }
        let mut retained = cfg_reachable.clone();
        for &lbl in &cfg_reachable {
            if let Some(&idx) = label_to_idx.get(&lbl) {
                match func.blocks[idx].merge {
                    Some(MergeInfo::Selection { merge_block }) => {
                        retained.insert(merge_block);
                    }
                    Some(MergeInfo::Loop {
                        merge_block,
                        continue_block,
                    }) => {
                        retained.insert(merge_block);
                        retained.insert(continue_block);
                    }
                    None => {}
                }
            }
        }
        let before_blks = func.blocks.len();
        func.blocks.retain(|b| retained.contains(&b.label_id));
        if func.blocks.len() != before_blks {
            changed = true;
        }
        for blk in &mut func.blocks {
            if !cfg_reachable.contains(&blk.label_id) {
                if !blk.instructions.is_empty()
                    || !matches!(blk.terminator, BlockTerminator::Unreachable)
                    || blk.merge.is_some()
                {
                    blk.instructions.clear();
                    blk.merge = None;
                    blk.terminator = BlockTerminator::Unreachable;
                    changed = true;
                }
            }
        }

        // 4. Prune dead `OpPhi` incoming edges and collapse 1-edge / uniform-value `OpPhi`s.
        let mut actual_preds: HashMap<u32, HashSet<u32>> = HashMap::new();
        for blk in &func.blocks {
            spirv_terminator_targets(&blk.terminator, &mut targets);
            for &t in &targets {
                actual_preds.entry(t).or_default().insert(blk.label_id);
            }
        }
        for blk in &mut func.blocks {
            let preds = actual_preds.get(&blk.label_id);
            let mut kept = Vec::with_capacity(blk.instructions.len());
            for mut inst in blk.instructions.drain(..) {
                if inst.op == Op::Phi && inst.operands.len() >= 4 {
                    let mut new_ops = vec![inst.operands[0], inst.operands[1]];
                    let mut i = 2;
                    while i + 1 < inst.operands.len() {
                        let val_id = inst.operands[i];
                        let pred_lbl = inst.operands[i + 1];
                        if preds.is_some_and(|p| p.contains(&pred_lbl)) {
                            new_ops.push(val_id);
                            new_ops.push(pred_lbl);
                        }
                        i += 2;
                    }
                    if new_ops.len() != inst.operands.len() {
                        inst.operands = new_ops;
                        changed = true;
                    }
                    let pair_count = (inst.operands.len().saturating_sub(2)) / 2;
                    if pair_count >= 1 {
                        let first_val = inst.operands[2];
                        let all_same =
                            (0..pair_count).all(|k| inst.operands[2 + k * 2] == first_val);
                        if all_same {
                            if let Some(rid) = inst.result_id {
                                if !pinned_ids.contains(&rid) && first_val != rid {
                                    id_remap.insert(rid, first_val);
                                    changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                }
                kept.push(inst);
            }
            blk.instructions = kept;
        }

        if !id_remap.is_empty() {
            substitute_ids_in_func(&mut func, &id_remap);
        }

        let blks_before_coalesce = func.blocks.len();
        coalesce_straight_line_blocks(&mut func);
        if func.blocks.len() != blks_before_coalesce {
            changed = true;
        }

        if changed {
            any_changed = true;
        } else {
            break;
        }
    }

    if any_changed {
        spv.header.bound = spv.header.bound.max(next_id);
    }
    spv.functions.insert(func_id, func);
}

pub(super) fn func_calls_target_transitively(
    spv: &SpirvModule,
    start: u32,
    forbidden_a: u32,
    forbidden_b: u32,
) -> bool {
    let mut visited = HashSet::new();
    let mut stack = vec![start];
    while let Some(fid) = stack.pop() {
        if !visited.insert(fid) {
            continue;
        }
        let Some(f) = spv.functions.get(&fid) else {
            continue;
        };
        for blk in &f.blocks {
            for inst in &blk.instructions {
                if inst.op == Op::FunctionCall {
                    if let Some(&cid) = inst.operands.get(2) {
                        if cid == forbidden_a || cid == forbidden_b {
                            return true;
                        }
                        stack.push(cid);
                    }
                }
            }
        }
    }
    false
}

/// Checks whether a callee function is safe and structured-CFG-preserving to inline at the IR level:
/// single top-level `Return`/`ReturnValue`, no resource/UniformConstant-pointer params, no barriers,
/// and all operand ID slots statically known.
pub(super) fn callee_can_inline_ir(
    spv: &SpirvModule,
    callee: &SpirvFunction,
    entry_id: u32,
    max_insts: usize,
) -> bool {
    if callee.id == entry_id || callee.blocks.is_empty() || callee.blocks.len() > 32 {
        return false;
    }
    if func_calls_target_transitively(spv, callee.id, callee.id, entry_id) {
        return false;
    }
    for &(param_ty, _) in &callee.params {
        match spv.types.get(&param_ty) {
            Some(SpirvType::Image { .. } | SpirvType::Sampler | SpirvType::SampledImage { .. }) => {
                return false
            }
            Some(SpirvType::Pointer {
                storage_class: StorageClass::UniformConstant,
                ..
            }) => return false,
            _ => {}
        }
    }
    let mut total_insts = 0usize;
    let mut ret_label: Option<u32> = None;
    let mut id_slots = Vec::new();
    for blk in &callee.blocks {
        total_insts += blk.instructions.len();
        if total_insts > max_insts {
            return false;
        }
        for inst in &blk.instructions {
            if matches!(inst.op, Op::ControlBarrier | Op::MemoryBarrier) {
                return false;
            }
            if inst.op != Op::Phi && !spirv_inst_id_operand_indices(inst, &mut id_slots) {
                return false;
            }
        }
        if matches!(
            blk.terminator,
            BlockTerminator::Return | BlockTerminator::ReturnValue(_)
        ) {
            if ret_label.is_some() {
                return false;
            }
            ret_label = Some(blk.label_id);
        }
    }
    let Some(sole_ret) = ret_label else {
        return false;
    };
    // Verify the sole return block lies on the top-level structured spine so replacing it with
    // `Branch(after_blk)` cannot escape out of a Selection/Loop merge construct.
    let by_lbl: HashMap<u32, &SpirvBlock> = callee.blocks.iter().map(|b| (b.label_id, b)).collect();
    let mut cur = callee.blocks[0].label_id;
    let mut seen = HashSet::new();
    while seen.insert(cur) {
        if cur == sole_ret {
            return true;
        }
        let Some(&blk) = by_lbl.get(&cur) else {
            return false;
        };
        cur = match blk.merge {
            Some(MergeInfo::Selection { merge_block })
            | Some(MergeInfo::Loop { merge_block, .. }) => merge_block,
            None => match blk.terminator {
                BlockTerminator::Branch(t) => t,
                _ => return false,
            },
        };
    }
    false
}

/// Inlines small single-exit helper functions directly into `entry_id` before CFG folding,
/// loop unrolling, fragment analysis, and wave-texture batching.
pub(super) fn inline_single_exit_helpers(spv: &mut SpirvModule, entry_id: u32) {
    const MAX_INLINES: usize = 16;
    const MAX_CALLEE_INSTS: usize = 300;
    const MAX_ENTRY_INSTS: usize = 3000;

    let mut next_id = compute_next_spirv_id(spv);
    let mut id_slots = Vec::new();
    let mut any_inlined = false;

    // Precompute reachable static call counts so multi-called medium/loopy pure helpers stay
    // outlined as shared `CallConv::Tail` Cranelift functions instead of being duplicated into
    // the entry function.
    let call_counts = count_reachable_call_sites(spv, entry_id);

    for _ in 0..MAX_INLINES {
        let Some(entry) = spv.functions.get(&entry_id) else {
            return;
        };
        let entry_insts: usize = entry.blocks.iter().map(|b| b.instructions.len()).sum();
        if entry_insts >= MAX_ENTRY_INSTS {
            break;
        }
        let mut found_call: Option<(usize, usize, u32)> = None;
        'outer: for (b_idx, blk) in entry.blocks.iter().enumerate() {
            // Never split a `MergeInfo::Loop` header block: moving `OpLoopMerge` into the
            // post-call `after_blk` breaks the loop back-edge targeting `caller_lbl` (and
            // `structured_cf::emit_function_call` inlines helper calls directly inside `clif_body`).
            if matches!(blk.merge, Some(MergeInfo::Loop { .. })) {
                continue;
            }
            for (i_idx, inst) in blk.instructions.iter().enumerate() {
                if inst.op == Op::FunctionCall {
                    if let Some(&cid) = inst.operands.get(2) {
                        if let Some(callee) = spv.functions.get(&cid) {
                            let callee_insts: usize =
                                callee.blocks.iter().map(|b| b.instructions.len()).sum();
                            let multi_called = call_counts.get(&cid).copied().unwrap_or(0) >= 2;
                            if multi_called
                                && callee_should_defer_to_outliner(spv, callee, entry_id)
                            {
                                continue;
                            }
                            if entry_insts + callee_insts <= MAX_ENTRY_INSTS
                                && callee_can_inline_ir(spv, callee, entry_id, MAX_CALLEE_INSTS)
                            {
                                found_call = Some((b_idx, i_idx, cid));
                                break 'outer;
                            }
                        }
                    }
                }
            }
        }
        let Some((blk_idx, call_idx, callee_id)) = found_call else {
            break;
        };
        let callee = spv.functions.get(&callee_id).unwrap().clone();
        let mut entry = spv.functions.remove(&entry_id).unwrap();

        let call_inst = entry.blocks[blk_idx].instructions[call_idx].clone();
        let call_rid = call_inst.result_id;
        let call_args = &call_inst.operands[3..];
        if call_args.len() < callee.params.len() {
            spv.functions.insert(entry_id, entry);
            break;
        }

        // Ensure enough fresh SPIR-V IDs remain before mutating the caller.
        let needed_ids = callee
            .local_vars
            .len()
            .saturating_add(callee.blocks.len())
            .saturating_add(
                callee
                    .blocks
                    .iter()
                    .map(|b| {
                        b.instructions
                            .iter()
                            .filter(|i| i.result_id.is_some())
                            .count()
                    })
                    .sum::<usize>(),
            )
            .saturating_add(1);
        if u32::try_from(needed_ids)
            .ok()
            .and_then(|n| next_id.checked_add(n))
            .is_none()
        {
            break;
        }

        // Build fresh ID and block-label remapping tables for the cloned callee.
        let mut id_map: HashMap<u32, u32> = HashMap::new();
        let mut label_map: HashMap<u32, u32> = HashMap::new();
        for (&(_, param_id), &arg_id) in callee.params.iter().zip(call_args.iter()) {
            id_map.insert(param_id, arg_id);
        }
        for lv in &callee.local_vars {
            let fresh = alloc_spirv_id(&mut next_id).unwrap();
            id_map.insert(lv.id, fresh);
            let mut cloned_lv = lv.clone();
            cloned_lv.id = fresh;
            entry.local_vars.push(cloned_lv);
        }
        for cblk in &callee.blocks {
            let fresh_lbl = alloc_spirv_id(&mut next_id).unwrap();
            label_map.insert(cblk.label_id, fresh_lbl);
            for cinst in &cblk.instructions {
                if let Some(old_rid) = cinst.result_id {
                    let fresh_rid = alloc_spirv_id(&mut next_id).unwrap();
                    id_map.insert(old_rid, fresh_rid);
                    if let Some(mut dec) = spv.decorations.get(&old_rid).cloned() {
                        dec.spec_id = None;
                        spv.decorations.insert(fresh_rid, dec);
                    }
                }
            }
        }

        let after_lbl = alloc_spirv_id(&mut next_id).unwrap();
        let caller_lbl = entry.blocks[blk_idx].label_id;
        let tail_insts = entry.blocks[blk_idx].instructions.split_off(call_idx + 1);
        entry.blocks[blk_idx].instructions.pop(); // remove `OpFunctionCall`
        let orig_merge = entry.blocks[blk_idx].merge.take();
        let orig_term = core::mem::replace(
            &mut entry.blocks[blk_idx].terminator,
            BlockTerminator::Branch(label_map[&callee.blocks[0].label_id]),
        );

        // Update any existing `OpPhi` in caller blocks that referenced `caller_lbl` as a predecessor.
        for blk in &mut entry.blocks {
            for inst in &mut blk.instructions {
                if inst.op == Op::Phi {
                    let mut i = 3;
                    while i < inst.operands.len() {
                        if inst.operands[i] == caller_lbl {
                            inst.operands[i] = after_lbl;
                        }
                        i += 2;
                    }
                }
            }
        }

        let mut ret_val_mapped: Option<u32> = None;
        let mut cloned_blocks = Vec::with_capacity(callee.blocks.len());
        for cblk in &callee.blocks {
            let mut ninsts = Vec::with_capacity(cblk.instructions.len());
            for cinst in &cblk.instructions {
                let mut ni = cinst.clone();
                if ni.op == Op::Phi {
                    let mut i = 2;
                    while i + 1 < ni.operands.len() {
                        if let Some(&mv) = id_map.get(&ni.operands[i]) {
                            ni.operands[i] = mv;
                        }
                        if let Some(&ml) = label_map.get(&ni.operands[i + 1]) {
                            ni.operands[i + 1] = ml;
                        }
                        i += 2;
                    }
                } else {
                    spirv_inst_id_operand_indices(&ni, &mut id_slots);
                    for &slot in &id_slots {
                        if let Some(&mv) = id_map.get(&ni.operands[slot]) {
                            ni.operands[slot] = mv;
                        }
                    }
                }
                if let Some(old_rid) = ni.result_id {
                    let new_rid = id_map[&old_rid];
                    ni.result_id = Some(new_rid);
                    let id_slot = usize::from(ni.result_type.is_some());
                    ni.operands[id_slot] = new_rid;
                }
                ninsts.push(ni);
            }
            let nmerge = cblk.merge.map(|m| match m {
                MergeInfo::Selection { merge_block } => MergeInfo::Selection {
                    merge_block: label_map[&merge_block],
                },
                MergeInfo::Loop {
                    merge_block,
                    continue_block,
                } => MergeInfo::Loop {
                    merge_block: label_map[&merge_block],
                    continue_block: label_map[&continue_block],
                },
            });
            let nterm = match &cblk.terminator {
                BlockTerminator::Branch(t) => BlockTerminator::Branch(label_map[t]),
                BlockTerminator::BranchConditional {
                    cond_id,
                    true_block,
                    false_block,
                } => BlockTerminator::BranchConditional {
                    cond_id: id_map.get(cond_id).copied().unwrap_or(*cond_id),
                    true_block: label_map[true_block],
                    false_block: label_map[false_block],
                },
                BlockTerminator::Switch {
                    selector_id,
                    default_block,
                    targets,
                } => BlockTerminator::Switch {
                    selector_id: id_map.get(selector_id).copied().unwrap_or(*selector_id),
                    default_block: label_map[default_block],
                    targets: targets
                        .iter()
                        .map(|&(lit, t)| (lit, label_map[&t]))
                        .collect(),
                },
                BlockTerminator::Return => BlockTerminator::Branch(after_lbl),
                BlockTerminator::ReturnValue(v) => {
                    ret_val_mapped = Some(id_map.get(v).copied().unwrap_or(*v));
                    BlockTerminator::Branch(after_lbl)
                }
                BlockTerminator::Kill => BlockTerminator::Kill,
                BlockTerminator::Unreachable => BlockTerminator::Unreachable,
            };
            cloned_blocks.push(SpirvBlock {
                label_id: label_map[&cblk.label_id],
                instructions: ninsts,
                merge: nmerge,
                terminator: nterm,
            });
        }

        let after_blk = SpirvBlock {
            label_id: after_lbl,
            instructions: tail_insts,
            merge: orig_merge,
            terminator: orig_term,
        };
        let insert_pos = blk_idx + 1;
        cloned_blocks.push(after_blk);
        entry.blocks.splice(insert_pos..insert_pos, cloned_blocks);

        if let (Some(rid), Some(rv)) = (call_rid, ret_val_mapped) {
            let mut remap = HashMap::new();
            remap.insert(rid, rv);
            substitute_ids_in_func(&mut entry, &remap);
        }

        coalesce_straight_line_blocks(&mut entry);
        spv.functions.insert(entry_id, entry);
        any_inlined = true;
    }

    if any_inlined {
        spv.header.bound = spv.header.bound.max(next_id);
    }
}

/// Bottom-up unroller for small constant-trip structured `MergeInfo::Loop` constructs using a
/// single local 32-bit integer induction variable (matching `glslangValidator`'s 3- and 4-block
/// `for`-loop form). Folds pure constant expressions derived from the loop counter and coalesces
/// straight-line blocks back into their predecessor so entry-block wave texture batching and
/// constant-exponent `pow` specialization kick in automatically.
pub(super) fn unroll_small_const_loops(spv: &mut SpirvModule, func_id: u32) {
    const MAX_UNROLL_TRIP: usize = 8;
    const MAX_UNROLLED_FUNC_INSTS: usize = 2000;
    const MAX_UNROLL_STEPS: usize = 32;

    let Some(mut func) = spv.functions.remove(&func_id) else {
        return;
    };
    let mut const_intern: HashMap<(u32, u64), u32> = HashMap::new();
    let mut next_id = compute_next_spirv_id(spv);
    for (&id, c) in &spv.consts {
        if let SpirvConst::Scalar { ty_id, bits } = *c {
            const_intern.entry((ty_id, bits)).or_insert(id);
        }
    }
    for v in &func.local_vars {
        next_id = next_id.max(v.id.saturating_add(1));
    }
    for blk in &func.blocks {
        next_id = next_id.max(blk.label_id.saturating_add(1));
        for inst in &blk.instructions {
            if let Some(rid) = inst.result_id {
                next_id = next_id.max(rid.saturating_add(1));
            }
        }
    }
    let local_int_vars: HashMap<u32, u32> = func
        .local_vars
        .iter()
        .filter_map(|v| {
            if v.storage_class == StorageClass::Function
                && matches!(
                    spv.types.get(&v.pointee_ty),
                    Some(SpirvType::Int { width: 32, .. })
                )
            {
                Some((v.id, v.pointee_ty))
            } else {
                None
            }
        })
        .collect();
    if local_int_vars.is_empty() {
        spv.functions.insert(func_id, func);
        return;
    }

    let mut targets = Vec::new();
    let mut id_slots = Vec::new();
    let mut any_changed = false;
    for _ in 0..MAX_UNROLL_STEPS {
        let Some(entry_label) = func.blocks.first().map(|b| b.label_id) else {
            break;
        };
        let label_to_idx: HashMap<u32, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.label_id, i))
            .collect();
        let mut preds: HashMap<u32, Vec<u32>> = HashMap::new();
        for blk in &func.blocks {
            spirv_terminator_targets(&blk.terminator, &mut targets);
            for &t in &targets {
                preds.entry(t).or_default().push(blk.label_id);
            }
        }
        let total_insts: usize = func.blocks.iter().map(|b| b.instructions.len()).sum();

        let mut did_unroll = false;
        for hdr_idx in 0..func.blocks.len() {
            let hdr_label = func.blocks[hdr_idx].label_id;
            if hdr_label == entry_label {
                continue;
            }
            let Some(MergeInfo::Loop {
                merge_block,
                continue_block,
            }) = func.blocks[hdr_idx].merge
            else {
                continue;
            };
            let Some(hdr_preds) = preds.get(&hdr_label) else {
                continue;
            };
            if hdr_preds.len() != 2 {
                continue;
            }
            let pred_label = if hdr_preds[0] == continue_block {
                hdr_preds[1]
            } else if hdr_preds[1] == continue_block {
                hdr_preds[0]
            } else {
                continue;
            };
            if pred_label == continue_block || pred_label == hdr_label || pred_label == merge_block
            {
                continue;
            }
            let Some(&pred_idx) = label_to_idx.get(&pred_label) else {
                continue;
            };
            if func.blocks[pred_idx].merge.is_some()
                || !matches!(func.blocks[pred_idx].terminator, BlockTerminator::Branch(t) if t == hdr_label)
            {
                continue;
            }
            let cond_label = if func.blocks[hdr_idx].instructions.is_empty() {
                let BlockTerminator::Branch(c_lbl) = func.blocks[hdr_idx].terminator else {
                    continue;
                };
                if c_lbl == hdr_label
                    || c_lbl == merge_block
                    || c_lbl == continue_block
                    || c_lbl == pred_label
                    || c_lbl == entry_label
                    || preds
                        .get(&c_lbl)
                        .is_none_or(|p| p.as_slice() != [hdr_label])
                {
                    continue;
                }
                let Some(&c_idx) = label_to_idx.get(&c_lbl) else {
                    continue;
                };
                if func.blocks[c_idx].merge.is_some() {
                    continue;
                }
                c_lbl
            } else {
                hdr_label
            };
            let cond_idx = label_to_idx[&cond_label];
            let BlockTerminator::BranchConditional {
                cond_id,
                true_block,
                false_block,
            } = func.blocks[cond_idx].terminator
            else {
                continue;
            };
            let (body_label, inverted) = if false_block == merge_block {
                (true_block, false)
            } else if true_block == merge_block {
                (false_block, true)
            } else {
                continue;
            };
            if [
                hdr_label,
                cond_label,
                continue_block,
                merge_block,
                pred_label,
                entry_label,
            ]
            .contains(&body_label)
                || [hdr_label, cond_label, merge_block, pred_label, entry_label]
                    .contains(&continue_block)
            {
                continue;
            }
            let (Some(&body_idx), Some(&cont_idx)) = (
                label_to_idx.get(&body_label),
                label_to_idx.get(&continue_block),
            ) else {
                continue;
            };
            if preds
                .get(&body_label)
                .is_none_or(|p| p.as_slice() != [cond_label])
                || preds
                    .get(&continue_block)
                    .is_none_or(|p| p.as_slice() != [body_label])
            {
                continue;
            }
            let body_blk = &func.blocks[body_idx];
            let cont_blk = &func.blocks[cont_idx];
            if body_blk.merge.is_some()
                || cont_blk.merge.is_some()
                || !matches!(body_blk.terminator, BlockTerminator::Branch(t) if t == continue_block)
                || !matches!(cont_blk.terminator, BlockTerminator::Branch(t) if t == hdr_label)
            {
                continue;
            }

            // Match `ld = OpLoad iv_var; cond = Op<IntCmp> ld bound`.
            let cond_insts = &func.blocks[cond_idx].instructions;
            if cond_insts.len() != 2 {
                continue;
            }
            let c_load = &cond_insts[0];
            let c_cmp = &cond_insts[1];
            if c_load.op != Op::Load
                || c_load.operands.len() != 3
                || c_cmp.result_id != Some(cond_id)
            {
                continue;
            }
            let iv_var = c_load.operands[2];
            let Some(&iv_ty) = local_int_vars.get(&iv_var) else {
                continue;
            };
            if c_load.result_type != Some(iv_ty) {
                continue;
            }
            let Some(c_ld_id) = c_load.result_id else {
                continue;
            };
            if c_cmp.operands.len() != 4 {
                continue;
            }
            let (cmp_op, bound_val) = if c_cmp.operands[2] == c_ld_id {
                let Some((_, b)) = spirv_const_u32(spv, c_cmp.operands[3]) else {
                    continue;
                };
                (c_cmp.op, b)
            } else if c_cmp.operands[3] == c_ld_id {
                let Some(flipped) = flip_int_cmp(c_cmp.op) else {
                    continue;
                };
                let Some((_, b)) = spirv_const_u32(spv, c_cmp.operands[2]) else {
                    continue;
                };
                (flipped, b)
            } else {
                continue;
            };

            // Match `step_ld = OpLoad iv_var; step_next = OpIAdd/OpISub step_ld step; OpStore iv_var step_next`.
            let cont_insts = &cont_blk.instructions;
            if cont_insts.len() != 3 {
                continue;
            }
            let (s_load, s_op, s_store) = (&cont_insts[0], &cont_insts[1], &cont_insts[2]);
            if s_load.op != Op::Load
                || s_load.operands.len() != 3
                || s_load.operands[2] != iv_var
                || s_load.result_type != Some(iv_ty)
                || s_op.result_type != Some(iv_ty)
                || s_op.operands.len() != 4
                || s_store.op != Op::Store
                || s_store.operands.len() != 2
                || s_store.operands[0] != iv_var
                || s_op.result_id != Some(s_store.operands[1])
            {
                continue;
            }
            let Some(s_ld_id) = s_load.result_id else {
                continue;
            };
            let (is_sub, step_val) = match s_op.op {
                Op::IAdd if s_op.operands[2] == s_ld_id => {
                    let Some((_, st)) = spirv_const_u32(spv, s_op.operands[3]) else {
                        continue;
                    };
                    (false, st)
                }
                Op::IAdd if s_op.operands[3] == s_ld_id => {
                    let Some((_, st)) = spirv_const_u32(spv, s_op.operands[2]) else {
                        continue;
                    };
                    (false, st)
                }
                Op::ISub if s_op.operands[2] == s_ld_id => {
                    let Some((_, st)) = spirv_const_u32(spv, s_op.operands[3]) else {
                        continue;
                    };
                    (true, st)
                }
                _ => continue,
            };

            // Find constant initializer store to `iv_var` in the unique preheader.
            let pred_insts = &func.blocks[pred_idx].instructions;
            let mut init_match = None;
            for idx in (0..pred_insts.len()).rev() {
                let inst = &pred_insts[idx];
                if inst.op == Op::Store && inst.operands.len() == 2 && inst.operands[0] == iv_var {
                    if let Some((_, v)) = spirv_const_u32(spv, inst.operands[1]) {
                        init_match = Some((idx, v));
                    }
                    break;
                }
                let has_iv = if spirv_inst_id_operand_indices(inst, &mut id_slots) {
                    id_slots.iter().any(|&s| inst.operands[s] == iv_var)
                } else {
                    inst.operands.contains(&iv_var)
                };
                if has_iv {
                    break;
                }
            }
            let Some((init_store_idx, init_val)) = init_match else {
                continue;
            };

            // Simulate trip count using exact 32-bit wrapping arithmetic.
            let mut iter_vals = Vec::new();
            let mut cur = init_val;
            let mut bounded = false;
            for _ in 0..=MAX_UNROLL_TRIP {
                let Some(raw_cond) = eval_int_cmp_u32(cmp_op, cur, bound_val) else {
                    break;
                };
                let keep_going = if inverted { !raw_cond } else { raw_cond };
                if !keep_going {
                    bounded = true;
                    break;
                }
                if iter_vals.len() == MAX_UNROLL_TRIP {
                    break;
                }
                iter_vals.push(cur);
                cur = if is_sub {
                    cur.wrapping_sub(step_val)
                } else {
                    cur.wrapping_add(step_val)
                };
            }
            if !bounded || iter_vals.is_empty() {
                continue;
            }
            let final_val = cur;

            // Charge transitive callee instruction cost for any `OpFunctionCall` in the loop body
            // so constant-trip loops calling non-trivial helpers are not multiplied up to 8×.
            const MAX_UNROLL_CALLEE_INSTS: usize = 24;
            let mut eff_body_insts = 0usize;
            let mut has_heavy_call = false;
            for inst in &body_blk.instructions {
                if inst.op == Op::FunctionCall {
                    if let Some(&cid) = inst.operands.get(2) {
                        let cost = transitive_func_insts(spv, cid, 0);
                        if cost > MAX_UNROLL_CALLEE_INSTS {
                            has_heavy_call = true;
                            break;
                        }
                        eff_body_insts = eff_body_insts.saturating_add(cost.max(1));
                        continue;
                    }
                }
                eff_body_insts = eff_body_insts.saturating_add(1);
            }
            if has_heavy_call {
                continue;
            }

            let added = eff_body_insts.saturating_mul(iter_vals.len().saturating_sub(1));
            if total_insts.saturating_add(added) > MAX_UNROLLED_FUNC_INSTS {
                continue;
            }

            // Ensure `body` only reads `iv_var` via plain `OpLoad` and only uses remappable ops.
            let mut body_ok = true;
            for inst in &body_blk.instructions {
                if !spirv_inst_id_operand_indices(inst, &mut id_slots) {
                    body_ok = false;
                    break;
                }
                let is_iv_load =
                    inst.op == Op::Load && inst.operands.len() == 3 && inst.operands[2] == iv_var;
                if !is_iv_load && id_slots.iter().any(|&s| inst.operands[s] == iv_var) {
                    body_ok = false;
                    break;
                }
            }
            if !body_ok {
                continue;
            }

            // Verify no SSA definition inside the loop escapes to outside blocks, and check whether
            // `iv_var` can be read outside the loop.
            let loop_labels: HashSet<u32> = [hdr_label, cond_label, body_label, continue_block]
                .into_iter()
                .collect();
            let mut loop_defs: HashSet<u32> = HashSet::new();
            for &lbl in &loop_labels {
                for inst in &func.blocks[label_to_idx[&lbl]].instructions {
                    if let Some(rid) = inst.result_id {
                        loop_defs.insert(rid);
                    }
                }
            }
            let mut escapes = false;
            let mut iv_used_outside = false;
            for blk in &func.blocks {
                if loop_labels.contains(&blk.label_id) {
                    continue;
                }
                for inst in &blk.instructions {
                    let known_ids = spirv_inst_id_operand_indices(inst, &mut id_slots);
                    let is_store_dst_only = inst.op == Op::Store
                        && inst.operands.len() >= 2
                        && inst.operands[0] == iv_var
                        && inst.operands[1] != iv_var;
                    if !is_store_dst_only {
                        let uses_iv = if known_ids {
                            id_slots.iter().any(|&s| inst.operands[s] == iv_var)
                        } else {
                            inst.operands.contains(&iv_var)
                        };
                        if uses_iv {
                            iv_used_outside = true;
                        }
                    }
                    let uses_loop_def = if known_ids {
                        id_slots
                            .iter()
                            .any(|&s| loop_defs.contains(&inst.operands[s]))
                    } else if inst.op == Op::Phi {
                        inst.operands
                            .iter()
                            .skip(2)
                            .step_by(2)
                            .any(|op| loop_defs.contains(op))
                    } else {
                        inst.operands.iter().any(|op| loop_defs.contains(op))
                    };
                    if uses_loop_def {
                        escapes = true;
                        break;
                    }
                }
                match blk.terminator {
                    BlockTerminator::BranchConditional { cond_id: id, .. }
                    | BlockTerminator::Switch {
                        selector_id: id, ..
                    }
                    | BlockTerminator::ReturnValue(id)
                        if loop_defs.contains(&id) || id == iv_var =>
                    {
                        escapes = true;
                    }
                    _ => {}
                }
                if escapes {
                    break;
                }
            }
            if escapes {
                continue;
            }

            // If `merge_block` has `OpPhi` instructions that already reference `pred_label`,
            // rewriting `cond_label -> pred_label` would create duplicate PHI predecessor edges;
            // skip unrolling in that case. Otherwise rewrite `cond_label -> pred_label` below.
            if let Some(&merge_idx) = label_to_idx.get(&merge_block) {
                let pred_already_in_merge_phi = func.blocks[merge_idx]
                    .instructions
                    .iter()
                    .take_while(|i| i.op == Op::Phi)
                    .any(|phi| {
                        phi.operands
                            .iter()
                            .skip(3)
                            .step_by(2)
                            .any(|&lbl| lbl == pred_label)
                    });
                if pred_already_in_merge_phi {
                    continue;
                }
            }

            // Clone and constant-fold each iteration directly into `pred`.
            let body_insts = body_blk.instructions.clone();
            let worst_case_ids = iter_vals
                .len()
                .saturating_mul(body_insts.len().saturating_mul(5).saturating_add(1))
                .saturating_add(1);
            if u32::try_from(worst_case_ids)
                .ok()
                .and_then(|n| next_id.checked_add(n))
                .is_none()
            {
                break;
            }
            let mut unrolled = Vec::with_capacity(body_insts.len() * iter_vals.len() + 1);
            let mut id_map: HashMap<u32, u32> = HashMap::new();
            let mut id_exhausted = false;
            'unroll_iters: for iv_val in iter_vals {
                id_map.clear();
                let Some(iv_const_id) =
                    intern_scalar_const(spv, &mut const_intern, &mut next_id, iv_ty, iv_val as u64)
                else {
                    id_exhausted = true;
                    break;
                };
                for inst in &body_insts {
                    if inst.op == Op::Load && inst.operands.len() == 3 && inst.operands[2] == iv_var
                    {
                        if let Some(rid) = inst.result_id {
                            id_map.insert(rid, iv_const_id);
                        }
                        continue;
                    }
                    let mut cloned = inst.clone();
                    spirv_inst_id_operand_indices(&cloned, &mut id_slots);
                    for &slot in &id_slots {
                        if let Some(&mapped) = id_map.get(&cloned.operands[slot]) {
                            cloned.operands[slot] = mapped;
                        }
                    }
                    if let Some(old_rid) = cloned.result_id {
                        if let Some(folded_id) =
                            try_fold_spirv_const(spv, &cloned, &mut const_intern, &mut next_id)
                        {
                            id_map.insert(old_rid, folded_id);
                            continue;
                        }
                        let Some(new_rid) = alloc_spirv_id(&mut next_id) else {
                            id_exhausted = true;
                            break 'unroll_iters;
                        };
                        cloned.result_id = Some(new_rid);
                        let id_slot = usize::from(cloned.result_type.is_some());
                        cloned.operands[id_slot] = new_rid;
                        if let Some(mut dec) = spv.decorations.get(&old_rid).cloned() {
                            dec.spec_id = None;
                            spv.decorations.insert(new_rid, dec);
                        }
                        id_map.insert(old_rid, new_rid);
                    }
                    unrolled.push(cloned);
                }
            }
            if id_exhausted {
                break;
            }
            if iv_used_outside {
                let Some(final_const_id) = intern_scalar_const(
                    spv,
                    &mut const_intern,
                    &mut next_id,
                    iv_ty,
                    final_val as u64,
                ) else {
                    break;
                };
                unrolled.push(SpirvInst {
                    op: Op::Store,
                    result_type: None,
                    result_id: None,
                    operands: vec![iv_var, final_const_id],
                });
            } else {
                func.blocks[pred_idx].instructions.remove(init_store_idx);
            }
            func.blocks[pred_idx].instructions.extend(unrolled);
            func.blocks[pred_idx].terminator = BlockTerminator::Branch(merge_block);
            if let Some(&merge_idx) = label_to_idx.get(&merge_block) {
                for inst in &mut func.blocks[merge_idx].instructions {
                    if inst.op != Op::Phi {
                        break;
                    }
                    let mut i = 3;
                    while i < inst.operands.len() {
                        if inst.operands[i] == cond_label {
                            inst.operands[i] = pred_label;
                        }
                        i += 2;
                    }
                }
            }
            func.blocks.retain(|b| !loop_labels.contains(&b.label_id));
            coalesce_straight_line_blocks(&mut func);
            did_unroll = true;
            any_changed = true;
            break;
        }
        if !did_unroll {
            break;
        }
    }
    if any_changed {
        spv.header.bound = spv.header.bound.max(next_id);
    }
    spv.functions.insert(func_id, func);
}

/// Pointer written by `GLSL.std.450` `Modf` / `Frexp`, the extended instructions that store
/// their second result to memory.
fn ext_inst_out_ptr(spv: &SpirvModule, inst: &SpirvInst) -> Option<u32> {
    if inst.op != Op::ExtInst || inst.operands.get(2).copied() != spv.glsl_std_450_id {
        return None;
    }
    match GlslStd450Op::from_u32(*inst.operands.get(3)?)? {
        GlslStd450Op::Modf | GlslStd450Op::Frexp => inst.operands.get(5).copied(),
        _ => None,
    }
}

pub(super) fn callee_is_side_effect_free(
    spv: &SpirvModule,
    func_id: u32,
    visited: &mut HashSet<u32>,
) -> bool {
    if !visited.insert(func_id) {
        return false;
    }
    let Some(f) = spv.functions.get(&func_id) else {
        return false;
    };
    let mut local_ptrs: HashSet<u32> = f.local_vars.iter().map(|v| v.id).collect();
    for &(pty, pid) in &f.params {
        if matches!(
            spv.types.get(&pty),
            Some(SpirvType::Pointer {
                storage_class: StorageClass::Function,
                ..
            })
        ) {
            local_ptrs.insert(pid);
        }
    }
    for blk in &f.blocks {
        if matches!(blk.terminator, BlockTerminator::Kill) {
            return false;
        }
        for inst in &blk.instructions {
            match inst.op {
                Op::AccessChain | Op::InBoundsAccessChain | Op::CopyObject => {
                    if let Some(rid) = inst.result_id {
                        if inst.operands.get(2).is_some_and(|p| local_ptrs.contains(p)) {
                            local_ptrs.insert(rid);
                        }
                    }
                }
                Op::Store | Op::CopyMemory => {
                    if !inst
                        .operands
                        .first()
                        .is_some_and(|p| local_ptrs.contains(p))
                    {
                        return false;
                    }
                }
                Op::CopyMemorySized
                | Op::DemoteToHelperInvocation
                | Op::EmitVertex
                | Op::EndPrimitive
                | Op::EmitStreamVertex
                | Op::EndStreamPrimitive
                | Op::ImageWrite
                | Op::AtomicLoad
                | Op::AtomicStore
                | Op::AtomicExchange
                | Op::AtomicCompareExchange
                | Op::AtomicCompareExchangeWeak
                | Op::AtomicIIncrement
                | Op::AtomicIDecrement
                | Op::AtomicIAdd
                | Op::AtomicFAddEXT
                | Op::AtomicISub
                | Op::AtomicSMin
                | Op::AtomicUMin
                | Op::AtomicSMax
                | Op::AtomicUMax
                | Op::AtomicAnd
                | Op::AtomicOr
                | Op::AtomicXor
                | Op::ControlBarrier
                | Op::MemoryBarrier
                | Op::ReadClockKHR => return false,
                Op::ExtInst => {
                    if ext_inst_out_ptr(spv, inst).is_some_and(|p| !local_ptrs.contains(&p)) {
                        return false;
                    }
                }
                Op::FunctionCall => {
                    let Some(&cid) = inst.operands.get(2) else {
                        return false;
                    };
                    if !callee_is_side_effect_free(spv, cid, visited) {
                        return false;
                    }
                }
                _ => {}
            }
        }
    }
    true
}

/// Identifies straight-line `OpImageSample*` instructions in a fragment shader's entry block
/// whose coordinates can be filled across the entire wave into per-tap `TexWaveRequest` buffers
/// and dispatched once per wave via single-argument `WaveSampleFn` calls.
pub(super) fn plan_wave_tex_batches(spv: &SpirvModule, func: &SpirvFunction) -> WaveTexPlan {
    let mut plan = WaveTexPlan::default();
    let Some(entry) = func.blocks.first() else {
        return plan;
    };
    let func_vars: HashSet<u32> = func.local_vars.iter().map(|v| v.id).collect();
    let mut ro_ptrs: HashSet<u32> = HashSet::new();
    let mut uc_var_binding: HashMap<u32, (u8, u32, u32)> = HashMap::new();
    for gv in spv.global_vars.values() {
        let is_ro_sc = match gv.storage_class {
            StorageClass::Input | StorageClass::UniformConstant | StorageClass::PushConstant => {
                true
            }
            StorageClass::Uniform => !spv
                .decorations
                .get(&gv.pointee_ty)
                .is_some_and(|d| d.buffer_block),
            _ => false,
        };
        if is_ro_sc {
            ro_ptrs.insert(gv.id);
        }
        if gv.storage_class == StorageClass::UniformConstant {
            let dec = spv.decorations.get(&gv.id);
            let set_raw = dec.and_then(|d| d.descriptor_set).unwrap_or(0);
            let binding_raw = dec.and_then(|d| d.binding).unwrap_or(0);
            let is_arr = matches!(
                spv.types.get(&gv.pointee_ty),
                Some(SpirvType::Array { .. } | SpirvType::RuntimeArray { .. })
            );
            if !is_arr && (set_raw as usize) < MAX_DESCRIPTOR_SETS {
                uc_var_binding.insert(gv.id, (set_raw as u8, binding_raw, gv.pointee_ty));
            }
        }
    }

    let mut static_res: HashMap<u32, (u8, u32, u8, u32, u32, bool)> = HashMap::new();
    let mut id_to_inst: HashMap<u32, usize> = HashMap::new();
    let mut pure_level: HashMap<u32, usize> = HashMap::new();
    let mut func_var_val: HashMap<u32, u32> = HashMap::new();
    let mut dep_ids: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut load_alias: HashMap<usize, u32> = HashMap::new();
    let mut sample_by_inst: HashMap<usize, usize> = HashMap::new();
    let mut in_buf = Vec::new();

    let operand_level =
        |id: u32, pure_level: &HashMap<u32, usize>, ro_ptrs: &HashSet<u32>| -> Option<usize> {
            if spv.consts.contains_key(&id) || ro_ptrs.contains(&id) {
                Some(0)
            } else {
                pure_level.get(&id).copied()
            }
        };

    for (idx, inst) in entry.instructions.iter().enumerate() {
        if let Some(rid) = inst.result_id {
            id_to_inst.insert(rid, idx);
        }
        match inst.op {
            Op::CopyMemory
            | Op::CopyMemorySized
            | Op::DemoteToHelperInvocation
            | Op::ImageWrite
            | Op::AtomicLoad
            | Op::AtomicStore
            | Op::AtomicExchange
            | Op::AtomicCompareExchange
            | Op::AtomicCompareExchangeWeak
            | Op::AtomicIIncrement
            | Op::AtomicIDecrement
            | Op::AtomicIAdd
            | Op::AtomicFAddEXT
            | Op::AtomicISub
            | Op::AtomicSMin
            | Op::AtomicUMin
            | Op::AtomicSMax
            | Op::AtomicUMax
            | Op::AtomicAnd
            | Op::AtomicOr
            | Op::AtomicXor
            | Op::ControlBarrier
            | Op::MemoryBarrier
            | Op::ReadClockKHR => break,
            Op::FunctionCall => {
                let mut vis = HashSet::new();
                let ok = inst
                    .operands
                    .get(2)
                    .is_some_and(|&cid| callee_is_side_effect_free(spv, cid, &mut vis));
                if !ok {
                    break;
                }
                for &arg in inst.operands.iter().skip(3) {
                    func_var_val.remove(&arg);
                }
                continue;
            }
            Op::ExtInst => {
                if let Some(ptr_id) = ext_inst_out_ptr(spv, inst) {
                    // Nothing to forward from this write, and only a function local can be
                    // scanned past.
                    if !func_vars.contains(&ptr_id) {
                        break;
                    }
                    func_var_val.remove(&ptr_id);
                    continue;
                }
            }
            Op::Store => {
                let Some(&ptr_id) = inst.operands.first() else {
                    break;
                };
                if func_vars.contains(&ptr_id) {
                    if let Some(&val_id) = inst.operands.get(1) {
                        if operand_level(val_id, &pure_level, &ro_ptrs).is_some() {
                            func_var_val.insert(ptr_id, val_id);
                        } else {
                            func_var_val.remove(&ptr_id);
                        }
                    } else {
                        func_var_val.remove(&ptr_id);
                    }
                    continue;
                }
                let is_out_or_priv = spv.global_vars.get(&ptr_id).is_some_and(|gv| {
                    matches!(
                        gv.storage_class,
                        StorageClass::Output | StorageClass::Private
                    )
                });
                if is_out_or_priv {
                    continue;
                }
                break;
            }
            Op::AccessChain | Op::InBoundsAccessChain => {
                if let Some(&base) = inst.operands.get(2) {
                    if func_vars.contains(&base) {
                        func_var_val.remove(&base);
                        continue;
                    }
                    if ro_ptrs.contains(&base) {
                        spirv_inst_input_ids(inst, &mut in_buf);
                        if let Some(mx) = in_buf.iter().try_fold(0usize, |acc, &id| {
                            Some(acc.max(operand_level(id, &pure_level, &ro_ptrs)?))
                        }) {
                            if let Some(rid) = inst.result_id {
                                ro_ptrs.insert(rid);
                                pure_level.insert(rid, mx);
                                dep_ids.insert(idx, in_buf.clone());
                            }
                        }
                    }
                }
                continue;
            }
            Op::Load => {
                let (Some(rid), Some(&ptr_id)) = (inst.result_id, inst.operands.get(2)) else {
                    continue;
                };
                if let Some(&(s, b, pty)) = uc_var_binding.get(&ptr_id) {
                    let (img_ty, samp_is_combined) = match spv.types.get(&pty) {
                        Some(SpirvType::SampledImage { image_ty }) => (*image_ty, true),
                        _ => (pty, false),
                    };
                    static_res.insert(rid, (s, b, s, b, img_ty, samp_is_combined));
                    pure_level.insert(rid, 0);
                    dep_ids.insert(idx, vec![]);
                } else if ro_ptrs.contains(&ptr_id) {
                    if let Some(lvl) = operand_level(ptr_id, &pure_level, &ro_ptrs) {
                        pure_level.insert(rid, lvl);
                        dep_ids.insert(idx, vec![ptr_id]);
                    }
                } else if let Some(&val_id) = func_var_val.get(&ptr_id) {
                    if let Some(lvl) = operand_level(val_id, &pure_level, &ro_ptrs) {
                        pure_level.insert(rid, lvl);
                        load_alias.insert(idx, val_id);
                        dep_ids.insert(idx, vec![val_id]);
                    }
                }
                continue;
            }
            Op::SampledImage => {
                let (Some(rid), Some(&img_id), Some(&samp_id)) =
                    (inst.result_id, inst.operands.get(2), inst.operands.get(3))
                else {
                    continue;
                };
                if let (Some(&(is, ib, _, _, img_ty, _)), Some(&(_, _, ss, sb, _, samp_is_comb))) =
                    (static_res.get(&img_id), static_res.get(&samp_id))
                {
                    static_res.insert(rid, (is, ib, ss, sb, img_ty, samp_is_comb));
                    pure_level.insert(rid, 0);
                    dep_ids.insert(idx, vec![img_id, samp_id]);
                }
                continue;
            }
            Op::Image => {
                let (Some(rid), Some(&si_id)) = (inst.result_id, inst.operands.get(2)) else {
                    continue;
                };
                if let Some(&info) = static_res.get(&si_id) {
                    static_res.insert(rid, info);
                    pure_level.insert(rid, 0);
                    dep_ids.insert(idx, vec![si_id]);
                }
                continue;
            }
            _ => {}
        }

        if let Some((is_explicit, is_dref, is_proj)) = is_image_sample_op(inst.op) {
            if plan.samples.len() >= MAX_WAVE_TEX_BATCH_SAMPLES {
                continue;
            }
            let (Some(rid), Some(&si_id)) = (inst.result_id, inst.operands.get(2)) else {
                continue;
            };
            let Some(&(img_set, img_binding, samp_set, samp_binding, image_ty, samp_is_combined)) =
                static_res.get(&si_id)
            else {
                continue;
            };
            let (dim, is_arrayed) = match spv.types.get(&image_ty) {
                Some(SpirvType::Image { dim, arrayed, .. }) => (*dim, *arrayed != 0),
                _ => continue,
            };
            let ops = &inst.operands;
            let mask_idx = if is_dref { 5 } else { 4 };
            let (mut bias_id, mut lod_id, mut const_off_id) = (None, None, None);
            let mut unsupported_mask = false;
            if ops.len() > mask_idx {
                let mask = ops[mask_idx];
                if (mask & (0x0004 | 0x0010 | 0x0080)) != 0 {
                    unsupported_mask = true;
                }
                let mut c = mask_idx + 1;
                if (mask & 0x0001) != 0 && c < ops.len() {
                    bias_id = Some(ops[c]);
                    c += 1;
                }
                if (mask & 0x0002) != 0 && c < ops.len() {
                    lod_id = Some(ops[c]);
                    c += 1;
                }
                if (mask & 0x0008) != 0 && c < ops.len() {
                    const_off_id = Some(ops[c]);
                }
            }
            let is_cube = dim == 3;
            if unsupported_mask
                || (is_dref && (is_explicit || bias_id.is_some()))
                || (is_cube && is_arrayed)
                || (dim == 2 && const_off_id.is_some())
            {
                continue;
            }
            spirv_inst_input_ids(inst, &mut in_buf);
            let Some(coord_lvl) = in_buf.iter().try_fold(0usize, |acc, &id| {
                Some(acc.max(operand_level(id, &pure_level, &ro_ptrs)?))
            }) else {
                continue;
            };
            let dim_kind: u8 = match dim {
                0 => 1,
                2 => 2,
                3 => 3,
                _ => 0,
            };
            let mut flags = 0u32;
            if is_explicit {
                flags |= SAMPLE_FLAG_EXPLICIT_LOD;
            }
            if is_dref {
                flags |= SAMPLE_FLAG_DREF;
            }
            if bias_id.is_some() {
                flags |= SAMPLE_FLAG_BIAS;
            }
            if is_arrayed {
                flags |= SAMPLE_FLAG_ARRAYED;
            }
            if dim == 0 {
                flags |= SAMPLE_FLAG_DIM_1D;
            } else if dim == 2 {
                flags |= SAMPLE_FLAG_DIM_3D;
            } else if is_cube {
                flags |= SAMPLE_FLAG_DIM_CUBE;
            }
            if let Some(cid) = const_off_id {
                let (ox, oy) = match spv.consts.get(&cid) {
                    Some(SpirvConst::Composite { constituents, .. }) => {
                        let get_i8 = |k: usize| -> i8 {
                            constituents
                                .get(k)
                                .and_then(|id| match spv.consts.get(id) {
                                    Some(SpirvConst::Scalar { bits, .. }) => {
                                        Some(*bits as i32 as i8)
                                    }
                                    _ => None,
                                })
                                .unwrap_or(0)
                        };
                        (get_i8(0), get_i8(1))
                    }
                    Some(SpirvConst::Scalar { bits, .. }) => (*bits as i32 as i8, 0),
                    _ => (0, 0),
                };
                flags |= SAMPLE_FLAG_CONST_OFFSET
                    | ((ox as u8 as u32) << 16)
                    | ((oy as u8 as u32) << 24);
            }
            let uniform_lod_offset = if !is_dref {
                let lid_opt = if is_explicit { lod_id } else { bias_id };
                lid_opt.and_then(|id| match spv.consts.get(&id) {
                    Some(SpirvConst::Scalar { ty_id, bits })
                        if matches!(spv.types.get(ty_id), Some(SpirvType::Float { width: 32 })) =>
                    {
                        Some(f32::from_bits(*bits as u32))
                    }
                    _ => None,
                })
            } else {
                None
            };
            if uniform_lod_offset.is_some() {
                flags |= SAMPLE_FLAG_UNIFORM_LOD_OFFSET;
            }
            let site_desc = SampleSiteDesc {
                img_set,
                img_binding,
                samp_set,
                samp_binding,
                is_explicit_lod: is_explicit,
                is_dref,
                is_arrayed,
                has_bias: bias_id.is_some(),
                has_offset: const_off_id.is_some(),
                has_grad: false,
                has_min_lod: false,
                dim_kind,
            };
            let s_idx = plan.samples.len();
            plan.samples.push(WaveTexSamplePlan {
                inst_idx: idx,
                result_id: rid,
                level: coord_lvl,
                img_set,
                img_binding,
                samp_set,
                samp_binding,
                samp_is_combined,
                site_desc,
                flags,
                uniform_lod_offset,
                is_dref,
                is_proj,
                is_explicit,
            });
            sample_by_inst.insert(idx, s_idx);
            pure_level.insert(rid, coord_lvl + 1);
            dep_ids.insert(idx, in_buf.clone());
            continue;
        }

        if is_pure_wave_tex_op(spv, inst) {
            if let Some(rid) = inst.result_id {
                spirv_inst_input_ids(inst, &mut in_buf);
                if let Some(mx) = in_buf.iter().try_fold(0usize, |acc, &id| {
                    Some(acc.max(operand_level(id, &pure_level, &ro_ptrs)?))
                }) {
                    pure_level.insert(rid, mx);
                    dep_ids.insert(idx, in_buf.clone());
                }
            }
        }
    }

    if plan.samples.is_empty() {
        return plan;
    }

    let num_levels = plan.samples.iter().map(|s| s.level + 1).max().unwrap_or(0);
    plan.levels_insts = vec![Vec::new(); num_levels];
    plan.levels_samples = vec![Vec::new(); num_levels];

    for lvl in 0..num_levels {
        let mut needed: HashSet<usize> = HashSet::new();
        let mut stack: Vec<usize> = Vec::new();
        for (s_idx, s) in plan.samples.iter().enumerate() {
            if s.level == lvl {
                plan.levels_samples[lvl].push(s_idx);
                if needed.insert(s.inst_idx) {
                    stack.push(s.inst_idx);
                }
            }
        }
        while let Some(cur) = stack.pop() {
            if let Some(deps) = dep_ids.get(&cur) {
                for &did in deps {
                    if let Some(&d_idx) = id_to_inst.get(&did) {
                        if let Some(&prev_s) = sample_by_inst.get(&d_idx) {
                            if plan.samples[prev_s].level < lvl {
                                // Include the earlier-level sample itself so this prepass
                                // loads its cached result from `wave_tex_ready`, without
                                // recursing into its coordinates.
                                needed.insert(d_idx);
                                continue;
                            }
                        }
                        if needed.insert(d_idx) {
                            stack.push(d_idx);
                        }
                    }
                }
            }
        }
        let mut ordered: Vec<usize> = needed.into_iter().collect();
        ordered.sort_unstable();
        plan.levels_insts[lvl] = ordered;
    }
    plan.load_alias = load_alias;

    let mut escaped_vars: HashSet<u32> = HashSet::new();
    let mut live_ids: HashSet<u32> = HashSet::new();
    let mut live_vars: HashSet<u32> = HashSet::new();
    for (bi, blk) in func.blocks.iter().enumerate() {
        for inst in &blk.instructions {
            match inst.op {
                Op::AccessChain | Op::InBoundsAccessChain | Op::PtrAccessChain | Op::CopyObject => {
                    if let Some(&p) = inst.operands.get(2) {
                        if func_vars.contains(&p) {
                            escaped_vars.insert(p);
                        }
                    }
                }
                Op::FunctionCall => {
                    for &arg in inst.operands.iter().skip(3) {
                        if func_vars.contains(&arg) {
                            escaped_vars.insert(arg);
                        }
                    }
                }
                _ => {}
            }
            if bi > 0 {
                spirv_inst_input_ids(inst, &mut in_buf);
                for &id in &in_buf {
                    live_ids.insert(id);
                    if func_vars.contains(&id) {
                        live_vars.insert(id);
                    }
                }
            }
        }
        match blk.terminator {
            BlockTerminator::BranchConditional { cond_id, .. } => {
                live_ids.insert(cond_id);
            }
            BlockTerminator::Switch { selector_id, .. } => {
                live_ids.insert(selector_id);
            }
            BlockTerminator::ReturnValue(id) => {
                live_ids.insert(id);
            }
            _ => {}
        }
    }
    for &ev in &escaped_vars {
        live_vars.insert(ev);
    }

    for (idx, inst) in entry.instructions.iter().enumerate().rev() {
        if sample_by_inst.contains_key(&idx) {
            continue;
        }
        if inst.op == Op::Store {
            if let Some(&ptr_id) = inst.operands.first() {
                if func_vars.contains(&ptr_id) && !escaped_vars.contains(&ptr_id) {
                    if !live_vars.contains(&ptr_id) {
                        plan.skip_in_entry_block.insert(idx);
                        continue;
                    }
                    live_vars.remove(&ptr_id);
                    if let Some(&val_id) = inst.operands.get(1) {
                        live_ids.insert(val_id);
                    }
                    continue;
                }
            }
        }
        let pure_removable = inst.result_id.is_some()
            && (is_pure_wave_tex_op(spv, inst)
                || (inst.op == Op::Load
                    && inst
                        .operands
                        .get(2)
                        .is_some_and(|p| ro_ptrs.contains(p) || func_vars.contains(p))));
        if let Some(rid) = inst.result_id {
            if pure_removable && !live_ids.contains(&rid) {
                plan.skip_in_entry_block.insert(idx);
                continue;
            }
        }
        spirv_inst_input_ids(inst, &mut in_buf);
        for &id in &in_buf {
            live_ids.insert(id);
            if func_vars.contains(&id) {
                live_vars.insert(id);
            }
        }
    }

    // Determine whether the remaining (non-skipped) main-loop body still needs perspective
    // or linear barycentrics so the main strip loop can reuse prepass `(persp_i, persp_j)`
    // or skip barycentric setup entirely.
    let mut main_conservative = false;
    for (bi, blk) in func.blocks.iter().enumerate() {
        for (ii, inst) in blk.instructions.iter().enumerate() {
            if bi == 0
                && (plan.skip_in_entry_block.contains(&ii) || sample_by_inst.contains_key(&ii))
            {
                continue;
            }
            if inst.op == Op::FunctionCall {
                main_conservative = true;
                break;
            }
            if inst.op == Op::ExtInst
                && inst.operands.len() >= 4
                && Some(inst.operands[2]) == spv.glsl_std_450_id
                && matches!(
                    GlslStd450Op::from_u32(inst.operands[3]),
                    Some(
                        GlslStd450Op::InterpolateAtCentroid
                            | GlslStd450Op::InterpolateAtSample
                            | GlslStd450Op::InterpolateAtOffset
                    )
                )
            {
                main_conservative = true;
                break;
            }
        }
        if main_conservative {
            break;
        }
    }
    if main_conservative {
        plan.main_conservative = true;
        plan.main_needs_persp = true;
        plan.main_needs_linear_bary = true;
    } else {
        let mut main_info = FsStaticInfo::default();
        let mut main_slot_map: HashMap<usize, (bool, bool)> = HashMap::new();
        for gv in spv.global_vars.values() {
            if gv.storage_class != StorageClass::Input || !live_ids.contains(&gv.id) {
                continue;
            }
            if let Some(bi) = gv.decorations.builtin {
                if matches!(bi, BuiltIn::ClipDistance | BuiltIn::CullDistance) {
                    let base = if bi == BuiltIn::ClipDistance {
                        CLIP_DIST_VARYING_BASE
                    } else {
                        CULL_DIST_VARYING_BASE
                    };
                    let arr_len = match spv.types.get(&gv.pointee_ty) {
                        Some(SpirvType::Array { len_const_id, .. }) => {
                            match spv.consts.get(len_const_id) {
                                Some(SpirvConst::Scalar { bits, .. }) => {
                                    (*bits as u32).clamp(1, 8) as usize
                                }
                                _ => 8,
                            }
                        }
                        _ => 1,
                    };
                    main_info.uses_smooth_varyings = true;
                    for c in 0..arr_len {
                        main_slot_map.entry(base + c).or_insert((false, false));
                    }
                }
                continue;
            }
            if gv.decorations.centroid {
                main_info.uses_centroid_interp = true;
            }
            let loc = gv.decorations.location.unwrap_or(0) as usize;
            let comp = gv.decorations.component.unwrap_or(0) as usize;
            let base_slot = loc * 4 + comp;
            collect_fs_input_slots(
                spv,
                gv.pointee_ty,
                base_slot,
                gv.decorations.flat,
                gv.decorations.no_perspective,
                &mut main_info,
                &mut main_slot_map,
            );
        }
        plan.main_needs_persp = main_info.uses_smooth_varyings;
        plan.main_needs_linear_bary =
            main_info.uses_nopersp_varyings || main_info.uses_centroid_interp;
        let mut smooth: Vec<usize> = main_slot_map
            .into_iter()
            .filter_map(|(slot, (flat, nopersp))| (!flat && !nopersp).then_some(slot))
            .collect();
        smooth.sort_unstable();
        plan.main_smooth_slots = smooth;
    }

    plan
}

pub(super) fn analyze_fragment_shader(spv: &SpirvModule, entry_func_id: u32) -> FsStaticInfo {
    let mut info = FsStaticInfo::default();
    let mut referenced_ids: HashSet<u32> = HashSet::new();
    let mut buf_ptr_ids: HashSet<u32> = HashSet::new();

    // Only inspect functions transitively reachable from the fragment entry point so dead/inlined
    // callees never pollute `needs_live_mask`, `has_mem_writes`, or pulled input slots.
    let mut reachable_funcs: Vec<u32> = Vec::new();
    let mut seen_funcs: HashSet<u32> = HashSet::new();
    let mut fstack = vec![entry_func_id];
    while let Some(fid) = fstack.pop() {
        if !seen_funcs.insert(fid) {
            continue;
        }
        if let Some(f) = spv.functions.get(&fid) {
            reachable_funcs.push(fid);
            for blk in &f.blocks {
                for inst in &blk.instructions {
                    if inst.op == Op::FunctionCall {
                        if let Some(&cid) = inst.operands.get(2) {
                            fstack.push(cid);
                        }
                    }
                }
            }
        }
    }

    let is_observable_write_sc = |sc: StorageClass| {
        matches!(
            sc,
            StorageClass::PhysicalStorageBuffer
                | StorageClass::StorageBuffer
                | StorageClass::Uniform
                | StorageClass::Image
                | StorageClass::AtomicCounter
                | StorageClass::Workgroup
                | StorageClass::CrossWorkgroup
                | StorageClass::Generic
        )
    };

    for gv in spv.global_vars.values() {
        if is_observable_write_sc(gv.storage_class) {
            buf_ptr_ids.insert(gv.id);
        }
    }

    for ty in spv.types.values() {
        if let SpirvType::Image { dim, .. } = ty {
            if *dim == 6 {
                info.uses_subpass_data = true;
            }
        }
    }

    // Collect referenced IDs and detect discard/atomics/image-writes.
    for &fid in &reachable_funcs {
        let f = &spv.functions[&fid];
        for blk in &f.blocks {
            if matches!(blk.terminator, BlockTerminator::Kill) {
                info.needs_live_mask = true;
            }
            for inst in &blk.instructions {
                for &op in &inst.operands {
                    referenced_ids.insert(op);
                }
                match inst.op {
                    Op::DemoteToHelperInvocation => {
                        info.needs_live_mask = true;
                    }
                    Op::IsHelperInvocationEXT => {
                        info.needs_live_mask = true;
                        info.reads_helper_invocation = true;
                    }
                    // `OpCopyMemorySized` never targets Function, Private or Output memory (it fails
                    // to compile), so unlike `OpStore` it needs no pointer provenance.
                    Op::ImageWrite
                    | Op::CopyMemorySized
                    | Op::AtomicLoad
                    | Op::AtomicStore
                    | Op::AtomicExchange
                    | Op::AtomicCompareExchange
                    | Op::AtomicCompareExchangeWeak
                    | Op::AtomicIIncrement
                    | Op::AtomicIDecrement
                    | Op::AtomicIAdd
                    | Op::AtomicFAddEXT
                    | Op::AtomicISub
                    | Op::AtomicSMin
                    | Op::AtomicUMin
                    | Op::AtomicSMax
                    | Op::AtomicUMax
                    | Op::AtomicAnd
                    | Op::AtomicOr
                    | Op::AtomicXor => {
                        info.needs_live_mask = true;
                        info.has_mem_writes = true;
                    }
                    Op::ConvertUToPtr => {
                        if let Some(rid) = inst.result_id {
                            buf_ptr_ids.insert(rid);
                        }
                    }
                    Op::ExtInst => {
                        if inst.operands.len() >= 4 && Some(inst.operands[2]) == spv.glsl_std_450_id
                        {
                            match GlslStd450Op::from_u32(inst.operands[3]) {
                                Some(GlslStd450Op::InterpolateAtCentroid) => {
                                    info.uses_centroid_interp = true;
                                    info.uses_interp_at = true;
                                }
                                Some(
                                    GlslStd450Op::InterpolateAtSample
                                    | GlslStd450Op::InterpolateAtOffset,
                                ) => {
                                    info.uses_interp_at = true;
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {
                        if matches!(inst.op as u32, 333..=366 | 4431 | 5110 | 5111 | 5296) {
                            info.uses_subgroup_ops = true;
                        }
                    }
                }
            }
        }
    }

    // Propagate buffer pointer provenance to detect SSBO/BDA writes without false positives on read-only UBOs.
    // Seed by pointer type as well as provenance: provenance breaks when a pointer is stored
    // to a function-local variable and loaded back, or returned from a function call, which
    // left `OpStore`/`OpCopyMemory` through a loaded legacy `BufferBlock` pointer (storage
    // class `Uniform`) unclassified, so helper lanes wrote and early fragment tests stayed on.
    // A writable `Uniform` pointer is a `BufferBlock` (stores to a uniform block are invalid),
    // `Image`/`AtomicCounter`/`Workgroup`/`CrossWorkgroup` stores are observable, and
    // `Generic` may alias observable storage. `Function`/`Private`/`Output` stay excluded.
    if !info.has_mem_writes {
        for &fid in &reachable_funcs {
            let f = &spv.functions[&fid];
            for blk in &f.blocks {
                for inst in &blk.instructions {
                    if let (Some(rid), Some(rt)) = (inst.result_id, inst.result_type) {
                        if matches!(
                            spv.types.get(&rt),
                            Some(SpirvType::Pointer { storage_class, .. })
                                if is_observable_write_sc(*storage_class)
                        ) {
                            buf_ptr_ids.insert(rid);
                        }
                    }
                }
            }
        }
    }
    if !info.has_mem_writes && !buf_ptr_ids.is_empty() {
        let mut changed = true;
        while changed {
            changed = false;
            for &fid in &reachable_funcs {
                let f = &spv.functions[&fid];
                for blk in &f.blocks {
                    for inst in &blk.instructions {
                        match inst.op {
                            Op::AccessChain
                            | Op::InBoundsAccessChain
                            | Op::PtrAccessChain
                            | Op::InBoundsPtrAccessChain
                            | Op::CopyObject
                            | Op::Select
                            | Op::Phi
                            | Op::ExpectKHR
                            | Op::SDot
                            | Op::UDot
                            | Op::SUDot
                            | Op::PtrEqual
                            | Op::PtrNotEqual
                            | Op::PtrDiff
                            | Op::Bitcast => {
                                if let Some(rid) = inst.result_id {
                                    if !buf_ptr_ids.contains(&rid)
                                        && inst.operands.iter().any(|op| buf_ptr_ids.contains(op))
                                    {
                                        buf_ptr_ids.insert(rid);
                                        changed = true;
                                    }
                                }
                            }
                            Op::Store | Op::CopyMemory => {
                                if inst
                                    .operands
                                    .first()
                                    .is_some_and(|ptr_id| buf_ptr_ids.contains(ptr_id))
                                {
                                    info.needs_live_mask = true;
                                    info.has_mem_writes = true;
                                }
                            }
                            Op::ExtInst
                                if ext_inst_out_ptr(spv, inst)
                                    .is_some_and(|p| buf_ptr_ids.contains(&p)) =>
                            {
                                info.needs_live_mask = true;
                                info.has_mem_writes = true;
                            }
                            Op::FunctionCall
                                if inst
                                    .operands
                                    .iter()
                                    .skip(3)
                                    .any(|op| buf_ptr_ids.contains(op)) =>
                            {
                                info.needs_live_mask = true;
                                info.has_mem_writes = true;
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    let mut fs_input_ptrs: HashSet<u32> = spv
        .global_vars
        .values()
        .filter(|gv| gv.storage_class == StorageClass::Input && gv.decorations.builtin.is_none())
        .map(|gv| gv.id)
        .collect();
    // Also seed helper function parameters typed as `Pointer<Input, _>` so dynamic
    // `OpAccessChain` inside an inlined helper disables `FastPerspNoDepth` barycentric skipping.
    for &fid in &reachable_funcs {
        let f = &spv.functions[&fid];
        for &(param_ty, param_id) in &f.params {
            if matches!(
                spv.types.get(&param_ty),
                Some(SpirvType::Pointer {
                    storage_class: StorageClass::Input,
                    ..
                })
            ) {
                fs_input_ptrs.insert(param_id);
            }
        }
    }
    if !fs_input_ptrs.is_empty() {
        let mut changed = true;
        while changed {
            changed = false;
            for &fid in &reachable_funcs {
                let f = &spv.functions[&fid];
                for blk in &f.blocks {
                    for inst in &blk.instructions {
                        if matches!(
                            inst.op,
                            Op::AccessChain | Op::InBoundsAccessChain | Op::CopyObject
                        ) {
                            if let (Some(rid), Some(&base)) = (inst.result_id, inst.operands.get(2))
                            {
                                if fs_input_ptrs.contains(&base) {
                                    if fs_input_ptrs.insert(rid) {
                                        changed = true;
                                    }
                                    if inst.op != Op::CopyObject
                                        && inst
                                            .operands
                                            .iter()
                                            .skip(3)
                                            .any(|idx| !spv.consts.contains_key(idx))
                                    {
                                        info.uses_dynamic_fs_input = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Output globals with SPIR-V `OpVariable` initializers belonging to this entry point's
    // interface are implicitly written at invocation entry (e.g. `FragStencilRefEXT`, `FragDepth`).
    // Vulkan §26.5 also requires `SampleId` / `SamplePosition` declared in the entry point's
    // interface to enable per-sample shading even when unreferenced by live instructions.
    let ep_iface: Option<&[u32]> = spv
        .entry_points
        .iter()
        .find(|ep| ep.func_id == entry_func_id)
        .map(|ep| ep.interface_vars.as_slice());
    for gv in spv.global_vars.values() {
        let in_iface = ep_iface.is_none_or(|iface| iface.is_empty() || iface.contains(&gv.id));
        if !in_iface {
            continue;
        }
        if (gv.storage_class == StorageClass::Output && gv.initializer.is_some())
            || (gv.storage_class == StorageClass::Input
                && matches!(
                    gv.decorations.builtin,
                    Some(BuiltIn::SampleId | BuiltIn::SamplePosition)
                )
                && ep_iface.is_some_and(|iface| iface.contains(&gv.id)))
        {
            referenced_ids.insert(gv.id);
        }
    }

    let mut slot_map: HashMap<usize, (bool, bool)> = HashMap::new();
    for gv in spv.global_vars.values() {
        if !referenced_ids.contains(&gv.id) {
            continue;
        }
        if let Some(bi) = gv.decorations.builtin {
            match bi {
                BuiltIn::FragCoord => info.uses_frag_coord = true,
                BuiltIn::PointCoord => info.uses_point_coord = true,
                BuiltIn::FrontFacing => info.uses_front_facing = true,
                BuiltIn::PrimitiveId => info.uses_prim_id = true,
                BuiltIn::Layer => info.uses_layer = true,
                BuiltIn::ViewportIndex => info.uses_viewport_index = true,
                BuiltIn::FragDepth => info.writes_frag_depth = true,
                BuiltIn::FragStencilRefEXT => info.writes_stencil_ref = true,
                BuiltIn::HelperInvocation => {
                    info.needs_live_mask = true;
                    info.reads_helper_invocation = true;
                }
                BuiltIn::SampleId => info.uses_sample_id = true,
                BuiltIn::SamplePosition => info.uses_sample_pos = true,
                BuiltIn::SampleMask => {
                    if gv.storage_class == StorageClass::Output {
                        info.writes_sample_mask = true;
                    } else {
                        info.uses_sample_mask_in = true;
                    }
                }
                BuiltIn::ClipDistance | BuiltIn::CullDistance
                    if gv.storage_class == StorageClass::Input =>
                {
                    let base = if bi == BuiltIn::ClipDistance {
                        CLIP_DIST_VARYING_BASE
                    } else {
                        CULL_DIST_VARYING_BASE
                    };
                    let arr_len = match spv.types.get(&gv.pointee_ty) {
                        Some(SpirvType::Array { len_const_id, .. }) => {
                            match spv.consts.get(len_const_id) {
                                Some(SpirvConst::Scalar { bits, .. }) => {
                                    (*bits as u32).clamp(1, 8) as usize
                                }
                                _ => 8,
                            }
                        }
                        _ => 1,
                    };
                    info.uses_smooth_varyings = true;
                    for c in 0..arr_len {
                        slot_map.entry(base + c).or_insert((false, false));
                    }
                }
                _ => {}
            }
            continue;
        }
        if gv.storage_class == StorageClass::Input {
            let loc = gv.decorations.location.unwrap_or(0) as usize;
            let comp = gv.decorations.component.unwrap_or(0) as usize;
            let base_slot = loc * 4 + comp;
            let flat = gv.decorations.flat;
            let no_persp = gv.decorations.no_perspective;
            if gv.decorations.centroid {
                info.uses_centroid_interp = true;
            }
            if gv.decorations.sample {
                info.uses_sample_interp = true;
            }
            collect_fs_input_slots(
                spv,
                gv.pointee_ty,
                base_slot,
                flat,
                no_persp,
                &mut info,
                &mut slot_map,
            );
        }
    }

    let mut pulled: Vec<(usize, bool, bool)> = slot_map
        .into_iter()
        .map(|(slot, (flat, nopersp))| (slot, flat, nopersp))
        .collect();
    pulled.sort_unstable_by_key(|&(slot, _, _)| slot);
    info.pulled_input_slots = pulled;

    // Large ALU-bound fragment shaders gain negligible benefit from specialized
    // affine/perspective no-depth variants while paying 3x compile time, peak RSS,
    // and executable slab footprint. Keep 3-variant specialization for small/medium
    // rasterized shaders (<= 800 reachable SPIR-V instructions).
    const MAX_FAST_VARIANT_INSTS: usize = 800;
    let reachable_insts: usize = reachable_funcs
        .iter()
        .map(|fid| {
            spv.functions[fid]
                .blocks
                .iter()
                .map(|b| b.instructions.len())
                .sum::<usize>()
        })
        .sum();

    info.can_compile_fast_variant = reachable_insts <= MAX_FAST_VARIANT_INSTS
        && !info.uses_frag_coord
        && !info.uses_point_coord
        && !info.uses_subpass_data
        && !info.uses_dynamic_fs_input
        && !info.writes_frag_depth
        && !info.needs_live_mask
        && !info.uses_sample_id
        && !info.uses_sample_pos
        && !info.uses_sample_mask_in
        && !info.writes_sample_mask
        && !info.writes_stencil_ref
        && !info.uses_sample_interp
        && !info.uses_interp_at
        && !info.has_oob_input_slot;

    // Verify if `gl_SampleID` is consumed EXCLUSIVELY as the `Sample` operand of `OpImageRead`
    // on `Dim::SubpassData` images (e.g. `wboit_resolve_msaa` / `mboit_resolve_msaa`).
    if info.uses_sample_id
        && info.uses_subpass_data
        && !info.uses_sample_pos
        && !info.uses_sample_interp
        && !info.uses_sample_mask_in
        && !info.writes_sample_mask
        && !info.has_mem_writes
        && !info.uses_interp_at
    {
        let sample_id_vars: HashSet<u32> = spv
            .global_vars
            .values()
            .filter(|gv| gv.decorations.builtin == Some(BuiltIn::SampleId))
            .map(|gv| gv.id)
            .collect();
        let has_member_sample_id = spv
            .member_builtins
            .values()
            .any(|&bi| bi == BuiltIn::SampleId);
        if !sample_id_vars.is_empty() && !has_member_sample_id {
            let mut val_types: HashMap<u32, u32> = HashMap::new();
            let mut sample_id_vals: HashSet<u32> = HashSet::new();
            let mut ok = true;
            for &fid in &reachable_funcs {
                let f = &spv.functions[&fid];
                for blk in &f.blocks {
                    for inst in &blk.instructions {
                        if let (Some(rid), Some(rt)) = (inst.result_id, inst.result_type) {
                            val_types.insert(rid, rt);
                        }
                        if inst.op == Op::Load {
                            if let (Some(rid), Some(&ptr_id)) =
                                (inst.result_id, inst.operands.get(2))
                            {
                                if sample_id_vars.contains(&ptr_id) {
                                    sample_id_vals.insert(rid);
                                }
                            }
                        } else if inst
                            .operands
                            .iter()
                            .skip(
                                usize::from(inst.result_type.is_some())
                                    + usize::from(inst.result_id.is_some()),
                            )
                            .any(|op| sample_id_vars.contains(op))
                        {
                            ok = false;
                        }
                    }
                }
            }
            if ok && !sample_id_vals.is_empty() {
                let mut changed = true;
                while changed {
                    changed = false;
                    for &fid in &reachable_funcs {
                        let f = &spv.functions[&fid];
                        for blk in &f.blocks {
                            for inst in &blk.instructions {
                                if inst.op == Op::CopyObject {
                                    if let (Some(rid), Some(&src)) =
                                        (inst.result_id, inst.operands.get(2))
                                    {
                                        if sample_id_vals.contains(&src)
                                            && sample_id_vals.insert(rid)
                                        {
                                            changed = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                'verify: for &fid in &reachable_funcs {
                    let f = &spv.functions[&fid];
                    for blk in &f.blocks {
                        match &blk.terminator {
                            BlockTerminator::BranchConditional { cond_id, .. }
                                if sample_id_vals.contains(cond_id) =>
                            {
                                ok = false;
                                break 'verify;
                            }
                            BlockTerminator::Switch { selector_id, .. }
                                if sample_id_vals.contains(selector_id) =>
                            {
                                ok = false;
                                break 'verify;
                            }
                            BlockTerminator::ReturnValue(v) if sample_id_vals.contains(v) => {
                                ok = false;
                                break 'verify;
                            }
                            _ => {}
                        }
                        for inst in &blk.instructions {
                            let skip = usize::from(inst.result_type.is_some())
                                + usize::from(inst.result_id.is_some());
                            if !inst.operands[skip..]
                                .iter()
                                .any(|op| sample_id_vals.contains(op))
                            {
                                continue;
                            }
                            if inst.op == Op::CopyObject {
                                continue;
                            }
                            if inst.op == Op::ImageRead && inst.operands.len() >= 6 {
                                let img_id = inst.operands[2];
                                let coord_id = inst.operands[3];
                                let is_subpass_img = val_types
                                    .get(&img_id)
                                    .and_then(|ty| spv.types.get(ty))
                                    .is_some_and(|t| matches!(t, SpirvType::Image { dim: 6, .. }));
                                if !is_subpass_img
                                    || sample_id_vals.contains(&img_id)
                                    || sample_id_vals.contains(&coord_id)
                                {
                                    ok = false;
                                    break 'verify;
                                }
                                let mask = inst.operands[4];
                                let mut cursor = 5usize;
                                let mut sample_pos: Option<usize> = None;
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
                                if (mask & 0x0040) != 0 && cursor < inst.operands.len() {
                                    sample_pos = Some(cursor);
                                }
                                let only_at_sample = sample_pos.is_some_and(|sp| {
                                    inst.operands[5..].iter().enumerate().all(|(i, op)| {
                                        !sample_id_vals.contains(op) || (5 + i) == sp
                                    })
                                });
                                if !only_at_sample {
                                    ok = false;
                                    break 'verify;
                                }
                                continue;
                            }
                            ok = false;
                            break 'verify;
                        }
                    }
                }
                info.sample_id_only_for_subpass_load = ok;
            }
        }
    }
    info
}

/// Per-function SSA lowering plan computed in O(N) before Cranelift IR emission.
///
/// `direct_ok_ids` is a **fail-closed allowlist**: any SPIR-V result ID NOT in
/// `direct_ok_ids` falls back to Cranelift `Variable`s via `SSABuilder`.
/// `loop_escaping_ids` tracks the exact subset of non-Phi definitions inside any
/// loop (header, body, or continue block) read outside their enclosing loop —
/// the defs needing outermost `pre_init_blk` zero-initialization and
/// `exec_mask_var` lane-blending so exited lanes preserve their last-active values.
#[derive(Default, Clone)]
pub(super) struct FuncSsaPlan {
    pub(super) direct_ok_ids: HashSet<u32>,
    pub(super) loop_escaping_ids: HashSet<u32>,
}

/// Classify every SPIR-V SSA definition in `func` as either direct-`Value`-eligible
/// (strictly dominating every use in VROOOM's predicated SIMD4 Cranelift CFG) or
/// requiring a Cranelift `Variable`, and identify loop-header defs escaping their loop.
pub(super) fn classify_func_ssa(
    spv: &SpirvModule,
    func: &SpirvFunction,
    has_barrier_coroutine: bool,
    has_cross_strip_subgroup_ops: bool,
) -> FuncSsaPlan {
    if func.blocks.is_empty() {
        return FuncSsaPlan::default();
    }

    let func_has_barriers = has_barrier_coroutine
        && (count_barriers_in_func(spv, func, 0) > 0
            || (has_cross_strip_subgroup_ops && func_has_cross_strip_subgroup_ops(spv, func, 0)));

    let blocks_by_label: HashMap<u32, &SpirvBlock> =
        func.blocks.iter().map(|b| (b.label_id, b)).collect();

    let mut all_def_ids: HashSet<u32> = HashSet::new();
    let mut phi_ids: HashSet<u32> = HashSet::new();
    for &(_, pid) in &func.params {
        all_def_ids.insert(pid);
    }
    for blk in &func.blocks {
        for inst in &blk.instructions {
            if let Some(rid) = inst.result_id {
                all_def_ids.insert(rid);
                if inst.op == Op::Phi {
                    phi_ids.insert(rid);
                }
            }
        }
    }

    #[derive(Clone)]
    struct DefSite {
        path: Vec<(u32, u32)>,
        seq: u32,
        bar_epoch: u32,
        enclosing_loop: Option<u32>,
    }

    #[derive(Copy, Clone)]
    struct WalkLoopCtx {
        header_label: u32,
        merge_label: u32,
        continue_label: u32,
    }

    struct WalkSwitchCtx {
        merge_label: u32,
        targets: HashSet<u32>,
    }

    struct SsaClassifier<'m> {
        spv: &'m SpirvModule,
        blocks_by_label: HashMap<u32, &'m SpirvBlock>,
        all_def_ids: HashSet<u32>,
        phi_ids: HashSet<u32>,
        func_has_barriers: bool,
        has_cross_strip_subgroup_ops: bool,
        callee_has_barriers_cache: HashMap<u32, bool>,

        path: Vec<(u32, u32)>,
        loop_stack: Vec<u32>,
        bar_epoch: u32,
        seq: u32,
        region_depth: u32,
        emitted_blocks: u32,
        active: HashSet<u32>,
        visit_count: HashMap<u32, u32>,
        visited_phi_edges: HashSet<(u32, u32)>,
        id_slots: Vec<usize>,

        def_site: HashMap<u32, DefSite>,
        disqualified: HashSet<u32>,
        used_before_def: HashSet<u32>,
        all_loop_defs: HashSet<u32>,
        loop_escaping: HashSet<u32>,
        aborted: bool,
    }

    impl<'m> SsaClassifier<'m> {
        fn callee_has_barriers(&mut self, callee_id: u32) -> bool {
            if !self.func_has_barriers {
                return false;
            }
            if let Some(&cached) = self.callee_has_barriers_cache.get(&callee_id) {
                return cached;
            }
            let has = self.spv.functions.get(&callee_id).is_some_and(|callee| {
                count_barriers_in_func(self.spv, callee, 0) > 0
                    || (self.has_cross_strip_subgroup_ops
                        && func_has_cross_strip_subgroup_ops(self.spv, callee, 0))
            });
            self.callee_has_barriers_cache.insert(callee_id, has);
            has
        }

        fn inst_splits_barrier_epoch(&mut self, inst: &SpirvInst) -> bool {
            if !self.func_has_barriers {
                return false;
            }
            if inst.op == Op::ControlBarrier
                && is_workgroup_control_barrier(self.spv, &inst.operands)
            {
                return true;
            }
            if self.has_cross_strip_subgroup_ops && is_cross_strip_subgroup_inst(self.spv, inst) {
                return true;
            }
            if inst.op == Op::FunctionCall && inst.operands.len() >= 3 {
                return self.callee_has_barriers(inst.operands[2]);
            }
            false
        }

        fn record_use(&mut self, id: u32) {
            if !self.all_def_ids.contains(&id) || self.phi_ids.contains(&id) {
                return;
            }
            if let Some(ds) = self.def_site.get(&id) {
                let epoch_ok = !self.func_has_barriers || ds.bar_epoch == self.bar_epoch;
                let path_ok =
                    ds.path.len() <= self.path.len() && self.path[..ds.path.len()] == ds.path[..];
                let seq_ok = ds.path.len() < self.path.len() || ds.seq < self.seq;
                if !(epoch_ok && path_ok && seq_ok) {
                    self.disqualified.insert(id);
                }
                if let Some(hdr_lbl) = ds.enclosing_loop {
                    if !self.loop_stack.contains(&hdr_lbl) {
                        self.loop_escaping.insert(id);
                        self.disqualified.insert(id);
                    }
                }
            } else {
                self.disqualified.insert(id);
                self.used_before_def.insert(id);
            }
        }

        fn record_inst_uses(&mut self, inst: &SpirvInst) {
            self.seq = self.seq.saturating_add(1);
            if spirv_inst_id_operand_indices(inst, &mut self.id_slots) {
                let n = self.id_slots.len();
                for i in 0..n {
                    let slot = self.id_slots[i];
                    self.record_use(inst.operands[slot]);
                }
            } else {
                let start =
                    usize::from(inst.result_type.is_some()) + usize::from(inst.result_id.is_some());
                for &op in &inst.operands[start..] {
                    self.record_use(op);
                }
            }
        }

        fn record_inst_def(&mut self, inst: &SpirvInst, enclosing_loop: Option<u32>) {
            let Some(rid) = inst.result_id else {
                return;
            };
            if self.phi_ids.contains(&rid) {
                return;
            }
            self.seq = self.seq.saturating_add(1);
            if enclosing_loop.is_some() {
                self.all_loop_defs.insert(rid);
            }
            if self.used_before_def.contains(&rid) {
                self.disqualified.insert(rid);
                if enclosing_loop.is_some() {
                    self.loop_escaping.insert(rid);
                }
            }
            if self.def_site.contains_key(&rid) {
                self.disqualified.insert(rid);
                if enclosing_loop.is_some() {
                    self.loop_escaping.insert(rid);
                }
            } else {
                self.def_site.insert(
                    rid,
                    DefSite {
                        path: self.path.clone(),
                        seq: self.seq,
                        bar_epoch: self.bar_epoch,
                        enclosing_loop,
                    },
                );
            }
        }

        fn record_target_phi_uses(&mut self, from_label: u32, target_label: u32) {
            self.visited_phi_edges.insert((from_label, target_label));
            let Some(&target_blk) = self.blocks_by_label.get(&target_label) else {
                return;
            };
            self.seq = self.seq.saturating_add(1);
            for inst in &target_blk.instructions {
                if inst.op != Op::Phi {
                    break;
                }
                let mut i = 2;
                while i + 1 < inst.operands.len() {
                    let val_id = inst.operands[i];
                    let pred_lbl = inst.operands[i + 1];
                    if pred_lbl == from_label {
                        self.record_use(val_id);
                    }
                    i += 2;
                }
            }
        }

        fn find_switch_fallthrough(
            &self,
            start: u32,
            merge_block: u32,
            target_set: &HashSet<u32>,
        ) -> Option<u32> {
            let mut cur = start;
            for _ in 0..256 {
                let &blk = self.blocks_by_label.get(&cur)?;
                match blk.merge {
                    Some(MergeInfo::Selection { merge_block: m })
                    | Some(MergeInfo::Loop { merge_block: m, .. }) => {
                        if m == merge_block {
                            return None;
                        }
                        if m != start && target_set.contains(&m) {
                            return Some(m);
                        }
                        cur = m;
                    }
                    None => match &blk.terminator {
                        BlockTerminator::Branch(t) => {
                            if *t == merge_block {
                                return None;
                            }
                            if *t != start && target_set.contains(t) {
                                return Some(*t);
                            }
                            cur = *t;
                        }
                        _ => return None,
                    },
                }
            }
            None
        }

        fn walk_branch_arm(
            &mut self,
            arm_block: u32,
            stop_target: Option<u32>,
            loop_ctx: Option<WalkLoopCtx>,
            switch_ctx: Option<&WalkSwitchCtx>,
        ) {
            if let Some(sc) = switch_ctx {
                if arm_block == sc.merge_label || sc.targets.contains(&arm_block) {
                    return;
                }
            }
            if let Some(lc) = loop_ctx {
                if arm_block == lc.continue_label || arm_block == lc.merge_label {
                    return;
                }
            }
            if Some(arm_block) == stop_target {
                return;
            }
            self.walk_region(arm_block, stop_target, loop_ctx, switch_ctx);
        }

        fn walk_loop_branch(
            &mut self,
            from_label: u32,
            cond_id: u32,
            true_block: u32,
            false_block: u32,
            lc: WalkLoopCtx,
        ) {
            self.seq = self.seq.saturating_add(1);
            self.record_use(cond_id);
            let stay_blk = if false_block == lc.merge_label {
                true_block
            } else if true_block == lc.merge_label {
                false_block
            } else {
                self.aborted = true;
                return;
            };
            self.record_target_phi_uses(from_label, lc.merge_label);
            if self.func_has_barriers && self.has_cross_strip_subgroup_ops {
                self.bar_epoch = self.bar_epoch.saturating_add(1);
            }
            self.path.push((from_label, 1));
            self.record_target_phi_uses(from_label, stay_blk);
            if stay_blk != lc.continue_label && stay_blk != lc.header_label {
                self.walk_region(stay_blk, Some(lc.merge_label), Some(lc), None);
            }
            self.path.pop();
        }

        fn walk_region(
            &mut self,
            start_label: u32,
            stop_label: Option<u32>,
            loop_ctx: Option<WalkLoopCtx>,
            switch_ctx: Option<&WalkSwitchCtx>,
        ) {
            const MAX_REGION_DEPTH: u32 = 128;
            if self.aborted || self.region_depth >= MAX_REGION_DEPTH {
                self.aborted = true;
                return;
            }
            self.region_depth += 1;
            let mut entered: Vec<u32> = Vec::new();
            self.walk_region_inner(start_label, stop_label, loop_ctx, switch_ctx, &mut entered);
            for lbl in entered {
                self.active.remove(&lbl);
            }
            self.region_depth -= 1;
        }

        fn walk_region_inner(
            &mut self,
            start_label: u32,
            stop_label: Option<u32>,
            loop_ctx: Option<WalkLoopCtx>,
            switch_ctx: Option<&WalkSwitchCtx>,
            entered: &mut Vec<u32>,
        ) {
            let mut cur_label = start_label;
            loop {
                if self.aborted || Some(cur_label) == stop_label {
                    return;
                }
                const MAX_EMITTED_BLOCKS: u32 = 16_384;
                self.emitted_blocks = self.emitted_blocks.saturating_add(1);
                if self.emitted_blocks > MAX_EMITTED_BLOCKS || !self.active.insert(cur_label) {
                    self.aborted = true;
                    return;
                }
                entered.push(cur_label);
                *self.visit_count.entry(cur_label).or_insert(0) += 1;
                let Some(&blk) = self.blocks_by_label.get(&cur_label) else {
                    self.aborted = true;
                    return;
                };

                let is_loop_hdr = matches!(blk.merge, Some(MergeInfo::Loop { .. }));
                if !is_loop_hdr {
                    let enclosing_loop = self.loop_stack.last().copied();
                    for inst in &blk.instructions {
                        if inst.op == Op::Phi {
                            continue;
                        }
                        self.record_inst_uses(inst);
                        if self.inst_splits_barrier_epoch(inst) {
                            self.bar_epoch = self.bar_epoch.saturating_add(1);
                        }
                        self.record_inst_def(inst, enclosing_loop);
                    }
                }

                match (blk.merge, &blk.terminator) {
                    (
                        Some(MergeInfo::Selection { merge_block }),
                        BlockTerminator::BranchConditional {
                            cond_id,
                            true_block,
                            false_block,
                        },
                    ) => {
                        let entry_epoch = self.bar_epoch;
                        self.seq = self.seq.saturating_add(1);
                        self.record_use(*cond_id);
                        if self.func_has_barriers && self.has_cross_strip_subgroup_ops {
                            self.bar_epoch = self.bar_epoch.saturating_add(1);
                        }
                        self.path.push((cur_label, 1));
                        self.record_target_phi_uses(cur_label, *true_block);
                        self.walk_branch_arm(*true_block, Some(merge_block), loop_ctx, switch_ctx);
                        self.path.pop();

                        self.path.push((cur_label, 2));
                        self.record_target_phi_uses(cur_label, *false_block);
                        self.walk_branch_arm(*false_block, Some(merge_block), loop_ctx, switch_ctx);
                        self.path.pop();

                        if self.func_has_barriers && self.bar_epoch > entry_epoch {
                            self.bar_epoch = self.bar_epoch.saturating_add(1);
                        }
                        cur_label = merge_block;
                    }
                    (
                        Some(MergeInfo::Selection { merge_block }),
                        BlockTerminator::Switch {
                            selector_id,
                            default_block,
                            targets,
                        },
                    ) => {
                        let entry_epoch = self.bar_epoch;
                        self.seq = self.seq.saturating_add(1);
                        self.record_use(*selector_id);
                        let mut unique_order: Vec<u32> = Vec::new();
                        let mut seen: HashSet<u32> = HashSet::new();
                        for &(_, tgt) in targets {
                            if tgt != merge_block && seen.insert(tgt) {
                                unique_order.push(tgt);
                            }
                        }
                        if *default_block != merge_block && seen.insert(*default_block) {
                            unique_order.push(*default_block);
                        }
                        if targets.iter().any(|&(_, t)| t == merge_block)
                            || *default_block == merge_block
                        {
                            self.record_target_phi_uses(cur_label, merge_block);
                        }
                        let target_set: HashSet<u32> = unique_order.iter().copied().collect();
                        let mut indeg: HashMap<u32, usize> =
                            unique_order.iter().map(|&t| (t, 0usize)).collect();
                        let mut fall_edge: HashMap<u32, u32> = HashMap::new();
                        for &t in &unique_order {
                            if let Some(next_t) =
                                self.find_switch_fallthrough(t, merge_block, &target_set)
                            {
                                fall_edge.insert(t, next_t);
                                if let Some(d) = indeg.get_mut(&next_t) {
                                    *d += 1;
                                }
                            }
                        }
                        let mut ordered: Vec<u32> = Vec::with_capacity(unique_order.len());
                        let mut emitted_set: HashSet<u32> = HashSet::new();
                        while ordered.len() < unique_order.len() {
                            let pick = unique_order
                                .iter()
                                .copied()
                                .find(|t| !emitted_set.contains(t) && indeg[t] == 0)
                                .or_else(|| {
                                    unique_order
                                        .iter()
                                        .copied()
                                        .find(|t| !emitted_set.contains(t))
                                });
                            let Some(t) = pick else {
                                break;
                            };
                            ordered.push(t);
                            emitted_set.insert(t);
                            if let Some(&next_t) = fall_edge.get(&t) {
                                if let Some(d) = indeg.get_mut(&next_t) {
                                    *d = d.saturating_sub(1);
                                }
                            }
                        }
                        let inner_sw = WalkSwitchCtx {
                            merge_label: merge_block,
                            targets: target_set,
                        };
                        for (idx, &tgt) in ordered.iter().enumerate() {
                            if self.func_has_barriers && self.has_cross_strip_subgroup_ops {
                                self.bar_epoch = self.bar_epoch.saturating_add(1);
                            }
                            self.path.push((cur_label, (idx as u32) + 1));
                            self.record_target_phi_uses(cur_label, tgt);
                            self.walk_region(tgt, Some(merge_block), loop_ctx, Some(&inner_sw));
                            self.path.pop();
                        }
                        if self.func_has_barriers && self.bar_epoch > entry_epoch {
                            self.bar_epoch = self.bar_epoch.saturating_add(1);
                        }
                        cur_label = merge_block;
                    }
                    (
                        Some(MergeInfo::Loop {
                            merge_block,
                            continue_block,
                        }),
                        term,
                    ) => {
                        if self.func_has_barriers {
                            self.bar_epoch = self.bar_epoch.saturating_add(1);
                        }
                        let entry_epoch = self.bar_epoch;
                        let inner_lc = WalkLoopCtx {
                            header_label: cur_label,
                            merge_label: merge_block,
                            continue_label: continue_block,
                        };
                        self.loop_stack.push(cur_label);
                        self.path.push((cur_label, 0));
                        for inst in &blk.instructions {
                            if inst.op == Op::Phi {
                                continue;
                            }
                            self.record_inst_uses(inst);
                            if self.inst_splits_barrier_epoch(inst) {
                                self.bar_epoch = self.bar_epoch.saturating_add(1);
                            }
                            self.record_inst_def(inst, Some(cur_label));
                        }
                        match term {
                            BlockTerminator::Branch(target) => {
                                self.record_target_phi_uses(cur_label, *target);
                                if *target != continue_block && *target != merge_block {
                                    self.path.push((cur_label, 1));
                                    self.walk_region(
                                        *target,
                                        Some(merge_block),
                                        Some(inner_lc),
                                        None,
                                    );
                                    self.path.pop();
                                }
                            }
                            BlockTerminator::BranchConditional {
                                cond_id,
                                true_block,
                                false_block,
                            } => {
                                if *true_block == merge_block || *false_block == merge_block {
                                    self.walk_loop_branch(
                                        cur_label,
                                        *cond_id,
                                        *true_block,
                                        *false_block,
                                        inner_lc,
                                    );
                                } else if *true_block == *false_block {
                                    self.seq = self.seq.saturating_add(1);
                                    self.record_use(*cond_id);
                                    self.record_target_phi_uses(cur_label, *true_block);
                                    self.path.push((cur_label, 1));
                                    self.walk_branch_arm(
                                        *true_block,
                                        Some(merge_block),
                                        Some(inner_lc),
                                        None,
                                    );
                                    self.path.pop();
                                } else {
                                    self.seq = self.seq.saturating_add(1);
                                    self.record_use(*cond_id);
                                    if self.func_has_barriers && self.has_cross_strip_subgroup_ops {
                                        self.bar_epoch = self.bar_epoch.saturating_add(1);
                                    }
                                    self.path.push((cur_label, 1));
                                    self.record_target_phi_uses(cur_label, *true_block);
                                    self.walk_branch_arm(
                                        *true_block,
                                        Some(merge_block),
                                        Some(inner_lc),
                                        None,
                                    );
                                    self.path.pop();

                                    self.path.push((cur_label, 2));
                                    self.record_target_phi_uses(cur_label, *false_block);
                                    self.walk_branch_arm(
                                        *false_block,
                                        Some(merge_block),
                                        Some(inner_lc),
                                        None,
                                    );
                                    self.path.pop();
                                }
                            }
                            _ => {
                                self.aborted = true;
                            }
                        }
                        if self.func_has_barriers && self.has_cross_strip_subgroup_ops {
                            self.bar_epoch = self.bar_epoch.saturating_add(1);
                        }
                        if continue_block != cur_label {
                            self.path.push((cur_label, 3));
                            self.walk_region(continue_block, Some(cur_label), Some(inner_lc), None);
                            self.path.pop();
                        }
                        self.path.pop();
                        self.loop_stack.pop();
                        if self.func_has_barriers && self.bar_epoch > entry_epoch {
                            self.bar_epoch = self.bar_epoch.saturating_add(1);
                        }
                        cur_label = merge_block;
                    }
                    (None, BlockTerminator::Branch(target)) => {
                        self.record_target_phi_uses(cur_label, *target);
                        if let Some(sc) = switch_ctx {
                            if *target == sc.merge_label || sc.targets.contains(target) {
                                return;
                            }
                        }
                        if let Some(lc) = loop_ctx {
                            if *target == lc.continue_label || *target == lc.merge_label {
                                return;
                            }
                        }
                        if Some(*target) == stop_label {
                            return;
                        }
                        cur_label = *target;
                    }
                    (
                        None,
                        BlockTerminator::BranchConditional {
                            cond_id,
                            true_block,
                            false_block,
                        },
                    ) => {
                        if let Some(lc) = loop_ctx {
                            if *true_block == lc.merge_label || *false_block == lc.merge_label {
                                self.walk_loop_branch(
                                    cur_label,
                                    *cond_id,
                                    *true_block,
                                    *false_block,
                                    lc,
                                );
                                return;
                            }
                            if *true_block == lc.continue_label || *false_block == lc.continue_label
                            {
                                self.seq = self.seq.saturating_add(1);
                                self.record_use(*cond_id);
                                self.record_target_phi_uses(cur_label, lc.continue_label);
                                let body_blk = if *true_block == lc.continue_label {
                                    *false_block
                                } else {
                                    *true_block
                                };
                                if self.func_has_barriers && self.has_cross_strip_subgroup_ops {
                                    self.bar_epoch = self.bar_epoch.saturating_add(1);
                                }
                                self.path.push((cur_label, 1));
                                self.record_target_phi_uses(cur_label, body_blk);
                                self.walk_branch_arm(body_blk, stop_label, loop_ctx, switch_ctx);
                                self.path.pop();
                                return;
                            }
                        }
                        let entry_epoch = self.bar_epoch;
                        self.seq = self.seq.saturating_add(1);
                        self.record_use(*cond_id);
                        if self.func_has_barriers && self.has_cross_strip_subgroup_ops {
                            self.bar_epoch = self.bar_epoch.saturating_add(1);
                        }
                        self.path.push((cur_label, 1));
                        self.record_target_phi_uses(cur_label, *true_block);
                        self.walk_branch_arm(*true_block, stop_label, loop_ctx, switch_ctx);
                        self.path.pop();

                        self.path.push((cur_label, 2));
                        self.record_target_phi_uses(cur_label, *false_block);
                        self.walk_branch_arm(*false_block, stop_label, loop_ctx, switch_ctx);
                        self.path.pop();

                        if self.func_has_barriers && self.bar_epoch > entry_epoch {
                            self.bar_epoch = self.bar_epoch.saturating_add(1);
                        }
                        return;
                    }
                    (_, BlockTerminator::ReturnValue(val_id)) => {
                        self.seq = self.seq.saturating_add(1);
                        self.record_use(*val_id);
                        return;
                    }
                    (
                        _,
                        BlockTerminator::Return
                        | BlockTerminator::Kill
                        | BlockTerminator::Unreachable,
                    ) => {
                        return;
                    }
                    _ => {
                        self.aborted = true;
                        return;
                    }
                }
            }
        }
    }

    let mut cls = SsaClassifier {
        spv,
        blocks_by_label,
        all_def_ids: all_def_ids.clone(),
        phi_ids: phi_ids.clone(),
        func_has_barriers,
        has_cross_strip_subgroup_ops,
        callee_has_barriers_cache: HashMap::new(),
        path: Vec::new(),
        loop_stack: Vec::new(),
        bar_epoch: 0,
        seq: 0,
        region_depth: 0,
        emitted_blocks: 0,
        active: HashSet::new(),
        visit_count: HashMap::new(),
        visited_phi_edges: HashSet::new(),
        id_slots: Vec::new(),
        def_site: HashMap::new(),
        disqualified: phi_ids.clone(),
        used_before_def: HashSet::new(),
        all_loop_defs: HashSet::new(),
        loop_escaping: HashSet::new(),
        aborted: false,
    };

    for &(_, pid) in &func.params {
        cls.def_site.insert(
            pid,
            DefSite {
                path: Vec::new(),
                seq: 0,
                bar_epoch: 0,
                enclosing_loop: None,
            },
        );
    }

    let start_label = func.blocks[0].label_id;
    cls.walk_region(start_label, None, None, None);

    if cls.aborted {
        let all_non_phi_defs: HashSet<u32> = all_def_ids
            .into_iter()
            .filter(|id| !phi_ids.contains(id))
            .collect();
        return FuncSsaPlan {
            direct_ok_ids: HashSet::new(),
            loop_escaping_ids: all_non_phi_defs,
        };
    }

    // Fail-closed post-walk audit: any block visited != 1 time or any unvisited OpPhi edge
    // disqualifies all affected IDs (and conservatively marks loop defs as escaping).
    for blk in &func.blocks {
        let visits = cls.visit_count.get(&blk.label_id).copied().unwrap_or(0);
        if visits != 1 {
            for inst in &blk.instructions {
                if let Some(rid) = inst.result_id {
                    cls.disqualified.insert(rid);
                    if cls.all_loop_defs.contains(&rid) {
                        cls.loop_escaping.insert(rid);
                    }
                }
                let start =
                    usize::from(inst.result_type.is_some()) + usize::from(inst.result_id.is_some());
                for &op in &inst.operands[start..] {
                    if all_def_ids.contains(&op) {
                        cls.disqualified.insert(op);
                        if cls.all_loop_defs.contains(&op) {
                            cls.loop_escaping.insert(op);
                        }
                    }
                }
            }
            match blk.terminator {
                BlockTerminator::BranchConditional { cond_id: id, .. }
                | BlockTerminator::Switch {
                    selector_id: id, ..
                }
                | BlockTerminator::ReturnValue(id)
                    if all_def_ids.contains(&id) =>
                {
                    cls.disqualified.insert(id);
                    if cls.all_loop_defs.contains(&id) {
                        cls.loop_escaping.insert(id);
                    }
                }
                _ => {}
            }
        }
        for inst in &blk.instructions {
            if inst.op != Op::Phi {
                break;
            }
            let mut i = 2;
            while i + 1 < inst.operands.len() {
                let val_id = inst.operands[i];
                let pred_lbl = inst.operands[i + 1];
                if !cls.visited_phi_edges.contains(&(pred_lbl, blk.label_id))
                    && all_def_ids.contains(&val_id)
                {
                    cls.disqualified.insert(val_id);
                    if cls.all_loop_defs.contains(&val_id) {
                        cls.loop_escaping.insert(val_id);
                    }
                }
                i += 2;
            }
        }
    }

    let direct_ok_ids: HashSet<u32> = all_def_ids
        .into_iter()
        .filter(|id| cls.def_site.contains_key(id) && !cls.disqualified.contains(id))
        .collect();

    FuncSsaPlan {
        direct_ok_ids,
        loop_escaping_ids: cls.loop_escaping,
    }
}

// ============================================================================
// Selective Cranelift Helper Outlining & Local StackSlot Classification
// ============================================================================

/// How a single SPIR-V parameter of an outlined `CallConv::Tail` Cranelift helper is passed.
#[derive(Clone, Debug)]
pub(super) enum OutlinedParamKind {
    /// Pure value parameter passed directly as flattened SIMD4 (`F32X4`/`I32X4`) components.
    Value { comp_tys: Vec<types::Type> },
    /// `Pointer<Function, T>` parameter copied into the callee by value.
    /// When `written_by_callee` is `false`, any valid `Pointer<Function, T>` argument is sound;
    /// when `written_by_callee` is `true`, callers may only call the outlined helper at sites in
    /// `OutlinedHelperPlan::dead_copy_in_calls` where mutations are provably unobservable.
    FunctionPtrCopyIn {
        pointee_ty: u32,
        comp_tys: Vec<types::Type>,
        written_by_callee: bool,
    },
}

/// Compilation spec for one outlined pure SPIR-V helper function.
#[derive(Clone, Debug)]
pub(super) struct OutlinedHelperSpec {
    pub(super) params: Vec<(u32, u32, OutlinedParamKind)>, // (param_ty, param_id, kind)
    pub(super) ret_ty: u32,
    pub(super) ret_comp_tys: Vec<types::Type>,
    pub(super) has_written_ptr_param: bool,
    /// Maximum call-chain depth rooted at this helper (0 = leaf), used to enforce the
    /// global call-depth < 16 guard even across outlined calls.
    pub(super) max_subdepth: usize,
}

/// Module-wide outlining plan built once per shader stage compilation.
#[derive(Clone, Debug, Default)]
pub(super) struct OutlinedHelperPlan {
    /// Helper SPIR-V function IDs in topological post-order (callees compiled before callers).
    pub(super) order: Vec<u32>,
    /// Per-helper specs keyed by SPIR-V function ID.
    pub(super) specs: HashMap<u32, OutlinedHelperSpec>,
    /// Globally unique `OpFunctionCall` result IDs where every `written_by_callee`
    /// `Pointer<Function, T>` argument is a caller-local dead copy-in temporary overwritten
    /// in the same basic block before the call, never aliased within the call, and never
    /// read anywhere else in the caller.
    pub(super) dead_copy_in_calls: HashSet<u32>,
}

/// Compute transitive instruction count of `func_id` (capped to avoid exponential blowup).
pub(super) fn transitive_func_insts(spv: &SpirvModule, func_id: u32, depth: usize) -> usize {
    const CAP: usize = 10_000;
    if depth >= 16 {
        return CAP;
    }
    let Some(f) = spv.functions.get(&func_id) else {
        return 0;
    };
    let mut total = 0usize;
    for blk in &f.blocks {
        for inst in &blk.instructions {
            if inst.op == Op::FunctionCall {
                if let Some(&cid) = inst.operands.get(2) {
                    total = total.saturating_add(transitive_func_insts(spv, cid, depth + 1));
                    if total >= CAP {
                        return CAP;
                    }
                    continue;
                }
            }
            total = total.saturating_add(1);
            if total >= CAP {
                return CAP;
            }
        }
    }
    total
}

/// Count static `OpFunctionCall` sites targeting each callee across all functions reachable
/// from `entry_id`.
fn count_reachable_call_sites(spv: &SpirvModule, entry_id: u32) -> HashMap<u32, usize> {
    let mut counts: HashMap<u32, usize> = HashMap::new();
    let mut visited: HashSet<u32> = HashSet::new();
    let mut stack: Vec<u32> = vec![entry_id];
    while let Some(fid) = stack.pop() {
        if !visited.insert(fid) {
            continue;
        }
        let Some(f) = spv.functions.get(&fid) else {
            continue;
        };
        for blk in &f.blocks {
            for inst in &blk.instructions {
                if inst.op == Op::FunctionCall {
                    if let Some(&cid) = inst.operands.get(2) {
                        *counts.entry(cid).or_insert(0) += 1;
                        stack.push(cid);
                    }
                }
            }
        }
    }
    counts
}

/// Flatten a pure SPIR-V value type into SIMD4 (`F32X4` / `I32X4`) Cranelift component types.
/// Returns `None` for any pointer, 64-bit scalar, resource, ray query, opaque, or oversized type.
fn spirv_pure_simd4_components(
    spv: &SpirvModule,
    ty_id: u32,
    depth: usize,
    max_comps: usize,
    out: &mut Vec<types::Type>,
) -> bool {
    if depth >= 32 || out.len() > max_comps {
        return false;
    }
    match spv.types.get(&ty_id) {
        Some(SpirvType::Float { width: 16 | 32 }) => {
            if out.len() + 1 > max_comps {
                return false;
            }
            out.push(types::F32X4);
            true
        }
        Some(
            SpirvType::Bool
            | SpirvType::Int {
                width: 8 | 16 | 32, ..
            },
        ) => {
            if out.len() + 1 > max_comps {
                return false;
            }
            out.push(types::I32X4);
            true
        }
        Some(SpirvType::Vector { elem_ty, count }) => {
            if *count == 0 || *count > 16 {
                return false;
            }
            for _ in 0..*count {
                if !spirv_pure_simd4_components(spv, *elem_ty, depth + 1, max_comps, out) {
                    return false;
                }
            }
            true
        }
        Some(SpirvType::Matrix { col_ty, col_count }) => {
            if *col_count == 0 || *col_count > 16 {
                return false;
            }
            for _ in 0..*col_count {
                if !spirv_pure_simd4_components(spv, *col_ty, depth + 1, max_comps, out) {
                    return false;
                }
            }
            true
        }
        Some(SpirvType::Array {
            elem_ty,
            len_const_id,
            ..
        }) => {
            let Some(len) = spv.const_as_u32(*len_const_id) else {
                return false;
            };
            if len == 0 || (len as usize) > max_comps {
                return false;
            }
            for _ in 0..len {
                if !spirv_pure_simd4_components(spv, *elem_ty, depth + 1, max_comps, out) {
                    return false;
                }
            }
            true
        }
        Some(SpirvType::Struct { member_tys, .. }) => {
            if member_tys.is_empty() {
                return false;
            }
            for &m in member_tys {
                if !spirv_pure_simd4_components(spv, m, depth + 1, max_comps, out) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

fn spirv_type_contains_any_ptr_or_opaque(spv: &SpirvModule, ty_id: u32, depth: usize) -> bool {
    if depth >= 32 {
        return true;
    }
    match spv.types.get(&ty_id) {
        Some(
            SpirvType::Bool | SpirvType::Int { .. } | SpirvType::Float { .. } | SpirvType::Void,
        ) => false,
        Some(SpirvType::Vector { elem_ty, .. })
        | Some(SpirvType::Matrix {
            col_ty: elem_ty, ..
        })
        | Some(SpirvType::Array { elem_ty, .. }) => {
            spirv_type_contains_any_ptr_or_opaque(spv, *elem_ty, depth + 1)
        }
        Some(SpirvType::Struct { member_tys, .. }) => member_tys
            .iter()
            .any(|&m| spirv_type_contains_any_ptr_or_opaque(spv, m, depth + 1)),
        _ => true,
    }
}

/// Strict allowlist of pure SPIR-V opcodes safe inside standalone outlined helpers (no stage I/O,
/// no descriptors/globals/push-constants/LDS, no barriers, no kill/demote, no atomics, no images,
/// no ray queries, no pointer casts/comparisons/copies).
fn is_outlined_pure_op(spv: &SpirvModule, inst: &SpirvInst) -> bool {
    match inst.op {
        Op::Nop
        | Op::Undef
        | Op::Phi
        | Op::CopyObject
        | Op::Load
        | Op::Store
        | Op::AccessChain
        | Op::InBoundsAccessChain
        | Op::FunctionCall
        | Op::CompositeConstruct
        | Op::CompositeExtract
        | Op::CompositeInsert
        | Op::VectorShuffle
        | Op::VectorExtractDynamic
        | Op::VectorInsertDynamic
        | Op::Transpose
        | Op::VectorTimesScalar
        | Op::MatrixTimesScalar
        | Op::VectorTimesMatrix
        | Op::MatrixTimesVector
        | Op::MatrixTimesMatrix
        | Op::OuterProduct
        | Op::Dot
        | Op::SDot
        | Op::UDot
        | Op::SUDot
        | Op::SDotAccSat
        | Op::UDotAccSat
        | Op::SUDotAccSat
        | Op::DPdx
        | Op::DPdy
        | Op::Fwidth
        | Op::DPdxFine
        | Op::DPdyFine
        | Op::FwidthFine
        | Op::DPdxCoarse
        | Op::DPdyCoarse
        | Op::FwidthCoarse
        | Op::FNegate
        | Op::FAdd
        | Op::FSub
        | Op::FMul
        | Op::FDiv
        | Op::FRem
        | Op::FMod
        | Op::SNegate
        | Op::IAdd
        | Op::ISub
        | Op::IMul
        | Op::UDiv
        | Op::SDiv
        | Op::UMod
        | Op::SRem
        | Op::SMod
        | Op::IAddCarry
        | Op::ISubBorrow
        | Op::UMulExtended
        | Op::SMulExtended
        | Op::ShiftRightLogical
        | Op::ShiftRightArithmetic
        | Op::ShiftLeftLogical
        | Op::BitwiseOr
        | Op::BitwiseXor
        | Op::BitwiseAnd
        | Op::Not
        | Op::BitFieldInsert
        | Op::BitFieldSExtract
        | Op::BitFieldUExtract
        | Op::BitReverse
        | Op::BitCount
        | Op::LogicalEqual
        | Op::LogicalNotEqual
        | Op::LogicalOr
        | Op::LogicalAnd
        | Op::LogicalNot
        | Op::Select
        | Op::Any
        | Op::All
        | Op::IsNan
        | Op::IsInf
        | Op::IsFinite
        | Op::IsNormal
        | Op::SignBitSet
        | Op::LessOrGreater
        | Op::Ordered
        | Op::Unordered
        | Op::IEqual
        | Op::INotEqual
        | Op::UGreaterThan
        | Op::SGreaterThan
        | Op::UGreaterThanEqual
        | Op::SGreaterThanEqual
        | Op::ULessThan
        | Op::SLessThan
        | Op::ULessThanEqual
        | Op::SLessThanEqual
        | Op::FOrdEqual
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
        | Op::FUnordGreaterThanEqual
        | Op::ConvertFToU
        | Op::ConvertFToS
        | Op::ConvertSToF
        | Op::ConvertUToF
        | Op::UConvert
        | Op::SConvert
        | Op::FConvert
        | Op::QuantizeToF16 => true,
        Op::Bitcast => {
            // Only value-to-value bitcasts (never pointer bitcasts).
            inst.result_type
                .is_some_and(|rt| !matches!(spv.types.get(&rt), Some(SpirvType::Pointer { .. })))
        }
        Op::ExtInst => {
            // Allow pure GLSL.std.450 math ops; forbid stage-dependent InterpolateAt*,
            // pointer-writing Modf/Frexp, and unknown opcodes (matching `is_pure_wave_tex_op`).
            if inst.operands.len() < 4 || Some(inst.operands[2]) != spv.glsl_std_450_id {
                return false;
            }
            !matches!(
                GlslStd450Op::from_u32(inst.operands[3]),
                Some(
                    GlslStd450Op::Modf
                        | GlslStd450Op::Frexp
                        | GlslStd450Op::InterpolateAtCentroid
                        | GlslStd450Op::InterpolateAtSample
                        | GlslStd450Op::InterpolateAtOffset
                ) | None
            )
        }
        _ => false,
    }
}

/// Check if a single function's own body/locals/terminators are self-contained pure (ignoring
/// transitive callees, which are checked separately in topological order).
fn func_own_body_is_pure(spv: &SpirvModule, func: &SpirvFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    for lv in &func.local_vars {
        if lv.storage_class != StorageClass::Function {
            return false;
        }
        if spirv_type_contains_any_ptr_or_opaque(spv, lv.pointee_ty, 0) {
            return false;
        }
        if let Some(init_id) = lv.initializer {
            if spv.global_vars.contains_key(&init_id) {
                return false;
            }
        }
    }
    let mut id_slots = Vec::new();
    for blk in &func.blocks {
        for inst in &blk.instructions {
            if !is_outlined_pure_op(spv, inst) {
                return false;
            }
            if let Some(rt) = inst.result_type {
                if let Some(SpirvType::Pointer { storage_class, .. }) = spv.types.get(&rt) {
                    if *storage_class != StorageClass::Function {
                        return false;
                    }
                }
            }
            // Reject any reference to module-scope global variables (UBO/SSBO/PC/Input/Output/
            // Private/Workgroup/UniformConstant/RayQuery).
            if inst.op == Op::Phi {
                let mut i = 2;
                while i + 1 < inst.operands.len() {
                    if spv.global_vars.contains_key(&inst.operands[i]) {
                        return false;
                    }
                    i += 2;
                }
            } else {
                if !spirv_inst_id_operand_indices(inst, &mut id_slots) {
                    return false;
                }
                for &slot in &id_slots {
                    if spv.global_vars.contains_key(&inst.operands[slot]) {
                        return false;
                    }
                }
            }
        }
        match blk.terminator {
            BlockTerminator::Branch(_) => {}
            BlockTerminator::BranchConditional { cond_id, .. } => {
                if spv.global_vars.contains_key(&cond_id) {
                    return false;
                }
            }
            BlockTerminator::Switch { selector_id, .. } => {
                if spv.global_vars.contains_key(&selector_id) {
                    return false;
                }
            }
            BlockTerminator::Return | BlockTerminator::Unreachable => {}
            BlockTerminator::ReturnValue(val_id) => {
                if spv.global_vars.contains_key(&val_id) {
                    return false;
                }
            }
            BlockTerminator::Kill => return false,
        }
    }
    true
}

/// Analyze parameter ABI + pointer-param write flags for a pure candidate function.
/// Returns `None` if parameters or return type exceed the `CallConv::Tail` SIMD4 ABI envelope
/// or if a pointer parameter is used in an unrecognized way.
fn analyze_outlined_signature(
    spv: &SpirvModule,
    func: &SpirvFunction,
    written_callee_params: &HashMap<u32, Vec<bool>>,
) -> Option<(Vec<(u32, u32, OutlinedParamKind)>, Vec<types::Type>)> {
    const MAX_OUTLINED_PARAM_COMPS: usize = 24;
    const MAX_OUTLINED_RET_COMPS: usize = 7;

    let mut ret_comp_tys = Vec::new();
    if !matches!(spv.types.get(&func.ret_ty), Some(SpirvType::Void)) {
        if !spirv_pure_simd4_components(
            spv,
            func.ret_ty,
            0,
            MAX_OUTLINED_RET_COMPS,
            &mut ret_comp_tys,
        ) || ret_comp_tys.is_empty()
        {
            return None;
        }
    }

    // Map each derived pointer SSA ID back to its root parameter index (if rooted at a ptr param).
    let mut ptr_param_root: HashMap<u32, usize> = HashMap::new();
    let mut param_kinds: Vec<(u32, u32, OutlinedParamKind)> = Vec::with_capacity(func.params.len());
    let mut total_param_comps = 0usize;

    for (idx, &(param_ty, param_id)) in func.params.iter().enumerate() {
        if let Some(&SpirvType::Pointer {
            storage_class: StorageClass::Function,
            pointee_ty,
        }) = spv.types.get(&param_ty)
        {
            let mut comp_tys = Vec::new();
            let rem = MAX_OUTLINED_PARAM_COMPS.saturating_sub(total_param_comps);
            if !spirv_pure_simd4_components(spv, pointee_ty, 0, rem, &mut comp_tys)
                || comp_tys.is_empty()
            {
                return None;
            }
            total_param_comps += comp_tys.len();
            ptr_param_root.insert(param_id, idx);
            param_kinds.push((
                param_ty,
                param_id,
                OutlinedParamKind::FunctionPtrCopyIn {
                    pointee_ty,
                    comp_tys,
                    written_by_callee: false,
                },
            ));
        } else {
            let mut comp_tys = Vec::new();
            let rem = MAX_OUTLINED_PARAM_COMPS.saturating_sub(total_param_comps);
            if !spirv_pure_simd4_components(spv, param_ty, 0, rem, &mut comp_tys)
                || comp_tys.is_empty()
            {
                return None;
            }
            total_param_comps += comp_tys.len();
            param_kinds.push((param_ty, param_id, OutlinedParamKind::Value { comp_tys }));
        }
    }

    // Track all derived pointers from `Function` pointer params (fixed point over blocks in case
    // blocks are not in RPO) and detect whether any derived pointer is written.
    if !ptr_param_root.is_empty() {
        let mut changed = true;
        while changed {
            changed = false;
            for blk in &func.blocks {
                for inst in &blk.instructions {
                    if matches!(
                        inst.op,
                        Op::AccessChain | Op::InBoundsAccessChain | Op::CopyObject
                    ) {
                        if let (Some(rid), Some(&base_id)) = (inst.result_id, inst.operands.get(2))
                        {
                            if let Some(&root_idx) = ptr_param_root.get(&base_id) {
                                if ptr_param_root.insert(rid, root_idx).is_none() {
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut written_flags = vec![false; func.params.len()];
        let mut id_slots = Vec::new();
        for blk in &func.blocks {
            for inst in &blk.instructions {
                match inst.op {
                    Op::Load => {
                        // Reading from a pointer param is read-only.
                    }
                    Op::AccessChain | Op::InBoundsAccessChain | Op::CopyObject => {
                        // Already propagated above; verify index operands don't reference ptrs.
                    }
                    Op::Store => {
                        if let Some(&dst) = inst.operands.first() {
                            if let Some(&root_idx) = ptr_param_root.get(&dst) {
                                written_flags[root_idx] = true;
                            }
                        }
                    }
                    Op::FunctionCall => {
                        let callee_id = inst.operands.get(2).copied().unwrap_or(0);
                        let callee_w = written_callee_params.get(&callee_id);
                        for (arg_pos, &arg_id) in inst.operands.iter().skip(3).enumerate() {
                            if let Some(&root_idx) = ptr_param_root.get(&arg_id) {
                                let nested_writes = callee_w
                                    .and_then(|v| v.get(arg_pos).copied())
                                    .unwrap_or(true);
                                if nested_writes {
                                    written_flags[root_idx] = true;
                                }
                            }
                        }
                    }
                    _ => {
                        // Any other use of a pointer param (e.g., OpPhi/OpSelect on ptrs) -> bail out.
                        if inst.op == Op::Phi {
                            let mut i = 2;
                            while i + 1 < inst.operands.len() {
                                if ptr_param_root.contains_key(&inst.operands[i]) {
                                    return None;
                                }
                                i += 2;
                            }
                        } else if spirv_inst_id_operand_indices(inst, &mut id_slots) {
                            for &slot in &id_slots {
                                if ptr_param_root.contains_key(&inst.operands[slot]) {
                                    return None;
                                }
                            }
                        } else {
                            return None;
                        }
                    }
                }
            }
        }
        for (idx, &w) in written_flags.iter().enumerate() {
            if let OutlinedParamKind::FunctionPtrCopyIn {
                written_by_callee, ..
            } = &mut param_kinds[idx].2
            {
                *written_by_callee = w;
            }
        }
    }

    Some((param_kinds, ret_comp_tys))
}

/// Quick check used by `inline_single_exit_helpers` to avoid duplicating multi-called pure
/// helpers that the Cranelift outliner will compile once into `CallConv::Tail`.
fn callee_should_defer_to_outliner(
    spv: &SpirvModule,
    callee: &SpirvFunction,
    entry_id: u32,
) -> bool {
    if callee.id == entry_id || callee.blocks.is_empty() {
        return false;
    }
    let eff = transitive_func_insts(spv, callee.id, 0);
    let has_loop = callee
        .blocks
        .iter()
        .any(|b| matches!(b.merge, Some(MergeInfo::Loop { .. })));
    if eff < 160 && !(has_loop && eff >= 50) {
        return false;
    }
    if !func_own_body_is_pure(spv, callee) {
        return false;
    }
    let empty = HashMap::new();
    analyze_outlined_signature(spv, callee, &empty).is_some()
}

/// Check if an `OpFunctionCall` site inside `caller` satisfies the strict dead-copy-in contract
/// for every `written_by_callee` `Pointer<Function, T>` parameter of `callee_spec`.
fn call_site_is_dead_copy_in(
    caller: &SpirvFunction,
    blk_idx: usize,
    call_idx: usize,
    callee_spec: &OutlinedHelperSpec,
    caller_local_ids: &HashSet<u32>,
    caller_var_uses: &HashMap<u32, (usize, usize)>, // id -> (store_dst_count, other_use_count)
) -> bool {
    if !callee_spec.has_written_ptr_param {
        return true;
    }
    let blk = &caller.blocks[blk_idx];
    let call_inst = &blk.instructions[call_idx];
    let args = &call_inst.operands[3..];
    if args.len() != callee_spec.params.len() {
        return false;
    }
    for (p_idx, (_, _, kind)) in callee_spec.params.iter().enumerate() {
        let OutlinedParamKind::FunctionPtrCopyIn {
            written_by_callee: true,
            ..
        } = kind
        else {
            continue;
        };
        let arg_id = args[p_idx];
        // 1. Must be directly a caller Function local variable (never a param, global, or AccessChain).
        if !caller_local_ids.contains(&arg_id) {
            return false;
        }
        // 2. Must appear strictly once in this call's argument list (no same-call aliasing).
        if args.iter().filter(|&&a| a == arg_id).count() != 1 {
            return false;
        }
        // 3. Across the ENTIRE caller function, `arg_id` must have zero non-store uses other
        //    than this exact `OpFunctionCall` (so `caller` can never observe callee mutations).
        let (_, other_uses) = caller_var_uses.get(&arg_id).copied().unwrap_or((0, 0));
        if other_uses != 1 {
            return false;
        }
        // 4. Must be unconditionally overwritten by a full `OpStore %arg_id %val` earlier in
        //    the SAME basic block so repeated loop iterations never observe a prior mutation.
        let has_same_blk_store = blk.instructions[..call_idx]
            .iter()
            .any(|pi| pi.op == Op::Store && pi.operands.first() == Some(&arg_id));
        if !has_same_blk_store {
            return false;
        }
    }
    true
}

/// Build the module-wide `OutlinedHelperPlan` for `entry_func_id`.
pub(super) fn plan_outlined_helpers(
    spv: &SpirvModule,
    entry_func_id: u32,
    has_barrier_coroutine: bool,
) -> OutlinedHelperPlan {
    if has_barrier_coroutine || spv.functions.len() <= 1 {
        return OutlinedHelperPlan::default();
    }

    // 1. Discover reachable functions and compute topological post-order (callees before callers)
    //    while rejecting any function participating in a call cycle or reaching `entry_func_id`.
    let mut visited: HashSet<u32> = HashSet::new();
    let mut on_stack: HashSet<u32> = HashSet::new();
    let mut cyclic: HashSet<u32> = HashSet::new();
    let mut postorder: Vec<u32> = Vec::new();
    let mut call_counts: HashMap<u32, usize> = HashMap::new();

    fn dfs(
        spv: &SpirvModule,
        fid: u32,
        visited: &mut HashSet<u32>,
        on_stack: &mut HashSet<u32>,
        cyclic: &mut HashSet<u32>,
        postorder: &mut Vec<u32>,
        call_counts: &mut HashMap<u32, usize>,
    ) {
        if on_stack.contains(&fid) {
            cyclic.insert(fid);
            return;
        }
        if !visited.insert(fid) {
            return;
        }
        on_stack.insert(fid);
        if let Some(f) = spv.functions.get(&fid) {
            let mut callees: Vec<u32> = Vec::new();
            for blk in &f.blocks {
                for inst in &blk.instructions {
                    if inst.op == Op::FunctionCall {
                        if let Some(&cid) = inst.operands.get(2) {
                            *call_counts.entry(cid).or_insert(0) += 1;
                            callees.push(cid);
                        }
                    }
                }
            }
            for cid in callees {
                if on_stack.contains(&cid) {
                    cyclic.insert(fid);
                    cyclic.insert(cid);
                } else {
                    dfs(spv, cid, visited, on_stack, cyclic, postorder, call_counts);
                    if cyclic.contains(&cid) {
                        cyclic.insert(fid);
                    }
                }
            }
        }
        on_stack.remove(&fid);
        postorder.push(fid);
    }

    dfs(
        spv,
        entry_func_id,
        &mut visited,
        &mut on_stack,
        &mut cyclic,
        &mut postorder,
        &mut call_counts,
    );

    // 2. Bottom-up purity, loop, depth, and effective-size analysis (callees before callers).
    let mut is_pure: HashMap<u32, bool> = HashMap::new();
    let mut written_callee_params: HashMap<u32, Vec<bool>> = HashMap::new();
    let mut eff_insts: HashMap<u32, usize> = HashMap::new();
    let mut has_loop_map: HashMap<u32, bool> = HashMap::new();
    let mut max_subdepth: HashMap<u32, usize> = HashMap::new();
    let mut candidate_specs: HashMap<u32, OutlinedHelperSpec> = HashMap::new();
    let mut selected_set: HashSet<u32> = HashSet::new();
    let mut selected_order: Vec<u32> = Vec::new();

    for &fid in &postorder {
        let Some(f) = spv.functions.get(&fid) else {
            continue;
        };
        let mut own_pure = !cyclic.contains(&fid) && func_own_body_is_pure(spv, f);
        let mut own_insts = 0usize;
        let mut cur_eff = 0usize;
        let mut cur_has_loop = false;
        let mut cur_subdepth = 0usize;

        for blk in &f.blocks {
            if matches!(blk.merge, Some(MergeInfo::Loop { .. })) {
                cur_has_loop = true;
            }
            for inst in &blk.instructions {
                own_insts = own_insts.saturating_add(1);
                if inst.op == Op::FunctionCall {
                    if let Some(&cid) = inst.operands.get(2) {
                        if cid == entry_func_id || !is_pure.get(&cid).copied().unwrap_or(false) {
                            own_pure = false;
                        }
                        let cd = max_subdepth.get(&cid).copied().unwrap_or(16);
                        cur_subdepth = cur_subdepth.max(cd.saturating_add(1));
                        if selected_set.contains(&cid) {
                            cur_eff = cur_eff.saturating_add(1);
                        } else {
                            cur_eff =
                                cur_eff.saturating_add(eff_insts.get(&cid).copied().unwrap_or(1));
                            if has_loop_map.get(&cid).copied().unwrap_or(false) {
                                cur_has_loop = true;
                            }
                        }
                        continue;
                    }
                }
                cur_eff = cur_eff.saturating_add(1);
            }
        }
        let _ = own_insts;
        eff_insts.insert(fid, cur_eff);
        has_loop_map.insert(fid, cur_has_loop);
        max_subdepth.insert(fid, cur_subdepth);

        if fid == entry_func_id || !own_pure || cur_subdepth >= 15 {
            is_pure.insert(fid, false);
            continue;
        }
        is_pure.insert(fid, true);

        let Some((params, ret_comp_tys)) =
            analyze_outlined_signature(spv, f, &written_callee_params)
        else {
            continue;
        };
        let w_vec: Vec<bool> = params
            .iter()
            .map(|(_, _, k)| {
                matches!(
                    k,
                    OutlinedParamKind::FunctionPtrCopyIn {
                        written_by_callee: true,
                        ..
                    }
                )
            })
            .collect();
        let has_written = w_vec.iter().any(|&w| w);
        written_callee_params.insert(fid, w_vec);

        let cc = call_counts.get(&fid).copied().unwrap_or(0);
        let worth_outlining = cc >= 2 && (cur_eff >= 160 || (cur_has_loop && cur_eff >= 50));
        if worth_outlining {
            candidate_specs.insert(
                fid,
                OutlinedHelperSpec {
                    params,
                    ret_ty: f.ret_ty,
                    ret_comp_tys,
                    has_written_ptr_param: has_written,
                    max_subdepth: cur_subdepth,
                },
            );
            selected_set.insert(fid);
            selected_order.push(fid);
        }
    }

    if selected_order.is_empty() {
        return OutlinedHelperPlan::default();
    }

    // 3. Audit all call sites across reachable functions for `dead_copy_in_calls`, and drop
    //    any `has_written_ptr_param` helper that ended up with < 2 qualifying call sites.
    let mut dead_copy_in_calls: HashSet<u32> = HashSet::new();
    let mut qualifying_counts: HashMap<u32, usize> = HashMap::new();
    let mut id_slots = Vec::new();

    for &caller_fid in &postorder {
        let Some(caller) = spv.functions.get(&caller_fid) else {
            continue;
        };
        let caller_local_ids: HashSet<u32> = caller
            .local_vars
            .iter()
            .filter(|lv| lv.storage_class == StorageClass::Function)
            .map(|lv| lv.id)
            .collect();
        let mut var_uses: HashMap<u32, (usize, usize)> = HashMap::new();
        for blk in &caller.blocks {
            for inst in &blk.instructions {
                if inst.op == Op::Store {
                    if let Some(&dst) = inst.operands.first() {
                        if caller_local_ids.contains(&dst) {
                            var_uses.entry(dst).or_default().0 += 1;
                        }
                    }
                    if let Some(&val) = inst.operands.get(1) {
                        if caller_local_ids.contains(&val) {
                            var_uses.entry(val).or_default().1 += 1;
                        }
                    }
                } else if inst.op == Op::Phi {
                    let mut i = 2;
                    while i + 1 < inst.operands.len() {
                        let id = inst.operands[i];
                        if caller_local_ids.contains(&id) {
                            var_uses.entry(id).or_default().1 += 1;
                        }
                        i += 2;
                    }
                } else if spirv_inst_id_operand_indices(inst, &mut id_slots) {
                    for &slot in &id_slots {
                        let id = inst.operands[slot];
                        if caller_local_ids.contains(&id) {
                            var_uses.entry(id).or_default().1 += 1;
                        }
                    }
                } else {
                    for &op in &inst.operands {
                        if caller_local_ids.contains(&op) {
                            var_uses.entry(op).or_default().1 += 1;
                        }
                    }
                }
            }
            match blk.terminator {
                BlockTerminator::BranchConditional { cond_id: id, .. }
                | BlockTerminator::Switch {
                    selector_id: id, ..
                }
                | BlockTerminator::ReturnValue(id)
                    if caller_local_ids.contains(&id) =>
                {
                    var_uses.entry(id).or_default().1 += 1;
                }
                _ => {}
            }
        }

        for (blk_idx, blk) in caller.blocks.iter().enumerate() {
            for (call_idx, inst) in blk.instructions.iter().enumerate() {
                if inst.op != Op::FunctionCall {
                    continue;
                }
                let Some(call_rid) = inst.result_id else {
                    continue;
                };
                let Some(&callee_id) = inst.operands.get(2) else {
                    continue;
                };
                let Some(spec) = candidate_specs.get(&callee_id) else {
                    continue;
                };
                if call_site_is_dead_copy_in(
                    caller,
                    blk_idx,
                    call_idx,
                    spec,
                    &caller_local_ids,
                    &var_uses,
                ) {
                    dead_copy_in_calls.insert(call_rid);
                    *qualifying_counts.entry(callee_id).or_insert(0) += 1;
                }
            }
        }
    }

    // Keep only helpers with at least 2 qualifying call sites (avoid compiling dead helpers
    // whose only call sites require in-place `inout` mutation).
    let mut final_order = Vec::with_capacity(selected_order.len());
    let mut final_specs = HashMap::with_capacity(candidate_specs.len());
    for fid in selected_order {
        if qualifying_counts.get(&fid).copied().unwrap_or(0) >= 2 {
            if let Some(spec) = candidate_specs.remove(&fid) {
                final_specs.insert(fid, spec);
                final_order.push(fid);
            }
        }
    }

    OutlinedHelperPlan {
        order: final_order,
        specs: final_specs,
        dead_copy_in_calls,
    }
}

/// Collect `Function` local variable IDs (and optionally `Private` global IDs) within `func`
/// (and any transitively-inlined callees) that are indexed dynamically via `OpAccessChain` /
/// `OpInBoundsAccessChain`.
pub(super) fn collect_dyn_indexed_locals(
    spv: &SpirvModule,
    func: &SpirvFunction,
    include_private: bool,
) -> HashSet<u32> {
    let mut dyn_roots: HashSet<u32> = HashSet::new();
    let mut roots: HashMap<u32, u32> = HashMap::new();
    for lv in &func.local_vars {
        roots.insert(lv.id, lv.id);
    }
    if include_private {
        for gv in spv.global_vars.values() {
            if gv.storage_class == StorageClass::Private {
                roots.insert(gv.id, gv.id);
            }
        }
    }
    if roots.is_empty() {
        return dyn_roots;
    }

    // Propagate pointer-root aliases through AccessChain/CopyObject within `func`.
    let mut changed = true;
    while changed {
        changed = false;
        for blk in &func.blocks {
            for inst in &blk.instructions {
                if matches!(
                    inst.op,
                    Op::AccessChain | Op::InBoundsAccessChain | Op::CopyObject
                ) {
                    if let (Some(rid), Some(&base)) = (inst.result_id, inst.operands.get(2)) {
                        if let Some(&root) = roots.get(&base) {
                            if roots.insert(rid, root).is_none() {
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
    }

    // Check dynamic indices in `func` itself and in callees receiving a rooted pointer arg.
    let mut callee_param_dyn: HashMap<(u32, usize), bool> = HashMap::new();
    for blk in &func.blocks {
        for inst in &blk.instructions {
            if matches!(inst.op, Op::AccessChain | Op::InBoundsAccessChain) {
                if let Some(&base) = inst.operands.get(2) {
                    if let Some(&root) = roots.get(&base) {
                        if inst
                            .operands
                            .iter()
                            .skip(3)
                            .any(|&idx| spv.const_as_u32(idx).is_none())
                        {
                            dyn_roots.insert(root);
                        }
                    }
                }
            } else if inst.op == Op::FunctionCall {
                if let Some(&cid) = inst.operands.get(2) {
                    for (arg_pos, &arg_id) in inst.operands.iter().skip(3).enumerate() {
                        if let Some(&root) = roots.get(&arg_id) {
                            let is_dyn =
                                *callee_param_dyn.entry((cid, arg_pos)).or_insert_with(|| {
                                    callee_param_is_dyn_indexed(spv, cid, arg_pos, 0)
                                });
                            if is_dyn {
                                dyn_roots.insert(root);
                            }
                        }
                    }
                }
            }
        }
    }
    dyn_roots
}

fn callee_param_is_dyn_indexed(
    spv: &SpirvModule,
    func_id: u32,
    param_idx: usize,
    depth: usize,
) -> bool {
    if depth >= 8 {
        return false;
    }
    let Some(f) = spv.functions.get(&func_id) else {
        return false;
    };
    let Some(&(_, pid)) = f.params.get(param_idx) else {
        return false;
    };
    let mut derived: HashSet<u32> = HashSet::new();
    derived.insert(pid);
    let mut changed = true;
    while changed {
        changed = false;
        for blk in &f.blocks {
            for inst in &blk.instructions {
                if matches!(
                    inst.op,
                    Op::AccessChain | Op::InBoundsAccessChain | Op::CopyObject
                ) {
                    if let (Some(rid), Some(&base)) = (inst.result_id, inst.operands.get(2)) {
                        if derived.contains(&base) && derived.insert(rid) {
                            changed = true;
                        }
                    }
                }
            }
        }
    }
    for blk in &f.blocks {
        for inst in &blk.instructions {
            if matches!(inst.op, Op::AccessChain | Op::InBoundsAccessChain) {
                if let Some(&base) = inst.operands.get(2) {
                    if derived.contains(&base)
                        && inst
                            .operands
                            .iter()
                            .skip(3)
                            .any(|&idx| spv.const_as_u32(idx).is_none())
                    {
                        return true;
                    }
                }
            } else if inst.op == Op::FunctionCall {
                if let Some(&cid) = inst.operands.get(2) {
                    for (ap, &aid) in inst.operands.iter().skip(3).enumerate() {
                        if derived.contains(&aid)
                            && callee_param_is_dyn_indexed(spv, cid, ap, depth + 1)
                        {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}
