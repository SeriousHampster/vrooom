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

//! Pointer resolution, access chains, descriptor buffer address loading, low-level
//! masked/raw memory element accessors, FS pull-varying interpolation, and GS inputs.
//!
//! ## Sections
//! - `resolve_ptr` / `clone_ptr_fresh`: pointer lookup & fresh variable cloning
//! - `emit_access_chain` / `emit_ptr_access_chain` / `apply_access_chain_indices`:
//!   structured & pointer access chains across Local/Buffer/Workgroup/RawAddr/StageIO
//! - `load_buffer_base_and_size*` / `resolve_dyn_buffer_lane_addrs`: descriptor address & bounds
//! - `emit_masked_*` / `emit_raw_*`: branchless bounded SIMD memory element accessors
//! - `emit_fs_pull_varying*` / `emit_fs_centroid_bary` / `emit_fs_bary_at_delta` /
//!   `compute_gs_in_vert_ptr` / `emit_gs_lane0_guarded`: pull-model FS barycentrics & GS vertex loads

use super::*;

impl<'a> WaveLowerer<'a> {
    pub(super) fn resolve_ptr(&mut self, id: u32) -> Result<PtrVal, CompileError> {
        if let Some(p) = self.ptrs.get(&id).cloned() {
            self.record_ptr_use(&p);
            return Ok(p);
        }
        if let Some(&(storage, total_elems, pointee_ty)) = self.ray_query_vars.get(&id) {
            return Ok(PtrVal::RayQuery {
                storage,
                elem_offset: 0,
                dyn_elem_offset: None,
                total_elems,
                pointee_ty,
            });
        }
        if let Some(storage) = self.local_vars.get(&id).cloned() {
            let pointee_ty = self
                .local_var_tys
                .get(&id)
                .copied()
                .or_else(|| self.spv.global_vars.get(&id).map(|gv| gv.pointee_ty))
                .unwrap_or(0);
            return Ok(PtrVal::Local {
                storage,
                comp_offset: 0,
                dyn_comp_offset: None,
                dyn_oob: None,
                dyn_stride: 0,
                dyn_max_offset: 0,
                pointee_ty,
                ptr_bounds: self.local_ptr_bounds.get(&id).cloned(),
            });
        }
        if self.is_outlined_helper {
            return Err(CompileError::Unsupported(format!(
                "outlined pure helper cannot resolve non-local pointer %{id}"
            )));
        }
        if let Some(gv) = self.spv.global_vars.get(&id) {
            let arr_len = match self.spv.types.get(&gv.pointee_ty) {
                Some(SpirvType::Array { len_const_id, .. }) => {
                    self.const_u32(*len_const_id).unwrap_or(1) as usize
                }
                _ => 1,
            };
            if let Some(bi) = gv.decorations.builtin {
                if self.stage == CompileStage::Geometry
                    && gv.storage_class == StorageClass::Input
                    && matches!(
                        bi,
                        BuiltIn::Position
                            | BuiltIn::PointSize
                            | BuiltIn::ClipDistance
                            | BuiltIn::CullDistance
                    )
                {
                    if let Some(SpirvType::Array { elem_ty, .. }) =
                        self.spv.types.get(&gv.pointee_ty)
                    {
                        return Ok(PtrVal::GsInputArray {
                            builtin: Some(bi),
                            base_slot: 0,
                            array_ty: gv.pointee_ty,
                            vert_ty: *elem_ty,
                        });
                    }
                }
                let is_output = gv.storage_class == StorageClass::Output;
                if !Self::builtin_allowed_for_stage(self.stage, bi, is_output) {
                    return Err(CompileError::Unsupported(format!(
                        "BuiltIn::{bi:?} (output={is_output}) is not valid in {:?} stage",
                        self.stage
                    )));
                }
                return Ok(PtrVal::Builtin {
                    builtin: bi,
                    is_output,
                    comp: None,
                    dyn_comp: None,
                    arr_len,
                    pointee_ty: gv.pointee_ty,
                });
            }
            let base_slot = (gv.decorations.location.unwrap_or(0) as usize) * 4
                + (gv.decorations.component.unwrap_or(0) as usize);
            match (self.stage, gv.storage_class) {
                (CompileStage::Vertex, StorageClass::Input) => {
                    if let Some(SpirvType::Struct { is_block: true, .. }) =
                        self.spv.types.get(&gv.pointee_ty)
                    {
                        return Ok(PtrVal::StageBlock {
                            struct_ty: gv.pointee_ty,
                            base_slot,
                            is_output: false,
                            flat: false,
                            no_perspective: false,
                            centroid: false,
                        });
                    }
                    return Ok(PtrVal::VsInput {
                        scalar_slot: base_slot,
                        dyn_slot: None,
                        pointee_ty: gv.pointee_ty,
                    });
                }
                (CompileStage::Vertex, StorageClass::Output) => {
                    let max_slot = stage_io_max_scalar_slot(self.spv, gv.pointee_ty, base_slot);
                    self.max_varying_scalars = self.max_varying_scalars.max(max_slot);
                    if let Some(SpirvType::Struct { is_block: true, .. }) =
                        self.spv.types.get(&gv.pointee_ty)
                    {
                        return Ok(PtrVal::StageBlock {
                            struct_ty: gv.pointee_ty,
                            base_slot,
                            is_output: true,
                            flat: gv.decorations.flat,
                            no_perspective: gv.decorations.no_perspective,
                            centroid: false,
                        });
                    }
                    return Ok(PtrVal::VsOutput {
                        scalar_slot: base_slot,
                        dyn_slot: None,
                        pointee_ty: gv.pointee_ty,
                    });
                }
                (CompileStage::Geometry, StorageClass::Input) => {
                    if let Some(SpirvType::Array { elem_ty, .. }) =
                        self.spv.types.get(&gv.pointee_ty)
                    {
                        return Ok(PtrVal::GsInputArray {
                            builtin: None,
                            base_slot,
                            array_ty: gv.pointee_ty,
                            vert_ty: *elem_ty,
                        });
                    }
                    let vp = self.new_tracked_var(self.ptr_ty, self.gs_in_verts_ptr);
                    return Ok(PtrVal::GsInputVarying {
                        vert_ptr: vp,
                        scalar_slot: base_slot,
                        dyn_slot: None,
                        pointee_ty: gv.pointee_ty,
                    });
                }
                (CompileStage::Geometry, StorageClass::Output) => {
                    let max_slot = stage_io_max_scalar_slot(self.spv, gv.pointee_ty, base_slot);
                    self.max_varying_scalars = self.max_varying_scalars.max(max_slot);
                    if let Some(SpirvType::Struct { is_block: true, .. }) =
                        self.spv.types.get(&gv.pointee_ty)
                    {
                        return Ok(PtrVal::StageBlock {
                            struct_ty: gv.pointee_ty,
                            base_slot,
                            is_output: true,
                            flat: gv.decorations.flat,
                            no_perspective: gv.decorations.no_perspective,
                            centroid: false,
                        });
                    }
                    return Ok(PtrVal::GsOutput {
                        scalar_slot: base_slot,
                        dyn_slot: None,
                        pointee_ty: gv.pointee_ty,
                    });
                }
                (CompileStage::Fragment, StorageClass::Input) => {
                    let max_slot = stage_io_max_scalar_slot(self.spv, gv.pointee_ty, base_slot);
                    self.max_varying_scalars = self.max_varying_scalars.max(max_slot);
                    if let Some(SpirvType::Struct { is_block: true, .. }) =
                        self.spv.types.get(&gv.pointee_ty)
                    {
                        return Ok(PtrVal::StageBlock {
                            struct_ty: gv.pointee_ty,
                            base_slot,
                            is_output: false,
                            flat: gv.decorations.flat,
                            no_perspective: gv.decorations.no_perspective,
                            centroid: gv.decorations.centroid,
                        });
                    }
                    return Ok(PtrVal::FsInput {
                        scalar_slot: base_slot,
                        dyn_slot: None,
                        flat: gv.decorations.flat,
                        no_perspective: gv.decorations.no_perspective,
                        centroid: gv.decorations.centroid,
                        pointee_ty: gv.pointee_ty,
                    });
                }
                (CompileStage::Fragment, StorageClass::Output) => {
                    let loc = if gv.decorations.index == Some(1) {
                        8
                    } else {
                        gv.decorations.location.unwrap_or(0) as usize
                    };
                    let comp = gv.decorations.component.unwrap_or(0) as usize;
                    return Ok(PtrVal::FsOutput {
                        location: loc,
                        comp_offset: comp,
                        dyn_loc: None,
                        dyn_comp: None,
                        pointee_ty: gv.pointee_ty,
                    });
                }
                (_, StorageClass::StorageBuffer | StorageClass::Uniform) => {
                    let set = gv.decorations.descriptor_set.unwrap_or(0);
                    let binding = gv.decorations.binding.unwrap_or(0);
                    let pointee_ty = gv.pointee_ty;
                    let (is_desc_array, root_struct_ty) = match self.spv.types.get(&pointee_ty) {
                        Some(
                            SpirvType::Array { elem_ty, .. }
                            | SpirvType::RuntimeArray { elem_ty, .. },
                        ) => (true, *elem_ty),
                        _ => (false, pointee_ty),
                    };
                    let is_readonly_ubo = gv.storage_class == StorageClass::Uniform
                        && !self
                            .spv
                            .decorations
                            .get(&root_struct_ty)
                            .is_some_and(|d| d.buffer_block)
                        && !matches!(
                            self.spv.types.get(&root_struct_ty),
                            Some(SpirvType::Struct {
                                is_buffer_block: true,
                                ..
                            })
                        );
                    return Ok(PtrVal::Buffer {
                        set,
                        binding,
                        arr_elem: 0,
                        dyn_binding: None,
                        is_desc_array,
                        is_readonly_ubo,
                        const_offset: Some(0),
                        byte_offset: None,
                        pointee_ty,
                        matrix_stride: 0,
                        row_major: false,
                    });
                }
                (_, StorageClass::PushConstant) => {
                    let pointee_ty = gv.pointee_ty;
                    return Ok(PtrVal::PushConstant {
                        const_offset: Some(0),
                        byte_offset: None,
                        pointee_ty,
                        matrix_stride: 0,
                        row_major: false,
                    });
                }
                (CompileStage::Compute, StorageClass::Workgroup) => {
                    let pointee_ty = gv.pointee_ty;
                    let base_off = self.lds_var_offsets.get(&id).copied().unwrap_or(0);
                    return Ok(PtrVal::Workgroup {
                        const_offset: Some(base_off),
                        byte_offset: None,
                        pointee_ty,
                        matrix_stride: 0,
                        row_major: false,
                    });
                }
                (_, StorageClass::Workgroup) => {
                    return Err(CompileError::Unsupported(format!(
                        "StorageClass::Workgroup is not valid in {:?} stage",
                        self.stage
                    )));
                }
                (_, StorageClass::UniformConstant) => {
                    let set = gv.decorations.descriptor_set.unwrap_or(0);
                    let binding = gv.decorations.binding.unwrap_or(0);
                    return Ok(PtrVal::UniformConstant {
                        set,
                        binding,
                        arr_elem: 0,
                        dyn_binding: None,
                        pointee_ty: gv.pointee_ty,
                    });
                }
                _ => {}
            }
        }
        if let Some(ty_id) = self.ssa_types.get(&id).copied() {
            if let Some(SpirvType::Pointer {
                storage_class,
                pointee_ty,
            }) = self.spv.types.get(&ty_id)
            {
                if is_first_class_ptr_sc(*storage_class) {
                    let pointee_ty = *pointee_ty;
                    let is_bda = *storage_class == StorageClass::PhysicalStorageBuffer;
                    // Read phi variables directly (without calling `eval_val`, which forbids
                    // materializing non-BDA pointers as raw integers); only BDA pointers may
                    // reside in `ssa_vars`.
                    let comps_opt: Option<Vec<Value>> =
                        if let Some(vars) = self.phi_vars.get(&id).cloned() {
                            Some(vars.into_iter().map(|v| self.fb.use_var(v)).collect())
                        } else if is_bda {
                            self.eval_val(id).ok().map(|v| v.as_components())
                        } else {
                            None
                        };
                    if let Some(comps) = comps_opt {
                        if comps.len() >= 4 {
                            let addrs = [
                                self.new_opt_tracked_var(types::I64, comps[0]),
                                self.new_opt_tracked_var(types::I64, comps[1]),
                                self.new_opt_tracked_var(types::I64, comps[2]),
                                self.new_opt_tracked_var(types::I64, comps[3]),
                            ];
                            let bounds = if let Some(b) = self.phi_ptr_bounds.get(&id).copied() {
                                Some(b)
                            } else if !is_bda {
                                // Fail closed: non-BDA pointers without tracked bounds must
                                // never fall back to `bounds: None` (unbounded raw address).
                                let z = self.fb.ins().iconst(types::I64, 0);
                                let zb = [
                                    self.new_opt_tracked_var(types::I64, z),
                                    self.new_opt_tracked_var(types::I64, z),
                                    self.new_opt_tracked_var(types::I64, z),
                                    self.new_opt_tracked_var(types::I64, z),
                                ];
                                Some((zb, zb))
                            } else {
                                None
                            };
                            return Ok(PtrVal::RawAddr {
                                addrs,
                                bounds,
                                pointee_ty,
                                matrix_stride: 0,
                                row_major: false,
                                is_image: *storage_class == StorageClass::Image,
                                is_readonly: *storage_class == StorageClass::PushConstant,
                            });
                        }
                    }
                }
            }
        }
        if let Some(c) = self.spv.consts.get(&id).cloned() {
            if let Some(ty_id) = c.ty_id(None) {
                if let Some(SpirvType::Pointer {
                    storage_class,
                    pointee_ty,
                }) = self.spv.types.get(&ty_id)
                {
                    if is_first_class_ptr_sc(*storage_class) {
                        let pointee_ty = *pointee_ty;
                        let is_bda = *storage_class == StorageClass::PhysicalStorageBuffer;
                        let comps = self.eval_const(&c)?.as_components();
                        if comps.len() >= 4 {
                            let addrs = [
                                self.new_opt_tracked_var(types::I64, comps[0]),
                                self.new_opt_tracked_var(types::I64, comps[1]),
                                self.new_opt_tracked_var(types::I64, comps[2]),
                                self.new_opt_tracked_var(types::I64, comps[3]),
                            ];
                            // Non-BDA `OpConstantNull` / `OpUndef` pointers carry empty `[0, 0)`
                            // bounds so `OpSelect(cond, %wg_ptr, %null_wg)` preserves the live
                            // arm's bounds instead of dropping `bounds` to `None`.
                            let bounds = if !is_bda {
                                let z = self.fb.ins().iconst(types::I64, 0);
                                let zb = [
                                    self.new_opt_tracked_var(types::I64, z),
                                    self.new_opt_tracked_var(types::I64, z),
                                    self.new_opt_tracked_var(types::I64, z),
                                    self.new_opt_tracked_var(types::I64, z),
                                ];
                                Some((zb, zb))
                            } else {
                                None
                            };
                            return Ok(PtrVal::RawAddr {
                                addrs,
                                bounds,
                                pointee_ty,
                                matrix_stride: 0,
                                row_major: false,
                                is_image: *storage_class == StorageClass::Image,
                                is_readonly: *storage_class == StorageClass::PushConstant,
                            });
                        }
                    }
                }
            }
        }
        Err(CompileError::Unsupported(format!(
            "unsupported pointer id %{id}"
        )))
    }

    /// Extract a compile-time non-negative integer index saturated to `u32::MAX` (sticky OOB
    /// sentinel) when a signed constant is negative or a 64-bit constant exceeds `u32::MAX`.
    /// Returns `None` for non-integer constants so malformed float indices route to the error path.
    fn const_index_u32_sat(&self, id: u32) -> Option<u32> {
        let SpirvConst::Scalar { bits, ty_id } = self.spv.consts.get(&id)? else {
            return None;
        };
        let Some(&SpirvType::Int {
            width,
            signed: is_signed,
        }) = self.spv.types.get(ty_id)
        else {
            return None;
        };
        let is_neg = is_signed
            && match width {
                64 => (*bits as i64) < 0,
                16 => (*bits as i16) < 0,
                8 => (*bits as i8) < 0,
                _ => (*bits as i32) < 0,
            };
        if is_neg {
            return Some(u32::MAX);
        }
        let val_u64 = match width {
            64 => *bits,
            16 => (*bits as u16) as u64,
            8 => (*bits as u8) as u64,
            _ => (*bits as u32) as u64,
        };
        if val_u64 >= u32::MAX as u64 {
            Some(u32::MAX)
        } else {
            Some(val_u64 as u32)
        }
    }

    /// Evaluate a dynamic index as `I32X4` where any negative signed lane or 64-bit lane
    /// `>= u32::MAX` saturates to `u32::MAX` instead of truncating to 0, and narrow 8/16-bit
    /// integer lanes are normalized before use.
    fn eval_index_u32x4_sat(&mut self, idx_id: u32) -> Result<Value, CompileError> {
        let idx_ty = self
            .ssa_types
            .get(&idx_id)
            .copied()
            .or_else(|| self.spv.consts.get(&idx_id).and_then(|c| c.ty_id(None)));
        let (int_width, is_signed) = match idx_ty.and_then(|t| self.spv.types.get(&t)) {
            Some(SpirvType::Int { width, signed }) => (*width, *signed),
            _ => (32, false),
        };
        let comps = self.eval_val(idx_id)?.as_components();
        if comps.is_empty() {
            return Err(CompileError::Unsupported(
                "index operand has 0 components".into(),
            ));
        }
        if comps.len() >= 4 && self.fb.func.dfg.value_type(comps[0]) == types::I64 {
            let max32 = self.fb.ins().iconst(types::I64, u32::MAX as i64);
            let oob32 = self.fb.ins().iconst(types::I32, -1);
            let mut v = self.splat_i32(0);
            for lane in 0..4u8 {
                let idx64 = comps[lane as usize];
                let ok = self.fb.ins().icmp(IntCC::UnsignedLessThan, idx64, max32);
                let lo = self.fb.ins().ireduce(types::I32, idx64);
                let sat = self.fb.ins().select(ok, lo, oob32);
                v = self.fb.ins().insertlane(v, sat, lane);
            }
            Ok(v)
        } else if self.fb.func.dfg.value_type(comps[0]) == types::I32X4 {
            let norm = if int_width < 32 {
                self.normalize_small_int_vec(comps[0], int_width, is_signed)
            } else {
                comps[0]
            };
            if is_signed {
                let zero = self.splat_i32(0);
                let neg = self.fb.ins().icmp(IntCC::SignedLessThan, norm, zero);
                Ok(self.fb.ins().bor(norm, neg))
            } else {
                Ok(norm)
            }
        } else {
            Err(CompileError::Unsupported(
                "index operand must be integer scalar".into(),
            ))
        }
    }

    /// Add an `OpPtrAccessChain` `Element` step (`idx * stride`) to an `I32X4`
    /// buffer/workgroup/push-constant byte offset. Per SPIR-V §3.42.19, `Element` is always
    /// treated as signed (even when `Signedness = 0`), allowing valid in-bounds negative steps
    /// while avoiding `i64` multiplication overflow and 64-bit truncation, saturating
    /// underflow/overflow to sticky `u32::MAX`, and never un-saturating a lane already at
    /// `u32::MAX`.
    fn emit_checked_ptr_access_step(
        &mut self,
        byte_offset: &mut Option<Variable>,
        const_offset: &mut Option<u32>,
        idx_id: u32,
        stride: u32,
    ) -> Result<(), CompileError> {
        let idx_ty = self
            .ssa_types
            .get(&idx_id)
            .copied()
            .or_else(|| self.spv.consts.get(&idx_id).and_then(|c| c.ty_id(None)));
        let Some(&SpirvType::Int {
            width: int_width, ..
        }) = idx_ty.and_then(|t| self.spv.types.get(&t))
        else {
            return Err(CompileError::Unsupported(
                "OpPtrAccessChain Element operand must be integer scalar".into(),
            ));
        };

        if let Some(SpirvConst::Scalar { bits, .. }) = self.spv.consts.get(&idx_id) {
            // SPIR-V §3.42.19: Element in OpPtrAccessChain is always treated as signed.
            let val_i128: i128 = match int_width {
                64 => (*bits as i64) as i128,
                16 => (*bits as i16) as i128,
                8 => (*bits as i8) as i128,
                _ => (*bits as i32) as i128,
            };
            let delta_i128 = val_i128 * (stride as i128);
            if byte_offset.is_none() {
                if let Some(base) = *const_offset {
                    let next = (base as i128) + delta_i128;
                    if next >= 0 && next < (u32::MAX as i128) {
                        *const_offset = Some(next as u32);
                        return Ok(());
                    }
                    *const_offset = None;
                    let oob = self.splat_i32(-1);
                    *byte_offset = Some(self.new_opt_tracked_var(types::I32X4, oob));
                    return Ok(());
                }
            }
            *const_offset = const_offset.and_then(|base| {
                let next = (base as i128) + delta_i128;
                if next >= 0 && next < (u32::MAX as i128) {
                    Some(next as u32)
                } else {
                    None
                }
            });
            if delta_i128 == 0 {
                return Ok(());
            }
            let bo_var = self.materialize_ptr_byte_offset(*const_offset, byte_offset);
            if delta_i128 > 0 {
                if delta_i128 >= u32::MAX as i128 {
                    let oob = self.splat_i32(-1);
                    self.fb.def_var(bo_var, oob);
                } else {
                    let mut dummy_co = None;
                    self.emit_checked_buf_offset_const(
                        byte_offset,
                        &mut dummy_co,
                        delta_i128 as u32,
                    );
                }
            } else {
                let abs_d = -delta_i128;
                if abs_d >= u32::MAX as i128 {
                    let oob = self.splat_i32(-1);
                    self.fb.def_var(bo_var, oob);
                } else {
                    let d_v = self.splat_i32(abs_d as i32);
                    let oob_v = self.splat_i32(-1);
                    let cur = self.fb.use_var(bo_var);
                    let was_oob = self.fb.ins().icmp(IntCC::Equal, cur, oob_v);
                    let underflow = self.fb.ins().icmp(IntCC::UnsignedLessThan, cur, d_v);
                    let diff = self.fb.ins().isub(cur, d_v);
                    let bad = self.fb.ins().bor(was_oob, underflow);
                    let next = self.fb.ins().bor(diff, bad);
                    self.fb.def_var(bo_var, next);
                }
            }
            return Ok(());
        }

        let prev_co = const_offset.take();
        if stride == 0 {
            if byte_offset.is_none() {
                *const_offset = prev_co;
            }
            return Ok(());
        }
        let bo_var = self.materialize_ptr_byte_offset(prev_co, byte_offset);
        let idx64 = self.eval_index_i64x4(idx_id, true)?;
        let cur = self.fb.use_var(bo_var);
        let max_mag = (u32::MAX as i64) / (stride as i64);
        let max_mag_v = self.fb.ins().iconst(types::I64, max_mag);
        let min_mag_v = self.fb.ins().iconst(types::I64, -max_mag);
        let limit64 = self.fb.ins().iconst(types::I64, u32::MAX as i64);
        let oob32 = self.fb.ins().iconst(types::I32, -1);
        let mut next = self.zero_vec(types::I32X4);
        for lane in 0..4u8 {
            let cur32 = self.fb.ins().extractlane(cur, lane);
            let not_oob = self.fb.ins().icmp_imm_u(IntCC::NotEqual, cur32, -1);
            let cur64 = self.fb.ins().uextend(types::I64, cur32);
            let i64_val = idx64[lane as usize];
            let ge = self
                .fb
                .ins()
                .icmp(IntCC::SignedGreaterThanOrEqual, i64_val, min_mag_v);
            let le = self
                .fb
                .ins()
                .icmp(IntCC::SignedLessThanOrEqual, i64_val, max_mag_v);
            let idx_ok = self.fb.ins().band(ge, le);
            let delta64 = self.fb.ins().imul_imm_u(i64_val, stride as i64);
            let sum64 = self.fb.ins().iadd(cur64, delta64);
            let in_range = self.fb.ins().icmp(IntCC::UnsignedLessThan, sum64, limit64);
            let ok0 = self.fb.ins().band(not_oob, idx_ok);
            let ok = self.fb.ins().band(ok0, in_range);
            let sum32 = self.fb.ins().ireduce(types::I32, sum64);
            let lane_res = self.fb.ins().select(ok, sum32, oob32);
            next = self.fb.ins().insertlane(next, lane_res, lane);
        }
        self.fb.def_var(bo_var, next);
        Ok(())
    }

    pub(super) fn const_u32(&self, id: u32) -> Option<u32> {
        match self.spv.consts.get(&id) {
            Some(SpirvConst::Scalar { bits, .. }) => Some(*bits as u32),
            _ => None,
        }
    }

    /// Extract a compile-time `u32` constant for logical component `comp` of either a scalar
    /// `OpConstant` or an `OpConstantComposite` vector.
    pub(super) fn const_u32_component(&self, id: u32, comp: usize) -> Option<u32> {
        match self.spv.consts.get(&id) {
            Some(SpirvConst::Scalar { bits, .. }) => Some(*bits as u32),
            Some(SpirvConst::Composite { constituents, .. }) => {
                let cid = *constituents.get(comp).or_else(|| constituents.last())?;
                self.const_u32(cid)
            }
            _ => None,
        }
    }

    /// Add a constant unsigned byte offset to a `I32X4` buffer byte offset, saturating
    /// overflowing lanes to `u32::MAX` (sticky OOB sentinel).
    fn emit_checked_buf_offset_const(
        &mut self,
        byte_offset: &mut Option<Variable>,
        const_offset: &mut Option<u32>,
        delta_u32: u32,
    ) {
        if byte_offset.is_none() {
            if let Some(c) = *const_offset {
                if let Some(n) = c.checked_add(delta_u32).filter(|&n| n < u32::MAX) {
                    *const_offset = Some(n);
                    return;
                }
                *const_offset = None;
                let oob = self.splat_i32(-1);
                *byte_offset = Some(self.new_opt_tracked_var(types::I32X4, oob));
                return;
            }
        }
        *const_offset = const_offset
            .and_then(|c| c.checked_add(delta_u32))
            .filter(|&n| n < u32::MAX);
        if delta_u32 != 0 {
            let bo_var = self.materialize_ptr_byte_offset(*const_offset, byte_offset);
            let off_v = self.splat_i32(delta_u32 as i32);
            let cur = self.fb.use_var(bo_var);
            let sum = self.fb.ins().iadd(cur, off_v);
            let ovf = self.fb.ins().icmp(IntCC::UnsignedLessThan, sum, cur);
            let next = self.fb.ins().bor(sum, ovf);
            self.fb.def_var(bo_var, next);
        }
    }

    /// Add `idx * stride` to an `I32X4` buffer/workgroup/push-constant byte offset, saturating
    /// any negative signed index, >32-bit index, `idx * stride` overflow, or `cur + delta`
    /// overflow to `u32::MAX` (`0xFFFF_FFFF`), which is guaranteed OOB because descriptor sizes
    /// are capped at `maxStorageBufferRange == u32::MAX`.
    fn emit_checked_buf_offset_step(
        &mut self,
        byte_offset: &mut Option<Variable>,
        const_offset: &mut Option<u32>,
        idx_id: u32,
        stride: u32,
    ) -> Result<(), CompileError> {
        let idx_ty = self
            .ssa_types
            .get(&idx_id)
            .copied()
            .or_else(|| self.spv.consts.get(&idx_id).and_then(|c| c.ty_id(None)));
        let (is_signed, int_width) = match idx_ty.and_then(|t| self.spv.types.get(&t)) {
            Some(SpirvType::Int { width, signed }) => (*signed, *width),
            _ => (false, 32),
        };

        // Compile-time constant index: update `const_offset` accurately and avoid dynamic mul.
        if let Some(SpirvConst::Scalar { bits, .. }) = self.spv.consts.get(&idx_id) {
            let is_neg = is_signed
                && match int_width {
                    64 => (*bits as i64) < 0,
                    16 => (*bits as i16) < 0,
                    8 => (*bits as i8) < 0,
                    _ => (*bits as i32) < 0,
                };
            let val_u64 = match int_width {
                64 => *bits,
                16 => (*bits as u16) as u64,
                8 => (*bits as u8) as u64,
                _ => (*bits as u32) as u64,
            };
            if is_neg || val_u64 > u32::MAX as u64 {
                *const_offset = None;
                let oob = self.splat_i32(-1);
                if let Some(bo_var) = *byte_offset {
                    self.fb.def_var(bo_var, oob);
                } else {
                    *byte_offset = Some(self.new_opt_tracked_var(types::I32X4, oob));
                }
                return Ok(());
            }
            let c = val_u64 as u32;
            let Some(delta) = c.checked_mul(stride) else {
                *const_offset = None;
                let oob = self.splat_i32(-1);
                if let Some(bo_var) = *byte_offset {
                    self.fb.def_var(bo_var, oob);
                } else {
                    *byte_offset = Some(self.new_opt_tracked_var(types::I32X4, oob));
                }
                return Ok(());
            };
            self.emit_checked_buf_offset_const(byte_offset, const_offset, delta);
            return Ok(());
        }

        let prev_co = const_offset.take();
        let comps = self.eval_val(idx_id)?.as_components();
        if comps.is_empty() {
            return Err(CompileError::Unsupported(
                "index operand has 0 components".into(),
            ));
        }

        let bo_var = self.materialize_ptr_byte_offset(prev_co, byte_offset);
        let cur = self.fb.use_var(bo_var);
        if comps.len() >= 4 && self.fb.func.dfg.value_type(comps[0]) == types::I64 {
            let max_idx_u64: u64 = u32::MAX.checked_div(stride).map_or(
                if is_signed { i64::MAX as u64 } else { u64::MAX },
                u64::from,
            );
            let max_v64 = self.fb.ins().iconst(types::I64, max_idx_u64 as i64);
            let oob32 = self.fb.ins().iconst(types::I32, -1);
            let stride32 = self.fb.ins().iconst(types::I32, stride as i64);
            let mut next = self.zero_vec(types::I32X4);
            for lane in 0..4u8 {
                let idx64 = comps[lane as usize];
                let in_r = self
                    .fb
                    .ins()
                    .icmp(IntCC::UnsignedLessThanOrEqual, idx64, max_v64);
                let cur32 = self.fb.ins().extractlane(cur, lane);
                let idx32 = self.fb.ins().ireduce(types::I32, idx64);
                let delta32 = self.fb.ins().imul(idx32, stride32);
                let sum32 = self.fb.ins().iadd(cur32, delta32);
                let no_add_ovf =
                    self.fb
                        .ins()
                        .icmp(IntCC::UnsignedGreaterThanOrEqual, sum32, cur32);
                let ok = self.fb.ins().band(in_r, no_add_ovf);
                let lane_res = self.fb.ins().select(ok, sum32, oob32);
                next = self.fb.ins().insertlane(next, lane_res, lane);
            }
            self.fb.def_var(bo_var, next);
            return Ok(());
        }

        if self.fb.func.dfg.value_type(comps[0]) != types::I32X4 {
            return Err(CompileError::Unsupported(
                "index operand must be integer scalar".into(),
            ));
        }
        let idx_v = self.normalize_small_int_vec(comps[0], int_width, is_signed);
        if stride == 0 {
            if is_signed {
                let zero_v = self.zero_vec(types::I32X4);
                let neg = self.fb.ins().icmp(IntCC::SignedLessThan, idx_v, zero_v);
                let next = self.fb.ins().bor(cur, neg);
                self.fb.def_var(bo_var, next);
            }
            return Ok(());
        }

        // For `stride >= 2`, `u32::MAX / stride <= 0x7FFF_FFFF`, so one unsigned compare catches
        // both negative signed indices and positive multiplication overflow simultaneously.
        let max_idx: u32 = if is_signed && stride == 1 {
            i32::MAX as u32
        } else {
            u32::MAX / stride
        };
        let delta = if stride == 1 {
            idx_v
        } else {
            let stride_v = self.splat_i32(stride as i32);
            self.fb.ins().imul(idx_v, stride_v)
        };
        let sum = self.fb.ins().iadd(cur, delta);
        let add_ovf = self.fb.ins().icmp(IntCC::UnsignedLessThan, sum, cur);
        let any_ovf = if max_idx == u32::MAX {
            add_ovf
        } else {
            let max_v = self.splat_i32(max_idx as i32);
            let mul_ovf = self.fb.ins().icmp(IntCC::UnsignedGreaterThan, idx_v, max_v);
            self.fb.ins().bor(mul_ovf, add_ovf)
        };
        let next = self.fb.ins().bor(sum, any_ovf);
        self.fb.def_var(bo_var, next);
        Ok(())
    }

    pub(super) fn eval_index_i32x4(&mut self, idx_id: u32) -> Result<Value, CompileError> {
        let comps = self.eval_val(idx_id)?.as_components();
        if comps.is_empty() {
            return Err(CompileError::Unsupported(
                "index operand has 0 components".into(),
            ));
        }
        if comps.len() >= 4 && self.fb.func.dfg.value_type(comps[0]) == types::I64 {
            let mut v = self.splat_i32(0);
            for lane in 0..4u8 {
                let r = self.fb.ins().ireduce(types::I32, comps[lane as usize]);
                v = self.fb.ins().insertlane(v, r, lane);
            }
            Ok(v)
        } else if self.fb.func.dfg.value_type(comps[0]) == types::I32X4 {
            let idx_ty = self
                .ssa_types
                .get(&idx_id)
                .copied()
                .or_else(|| self.spv.consts.get(&idx_id).and_then(|c| c.ty_id(None)));
            let (int_width, is_signed) = match idx_ty.and_then(|t| self.spv.types.get(&t)) {
                Some(SpirvType::Int { width, signed }) => (*width, *signed),
                _ => (32, false),
            };
            Ok(self.normalize_small_int_vec(comps[0], int_width, is_signed))
        } else {
            Err(CompileError::Unsupported(
                "index operand must be integer scalar".into(),
            ))
        }
    }

    /// Checked 64-bit `RawAddr` step (`cur + idx * stride`), poisoning any lane to `0` (null)
    /// when `cur == 0`, multiplication overflows, or 64-bit address addition wraps around.
    /// When `allow_negative` is `true` (`OpPtrAccessChain`, SPIR-V §3.42.19), `idx` is treated
    /// as signed and may step backward within bounds without underflowing past `0`.
    /// When `allow_negative` is `false` (`OpAccessChain`), signed negative indices also poison.
    fn emit_checked_raw_addr_step(
        &mut self,
        addrs: &[Variable; 4],
        idx_id: u32,
        stride: u32,
        allow_negative: bool,
    ) -> Result<(), CompileError> {
        let idx64 = self.eval_index_i64x4(idx_id, allow_negative)?;
        let idx_ty = self
            .ssa_types
            .get(&idx_id)
            .copied()
            .or_else(|| self.spv.consts.get(&idx_id).and_then(|c| c.ty_id(None)));
        let type_signed = matches!(
            idx_ty.and_then(|t| self.spv.types.get(&t)),
            Some(SpirvType::Int { signed: true, .. })
        );
        let stride64 = self.fb.ins().iconst(types::I64, stride as i64);
        let zero64 = self.fb.ins().iconst(types::I64, 0);
        for lane in 0..4 {
            let cur = self.fb.use_var(addrs[lane]);
            let non_null = self.fb.ins().icmp_imm_u(IntCC::NotEqual, cur, 0);
            let idx = idx64[lane];
            let delta = self.fb.ins().imul(idx, stride64);
            let added = self.fb.ins().iadd(cur, delta);
            let ok = if allow_negative {
                let hi = self.fb.ins().smulhi(idx, stride64);
                let sign_ext = self.fb.ins().sshr_imm_u(delta, 63);
                let mul_ok = self.fb.ins().icmp(IntCC::Equal, hi, sign_ext);
                let delta_neg = self.fb.ins().icmp_imm_s(IntCC::SignedLessThan, delta, 0);
                let no_wrap_pos = self
                    .fb
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, added, cur);
                let no_wrap_neg = self
                    .fb
                    .ins()
                    .icmp(IntCC::UnsignedLessThanOrEqual, added, cur);
                let add_ok = self.fb.ins().select(delta_neg, no_wrap_neg, no_wrap_pos);
                let ok0 = self.fb.ins().band(non_null, mul_ok);
                self.fb.ins().band(ok0, add_ok)
            } else {
                let hi = self.fb.ins().umulhi(idx, stride64);
                let mul_ok = self.fb.ins().icmp_imm_u(IntCC::Equal, hi, 0);
                let add_ok = self
                    .fb
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, added, cur);
                let ok0 = self.fb.ins().band(non_null, mul_ok);
                let mut ok = self.fb.ins().band(ok0, add_ok);
                if type_signed {
                    let non_neg = self
                        .fb
                        .ins()
                        .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, idx, 0);
                    ok = self.fb.ins().band(ok, non_neg);
                }
                ok
            };
            let next = self.fb.ins().select(ok, added, zero64);
            self.fb.def_var(addrs[lane], next);
        }
        Ok(())
    }

    pub(super) fn eval_index_i64x4(
        &mut self,
        idx_id: u32,
        force_signed: bool,
    ) -> Result<[Value; 4], CompileError> {
        let comps = self.eval_val(idx_id)?.as_components();
        if comps.is_empty() {
            return Err(CompileError::Unsupported(
                "index operand has 0 components".into(),
            ));
        }
        let ty = self.fb.func.dfg.value_type(comps[0]);
        if comps.len() >= 4 && ty == types::I64 {
            return Ok([comps[0], comps[1], comps[2], comps[3]]);
        }
        if ty != types::I32X4 {
            return Err(CompileError::Unsupported(
                "index operand must be integer scalar".into(),
            ));
        }
        let idx_ty = self
            .ssa_types
            .get(&idx_id)
            .copied()
            .or_else(|| self.spv.consts.get(&idx_id).and_then(|c| c.ty_id(None)));
        let (int_width, type_signed) = match idx_ty.and_then(|t| self.spv.types.get(&t)) {
            Some(SpirvType::Int { width, signed }) => (*width, *signed),
            _ => (32, false),
        };
        let is_signed = force_signed || type_signed;
        let norm = if int_width < 32 {
            self.normalize_small_int_vec(comps[0], int_width, is_signed)
        } else {
            comps[0]
        };
        let mut out = [Value::from_u32(0); 4];
        for lane in 0..4u8 {
            let s = self.fb.ins().extractlane(norm, lane);
            out[lane as usize] = if is_signed {
                self.fb.ins().sextend(types::I64, s)
            } else {
                self.fb.ins().uextend(types::I64, s)
            };
        }
        Ok(out)
    }

    pub(super) fn clone_ptr_fresh(&mut self, ptr: PtrVal) -> PtrVal {
        match ptr {
            PtrVal::Local {
                storage,
                comp_offset,
                dyn_comp_offset,
                dyn_oob,
                dyn_stride,
                dyn_max_offset,
                pointee_ty,
                ptr_bounds,
            } => {
                let d = dyn_comp_offset.map(|v| {
                    let val = self.fb.use_var(v);
                    self.new_opt_tracked_var(types::I32X4, val)
                });
                let oob = dyn_oob.map(|v| {
                    let val = self.fb.use_var(v);
                    self.new_opt_tracked_var(types::I32X4, val)
                });
                PtrVal::Local {
                    storage,
                    comp_offset,
                    dyn_comp_offset: d,
                    dyn_oob: oob,
                    dyn_stride,
                    dyn_max_offset,
                    pointee_ty,
                    ptr_bounds,
                }
            }
            PtrVal::Buffer {
                set,
                binding,
                arr_elem,
                dyn_binding,
                is_desc_array,
                is_readonly_ubo,
                const_offset,
                byte_offset,
                pointee_ty,
                matrix_stride,
                row_major,
            } => {
                let bo = byte_offset.map(|v| {
                    let val = self.fb.use_var(v);
                    self.new_opt_tracked_var(types::I32X4, val)
                });
                let db = dyn_binding.map(|v| {
                    let cur = self.fb.use_var(v);
                    self.new_opt_tracked_var(types::I32X4, cur)
                });
                PtrVal::Buffer {
                    set,
                    binding,
                    arr_elem,
                    dyn_binding: db,
                    is_desc_array,
                    is_readonly_ubo,
                    const_offset,
                    byte_offset: bo,
                    pointee_ty,
                    matrix_stride,
                    row_major,
                }
            }
            PtrVal::PushConstant {
                const_offset,
                byte_offset,
                pointee_ty,
                matrix_stride,
                row_major,
            } => {
                let bo = byte_offset.map(|v| {
                    let val = self.fb.use_var(v);
                    self.new_opt_tracked_var(types::I32X4, val)
                });
                PtrVal::PushConstant {
                    const_offset,
                    byte_offset: bo,
                    pointee_ty,
                    matrix_stride,
                    row_major,
                }
            }
            PtrVal::Workgroup {
                const_offset,
                byte_offset,
                pointee_ty,
                matrix_stride,
                row_major,
            } => {
                let bo = byte_offset.map(|v| {
                    let val = self.fb.use_var(v);
                    self.new_opt_tracked_var(types::I32X4, val)
                });
                PtrVal::Workgroup {
                    const_offset,
                    byte_offset: bo,
                    pointee_ty,
                    matrix_stride,
                    row_major,
                }
            }
            PtrVal::RawAddr {
                addrs,
                bounds,
                pointee_ty,
                matrix_stride,
                row_major,
                is_image,
                is_readonly,
            } => {
                let mut new_addrs = addrs;
                for lane in 0..4 {
                    let v = self.fb.use_var(addrs[lane]);
                    new_addrs[lane] = self.new_opt_tracked_var(types::I64, v);
                }
                let new_bounds = bounds.map(|(bv, ev)| {
                    let mut nb = bv;
                    let mut ne = ev;
                    for lane in 0..4 {
                        let b = self.fb.use_var(bv[lane]);
                        let e = self.fb.use_var(ev[lane]);
                        nb[lane] = self.new_opt_tracked_var(types::I64, b);
                        ne[lane] = self.new_opt_tracked_var(types::I64, e);
                    }
                    (nb, ne)
                });
                PtrVal::RawAddr {
                    addrs: new_addrs,
                    bounds: new_bounds,
                    pointee_ty,
                    matrix_stride,
                    row_major,
                    is_image,
                    is_readonly,
                }
            }
            PtrVal::Builtin {
                builtin,
                is_output,
                comp,
                dyn_comp,
                arr_len,
                pointee_ty,
            } => {
                let dc = dyn_comp.map(|v| {
                    let cur = self.fb.use_var(v);
                    self.new_tracked_var(types::I32X4, cur)
                });
                PtrVal::Builtin {
                    builtin,
                    is_output,
                    comp,
                    dyn_comp: dc,
                    arr_len,
                    pointee_ty,
                }
            }
            PtrVal::VsInput {
                scalar_slot,
                dyn_slot,
                pointee_ty,
            } => {
                let ds = dyn_slot.map(|v| {
                    let cur = self.fb.use_var(v);
                    self.new_tracked_var(types::I32X4, cur)
                });
                PtrVal::VsInput {
                    scalar_slot,
                    dyn_slot: ds,
                    pointee_ty,
                }
            }
            PtrVal::VsOutput {
                scalar_slot,
                dyn_slot,
                pointee_ty,
            } => {
                let ds = dyn_slot.map(|v| {
                    let cur = self.fb.use_var(v);
                    self.new_tracked_var(types::I32X4, cur)
                });
                PtrVal::VsOutput {
                    scalar_slot,
                    dyn_slot: ds,
                    pointee_ty,
                }
            }
            PtrVal::FsInput {
                scalar_slot,
                dyn_slot,
                flat,
                no_perspective,
                centroid,
                pointee_ty,
            } => {
                let ds = dyn_slot.map(|v| {
                    let cur = self.fb.use_var(v);
                    self.new_tracked_var(types::I32X4, cur)
                });
                PtrVal::FsInput {
                    scalar_slot,
                    dyn_slot: ds,
                    flat,
                    no_perspective,
                    centroid,
                    pointee_ty,
                }
            }
            PtrVal::GsInputBlock {
                vert_ptr,
                struct_ty,
                base_slot,
            } => {
                let vp = self.fb.use_var(vert_ptr);
                PtrVal::GsInputBlock {
                    vert_ptr: self.new_tracked_var(self.ptr_ty, vp),
                    struct_ty,
                    base_slot,
                }
            }
            PtrVal::GsInputBuiltin {
                vert_ptr,
                builtin,
                comp,
                dyn_comp,
                pointee_ty,
            } => {
                let vp = self.fb.use_var(vert_ptr);
                let dc = dyn_comp.map(|v| {
                    let cur = self.fb.use_var(v);
                    self.new_tracked_var(types::I32X4, cur)
                });
                PtrVal::GsInputBuiltin {
                    vert_ptr: self.new_tracked_var(self.ptr_ty, vp),
                    builtin,
                    comp,
                    dyn_comp: dc,
                    pointee_ty,
                }
            }
            PtrVal::GsInputVarying {
                vert_ptr,
                scalar_slot,
                dyn_slot,
                pointee_ty,
            } => {
                let vp = self.fb.use_var(vert_ptr);
                let ds = dyn_slot.map(|v| {
                    let cur = self.fb.use_var(v);
                    self.new_tracked_var(types::I32X4, cur)
                });
                PtrVal::GsInputVarying {
                    vert_ptr: self.new_tracked_var(self.ptr_ty, vp),
                    scalar_slot,
                    dyn_slot: ds,
                    pointee_ty,
                }
            }
            PtrVal::GsOutput {
                scalar_slot,
                dyn_slot,
                pointee_ty,
            } => {
                let ds = dyn_slot.map(|v| {
                    let cur = self.fb.use_var(v);
                    self.new_tracked_var(types::I32X4, cur)
                });
                PtrVal::GsOutput {
                    scalar_slot,
                    dyn_slot: ds,
                    pointee_ty,
                }
            }
            PtrVal::UniformConstant {
                set,
                binding,
                arr_elem,
                dyn_binding,
                pointee_ty,
            } => {
                let db = dyn_binding.map(|v| {
                    let cur = self.fb.use_var(v);
                    self.new_tracked_var(types::I32X4, cur)
                });
                PtrVal::UniformConstant {
                    set,
                    binding,
                    arr_elem,
                    dyn_binding: db,
                    pointee_ty,
                }
            }
            PtrVal::RayQuery {
                storage,
                elem_offset,
                dyn_elem_offset,
                total_elems,
                pointee_ty,
            } => {
                let de = dyn_elem_offset.map(|v| {
                    let cur = self.fb.use_var(v);
                    self.new_tracked_var(types::I32X4, cur)
                });
                PtrVal::RayQuery {
                    storage,
                    elem_offset,
                    dyn_elem_offset: de,
                    total_elems,
                    pointee_ty,
                }
            }
            PtrVal::FsOutput {
                location,
                comp_offset,
                dyn_loc,
                dyn_comp,
                pointee_ty,
            } => {
                let dl = dyn_loc.map(|v| {
                    let cur = self.fb.use_var(v);
                    self.new_tracked_var(types::I32X4, cur)
                });
                let dc = dyn_comp.map(|v| {
                    let cur = self.fb.use_var(v);
                    self.new_tracked_var(types::I32X4, cur)
                });
                PtrVal::FsOutput {
                    location,
                    comp_offset,
                    dyn_loc: dl,
                    dyn_comp: dc,
                    pointee_ty,
                }
            }
            other => other,
        }
    }

    pub(super) fn emit_ptr_access_chain(&mut self, inst: &SpirvInst) -> Result<(), CompileError> {
        let (res_ty, res_id) = self.inst_result_pair(inst)?;
        let base_id = inst.operands[2];
        let elem_idx_id = inst.operands[3];
        let indices = &inst.operands[4..];
        self.verify_ptr_storage_class(res_ty, base_id, "OpPtrAccessChain")?;
        let base_ptr = self.resolve_ptr(base_id)?;
        let mut ptr = self.clone_ptr_fresh(base_ptr);

        // First advance base pointer by `Element * array_stride`.
        let base_ptr_ty = self.ssa_types.get(&base_id).copied().unwrap_or(0);
        let dec_stride = self
            .spv
            .decorations
            .get(&base_ptr_ty)
            .and_then(|d| d.array_stride)
            .or_else(|| {
                self.spv
                    .decorations
                    .get(&res_ty)
                    .and_then(|d| d.array_stride)
            })
            .unwrap_or(0);

        match &mut ptr {
            // Descriptors have no stride to step by; only the indexes after Element select one.
            PtrVal::Buffer {
                is_desc_array: true,
                ..
            } => {
                if self.const_u32(elem_idx_id) != Some(0) {
                    return Err(CompileError::Unsupported(
                        "OpPtrAccessChain cannot step over an array of descriptors".into(),
                    ));
                }
            }
            PtrVal::RawAddr {
                addrs,
                bounds,
                pointee_ty,
                is_image,
                ..
            } => {
                // Vulkan §16.1 forbids OpPtrAccessChain on Image texel pointers (which carry
                // single-texel bounds). Check both the provenance flag and SPIR-V type so
                // OpCopyObject / OpSelect cannot launder an image texel pointer.
                if *is_image
                    || matches!(
                        self.spv.types.get(&base_ptr_ty),
                        Some(SpirvType::Pointer {
                            storage_class: StorageClass::Image,
                            ..
                        })
                    )
                {
                    return Err(CompileError::Unsupported(
                        "OpPtrAccessChain is not allowed on StorageClass::Image pointers".into(),
                    ));
                }
                let _ = bounds;
                let stride = if dec_stride != 0 {
                    dec_stride
                } else {
                    self.spv.type_byte_size(*pointee_ty).max(1)
                };
                // SPIR-V §3.42.19: Element in OpPtrAccessChain is always treated as signed.
                self.emit_checked_raw_addr_step(addrs, elem_idx_id, stride, true)?;
            }
            PtrVal::Buffer {
                const_offset,
                byte_offset,
                pointee_ty,
                ..
            }
            | PtrVal::PushConstant {
                const_offset,
                byte_offset,
                pointee_ty,
                ..
            }
            | PtrVal::Workgroup {
                const_offset,
                byte_offset,
                pointee_ty,
                ..
            } => {
                let stride = if dec_stride != 0 {
                    dec_stride
                } else {
                    self.spv.type_byte_size(*pointee_ty).max(1)
                };
                self.emit_checked_ptr_access_step(byte_offset, const_offset, elem_idx_id, stride)?;
            }
            _ => {
                return Err(CompileError::Unsupported(
                    "OpPtrAccessChain on unsupported pointer storage class".into(),
                ));
            }
        }
        self.apply_access_chain_indices(res_ty, res_id, ptr, indices)
    }

    pub(super) fn emit_access_chain(&mut self, inst: &SpirvInst) -> Result<(), CompileError> {
        let (res_ty, res_id) = self.inst_result_pair(inst)?;
        let base_id = inst.operands[2];
        let indices = &inst.operands[3..];
        self.verify_ptr_storage_class(res_ty, base_id, "OpAccessChain")?;
        let base_ptr = self.resolve_ptr(base_id)?;
        let ptr = self.clone_ptr_fresh(base_ptr);
        self.apply_access_chain_indices(res_ty, res_id, ptr, indices)
    }

    pub(super) fn apply_access_chain_indices(
        &mut self,
        res_ty: u32,
        res_id: u32,
        mut ptr: PtrVal,
        indices: &[u32],
    ) -> Result<(), CompileError> {
        for &idx_id in indices {
            match &mut ptr {
                PtrVal::StageBlock {
                    struct_ty,
                    base_slot,
                    is_output,
                    flat,
                    no_perspective,
                    centroid,
                } => {
                    let m = self.const_u32(idx_id).ok_or_else(|| {
                        CompileError::Unsupported("non-constant index into interface block".into())
                    })?;
                    let sty = *struct_ty;
                    let bslot = *base_slot;
                    let is_out = *is_output;
                    let blk_flat = *flat;
                    let blk_nopersp = *no_perspective;
                    let blk_centroid = *centroid;
                    let mty = match self.spv.types.get(&sty) {
                        Some(SpirvType::Struct { member_tys, .. }) => {
                            *member_tys.get(m as usize).ok_or_else(|| {
                                CompileError::Unsupported(
                                    "interface block member index out of bounds".into(),
                                )
                            })?
                        }
                        _ => 0,
                    };
                    if let Some(&bi) = self.spv.member_builtins.get(&(sty, m)) {
                        if !Self::builtin_allowed_for_stage(self.stage, bi, is_out) {
                            return Err(CompileError::Unsupported(format!(
                                "BuiltIn::{bi:?} (output={is_out}) is not valid in {:?} stage",
                                self.stage
                            )));
                        }
                        let arr_len = match self.spv.types.get(&mty) {
                            Some(SpirvType::Array { len_const_id, .. }) => {
                                self.const_u32(*len_const_id).unwrap_or(1) as usize
                            }
                            _ => 1,
                        };
                        ptr = PtrVal::Builtin {
                            builtin: bi,
                            is_output: is_out,
                            comp: None,
                            dyn_comp: None,
                            arr_len,
                            pointee_ty: mty,
                        };
                    } else {
                        let slot = stage_io_member_slot(self.spv, sty, m as usize, bslot);
                        let max_slot = stage_io_max_scalar_slot(self.spv, mty, slot);
                        self.max_varying_scalars = self.max_varying_scalars.max(max_slot);
                        let m_flat = blk_flat || self.spv.member_flat.contains(&(sty, m));
                        let m_nopersp =
                            blk_nopersp || self.spv.member_no_perspective.contains(&(sty, m));
                        let m_centroid =
                            blk_centroid || self.spv.member_centroid.contains(&(sty, m));
                        ptr = match (self.stage, is_out) {
                            (CompileStage::Vertex, true) => PtrVal::VsOutput {
                                scalar_slot: slot,
                                dyn_slot: None,
                                pointee_ty: mty,
                            },
                            (CompileStage::Vertex, false) => PtrVal::VsInput {
                                scalar_slot: slot,
                                dyn_slot: None,
                                pointee_ty: mty,
                            },
                            (CompileStage::Geometry, true) => PtrVal::GsOutput {
                                scalar_slot: slot,
                                dyn_slot: None,
                                pointee_ty: mty,
                            },
                            _ => PtrVal::FsInput {
                                scalar_slot: slot,
                                dyn_slot: None,
                                flat: m_flat,
                                no_perspective: m_nopersp,
                                centroid: m_centroid,
                                pointee_ty: mty,
                            },
                        };
                    }
                }
                PtrVal::GsInputArray {
                    builtin,
                    base_slot,
                    vert_ty,
                    ..
                } => {
                    let bi_opt = *builtin;
                    let bslot = *base_slot;
                    let vty = *vert_ty;
                    let vp = self.compute_gs_in_vert_ptr(idx_id)?;
                    let vp_var = self.new_tracked_var(self.ptr_ty, vp);
                    if let Some(bi) = bi_opt {
                        ptr = PtrVal::GsInputBuiltin {
                            vert_ptr: vp_var,
                            builtin: bi,
                            comp: None,
                            dyn_comp: None,
                            pointee_ty: vty,
                        };
                    } else if matches!(
                        self.spv.types.get(&vty),
                        Some(SpirvType::Struct { is_block: true, .. })
                    ) {
                        ptr = PtrVal::GsInputBlock {
                            vert_ptr: vp_var,
                            struct_ty: vty,
                            base_slot: bslot,
                        };
                    } else {
                        ptr = PtrVal::GsInputVarying {
                            vert_ptr: vp_var,
                            scalar_slot: bslot,
                            dyn_slot: None,
                            pointee_ty: vty,
                        };
                    }
                }
                PtrVal::GsInputBlock {
                    vert_ptr,
                    struct_ty,
                    base_slot,
                } => {
                    let m = self.const_u32(idx_id).ok_or_else(|| {
                        CompileError::Unsupported("non-constant index into GS input block".into())
                    })?;
                    let vp = *vert_ptr;
                    let sty = *struct_ty;
                    let bslot = *base_slot;
                    let mty = match self.spv.types.get(&sty) {
                        Some(SpirvType::Struct { member_tys, .. }) => {
                            *member_tys.get(m as usize).ok_or_else(|| {
                                CompileError::Unsupported(
                                    "interface block member index out of bounds".into(),
                                )
                            })?
                        }
                        _ => 0,
                    };
                    if let Some(&bi) = self.spv.member_builtins.get(&(sty, m)) {
                        ptr = PtrVal::GsInputBuiltin {
                            vert_ptr: vp,
                            builtin: bi,
                            comp: None,
                            dyn_comp: None,
                            pointee_ty: mty,
                        };
                    } else {
                        let slot = stage_io_member_slot(self.spv, sty, m as usize, bslot);
                        ptr = PtrVal::GsInputVarying {
                            vert_ptr: vp,
                            scalar_slot: slot,
                            dyn_slot: None,
                            pointee_ty: mty,
                        };
                    }
                }
                PtrVal::GsInputBuiltin {
                    comp,
                    dyn_comp,
                    pointee_ty,
                    ..
                } => {
                    if let Some(c) = self.const_u32(idx_id) {
                        *comp = Some(comp.unwrap_or(0) + c as usize);
                    } else {
                        let idx_v = self.eval_index_i32x4(idx_id)?;
                        *dyn_comp = Some(match *dyn_comp {
                            Some(prev) => {
                                let p = self.fb.use_var(prev);
                                let next = self.fb.ins().iadd(p, idx_v);
                                self.fb.def_var(prev, next);
                                prev
                            }
                            None => self.new_tracked_var(types::I32X4, idx_v),
                        });
                    }
                    match self.spv.types.get(pointee_ty) {
                        Some(SpirvType::Vector { elem_ty, .. })
                        | Some(SpirvType::Array { elem_ty, .. }) => {
                            *pointee_ty = *elem_ty;
                        }
                        _ => {}
                    }
                }
                PtrVal::Builtin {
                    comp,
                    dyn_comp,
                    pointee_ty,
                    ..
                } => {
                    if let Some(c) = self.const_u32(idx_id) {
                        *comp = Some(comp.unwrap_or(0) + c as usize);
                    } else {
                        let idx_v = self.eval_index_i32x4(idx_id)?;
                        *dyn_comp = Some(match *dyn_comp {
                            Some(prev) => {
                                let p = self.fb.use_var(prev);
                                let next = self.fb.ins().iadd(p, idx_v);
                                self.fb.def_var(prev, next);
                                prev
                            }
                            None => self.new_tracked_var(types::I32X4, idx_v),
                        });
                    }
                    match self.spv.types.get(pointee_ty) {
                        Some(SpirvType::Vector { elem_ty, .. })
                        | Some(SpirvType::Array { elem_ty, .. }) => {
                            *pointee_ty = *elem_ty;
                        }
                        _ => {}
                    }
                }
                PtrVal::VsInput {
                    scalar_slot,
                    dyn_slot,
                    pointee_ty,
                }
                | PtrVal::VsOutput {
                    scalar_slot,
                    dyn_slot,
                    pointee_ty,
                }
                | PtrVal::GsInputVarying {
                    scalar_slot,
                    dyn_slot,
                    pointee_ty,
                    ..
                }
                | PtrVal::GsOutput {
                    scalar_slot,
                    dyn_slot,
                    pointee_ty,
                }
                | PtrVal::FsInput {
                    scalar_slot,
                    dyn_slot,
                    pointee_ty,
                    ..
                } => {
                    let cur_ty = *pointee_ty;
                    match self.spv.types.get(&cur_ty).cloned() {
                        Some(SpirvType::Struct { member_tys, .. }) => {
                            let m = self.const_u32(idx_id).ok_or_else(|| {
                                CompileError::Unsupported(
                                    "non-constant struct index on stage IO varying".into(),
                                )
                            })? as usize;
                            *scalar_slot = stage_io_member_slot(self.spv, cur_ty, m, *scalar_slot);
                            *pointee_ty = *member_tys.get(m).ok_or_else(|| {
                                CompileError::Unsupported(
                                    "stage IO struct member index out of bounds".into(),
                                )
                            })?;
                        }
                        Some(SpirvType::Vector { elem_ty, .. }) => {
                            if let Some(c) = self.const_u32(idx_id) {
                                *scalar_slot += c as usize;
                            } else {
                                let idx_v = self.eval_index_i32x4(idx_id)?;
                                *dyn_slot = Some(match *dyn_slot {
                                    Some(prev) => {
                                        let p = self.fb.use_var(prev);
                                        let next = self.fb.ins().iadd(p, idx_v);
                                        self.fb.def_var(prev, next);
                                        prev
                                    }
                                    None => self.new_tracked_var(types::I32X4, idx_v),
                                });
                            }
                            *pointee_ty = elem_ty;
                        }
                        Some(SpirvType::Matrix { col_ty, .. }) => {
                            let stride = stage_io_type_locations(self.spv, col_ty).max(1) * 4;
                            if let Some(c) = self.const_u32(idx_id) {
                                *scalar_slot += (c as usize) * stride;
                            } else {
                                let idx_v = self.eval_index_i32x4(idx_id)?;
                                let s = self.splat_i32(stride as i32);
                                let delta = self.fb.ins().imul(idx_v, s);
                                *dyn_slot = Some(match *dyn_slot {
                                    Some(prev) => {
                                        let p = self.fb.use_var(prev);
                                        let next = self.fb.ins().iadd(p, delta);
                                        self.fb.def_var(prev, next);
                                        prev
                                    }
                                    None => self.new_tracked_var(types::I32X4, delta),
                                });
                            }
                            *pointee_ty = col_ty;
                        }
                        Some(SpirvType::Array { elem_ty, .. }) => {
                            let stride = stage_io_type_locations(self.spv, elem_ty).max(1) * 4;
                            if let Some(c) = self.const_u32(idx_id) {
                                *scalar_slot += (c as usize) * stride;
                            } else {
                                let idx_v = self.eval_index_i32x4(idx_id)?;
                                let s = self.splat_i32(stride as i32);
                                let delta = self.fb.ins().imul(idx_v, s);
                                *dyn_slot = Some(match *dyn_slot {
                                    Some(prev) => {
                                        let p = self.fb.use_var(prev);
                                        let next = self.fb.ins().iadd(p, delta);
                                        self.fb.def_var(prev, next);
                                        prev
                                    }
                                    None => self.new_tracked_var(types::I32X4, delta),
                                });
                            }
                            *pointee_ty = elem_ty;
                        }
                        _ => {
                            let c = self.const_u32(idx_id).ok_or_else(|| {
                                CompileError::Unsupported("dynamic index on scalar stage IO".into())
                            })? as usize;
                            *scalar_slot += c;
                        }
                    }
                }
                PtrVal::FsOutput {
                    location,
                    comp_offset,
                    dyn_loc,
                    dyn_comp,
                    pointee_ty,
                } => {
                    let cur_ty = *pointee_ty;
                    if let Some(c) = self.const_u32(idx_id) {
                        let c = c as usize;
                        match self.spv.types.get(&cur_ty).cloned() {
                            Some(SpirvType::Array { elem_ty, .. }) => {
                                *location += c;
                                *pointee_ty = elem_ty;
                            }
                            Some(SpirvType::Vector { elem_ty, .. }) => {
                                *comp_offset += c;
                                *pointee_ty = elem_ty;
                            }
                            _ => {
                                *comp_offset += c;
                            }
                        }
                    } else {
                        let idx_v = self.eval_index_i32x4(idx_id)?;
                        match self.spv.types.get(&cur_ty).cloned() {
                            Some(SpirvType::Array { elem_ty, .. }) => {
                                *dyn_loc = Some(match *dyn_loc {
                                    Some(prev) => {
                                        let p = self.fb.use_var(prev);
                                        let next = self.fb.ins().iadd(p, idx_v);
                                        self.fb.def_var(prev, next);
                                        prev
                                    }
                                    None => self.new_tracked_var(types::I32X4, idx_v),
                                });
                                *pointee_ty = elem_ty;
                            }
                            Some(SpirvType::Vector { elem_ty, .. }) => {
                                *dyn_comp = Some(match *dyn_comp {
                                    Some(prev) => {
                                        let p = self.fb.use_var(prev);
                                        let next = self.fb.ins().iadd(p, idx_v);
                                        self.fb.def_var(prev, next);
                                        prev
                                    }
                                    None => self.new_tracked_var(types::I32X4, idx_v),
                                });
                                *pointee_ty = elem_ty;
                            }
                            _ => {
                                *dyn_comp = Some(match *dyn_comp {
                                    Some(prev) => {
                                        let p = self.fb.use_var(prev);
                                        let next = self.fb.ins().iadd(p, idx_v);
                                        self.fb.def_var(prev, next);
                                        prev
                                    }
                                    None => self.new_tracked_var(types::I32X4, idx_v),
                                });
                            }
                        }
                    }
                }
                PtrVal::Local {
                    comp_offset,
                    dyn_comp_offset,
                    dyn_oob,
                    dyn_stride,
                    dyn_max_offset,
                    pointee_ty,
                    ptr_bounds,
                    ..
                } => {
                    let cur_ty = *pointee_ty;
                    if let Some(c) = self.const_index_u32_sat(idx_id) {
                        let c = c as usize;
                        match self.spv.types.get(&cur_ty).cloned() {
                            Some(SpirvType::Vector { elem_ty, count }) => {
                                if count == 0 {
                                    return Err(CompileError::Unsupported(
                                        "constant index on zero-length local vector".into(),
                                    ));
                                }
                                if c >= count as usize {
                                    if ptr_bounds.is_some() {
                                        return Err(CompileError::Unsupported(format!(
                                            "local vector index {c} out of bounds (len {count})"
                                        )));
                                    }
                                    let all_true = self.splat_i32(-1);
                                    *dyn_oob =
                                        Some(self.new_opt_tracked_var(types::I32X4, all_true));
                                } else {
                                    let elem_len = self.type_component_types(elem_ty).len().max(1);
                                    *comp_offset += c * elem_len;
                                }
                                *pointee_ty = elem_ty;
                            }
                            Some(SpirvType::Matrix { col_ty, col_count }) => {
                                if col_count == 0 {
                                    return Err(CompileError::Unsupported(
                                        "constant index on zero-length local matrix".into(),
                                    ));
                                }
                                if c >= col_count as usize {
                                    if ptr_bounds.is_some() {
                                        return Err(CompileError::Unsupported(format!(
                                            "local matrix column index {c} out of bounds (len {col_count})"
                                        )));
                                    }
                                    let all_true = self.splat_i32(-1);
                                    *dyn_oob =
                                        Some(self.new_opt_tracked_var(types::I32X4, all_true));
                                } else {
                                    let col_len = self.type_component_types(col_ty).len();
                                    *comp_offset += c * col_len;
                                }
                                *pointee_ty = col_ty;
                            }
                            Some(SpirvType::Array {
                                elem_ty,
                                len_const_id,
                                ..
                            }) => {
                                let len = self.spv.const_as_u32(len_const_id).unwrap_or(0) as usize;
                                if len == 0 {
                                    return Err(CompileError::Unsupported(
                                        "constant index on zero-length local array".into(),
                                    ));
                                }
                                if c >= len {
                                    if ptr_bounds.is_some() {
                                        return Err(CompileError::Unsupported(format!(
                                            "local array index {c} out of bounds (len {len})"
                                        )));
                                    }
                                    let all_true = self.splat_i32(-1);
                                    *dyn_oob =
                                        Some(self.new_opt_tracked_var(types::I32X4, all_true));
                                } else {
                                    let elem_len = self.type_component_types(elem_ty).len();
                                    *comp_offset += c * elem_len;
                                }
                                *pointee_ty = elem_ty;
                            }
                            Some(SpirvType::Struct { member_tys, .. }) => {
                                let &mty = member_tys.get(c).ok_or_else(|| {
                                    CompileError::Unsupported(format!(
                                        "OpAccessChain local struct member index {c} out of bounds (len {})",
                                        member_tys.len()
                                    ))
                                })?;
                                for &m in &member_tys[..c] {
                                    *comp_offset += self.type_component_types(m).len();
                                }
                                *pointee_ty = mty;
                            }
                            _ => {}
                        }
                    } else {
                        let idx_v = self.eval_index_u32x4_sat(idx_id)?;
                        let (elem_stride, dim_len, next_ty) =
                            match self.spv.types.get(&cur_ty).cloned() {
                                Some(SpirvType::Vector { elem_ty, count }) => (
                                    self.type_component_types(elem_ty).len().max(1),
                                    count as usize,
                                    elem_ty,
                                ),
                                Some(SpirvType::Matrix { col_ty, col_count }) => (
                                    self.type_component_types(col_ty).len(),
                                    col_count as usize,
                                    col_ty,
                                ),
                                Some(SpirvType::Array {
                                    elem_ty,
                                    len_const_id,
                                    ..
                                }) => (
                                    self.type_component_types(elem_ty).len(),
                                    self.spv.const_as_u32(len_const_id).unwrap_or(0) as usize,
                                    elem_ty,
                                ),
                                other => {
                                    return Err(CompileError::Unsupported(format!(
                                        "dynamic index on local var of type {other:?}"
                                    )));
                                }
                            };
                        if dim_len == 0 {
                            return Err(CompileError::Unsupported(
                                "dynamic index on zero-length local aggregate".into(),
                            ));
                        }
                        // Bounds-check every dynamic dimension BEFORE flattening into
                        // `dyn_comp_offset` and clamp OOB lanes to 0 so `arr[dyn_i].a[dyn_j]`
                        // can never alias a sibling struct member (e.g. a logical pointer).
                        let dim_v = self.splat_i32(dim_len as i32);
                        let zero_v = self.splat_i32(0);
                        let in_bounds = self.fb.ins().icmp(IntCC::UnsignedLessThan, idx_v, dim_v);
                        let is_oob = self.fb.ins().bnot(in_bounds);
                        let clamped_idx = self.fb.ins().bitselect(in_bounds, idx_v, zero_v);
                        *dyn_oob = Some(match *dyn_oob {
                            Some(prev_oob) => {
                                let prev = self.fb.use_var(prev_oob);
                                let next = self.fb.ins().bor(prev, is_oob);
                                self.fb.def_var(prev_oob, next);
                                self.record_var_def(prev_oob);
                                prev_oob
                            }
                            None => self.new_opt_tracked_var(types::I32X4, is_oob),
                        });
                        let delta = if elem_stride == 1 {
                            clamped_idx
                        } else {
                            let s = self.splat_i32(elem_stride as i32);
                            self.fb.ins().imul(clamped_idx, s)
                        };
                        *dyn_comp_offset = Some(match *dyn_comp_offset {
                            Some(prev_var) => {
                                let prev = self.fb.use_var(prev_var);
                                let next = self.fb.ins().iadd(prev, delta);
                                self.fb.def_var(prev_var, next);
                                self.record_var_def(prev_var);
                                prev_var
                            }
                            None => self.new_opt_tracked_var(types::I32X4, delta),
                        });
                        if elem_stride > 0 {
                            *dyn_stride = if *dyn_stride == 0 {
                                elem_stride
                            } else {
                                let (mut a, mut b) = (*dyn_stride, elem_stride);
                                while b != 0 {
                                    let t = a % b;
                                    a = b;
                                    b = t;
                                }
                                a.max(1)
                            };
                            *dyn_max_offset = dyn_max_offset.saturating_add(
                                dim_len.saturating_sub(1).saturating_mul(elem_stride),
                            );
                        }
                        *pointee_ty = next_ty;
                    }
                }
                PtrVal::Buffer {
                    set,
                    binding,
                    arr_elem,
                    dyn_binding,
                    is_desc_array,
                    pointee_ty,
                    ..
                } if *is_desc_array => {
                    let cur_ty = *pointee_ty;
                    match self.spv.types.get(&cur_ty).cloned() {
                        Some(SpirvType::Array { elem_ty, .. })
                        | Some(SpirvType::RuntimeArray { elem_ty, .. }) => {
                            let is_db = self.is_db_set(*set);
                            let stride = self.desc_array_elem_count(elem_ty);
                            if let Some(idx) = self.const_index_u32_sat(idx_id) {
                                let scaled = idx.saturating_mul(stride);
                                if let Some(dv) = *dyn_binding {
                                    let cur = self.fb.use_var(dv);
                                    let inc_v = self.splat_i32(scaled as i32);
                                    let sum = self.fb.ins().iadd(cur, inc_v);
                                    let ovf = self.fb.ins().icmp(IntCC::UnsignedLessThan, sum, cur);
                                    let next = self.fb.ins().bor(sum, ovf);
                                    self.fb.def_var(dv, next);
                                } else if is_db {
                                    *arr_elem = arr_elem.saturating_add(scaled);
                                } else {
                                    *binding = binding.saturating_add(scaled);
                                }
                            } else {
                                let idx_v = self.eval_index_u32x4_sat(idx_id)?;
                                let scaled_v = self.scale_u32x4_sat(idx_v, stride);
                                if let Some(dv) = *dyn_binding {
                                    let cur = self.fb.use_var(dv);
                                    let sum = self.fb.ins().iadd(cur, scaled_v);
                                    let ovf = self.fb.ins().icmp(IntCC::UnsignedLessThan, sum, cur);
                                    let next = self.fb.ins().bor(sum, ovf);
                                    self.fb.def_var(dv, next);
                                } else {
                                    let base = if is_db { *arr_elem } else { *binding };
                                    let base_v = self.splat_i32(base as i32);
                                    let sum = self.fb.ins().iadd(base_v, scaled_v);
                                    let ovf =
                                        self.fb.ins().icmp(IntCC::UnsignedLessThan, sum, base_v);
                                    let sat = self.fb.ins().bor(sum, ovf);
                                    *dyn_binding = Some(self.new_tracked_var(types::I32X4, sat));
                                }
                            }
                            *is_desc_array = matches!(
                                self.spv.types.get(&elem_ty),
                                Some(SpirvType::Array { .. } | SpirvType::RuntimeArray { .. })
                            );
                            *pointee_ty = elem_ty;
                        }
                        _ => {
                            *is_desc_array = false;
                        }
                    }
                }
                PtrVal::Buffer {
                    const_offset,
                    byte_offset,
                    pointee_ty,
                    matrix_stride,
                    row_major,
                    ..
                }
                | PtrVal::PushConstant {
                    const_offset,
                    byte_offset,
                    pointee_ty,
                    matrix_stride,
                    row_major,
                } => {
                    let cur_ty = *pointee_ty;
                    match self.spv.types.get(&cur_ty).cloned() {
                        Some(SpirvType::Struct {
                            member_tys,
                            member_offsets,
                            ..
                        }) => {
                            let m = self.const_u32(idx_id).ok_or_else(|| {
                                CompileError::Unsupported("non-constant struct member index".into())
                            })? as usize;
                            let off_u32 = member_offsets.get(m).copied().unwrap_or(0);
                            self.emit_checked_buf_offset_const(byte_offset, const_offset, off_u32);
                            *matrix_stride = self
                                .spv
                                .member_matrix_strides
                                .get(&(cur_ty, m as u32))
                                .copied()
                                .unwrap_or(0);
                            *row_major = self
                                .spv
                                .member_row_major
                                .get(&(cur_ty, m as u32))
                                .copied()
                                .unwrap_or(false);
                            *pointee_ty = *member_tys.get(m).ok_or_else(|| {
                                CompileError::Unsupported(
                                    "struct member index out of bounds".into(),
                                )
                            })?;
                        }
                        Some(SpirvType::Matrix { col_ty, col_count }) => {
                            let elem_sz = match self.spv.types.get(&col_ty) {
                                Some(SpirvType::Vector { elem_ty, .. }) => {
                                    self.spv.type_byte_size(*elem_ty).max(1)
                                }
                                _ => self.spv.type_byte_size(col_ty).max(1),
                            };
                            let actual_stride = if *row_major {
                                if *matrix_stride == 0 {
                                    *matrix_stride = col_count * elem_sz;
                                }
                                elem_sz
                            } else {
                                let s = if *matrix_stride != 0 {
                                    *matrix_stride
                                } else {
                                    self.spv.type_byte_size(col_ty)
                                };
                                *matrix_stride = 0;
                                s
                            };
                            self.emit_checked_buf_offset_step(
                                byte_offset,
                                const_offset,
                                idx_id,
                                actual_stride,
                            )?;
                            *pointee_ty = col_ty;
                        }
                        Some(SpirvType::RuntimeArray { elem_ty, stride })
                        | Some(SpirvType::Array {
                            elem_ty, stride, ..
                        }) => {
                            let actual_stride = if stride != 0 {
                                stride
                            } else {
                                self.spv.type_byte_size(elem_ty)
                            };
                            self.emit_checked_buf_offset_step(
                                byte_offset,
                                const_offset,
                                idx_id,
                                actual_stride,
                            )?;
                            *pointee_ty = elem_ty;
                        }
                        Some(SpirvType::Vector { elem_ty, .. }) => {
                            let elem_sz = if *row_major && *matrix_stride != 0 {
                                *matrix_stride
                            } else {
                                self.spv.type_byte_size(elem_ty).max(1)
                            };
                            self.emit_checked_buf_offset_step(
                                byte_offset,
                                const_offset,
                                idx_id,
                                elem_sz,
                            )?;
                            *pointee_ty = elem_ty;
                            *row_major = false;
                            *matrix_stride = 0;
                        }
                        other => {
                            return Err(CompileError::Unsupported(format!(
                                "OpAccessChain through unsupported type {other:?}"
                            )));
                        }
                    }
                }
                PtrVal::Workgroup {
                    const_offset,
                    byte_offset,
                    pointee_ty,
                    matrix_stride,
                    row_major,
                } => {
                    let cur_ty = *pointee_ty;
                    match self.spv.types.get(&cur_ty).cloned() {
                        Some(SpirvType::Struct {
                            member_tys,
                            member_offsets,
                            ..
                        }) => {
                            let m = self.const_u32(idx_id).ok_or_else(|| {
                                CompileError::Unsupported("non-constant struct member index".into())
                            })? as usize;
                            let off_u32 = member_offsets.get(m).copied().unwrap_or(0);
                            self.emit_checked_buf_offset_const(byte_offset, const_offset, off_u32);
                            *matrix_stride = self
                                .spv
                                .member_matrix_strides
                                .get(&(cur_ty, m as u32))
                                .copied()
                                .unwrap_or(0);
                            *row_major = self
                                .spv
                                .member_row_major
                                .get(&(cur_ty, m as u32))
                                .copied()
                                .unwrap_or(false);
                            *pointee_ty = *member_tys.get(m).ok_or_else(|| {
                                CompileError::Unsupported(
                                    "struct member index out of bounds".into(),
                                )
                            })?;
                        }
                        Some(SpirvType::Matrix { col_ty, col_count }) => {
                            let elem_sz = match self.spv.types.get(&col_ty) {
                                Some(SpirvType::Vector { elem_ty, .. }) => {
                                    self.spv.type_byte_size(*elem_ty).max(1)
                                }
                                _ => self.spv.type_byte_size(col_ty).max(1),
                            };
                            let actual_stride = if *row_major {
                                if *matrix_stride == 0 {
                                    *matrix_stride = col_count * elem_sz;
                                }
                                elem_sz
                            } else {
                                let s = if *matrix_stride != 0 {
                                    *matrix_stride
                                } else {
                                    self.spv.type_byte_size(col_ty)
                                };
                                *matrix_stride = 0;
                                s
                            };
                            self.emit_checked_buf_offset_step(
                                byte_offset,
                                const_offset,
                                idx_id,
                                actual_stride,
                            )?;
                            *pointee_ty = col_ty;
                        }
                        Some(SpirvType::RuntimeArray { elem_ty, stride })
                        | Some(SpirvType::Array {
                            elem_ty, stride, ..
                        }) => {
                            let actual_stride = if stride != 0 {
                                stride
                            } else {
                                self.spv.type_byte_size(elem_ty)
                            };
                            self.emit_checked_buf_offset_step(
                                byte_offset,
                                const_offset,
                                idx_id,
                                actual_stride,
                            )?;
                            *pointee_ty = elem_ty;
                        }
                        Some(SpirvType::Vector { elem_ty, .. }) => {
                            let elem_sz = if *row_major && *matrix_stride != 0 {
                                *matrix_stride
                            } else {
                                self.spv.type_byte_size(elem_ty).max(1)
                            };
                            self.emit_checked_buf_offset_step(
                                byte_offset,
                                const_offset,
                                idx_id,
                                elem_sz,
                            )?;
                            *pointee_ty = elem_ty;
                            *row_major = false;
                            *matrix_stride = 0;
                        }
                        other => {
                            return Err(CompileError::Unsupported(format!(
                                "OpAccessChain through unsupported type {other:?}"
                            )));
                        }
                    }
                }
                PtrVal::RawAddr {
                    addrs,
                    pointee_ty,
                    matrix_stride,
                    row_major,
                    ..
                } => {
                    let cur_ty = *pointee_ty;
                    match self.spv.types.get(&cur_ty).cloned() {
                        Some(SpirvType::Struct {
                            member_tys,
                            member_offsets,
                            ..
                        }) => {
                            let m = self.const_u32(idx_id).ok_or_else(|| {
                                CompileError::Unsupported("non-constant struct member index".into())
                            })? as usize;
                            let off = member_offsets.get(m).copied().unwrap_or(0) as i64;
                            if off != 0 {
                                let zero64 = self.fb.ins().iconst(types::I64, 0);
                                for lane in 0..4 {
                                    let cur = self.fb.use_var(addrs[lane]);
                                    let non_null =
                                        self.fb.ins().icmp_imm_u(IntCC::NotEqual, cur, 0);
                                    let added = self.fb.ins().iadd_imm_u(cur, off);
                                    let no_wrap = self.fb.ins().icmp(
                                        IntCC::UnsignedGreaterThanOrEqual,
                                        added,
                                        cur,
                                    );
                                    let ok = self.fb.ins().band(non_null, no_wrap);
                                    let next = self.fb.ins().select(ok, added, zero64);
                                    self.fb.def_var(addrs[lane], next);
                                }
                            }
                            *matrix_stride = self
                                .spv
                                .member_matrix_strides
                                .get(&(cur_ty, m as u32))
                                .copied()
                                .unwrap_or(0);
                            *row_major = self
                                .spv
                                .member_row_major
                                .get(&(cur_ty, m as u32))
                                .copied()
                                .unwrap_or(false);
                            *pointee_ty = *member_tys.get(m).ok_or_else(|| {
                                CompileError::Unsupported(
                                    "struct member index out of bounds".into(),
                                )
                            })?;
                        }
                        Some(SpirvType::Matrix { col_ty, col_count }) => {
                            let elem_sz = match self.spv.types.get(&col_ty) {
                                Some(SpirvType::Vector { elem_ty, .. }) => {
                                    self.spv.type_byte_size(*elem_ty).max(1)
                                }
                                _ => self.spv.type_byte_size(col_ty).max(1),
                            };
                            let actual_stride = if *row_major {
                                if *matrix_stride == 0 {
                                    *matrix_stride = col_count * elem_sz;
                                }
                                elem_sz
                            } else {
                                let s = if *matrix_stride != 0 {
                                    *matrix_stride
                                } else {
                                    self.spv.type_byte_size(col_ty)
                                };
                                *matrix_stride = 0;
                                s
                            };
                            self.emit_checked_raw_addr_step(addrs, idx_id, actual_stride, false)?;
                            *pointee_ty = col_ty;
                        }
                        Some(SpirvType::RuntimeArray { elem_ty, stride })
                        | Some(SpirvType::Array {
                            elem_ty, stride, ..
                        }) => {
                            let actual_stride = if stride != 0 {
                                stride
                            } else {
                                self.spv.type_byte_size(elem_ty)
                            };
                            self.emit_checked_raw_addr_step(addrs, idx_id, actual_stride, false)?;
                            *pointee_ty = elem_ty;
                        }
                        Some(SpirvType::Vector { elem_ty, .. }) => {
                            let elem_sz = if *row_major && *matrix_stride != 0 {
                                *matrix_stride
                            } else {
                                self.spv.type_byte_size(elem_ty).max(1)
                            };
                            self.emit_checked_raw_addr_step(addrs, idx_id, elem_sz, false)?;
                            *pointee_ty = elem_ty;
                            *row_major = false;
                            *matrix_stride = 0;
                        }
                        other => {
                            return Err(CompileError::Unsupported(format!(
                                "OpAccessChain on RawAddr through unsupported type {other:?}"
                            )));
                        }
                    }
                }
                PtrVal::UniformConstant {
                    set,
                    binding,
                    arr_elem,
                    dyn_binding,
                    pointee_ty,
                } => {
                    let cur_ty = *pointee_ty;
                    match self.spv.types.get(&cur_ty).cloned() {
                        Some(SpirvType::Array { elem_ty, .. })
                        | Some(SpirvType::RuntimeArray { elem_ty, .. }) => {
                            let is_db = self.is_db_set(*set);
                            let stride = self.desc_array_elem_count(elem_ty);
                            if let Some(idx) = self.const_index_u32_sat(idx_id) {
                                let scaled = idx.saturating_mul(stride);
                                if let Some(dv) = *dyn_binding {
                                    let cur = self.fb.use_var(dv);
                                    let idx_v = self.splat_i32(scaled as i32);
                                    let sum = self.fb.ins().iadd(cur, idx_v);
                                    let ovf = self.fb.ins().icmp(IntCC::UnsignedLessThan, sum, cur);
                                    let next = self.fb.ins().bor(sum, ovf);
                                    self.fb.def_var(dv, next);
                                } else if is_db {
                                    *arr_elem = arr_elem.saturating_add(scaled);
                                } else {
                                    *binding = binding.saturating_add(scaled);
                                }
                            } else {
                                let idx_v = self.eval_index_u32x4_sat(idx_id)?;
                                let scaled_v = self.scale_u32x4_sat(idx_v, stride);
                                if let Some(dv) = *dyn_binding {
                                    let cur = self.fb.use_var(dv);
                                    let sum = self.fb.ins().iadd(cur, scaled_v);
                                    let ovf = self.fb.ins().icmp(IntCC::UnsignedLessThan, sum, cur);
                                    let next = self.fb.ins().bor(sum, ovf);
                                    self.fb.def_var(dv, next);
                                } else {
                                    let base = if is_db { *arr_elem } else { *binding };
                                    let base_v = self.splat_i32(base as i32);
                                    let sum = self.fb.ins().iadd(base_v, scaled_v);
                                    let ovf =
                                        self.fb.ins().icmp(IntCC::UnsignedLessThan, sum, base_v);
                                    let sat = self.fb.ins().bor(sum, ovf);
                                    *dyn_binding = Some(self.new_tracked_var(types::I32X4, sat));
                                }
                            }
                            *pointee_ty = elem_ty;
                        }
                        _ => {}
                    }
                }
                PtrVal::RayQuery {
                    elem_offset,
                    dyn_elem_offset,
                    pointee_ty,
                    ..
                } => {
                    let cur_ty = *pointee_ty;
                    if let Some(SpirvType::Array { elem_ty, .. }) =
                        self.spv.types.get(&cur_ty).cloned()
                    {
                        let stride = self.ray_query_elem_count(elem_ty).unwrap_or(1);
                        if let Some(idx) = self.const_index_u32_sat(idx_id) {
                            *elem_offset =
                                elem_offset.saturating_add((idx as usize).saturating_mul(stride));
                        } else {
                            let idx_v = self.eval_index_u32x4_sat(idx_id)?;
                            let scaled = if stride == 1 {
                                idx_v
                            } else if stride == 0 {
                                self.splat_i32(0)
                            } else if let Ok(s32) = u32::try_from(stride) {
                                let max_idx = self.splat_i32((u32::MAX / s32) as i32);
                                let ovf =
                                    self.fb
                                        .ins()
                                        .icmp(IntCC::UnsignedGreaterThan, idx_v, max_idx);
                                let sv = self.splat_i32(s32 as i32);
                                let prod = self.fb.ins().imul(idx_v, sv);
                                self.fb.ins().bor(prod, ovf)
                            } else {
                                let zero_v = self.splat_i32(0);
                                self.fb.ins().icmp(IntCC::NotEqual, idx_v, zero_v)
                            };
                            if let Some(dv) = *dyn_elem_offset {
                                let cur = self.fb.use_var(dv);
                                let sum = self.fb.ins().iadd(cur, scaled);
                                let ovf = self.fb.ins().icmp(IntCC::UnsignedLessThan, sum, cur);
                                let next = self.fb.ins().bor(sum, ovf);
                                self.fb.def_var(dv, next);
                            } else {
                                *dyn_elem_offset = Some(self.new_tracked_var(types::I32X4, scaled));
                            }
                        }
                        *pointee_ty = elem_ty;
                    }
                }
            }
        }
        self.define_ptr(res_id, res_ty, ptr);
        Ok(())
    }

    fn desc_array_elem_count(&self, mut ty_id: u32) -> u32 {
        let mut total = 1u32;
        for _ in 0..16 {
            match self.spv.types.get(&ty_id) {
                Some(SpirvType::Array {
                    elem_ty,
                    len_const_id,
                    ..
                }) => {
                    let len = self.const_u32(*len_const_id).unwrap_or(1);
                    total = total.saturating_mul(len);
                    ty_id = *elem_ty;
                }
                _ => break,
            }
        }
        total
    }

    fn scale_u32x4_sat(&mut self, idx_v: Value, stride: u32) -> Value {
        if stride == 1 {
            idx_v
        } else if let Some(max_q) = u32::MAX.checked_div(stride) {
            let max_idx = self.splat_i32(max_q as i32);
            let ovf = self
                .fb
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, idx_v, max_idx);
            let sv = self.splat_i32(stride as i32);
            let prod = self.fb.ins().imul(idx_v, sv);
            self.fb.ins().bor(prod, ovf)
        } else {
            self.splat_i32(0)
        }
    }

    /// Returns `true` when `set` uses `VK_EXT_descriptor_buffer` memory (i.e. pipeline compiled
    /// with `VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT` and `set` is NOT a push-descriptor set).
    #[inline]
    pub(super) fn is_db_set(&self, set: u32) -> bool {
        self.db_layout.is_some_and(|dl| {
            dl.sets
                .get(set as usize)
                .and_then(|o| o.as_ref())
                .is_some_and(|ds| !ds.is_push_descriptor)
        })
    }

    #[inline]
    pub(super) fn db_binding_for(
        &self,
        set: u32,
        vk_binding: u32,
    ) -> Option<(&'a DbSetLayoutDesc, &'a DbBindingDesc)> {
        let dl = self.db_layout?;
        let ds = dl.sets.get(set as usize)?.as_ref()?;
        if ds.is_push_descriptor {
            return None;
        }
        let b = ds.find_binding(vk_binding)?;
        Some((ds, b))
    }

    /// Compute `(elem_addr, ok_i8)` for descriptor element `elem_idx_i32` inside `db_sets[set]`,
    /// verifying `db_base != 0`, `elem_idx < b.count`, no multiplication/addition overflow, and
    /// `b.byte_offset + elem_idx * b.stride + needed_bytes <= db_size`.
    pub(super) fn emit_db_elem_addr(
        &mut self,
        set: u32,
        b: &DbBindingDesc,
        elem_idx_i32: Value,
        needed_bytes: u64,
    ) -> (Value, Value) {
        let ro = MemFlagsData::trusted().with_readonly().with_can_move();
        let set_idx = (set as usize).min(MAX_DESCRIPTOR_SETS - 1);
        let db_off = (offset_of!(DescriptorTable, db_sets)
            + set_idx * core::mem::size_of::<DescriptorBufferSetBinding>())
            as i32;
        let db_base = self.fb.ins().load(
            self.ptr_ty,
            ro,
            self.desc_table_ptr,
            db_off + offset_of!(DescriptorBufferSetBinding, base_ptr) as i32,
        );
        let db_size = self.fb.ins().load(
            types::I64,
            ro,
            self.desc_table_ptr,
            db_off + offset_of!(DescriptorBufferSetBinding, range_bytes) as i32,
        );
        let base_nz = self.fb.ins().icmp_imm_u(IntCC::NotEqual, db_base, 0);
        let idx_ok =
            self.fb
                .ins()
                .icmp_imm_u(IntCC::UnsignedLessThan, elem_idx_i32, b.count as i64);
        let idx_u64 = self.fb.ins().uextend(types::I64, elem_idx_i32);
        let stride_u64 = self.fb.ins().iconst(types::I64, b.stride as i64);
        let scaled = self.fb.ins().imul(idx_u64, stride_u64);
        let scaled_hi = self.fb.ins().umulhi(idx_u64, stride_u64);
        let mul_ok = self.fb.ins().icmp_imm_u(IntCC::Equal, scaled_hi, 0);
        let boff = self.fb.ins().iconst(types::I64, b.byte_offset as i64);
        let rel_off = self.fb.ins().iadd(boff, scaled);
        let add1_ok = self
            .fb
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, rel_off, boff);
        let end_off = self.fb.ins().iadd_imm_u(rel_off, needed_bytes as i64);
        let add2_ok = self
            .fb
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, end_off, rel_off);
        let in_db = self
            .fb
            .ins()
            .icmp(IntCC::UnsignedLessThanOrEqual, end_off, db_size);
        let mut ok = self.fb.ins().band(base_nz, idx_ok);
        ok = self.fb.ins().band(ok, mul_ok);
        ok = self.fb.ins().band(ok, add1_ok);
        ok = self.fb.ins().band(ok, add2_ok);
        ok = self.fb.ins().band(ok, in_db);
        let rel_ptr = if self.ptr_ty == types::I64 {
            rel_off
        } else {
            self.fb.ins().ireduce(self.ptr_ty, rel_off)
        };
        let elem_addr = self.fb.ins().iadd(db_base, rel_ptr);
        (elem_addr, ok)
    }

    /// Load `(base_ptr, size_u64)` for a `VK_EXT_descriptor_buffer` buffer / inline-UBO / AS
    /// binding at element index `elem_idx_i32`.
    /// Load an 8-byte `VK_EXT_descriptor_buffer` acceleration structure pointer (used for both
    /// explicit `ACCELERATION_STRUCTURE_KHR` and `VK_DESCRIPTOR_TYPE_MUTABLE_EXT` bindings
    /// loaded as `OpTypeAccelerationStructureKHR`).
    pub(super) fn load_db_accel_struct_ptr(
        &mut self,
        set: u32,
        vk_binding: u32,
        elem_idx_i32: Value,
    ) -> Value {
        let zero_ptr = self.fb.ins().iconst(self.ptr_ty, 0);
        let Some((_, b)) = self.db_binding_for(set, vk_binding) else {
            return zero_ptr;
        };
        let (elem_addr, ok) = self.emit_db_elem_addr(set, b, elem_idx_i32, DB_DESC_SIZE_AS as u64);
        #[cfg(feature = "hardened")]
        {
            let safe_ptr = self.fb.ins().select(ok, elem_addr, zero_ptr);
            let call = self
                .fb
                .ins()
                .call(self.math.hardened_load_db_as, &[safe_ptr]);
            let checked = self.fb.inst_results(call)[0];
            if self.ptr_ty == types::I64 {
                checked
            } else {
                self.fb.ins().ireduce(self.ptr_ty, checked)
            }
        }
        #[cfg(not(feature = "hardened"))]
        {
            let empty_ptr = self
                .fb
                .ins()
                .iconst(self.ptr_ty, EMPTY_BUF_PAGE.as_ptr() as usize as i64);
            let safe_ptr = self.fb.ins().select(ok, elem_addr, empty_ptr);
            let raw_as = self
                .fb
                .ins()
                .load(self.ptr_ty, MemFlagsData::new(), safe_ptr, 0);
            self.fb.ins().select(ok, raw_as, zero_ptr)
        }
    }

    /// Load `(base_ptr, size_u64)` for a `VK_EXT_descriptor_buffer` binding element.
    pub(super) fn load_db_buffer_base_and_size(
        &mut self,
        set: u32,
        vk_binding: u32,
        elem_idx_i32: Value,
    ) -> (Value, Value) {
        let zero_ptr = self.fb.ins().iconst(self.ptr_ty, 0);
        let zero_64 = self.fb.ins().iconst(types::I64, 0);
        let Some((_, b)) = self.db_binding_for(set, vk_binding) else {
            return (zero_ptr, zero_64);
        };
        if b.is_inline_ubo {
            let ro = MemFlagsData::trusted().with_readonly().with_can_move();
            let set_idx = (set as usize).min(MAX_DESCRIPTOR_SETS - 1);
            let db_off = (offset_of!(DescriptorTable, db_sets)
                + set_idx * core::mem::size_of::<DescriptorBufferSetBinding>())
                as i32;
            let db_base = self.fb.ins().load(
                self.ptr_ty,
                ro,
                self.desc_table_ptr,
                db_off + offset_of!(DescriptorBufferSetBinding, base_ptr) as i32,
            );
            let db_size = self.fb.ins().load(
                types::I64,
                ro,
                self.desc_table_ptr,
                db_off + offset_of!(DescriptorBufferSetBinding, range_bytes) as i32,
            );
            let base_nz = self.fb.ins().icmp_imm_u(IntCC::NotEqual, db_base, 0);
            let idx_zero = self.fb.ins().icmp_imm_u(IntCC::Equal, elem_idx_i32, 0);
            let Some(end_off) = b.byte_offset.checked_add(b.count as u64) else {
                return (zero_ptr, zero_64);
            };
            let end_c = self.fb.ins().iconst(types::I64, end_off as i64);
            let in_db = self
                .fb
                .ins()
                .icmp(IntCC::UnsignedLessThanOrEqual, end_c, db_size);
            let ok0 = self.fb.ins().band(base_nz, idx_zero);
            let ok = self.fb.ins().band(ok0, in_db);
            let boff_ptr = self.fb.ins().iconst(self.ptr_ty, b.byte_offset as i64);
            let addr = self.fb.ins().iadd(db_base, boff_ptr);
            let sz = self.fb.ins().iconst(types::I64, b.count as i64);
            return (
                self.fb.ins().select(ok, addr, zero_ptr),
                self.fb.ins().select(ok, sz, zero_64),
            );
        }
        if b.is_accel_struct {
            let as_ptr = self.load_db_accel_struct_ptr(set, vk_binding, elem_idx_i32);
            return (as_ptr, zero_64);
        }
        let (elem_addr, ok) =
            self.emit_db_elem_addr(set, b, elem_idx_i32, DB_DESC_SIZE_BUFFER as u64);
        #[cfg(feature = "hardened")]
        {
            let safe_ptr = self.fb.ins().select(ok, elem_addr, zero_ptr);
            let out_slot_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.db_buf_out_slot, 0);
            let call = self
                .fb
                .ins()
                .call(self.math.hardened_load_db_buf, &[safe_ptr, out_slot_ptr]);
            let val_size = self.fb.inst_results(call)[0];
            let raw_ptr64 =
                self.fb
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), out_slot_ptr, 0);
            let loaded_ptr = if self.ptr_ty == types::I64 {
                raw_ptr64
            } else {
                self.fb.ins().ireduce(self.ptr_ty, raw_ptr64)
            };
            let sz_nz = self.fb.ins().icmp_imm_u(IntCC::NotEqual, val_size, 0);
            let eff_ok = self.fb.ins().band(ok, sz_nz);
            let out_ptr = self.fb.ins().select(eff_ok, loaded_ptr, zero_ptr);
            let out_sz = self.fb.ins().select(eff_ok, val_size, zero_64);
            (out_ptr, out_sz)
        }
        #[cfg(not(feature = "hardened"))]
        {
            let empty_ptr = self
                .fb
                .ins()
                .iconst(self.ptr_ty, EMPTY_BUF_PAGE.as_ptr() as usize as i64);
            let safe_ptr = self.fb.ins().select(ok, elem_addr, empty_ptr);
            let raw_ptr = self.fb.ins().load(
                self.ptr_ty,
                MemFlagsData::new(),
                safe_ptr,
                offset_of!(DescriptorBufferBinding, ptr) as i32,
            );
            let raw_size = self.fb.ins().load(
                types::I64,
                MemFlagsData::new(),
                safe_ptr,
                offset_of!(DescriptorBufferBinding, size) as i32,
            );
            let base_ptr = self.fb.ins().select(ok, raw_ptr, zero_ptr);
            let max_range = self.fb.ins().iconst(types::I64, u32::MAX as i64);
            let clamped_size = self.fb.ins().umin(raw_size, max_range);
            let ptr_nz = self.fb.ins().icmp_imm_u(IntCC::NotEqual, base_ptr, 0);
            let eff_ok = self.fb.ins().band(ok, ptr_nz);
            let size_u64 = self.fb.ins().select(eff_ok, clamped_size, zero_64);
            (base_ptr, size_u64)
        }
    }

    pub(super) fn load_buffer_base_and_size_for_binding_idx(
        &mut self,
        set: u32,
        vk_binding: u32,
        idx_i32: Value,
    ) -> (Value, Value) {
        if self.is_db_set(set) {
            self.load_db_buffer_base_and_size(set, vk_binding, idx_i32)
        } else {
            self.load_buffer_base_and_size_for_idx(set, idx_i32)
        }
    }

    pub(super) fn load_buffer_base_and_size_elem(
        &mut self,
        set: u32,
        vk_binding: u32,
        arr_elem: u32,
        dyn_binding: Option<Variable>,
    ) -> (Value, Value) {
        if self.is_db_set(set) {
            let elem_idx = if let Some(dv) = dyn_binding {
                let b_v = self.fb.use_var(dv);
                self.fb.ins().extractlane(b_v, 0)
            } else {
                self.fb.ins().iconst(types::I32, arr_elem as i64)
            };
            self.load_db_buffer_base_and_size(set, vk_binding, elem_idx)
        } else {
            self.load_buffer_base_and_size(set, vk_binding, dyn_binding)
        }
    }

    pub(super) fn load_buffer_base_and_size_for_idx(
        &mut self,
        set: u32,
        b_idx_i32: Value,
    ) -> (Value, Value) {
        if (set as usize) >= MAX_DESCRIPTOR_SETS {
            return (
                self.fb.ins().iconst(self.ptr_ty, 0),
                self.fb.ins().iconst(types::I64, 0),
            );
        }
        let flags = MemFlagsData::trusted().with_readonly().with_can_move();
        let set_clamped = set as usize;
        let ext_base_off = (offset_of!(DescriptorTable, set_ext)
            + set_clamped * core::mem::size_of::<DescriptorSetExt>())
            as i32;
        let ext_dir = self.fb.ins().load(
            self.ptr_ty,
            flags,
            self.desc_table_ptr,
            ext_base_off + offset_of!(DescriptorSetExt, buffers_dir) as i32,
        );
        let ext_p0 = self.fb.ins().load(
            self.ptr_ty,
            flags,
            self.desc_table_ptr,
            ext_base_off + offset_of!(DescriptorSetExt, buffers_page0) as i32,
        );
        let ext_len = self.fb.ins().load(
            types::I32,
            flags,
            self.desc_table_ptr,
            ext_base_off + offset_of!(DescriptorSetExt, buffers_len) as i32,
        );
        let ext_dir_nz = self.fb.ins().icmp_imm_u(IntCC::NotEqual, ext_dir, 0);
        let ext_len_nz = self.fb.ins().icmp_imm_u(IntCC::NotEqual, ext_len, 0);
        let has_ext = self.fb.ins().band(ext_dir_nz, ext_len_nz);
        let inline_off = (set_clamped
            * MAX_BINDINGS_PER_SET
            * core::mem::size_of::<DescriptorBufferBinding>()) as i64;
        let inline_base = self.fb.ins().iadd_imm_u(self.desc_table_ptr, inline_off);
        let inline_len = self
            .fb
            .ins()
            .iconst(types::I32, MAX_BINDINGS_PER_SET as i64);
        let arr_len = self.fb.ins().select(has_ext, ext_len, inline_len);
        let in_bounds = self
            .fb
            .ins()
            .icmp(IntCC::UnsignedLessThan, b_idx_i32, arr_len);
        let zero_i = self.fb.ins().iconst(types::I32, 0);
        let safe_idx = self.fb.ins().select(in_bounds, b_idx_i32, zero_i);
        let page_idx = self.fb.ins().ushr_imm_u(safe_idx, DESC_PAGE_SHIFT as i64);
        let slot_in_page = self.fb.ins().band_imm_u(safe_idx, DESC_PAGE_MASK as i64);
        let empty_dir = self
            .fb
            .ins()
            .iconst(self.ptr_ty, empty_buf_dir_ptr() as usize as i64);
        let safe_dir = self.fb.ins().select(has_ext, ext_dir, empty_dir);
        let safe_page_idx = self.fb.ins().select(has_ext, page_idx, zero_i);
        let page_ptr_idx = if self.ptr_ty == types::I64 {
            self.fb.ins().uextend(types::I64, safe_page_idx)
        } else {
            safe_page_idx
        };
        let ptr_shift = if self.ptr_ty == types::I64 { 3 } else { 2 };
        let dir_off = self.fb.ins().ishl_imm_u(page_ptr_idx, ptr_shift);
        let dir_entry = self.fb.ins().iadd(safe_dir, dir_off);
        let dir_page_ptr = self.fb.ins().load(self.ptr_ty, flags, dir_entry, 0);
        let is_p0 = self.fb.ins().icmp_imm_u(IntCC::Equal, page_idx, 0);
        let p0_nz = self.fb.ins().icmp_imm_u(IntCC::NotEqual, ext_p0, 0);
        let has_ext_p0 = self.fb.ins().band(has_ext, is_p0);
        let use_p0 = self.fb.ins().band(has_ext_p0, p0_nz);
        let ext_page_ptr = self.fb.ins().select(use_p0, ext_p0, dir_page_ptr);
        let page_base = self.fb.ins().select(has_ext, ext_page_ptr, inline_base);
        let slot_ptr_idx = if self.ptr_ty == types::I64 {
            self.fb.ins().uextend(types::I64, slot_in_page)
        } else {
            slot_in_page
        };
        const _: () = assert!(core::mem::size_of::<DescriptorBufferBinding>() == 16);
        let entry_off = self.fb.ins().ishl_imm_u(slot_ptr_idx, 4);
        let entry_ptr = self.fb.ins().iadd(page_base, entry_off);
        let raw_ptr = self.fb.ins().load(
            self.ptr_ty,
            flags,
            entry_ptr,
            offset_of!(DescriptorBufferBinding, ptr) as i32,
        );
        let raw_size = self.fb.ins().load(
            types::I64,
            flags,
            entry_ptr,
            offset_of!(DescriptorBufferBinding, size) as i32,
        );
        let zero_ptr = self.fb.ins().iconst(self.ptr_ty, 0);
        let zero_64 = self.fb.ins().iconst(types::I64, 0);
        let max_range = self.fb.ins().iconst(types::I64, u32::MAX as i64);
        let clamped_size = self.fb.ins().umin(raw_size, max_range);
        let base_ptr = self.fb.ins().select(in_bounds, raw_ptr, zero_ptr);
        let ptr_nz = self.fb.ins().icmp_imm_u(IntCC::NotEqual, base_ptr, 0);
        let eff_ok = self.fb.ins().band(in_bounds, ptr_nz);
        let size_u64 = self.fb.ins().select(eff_ok, clamped_size, zero_64);
        (base_ptr, size_u64)
    }

    pub(super) fn resolve_dyn_buffer_lane_addrs_for_binding(
        &mut self,
        set: u32,
        vk_binding: u32,
        dv: Variable,
        const_offset: Option<u32>,
        byte_offset: Option<Variable>,
        access_bytes: u64,
    ) -> [Value; 4] {
        let b_v = self.fb.use_var(dv);
        let bo_v = self.eval_ptr_byte_offset(const_offset, byte_offset);
        let zero64 = self.fb.ins().iconst(types::I64, 0);
        let mut out = [zero64; 4];
        for lane in 0..4u8 {
            let b_lane = self.fb.ins().extractlane(b_v, lane);
            let (base_ptr, size_u64) =
                self.load_buffer_base_and_size_for_binding_idx(set, vk_binding, b_lane);
            let off_i32 = self.fb.ins().extractlane(bo_v, lane);
            let off_u64 = self.fb.ins().uextend(types::I64, off_i32);
            let end_u64 = self.fb.ins().iadd_imm_u(off_u64, access_bytes as i64);
            let in_range = self
                .fb
                .ins()
                .icmp(IntCC::UnsignedLessThanOrEqual, end_u64, size_u64);
            let non_null = self.fb.ins().icmp_imm_u(IntCC::NotEqual, base_ptr, 0);
            let ok = self.fb.ins().band(in_range, non_null);
            let addr = self.fb.ins().iadd(base_ptr, off_u64);
            out[lane as usize] = self.fb.ins().select(ok, addr, zero64);
        }
        out
    }

    pub(super) fn load_buffer_base_and_size(
        &mut self,
        set: u32,
        binding: u32,
        dyn_binding: Option<Variable>,
    ) -> (Value, Value) {
        if (set as usize) >= MAX_DESCRIPTOR_SETS {
            return (
                self.fb.ins().iconst(self.ptr_ty, 0),
                self.fb.ins().iconst(types::I64, 0),
            );
        }
        let flags = MemFlagsData::trusted().with_readonly().with_can_move();
        if let Some(dv) = dyn_binding {
            let b_v = self.fb.use_var(dv);
            let b_lane0 = self.fb.ins().extractlane(b_v, 0);
            return self.load_buffer_base_and_size_for_idx(set, b_lane0);
        }
        if (binding as usize) >= MAX_BINDINGS_PER_SET {
            let b_c = self.fb.ins().iconst(types::I32, binding as i64);
            return self.load_buffer_base_and_size_for_idx(set, b_c);
        }
        let idx = (set as usize) * MAX_BINDINGS_PER_SET + (binding as usize);
        let entry_off = (idx * core::mem::size_of::<DescriptorBufferBinding>()) as i32;
        let ptr_off = entry_off + (offset_of!(DescriptorBufferBinding, ptr) as i32);
        let size_off = entry_off + (offset_of!(DescriptorBufferBinding, size) as i32);
        let base_ptr = self
            .fb
            .ins()
            .load(self.ptr_ty, flags, self.desc_table_ptr, ptr_off);
        let raw_size = self
            .fb
            .ins()
            .load(types::I64, flags, self.desc_table_ptr, size_off);
        let ptr_nz = self.fb.ins().icmp_imm_u(IntCC::NotEqual, base_ptr, 0);
        let zero_64 = self.fb.ins().iconst(types::I64, 0);
        let max_range = self.fb.ins().iconst(types::I64, u32::MAX as i64);
        let clamped_size = self.fb.ins().umin(raw_size, max_range);
        let size_u64 = self.fb.ins().select(ptr_nz, clamped_size, zero_64);
        (base_ptr, size_u64)
    }

    pub(super) fn emit_sb_i32(
        &mut self,
        set: u32,
        binding: u32,
        dyn_binding: Option<Variable>,
    ) -> Value {
        if (set as usize) >= MAX_DESCRIPTOR_SETS {
            let oob = (((MAX_DESCRIPTOR_SETS as u32) << 24) | 0x00FF_FFFF) as i64;
            return self.fb.ins().iconst(types::I32, oob);
        }
        if let Some(dv) = dyn_binding {
            let b_v = self.fb.use_var(dv);
            let b_raw = self.fb.ins().extractlane(b_v, 0);
            // Saturate out-of-range / negative dynamic indices to the OOB sentinel `0x00FF_FFFF`
            // instead of masking high bits (which would wrap back onto low valid bindings).
            let oob_b = self.fb.ins().iconst(types::I32, 0x00FF_FFFF);
            let b_clamped = self.fb.ins().umin(b_raw, oob_b);
            let set_hi = self
                .fb
                .ins()
                .iconst(types::I32, ((set << 24) as u32) as i64);
            self.fb.ins().bor(set_hi, b_clamped)
        } else {
            let sb = ((set << 24) | binding.min(0x00FF_FFFF)) as i64;
            self.fb.ins().iconst(types::I32, sb)
        }
    }

    pub(super) fn emit_sb_i32x4(
        &mut self,
        set: u32,
        binding: u32,
        dyn_binding: Option<Variable>,
    ) -> Value {
        if (set as usize) >= MAX_DESCRIPTOR_SETS {
            let oob = (((MAX_DESCRIPTOR_SETS as u32) << 24) | 0x00FF_FFFF) as i32;
            return self.splat_i32(oob);
        }
        if let Some(dv) = dyn_binding {
            let b_v = self.fb.use_var(dv);
            let oob_v = self.splat_i32(0x00FF_FFFF);
            let b_clamped = self.fb.ins().umin(b_v, oob_v);
            let set_hi = self.splat_i32((set << 24) as i32);
            self.fb.ins().bor(set_hi, b_clamped)
        } else {
            let sb = ((set << 24) | binding.min(0x00FF_FFFF)) as i32;
            self.splat_i32(sb)
        }
    }

    pub(super) fn mem_elem_kind(&self, ty_id: u32) -> (MemElemKind, u32) {
        match self.spv.types.get(&ty_id) {
            Some(SpirvType::Int {
                width: 8,
                signed: false,
            }) => (MemElemKind::U8, 1),
            Some(SpirvType::Int {
                width: 8,
                signed: true,
            }) => (MemElemKind::I8, 1),
            Some(SpirvType::Int {
                width: 16,
                signed: false,
            }) => (MemElemKind::U16, 2),
            Some(SpirvType::Int {
                width: 16,
                signed: true,
            }) => (MemElemKind::I16, 2),
            Some(SpirvType::Float { width: 16 }) => (MemElemKind::F16, 2),
            Some(SpirvType::Float { .. }) => (MemElemKind::F32, 4),
            Some(SpirvType::Int { width: 64, .. }) => (MemElemKind::I64, 8),
            Some(SpirvType::Pointer { storage_class, .. })
                if is_first_class_ptr_sc(*storage_class) =>
            {
                (MemElemKind::I64, 8)
            }
            _ => (MemElemKind::I32, 4),
        }
    }

    pub(super) fn emit_mem_load_at(&mut self, addr: Value, kind: MemElemKind) -> Value {
        self.emit_mem_load_at_with_flags(addr, kind, MemFlagsData::new())
    }

    pub(super) fn emit_mem_load_at_with_flags(
        &mut self,
        addr: Value,
        kind: MemElemKind,
        mf: MemFlagsData,
    ) -> Value {
        match kind {
            MemElemKind::U8 => {
                let b = self.fb.ins().load(types::I8, mf, addr, 0);
                self.fb.ins().uextend(types::I32, b)
            }
            MemElemKind::I8 => {
                let b = self.fb.ins().load(types::I8, mf, addr, 0);
                self.fb.ins().sextend(types::I32, b)
            }
            MemElemKind::U16 => {
                let h = self.fb.ins().load(types::I16, mf, addr, 0);
                self.fb.ins().uextend(types::I32, h)
            }
            MemElemKind::I16 => {
                let h = self.fb.ins().load(types::I16, mf, addr, 0);
                self.fb.ins().sextend(types::I32, h)
            }
            MemElemKind::F16 => {
                let h = self.fb.ins().load(types::I16, mf, addr, 0);
                let hu = self.fb.ins().uextend(types::I32, h);
                let hu_v = self.fb.ins().splat(types::I32X4, hu);
                let f_v = self.emit_f16x4_to_f32x4(hu_v);
                self.fb.ins().extractlane(f_v, 0)
            }
            MemElemKind::I32 => self.fb.ins().load(types::I32, mf, addr, 0),
            MemElemKind::F32 => self.fb.ins().load(types::F32, mf, addr, 0),
            MemElemKind::I64 => self.fb.ins().load(types::I64, mf, addr, 0),
        }
    }

    pub(super) fn emit_mem_store_at(&mut self, addr: Value, kind: MemElemKind, val: Value) {
        let mf = MemFlagsData::new();
        match kind {
            MemElemKind::U8 | MemElemKind::I8 => {
                let b = self.fb.ins().ireduce(types::I8, val);
                self.fb.ins().store(mf, b, addr, 0);
            }
            MemElemKind::U16 | MemElemKind::I16 => {
                let h = self.fb.ins().ireduce(types::I16, val);
                self.fb.ins().store(mf, h, addr, 0);
            }
            MemElemKind::F16 => {
                let fv = self.fb.ins().splat(types::F32X4, val);
                let hv = self.emit_f32x4_to_f16x4_preserve_nan(fv);
                let hu = self.fb.ins().extractlane(hv, 0);
                let h = self.fb.ins().ireduce(types::I16, hu);
                self.fb.ins().store(mf, h, addr, 0);
            }
            MemElemKind::I32 | MemElemKind::F32 | MemElemKind::I64 => {
                self.fb.ins().store(mf, val, addr, 0);
            }
        }
    }

    /// Branchless 4-lane scalar gather fallback. Relies on `buf_size_u64 == 0` whenever
    /// `base_ptr == 0` (enforced by `load_buffer_base_and_size` / prologue) and redirects any
    /// OOB lane to `ZERO_UBO_PAGE`. Inactive lanes never leak into stores, atomics, subgroup ops,
    /// or merged PHIs (all of which mask by `exec_mask_var`), while `end_u64 <= buf_size_u64`
    /// strictly guarantees memory safety for every lane.
    fn emit_masked_load_elem_gather(
        &mut self,
        base_ptr: Value,
        buf_size_u64: Value,
        byte_offset_v: Value,
        elem_delta: u64,
        kind: MemElemKind,
        byte_width: u32,
        out: &mut Vec<Value>,
    ) {
        let scalar_ty = match kind {
            MemElemKind::F16 | MemElemKind::F32 => types::F32,
            MemElemKind::I64 => types::I64,
            _ => types::I32,
        };
        if elem_delta > u32::MAX as u64 {
            match scalar_ty {
                types::F32 => out.push(self.zero_vec(types::F32X4)),
                types::I64 => {
                    let z = self.fb.ins().iconst(types::I64, 0);
                    out.extend_from_slice(&[z; 4]);
                }
                _ => out.push(self.zero_vec(types::I32X4)),
            }
            return;
        }
        let zero_scalar = match scalar_ty {
            types::F32 => self.fb.ins().f32const(0.0),
            types::I64 => self.fb.ins().iconst(types::I64, 0),
            _ => self.fb.ins().iconst(types::I32, 0),
        };
        let mut vec_res = if scalar_ty == types::F32 {
            self.zero_vec(types::F32X4)
        } else {
            self.zero_vec(types::I32X4)
        };
        let mut i64_lanes = [zero_scalar; 4];

        let zero_page_ptr = self
            .fb
            .ins()
            .iconst(self.ptr_ty, ZERO_UBO_PAGE.0.as_ptr() as usize as i64);

        for lane in 0..4u8 {
            let off_i32 = self.fb.ins().extractlane(byte_offset_v, lane);
            let off_u64 = self.fb.ins().uextend(types::I64, off_i32);
            let eff_off = if elem_delta == 0 {
                off_u64
            } else {
                self.fb.ins().iadd_imm_u(off_u64, elem_delta as i64)
            };
            let end_u64 = self.fb.ins().iadd_imm_u(eff_off, byte_width as i64);
            let in_bounds =
                self.fb
                    .ins()
                    .icmp(IntCC::UnsignedLessThanOrEqual, end_u64, buf_size_u64);
            let addr = self.fb.ins().iadd(base_ptr, eff_off);
            let safe_ptr = self.fb.ins().select(in_bounds, addr, zero_page_ptr);
            let loaded = self.emit_mem_load_at(safe_ptr, kind);
            if kind == MemElemKind::I64 {
                i64_lanes[lane as usize] = loaded;
            } else {
                vec_res = self.fb.ins().insertlane(vec_res, loaded, lane);
            }
        }
        if kind == MemElemKind::I64 {
            out.extend_from_slice(&i64_lanes);
        } else {
            out.push(vec_res);
        }
    }

    /// Coalesced load for contiguous `f16vec2` (4 bytes: `.x` at `off + elem_delta`, `.y` at `off + elem_delta + 2`).
    /// Fast path: when all 4 lanes share a uniform in-bounds offset (e.g. quantized block scales),
    /// issues 1 scalar 32-bit load and ONE `emit_f16x4_to_f32x4` call (converting both `.x` and `.y`
    /// simultaneously), then broadcasts both components.
    pub(super) fn emit_masked_load_f16vec2(
        &mut self,
        base_ptr: Value,
        buf_size_u64: Value,
        byte_offset_v: Value,
        elem_delta: u64,
        out: &mut Vec<Value>,
    ) {
        if elem_delta > u32::MAX as u64 {
            out.push(self.zero_vec(types::F32X4));
            out.push(self.zero_vec(types::F32X4));
            return;
        }
        let o0 = self.fb.ins().extractlane(byte_offset_v, 0);
        let o0_v = self.fb.ins().splat(types::I32X4, o0);
        let diff = self.fb.ins().bxor(byte_offset_v, o0_v);
        let any_diff = self.fb.ins().vany_true(diff);
        let is_unif = self.fb.ins().icmp_imm_u(IntCC::Equal, any_diff, 0);
        let o0_u64 = self.fb.ins().uextend(types::I64, o0);
        let o0_eff = if elem_delta == 0 {
            o0_u64
        } else {
            self.fb.ins().iadd_imm_u(o0_u64, elem_delta as i64)
        };
        let end4 = self.fb.ins().iadd_imm_u(o0_eff, 4);
        let in_bounds = self
            .fb
            .ins()
            .icmp(IntCC::UnsignedLessThanOrEqual, end4, buf_size_u64);
        let fast_ok = self.fb.ins().band(is_unif, in_bounds);

        let fast_blk = self.fb.create_block();
        let slow_blk = self.fb.create_block();
        self.fb.set_cold_block(slow_blk);
        let join_blk = self.fb.create_block();
        self.fb.append_block_param(join_blk, types::F32X4);
        self.fb.append_block_param(join_blk, types::F32X4);
        self.fb.ins().brif(fast_ok, fast_blk, &[], slow_blk, &[]);

        self.fb.switch_to_block(fast_blk);
        self.maybe_seal(fast_blk);
        let addr = self.fb.ins().iadd(base_ptr, o0_eff);
        let packed = self.fb.ins().load(types::I32, MemFlagsData::new(), addr, 0);
        let lo16 = self.fb.ins().band_imm_u(packed, 0xFFFF);
        let hi16 = self.fb.ins().ushr_imm_u(packed, 16);
        let z = self.zero_vec(types::I32X4);
        let v0 = self.fb.ins().insertlane(z, lo16, 0);
        let v1 = self.fb.ins().insertlane(v0, hi16, 1);
        let f_pair = self.emit_f16x4_to_f32x4(v1);
        let fx_s = self.fb.ins().extractlane(f_pair, 0);
        let fy_s = self.fb.ins().extractlane(f_pair, 1);
        let fx = self.fb.ins().splat(types::F32X4, fx_s);
        let fy = self.fb.ins().splat(types::F32X4, fy_s);
        self.fb.ins().jump(join_blk, &[fx.into(), fy.into()]);

        self.fb.switch_to_block(slow_blk);
        self.maybe_seal(slow_blk);
        let mut h_tmp = Vec::with_capacity(2);
        self.emit_masked_load_elem_gather(
            base_ptr,
            buf_size_u64,
            byte_offset_v,
            elem_delta,
            MemElemKind::U16,
            2,
            &mut h_tmp,
        );
        self.emit_masked_load_elem_gather(
            base_ptr,
            buf_size_u64,
            byte_offset_v,
            elem_delta.saturating_add(2),
            MemElemKind::U16,
            2,
            &mut h_tmp,
        );
        let slow_fx = self.emit_f16x4_to_f32x4(h_tmp[0]);
        let slow_fy = self.emit_f16x4_to_f32x4(h_tmp[1]);
        self.fb
            .ins()
            .jump(join_blk, &[slow_fx.into(), slow_fy.into()]);

        self.fb.switch_to_block(join_blk);
        self.maybe_seal(join_blk);
        let params = self.fb.block_params(join_blk);
        out.push(params[0]);
        out.push(params[1]);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_masked_load_elem(
        &mut self,
        base_ptr: Value,
        buf_size_u64: Value,
        byte_offset_v: Value,
        elem_delta: u64,
        kind: MemElemKind,
        byte_width: u32,
        out: &mut Vec<Value>,
    ) {
        if elem_delta > u32::MAX as u64 {
            self.emit_masked_load_elem_gather(
                base_ptr,
                buf_size_u64,
                byte_offset_v,
                elem_delta,
                kind,
                byte_width,
                out,
            );
            return;
        }
        match kind {
            MemElemKind::I32 | MemElemKind::F32 => {
                // Fast path: 4 contiguous 32-bit lanes `[o0, o0+4, o0+8, o0+12]` -> 1× 128-bit load.
                let vec_ty = if kind == MemElemKind::F32 {
                    types::F32X4
                } else {
                    types::I32X4
                };
                let o0 = self.fb.ins().extractlane(byte_offset_v, 0);
                let o0_v = self.fb.ins().splat(types::I32X4, o0);
                let ramp = self.const_i32x4([0, 4, 8, 12]);
                let expected = self.fb.ins().iadd(o0_v, ramp);
                let diff = self.fb.ins().bxor(byte_offset_v, expected);
                let any_diff = self.fb.ins().vany_true(diff);
                let pat_ok = self.fb.ins().icmp_imm_u(IntCC::Equal, any_diff, 0);
                let o0_u64 = self.fb.ins().uextend(types::I64, o0);
                let o0_eff = if elem_delta == 0 {
                    o0_u64
                } else {
                    self.fb.ins().iadd_imm_u(o0_u64, elem_delta as i64)
                };
                let end16 = self.fb.ins().iadd_imm_u(o0_eff, 16);
                let cap_4g = self.fb.ins().iconst(types::I64, 0x1_0000_0000i64);
                let cap = self.fb.ins().umin(buf_size_u64, cap_4g);
                let in_b = self
                    .fb
                    .ins()
                    .icmp(IntCC::UnsignedLessThanOrEqual, end16, cap);
                let fast_ok = self.fb.ins().band(pat_ok, in_b);

                let fast_blk = self.fb.create_block();
                let slow_blk = self.fb.create_block();
                self.fb.set_cold_block(slow_blk);
                let join_blk = self.fb.create_block();
                self.fb.append_block_param(join_blk, vec_ty);
                self.fb.ins().brif(fast_ok, fast_blk, &[], slow_blk, &[]);

                self.fb.switch_to_block(fast_blk);
                self.maybe_seal(fast_blk);
                let addr = self.fb.ins().iadd(base_ptr, o0_eff);
                let v = self.fb.ins().load(vec_ty, MemFlagsData::new(), addr, 0);
                self.fb.ins().jump(join_blk, &[v.into()]);

                self.fb.switch_to_block(slow_blk);
                self.maybe_seal(slow_blk);
                // Uniform-offset fast path (`[o0, o0, o0, o0]`): 1 branchless scalar load + splat
                // via `ZERO_UBO_PAGE` mux instead of 4-lane scalar gather.
                let u_diff = self.fb.ins().bxor(byte_offset_v, o0_v);
                let u_any = self.fb.ins().vany_true(u_diff);
                let u_ok = self.fb.ins().icmp_imm_u(IntCC::Equal, u_any, 0);
                let unif_blk = self.fb.create_block();
                let gather_blk = self.fb.create_block();
                self.fb.set_cold_block(gather_blk);
                self.fb.ins().brif(u_ok, unif_blk, &[], gather_blk, &[]);

                self.fb.switch_to_block(unif_blk);
                self.maybe_seal(unif_blk);
                let end_u = self.fb.ins().iadd_imm_u(o0_eff, byte_width as i64);
                let u_in_b =
                    self.fb
                        .ins()
                        .icmp(IntCC::UnsignedLessThanOrEqual, end_u, buf_size_u64);
                let zero_page_ptr = self
                    .fb
                    .ins()
                    .iconst(self.ptr_ty, ZERO_UBO_PAGE.0.as_ptr() as usize as i64);
                let u_addr = self.fb.ins().iadd(base_ptr, o0_eff);
                let safe_u_ptr = self.fb.ins().select(u_in_b, u_addr, zero_page_ptr);
                let u_scalar = self.emit_mem_load_at(safe_u_ptr, kind);
                let u_vec = self.fb.ins().splat(
                    if kind == MemElemKind::F32 {
                        types::F32X4
                    } else {
                        types::I32X4
                    },
                    u_scalar,
                );
                self.fb.ins().jump(join_blk, &[u_vec.into()]);

                self.fb.switch_to_block(gather_blk);
                self.maybe_seal(gather_blk);
                let mut tmp = Vec::with_capacity(1);
                self.emit_masked_load_elem_gather(
                    base_ptr,
                    buf_size_u64,
                    byte_offset_v,
                    elem_delta,
                    kind,
                    byte_width,
                    &mut tmp,
                );
                self.fb.ins().jump(join_blk, &[tmp[0].into()]);

                self.fb.switch_to_block(join_blk);
                self.maybe_seal(join_blk);
                out.push(self.fb.block_params(join_blk)[0]);
            }
            MemElemKind::U16 | MemElemKind::I16 => {
                // Fast path: stride-4 16-bit lanes `[o0, o0+4, o0+8, o0+12]` (e.g. packed u16vec2
                // weight nibbles in quantized matvec) -> 1× 128-bit load + mask/sign-extend.
                let o0 = self.fb.ins().extractlane(byte_offset_v, 0);
                let o0_v = self.fb.ins().splat(types::I32X4, o0);
                let ramp = self.const_i32x4([0, 4, 8, 12]);
                let expected = self.fb.ins().iadd(o0_v, ramp);
                let diff = self.fb.ins().bxor(byte_offset_v, expected);
                let any_diff = self.fb.ins().vany_true(diff);
                let pat_ok = self.fb.ins().icmp_imm_u(IntCC::Equal, any_diff, 0);
                let o0_u64 = self.fb.ins().uextend(types::I64, o0);
                let o0_eff = if elem_delta == 0 {
                    o0_u64
                } else {
                    self.fb.ins().iadd_imm_u(o0_u64, elem_delta as i64)
                };
                let end16 = self.fb.ins().iadd_imm_u(o0_eff, 16);
                let cap_4g = self.fb.ins().iconst(types::I64, 0x1_0000_0000i64);
                let cap = self.fb.ins().umin(buf_size_u64, cap_4g);
                let in_b = self
                    .fb
                    .ins()
                    .icmp(IntCC::UnsignedLessThanOrEqual, end16, cap);
                let fast_ok = self.fb.ins().band(pat_ok, in_b);

                let fast_blk = self.fb.create_block();
                let slow_blk = self.fb.create_block();
                self.fb.set_cold_block(slow_blk);
                let join_blk = self.fb.create_block();
                self.fb.append_block_param(join_blk, types::I32X4);
                self.fb.ins().brif(fast_ok, fast_blk, &[], slow_blk, &[]);

                self.fb.switch_to_block(fast_blk);
                self.maybe_seal(fast_blk);
                let addr = self.fb.ins().iadd(base_ptr, o0_eff);
                let raw = self
                    .fb
                    .ins()
                    .load(types::I32X4, MemFlagsData::new(), addr, 0);
                let v = if kind == MemElemKind::U16 {
                    let mask16 = self.splat_i32(0xFFFF);
                    self.fb.ins().band(raw, mask16)
                } else {
                    let sh = self.fb.ins().ishl_imm_u(raw, 16);
                    self.fb.ins().sshr_imm_u(sh, 16)
                };
                self.fb.ins().jump(join_blk, &[v.into()]);

                self.fb.switch_to_block(slow_blk);
                self.maybe_seal(slow_blk);
                // Uniform-offset fast path (`[o0, o0, o0, o0]`): 1 branchless scalar load + splat
                // via `ZERO_UBO_PAGE` mux instead of 4-lane scalar gather.
                let u_diff = self.fb.ins().bxor(byte_offset_v, o0_v);
                let u_any = self.fb.ins().vany_true(u_diff);
                let u_ok = self.fb.ins().icmp_imm_u(IntCC::Equal, u_any, 0);
                let unif_blk = self.fb.create_block();
                let gather_blk = self.fb.create_block();
                self.fb.set_cold_block(gather_blk);
                self.fb.ins().brif(u_ok, unif_blk, &[], gather_blk, &[]);

                self.fb.switch_to_block(unif_blk);
                self.maybe_seal(unif_blk);
                let end_u = self.fb.ins().iadd_imm_u(o0_eff, byte_width as i64);
                let u_in_b =
                    self.fb
                        .ins()
                        .icmp(IntCC::UnsignedLessThanOrEqual, end_u, buf_size_u64);
                let zero_page_ptr = self
                    .fb
                    .ins()
                    .iconst(self.ptr_ty, ZERO_UBO_PAGE.0.as_ptr() as usize as i64);
                let u_addr = self.fb.ins().iadd(base_ptr, o0_eff);
                let safe_u_ptr = self.fb.ins().select(u_in_b, u_addr, zero_page_ptr);
                let u_scalar = self.emit_mem_load_at(safe_u_ptr, kind);
                let u_vec = self.fb.ins().splat(types::I32X4, u_scalar);
                self.fb.ins().jump(join_blk, &[u_vec.into()]);

                self.fb.switch_to_block(gather_blk);
                self.maybe_seal(gather_blk);
                let mut tmp = Vec::with_capacity(1);
                self.emit_masked_load_elem_gather(
                    base_ptr,
                    buf_size_u64,
                    byte_offset_v,
                    elem_delta,
                    kind,
                    byte_width,
                    &mut tmp,
                );
                self.fb.ins().jump(join_blk, &[tmp[0].into()]);

                self.fb.switch_to_block(join_blk);
                self.maybe_seal(join_blk);
                out.push(self.fb.block_params(join_blk)[0]);
            }
            MemElemKind::F16 => {
                // Fast path: uniform f16 offset across all 4 lanes (e.g. quantized block scale `d`)
                // -> 1 scalar u16 load + broadcast, followed by 1 shared SIMD f16->f32 conversion.
                let o0 = self.fb.ins().extractlane(byte_offset_v, 0);
                let o0_v = self.fb.ins().splat(types::I32X4, o0);
                let diff = self.fb.ins().bxor(byte_offset_v, o0_v);
                let any_diff = self.fb.ins().vany_true(diff);
                let pat_ok = self.fb.ins().icmp_imm_u(IntCC::Equal, any_diff, 0);
                let o0_u64 = self.fb.ins().uextend(types::I64, o0);
                let o0_eff = if elem_delta == 0 {
                    o0_u64
                } else {
                    self.fb.ins().iadd_imm_u(o0_u64, elem_delta as i64)
                };
                let end2 = self.fb.ins().iadd_imm_u(o0_eff, 2);
                let in_b = self
                    .fb
                    .ins()
                    .icmp(IntCC::UnsignedLessThanOrEqual, end2, buf_size_u64);
                let fast_ok = self.fb.ins().band(pat_ok, in_b);

                let fast_blk = self.fb.create_block();
                let slow_blk = self.fb.create_block();
                self.fb.set_cold_block(slow_blk);
                let join_blk = self.fb.create_block();
                self.fb.append_block_param(join_blk, types::I32X4);
                self.fb.ins().brif(fast_ok, fast_blk, &[], slow_blk, &[]);

                self.fb.switch_to_block(fast_blk);
                self.maybe_seal(fast_blk);
                let addr = self.fb.ins().iadd(base_ptr, o0_eff);
                let h = self.fb.ins().load(types::I16, MemFlagsData::new(), addr, 0);
                let hu = self.fb.ins().uextend(types::I32, h);
                let hv = self.fb.ins().splat(types::I32X4, hu);
                self.fb.ins().jump(join_blk, &[hv.into()]);

                self.fb.switch_to_block(slow_blk);
                self.maybe_seal(slow_blk);
                let mut tmp = Vec::with_capacity(1);
                self.emit_masked_load_elem_gather(
                    base_ptr,
                    buf_size_u64,
                    byte_offset_v,
                    elem_delta,
                    MemElemKind::U16,
                    2,
                    &mut tmp,
                );
                self.fb.ins().jump(join_blk, &[tmp[0].into()]);

                self.fb.switch_to_block(join_blk);
                self.maybe_seal(join_blk);
                let h_v = self.fb.block_params(join_blk)[0];
                out.push(self.emit_f16x4_to_f32x4(h_v));
            }
            MemElemKind::U8 | MemElemKind::I8 => {
                // Fast path: 4 contiguous bytes `[o0, o0+1, o0+2, o0+3]` -> 1× 32-bit load + widen.
                let o0 = self.fb.ins().extractlane(byte_offset_v, 0);
                let o0_v = self.fb.ins().splat(types::I32X4, o0);
                let ramp = self.const_i32x4([0, 1, 2, 3]);
                let expected = self.fb.ins().iadd(o0_v, ramp);
                let diff = self.fb.ins().bxor(byte_offset_v, expected);
                let any_diff = self.fb.ins().vany_true(diff);
                let pat_ok = self.fb.ins().icmp_imm_u(IntCC::Equal, any_diff, 0);
                let o0_u64 = self.fb.ins().uextend(types::I64, o0);
                let o0_eff = if elem_delta == 0 {
                    o0_u64
                } else {
                    self.fb.ins().iadd_imm_u(o0_u64, elem_delta as i64)
                };
                let end4 = self.fb.ins().iadd_imm_u(o0_eff, 4);
                let cap_4g = self.fb.ins().iconst(types::I64, 0x1_0000_0000i64);
                let cap = self.fb.ins().umin(buf_size_u64, cap_4g);
                let in_b = self
                    .fb
                    .ins()
                    .icmp(IntCC::UnsignedLessThanOrEqual, end4, cap);
                let fast_ok = self.fb.ins().band(pat_ok, in_b);

                let fast_blk = self.fb.create_block();
                let slow_blk = self.fb.create_block();
                self.fb.set_cold_block(slow_blk);
                let join_blk = self.fb.create_block();
                self.fb.append_block_param(join_blk, types::I32X4);
                self.fb.ins().brif(fast_ok, fast_blk, &[], slow_blk, &[]);

                self.fb.switch_to_block(fast_blk);
                self.maybe_seal(fast_blk);
                let addr = self.fb.ins().iadd(base_ptr, o0_eff);
                let raw32 = self.fb.ins().load(types::I32, MemFlagsData::new(), addr, 0);
                let z = self.zero_vec(types::I32X4);
                let v32 = self.fb.ins().insertlane(z, raw32, 0);
                let le =
                    MemFlagsData::new().with_endianness(cranelift_codegen::ir::Endianness::Little);
                let b16 = self.fb.ins().bitcast(types::I8X16, le, v32);
                let v = if kind == MemElemKind::U8 {
                    let w16 = self.fb.ins().uwiden_low(b16);
                    self.fb.ins().uwiden_low(w16)
                } else {
                    let w16 = self.fb.ins().swiden_low(b16);
                    self.fb.ins().swiden_low(w16)
                };
                self.fb.ins().jump(join_blk, &[v.into()]);

                self.fb.switch_to_block(slow_blk);
                self.maybe_seal(slow_blk);
                // Uniform-offset fast path (`[o0, o0, o0, o0]`): 1 branchless scalar load + splat
                // via `ZERO_UBO_PAGE` mux instead of 4-lane scalar gather.
                let u_diff = self.fb.ins().bxor(byte_offset_v, o0_v);
                let u_any = self.fb.ins().vany_true(u_diff);
                let u_ok = self.fb.ins().icmp_imm_u(IntCC::Equal, u_any, 0);
                let unif_blk = self.fb.create_block();
                let gather_blk = self.fb.create_block();
                self.fb.set_cold_block(gather_blk);
                self.fb.ins().brif(u_ok, unif_blk, &[], gather_blk, &[]);

                self.fb.switch_to_block(unif_blk);
                self.maybe_seal(unif_blk);
                let end_u = self.fb.ins().iadd_imm_u(o0_eff, byte_width as i64);
                let u_in_b =
                    self.fb
                        .ins()
                        .icmp(IntCC::UnsignedLessThanOrEqual, end_u, buf_size_u64);
                let zero_page_ptr = self
                    .fb
                    .ins()
                    .iconst(self.ptr_ty, ZERO_UBO_PAGE.0.as_ptr() as usize as i64);
                let u_addr = self.fb.ins().iadd(base_ptr, o0_eff);
                let safe_u_ptr = self.fb.ins().select(u_in_b, u_addr, zero_page_ptr);
                let u_scalar = self.emit_mem_load_at(safe_u_ptr, kind);
                let u_vec = self.fb.ins().splat(types::I32X4, u_scalar);
                self.fb.ins().jump(join_blk, &[u_vec.into()]);

                self.fb.switch_to_block(gather_blk);
                self.maybe_seal(gather_blk);
                let mut tmp = Vec::with_capacity(1);
                self.emit_masked_load_elem_gather(
                    base_ptr,
                    buf_size_u64,
                    byte_offset_v,
                    elem_delta,
                    kind,
                    byte_width,
                    &mut tmp,
                );
                self.fb.ins().jump(join_blk, &[tmp[0].into()]);

                self.fb.switch_to_block(join_blk);
                self.maybe_seal(join_blk);
                out.push(self.fb.block_params(join_blk)[0]);
            }
            MemElemKind::I64 => {
                self.emit_masked_load_elem_gather(
                    base_ptr,
                    buf_size_u64,
                    byte_offset_v,
                    elem_delta,
                    kind,
                    byte_width,
                    out,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_masked_store_elem(
        &mut self,
        base_ptr: Value,
        buf_size_u64: Value,
        byte_offset_v: Value,
        elem_delta: u64,
        kind: MemElemKind,
        byte_width: u32,
        vals: &[Value],
    ) -> Result<(), CompileError> {
        let vals_ok = match kind {
            MemElemKind::I64 => {
                vals.len() >= 4
                    && vals[..4]
                        .iter()
                        .all(|&v| self.fb.func.dfg.value_type(v) == types::I64)
            }
            MemElemKind::F16 | MemElemKind::F32 => {
                !vals.is_empty() && self.fb.func.dfg.value_type(vals[0]) == types::F32X4
            }
            MemElemKind::U8
            | MemElemKind::I8
            | MemElemKind::U16
            | MemElemKind::I16
            | MemElemKind::I32 => {
                !vals.is_empty() && self.fb.func.dfg.value_type(vals[0]) == types::I32X4
            }
        };
        if !vals_ok {
            return Err(CompileError::Unsupported(format!(
                "masked store value type mismatch for {kind:?}"
            )));
        }
        if elem_delta > u32::MAX as u64 {
            return Ok(());
        }
        if kind == MemElemKind::F16 {
            // Convert all 4 f32 lanes -> f16 bits in one inline SIMD pass (preserving sNaN bits
            // so load -> subgroup/copy -> store round-trips all 65,536 u16 values bit-exact).
            let h_v = self.emit_f32x4_to_f16x4_preserve_nan(vals[0]);
            return self.emit_masked_store_elem(
                base_ptr,
                buf_size_u64,
                byte_offset_v,
                elem_delta,
                MemElemKind::U16,
                2,
                &[h_v],
            );
        }
        let exec = self.fb.use_var(self.exec_mask_var);
        let mask = if let Some(flv) = self.fs_live_mask_var {
            let live = self.fb.use_var(flv);
            self.fb.ins().band(exec, live)
        } else {
            exec
        };
        for lane in 0..4u8 {
            let m_lane = self.fb.ins().extractlane(mask, lane);
            let off_i32 = self.fb.ins().extractlane(byte_offset_v, lane);
            let off_u64 = self.fb.ins().uextend(types::I64, off_i32);
            let eff_off = if elem_delta == 0 {
                off_u64
            } else {
                self.fb.ins().iadd_imm_u(off_u64, elem_delta as i64)
            };
            let end_u64 = self.fb.ins().iadd_imm_u(eff_off, byte_width as i64);
            let active = self.fb.ins().icmp_imm_u(IntCC::NotEqual, m_lane, 0);
            let in_bounds =
                self.fb
                    .ins()
                    .icmp(IntCC::UnsignedLessThanOrEqual, end_u64, buf_size_u64);
            let ok = self.fb.ins().band(active, in_bounds);

            let store_blk = self.fb.create_block();
            let join_blk = self.fb.create_block();
            self.fb.ins().brif(ok, store_blk, &[], join_blk, &[]);

            self.fb.switch_to_block(store_blk);
            self.fb.seal_block(store_blk);
            let addr = self.fb.ins().iadd(base_ptr, eff_off);
            let lane_val = if kind == MemElemKind::I64 {
                vals[lane as usize]
            } else {
                self.fb.ins().extractlane(vals[0], lane)
            };
            self.emit_mem_store_at(addr, kind, lane_val);
            self.fb.ins().jump(join_blk, &[]);

            self.fb.switch_to_block(join_blk);
            self.fb.seal_block(join_blk);
        }
        Ok(())
    }

    pub(super) fn emit_raw_load_elem(
        &mut self,
        addrs: [Value; 4],
        bounds: Option<([Value; 4], [Value; 4])>,
        byte_delta: u32,
        kind: MemElemKind,
        out: &mut Vec<Value>,
    ) {
        let mask = self.fb.use_var(self.exec_mask_var);
        let elem_bytes = kind.byte_size();
        let scalar_ty = match kind {
            MemElemKind::F16 | MemElemKind::F32 => types::F32,
            MemElemKind::I64 => types::I64,
            _ => types::I32,
        };
        let zero_scalar = match scalar_ty {
            types::F32 => self.fb.ins().f32const(0.0),
            types::I64 => self.fb.ins().iconst(types::I64, 0),
            _ => self.fb.ins().iconst(types::I32, 0),
        };
        let mut vec_res = if scalar_ty == types::F32 {
            self.zero_vec(types::F32X4)
        } else {
            self.zero_vec(types::I32X4)
        };
        let mut i64_lanes = [zero_scalar; 4];

        let zero_page_ptr = self
            .fb
            .ins()
            .iconst(self.ptr_ty, ZERO_UBO_PAGE.0.as_ptr() as usize as i64);

        for lane in 0..4u8 {
            let m_lane = self.fb.ins().extractlane(mask, lane);
            let active = self.fb.ins().icmp_imm_u(IntCC::NotEqual, m_lane, 0);
            let base = addrs[lane as usize];
            let non_null = self.fb.ins().icmp_imm_u(IntCC::NotEqual, base, 0);
            let mut ok = self.fb.ins().band(active, non_null);
            let addr = if byte_delta == 0 {
                base
            } else {
                let a = self.fb.ins().iadd_imm_u(base, byte_delta as i64);
                let no_wrap = self
                    .fb
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, a, base);
                ok = self.fb.ins().band(ok, no_wrap);
                a
            };
            if let Some((b_bases, b_ends)) = bounds {
                let lo = b_bases[lane as usize];
                let hi = b_ends[lane as usize];
                let ge_lo = self
                    .fb
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, addr, lo);
                let le_hi = self.fb.ins().icmp(IntCC::UnsignedLessThanOrEqual, addr, hi);
                let rem = self.fb.ins().isub(hi, addr);
                let fits =
                    self.fb
                        .ins()
                        .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, rem, elem_bytes);
                let b0 = self.fb.ins().band(ge_lo, le_hi);
                let b1 = self.fb.ins().band(b0, fits);
                ok = self.fb.ins().band(ok, b1);
            }
            #[cfg(feature = "hardened")]
            if bounds.is_none() {
                // Pass `0` on inactive/null/wrapped lanes so `validate_device_addr_range` takes
                // its O(1) null fast-return without locking `MEM_RANGES`.
                let zero64 = self.fb.ins().iconst(types::I64, 0);
                let check_addr = self.fb.ins().select(ok, addr, zero64);
                let sz_v = self.fb.ins().iconst(types::I64, elem_bytes);
                let call = self
                    .fb
                    .ins()
                    .call(self.math.hardened_check_bda, &[check_addr, sz_v]);
                let checked = self.fb.inst_results(call)[0];
                let valid = self.fb.ins().icmp_imm_u(IntCC::NotEqual, checked, 0);
                ok = self.fb.ins().band(ok, valid);
            }

            // Branchless OOB/inactive/null mux to `ZERO_UBO_PAGE` (0 blocks instead of 12/scalar).
            let safe_ptr = self.fb.ins().select(ok, addr, zero_page_ptr);
            let loaded = self.emit_mem_load_at(safe_ptr, kind);
            if kind == MemElemKind::I64 {
                i64_lanes[lane as usize] = loaded;
            } else {
                vec_res = self.fb.ins().insertlane(vec_res, loaded, lane);
            }
        }
        if kind == MemElemKind::I64 {
            out.extend_from_slice(&i64_lanes);
        } else {
            out.push(vec_res);
        }
    }

    pub(super) fn emit_raw_store_elem(
        &mut self,
        addrs: [Value; 4],
        bounds: Option<([Value; 4], [Value; 4])>,
        byte_delta: u32,
        kind: MemElemKind,
        vals: &[Value],
    ) -> Result<(), CompileError> {
        let vals_ok = match kind {
            MemElemKind::I64 => {
                vals.len() >= 4
                    && vals[..4]
                        .iter()
                        .all(|&v| self.fb.func.dfg.value_type(v) == types::I64)
            }
            MemElemKind::F16 | MemElemKind::F32 => {
                !vals.is_empty() && self.fb.func.dfg.value_type(vals[0]) == types::F32X4
            }
            MemElemKind::U8
            | MemElemKind::I8
            | MemElemKind::U16
            | MemElemKind::I16
            | MemElemKind::I32 => {
                !vals.is_empty() && self.fb.func.dfg.value_type(vals[0]) == types::I32X4
            }
        };
        if !vals_ok {
            return Err(CompileError::Unsupported(format!(
                "raw store value type mismatch for {kind:?}"
            )));
        }
        let exec = self.fb.use_var(self.exec_mask_var);
        let elem_bytes = kind.byte_size();
        let mask = if let Some(flv) = self.fs_live_mask_var {
            let live = self.fb.use_var(flv);
            self.fb.ins().band(exec, live)
        } else {
            exec
        };
        for lane in 0..4u8 {
            let m_lane = self.fb.ins().extractlane(mask, lane);
            let active = self.fb.ins().icmp_imm_u(IntCC::NotEqual, m_lane, 0);
            let base = addrs[lane as usize];
            let non_null = self.fb.ins().icmp_imm_u(IntCC::NotEqual, base, 0);
            let mut ok = self.fb.ins().band(active, non_null);
            let addr = if byte_delta == 0 {
                base
            } else {
                let a = self.fb.ins().iadd_imm_u(base, byte_delta as i64);
                let no_wrap = self
                    .fb
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, a, base);
                ok = self.fb.ins().band(ok, no_wrap);
                a
            };
            if let Some((b_bases, b_ends)) = bounds {
                let lo = b_bases[lane as usize];
                let hi = b_ends[lane as usize];
                let ge_lo = self
                    .fb
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, addr, lo);
                let le_hi = self.fb.ins().icmp(IntCC::UnsignedLessThanOrEqual, addr, hi);
                let rem = self.fb.ins().isub(hi, addr);
                let fits =
                    self.fb
                        .ins()
                        .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, rem, elem_bytes);
                let b0 = self.fb.ins().band(ge_lo, le_hi);
                let b1 = self.fb.ins().band(b0, fits);
                ok = self.fb.ins().band(ok, b1);
            }
            #[cfg(feature = "hardened")]
            if bounds.is_none() {
                // Pass `0` on inactive/null/wrapped lanes so `validate_device_addr_range` takes
                // its O(1) null fast-return without locking `MEM_RANGES`.
                let zero64 = self.fb.ins().iconst(types::I64, 0);
                let check_addr = self.fb.ins().select(ok, addr, zero64);
                let sz_v = self.fb.ins().iconst(types::I64, elem_bytes);
                let call = self
                    .fb
                    .ins()
                    .call(self.math.hardened_check_bda, &[check_addr, sz_v]);
                let checked = self.fb.inst_results(call)[0];
                let valid = self.fb.ins().icmp_imm_u(IntCC::NotEqual, checked, 0);
                ok = self.fb.ins().band(ok, valid);
            }

            let store_blk = self.fb.create_block();
            let join_blk = self.fb.create_block();
            self.fb.ins().brif(ok, store_blk, &[], join_blk, &[]);

            self.fb.switch_to_block(store_blk);
            self.fb.seal_block(store_blk);
            let lane_val = if kind == MemElemKind::I64 {
                vals[lane as usize]
            } else {
                self.fb.ins().extractlane(vals[0], lane)
            };
            self.emit_mem_store_at(addr, kind, lane_val);
            self.fb.ins().jump(join_blk, &[]);

            self.fb.switch_to_block(join_blk);
            self.fb.seal_block(join_blk);
        }
        Ok(())
    }

    /// Pull-model fragment attribute interpolation directly from `TriangleSetup.varyings[slot]`.
    pub(super) fn emit_fs_pull_varying(
        &mut self,
        slot: usize,
        flat: bool,
        no_perspective: bool,
    ) -> Value {
        let cache_key = (slot, flat, no_perspective);
        if let Some(&cached) = self.fs_strip_varying_cache.get(&cache_key) {
            return cached;
        }
        if !flat && !no_perspective {
            if let Some(&preeval_slot) = self.fs_preeval_varyings.get(&slot) {
                let base = self.fb.ins().stack_addr(self.ptr_ty, preeval_slot, 0);
                let addr = self.fb.ins().iadd(base, self.strip_byte_off);
                let val = self
                    .fb
                    .ins()
                    .load(types::F32X4, MemFlagsData::trusted(), addr, 0);
                if self.cf_depth == 0 && self.call_depth == 0 {
                    self.fs_strip_varying_cache.insert(cache_key, val);
                }
                return val;
            }
        }
        let val = match (flat, self.fs_hoisted_varyings.get(&slot).copied()) {
            (true, Some(HoistedVarying::Flat(p0_v))) => p0_v,
            _ => {
                let base_off = (offset_of!(TriangleSetup, varyings) + slot * 12) as i32;
                let flags = MemFlagsData::trusted().with_readonly().with_can_move();
                let p0 = self
                    .fb
                    .ins()
                    .load(types::F32, flags, self.fs_tri_ptr, base_off);
                let p0_v = self.fb.ins().splat(types::F32X4, p0);
                if flat {
                    p0_v
                } else {
                    let (w1, w2, bary_ready) = if no_perspective {
                        (self.fs_b1_v, self.fs_b2_v, self.fs_bary_inited)
                    } else {
                        (self.fs_persp_i_v, self.fs_persp_j_v, self.fs_persp_inited)
                    };
                    // Defensive guard: if SIMD pre-eval skipped initializing barycentrics
                    // (e.g. an out-of-bounds constant AccessChain into an FS input), return
                    // the flat vertex-0 value directly rather than interpolating with zeros.
                    if !bary_ready {
                        p0_v
                    } else {
                        let p10 =
                            self.fb
                                .ins()
                                .load(types::F32, flags, self.fs_tri_ptr, base_off + 4);
                        let p20 =
                            self.fb
                                .ins()
                                .load(types::F32, flags, self.fs_tri_ptr, base_off + 8);
                        let p10_v = self.fb.ins().splat(types::F32X4, p10);
                        let p20_v = self.fb.ins().splat(types::F32X4, p20);
                        let t = self.fast_fma(w1, p10_v, p0_v);
                        self.fast_fma(w2, p20_v, t)
                    }
                }
            }
        };
        if self.cf_depth == 0 && self.call_depth == 0 {
            self.fs_strip_varying_cache.insert(cache_key, val);
        }
        val
    }

    /// Compute centroid barycentric weights `(w1, w2)` for the current strip.
    /// Fast-paths `centroid_dx == NULL` (1× MSAA and full-coverage 4× MSAA) directly to the
    /// strip's already-computed `(fs_persp_i_v, fs_persp_j_v)` / `(fs_b1_v, fs_b2_v)` with
    /// zero extra divisions or triangle loads, and caches the result per strip when unconditional.
    pub(super) fn emit_fs_centroid_bary(&mut self, no_perspective: bool) -> (Value, Value) {
        let idx = usize::from(no_perspective);
        if self.cf_depth == 0 && self.call_depth == 0 {
            if let Some(cached) = self.fs_strip_centroid_bary[idx] {
                return cached;
            }
        }
        let (def_w1, def_w2) = if no_perspective {
            (self.fs_b1_v, self.fs_b2_v)
        } else {
            (self.fs_persp_i_v, self.fs_persp_j_v)
        };
        let non_null = self
            .fb
            .ins()
            .icmp_imm_u(IntCC::NotEqual, self.fs_centroid_dx_ptr, 0);
        let slow_blk = self.fb.create_block();
        let join_blk = self.fb.create_block();
        self.fb.append_block_param(join_blk, types::F32X4);
        self.fb.append_block_param(join_blk, types::F32X4);
        self.fb.ins().brif(
            non_null,
            slow_blk,
            &[],
            join_blk,
            &[def_w1.into(), def_w2.into()],
        );
        self.fb.switch_to_block(slow_blk);
        self.maybe_seal(slow_blk);
        let dx_addr = self
            .fb
            .ins()
            .iadd(self.fs_centroid_dx_ptr, self.strip_byte_off);
        let dy_addr = self
            .fb
            .ins()
            .iadd(self.fs_centroid_dy_ptr, self.strip_byte_off);
        let dx_v = self
            .fb
            .ins()
            .load(types::F32X4, MemFlagsData::trusted(), dx_addr, 0);
        let dy_v = self
            .fb
            .ins()
            .load(types::F32X4, MemFlagsData::trusted(), dy_addr, 0);
        let (cw1, cw2) = self.emit_fs_bary_at_delta(no_perspective, dx_v, dy_v);
        self.fb.ins().jump(join_blk, &[cw1.into(), cw2.into()]);
        self.fb.switch_to_block(join_blk);
        self.maybe_seal(join_blk);
        let p = self.fb.block_params(join_blk);
        let res = (p[0], p[1]);
        if self.cf_depth == 0 && self.call_depth == 0 {
            self.fs_strip_centroid_bary[idx] = Some(res);
        }
        res
    }

    /// Load per-lane `(dx, dy)` centroid delta relative to `(sample_pos_x, sample_pos_y)`
    /// from `ctx.centroid_dx/dy` (null-safe -> `(0.0, 0.0)`).
    pub(super) fn emit_fs_load_centroid_delta(&mut self) -> (Value, Value) {
        let non_null = self
            .fb
            .ins()
            .icmp_imm_u(IntCC::NotEqual, self.fs_centroid_dx_ptr, 0);
        let load_blk = self.fb.create_block();
        let zero_blk = self.fb.create_block();
        let join_blk = self.fb.create_block();
        self.fb.append_block_param(join_blk, types::F32X4);
        self.fb.append_block_param(join_blk, types::F32X4);
        self.fb.ins().brif(non_null, load_blk, &[], zero_blk, &[]);
        self.fb.switch_to_block(load_blk);
        self.maybe_seal(load_blk);
        let dx_addr = self
            .fb
            .ins()
            .iadd(self.fs_centroid_dx_ptr, self.strip_byte_off);
        let dy_addr = self
            .fb
            .ins()
            .iadd(self.fs_centroid_dy_ptr, self.strip_byte_off);
        let dx_v = self
            .fb
            .ins()
            .load(types::F32X4, MemFlagsData::trusted(), dx_addr, 0);
        let dy_v = self
            .fb
            .ins()
            .load(types::F32X4, MemFlagsData::trusted(), dy_addr, 0);
        self.fb.ins().jump(join_blk, &[dx_v.into(), dy_v.into()]);
        self.fb.switch_to_block(zero_blk);
        self.maybe_seal(zero_blk);
        let zf = self.splat_f32(0.0);
        self.fb.ins().jump(join_blk, &[zf.into(), zf.into()]);
        self.fb.switch_to_block(join_blk);
        self.maybe_seal(join_blk);
        let p = self.fb.block_params(join_blk);
        (p[0], p[1])
    }

    /// Compute `(w1, w2)` barycentric weights at `(px + dx_v, py + dy_v)` (linear if `no_perspective`,
    /// perspective-correct otherwise).
    pub(super) fn emit_fs_bary_at_delta(
        &mut self,
        no_perspective: bool,
        dx_v: Value,
        dy_v: Value,
    ) -> (Value, Value) {
        let ro_flags = MemFlagsData::trusted().with_readonly().with_can_move();
        let db1_dx = self.fb.ins().load(
            types::F32,
            ro_flags,
            self.fs_tri_ptr,
            offset_of!(TriangleSetup, db1_dx) as i32,
        );
        let db1_dy = self.fb.ins().load(
            types::F32,
            ro_flags,
            self.fs_tri_ptr,
            offset_of!(TriangleSetup, db1_dy) as i32,
        );
        let db2_dx = self.fb.ins().load(
            types::F32,
            ro_flags,
            self.fs_tri_ptr,
            offset_of!(TriangleSetup, db2_dx) as i32,
        );
        let db2_dy = self.fb.ins().load(
            types::F32,
            ro_flags,
            self.fs_tri_ptr,
            offset_of!(TriangleSetup, db2_dy) as i32,
        );
        let db1_dx_v = self.fb.ins().splat(types::F32X4, db1_dx);
        let db1_dy_v = self.fb.ins().splat(types::F32X4, db1_dy);
        let db2_dx_v = self.fb.ins().splat(types::F32X4, db2_dx);
        let db2_dy_v = self.fb.ins().splat(types::F32X4, db2_dy);
        let b1_t = self.fast_fma(dx_v, db1_dx_v, self.fs_b1_v);
        let b1 = self.fast_fma(dy_v, db1_dy_v, b1_t);
        let b2_t = self.fast_fma(dx_v, db2_dx_v, self.fs_b2_v);
        let b2 = self.fast_fma(dy_v, db2_dy_v, b2_t);
        if no_perspective {
            return (b1, b2);
        }
        let q0_s = self.fb.ins().load(
            types::F32,
            ro_flags,
            self.fs_tri_ptr,
            offset_of!(TriangleSetup, q0) as i32,
        );
        let q1_s = self.fb.ins().load(
            types::F32,
            ro_flags,
            self.fs_tri_ptr,
            offset_of!(TriangleSetup, q1) as i32,
        );
        let q2_s = self.fb.ins().load(
            types::F32,
            ro_flags,
            self.fs_tri_ptr,
            offset_of!(TriangleSetup, q2) as i32,
        );
        let q0_v = self.fb.ins().splat(types::F32X4, q0_s);
        let q1_v = self.fb.ins().splat(types::F32X4, q1_s);
        let q2_v = self.fb.ins().splat(types::F32X4, q2_s);
        let dq10_v = self.fb.ins().fsub(q1_v, q0_v);
        let dq20_v = self.fb.ins().fsub(q2_v, q0_v);
        let q_t = self.fast_fma(b1, dq10_v, q0_v);
        let q = self.fast_fma(b2, dq20_v, q_t);
        let abs_q = self.fb.ins().fabs(q);
        let eps = self.splat_f32(1e-20);
        let one_v = self.splat_f32(1.0);
        let tiny = self.fb.ins().fcmp(FloatCC::LessThan, abs_q, eps);
        let safe_q = self.masked_select(tiny, one_v, q);
        let inv_q = self.fb.ins().fdiv(one_v, safe_q);
        let u1 = self.fb.ins().fmul(b1, q1_v);
        let u2 = self.fb.ins().fmul(b2, q2_v);
        let pi = self.fb.ins().fmul(u1, inv_q);
        let pj = self.fb.ins().fmul(u2, inv_q);
        (pi, pj)
    }

    /// Pull varying `slot` using explicit barycentric weights `(w1, w2)`.
    pub(super) fn emit_fs_pull_varying_with_bary(
        &mut self,
        slot: usize,
        flat: bool,
        w1: Value,
        w2: Value,
    ) -> Value {
        let base_off = (offset_of!(TriangleSetup, varyings) + slot * 12) as i32;
        let flags = MemFlagsData::trusted().with_readonly().with_can_move();
        let p0 = self
            .fb
            .ins()
            .load(types::F32, flags, self.fs_tri_ptr, base_off);
        let p0_v = self.fb.ins().splat(types::F32X4, p0);
        if flat {
            return p0_v;
        }
        let p10 = self
            .fb
            .ins()
            .load(types::F32, flags, self.fs_tri_ptr, base_off + 4);
        let p20 = self
            .fb
            .ins()
            .load(types::F32, flags, self.fs_tri_ptr, base_off + 8);
        let p10_v = self.fb.ins().splat(types::F32X4, p10);
        let p20_v = self.fb.ins().splat(types::F32X4, p20);
        let t = self.fast_fma(w1, p10_v, p0_v);
        self.fast_fma(w2, p20_v, t)
    }

    pub(super) fn compute_gs_in_vert_ptr(&mut self, idx_id: u32) -> Result<Value, CompileError> {
        let idx_s = if let Some(c) = self.const_u32(idx_id) {
            self.fb.ins().iconst(types::I32, c as i64)
        } else {
            let idx_v = self.eval_index_i32x4(idx_id)?;
            self.fb.ins().extractlane(idx_v, 0)
        };
        let zero_i = self.fb.ins().iconst(types::I32, 0);
        let one_i = self.fb.ins().iconst(types::I32, 1);
        let max_idx_raw = self.fb.ins().isub(self.gs_in_vert_count, one_i);
        let max_idx = self.fb.ins().smax(max_idx_raw, zero_i);
        let clamped0 = self.fb.ins().smax(idx_s, zero_i);
        let clamped = self.fb.ins().smin(clamped0, max_idx);
        let idx64 = self.fb.ins().uextend(types::I64, clamped);
        let stride = core::mem::size_of::<GsInVertex>() as i64;
        let byte_off = self.fb.ins().imul_imm_u(idx64, stride);
        Ok(self.fb.ins().iadd(self.gs_in_verts_ptr, byte_off))
    }

    pub(super) fn emit_gs_lane0_guarded(&mut self, body: impl FnOnce(&mut Self)) {
        if self.is_uncond_local_lane() {
            body(self);
        } else {
            let em = self.fb.use_var(self.exec_mask_var);
            let m0 = self.fb.ins().extractlane(em, 0);
            let active = self.fb.ins().icmp_imm_u(IntCC::NotEqual, m0, 0);
            let exec_blk = self.fb.create_block();
            let join_blk = self.fb.create_block();
            self.fb.ins().brif(active, exec_blk, &[], join_blk, &[]);
            self.fb.switch_to_block(exec_blk);
            self.fb.seal_block(exec_blk);
            body(self);
            self.fb.ins().jump(join_blk, &[]);
            self.fb.switch_to_block(join_blk);
            self.fb.seal_block(join_blk);
        }
    }

    pub(super) fn emit_fs_pull_varying_dyn(
        &mut self,
        slot_base: usize,
        dyn_v: Value,
        flat: bool,
        no_perspective: bool,
    ) -> Value {
        let (w1_v, w2_v) = if no_perspective {
            (self.fs_b1_v, self.fs_b2_v)
        } else {
            (self.fs_persp_i_v, self.fs_persp_j_v)
        };
        self.emit_fs_pull_varying_dyn_with_bary(slot_base, dyn_v, flat, w1_v, w2_v)
    }

    pub(super) fn emit_fs_pull_varying_dyn_with_bary(
        &mut self,
        slot_base: usize,
        dyn_v: Value,
        flat: bool,
        w1_v: Value,
        w2_v: Value,
    ) -> Value {
        let flat_eff = flat
            || self.fb.func.dfg.value_type(w1_v) != types::F32X4
            || self.fb.func.dfg.value_type(w2_v) != types::F32X4;
        let ro_flags = MemFlagsData::trusted().with_readonly();
        let zero_i = self.fb.ins().iconst(types::I32, 0);
        let max_s = self
            .fb
            .ins()
            .iconst(types::I32, (MAX_VARYING_SCALARS - 1) as i64);
        let base_v_off = offset_of!(TriangleSetup, varyings) as i32;
        let mut res = self.zero_vec(types::F32X4);
        for lane in 0..4u8 {
            let d = self.fb.ins().extractlane(dyn_v, lane);
            let s_raw = if slot_base == 0 {
                d
            } else {
                self.fb.ins().iadd_imm_u(d, slot_base as i64)
            };
            let s0 = self.fb.ins().smax(s_raw, zero_i);
            let s = self.fb.ins().smin(s0, max_s);
            let s64 = self.fb.ins().uextend(types::I64, s);
            let off = self.fb.ins().imul_imm_u(s64, 12);
            let addr = self.fb.ins().iadd(self.fs_tri_ptr, off);
            let p0 = self.fb.ins().load(types::F32, ro_flags, addr, base_v_off);
            let val = if flat_eff {
                p0
            } else {
                let p10 = self
                    .fb
                    .ins()
                    .load(types::F32, ro_flags, addr, base_v_off + 4);
                let p20 = self
                    .fb
                    .ins()
                    .load(types::F32, ro_flags, addr, base_v_off + 8);
                let w1 = self.fb.ins().extractlane(w1_v, lane);
                let w2 = self.fb.ins().extractlane(w2_v, lane);
                let t = self.fast_fma(w1, p10, p0);
                self.fast_fma(w2, p20, t)
            };
            res = self.fb.ins().insertlane(res, val, lane);
        }
        res
    }
}
