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

//! High-level `OpLoad`/`OpStore` lowering, uniform read-only loads, and typed/raw
//! aggregate memory loads and stores.
//!
//! ## Sections
//! - `emit_load` / `load_from_ptr`: `SPV_KHR_variable_pointers` local-bounds loads, uniform
//!   resources, local variables, stage blocks, SSBO/UBO/LDS/PushConstant/RawAddr loads
//! - `emit_load_typed_mem` / `emit_load_typed_raw`: recursive aggregate & coalesced SIMD loads
//! - `emit_store` / `emit_store_to_ptr`: bounded pointer-local stores, stage outputs, SSBO/LDS
//!   and raw address stores (`emit_store_typed_mem` / `emit_store_typed_raw`)

use super::*;

impl<'a> WaveLowerer<'a> {
    pub(super) fn emit_load(&mut self, inst: &SpirvInst) -> Result<(), CompileError> {
        let (res_ty, res_id) = self.inst_result_pair(inst)?;
        let ptr_id = inst.operands[2];
        // Vulkan Memory Model (`VK_KHR_vulkan_memory_model`): `MakePointerVisible` (0x10)
        // requires a memory fence before reading so device/workgroup writes become visible.
        if inst.operands.get(3).is_some_and(|&m| (m & 0x10) != 0) {
            self.fb.ins().fence();
        }
        let ptr = self.resolve_ptr(ptr_id)?;

        // SPV_KHR_variable_pointers: loading a logical pointer (`StorageBuffer`/`Workgroup`/
        // `Uniform`) is ONLY permitted from a typed `Function`/`Private` variable (or aggregate
        // element thereof) carrying companion bounds, never from memory buffers or integer vars.
        if let Some(SpirvType::Pointer {
            storage_class: res_sc,
            pointee_ty: res_pt,
        }) = self.spv.types.get(&res_ty).cloned()
        {
            if res_sc != StorageClass::PhysicalStorageBuffer {
                if let PtrVal::Local {
                    storage: LocalStorage::Vars(vars),
                    comp_offset,
                    dyn_comp_offset,
                    dyn_oob,
                    dyn_stride,
                    dyn_max_offset,
                    pointee_ty,
                    ptr_bounds: Some((b_vars, e_vars)),
                } = ptr
                {
                    let matches_sc = matches!(
                        self.spv.types.get(&pointee_ty),
                        Some(SpirvType::Pointer { storage_class, .. }) if *storage_class == res_sc
                    );
                    if matches_sc
                        && comp_offset + 4 <= vars.len()
                        && b_vars.len() == vars.len()
                        && e_vars.len() == vars.len()
                    {
                        let load_quad = |s: &mut Self, vs: &[Variable]| -> [Value; 4] {
                            let mut acc = if let Some(dyn_var) = dyn_comp_offset {
                                let dyn_v = s.fb.use_var(dyn_var);
                                let step = if dyn_stride > 0 { dyn_stride } else { 4 };
                                let avail_max = vs.len().saturating_sub(comp_offset + 4);
                                let max_k = if dyn_stride > 0 {
                                    dyn_max_offset.min(avail_max)
                                } else {
                                    avail_max
                                };
                                let mut acc = [
                                    s.fb.use_var(vs[comp_offset]),
                                    s.fb.use_var(vs[comp_offset + 1]),
                                    s.fb.use_var(vs[comp_offset + 2]),
                                    s.fb.use_var(vs[comp_offset + 3]),
                                ];
                                let mut k = step;
                                while k <= max_k && comp_offset + k + 4 <= vs.len() {
                                    let kv = s.splat_i32(k as i32);
                                    let eq = s.fb.ins().icmp(IntCC::Equal, dyn_v, kv);
                                    let cand = [
                                        s.fb.use_var(vs[comp_offset + k]),
                                        s.fb.use_var(vs[comp_offset + k + 1]),
                                        s.fb.use_var(vs[comp_offset + k + 2]),
                                        s.fb.use_var(vs[comp_offset + k + 3]),
                                    ];
                                    let blended = s.masked_select_slice(eq, &cand, &acc);
                                    acc = [blended[0], blended[1], blended[2], blended[3]];
                                    k += step;
                                }
                                acc
                            } else {
                                [
                                    s.fb.use_var(vs[comp_offset]),
                                    s.fb.use_var(vs[comp_offset + 1]),
                                    s.fb.use_var(vs[comp_offset + 2]),
                                    s.fb.use_var(vs[comp_offset + 3]),
                                ]
                            };
                            if let Some(oob_var) = dyn_oob {
                                let oob_m = s.fb.use_var(oob_var);
                                let in_b = s.fb.ins().bnot(oob_m);
                                let z64 = s.fb.ins().iconst(types::I64, 0);
                                let zeros = [z64; 4];
                                let masked = s.masked_select_slice(in_b, &acc, &zeros);
                                acc = [masked[0], masked[1], masked[2], masked[3]];
                            }
                            acc
                        };
                        let addrs_vals = load_quad(self, &vars);
                        let bv_vals = load_quad(self, &b_vars);
                        let ev_vals = load_quad(self, &e_vars);
                        self.define_raw_addr_ptr(
                            res_id,
                            res_ty,
                            addrs_vals,
                            Some((bv_vals, ev_vals)),
                            res_pt,
                            res_sc == StorageClass::Image,
                            res_sc == StorageClass::PushConstant,
                        );
                        return Ok(());
                    }
                }
                return Err(CompileError::Unsupported(format!(
                    "OpLoad cannot load non-PhysicalStorageBuffer pointer type %{res_ty} from non-pointer-local storage"
                )));
            }
        }

        if let PtrVal::UniformConstant {
            set,
            binding,
            arr_elem,
            dyn_binding,
            pointee_ty,
        } = ptr
        {
            if matches!(
                self.spv.types.get(&pointee_ty),
                Some(SpirvType::AccelerationStructureKHR)
            ) {
                let is_db = self.is_db_set(set);
                let ptrs = if let Some(dv) = dyn_binding {
                    let dyn_v = self.fb.use_var(dv);
                    let mut out = Vec::with_capacity(4);
                    for lane in 0..4u8 {
                        let b_lane = self.fb.ins().extractlane(dyn_v, lane);
                        let base_ptr = if is_db {
                            self.load_db_accel_struct_ptr(set, binding, b_lane)
                        } else {
                            self.load_buffer_base_and_size_for_binding_idx(set, binding, b_lane)
                                .0
                        };
                        out.push(base_ptr);
                    }
                    out
                } else {
                    let base_ptr = if is_db {
                        let idx_c = self.fb.ins().iconst(types::I32, arr_elem as i64);
                        self.load_db_accel_struct_ptr(set, binding, idx_c)
                    } else {
                        self.load_buffer_base_and_size_elem(set, binding, arr_elem, None)
                            .0
                    };
                    vec![base_ptr; 4]
                };
                self.define_ssa(res_id, res_ty, SimdVal::Vector(ptrs));
                return Ok(());
            }
            let rval = match self.spv.types.get(&pointee_ty) {
                Some(SpirvType::SampledImage { image_ty }) => ResourceVal::SampledImage {
                    img_set: set,
                    img_binding: binding,
                    img_arr_elem: arr_elem,
                    img_dyn_binding: dyn_binding,
                    samp_set: set,
                    samp_binding: binding,
                    samp_arr_elem: arr_elem,
                    samp_dyn_binding: dyn_binding,
                    samp_is_combined: true,
                    image_ty: *image_ty,
                },
                Some(SpirvType::Sampler) => ResourceVal::Sampler {
                    set,
                    binding,
                    arr_elem,
                    dyn_binding,
                },
                _ => ResourceVal::Image {
                    set,
                    binding,
                    arr_elem,
                    dyn_binding,
                    image_ty: pointee_ty,
                },
            };
            self.resources.insert(res_id, rval);
            self.ssa_types.insert(res_id, res_ty);
            return Ok(());
        }

        let val = self.load_from_ptr(ptr, res_ty)?;
        self.define_ssa(res_id, res_ty, val);
        Ok(())
    }

    pub(super) fn load_from_ptr(
        &mut self,
        ptr: PtrVal,
        res_ty: u32,
    ) -> Result<SimdVal, CompileError> {
        let val = match ptr {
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
                // Reject raw/aggregate/BDA reads overlapping any non-BDA logical pointer
                // local so host VAs can never be leaked or re-tagged via OpLoad.
                if self.type_contains_non_bda_ptr(pointee_ty)
                    || self.type_contains_non_bda_ptr(res_ty)
                    || (ptr_bounds.is_some()
                        && (pointee_ty == 0
                            || self.type_component_types(pointee_ty)
                                != self.type_component_types(res_ty)))
                {
                    return Err(CompileError::Unsupported(format!(
                        "OpLoad cannot read non-PhysicalStorageBuffer pointer local %{pointee_ty} as %{res_ty}"
                    )));
                }
                let comp_tys = self.type_component_types(res_ty);
                if comp_tys.is_empty() {
                    return Ok(SimdVal::Vector(Vec::new()));
                }
                let comp_count = comp_tys.len();
                match storage {
                    LocalStorage::Vars(vars) => {
                        if let Some(dyn_var) = dyn_comp_offset {
                            let dyn_v = self.fb.use_var(dyn_var);
                            let zeros: Vec<Value> =
                                comp_tys.iter().map(|&t| self.zero_vec(t)).collect();
                            let mut out = zeros.clone();
                            let step = if dyn_stride > 0 {
                                dyn_stride
                            } else {
                                comp_count
                            };
                            let avail_max = vars.len().saturating_sub(comp_offset + comp_count);
                            let max_k = if dyn_stride > 0 {
                                dyn_max_offset.min(avail_max)
                            } else {
                                avail_max
                            };
                            let mut k = 0usize;
                            while k <= max_k && comp_offset + k + comp_count <= vars.len() {
                                let cand: Vec<Value> = vars
                                    [comp_offset + k..comp_offset + k + comp_count]
                                    .iter()
                                    .map(|&v| self.fb.use_var(v))
                                    .collect();
                                let types_match = cand
                                    .iter()
                                    .zip(comp_tys.iter())
                                    .all(|(&cv, &et)| self.fb.func.dfg.value_type(cv) == et);
                                if types_match {
                                    let k_v = self.splat_i32(k as i32);
                                    let eq = self.fb.ins().icmp(IntCC::Equal, dyn_v, k_v);
                                    out = self.masked_select_slice(eq, &cand, &out);
                                }
                                k += step;
                            }
                            if let Some(oob_var) = dyn_oob {
                                let oob_m = self.fb.use_var(oob_var);
                                let in_b = self.fb.ins().bnot(oob_m);
                                out = self.masked_select_slice(in_b, &out, &zeros);
                            }
                            if out.len() == 1 {
                                SimdVal::Scalar(out[0])
                            } else {
                                SimdVal::Vector(out)
                            }
                        } else if comp_count == 1 {
                            let vty = comp_tys[0];
                            let mut v = if comp_offset < vars.len() {
                                let cand = self.fb.use_var(vars[comp_offset]);
                                let ct = self.fb.func.dfg.value_type(cand);
                                if ct == vty {
                                    cand
                                } else if dyn_oob.is_some() {
                                    self.zero_vec(vty)
                                } else {
                                    return Err(CompileError::Unsupported(format!(
                                        "local OpLoad type mismatch at component 0 (off={comp_offset}): var={ct} vs res={vty}"
                                    )));
                                }
                            } else {
                                self.zero_vec(vty)
                            };
                            if let Some(oob_var) = dyn_oob {
                                let oob_m = self.fb.use_var(oob_var);
                                let in_b = self.fb.ins().bnot(oob_m);
                                let z = self.zero_vec(vty);
                                v = self.masked_select(in_b, v, z);
                            }
                            SimdVal::Scalar(v)
                        } else {
                            let mut out = Vec::with_capacity(comp_count);
                            for (i, &ety) in comp_tys.iter().enumerate() {
                                let val = if comp_offset + i < vars.len() {
                                    let cand = self.fb.use_var(vars[comp_offset + i]);
                                    let ct = self.fb.func.dfg.value_type(cand);
                                    if ct == ety {
                                        cand
                                    } else if dyn_oob.is_some() {
                                        self.zero_vec(ety)
                                    } else {
                                        return Err(CompileError::Unsupported(format!(
                                            "local OpLoad type mismatch at component {i} (off={comp_offset}): var={ct} vs res={ety}"
                                        )));
                                    }
                                } else {
                                    self.zero_vec(ety)
                                };
                                out.push(val);
                            }
                            if let Some(oob_var) = dyn_oob {
                                let oob_m = self.fb.use_var(oob_var);
                                let in_b = self.fb.ins().bnot(oob_m);
                                let zeros: Vec<Value> =
                                    comp_tys.iter().map(|&t| self.zero_vec(t)).collect();
                                out = self.masked_select_slice(in_b, &out, &zeros);
                            }
                            SimdVal::Vector(out)
                        }
                    }
                    LocalStorage::Slot {
                        slot,
                        comp_tys: slot_comp_tys,
                    } => {
                        let total_comps = slot_comp_tys.len();
                        if let Some(dyn_var) = dyn_comp_offset {
                            let zeros: Vec<Value> =
                                comp_tys.iter().map(|&t| self.zero_vec(t)).collect();
                            if comp_offset.saturating_add(comp_count) > total_comps {
                                return Ok(if zeros.len() == 1 {
                                    SimdVal::Scalar(zeros[0])
                                } else {
                                    SimdVal::Vector(zeros)
                                });
                            }
                            let step = if dyn_stride > 0 {
                                dyn_stride
                            } else {
                                comp_count
                            };
                            let avail_max = total_comps - (comp_offset + comp_count);
                            let max_k = if dyn_stride > 0 {
                                dyn_max_offset.min(avail_max)
                            } else {
                                avail_max
                            };
                            let all_simd4 = comp_tys
                                .iter()
                                .all(|&t| t == types::F32X4 || t == types::I32X4);
                            let mut all_aligned_match = all_simd4;
                            if all_aligned_match {
                                let mut k = 0usize;
                                while k <= max_k && comp_offset + k + comp_count <= total_comps {
                                    if slot_comp_tys[comp_offset + k..comp_offset + k + comp_count]
                                        != comp_tys[..]
                                    {
                                        all_aligned_match = false;
                                        break;
                                    }
                                    k += step;
                                }
                            }
                            let dyn_v = self.fb.use_var(dyn_var);
                            let mut out = if all_aligned_match {
                                // O(1) branchless per-lane indexed load from the 16-byte-aligned StackSlot.
                                let base_ptr = self.fb.ins().stack_addr(self.ptr_ty, slot, 0);
                                let zero_i32 = self.fb.ins().iconst(types::I32, 0);
                                let mut lane_ptrs = [base_ptr; 4];
                                let mut lane_in_range = [zero_i32; 4];
                                for lane in 0..4usize {
                                    let idx_l = self.fb.ins().extractlane(dyn_v, lane as u8);
                                    let in_r = self.fb.ins().icmp_imm_u(
                                        IntCC::UnsignedLessThanOrEqual,
                                        idx_l,
                                        max_k as i64,
                                    );
                                    let safe_idx = self.fb.ins().select(in_r, idx_l, zero_i32);
                                    let safe_p = if self.ptr_ty == types::I64 {
                                        self.fb.ins().uextend(types::I64, safe_idx)
                                    } else {
                                        safe_idx
                                    };
                                    let off_l = self.fb.ins().ishl_imm_u(safe_p, 4);
                                    lane_ptrs[lane] = self.fb.ins().iadd(base_ptr, off_l);
                                    lane_in_range[lane] = in_r;
                                }
                                let mf = MemFlagsData::trusted();
                                let mut acc = Vec::with_capacity(comp_count);
                                for (ci, &ety) in comp_tys.iter().enumerate() {
                                    let (s_ty, z_s) = if ety == types::F32X4 {
                                        (types::F32, self.fb.ins().f32const(0.0))
                                    } else {
                                        (types::I32, zero_i32)
                                    };
                                    let mut vec = self.zero_vec(ety);
                                    for lane in 0..4usize {
                                        let disp = ((comp_offset + ci) * 16 + lane * 4) as i32;
                                        let lv =
                                            self.fb.ins().load(s_ty, mf, lane_ptrs[lane], disp);
                                        let sv = self.fb.ins().select(lane_in_range[lane], lv, z_s);
                                        vec = self.fb.ins().insertlane(vec, sv, lane as u8);
                                    }
                                    acc.push(vec);
                                }
                                acc
                            } else {
                                // Fallback for mixed-type bitcasted pointers on a StackSlot.
                                let mut acc = zeros.clone();
                                let mut k = 0usize;
                                while k <= max_k && comp_offset + k + comp_count <= total_comps {
                                    if slot_comp_tys[comp_offset + k..comp_offset + k + comp_count]
                                        == comp_tys[..]
                                    {
                                        let cand: Vec<Value> = comp_tys
                                            .iter()
                                            .enumerate()
                                            .map(|(i, &ety)| {
                                                self.slot_load(
                                                    ety,
                                                    slot,
                                                    ((comp_offset + k + i) * 16) as i32,
                                                )
                                            })
                                            .collect();
                                        let k_v = self.splat_i32(k as i32);
                                        let eq = self.fb.ins().icmp(IntCC::Equal, dyn_v, k_v);
                                        acc = self.masked_select_slice(eq, &cand, &acc);
                                    }
                                    k += step;
                                }
                                acc
                            };
                            if let Some(oob_var) = dyn_oob {
                                let oob_m = self.fb.use_var(oob_var);
                                let in_b = self.fb.ins().bnot(oob_m);
                                out = self.masked_select_slice(in_b, &out, &zeros);
                            }
                            if out.len() == 1 {
                                SimdVal::Scalar(out[0])
                            } else {
                                SimdVal::Vector(out)
                            }
                        } else if comp_count == 1 {
                            let vty = comp_tys[0];
                            let mut v = if comp_offset < total_comps {
                                let ct = slot_comp_tys[comp_offset];
                                if ct == vty {
                                    self.slot_load(vty, slot, (comp_offset * 16) as i32)
                                } else if dyn_oob.is_some() {
                                    self.zero_vec(vty)
                                } else {
                                    return Err(CompileError::Unsupported(format!(
                                        "local OpLoad type mismatch at component 0 (off={comp_offset}): slot={ct} vs res={vty}"
                                    )));
                                }
                            } else {
                                self.zero_vec(vty)
                            };
                            if let Some(oob_var) = dyn_oob {
                                let oob_m = self.fb.use_var(oob_var);
                                let in_b = self.fb.ins().bnot(oob_m);
                                let z = self.zero_vec(vty);
                                v = self.masked_select(in_b, v, z);
                            }
                            SimdVal::Scalar(v)
                        } else {
                            let mut out = Vec::with_capacity(comp_count);
                            for (i, &ety) in comp_tys.iter().enumerate() {
                                let val = if comp_offset + i < total_comps {
                                    let ct = slot_comp_tys[comp_offset + i];
                                    if ct == ety {
                                        self.slot_load(ety, slot, ((comp_offset + i) * 16) as i32)
                                    } else if dyn_oob.is_some() {
                                        self.zero_vec(ety)
                                    } else {
                                        return Err(CompileError::Unsupported(format!(
                                            "local OpLoad type mismatch at component {i} (off={comp_offset}): slot={ct} vs res={ety}"
                                        )));
                                    }
                                } else {
                                    self.zero_vec(ety)
                                };
                                out.push(val);
                            }
                            if let Some(oob_var) = dyn_oob {
                                let oob_m = self.fb.use_var(oob_var);
                                let in_b = self.fb.ins().bnot(oob_m);
                                let zeros: Vec<Value> =
                                    comp_tys.iter().map(|&t| self.zero_vec(t)).collect();
                                out = self.masked_select_slice(in_b, &out, &zeros);
                            }
                            SimdVal::Vector(out)
                        }
                    }
                }
            }
            PtrVal::StageBlock {
                struct_ty,
                base_slot,
                is_output,
                flat,
                no_perspective,
                centroid,
            } => {
                let member_tys = match self.spv.types.get(&struct_ty) {
                    Some(SpirvType::Struct { member_tys, .. }) => member_tys.clone(),
                    _ => Vec::new(),
                };
                let mut out = Vec::new();
                for (m, mty) in member_tys.into_iter().enumerate() {
                    let sub_ptr = if let Some(&bi) =
                        self.spv.member_builtins.get(&(struct_ty, m as u32))
                    {
                        let arr_len = match self.spv.types.get(&mty) {
                            Some(SpirvType::Array { len_const_id, .. }) => {
                                self.const_u32(*len_const_id).unwrap_or(1) as usize
                            }
                            _ => 1,
                        };
                        PtrVal::Builtin {
                            builtin: bi,
                            is_output,
                            comp: None,
                            dyn_comp: None,
                            arr_len,
                            pointee_ty: mty,
                        }
                    } else {
                        let slot = stage_io_member_slot(self.spv, struct_ty, m, base_slot);
                        let m_flat = flat || self.spv.member_flat.contains(&(struct_ty, m as u32));
                        let m_nopersp = no_perspective
                            || self
                                .spv
                                .member_no_perspective
                                .contains(&(struct_ty, m as u32));
                        let m_centroid =
                            centroid || self.spv.member_centroid.contains(&(struct_ty, m as u32));
                        match (self.stage, is_output) {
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
                        }
                    };
                    let sv = self.load_from_ptr(sub_ptr, mty)?;
                    out.extend(sv.as_components());
                }
                if out.len() == 1 {
                    SimdVal::Scalar(out[0])
                } else {
                    SimdVal::Vector(out)
                }
            }
            PtrVal::GsInputArray {
                builtin,
                base_slot,
                array_ty,
                vert_ty,
            } => {
                let len = match self.spv.types.get(&array_ty) {
                    Some(SpirvType::Array { len_const_id, .. }) => {
                        self.const_u32(*len_const_id).unwrap_or(1) as usize
                    }
                    _ => 1,
                };
                let zero_i = self.fb.ins().iconst(types::I32, 0);
                let one_i = self.fb.ins().iconst(types::I32, 1);
                let max_idx_raw = self.fb.ins().isub(self.gs_in_vert_count, one_i);
                let max_idx = self.fb.ins().smax(max_idx_raw, zero_i);
                let stride = core::mem::size_of::<GsInVertex>() as i64;
                let mut out = Vec::new();
                for v_i in 0..len {
                    let idx_s = self.fb.ins().iconst(types::I32, v_i as i64);
                    let clamped = self.fb.ins().smin(idx_s, max_idx);
                    let idx64 = self.fb.ins().uextend(types::I64, clamped);
                    let bo = self.fb.ins().imul_imm_u(idx64, stride);
                    let vp = self.fb.ins().iadd(self.gs_in_verts_ptr, bo);
                    let vp_var = self.new_tracked_var(self.ptr_ty, vp);
                    let elem_ptr = if let Some(bi) = builtin {
                        PtrVal::GsInputBuiltin {
                            vert_ptr: vp_var,
                            builtin: bi,
                            comp: None,
                            dyn_comp: None,
                            pointee_ty: vert_ty,
                        }
                    } else if matches!(
                        self.spv.types.get(&vert_ty),
                        Some(SpirvType::Struct { is_block: true, .. })
                    ) {
                        PtrVal::GsInputBlock {
                            vert_ptr: vp_var,
                            struct_ty: vert_ty,
                            base_slot,
                        }
                    } else {
                        PtrVal::GsInputVarying {
                            vert_ptr: vp_var,
                            scalar_slot: base_slot,
                            dyn_slot: None,
                            pointee_ty: vert_ty,
                        }
                    };
                    let sv = self.load_from_ptr(elem_ptr, vert_ty)?;
                    out.extend(sv.as_components());
                }
                if out.len() == 1 {
                    SimdVal::Scalar(out[0])
                } else {
                    SimdVal::Vector(out)
                }
            }
            PtrVal::GsInputBlock {
                vert_ptr,
                struct_ty,
                base_slot,
            } => {
                let member_tys = match self.spv.types.get(&struct_ty) {
                    Some(SpirvType::Struct { member_tys, .. }) => member_tys.clone(),
                    _ => Vec::new(),
                };
                let mut out = Vec::new();
                for (m, mty) in member_tys.into_iter().enumerate() {
                    let sub_ptr =
                        if let Some(&bi) = self.spv.member_builtins.get(&(struct_ty, m as u32)) {
                            PtrVal::GsInputBuiltin {
                                vert_ptr,
                                builtin: bi,
                                comp: None,
                                dyn_comp: None,
                                pointee_ty: mty,
                            }
                        } else {
                            let slot = stage_io_member_slot(self.spv, struct_ty, m, base_slot);
                            PtrVal::GsInputVarying {
                                vert_ptr,
                                scalar_slot: slot,
                                dyn_slot: None,
                                pointee_ty: mty,
                            }
                        };
                    let sv = self.load_from_ptr(sub_ptr, mty)?;
                    out.extend(sv.as_components());
                }
                if out.len() == 1 {
                    SimdVal::Scalar(out[0])
                } else {
                    SimdVal::Vector(out)
                }
            }
            PtrVal::GsInputBuiltin {
                vert_ptr,
                builtin,
                comp,
                dyn_comp,
                ..
            } => {
                let vp = self.fb.use_var(vert_ptr);
                let mf = MemFlagsData::trusted();
                if builtin == BuiltIn::Layer {
                    let s = self.fb.ins().load(
                        types::I32,
                        mf,
                        vp,
                        offset_of!(GsInVertex, layer) as i32,
                    );
                    return Ok(SimdVal::Scalar(self.fb.ins().splat(types::I32X4, s)));
                }
                let (field_off, max_elems) = match builtin {
                    BuiltIn::Position => (offset_of!(GsInVertex, pos) as i32, 4usize),
                    BuiltIn::PointSize => (offset_of!(GsInVertex, point_size) as i32, 1usize),
                    BuiltIn::ClipDistance => (offset_of!(GsInVertex, clip_dist) as i32, 8usize),
                    BuiltIn::CullDistance => (offset_of!(GsInVertex, cull_dist) as i32, 8usize),
                    other => {
                        return Err(CompileError::Unsupported(format!(
                            "unsupported GS input BuiltIn {other:?}"
                        )));
                    }
                };
                if let Some(dc_var) = dyn_comp {
                    let dv = self.fb.use_var(dc_var);
                    let d0 = self.fb.ins().extractlane(dv, 0);
                    let base_c = comp.unwrap_or(0) as i64;
                    let idx_raw = if base_c == 0 {
                        d0
                    } else {
                        self.fb.ins().iadd_imm_u(d0, base_c)
                    };
                    let zero_i = self.fb.ins().iconst(types::I32, 0);
                    let max_i = self.fb.ins().iconst(types::I32, (max_elems - 1) as i64);
                    let c0 = self.fb.ins().smax(idx_raw, zero_i);
                    let c = self.fb.ins().smin(c0, max_i);
                    let c64 = self.fb.ins().uextend(types::I64, c);
                    let bo = self.fb.ins().ishl_imm_u(c64, 2);
                    let addr = self.fb.ins().iadd(vp, bo);
                    let s = self.fb.ins().load(types::F32, mf, addr, field_off);
                    SimdVal::Scalar(self.fb.ins().splat(types::F32X4, s))
                } else if let Some(c) = comp {
                    let cc = c.min(max_elems - 1);
                    let s = self
                        .fb
                        .ins()
                        .load(types::F32, mf, vp, field_off + (cc * 4) as i32);
                    SimdVal::Scalar(self.fb.ins().splat(types::F32X4, s))
                } else {
                    let n = self.type_component_types(res_ty).len().clamp(1, max_elems);
                    let mut vs = Vec::with_capacity(n);
                    for c in 0..n {
                        let s = self
                            .fb
                            .ins()
                            .load(types::F32, mf, vp, field_off + (c * 4) as i32);
                        vs.push(self.fb.ins().splat(types::F32X4, s));
                    }
                    if vs.len() == 1 {
                        SimdVal::Scalar(vs[0])
                    } else {
                        SimdVal::Vector(vs)
                    }
                }
            }
            PtrVal::GsInputVarying {
                vert_ptr,
                scalar_slot,
                dyn_slot,
                ..
            } => {
                let vp = self.fb.use_var(vert_ptr);
                let mf = MemFlagsData::trusted();
                let attrs_off = offset_of!(GsInVertex, attrs) as i32;
                let mut leaves = Vec::new();
                collect_stage_io_leaf_slots(self.spv, res_ty, scalar_slot, &mut leaves);
                let mut vs = Vec::with_capacity(leaves.len().max(1));
                let dyn_s0 = dyn_slot.map(|dv| {
                    let v = self.fb.use_var(dv);
                    self.fb.ins().extractlane(v, 0)
                });
                for (slot, vty) in leaves {
                    let scalar_ty = if vty == types::F32X4 {
                        types::F32
                    } else {
                        types::I32
                    };
                    let s = if let Some(d0) = dyn_s0 {
                        let raw = if slot == 0 {
                            d0
                        } else {
                            self.fb.ins().iadd_imm_u(d0, slot as i64)
                        };
                        let zero_i = self.fb.ins().iconst(types::I32, 0);
                        let max_i = self
                            .fb
                            .ins()
                            .iconst(types::I32, (MAX_VARYING_SCALARS - 1) as i64);
                        let c0 = self.fb.ins().smax(raw, zero_i);
                        let c = self.fb.ins().smin(c0, max_i);
                        let c64 = self.fb.ins().uextend(types::I64, c);
                        let bo = self.fb.ins().ishl_imm_u(c64, 2);
                        let addr = self.fb.ins().iadd(vp, bo);
                        self.fb.ins().load(scalar_ty, mf, addr, attrs_off)
                    } else {
                        let cslot = slot.min(MAX_VARYING_SCALARS - 1);
                        self.fb
                            .ins()
                            .load(scalar_ty, mf, vp, attrs_off + (cslot * 4) as i32)
                    };
                    vs.push(self.fb.ins().splat(vty, s));
                }
                if vs.len() == 1 {
                    SimdVal::Scalar(vs[0])
                } else {
                    SimdVal::Vector(vs)
                }
            }
            PtrVal::GsOutput {
                scalar_slot,
                dyn_slot,
                ..
            } => {
                let mf = MemFlagsData::trusted();
                let attrs_off = offset_of!(GeometryWaveContext, cur_attrs) as i32;
                let mut leaves = Vec::new();
                collect_stage_io_leaf_slots(self.spv, res_ty, scalar_slot, &mut leaves);
                let mut vs = Vec::with_capacity(leaves.len().max(1));
                let dyn_s0 = dyn_slot.map(|dv| {
                    let v = self.fb.use_var(dv);
                    self.fb.ins().extractlane(v, 0)
                });
                for (slot, vty) in leaves {
                    let scalar_ty = if vty == types::F32X4 {
                        types::F32
                    } else {
                        types::I32
                    };
                    let s = if let Some(d0) = dyn_s0 {
                        let raw = if slot == 0 {
                            d0
                        } else {
                            self.fb.ins().iadd_imm_u(d0, slot as i64)
                        };
                        let zero_i = self.fb.ins().iconst(types::I32, 0);
                        let max_i = self
                            .fb
                            .ins()
                            .iconst(types::I32, (MAX_VARYING_SCALARS - 1) as i64);
                        let c0 = self.fb.ins().smax(raw, zero_i);
                        let c = self.fb.ins().smin(c0, max_i);
                        let c64 = self.fb.ins().uextend(types::I64, c);
                        let bo = self.fb.ins().ishl_imm_u(c64, 2);
                        let addr = self.fb.ins().iadd(self.ctx_ptr, bo);
                        self.fb.ins().load(scalar_ty, mf, addr, attrs_off)
                    } else {
                        let cslot = slot.min(MAX_VARYING_SCALARS - 1);
                        self.fb.ins().load(
                            scalar_ty,
                            mf,
                            self.ctx_ptr,
                            attrs_off + (cslot * 4) as i32,
                        )
                    };
                    vs.push(self.fb.ins().splat(vty, s));
                }
                if vs.len() == 1 {
                    SimdVal::Scalar(vs[0])
                } else {
                    SimdVal::Vector(vs)
                }
            }
            PtrVal::VsInput {
                scalar_slot,
                dyn_slot,
                ..
            } => {
                let mut leaves = Vec::new();
                collect_stage_io_leaf_slots(self.spv, res_ty, scalar_slot, &mut leaves);
                let base_addr = self
                    .fb
                    .ins()
                    .iadd(self.vs_in_attrs_ptr, self.strip_byte_off);
                let mut vs = Vec::with_capacity(leaves.len().max(1));
                if let Some(dv) = dyn_slot {
                    let dyn_v = self.fb.use_var(dv);
                    let zero_i = self.fb.ins().iconst(types::I32, 0);
                    let max_i = self
                        .fb
                        .ins()
                        .iconst(types::I32, (MAX_VARYING_SCALARS - 1) as i64);
                    for (slot, vty) in leaves {
                        let scalar_ty = if vty == types::F32X4 {
                            types::F32
                        } else {
                            types::I32
                        };
                        let mut vec_v = self.zero_vec(vty);
                        for lane in 0..4u8 {
                            let d = self.fb.ins().extractlane(dyn_v, lane);
                            let raw = self.fb.ins().iadd_imm_u(d, slot as i64);
                            let c0 = self.fb.ins().smax(raw, zero_i);
                            let c = self.fb.ins().smin(c0, max_i);
                            let c64 = self.fb.ins().uextend(types::I64, c);
                            let bo = self.fb.ins().ishl_imm_u(c64, 8);
                            let addr = self.fb.ins().iadd(base_addr, bo);
                            let s = self.fb.ins().load(
                                scalar_ty,
                                MemFlagsData::new(),
                                addr,
                                (lane as i32) * 4,
                            );
                            vec_v = self.fb.ins().insertlane(vec_v, s, lane);
                        }
                        vs.push(vec_v);
                    }
                } else {
                    for (slot, vty) in leaves {
                        let cslot = slot.min(MAX_VARYING_SCALARS - 1);
                        let v = self.fb.ins().load(
                            vty,
                            MemFlagsData::new(),
                            base_addr,
                            (cslot * 256) as i32,
                        );
                        vs.push(v);
                    }
                }
                if vs.len() == 1 {
                    SimdVal::Scalar(vs[0])
                } else {
                    SimdVal::Vector(vs)
                }
            }
            PtrVal::FsInput {
                scalar_slot,
                dyn_slot,
                flat,
                no_perspective,
                centroid,
                ..
            } => {
                let mut leaves = Vec::new();
                collect_stage_io_leaf_slots(self.spv, res_ty, scalar_slot, &mut leaves);
                let centroid_bary = if centroid && !flat {
                    if matches!(
                        self.fs_variant,
                        FsVariant::FullAffineNoDepth | FsVariant::FastPerspNoDepth
                    ) {
                        None
                    } else {
                        Some(self.emit_fs_centroid_bary(no_perspective))
                    }
                } else {
                    None
                };
                let mut vs = Vec::with_capacity(leaves.len().max(1));
                for (slot, vty) in leaves {
                    let raw_f = if let Some(dv) = dyn_slot {
                        let dyn_v = self.fb.use_var(dv);
                        if let Some((w1, w2)) = centroid_bary {
                            self.emit_fs_pull_varying_dyn_with_bary(slot, dyn_v, flat, w1, w2)
                        } else {
                            self.emit_fs_pull_varying_dyn(slot, dyn_v, flat, no_perspective)
                        }
                    } else if let Some((w1, w2)) = centroid_bary {
                        let cslot = slot.min(MAX_VARYING_SCALARS - 1);
                        self.emit_fs_pull_varying_with_bary(cslot, flat, w1, w2)
                    } else {
                        let cslot = slot.min(MAX_VARYING_SCALARS - 1);
                        self.emit_fs_pull_varying(cslot, flat, no_perspective)
                    };
                    let typed_v = if vty == types::I32X4 {
                        self.fb
                            .ins()
                            .bitcast(types::I32X4, MemFlagsData::new(), raw_f)
                    } else {
                        raw_f
                    };
                    vs.push(typed_v);
                }
                if vs.len() == 1 {
                    SimdVal::Scalar(vs[0])
                } else {
                    SimdVal::Vector(vs)
                }
            }
            PtrVal::Builtin {
                builtin,
                is_output,
                comp,
                dyn_comp,
                arr_len,
                ..
            } => {
                if !Self::builtin_allowed_for_stage(self.stage, builtin, is_output) {
                    return Err(CompileError::Unsupported(format!(
                        "BuiltIn::{builtin:?} (output={is_output}) is not valid in {:?} stage",
                        self.stage
                    )));
                }
                if self.stage == CompileStage::Geometry
                    && (is_output
                        || matches!(
                            builtin,
                            BuiltIn::InvocationId
                                | BuiltIn::PrimitiveId
                                | BuiltIn::Layer
                                | BuiltIn::ViewportIndex
                        ))
                {
                    let mf = MemFlagsData::trusted();
                    match builtin {
                        BuiltIn::InvocationId => {
                            return Ok(SimdVal::Scalar(self.gs_invocation_id_v))
                        }
                        BuiltIn::PrimitiveId if !is_output => {
                            return Ok(SimdVal::Scalar(self.gs_in_prim_id_v));
                        }
                        BuiltIn::PrimitiveId => {
                            let s = self.fb.ins().load(
                                types::I32,
                                mf,
                                self.ctx_ptr,
                                offset_of!(GeometryWaveContext, cur_prim_id) as i32,
                            );
                            return Ok(SimdVal::Scalar(self.fb.ins().splat(types::I32X4, s)));
                        }
                        BuiltIn::Layer => {
                            let s = self.fb.ins().load(
                                types::I32,
                                mf,
                                self.ctx_ptr,
                                offset_of!(GeometryWaveContext, cur_layer) as i32,
                            );
                            return Ok(SimdVal::Scalar(self.fb.ins().splat(types::I32X4, s)));
                        }
                        BuiltIn::ViewportIndex => {
                            let s = self.fb.ins().load(
                                types::I32,
                                mf,
                                self.ctx_ptr,
                                offset_of!(GeometryWaveContext, cur_viewport_index) as i32,
                            );
                            return Ok(SimdVal::Scalar(self.fb.ins().splat(types::I32X4, s)));
                        }
                        BuiltIn::Position
                        | BuiltIn::PointSize
                        | BuiltIn::ClipDistance
                        | BuiltIn::CullDistance => {
                            let (field_off, max_elems) = match builtin {
                                BuiltIn::Position => {
                                    (offset_of!(GeometryWaveContext, cur_pos) as i32, 4usize)
                                }
                                BuiltIn::PointSize => (
                                    offset_of!(GeometryWaveContext, cur_point_size) as i32,
                                    1usize,
                                ),
                                BuiltIn::ClipDistance => (
                                    offset_of!(GeometryWaveContext, cur_clip_dist) as i32,
                                    8usize,
                                ),
                                _ => (
                                    offset_of!(GeometryWaveContext, cur_cull_dist) as i32,
                                    8usize,
                                ),
                            };
                            if let Some(dc_var) = dyn_comp {
                                let dv = self.fb.use_var(dc_var);
                                let d0 = self.fb.ins().extractlane(dv, 0);
                                let base_c = comp.unwrap_or(0) as i64;
                                let idx_raw = if base_c == 0 {
                                    d0
                                } else {
                                    self.fb.ins().iadd_imm_u(d0, base_c)
                                };
                                let zero_i = self.fb.ins().iconst(types::I32, 0);
                                let max_i =
                                    self.fb.ins().iconst(types::I32, (max_elems - 1) as i64);
                                let c0 = self.fb.ins().smax(idx_raw, zero_i);
                                let c = self.fb.ins().smin(c0, max_i);
                                let c64 = self.fb.ins().uextend(types::I64, c);
                                let bo = self.fb.ins().ishl_imm_u(c64, 2);
                                let addr = self.fb.ins().iadd(self.ctx_ptr, bo);
                                let s = self.fb.ins().load(types::F32, mf, addr, field_off);
                                return Ok(SimdVal::Scalar(self.fb.ins().splat(types::F32X4, s)));
                            } else if let Some(c) = comp {
                                let cc = c.min(max_elems - 1);
                                let s = self.fb.ins().load(
                                    types::F32,
                                    mf,
                                    self.ctx_ptr,
                                    field_off + (cc * 4) as i32,
                                );
                                return Ok(SimdVal::Scalar(self.fb.ins().splat(types::F32X4, s)));
                            } else {
                                let n = self.type_component_types(res_ty).len().clamp(1, max_elems);
                                let mut vs = Vec::with_capacity(n);
                                for c in 0..n {
                                    let s = self.fb.ins().load(
                                        types::F32,
                                        mf,
                                        self.ctx_ptr,
                                        field_off + (c * 4) as i32,
                                    );
                                    vs.push(self.fb.ins().splat(types::F32X4, s));
                                }
                                return Ok(if vs.len() == 1 {
                                    SimdVal::Scalar(vs[0])
                                } else {
                                    SimdVal::Vector(vs)
                                });
                            }
                        }
                        _ => {}
                    }
                }
                let vals: Vec<Value> = match builtin {
                    BuiltIn::GlobalInvocationId => self.global_id_v.to_vec(),
                    BuiltIn::LocalInvocationId => self.local_id_v.to_vec(),
                    BuiltIn::WorkgroupId => vec![
                        self.fb.ins().splat(types::I32X4, self.wg_id[0]),
                        self.fb.ins().splat(types::I32X4, self.wg_id[1]),
                        self.fb.ins().splat(types::I32X4, self.wg_id[2]),
                    ],
                    BuiltIn::NumWorkgroups => vec![
                        self.fb.ins().splat(types::I32X4, self.num_wg[0]),
                        self.fb.ins().splat(types::I32X4, self.num_wg[1]),
                        self.fb.ins().splat(types::I32X4, self.num_wg[2]),
                    ],
                    BuiltIn::WorkgroupSize => vec![
                        self.fb.ins().splat(types::I32X4, self.local_sz[0]),
                        self.fb.ins().splat(types::I32X4, self.local_sz[1]),
                        self.fb.ins().splat(types::I32X4, self.local_sz[2]),
                    ],
                    BuiltIn::LocalInvocationIndex => vec![self.local_idx_v],
                    BuiltIn::SubgroupSize | BuiltIn::SubgroupMaxSize => {
                        vec![self.splat_i32(self.subgroup_size as i32)]
                    }
                    BuiltIn::SubgroupLocalInvocationId => {
                        if self.stage == CompileStage::Compute && self.subgroup_size > 4 {
                            vec![self.subgroup_local_id_v]
                        } else {
                            let mut v = self.splat_i32(0);
                            for lane in 0..4u8 {
                                let c = self.fb.ins().iconst(types::I32, lane as i64);
                                v = self.fb.ins().insertlane(v, c, lane);
                            }
                            vec![v]
                        }
                    }
                    BuiltIn::SubgroupId => {
                        if self.stage == CompileStage::Compute {
                            vec![self.subgroup_id_v]
                        } else {
                            vec![self.splat_i32(0)]
                        }
                    }
                    BuiltIn::ViewIndex => {
                        if self.stage == CompileStage::Compute {
                            vec![self.splat_i32(0)]
                        } else {
                            vec![self.view_index_v]
                        }
                    }
                    BuiltIn::NumSubgroups | BuiltIn::NumEnqueuedSubgroups => {
                        if self.stage == CompileStage::Compute {
                            let wg_inv = self.local_size[0]
                                .saturating_mul(self.local_size[1])
                                .saturating_mul(self.local_size[2])
                                .max(1);
                            let sg = self.subgroup_size.max(4);
                            vec![self.splat_i32(wg_inv.div_ceil(sg) as i32)]
                        } else {
                            vec![self.splat_i32(1)]
                        }
                    }
                    BuiltIn::SubgroupEqMask
                    | BuiltIn::SubgroupLtMask
                    | BuiltIn::SubgroupLeMask
                    | BuiltIn::SubgroupGtMask
                    | BuiltIn::SubgroupGeMask => {
                        if self.stage != CompileStage::Compute || self.subgroup_size <= 4 {
                            let bits: [i32; 4] = match builtin {
                                BuiltIn::SubgroupEqMask => [1, 2, 4, 8],
                                BuiltIn::SubgroupLtMask => [0, 1, 3, 7],
                                BuiltIn::SubgroupLeMask => [1, 3, 7, 15],
                                BuiltIn::SubgroupGtMask => [14, 12, 8, 0],
                                _ => [15, 14, 12, 8],
                            };
                            let mut v0 = self.splat_i32(0);
                            for lane in 0..4u8 {
                                let c =
                                    self.fb.ins().iconst(types::I32, bits[lane as usize] as i64);
                                v0 = self.fb.ins().insertlane(v0, c, lane);
                            }
                            let z = self.splat_i32(0);
                            vec![v0, z, z, z]
                        } else {
                            let g_mask: u64 = if self.subgroup_size >= 64 {
                                u64::MAX
                            } else {
                                (1u64 << self.subgroup_size) - 1
                            };
                            let one64 = self.fb.ins().iconst(types::I64, 1);
                            let all64 = self.fb.ins().iconst(types::I64, -1);
                            let c63 = self.fb.ins().iconst(types::I64, 63);
                            let gm_v = self.fb.ins().iconst(types::I64, g_mask as i64);
                            let mut lo_v = self.splat_i32(0);
                            let mut hi_v = self.splat_i32(0);
                            for lane in 0..4u8 {
                                let lid32 =
                                    self.fb.ins().extractlane(self.subgroup_local_id_v, lane);
                                let lid64 = self.fb.ins().uextend(types::I64, lid32);
                                let m64 = match builtin {
                                    BuiltIn::SubgroupEqMask => self.fb.ins().ishl(one64, lid64),
                                    BuiltIn::SubgroupLtMask => {
                                        let sh = self.fb.ins().ishl(one64, lid64);
                                        self.fb.ins().iadd_imm_u(sh, -1)
                                    }
                                    BuiltIn::SubgroupLeMask => {
                                        let rsh = self.fb.ins().isub(c63, lid64);
                                        self.fb.ins().ushr(all64, rsh)
                                    }
                                    BuiltIn::SubgroupGtMask => {
                                        let rsh = self.fb.ins().isub(c63, lid64);
                                        let le = self.fb.ins().ushr(all64, rsh);
                                        let gt = self.fb.ins().bnot(le);
                                        self.fb.ins().band(gt, gm_v)
                                    }
                                    _ => {
                                        let sh = self.fb.ins().ishl(one64, lid64);
                                        let lt = self.fb.ins().iadd_imm_u(sh, -1);
                                        let ge = self.fb.ins().bnot(lt);
                                        self.fb.ins().band(ge, gm_v)
                                    }
                                };
                                let lo32 = self.fb.ins().ireduce(types::I32, m64);
                                let hi64 = self.fb.ins().ushr_imm_u(m64, 32);
                                let hi32 = self.fb.ins().ireduce(types::I32, hi64);
                                lo_v = self.fb.ins().insertlane(lo_v, lo32, lane);
                                hi_v = self.fb.ins().insertlane(hi_v, hi32, lane);
                            }
                            let z = self.splat_i32(0);
                            vec![lo_v, hi_v, z, z]
                        }
                    }
                    BuiltIn::VertexIndex => vec![self.vs_vertex_idx_v],
                    BuiltIn::InstanceIndex => vec![self.vs_instance_v],
                    BuiltIn::BaseVertex => vec![self.vs_base_vertex_v],
                    BuiltIn::BaseInstance => vec![self.vs_base_instance_v],
                    BuiltIn::DrawIndex => vec![self.vs_draw_index_v],
                    BuiltIn::DeviceIndex => vec![self.splat_i32(0)],
                    BuiltIn::Position => {
                        if self.stage != CompileStage::Vertex || !is_output {
                            return Err(CompileError::Unsupported(format!(
                                "BuiltIn::Position load is not valid in {:?} stage (output={is_output})",
                                self.stage
                            )));
                        }
                        let base_addr =
                            self.fb.ins().iadd(self.vs_out_pos_ptr, self.strip_byte_off);
                        let mut pos = Vec::with_capacity(4);
                        for c in 0..4usize {
                            pos.push(self.fb.ins().load(
                                types::F32X4,
                                MemFlagsData::new(),
                                base_addr,
                                (c * 256) as i32,
                            ));
                        }
                        pos
                    }
                    BuiltIn::PointSize => {
                        let non_null = self.fb.ins().icmp_imm_u(
                            IntCC::NotEqual,
                            self.vs_out_point_size_ptr,
                            0,
                        );
                        let load_blk = self.fb.create_block();
                        let def_blk = self.fb.create_block();
                        let join_blk = self.fb.create_block();
                        self.fb.append_block_param(join_blk, types::F32X4);
                        self.fb.ins().brif(non_null, load_blk, &[], def_blk, &[]);
                        self.fb.switch_to_block(load_blk);
                        self.fb.seal_block(load_blk);
                        let addr = self
                            .fb
                            .ins()
                            .iadd(self.vs_out_point_size_ptr, self.strip_byte_off);
                        let ps = self
                            .fb
                            .ins()
                            .load(types::F32X4, MemFlagsData::new(), addr, 0);
                        self.fb.ins().jump(join_blk, &[ps.into()]);
                        self.fb.switch_to_block(def_blk);
                        self.fb.seal_block(def_blk);
                        let one = self.splat_f32(1.0);
                        self.fb.ins().jump(join_blk, &[one.into()]);
                        self.fb.switch_to_block(join_blk);
                        self.fb.seal_block(join_blk);
                        vec![self.fb.block_params(join_blk)[0]]
                    }
                    BuiltIn::ClipDistance | BuiltIn::CullDistance => {
                        if self.stage == CompileStage::Fragment && !is_output {
                            let base_slot = if builtin == BuiltIn::ClipDistance {
                                CLIP_DIST_VARYING_BASE
                            } else {
                                CULL_DIST_VARYING_BASE
                            };
                            if dyn_comp.is_none() {
                                if let Some(c) = comp {
                                    let slot = base_slot + c.min(7);
                                    self.max_varying_scalars =
                                        self.max_varying_scalars.max(slot + 1);
                                    return Ok(SimdVal::Scalar(
                                        self.emit_fs_pull_varying(slot, false, false),
                                    ));
                                }
                            }
                            let n = if comp.is_some() || dyn_comp.is_some() {
                                arr_len.clamp(1, 8)
                            } else {
                                self.type_component_types(res_ty).len().clamp(1, 8)
                            };
                            self.max_varying_scalars = self.max_varying_scalars.max(base_slot + n);
                            (0..n)
                                .map(|c| self.emit_fs_pull_varying(base_slot + c, false, false))
                                .collect()
                        } else {
                            let base_ptr = if builtin == BuiltIn::ClipDistance {
                                self.vs_out_clip_dist_ptr
                            } else {
                                self.vs_out_cull_dist_ptr
                            };
                            let n = if comp.is_some() || dyn_comp.is_some() {
                                arr_len.clamp(1, 8)
                            } else {
                                self.type_component_types(res_ty).len().clamp(1, 8)
                            };
                            let non_null = self.fb.ins().icmp_imm_u(IntCC::NotEqual, base_ptr, 0);
                            let load_blk = self.fb.create_block();
                            let def_blk = self.fb.create_block();
                            let join_blk = self.fb.create_block();
                            for _ in 0..n {
                                self.fb.append_block_param(join_blk, types::F32X4);
                            }
                            self.fb.ins().brif(non_null, load_blk, &[], def_blk, &[]);
                            self.fb.switch_to_block(load_blk);
                            self.fb.seal_block(load_blk);
                            let addr = self.fb.ins().iadd(base_ptr, self.strip_byte_off);
                            let mut loaded = Vec::with_capacity(n);
                            for c in 0..n {
                                loaded.push(
                                    self.fb
                                        .ins()
                                        .load(
                                            types::F32X4,
                                            MemFlagsData::new(),
                                            addr,
                                            (c * 256) as i32,
                                        )
                                        .into(),
                                );
                            }
                            self.fb.ins().jump(join_blk, &loaded);
                            self.fb.switch_to_block(def_blk);
                            self.fb.seal_block(def_blk);
                            let zf = self.splat_f32(0.0);
                            let zeros: Vec<_> = (0..n).map(|_| zf.into()).collect();
                            self.fb.ins().jump(join_blk, &zeros);
                            self.fb.switch_to_block(join_blk);
                            self.fb.seal_block(join_blk);
                            self.fb.block_params(join_blk).to_vec()
                        }
                    }
                    BuiltIn::FragCoord => {
                        vec![self.fs_px_v, self.fs_py_v, self.fs_frag_z_v, self.fs_q_v]
                    }
                    BuiltIn::FrontFacing => vec![self.fs_front_facing_v],
                    BuiltIn::PrimitiveId => vec![self.fs_prim_id_v],
                    BuiltIn::Layer => {
                        if self.stage == CompileStage::Vertex {
                            let non_null =
                                self.fb
                                    .ins()
                                    .icmp_imm_u(IntCC::NotEqual, self.vs_out_layer_ptr, 0);
                            let load_blk = self.fb.create_block();
                            let def_blk = self.fb.create_block();
                            let join_blk = self.fb.create_block();
                            self.fb.append_block_param(join_blk, types::I32X4);
                            self.fb.ins().brif(non_null, load_blk, &[], def_blk, &[]);
                            self.fb.switch_to_block(load_blk);
                            self.fb.seal_block(load_blk);
                            let addr = self
                                .fb
                                .ins()
                                .iadd(self.vs_out_layer_ptr, self.strip_byte_off);
                            let layer =
                                self.fb
                                    .ins()
                                    .load(types::I32X4, MemFlagsData::new(), addr, 0);
                            self.fb.ins().jump(join_blk, &[layer.into()]);
                            self.fb.switch_to_block(def_blk);
                            self.fb.seal_block(def_blk);
                            let zero = self.zero_vec(types::I32X4);
                            self.fb.ins().jump(join_blk, &[zero.into()]);
                            self.fb.switch_to_block(join_blk);
                            self.fb.seal_block(join_blk);
                            vec![self.fb.block_params(join_blk)[0]]
                        } else {
                            vec![self.fs_layer_v]
                        }
                    }
                    BuiltIn::ViewportIndex => {
                        if self.stage == CompileStage::Vertex {
                            let non_null = self.fb.ins().icmp_imm_u(
                                IntCC::NotEqual,
                                self.vs_out_viewport_index_ptr,
                                0,
                            );
                            let load_blk = self.fb.create_block();
                            let def_blk = self.fb.create_block();
                            let join_blk = self.fb.create_block();
                            self.fb.append_block_param(join_blk, types::I32X4);
                            self.fb.ins().brif(non_null, load_blk, &[], def_blk, &[]);
                            self.fb.switch_to_block(load_blk);
                            self.fb.seal_block(load_blk);
                            let addr = self
                                .fb
                                .ins()
                                .iadd(self.vs_out_viewport_index_ptr, self.strip_byte_off);
                            let vi = self
                                .fb
                                .ins()
                                .load(types::I32X4, MemFlagsData::new(), addr, 0);
                            self.fb.ins().jump(join_blk, &[vi.into()]);
                            self.fb.switch_to_block(def_blk);
                            self.fb.seal_block(def_blk);
                            let zero = self.zero_vec(types::I32X4);
                            self.fb.ins().jump(join_blk, &[zero.into()]);
                            self.fb.switch_to_block(join_blk);
                            self.fb.seal_block(join_blk);
                            vec![self.fb.block_params(join_blk)[0]]
                        } else {
                            vec![self.fs_viewport_index_v]
                        }
                    }
                    BuiltIn::HelperInvocation => {
                        let live = self
                            .fs_live_mask_var
                            .map(|flv| self.fb.use_var(flv))
                            .unwrap_or_else(|| self.splat_i32(-1));
                        vec![self.fb.ins().bnot(live)]
                    }
                    BuiltIn::SampleId => vec![self.fs_sample_id_v],
                    BuiltIn::SamplePosition => vec![self.fs_sample_pos_x_v, self.fs_sample_pos_y_v],
                    BuiltIn::SampleMask => {
                        let mask_ptr = if is_output {
                            self.fs_sample_mask_out_ptr
                        } else {
                            self.fs_sample_mask_in_ptr
                        };
                        let non_null = self.fb.ins().icmp_imm_u(IntCC::NotEqual, mask_ptr, 0);
                        let load_blk = self.fb.create_block();
                        let def_blk = self.fb.create_block();
                        let join_blk = self.fb.create_block();
                        self.fb.append_block_param(join_blk, types::I32X4);
                        self.fb.ins().brif(non_null, load_blk, &[], def_blk, &[]);
                        self.fb.switch_to_block(load_blk);
                        self.maybe_seal(load_blk);
                        let addr = self.fb.ins().iadd(mask_ptr, self.strip_byte_off);
                        let loaded =
                            self.fb
                                .ins()
                                .load(types::I32X4, MemFlagsData::trusted(), addr, 0);
                        self.fb.ins().jump(join_blk, &[loaded.into()]);
                        self.fb.switch_to_block(def_blk);
                        self.maybe_seal(def_blk);
                        let def_v = if is_output {
                            self.splat_i32(-1)
                        } else {
                            let one = self.splat_i32(1);
                            let sid0 = self.fb.ins().extractlane(self.fs_sample_id_v, 0);
                            self.fb.ins().ishl(one, sid0)
                        };
                        self.fb.ins().jump(join_blk, &[def_v.into()]);
                        self.fb.switch_to_block(join_blk);
                        self.maybe_seal(join_blk);
                        let m0 = self.fb.block_params(join_blk)[0];
                        vec![m0]
                    }
                    BuiltIn::FragStencilRefEXT => {
                        let non_null = self.fb.ins().icmp_imm_u(
                            IntCC::NotEqual,
                            self.fs_out_stencil_ref_ptr,
                            0,
                        );
                        let load_blk = self.fb.create_block();
                        let def_blk = self.fb.create_block();
                        let join_blk = self.fb.create_block();
                        self.fb.append_block_param(join_blk, types::I32X4);
                        self.fb.ins().brif(non_null, load_blk, &[], def_blk, &[]);
                        self.fb.switch_to_block(load_blk);
                        self.maybe_seal(load_blk);
                        let addr = self
                            .fb
                            .ins()
                            .iadd(self.fs_out_stencil_ref_ptr, self.strip_byte_off);
                        let loaded =
                            self.fb
                                .ins()
                                .load(types::I32X4, MemFlagsData::trusted(), addr, 0);
                        self.fb.ins().jump(join_blk, &[loaded.into()]);
                        self.fb.switch_to_block(def_blk);
                        self.maybe_seal(def_blk);
                        let def_v = self.splat_i32(0);
                        self.fb.ins().jump(join_blk, &[def_v.into()]);
                        self.fb.switch_to_block(join_blk);
                        self.maybe_seal(join_blk);
                        let s0 = self.fb.block_params(join_blk)[0];
                        vec![s0]
                    }
                    BuiltIn::PointCoord => {
                        let dx = self.fb.ins().fsub(self.fs_px_v, self.fs_point_min_x_v);
                        let dy = self.fb.ins().fsub(self.fs_py_v, self.fs_point_min_y_v);
                        let u_raw = self.fb.ins().fmul(dx, self.fs_point_inv_size_v);
                        let v_raw = self.fb.ins().fmul(dy, self.fs_point_inv_size_v);
                        let zf = self.splat_f32(0.0);
                        let u = self.masked_select(self.fs_is_point_mask_v, u_raw, zf);
                        let v = self.masked_select(self.fs_is_point_mask_v, v_raw, zf);
                        vec![u, v]
                    }
                    BuiltIn::FragDepth => {
                        let addr = self
                            .fb
                            .ins()
                            .iadd(self.fs_out_depth_ptr, self.strip_byte_off);
                        let d = self
                            .fb
                            .ins()
                            .load(types::F32X4, MemFlagsData::new(), addr, 0);
                        vec![d]
                    }
                    other => {
                        return Err(CompileError::Unsupported(format!(
                            "unsupported BuiltIn load {other:?}"
                        )));
                    }
                };
                if let Some(dc_var) = dyn_comp {
                    let dv = self.fb.use_var(dc_var);
                    let base_c = comp.unwrap_or(0);
                    let mut out = vals[0];
                    for (k, &v) in vals.iter().enumerate() {
                        if k >= base_c {
                            let kv = self.splat_i32((k - base_c) as i32);
                            let eq = self.fb.ins().icmp(IntCC::Equal, dv, kv);
                            out = self.masked_select(eq, v, out);
                        }
                    }
                    SimdVal::Scalar(out)
                } else if let Some(c) = comp {
                    SimdVal::Scalar(vals[c.min(vals.len() - 1)])
                } else if vals.len() == 1 {
                    SimdVal::Scalar(vals[0])
                } else {
                    SimdVal::Vector(vals)
                }
            }
            PtrVal::Buffer {
                set,
                binding,
                arr_elem,
                dyn_binding,
                is_readonly_ubo,
                is_desc_array,
                const_offset,
                byte_offset,
                matrix_stride,
                row_major,
                ..
            } => {
                if is_desc_array {
                    return Err(CompileError::Unsupported(
                        "OpLoad from descriptor array is not permitted".into(),
                    ));
                }
                if let Some(dv) = dyn_binding {
                    // Validate layout arithmetic, then take the fast single-lookup vectorized
                    // path whenever all 4 lanes reference the same descriptor index (Cranelift
                    // folds the branch away completely for compile-time uniform indices).
                    self.typed_mem_byte_extent(res_ty, matrix_stride, row_major)
                        .ok_or_else(|| {
                            CompileError::Unsupported(
                                "unbounded or overflowing dynamic descriptor load extent".into(),
                            )
                        })?;
                    let b_v = self.fb.use_var(dv);
                    let b0 = self.fb.ins().extractlane(b_v, 0);
                    let b0_splat = self.fb.ins().splat(types::I32X4, b0);
                    let diff = self.fb.ins().icmp(IntCC::NotEqual, b_v, b0_splat);
                    let any_diff = self.fb.ins().vany_true(diff);
                    let uni_blk = self.fb.create_block();
                    let div_blk = self.fb.create_block();
                    let merge_blk = self.fb.create_block();
                    self.fb.ins().brif(any_diff, div_blk, &[], uni_blk, &[]);

                    self.fb.switch_to_block(uni_blk);
                    self.maybe_seal(uni_blk);
                    let (base_ptr, size_u64) =
                        self.load_buffer_base_and_size_for_binding_idx(set, binding, b0);
                    let uni_val = if let Some(base_off) = const_offset {
                        if is_readonly_ubo {
                            if let Some(val) = self.try_emit_uniform_ro_load(
                                base_ptr,
                                size_u64,
                                base_off,
                                res_ty,
                                matrix_stride,
                                row_major,
                            ) {
                                val
                            } else {
                                let bo = self.eval_ptr_byte_offset(const_offset, byte_offset);
                                self.emit_load_from_mem(
                                    base_ptr,
                                    size_u64,
                                    bo,
                                    res_ty,
                                    matrix_stride,
                                    row_major,
                                )
                            }
                        } else if let Some(val) = self.try_emit_uniform_ssbo_load(
                            base_ptr,
                            size_u64,
                            base_off,
                            res_ty,
                            matrix_stride,
                            row_major,
                        ) {
                            val
                        } else {
                            let bo = self.eval_ptr_byte_offset(const_offset, byte_offset);
                            self.emit_load_from_mem(
                                base_ptr,
                                size_u64,
                                bo,
                                res_ty,
                                matrix_stride,
                                row_major,
                            )
                        }
                    } else {
                        let bo = self.eval_ptr_byte_offset(const_offset, byte_offset);
                        self.emit_load_from_mem(
                            base_ptr,
                            size_u64,
                            bo,
                            res_ty,
                            matrix_stride,
                            row_major,
                        )
                    };
                    let uni_comps = uni_val.as_components();
                    for &v in &uni_comps {
                        let ty = self.fb.func.dfg.value_type(v);
                        self.fb.append_block_param(merge_blk, ty);
                    }
                    let uni_args: Vec<cranelift_codegen::ir::BlockArg> = uni_comps
                        .iter()
                        .copied()
                        .map(cranelift_codegen::ir::BlockArg::Value)
                        .collect();
                    self.fb.ins().jump(merge_blk, &uni_args);

                    self.fb.switch_to_block(div_blk);
                    self.maybe_seal(div_blk);
                    let (raw_vals, bounds) = self.emit_ptr_to_raw_addrs_and_bounds(&ptr)?;
                    let mut div_comps = Vec::with_capacity(uni_comps.len());
                    self.emit_load_typed_raw(
                        raw_vals,
                        bounds,
                        0,
                        res_ty,
                        matrix_stride,
                        row_major,
                        &mut div_comps,
                    );
                    let div_args: Vec<cranelift_codegen::ir::BlockArg> = div_comps
                        .iter()
                        .copied()
                        .map(cranelift_codegen::ir::BlockArg::Value)
                        .collect();
                    self.fb.ins().jump(merge_blk, &div_args);

                    self.fb.switch_to_block(merge_blk);
                    self.maybe_seal(merge_blk);
                    let merged: Vec<Value> = self.fb.block_params(merge_blk).to_vec();
                    return Ok(if merged.len() == 1 {
                        SimdVal::Scalar(merged[0])
                    } else {
                        SimdVal::Vector(merged)
                    });
                }
                let (base_ptr, size_u64) =
                    self.load_buffer_base_and_size_elem(set, binding, arr_elem, None);
                if let Some(base_off) = const_offset {
                    if is_readonly_ubo {
                        if let Some(val) = self.try_emit_uniform_ro_load(
                            base_ptr,
                            size_u64,
                            base_off,
                            res_ty,
                            matrix_stride,
                            row_major,
                        ) {
                            return Ok(val);
                        }
                    } else if let Some(val) = self.try_emit_uniform_ssbo_load(
                        base_ptr,
                        size_u64,
                        base_off,
                        res_ty,
                        matrix_stride,
                        row_major,
                    ) {
                        return Ok(val);
                    }
                }
                let bo = self.eval_ptr_byte_offset(const_offset, byte_offset);
                self.emit_load_from_mem(base_ptr, size_u64, bo, res_ty, matrix_stride, row_major)
            }
            PtrVal::PushConstant {
                const_offset,
                byte_offset,
                matrix_stride,
                row_major,
                ..
            } => {
                let raw_size_u64 = self.fb.ins().uextend(types::I64, self.push_const_size);
                let pc_nz = self
                    .fb
                    .ins()
                    .icmp_imm_u(IntCC::NotEqual, self.push_const_ptr, 0);
                let zero_64 = self.fb.ins().iconst(types::I64, 0);
                let size_u64 = self.fb.ins().select(pc_nz, raw_size_u64, zero_64);
                if let Some(base_off) = const_offset {
                    if let Some(val) = self.try_emit_uniform_ro_load(
                        self.push_const_ptr,
                        size_u64,
                        base_off,
                        res_ty,
                        matrix_stride,
                        row_major,
                    ) {
                        return Ok(val);
                    }
                }
                let bo = self.eval_ptr_byte_offset(const_offset, byte_offset);
                self.emit_load_from_mem(
                    self.push_const_ptr,
                    size_u64,
                    bo,
                    res_ty,
                    matrix_stride,
                    row_major,
                )
            }
            PtrVal::Workgroup {
                const_offset,
                byte_offset,
                matrix_stride,
                row_major,
                ..
            } => {
                if self.stage != CompileStage::Compute {
                    return Err(CompileError::Unsupported(format!(
                        "StorageClass::Workgroup load is not valid in {:?} stage",
                        self.stage
                    )));
                }
                let bo = self.eval_ptr_byte_offset(const_offset, byte_offset);
                self.emit_load_from_mem(
                    self.workgroup_mem_ptr,
                    self.workgroup_mem_size_u64,
                    bo,
                    res_ty,
                    matrix_stride,
                    row_major,
                )
            }
            PtrVal::RawAddr {
                addrs,
                bounds,
                matrix_stride,
                row_major,
                ..
            } => {
                let raw_vals = [
                    self.fb.use_var(addrs[0]),
                    self.fb.use_var(addrs[1]),
                    self.fb.use_var(addrs[2]),
                    self.fb.use_var(addrs[3]),
                ];
                let bounds_vals = bounds.map(|(bv, ev)| {
                    (
                        [
                            self.fb.use_var(bv[0]),
                            self.fb.use_var(bv[1]),
                            self.fb.use_var(bv[2]),
                            self.fb.use_var(bv[3]),
                        ],
                        [
                            self.fb.use_var(ev[0]),
                            self.fb.use_var(ev[1]),
                            self.fb.use_var(ev[2]),
                            self.fb.use_var(ev[3]),
                        ],
                    )
                });
                let mut out = Vec::new();
                self.emit_load_typed_raw(
                    raw_vals,
                    bounds_vals,
                    0,
                    res_ty,
                    matrix_stride,
                    row_major,
                    &mut out,
                );
                if out.len() == 1 {
                    SimdVal::Scalar(out[0])
                } else {
                    SimdVal::Vector(out)
                }
            }
            PtrVal::VsOutput {
                scalar_slot,
                dyn_slot,
                ..
            } => {
                let mut leaves = Vec::new();
                collect_stage_io_leaf_slots(self.spv, res_ty, scalar_slot, &mut leaves);
                let base_addr = self
                    .fb
                    .ins()
                    .iadd(self.vs_out_attrs_ptr, self.strip_byte_off);
                let mut vs = Vec::with_capacity(leaves.len().max(1));
                if let Some(dv) = dyn_slot {
                    let dyn_v = self.fb.use_var(dv);
                    let zero_i = self.fb.ins().iconst(types::I32, 0);
                    let max_i = self
                        .fb
                        .ins()
                        .iconst(types::I32, (MAX_VARYING_SCALARS - 1) as i64);
                    for (slot, vty) in leaves {
                        let scalar_ty = if vty == types::F32X4 {
                            types::F32
                        } else {
                            types::I32
                        };
                        let mut vec_v = self.zero_vec(vty);
                        for lane in 0..4u8 {
                            let d = self.fb.ins().extractlane(dyn_v, lane);
                            let raw = self.fb.ins().iadd_imm_u(d, slot as i64);
                            let c0 = self.fb.ins().smax(raw, zero_i);
                            let c = self.fb.ins().smin(c0, max_i);
                            let c64 = self.fb.ins().uextend(types::I64, c);
                            let bo = self.fb.ins().ishl_imm_u(c64, 8);
                            let addr = self.fb.ins().iadd(base_addr, bo);
                            let s = self.fb.ins().load(
                                scalar_ty,
                                MemFlagsData::new(),
                                addr,
                                (lane as i32) * 4,
                            );
                            vec_v = self.fb.ins().insertlane(vec_v, s, lane);
                        }
                        vs.push(vec_v);
                    }
                } else {
                    for (slot, vty) in leaves {
                        let cslot = slot.min(MAX_VARYING_SCALARS - 1);
                        let v = self.fb.ins().load(
                            vty,
                            MemFlagsData::new(),
                            base_addr,
                            (cslot * 256) as i32,
                        );
                        vs.push(v);
                    }
                }
                if vs.len() == 1 {
                    SimdVal::Scalar(vs[0])
                } else {
                    SimdVal::Vector(vs)
                }
            }
            PtrVal::FsOutput {
                location,
                comp_offset,
                dyn_loc,
                dyn_comp,
                ..
            } => {
                let comp_tys = self.type_component_types(res_ty);
                let base_addr = self
                    .fb
                    .ins()
                    .iadd(self.fs_out_color_ptr, self.strip_byte_off);
                let mut vs = Vec::with_capacity(comp_tys.len().max(1));
                if dyn_loc.is_some() || dyn_comp.is_some() {
                    let loc_v = if let Some(dl) = dyn_loc {
                        let d = self.fb.use_var(dl);
                        let b = self.splat_i32(location as i32);
                        self.fb.ins().iadd(d, b)
                    } else {
                        self.splat_i32(location as i32)
                    };
                    let comp_v = if let Some(dc) = dyn_comp {
                        let d = self.fb.use_var(dc);
                        let b = self.splat_i32(comp_offset as i32);
                        self.fb.ins().iadd(d, b)
                    } else {
                        self.splat_i32(comp_offset as i32)
                    };
                    let zero_i = self.fb.ins().iconst(types::I32, 0);
                    let max_loc = self.fb.ins().iconst(types::I32, 8);
                    let max_comp = self.fb.ins().iconst(types::I32, 3);
                    for (i, vty) in comp_tys.into_iter().enumerate() {
                        let scalar_ty = if vty == types::F32X4 {
                            types::F32
                        } else {
                            types::I32
                        };
                        let mut acc = self.zero_vec(vty);
                        for lane in 0..4u8 {
                            let ll = self.fb.ins().extractlane(loc_v, lane);
                            let lc0 = self.fb.ins().smax(ll, zero_i);
                            let lc = self.fb.ins().smin(lc0, max_loc);
                            let cc_raw = self.fb.ins().extractlane(comp_v, lane);
                            let cc_i = if i == 0 {
                                cc_raw
                            } else {
                                self.fb.ins().iadd_imm_u(cc_raw, i as i64)
                            };
                            let cc0 = self.fb.ins().smax(cc_i, zero_i);
                            let cc = self.fb.ins().smin(cc0, max_comp);
                            let lc64 = self.fb.ins().uextend(types::I64, lc);
                            let cc64 = self.fb.ins().uextend(types::I64, cc);
                            let loc_off = self.fb.ins().ishl_imm_u(lc64, 10);
                            let comp_off = self.fb.ins().ishl_imm_u(cc64, 8);
                            let off = self.fb.ins().iadd(loc_off, comp_off);
                            let addr = self.fb.ins().iadd(base_addr, off);
                            let s = self.fb.ins().load(
                                scalar_ty,
                                MemFlagsData::new(),
                                addr,
                                (lane as i32) * 4,
                            );
                            acc = self.fb.ins().insertlane(acc, s, lane);
                        }
                        vs.push(acc);
                    }
                } else {
                    for (i, vty) in comp_tys.into_iter().enumerate() {
                        let c = (comp_offset + i).min(3);
                        let byte_off = ((location.min(8) * 4 + c) * 256) as i32;
                        let v = self
                            .fb
                            .ins()
                            .load(vty, MemFlagsData::new(), base_addr, byte_off);
                        vs.push(v);
                    }
                }
                if vs.len() == 1 {
                    SimdVal::Scalar(vs[0])
                } else {
                    SimdVal::Vector(vs)
                }
            }
            _ => {
                return Err(CompileError::Unsupported(
                    "OpLoad from unsupported pointer kind".into(),
                ));
            }
        };
        Ok(val)
    }

    pub(super) fn typed_mem_byte_extent(
        &self,
        ty_id: u32,
        matrix_stride: u32,
        row_major: bool,
    ) -> Option<u32> {
        let mut memo = HashMap::new();
        self.typed_mem_byte_extent_memo(ty_id, matrix_stride, row_major, 0, &mut memo)
    }

    fn typed_mem_byte_extent_memo(
        &self,
        ty_id: u32,
        matrix_stride: u32,
        row_major: bool,
        depth: u32,
        memo: &mut HashMap<(u32, u32, bool), Option<u32>>,
    ) -> Option<u32> {
        if depth > 64 {
            return None;
        }
        let key = (ty_id, matrix_stride, row_major);
        if let Some(&cached) = memo.get(&key) {
            return cached;
        }
        let res = match self.spv.types.get(&ty_id) {
            Some(SpirvType::Struct {
                member_tys,
                member_offsets,
                ..
            }) => {
                let mut max_end = 0u32;
                let mut ok = true;
                for (m, &mty) in member_tys.iter().enumerate() {
                    let moff = member_offsets.get(m).copied().unwrap_or(0);
                    let ms = self
                        .spv
                        .member_matrix_strides
                        .get(&(ty_id, m as u32))
                        .copied()
                        .unwrap_or(0);
                    let rm = self
                        .spv
                        .member_row_major
                        .get(&(ty_id, m as u32))
                        .copied()
                        .unwrap_or(false);
                    let Some(ext) = self.typed_mem_byte_extent_memo(mty, ms, rm, depth + 1, memo)
                    else {
                        ok = false;
                        break;
                    };
                    let Some(end) = moff.checked_add(ext) else {
                        ok = false;
                        break;
                    };
                    max_end = max_end.max(end);
                }
                if ok {
                    Some(max_end)
                } else {
                    None
                }
            }
            Some(SpirvType::Matrix { col_ty, col_count }) => {
                let (elem_ty, rows) = match self.spv.types.get(col_ty) {
                    Some(SpirvType::Vector { elem_ty, count }) => (*elem_ty, *count),
                    _ => (*col_ty, 1),
                };
                let (_, esz) = self.mem_elem_kind(elem_ty);
                let cols = *col_count;
                let stride = if matrix_stride != 0 {
                    Some(matrix_stride)
                } else if row_major {
                    cols.checked_mul(esz)
                } else {
                    rows.checked_mul(esz)
                };
                if cols == 0 || rows == 0 {
                    Some(0)
                } else if let Some(stride) = stride {
                    let last_off = if row_major {
                        (rows - 1).checked_mul(stride).and_then(|a| {
                            (cols - 1).checked_mul(esz).and_then(|b| a.checked_add(b))
                        })
                    } else {
                        (cols - 1).checked_mul(stride).and_then(|a| {
                            (rows - 1).checked_mul(esz).and_then(|b| a.checked_add(b))
                        })
                    };
                    last_off.and_then(|o| o.checked_add(esz))
                } else {
                    None
                }
            }
            Some(SpirvType::Array {
                elem_ty,
                len_const_id,
                stride,
            }) => {
                if let Some(len) = self.const_u32(*len_const_id) {
                    if len == 0 {
                        Some(0)
                    } else {
                        let actual_stride = if *stride != 0 {
                            *stride
                        } else {
                            self.spv.type_byte_size(*elem_ty)
                        };
                        self.typed_mem_byte_extent_memo(
                            *elem_ty,
                            matrix_stride,
                            row_major,
                            depth + 1,
                            memo,
                        )
                        .and_then(|elem_ext| {
                            (len - 1)
                                .checked_mul(actual_stride)
                                .and_then(|o| o.checked_add(elem_ext))
                        })
                    }
                } else {
                    None
                }
            }
            Some(SpirvType::RuntimeArray { .. }) => None,
            Some(SpirvType::Vector { elem_ty, count }) => {
                let (_, esz) = self.mem_elem_kind(*elem_ty);
                if *count == 0 {
                    Some(0)
                } else {
                    let step = if row_major && matrix_stride != 0 {
                        matrix_stride
                    } else {
                        esz
                    };
                    (*count - 1)
                        .checked_mul(step)
                        .and_then(|o| o.checked_add(esz))
                }
            }
            _ => {
                let (_, esz) = self.mem_elem_kind(ty_id);
                Some(esz)
            }
        };
        memo.insert(key, res);
        res
    }

    pub(super) fn emit_uniform_ro_load_elem(
        &mut self,
        base_ptr: Value,
        size_u64: Value,
        zero_page_ptr: Value,
        elem_off: u64,
        kind: MemElemKind,
        esz: u32,
        out: &mut Vec<Value>,
    ) {
        let end_u64 = elem_off + esz as u64;
        let ok =
            self.fb
                .ins()
                .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, size_u64, end_u64 as i64);
        let addr = if elem_off == 0 {
            base_ptr
        } else {
            self.fb.ins().iadd_imm_u(base_ptr, elem_off as i64)
        };
        let safe_ptr = self.fb.ins().select(ok, addr, zero_page_ptr);
        // Per-element select: a partially in-bounds aggregate keeps its valid
        // elements and zero-fills only the elements past the descriptor range
        // (robustBufferAccess2), instead of zeroing the whole load. Readonly +
        // can_move keeps LICM hoisting the uniform load out of the strip loop.
        let mf = MemFlagsData::new()
            .with_notrap()
            .with_readonly()
            .with_can_move();
        let s = self.emit_mem_load_at_with_flags(safe_ptr, kind, mf);
        match kind {
            MemElemKind::F16 | MemElemKind::F32 => {
                out.push(self.fb.ins().splat(types::F32X4, s));
            }
            MemElemKind::I64 => {
                out.extend_from_slice(&[s, s, s, s]);
            }
            _ => {
                out.push(self.fb.ins().splat(types::I32X4, s));
            }
        }
    }

    fn emit_uniform_ro_load_typed(
        &mut self,
        base_ptr: Value,
        size_u64: Value,
        zero_page_ptr: Value,
        byte_off: u64,
        ty_id: u32,
        matrix_stride: u32,
        row_major: bool,
        out: &mut Vec<Value>,
    ) {
        match self.spv.types.get(&ty_id).cloned() {
            Some(SpirvType::Struct {
                member_tys,
                member_offsets,
                ..
            }) => {
                for (m, &mty) in member_tys.iter().enumerate() {
                    let moff = member_offsets.get(m).copied().unwrap_or(0) as u64;
                    let ms = self
                        .spv
                        .member_matrix_strides
                        .get(&(ty_id, m as u32))
                        .copied()
                        .unwrap_or(0);
                    let rm = self
                        .spv
                        .member_row_major
                        .get(&(ty_id, m as u32))
                        .copied()
                        .unwrap_or(false);
                    self.emit_uniform_ro_load_typed(
                        base_ptr,
                        size_u64,
                        zero_page_ptr,
                        byte_off + moff,
                        mty,
                        ms,
                        rm,
                        out,
                    );
                }
            }
            Some(SpirvType::Matrix { col_ty, col_count }) => {
                let (elem_ty, rows) = match self.spv.types.get(&col_ty).cloned() {
                    Some(SpirvType::Vector { elem_ty, count }) => (elem_ty, count as usize),
                    _ => (col_ty, 1),
                };
                let (kind, esz) = self.mem_elem_kind(elem_ty);
                let cols = col_count as usize;
                let stride = if matrix_stride != 0 {
                    matrix_stride as usize
                } else if row_major {
                    cols * (esz as usize)
                } else {
                    rows * (esz as usize)
                };
                for c in 0..cols {
                    for r in 0..rows {
                        let elem_delta = if row_major {
                            r * stride + c * (esz as usize)
                        } else {
                            c * stride + r * (esz as usize)
                        };
                        self.emit_uniform_ro_load_elem(
                            base_ptr,
                            size_u64,
                            zero_page_ptr,
                            byte_off + elem_delta as u64,
                            kind,
                            esz,
                            out,
                        );
                    }
                }
            }
            Some(SpirvType::Array {
                elem_ty,
                len_const_id,
                stride,
            }) => {
                let len = self.const_u32(len_const_id).unwrap_or(1) as usize;
                let actual_stride = if stride != 0 {
                    stride as u64
                } else {
                    self.spv.type_byte_size(elem_ty) as u64
                };
                for i in 0..len {
                    self.emit_uniform_ro_load_typed(
                        base_ptr,
                        size_u64,
                        zero_page_ptr,
                        byte_off + (i as u64) * actual_stride,
                        elem_ty,
                        matrix_stride,
                        row_major,
                        out,
                    );
                }
            }
            Some(SpirvType::Vector { elem_ty, count }) => {
                let (kind, esz) = self.mem_elem_kind(elem_ty);
                let step = if row_major && matrix_stride != 0 {
                    matrix_stride as u64
                } else {
                    esz as u64
                };
                for i in 0..(count as u64) {
                    self.emit_uniform_ro_load_elem(
                        base_ptr,
                        size_u64,
                        zero_page_ptr,
                        byte_off + i * step,
                        kind,
                        esz,
                        out,
                    );
                }
            }
            _ => {
                let (kind, esz) = self.mem_elem_kind(ty_id);
                self.emit_uniform_ro_load_elem(
                    base_ptr,
                    size_u64,
                    zero_page_ptr,
                    byte_off,
                    kind,
                    esz,
                    out,
                );
            }
        }
    }

    pub(super) fn try_emit_uniform_ro_load(
        &mut self,
        base_ptr: Value,
        size_u64: Value,
        base_off: u32,
        res_ty: u32,
        matrix_stride: u32,
        row_major: bool,
    ) -> Option<SimdVal> {
        let extent = self.typed_mem_byte_extent(res_ty, matrix_stride, row_major)?;
        if extent == 0 {
            return None;
        }
        let end_u64 = (base_off as u64).checked_add(extent as u64)?;
        if end_u64 > i64::MAX as u64 {
            return None;
        }
        let zero_page_ptr = self
            .fb
            .ins()
            .iconst(self.ptr_ty, ZERO_UBO_PAGE.0.as_ptr() as usize as i64);
        let mut out = Vec::new();
        self.emit_uniform_ro_load_typed(
            base_ptr,
            size_u64,
            zero_page_ptr,
            base_off as u64,
            res_ty,
            matrix_stride,
            row_major,
            &mut out,
        );
        if out.len() == 1 {
            Some(SimdVal::Scalar(out[0]))
        } else {
            Some(SimdVal::Vector(out))
        }
    }

    /// Block-free scalar+splat load for compile-time-constant-offset StorageBuffer accesses.
    /// Like `try_emit_uniform_ro_load`, per-element bounds checks for exact
    /// `robustBufferAccess2`, but plain `MemFlagsData::new()` respecting SSBO writes/atomics/barriers.
    fn emit_uniform_ssbo_load_elem(
        &mut self,
        base_ptr: Value,
        size_u64: Value,
        zero_page_ptr: Value,
        elem_off: u64,
        kind: MemElemKind,
        esz: u32,
        out: &mut Vec<Value>,
    ) {
        let end_u64 = elem_off + esz as u64;
        let ok =
            self.fb
                .ins()
                .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, size_u64, end_u64 as i64);
        let addr = if elem_off == 0 {
            base_ptr
        } else {
            self.fb.ins().iadd_imm_u(base_ptr, elem_off as i64)
        };
        let safe_ptr = self.fb.ins().select(ok, addr, zero_page_ptr);
        let s = self.emit_mem_load_at(safe_ptr, kind);
        match kind {
            MemElemKind::F16 | MemElemKind::F32 => {
                out.push(self.fb.ins().splat(types::F32X4, s));
            }
            MemElemKind::I64 => {
                out.extend_from_slice(&[s, s, s, s]);
            }
            _ => {
                out.push(self.fb.ins().splat(types::I32X4, s));
            }
        }
    }

    fn emit_uniform_ssbo_load_typed(
        &mut self,
        base_ptr: Value,
        size_u64: Value,
        zero_page_ptr: Value,
        byte_off: u64,
        ty_id: u32,
        matrix_stride: u32,
        row_major: bool,
        out: &mut Vec<Value>,
    ) {
        match self.spv.types.get(&ty_id).cloned() {
            Some(SpirvType::Struct {
                member_tys,
                member_offsets,
                ..
            }) => {
                for (m, &mty) in member_tys.iter().enumerate() {
                    let moff = member_offsets.get(m).copied().unwrap_or(0) as u64;
                    let ms = self
                        .spv
                        .member_matrix_strides
                        .get(&(ty_id, m as u32))
                        .copied()
                        .unwrap_or(0);
                    let rm = self
                        .spv
                        .member_row_major
                        .get(&(ty_id, m as u32))
                        .copied()
                        .unwrap_or(false);
                    self.emit_uniform_ssbo_load_typed(
                        base_ptr,
                        size_u64,
                        zero_page_ptr,
                        byte_off + moff,
                        mty,
                        ms,
                        rm,
                        out,
                    );
                }
            }
            Some(SpirvType::Matrix { col_ty, col_count }) => {
                let (elem_ty, rows) = match self.spv.types.get(&col_ty).cloned() {
                    Some(SpirvType::Vector { elem_ty, count }) => (elem_ty, count as usize),
                    _ => (col_ty, 1),
                };
                let (kind, esz) = self.mem_elem_kind(elem_ty);
                let cols = col_count as usize;
                let stride = if matrix_stride != 0 {
                    matrix_stride as usize
                } else if row_major {
                    cols * (esz as usize)
                } else {
                    rows * (esz as usize)
                };
                for c in 0..cols {
                    for r in 0..rows {
                        let elem_delta = if row_major {
                            r * stride + c * (esz as usize)
                        } else {
                            c * stride + r * (esz as usize)
                        };
                        self.emit_uniform_ssbo_load_elem(
                            base_ptr,
                            size_u64,
                            zero_page_ptr,
                            byte_off + elem_delta as u64,
                            kind,
                            esz,
                            out,
                        );
                    }
                }
            }
            Some(SpirvType::Array {
                elem_ty,
                len_const_id,
                stride,
            }) => {
                let len = self.const_u32(len_const_id).unwrap_or(1) as usize;
                let actual_stride = if stride != 0 {
                    stride as u64
                } else {
                    self.spv.type_byte_size(elem_ty) as u64
                };
                for i in 0..len {
                    self.emit_uniform_ssbo_load_typed(
                        base_ptr,
                        size_u64,
                        zero_page_ptr,
                        byte_off + (i as u64) * actual_stride,
                        elem_ty,
                        matrix_stride,
                        row_major,
                        out,
                    );
                }
            }
            Some(SpirvType::Vector { elem_ty, count }) => {
                let (kind, esz) = self.mem_elem_kind(elem_ty);
                let step = if row_major && matrix_stride != 0 {
                    matrix_stride as u64
                } else {
                    esz as u64
                };
                for i in 0..(count as u64) {
                    self.emit_uniform_ssbo_load_elem(
                        base_ptr,
                        size_u64,
                        zero_page_ptr,
                        byte_off + i * step,
                        kind,
                        esz,
                        out,
                    );
                }
            }
            _ => {
                let (kind, esz) = self.mem_elem_kind(ty_id);
                self.emit_uniform_ssbo_load_elem(
                    base_ptr,
                    size_u64,
                    zero_page_ptr,
                    byte_off,
                    kind,
                    esz,
                    out,
                );
            }
        }
    }

    pub(super) fn try_emit_uniform_ssbo_load(
        &mut self,
        base_ptr: Value,
        size_u64: Value,
        base_off: u32,
        res_ty: u32,
        matrix_stride: u32,
        row_major: bool,
    ) -> Option<SimdVal> {
        let extent = self.typed_mem_byte_extent(res_ty, matrix_stride, row_major)?;
        if extent == 0 {
            return None;
        }
        let end_u64 = (base_off as u64).checked_add(extent as u64)?;
        if end_u64 > i64::MAX as u64 {
            return None;
        }
        let zero_page_ptr = self
            .fb
            .ins()
            .iconst(self.ptr_ty, ZERO_UBO_PAGE.0.as_ptr() as usize as i64);
        let mut out = Vec::new();
        self.emit_uniform_ssbo_load_typed(
            base_ptr,
            size_u64,
            zero_page_ptr,
            base_off as u64,
            res_ty,
            matrix_stride,
            row_major,
            &mut out,
        );
        if out.len() == 1 {
            Some(SimdVal::Scalar(out[0]))
        } else {
            Some(SimdVal::Vector(out))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_load_typed_mem(
        &mut self,
        base_ptr: Value,
        size_u64: Value,
        byte_offset: Value,
        elem_delta: u64,
        ty_id: u32,
        matrix_stride: u32,
        row_major: bool,
        out: &mut Vec<Value>,
    ) {
        match self.spv.types.get(&ty_id).cloned() {
            Some(SpirvType::Struct {
                member_tys,
                member_offsets,
                ..
            }) => {
                for (m, &mty) in member_tys.iter().enumerate() {
                    let moff = member_offsets.get(m).copied().unwrap_or(0) as u64;
                    let ms = self
                        .spv
                        .member_matrix_strides
                        .get(&(ty_id, m as u32))
                        .copied()
                        .unwrap_or(0);
                    let rm = self
                        .spv
                        .member_row_major
                        .get(&(ty_id, m as u32))
                        .copied()
                        .unwrap_or(false);
                    self.emit_load_typed_mem(
                        base_ptr,
                        size_u64,
                        byte_offset,
                        elem_delta.saturating_add(moff),
                        mty,
                        ms,
                        rm,
                        out,
                    );
                }
            }
            Some(SpirvType::Matrix { col_ty, col_count }) => {
                let (elem_ty, rows) = match self.spv.types.get(&col_ty).cloned() {
                    Some(SpirvType::Vector { elem_ty, count }) => (elem_ty, count as usize),
                    _ => (col_ty, 1),
                };
                let (kind, esz) = self.mem_elem_kind(elem_ty);
                let cols = col_count as usize;
                let stride = if matrix_stride != 0 {
                    matrix_stride as u64
                } else if row_major {
                    (cols as u64).saturating_mul(esz as u64)
                } else {
                    (rows as u64).saturating_mul(esz as u64)
                };
                for c in 0..cols {
                    for r in 0..rows {
                        let d = if row_major {
                            (r as u64)
                                .saturating_mul(stride)
                                .saturating_add((c as u64).saturating_mul(esz as u64))
                        } else {
                            (c as u64)
                                .saturating_mul(stride)
                                .saturating_add((r as u64).saturating_mul(esz as u64))
                        };
                        self.emit_masked_load_elem(
                            base_ptr,
                            size_u64,
                            byte_offset,
                            elem_delta.saturating_add(d),
                            kind,
                            esz,
                            out,
                        );
                    }
                }
            }
            Some(SpirvType::Array {
                elem_ty,
                len_const_id,
                stride,
            }) => {
                let len = self.const_u32(len_const_id).unwrap_or(1) as usize;
                let actual_stride = if stride != 0 {
                    stride as u64
                } else {
                    self.spv.type_byte_size(elem_ty) as u64
                };
                for i in 0..len {
                    let d = (i as u64).saturating_mul(actual_stride);
                    self.emit_load_typed_mem(
                        base_ptr,
                        size_u64,
                        byte_offset,
                        elem_delta.saturating_add(d),
                        elem_ty,
                        matrix_stride,
                        row_major,
                        out,
                    );
                }
            }
            Some(SpirvType::Vector { elem_ty, count }) => {
                let (kind, esz) = self.mem_elem_kind(elem_ty);
                let elem_step = if row_major && matrix_stride != 0 {
                    matrix_stride as u64
                } else {
                    esz as u64
                };
                if kind == MemElemKind::F16 && count == 2 && elem_step == 2 {
                    self.emit_masked_load_f16vec2(base_ptr, size_u64, byte_offset, elem_delta, out);
                    return;
                }
                for i in 0..(count as u64) {
                    let d = i.saturating_mul(elem_step);
                    self.emit_masked_load_elem(
                        base_ptr,
                        size_u64,
                        byte_offset,
                        elem_delta.saturating_add(d),
                        kind,
                        esz,
                        out,
                    );
                }
            }
            _ => {
                let (kind, esz) = self.mem_elem_kind(ty_id);
                self.emit_masked_load_elem(
                    base_ptr,
                    size_u64,
                    byte_offset,
                    elem_delta,
                    kind,
                    esz,
                    out,
                );
            }
        }
    }

    pub(super) fn emit_load_from_mem(
        &mut self,
        base_ptr: Value,
        size_u64: Value,
        byte_offset: Value,
        res_ty: u32,
        matrix_stride: u32,
        row_major: bool,
    ) -> SimdVal {
        let mut out = Vec::new();
        self.emit_load_typed_mem(
            base_ptr,
            size_u64,
            byte_offset,
            0,
            res_ty,
            matrix_stride,
            row_major,
            &mut out,
        );
        if out.len() == 1 {
            SimdVal::Scalar(out[0])
        } else {
            SimdVal::Vector(out)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_store_typed_mem(
        &mut self,
        base_ptr: Value,
        size_u64: Value,
        byte_offset: Value,
        elem_delta: u64,
        ty_id: u32,
        matrix_stride: u32,
        row_major: bool,
        comps: &[Value],
        cursor: &mut usize,
    ) -> Result<(), CompileError> {
        match self.spv.types.get(&ty_id).cloned() {
            Some(SpirvType::Struct {
                member_tys,
                member_offsets,
                ..
            }) => {
                for (m, &mty) in member_tys.iter().enumerate() {
                    let moff = member_offsets.get(m).copied().unwrap_or(0) as u64;
                    let ms = self
                        .spv
                        .member_matrix_strides
                        .get(&(ty_id, m as u32))
                        .copied()
                        .unwrap_or(0);
                    let rm = self
                        .spv
                        .member_row_major
                        .get(&(ty_id, m as u32))
                        .copied()
                        .unwrap_or(false);
                    self.emit_store_typed_mem(
                        base_ptr,
                        size_u64,
                        byte_offset,
                        elem_delta.saturating_add(moff),
                        mty,
                        ms,
                        rm,
                        comps,
                        cursor,
                    )?;
                }
            }
            Some(SpirvType::Matrix { col_ty, col_count }) => {
                let (elem_ty, rows) = match self.spv.types.get(&col_ty).cloned() {
                    Some(SpirvType::Vector { elem_ty, count }) => (elem_ty, count as usize),
                    _ => (col_ty, 1),
                };
                let (kind, esz) = self.mem_elem_kind(elem_ty);
                let step = if kind == MemElemKind::I64 { 4 } else { 1 };
                let cols = col_count as usize;
                let stride = if matrix_stride != 0 {
                    matrix_stride as u64
                } else if row_major {
                    (cols as u64).saturating_mul(esz as u64)
                } else {
                    (rows as u64).saturating_mul(esz as u64)
                };
                for c in 0..cols {
                    for r in 0..rows {
                        let d = if row_major {
                            (r as u64)
                                .saturating_mul(stride)
                                .saturating_add((c as u64).saturating_mul(esz as u64))
                        } else {
                            (c as u64)
                                .saturating_mul(stride)
                                .saturating_add((r as u64).saturating_mul(esz as u64))
                        };
                        if cursor.saturating_add(step) > comps.len() {
                            return Ok(());
                        }
                        self.emit_masked_store_elem(
                            base_ptr,
                            size_u64,
                            byte_offset,
                            elem_delta.saturating_add(d),
                            kind,
                            esz,
                            &comps[*cursor..*cursor + step],
                        )?;
                        *cursor += step;
                    }
                }
            }
            Some(SpirvType::Array {
                elem_ty,
                len_const_id,
                stride,
            }) => {
                let len = self.const_u32(len_const_id).unwrap_or(1) as usize;
                let actual_stride = if stride != 0 {
                    stride as u64
                } else {
                    self.spv.type_byte_size(elem_ty) as u64
                };
                for i in 0..len {
                    let d = (i as u64).saturating_mul(actual_stride);
                    self.emit_store_typed_mem(
                        base_ptr,
                        size_u64,
                        byte_offset,
                        elem_delta.saturating_add(d),
                        elem_ty,
                        matrix_stride,
                        row_major,
                        comps,
                        cursor,
                    )?;
                }
            }
            Some(SpirvType::Vector { elem_ty, count }) => {
                let (kind, esz) = self.mem_elem_kind(elem_ty);
                let step = if kind == MemElemKind::I64 { 4 } else { 1 };
                let elem_step = if row_major && matrix_stride != 0 {
                    matrix_stride as u64
                } else {
                    esz as u64
                };
                for i in 0..(count as u64) {
                    let d = i.saturating_mul(elem_step);
                    if cursor.saturating_add(step) > comps.len() {
                        return Ok(());
                    }
                    self.emit_masked_store_elem(
                        base_ptr,
                        size_u64,
                        byte_offset,
                        elem_delta.saturating_add(d),
                        kind,
                        esz,
                        &comps[*cursor..*cursor + step],
                    )?;
                    *cursor += step;
                }
            }
            _ => {
                let (kind, esz) = self.mem_elem_kind(ty_id);
                let step = if kind == MemElemKind::I64 { 4 } else { 1 };
                if cursor.saturating_add(step) > comps.len() {
                    return Ok(());
                }
                self.emit_masked_store_elem(
                    base_ptr,
                    size_u64,
                    byte_offset,
                    elem_delta,
                    kind,
                    esz,
                    &comps[*cursor..*cursor + step],
                )?;
                *cursor += step;
            }
        }
        Ok(())
    }

    pub(super) fn emit_load_typed_raw(
        &mut self,
        addrs: [Value; 4],
        bounds: Option<([Value; 4], [Value; 4])>,
        base_delta: u32,
        ty_id: u32,
        matrix_stride: u32,
        row_major: bool,
        out: &mut Vec<Value>,
    ) {
        match self.spv.types.get(&ty_id).cloned() {
            Some(SpirvType::Struct {
                member_tys,
                member_offsets,
                ..
            }) => {
                for (m, &mty) in member_tys.iter().enumerate() {
                    let moff = member_offsets.get(m).copied().unwrap_or(0);
                    let ms = self
                        .spv
                        .member_matrix_strides
                        .get(&(ty_id, m as u32))
                        .copied()
                        .unwrap_or(0);
                    let rm = self
                        .spv
                        .member_row_major
                        .get(&(ty_id, m as u32))
                        .copied()
                        .unwrap_or(false);
                    if let Some(d) = base_delta.checked_add(moff) {
                        self.emit_load_typed_raw(addrs, bounds, d, mty, ms, rm, out);
                    } else {
                        for t in self.type_component_types(mty) {
                            if t == types::I64 {
                                out.push(self.fb.ins().iconst(types::I64, 0));
                            } else {
                                out.push(self.zero_vec(t));
                            }
                        }
                    }
                }
            }
            Some(SpirvType::Matrix { col_ty, col_count }) => {
                let (elem_ty, rows) = match self.spv.types.get(&col_ty).cloned() {
                    Some(SpirvType::Vector { elem_ty, count }) => (elem_ty, count as usize),
                    _ => (col_ty, 1),
                };
                let (kind, esz) = self.mem_elem_kind(elem_ty);
                let cols = col_count as usize;
                let stride = if matrix_stride != 0 {
                    matrix_stride as usize
                } else if row_major {
                    cols * (esz as usize)
                } else {
                    rows * (esz as usize)
                };
                for c in 0..cols {
                    for r in 0..rows {
                        let elem_delta = if row_major {
                            (r as u64)
                                .saturating_mul(stride as u64)
                                .saturating_add((c as u64).saturating_mul(esz as u64))
                        } else {
                            (c as u64)
                                .saturating_mul(stride as u64)
                                .saturating_add((r as u64).saturating_mul(esz as u64))
                        };
                        let delta = u32::try_from(elem_delta)
                            .ok()
                            .and_then(|d| base_delta.checked_add(d));
                        if let Some(d) = delta {
                            self.emit_raw_load_elem(addrs, bounds, d, kind, out);
                        } else {
                            self.push_zero_mem_elem(kind, out);
                        }
                    }
                }
            }
            Some(SpirvType::Array {
                elem_ty,
                len_const_id,
                stride,
            }) => {
                let len = self.const_u32(len_const_id).unwrap_or(1) as usize;
                let actual_stride = if stride != 0 {
                    stride
                } else {
                    self.spv.type_byte_size(elem_ty)
                };
                for i in 0..len {
                    let next_delta = (i as u32)
                        .checked_mul(actual_stride)
                        .and_then(|d| base_delta.checked_add(d));
                    if let Some(d) = next_delta {
                        self.emit_load_typed_raw(
                            addrs,
                            bounds,
                            d,
                            elem_ty,
                            matrix_stride,
                            row_major,
                            out,
                        );
                    } else {
                        for t in self.type_component_types(elem_ty) {
                            if t == types::I64 {
                                out.push(self.fb.ins().iconst(types::I64, 0));
                            } else {
                                out.push(self.zero_vec(t));
                            }
                        }
                    }
                }
            }
            Some(SpirvType::Vector { elem_ty, count }) => {
                let (kind, esz) = self.mem_elem_kind(elem_ty);
                let step = if row_major && matrix_stride != 0 {
                    matrix_stride
                } else {
                    esz
                };
                for i in 0..count {
                    if let Some(d) = i.checked_mul(step).and_then(|o| base_delta.checked_add(o)) {
                        self.emit_raw_load_elem(addrs, bounds, d, kind, out);
                    } else {
                        self.push_zero_mem_elem(kind, out);
                    }
                }
            }
            _ => {
                let (kind, _) = self.mem_elem_kind(ty_id);
                self.emit_raw_load_elem(addrs, bounds, base_delta, kind, out);
            }
        }
    }

    fn push_zero_mem_elem(&mut self, kind: MemElemKind, out: &mut Vec<Value>) {
        match kind {
            MemElemKind::F16 | MemElemKind::F32 => out.push(self.zero_vec(types::F32X4)),
            MemElemKind::I64 => {
                let z = self.fb.ins().iconst(types::I64, 0);
                out.extend_from_slice(&[z; 4]);
            }
            _ => out.push(self.zero_vec(types::I32X4)),
        }
    }

    pub(super) fn emit_store_typed_raw(
        &mut self,
        addrs: [Value; 4],
        bounds: Option<([Value; 4], [Value; 4])>,
        base_delta: u32,
        ty_id: u32,
        matrix_stride: u32,
        row_major: bool,
        comps: &[Value],
        cursor: &mut usize,
    ) -> Result<(), CompileError> {
        match self.spv.types.get(&ty_id).cloned() {
            Some(SpirvType::Struct {
                member_tys,
                member_offsets,
                ..
            }) => {
                for (m, &mty) in member_tys.iter().enumerate() {
                    let moff = member_offsets.get(m).copied().unwrap_or(0);
                    let ms = self
                        .spv
                        .member_matrix_strides
                        .get(&(ty_id, m as u32))
                        .copied()
                        .unwrap_or(0);
                    let rm = self
                        .spv
                        .member_row_major
                        .get(&(ty_id, m as u32))
                        .copied()
                        .unwrap_or(false);
                    if let Some(d) = base_delta.checked_add(moff) {
                        self.emit_store_typed_raw(addrs, bounds, d, mty, ms, rm, comps, cursor)?;
                    } else {
                        *cursor = cursor.saturating_add(self.type_component_types(mty).len());
                    }
                }
            }
            Some(SpirvType::Matrix { col_ty, col_count }) => {
                let (elem_ty, rows) = match self.spv.types.get(&col_ty).cloned() {
                    Some(SpirvType::Vector { elem_ty, count }) => (elem_ty, count as usize),
                    _ => (col_ty, 1),
                };
                let (kind, esz) = self.mem_elem_kind(elem_ty);
                let step = if kind == MemElemKind::I64 { 4 } else { 1 };
                let cols = col_count as usize;
                let stride = if matrix_stride != 0 {
                    matrix_stride as usize
                } else if row_major {
                    cols * (esz as usize)
                } else {
                    rows * (esz as usize)
                };
                for c in 0..cols {
                    for r in 0..rows {
                        if cursor.saturating_add(step) > comps.len() {
                            return Ok(());
                        }
                        let elem_delta = if row_major {
                            (r as u64)
                                .saturating_mul(stride as u64)
                                .saturating_add((c as u64).saturating_mul(esz as u64))
                        } else {
                            (c as u64)
                                .saturating_mul(stride as u64)
                                .saturating_add((r as u64).saturating_mul(esz as u64))
                        };
                        if let Some(d) = u32::try_from(elem_delta)
                            .ok()
                            .and_then(|o| base_delta.checked_add(o))
                        {
                            self.emit_raw_store_elem(
                                addrs,
                                bounds,
                                d,
                                kind,
                                &comps[*cursor..*cursor + step],
                            )?;
                        }
                        *cursor += step;
                    }
                }
            }
            Some(SpirvType::Array {
                elem_ty,
                len_const_id,
                stride,
            }) => {
                let len = self.const_u32(len_const_id).unwrap_or(1) as usize;
                let actual_stride = if stride != 0 {
                    stride
                } else {
                    self.spv.type_byte_size(elem_ty)
                };
                for i in 0..len {
                    if let Some(d) = (i as u32)
                        .checked_mul(actual_stride)
                        .and_then(|o| base_delta.checked_add(o))
                    {
                        self.emit_store_typed_raw(
                            addrs,
                            bounds,
                            d,
                            elem_ty,
                            matrix_stride,
                            row_major,
                            comps,
                            cursor,
                        )?;
                    } else {
                        *cursor = cursor.saturating_add(self.type_component_types(elem_ty).len());
                    }
                }
            }
            Some(SpirvType::Vector { elem_ty, count }) => {
                let (kind, esz) = self.mem_elem_kind(elem_ty);
                let step = if kind == MemElemKind::I64 { 4 } else { 1 };
                let elem_step = if row_major && matrix_stride != 0 {
                    matrix_stride
                } else {
                    esz
                };
                for i in 0..count {
                    if cursor.saturating_add(step) > comps.len() {
                        return Ok(());
                    }
                    if let Some(d) = i
                        .checked_mul(elem_step)
                        .and_then(|o| base_delta.checked_add(o))
                    {
                        self.emit_raw_store_elem(
                            addrs,
                            bounds,
                            d,
                            kind,
                            &comps[*cursor..*cursor + step],
                        )?;
                    }
                    *cursor += step;
                }
            }
            _ => {
                let (kind, _) = self.mem_elem_kind(ty_id);
                let step = if kind == MemElemKind::I64 { 4 } else { 1 };
                if cursor.saturating_add(step) > comps.len() {
                    return Ok(());
                }
                self.emit_raw_store_elem(
                    addrs,
                    bounds,
                    base_delta,
                    kind,
                    &comps[*cursor..*cursor + step],
                )?;
                *cursor += step;
            }
        }
        Ok(())
    }

    pub(super) fn emit_store(&mut self, inst: &SpirvInst) -> Result<(), CompileError> {
        let ptr_id = inst.operands[0];
        let val_id = inst.operands[1];
        let ptr = self.resolve_ptr(ptr_id)?;
        if let Some(sc) = self.ptr_storage_class(val_id) {
            if sc != StorageClass::PhysicalStorageBuffer {
                // SPV_KHR_variable_pointers: logical pointers may only be stored into
                // matching-storage-class `Function`/`Private` variables (or aggregate elements
                // thereof), preserving bounds, never into memory buffers or integer variables.
                if let PtrVal::Local {
                    storage: LocalStorage::Vars(vars),
                    comp_offset,
                    dyn_comp_offset,
                    dyn_oob,
                    dyn_stride,
                    dyn_max_offset,
                    pointee_ty,
                    ptr_bounds: Some((b_vars, e_vars)),
                } = ptr
                {
                    self.verify_ptr_storage_class(pointee_ty, val_id, "OpStore")?;
                    if comp_offset + 4 <= vars.len()
                        && b_vars.len() == vars.len()
                        && e_vars.len() == vars.len()
                    {
                        let vp = self.resolve_ptr(val_id)?;
                        if self.ptr_is_readonly(&vp) {
                            return Err(CompileError::Unsupported(format!(
                                "OpStore cannot store read-only pointer %{val_id} into mutable pointer local"
                            )));
                        }
                        let (addrs, bounds_opt) = self.emit_ptr_to_raw_addrs_and_bounds(&vp)?;
                        let (in_b, in_e) = bounds_opt.ok_or_else(|| {
                            CompileError::Unsupported(format!(
                                "OpStore requires bounded provenance for logical pointer %{val_id}"
                            ))
                        })?;
                        let store_quad = |s: &mut Self, vs: &[Variable], new_vals: &[Value; 4]| {
                            if let Some(dyn_var) = dyn_comp_offset {
                                let mut mask = s.fb.use_var(s.exec_mask_var);
                                if let Some(oob_var) = dyn_oob {
                                    let oob_m = s.fb.use_var(oob_var);
                                    let in_b = s.fb.ins().bnot(oob_m);
                                    mask = s.fb.ins().band(mask, in_b);
                                }
                                let dyn_v = s.fb.use_var(dyn_var);
                                let step = if dyn_stride > 0 { dyn_stride } else { 4 };
                                let avail_max = vs.len().saturating_sub(comp_offset + 4);
                                let max_k = if dyn_stride > 0 {
                                    dyn_max_offset.min(avail_max)
                                } else {
                                    avail_max
                                };
                                let mut k = 0usize;
                                while k <= max_k && comp_offset + k + 4 <= vs.len() {
                                    let kv = s.splat_i32(k as i32);
                                    let eq = s.fb.ins().icmp(IntCC::Equal, dyn_v, kv);
                                    let eff = s.fb.ins().band(mask, eq);
                                    let old: Vec<Value> = vs[comp_offset + k..comp_offset + k + 4]
                                        .iter()
                                        .map(|&v| s.fb.use_var(v))
                                        .collect();
                                    let m = s.masked_select_slice(eff, new_vals, &old);
                                    for i in 0..4 {
                                        s.fb.def_var(vs[comp_offset + k + i], m[i]);
                                    }
                                    k += step;
                                }
                            } else if s.is_uncond_local_lane() && dyn_oob.is_none() {
                                for i in 0..4 {
                                    s.fb.def_var(vs[comp_offset + i], new_vals[i]);
                                }
                            } else {
                                let mut mask = s.fb.use_var(s.exec_mask_var);
                                if let Some(oob_var) = dyn_oob {
                                    let oob_m = s.fb.use_var(oob_var);
                                    let in_b = s.fb.ins().bnot(oob_m);
                                    mask = s.fb.ins().band(mask, in_b);
                                }
                                let old: Vec<Value> = vs[comp_offset..comp_offset + 4]
                                    .iter()
                                    .map(|&v| s.fb.use_var(v))
                                    .collect();
                                let m = s.masked_select_slice(mask, new_vals, &old);
                                for i in 0..4 {
                                    s.fb.def_var(vs[comp_offset + i], m[i]);
                                }
                            }
                        };
                        store_quad(self, &vars, &addrs);
                        store_quad(self, &b_vars, &in_b);
                        store_quad(self, &e_vars, &in_e);
                        if inst.operands.get(2).is_some_and(|&m| (m & 0x08) != 0) {
                            self.fb.ins().fence();
                        }
                        return Ok(());
                    }
                }
                return Err(CompileError::Unsupported(format!(
                    "OpStore cannot store non-PhysicalStorageBuffer pointer %{val_id} ({sc:?}) into non-pointer-local storage"
                )));
            }
        }
        let val = self.eval_val(val_id)?;
        let comps = val.as_components();
        self.emit_store_to_ptr(ptr, &comps)?;
        // Vulkan Memory Model: `MakePointerAvailable` (0x08) requires a memory fence after storing.
        if inst.operands.get(2).is_some_and(|&m| (m & 0x08) != 0) {
            self.fb.ins().fence();
        }
        Ok(())
    }

    /// `OpCopyMemorySized`: a byte copy whose length is a value operand that may differ per lane.
    pub(super) fn emit_copy_memory_sized(&mut self, inst: &SpirvInst) -> Result<(), CompileError> {
        let fail = |why: &str| CompileError::Unsupported(format!("OpCopyMemorySized: {why}"));
        let &[dst_id, src_id, size_id, ref memory_operands @ ..] = inst.operands.as_slice() else {
            return Err(fail("missing operands"));
        };
        let size_width = match self
            .value_type_id(size_id)
            .and_then(|t| self.spv.types.get(&t))
        {
            Some(&SpirvType::Int { width, .. }) => width,
            _ => return Err(fail("Size must be an integer scalar")),
        };
        let dst_ptr = self.resolve_ptr(dst_id)?;
        let src_ptr = self.resolve_ptr(src_id)?;
        if self.ptr_is_readonly(&dst_ptr) {
            return Err(fail("target storage class is read-only"));
        }
        // Outside compute there is no workgroup memory behind the pointer. Ask the pointer's type,
        // not only its `PtrVal`: `OpSelect` and calls turn a Workgroup pointer into a `RawAddr`.
        if self.stage != CompileStage::Compute
            && [dst_id, src_id]
                .iter()
                .any(|&id| self.ptr_storage_class(id) == Some(StorageClass::Workgroup))
        {
            return Err(fail("Workgroup memory exists only in compute shaders"));
        }
        let size = self.eval_val(size_id)?.as_components();
        // `OpCopyObject` can give an id a type its value does not have.
        let (size_len, size_ty) = if size_width == 64 {
            (4, types::I64)
        } else {
            (1, types::I32X4)
        };
        if size.len() != size_len
            || size
                .iter()
                .any(|&v| self.fb.func.dfg.value_type(v) != size_ty)
        {
            return Err(fail("Size value does not match its declared type"));
        }
        let mut range = |ptr: &PtrVal| {
            if !matches!(
                ptr,
                PtrVal::Buffer {
                    is_desc_array: false,
                    ..
                } | PtrVal::PushConstant { .. }
                    | PtrVal::Workgroup { .. }
                    | PtrVal::RawAddr {
                        is_image: false,
                        ..
                    }
            ) {
                return Err(fail(
                    "pointer storage class has no byte-addressable backing",
                ));
            }
            let (addr, bounds) = self.emit_ptr_to_raw_addrs_and_bounds(ptr)?;
            let (lo, hi) = bounds.unwrap_or_else(|| {
                let lo = self.fb.ins().iconst(types::I64, 0);
                let hi = self.fb.ins().iconst(types::I64, -1);
                ([lo; 4], [hi; 4])
            });
            Ok((addr, lo, hi))
        };
        let (dst, dst_lo, dst_hi) = range(&dst_ptr)?;
        let (src, src_lo, src_hi) = range(&src_ptr)?;

        let exec = self.fb.use_var(self.exec_mask_var);
        let mask = if let Some(flv) = self.fs_live_mask_var {
            let live = self.fb.use_var(flv);
            self.fb.ins().band(exec, live)
        } else {
            exec
        };
        // Same conservative ordering as `OpCopyMemory` when any memory operand is present.
        if !memory_operands.is_empty() {
            self.fb.ins().fence();
        }
        let zero = self.fb.ins().iconst(types::I64, 0);
        for lane in 0..4 {
            // A run-time Size is unsigned whatever the signedness of its type. Narrow integers
            // live sign- or zero-extended in 32-bit lanes, so keep only their own bits.
            let len = if size_width == 64 {
                size[lane]
            } else {
                let narrow = self.fb.ins().extractlane(size[0], lane as u8);
                let wide = self.fb.ins().uextend(types::I64, narrow);
                if size_width < 32 {
                    self.fb.ins().band_imm_u(wide, (1i64 << size_width) - 1)
                } else {
                    wide
                }
            };
            let lane_mask = self.fb.ins().extractlane(mask, lane as u8);
            let active = self.fb.ins().icmp_imm_u(IntCC::NotEqual, lane_mask, 0);
            let len = self.fb.ins().select(active, len, zero);
            // Under `hardened` a copy may spend only what is left of the loop fuel, and pays for
            // the bytes it touched, so it cannot outlast a loop doing the same work.
            #[cfg(feature = "hardened")]
            let budget = {
                let fuel = self.fb.use_var(self.loop_fuel_var);
                let none = self.fb.ins().iconst(types::I32, 0);
                let fuel = self.fb.ins().smax(fuel, none);
                let fuel = self.fb.ins().uextend(types::I64, fuel);
                self.fb
                    .ins()
                    .imul_imm_u(fuel, crate::runtime::COPY_BYTES_PER_FUEL as i64)
            };
            #[cfg(not(feature = "hardened"))]
            let budget = self.fb.ins().iconst(types::I64, -1);
            let _call = self.fb.ins().call(
                self.math.copy_memory_sized,
                &[
                    dst[lane],
                    dst_lo[lane],
                    dst_hi[lane],
                    src[lane],
                    src_lo[lane],
                    src_hi[lane],
                    len,
                    budget,
                ],
            );
            #[cfg(feature = "hardened")]
            {
                let touched = self.fb.inst_results(_call)[0];
                let round_up = crate::runtime::COPY_BYTES_PER_FUEL as i64 - 1;
                let touched = self.fb.ins().iadd_imm_u(touched, round_up);
                let cost = self
                    .fb
                    .ins()
                    .udiv_imm_u(touched, crate::runtime::COPY_BYTES_PER_FUEL as i64);
                let cost = self.fb.ins().ireduce(types::I32, cost);
                let fuel = self.fb.use_var(self.loop_fuel_var);
                let left = self.fb.ins().isub(fuel, cost);
                self.fb.def_var(self.loop_fuel_var, left);
            }
        }
        if !memory_operands.is_empty() {
            self.fb.ins().fence();
        }
        Ok(())
    }

    pub(super) fn emit_store_to_ptr(
        &mut self,
        ptr: PtrVal,
        comps: &[Value],
    ) -> Result<(), CompileError> {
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
                // Reject raw/aggregate stores into non-BDA logical pointer locals
                // and verify stored component types match pointee_ty when ptr_bounds is present.
                if self.type_contains_non_bda_ptr(pointee_ty)
                    || (ptr_bounds.is_some() && pointee_ty == 0)
                {
                    return Err(CompileError::Unsupported(format!(
                        "OpStore cannot write raw value into non-PhysicalStorageBuffer pointer local %{pointee_ty}"
                    )));
                }
                if ptr_bounds.is_some() {
                    let expected = self.type_component_types(pointee_ty);
                    let comps_match = comps.len() == expected.len()
                        && comps
                            .iter()
                            .zip(expected.iter())
                            .all(|(&cv, &et)| self.fb.func.dfg.value_type(cv) == et);
                    if !comps_match {
                        return Err(CompileError::Unsupported(format!(
                            "OpStore component type mismatch on pointer-bearing local %{pointee_ty}"
                        )));
                    }
                }
                if comps.is_empty() {
                    return Ok(());
                }
                let mut mask = self.fb.use_var(self.exec_mask_var);
                if let Some(oob_var) = dyn_oob {
                    let oob_m = self.fb.use_var(oob_var);
                    let in_b = self.fb.ins().bnot(oob_m);
                    mask = self.fb.ins().band(mask, in_b);
                }
                match storage {
                    LocalStorage::Vars(vars) => {
                        if let Some(dyn_var) = dyn_comp_offset {
                            let dyn_v = self.fb.use_var(dyn_var);
                            let len = comps.len().max(1);
                            let step = if dyn_stride > 0 { dyn_stride } else { len };
                            let avail_max = vars.len().saturating_sub(comp_offset + len);
                            let max_k = if dyn_stride > 0 {
                                dyn_max_offset.min(avail_max)
                            } else {
                                avail_max
                            };
                            let mut k = 0usize;
                            while k <= max_k && comp_offset + k + len <= vars.len() {
                                let old_vals: Vec<Value> = vars
                                    [comp_offset + k..comp_offset + k + len]
                                    .iter()
                                    .map(|&v| self.fb.use_var(v))
                                    .collect();
                                let types_match =
                                    old_vals.iter().zip(comps.iter()).all(|(&ov, &cv)| {
                                        self.fb.func.dfg.value_type(ov)
                                            == self.fb.func.dfg.value_type(cv)
                                    });
                                if types_match {
                                    let k_v = self.splat_i32(k as i32);
                                    let eq = self.fb.ins().icmp(IntCC::Equal, dyn_v, k_v);
                                    let lane_m = self.fb.ins().band(mask, eq);
                                    let blended =
                                        self.masked_select_slice(lane_m, comps, &old_vals);
                                    for (i, &bv) in blended.iter().enumerate() {
                                        self.fb.def_var(vars[comp_offset + k + i], bv);
                                    }
                                }
                                k += step;
                            }
                        } else {
                            let avail = vars.len().saturating_sub(comp_offset).min(comps.len());
                            if self.is_uncond_local_lane() && dyn_oob.is_none() {
                                // Fast unconditional path: validate against declared variable type
                                // without calling `fb.use_var` (which would walk every enclosing merge
                                // block in `SSABuilder` and materialize O(V*B) dead alias Values!).
                                for (ci, &cv) in comps[..avail].iter().enumerate() {
                                    let var = vars[comp_offset + ci];
                                    let ct = self.fb.func.dfg.value_type(cv);
                                    if let Some(&ot) = self.var_types.get(&var.as_u32()) {
                                        if ct != ot {
                                            return Err(CompileError::Unsupported(format!(
                                                "local OpStore type mismatch at component {ci} (off={comp_offset}): var={ot} vs val={ct}"
                                            )));
                                        }
                                    }
                                    self.fb.def_var(var, cv);
                                }
                            } else {
                                let old_vals: Vec<Value> = vars[comp_offset..comp_offset + avail]
                                    .iter()
                                    .map(|&v| self.fb.use_var(v))
                                    .collect();
                                for (ci, (&cv, &ov)) in
                                    comps[..avail].iter().zip(old_vals.iter()).enumerate()
                                {
                                    let ct = self.fb.func.dfg.value_type(cv);
                                    let ot = self.fb.func.dfg.value_type(ov);
                                    if ct != ot {
                                        return Err(CompileError::Unsupported(format!(
                                            "local OpStore type mismatch at component {ci} (off={comp_offset}): var={ot} vs val={ct}"
                                        )));
                                    }
                                }
                                let blended =
                                    self.masked_select_slice(mask, &comps[..avail], &old_vals);
                                for (i, &bv) in blended.iter().enumerate() {
                                    self.fb.def_var(vars[comp_offset + i], bv);
                                }
                            }
                        }
                    }
                    LocalStorage::Slot {
                        slot,
                        comp_tys: slot_comp_tys,
                    } => {
                        let total_comps = slot_comp_tys.len();
                        if let Some(dyn_var) = dyn_comp_offset {
                            let len = comps.len();
                            if comp_offset.saturating_add(len) > total_comps {
                                return Ok(());
                            }
                            let step = if dyn_stride > 0 { dyn_stride } else { len };
                            let avail_max = total_comps - (comp_offset + len);
                            let max_k = if dyn_stride > 0 {
                                dyn_max_offset.min(avail_max)
                            } else {
                                avail_max
                            };
                            let val_tys: Vec<types::Type> = comps
                                .iter()
                                .map(|&cv| self.fb.func.dfg.value_type(cv))
                                .collect();
                            let mut all_aligned_match = val_tys
                                .iter()
                                .all(|&t| t == types::F32X4 || t == types::I32X4);
                            if all_aligned_match {
                                let mut k = 0usize;
                                while k <= max_k && comp_offset + k + len <= total_comps {
                                    if slot_comp_tys[comp_offset + k..comp_offset + k + len]
                                        != val_tys[..]
                                    {
                                        all_aligned_match = false;
                                        break;
                                    }
                                    k += step;
                                }
                            }
                            let dyn_v = self.fb.use_var(dyn_var);
                            if all_aligned_match {
                                // O(1) branchless thread-private per-lane read-modify-write.
                                // Each lane `L` touches strictly byte offset `... + L * 4`, so
                                // lanes never interfere even when dynamic indices collide.
                                let base_ptr = self.fb.ins().stack_addr(self.ptr_ty, slot, 0);
                                let zero_i32 = self.fb.ins().iconst(types::I32, 0);
                                let mut lane_ptrs = [base_ptr; 4];
                                let mut lane_do_write = [zero_i32; 4];
                                for lane in 0..4usize {
                                    let idx_l = self.fb.ins().extractlane(dyn_v, lane as u8);
                                    let in_r = self.fb.ins().icmp_imm_u(
                                        IntCC::UnsignedLessThanOrEqual,
                                        idx_l,
                                        max_k as i64,
                                    );
                                    let m_l = self.fb.ins().extractlane(mask, lane as u8);
                                    let active_l =
                                        self.fb.ins().icmp_imm_u(IntCC::NotEqual, m_l, 0);
                                    lane_do_write[lane] = self.fb.ins().band(active_l, in_r);
                                    let safe_idx = self.fb.ins().select(in_r, idx_l, zero_i32);
                                    let safe_p = if self.ptr_ty == types::I64 {
                                        self.fb.ins().uextend(types::I64, safe_idx)
                                    } else {
                                        safe_idx
                                    };
                                    let off_l = self.fb.ins().ishl_imm_u(safe_p, 4);
                                    lane_ptrs[lane] = self.fb.ins().iadd(base_ptr, off_l);
                                }
                                let mf = MemFlagsData::trusted();
                                for (ci, (&cv, &cty)) in
                                    comps.iter().zip(val_tys.iter()).enumerate()
                                {
                                    let s_ty = if cty == types::F32X4 {
                                        types::F32
                                    } else {
                                        types::I32
                                    };
                                    for lane in 0..4usize {
                                        let disp = ((comp_offset + ci) * 16 + lane * 4) as i32;
                                        let old_s =
                                            self.fb.ins().load(s_ty, mf, lane_ptrs[lane], disp);
                                        let new_s = self.fb.ins().extractlane(cv, lane as u8);
                                        let out_s =
                                            self.fb.ins().select(lane_do_write[lane], new_s, old_s);
                                        self.fb.ins().store(mf, out_s, lane_ptrs[lane], disp);
                                    }
                                }
                            } else {
                                let mut k = 0usize;
                                while k <= max_k && comp_offset + k + len <= total_comps {
                                    if slot_comp_tys[comp_offset + k..comp_offset + k + len]
                                        == val_tys[..]
                                    {
                                        let old_vals: Vec<Value> = val_tys
                                            .iter()
                                            .enumerate()
                                            .map(|(i, &vt)| {
                                                self.slot_load(
                                                    vt,
                                                    slot,
                                                    ((comp_offset + k + i) * 16) as i32,
                                                )
                                            })
                                            .collect();
                                        let k_v = self.splat_i32(k as i32);
                                        let eq = self.fb.ins().icmp(IntCC::Equal, dyn_v, k_v);
                                        let lane_m = self.fb.ins().band(mask, eq);
                                        let blended =
                                            self.masked_select_slice(lane_m, comps, &old_vals);
                                        for (i, &bv) in blended.iter().enumerate() {
                                            self.slot_store(
                                                bv,
                                                slot,
                                                ((comp_offset + k + i) * 16) as i32,
                                            );
                                        }
                                    }
                                    k += step;
                                }
                            }
                        } else {
                            let avail = total_comps.saturating_sub(comp_offset).min(comps.len());
                            for (ci, &cv) in comps[..avail].iter().enumerate() {
                                let ct = self.fb.func.dfg.value_type(cv);
                                let ot = slot_comp_tys[comp_offset + ci];
                                if ct != ot {
                                    return Err(CompileError::Unsupported(format!(
                                        "local OpStore type mismatch at component {ci} (off={comp_offset}): slot={ot} vs val={ct}"
                                    )));
                                }
                            }
                            if self.is_uncond_local_lane() && dyn_oob.is_none() {
                                for (ci, &cv) in comps[..avail].iter().enumerate() {
                                    self.slot_store(cv, slot, ((comp_offset + ci) * 16) as i32);
                                }
                            } else {
                                for (ci, &cv) in comps[..avail].iter().enumerate() {
                                    let off = ((comp_offset + ci) * 16) as i32;
                                    let old =
                                        self.slot_load(slot_comp_tys[comp_offset + ci], slot, off);
                                    let blended = self.masked_select(mask, cv, old);
                                    self.slot_store(blended, slot, off);
                                }
                            }
                        }
                    }
                }
            }
            PtrVal::StageBlock {
                struct_ty,
                base_slot,
                is_output,
                flat,
                no_perspective,
                centroid,
            } => {
                if !is_output {
                    return Err(CompileError::Unsupported(
                        "cannot store to non-Output interface block".into(),
                    ));
                }
                let member_tys = match self.spv.types.get(&struct_ty) {
                    Some(SpirvType::Struct { member_tys, .. }) => member_tys.clone(),
                    _ => Vec::new(),
                };
                let expected = self.type_component_types(struct_ty);
                let types_match = comps.len() == expected.len()
                    && comps
                        .iter()
                        .zip(expected.iter())
                        .all(|(&cv, &et)| self.fb.func.dfg.value_type(cv) == et);
                if !types_match {
                    return Err(CompileError::Unsupported(format!(
                        "OpStore to stage Block type %{struct_ty} expects {} component(s), got {} with matching scalar/vector types",
                        expected.len(),
                        comps.len()
                    )));
                }
                let mut cursor = 0usize;
                for (m, mty) in member_tys.into_iter().enumerate() {
                    let count = self.type_component_types(mty).len();
                    let end = cursor.saturating_add(count).min(comps.len());
                    let Some(slice) = comps.get(cursor..end) else {
                        return Err(CompileError::Unsupported(format!(
                            "OpStore to stage Block type %{struct_ty} has an invalid member range"
                        )));
                    };
                    cursor += count;
                    let sub_ptr = if let Some(&bi) =
                        self.spv.member_builtins.get(&(struct_ty, m as u32))
                    {
                        let arr_len = match self.spv.types.get(&mty) {
                            Some(SpirvType::Array { len_const_id, .. }) => {
                                self.const_u32(*len_const_id).unwrap_or(1) as usize
                            }
                            _ => 1,
                        };
                        PtrVal::Builtin {
                            builtin: bi,
                            is_output,
                            comp: None,
                            dyn_comp: None,
                            arr_len,
                            pointee_ty: mty,
                        }
                    } else {
                        let slot = stage_io_member_slot(self.spv, struct_ty, m, base_slot);
                        let m_flat = flat || self.spv.member_flat.contains(&(struct_ty, m as u32));
                        let m_nopersp = no_perspective
                            || self
                                .spv
                                .member_no_perspective
                                .contains(&(struct_ty, m as u32));
                        let m_centroid =
                            centroid || self.spv.member_centroid.contains(&(struct_ty, m as u32));
                        match self.stage {
                            CompileStage::Vertex => PtrVal::VsOutput {
                                scalar_slot: slot,
                                dyn_slot: None,
                                pointee_ty: mty,
                            },
                            CompileStage::Geometry => PtrVal::GsOutput {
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
                        }
                    };
                    self.emit_store_to_ptr(sub_ptr, slice)?;
                }
            }
            PtrVal::GsOutput {
                scalar_slot,
                dyn_slot,
                pointee_ty,
            } => {
                let mut leaves = Vec::new();
                collect_stage_io_leaf_slots(self.spv, pointee_ty, scalar_slot, &mut leaves);
                for &(slot, _) in &leaves {
                    if slot < MAX_VARYING_SCALARS {
                        self.max_varying_scalars = self.max_varying_scalars.max(slot + 1);
                    }
                }
                let attrs_off = offset_of!(GeometryWaveContext, cur_attrs) as i32;
                let comps_vec: Vec<Value> = comps.to_vec();
                self.emit_gs_lane0_guarded(|this| {
                    let mf = MemFlagsData::trusted();
                    let dyn_s0 = dyn_slot.map(|dv| {
                        let v = this.fb.use_var(dv);
                        this.fb.ins().extractlane(v, 0)
                    });
                    for ((slot, _), &v) in leaves.iter().zip(comps_vec.iter()) {
                        let s = this.fb.ins().extractlane(v, 0);
                        if let Some(d0) = dyn_s0 {
                            let raw = if *slot == 0 {
                                d0
                            } else {
                                this.fb.ins().iadd_imm_u(d0, *slot as i64)
                            };
                            let zero_i = this.fb.ins().iconst(types::I32, 0);
                            let max_i = this
                                .fb
                                .ins()
                                .iconst(types::I32, (MAX_VARYING_SCALARS - 1) as i64);
                            let c0 = this.fb.ins().smax(raw, zero_i);
                            let c = this.fb.ins().smin(c0, max_i);
                            let c64 = this.fb.ins().uextend(types::I64, c);
                            let bo = this.fb.ins().ishl_imm_u(c64, 2);
                            let addr = this.fb.ins().iadd(this.ctx_ptr, bo);
                            this.fb.ins().store(mf, s, addr, attrs_off);
                        } else if *slot < MAX_VARYING_SCALARS {
                            this.fb.ins().store(
                                mf,
                                s,
                                this.ctx_ptr,
                                attrs_off + (*slot * 4) as i32,
                            );
                        }
                    }
                });
            }
            PtrVal::Builtin {
                builtin,
                is_output,
                comp,
                dyn_comp,
                arr_len,
                ..
            } if self.stage == CompileStage::Geometry => {
                if !is_output || !Self::builtin_allowed_for_stage(self.stage, builtin, true) {
                    return Err(CompileError::Unsupported(format!(
                        "BuiltIn::{builtin:?} store is not valid in Geometry stage (output={is_output})"
                    )));
                }
                let comps_vec: Vec<Value> = comps.to_vec();
                if comps_vec.is_empty() {
                    return Ok(());
                }
                if !comps_vec.iter().all(|&v| {
                    let vt = self.fb.func.dfg.value_type(v);
                    vt == types::F32X4 || vt == types::I32X4
                }) {
                    return Err(CompileError::Unsupported(
                        "Geometry BuiltIn output requires 32-bit scalar/vector components".into(),
                    ));
                }
                match builtin {
                    BuiltIn::Position => {
                        let start = comp.unwrap_or(0);
                        let field_off = offset_of!(GeometryWaveContext, cur_pos) as i32;
                        self.emit_gs_lane0_guarded(|this| {
                            let mf = MemFlagsData::trusted();
                            if let Some(dc_var) = dyn_comp {
                                let dv = this.fb.use_var(dc_var);
                                let d0 = this.fb.ins().extractlane(dv, 0);
                                let raw = if start == 0 {
                                    d0
                                } else {
                                    this.fb.ins().iadd_imm_u(d0, start as i64)
                                };
                                let zero_i = this.fb.ins().iconst(types::I32, 0);
                                let max_i = this.fb.ins().iconst(types::I32, 3);
                                let c0 = this.fb.ins().smax(raw, zero_i);
                                let c = this.fb.ins().smin(c0, max_i);
                                let c64 = this.fb.ins().uextend(types::I64, c);
                                let bo = this.fb.ins().ishl_imm_u(c64, 2);
                                let addr = this.fb.ins().iadd(this.ctx_ptr, bo);
                                let s = this.fb.ins().extractlane(comps_vec[0], 0);
                                this.fb.ins().store(mf, s, addr, field_off);
                            } else {
                                for (i, &v) in comps_vec.iter().enumerate() {
                                    let c = start + i;
                                    if c < 4 {
                                        let s = this.fb.ins().extractlane(v, 0);
                                        this.fb.ins().store(
                                            mf,
                                            s,
                                            this.ctx_ptr,
                                            field_off + (c * 4) as i32,
                                        );
                                    }
                                }
                            }
                        });
                    }
                    BuiltIn::PointSize => {
                        let field_off = offset_of!(GeometryWaveContext, cur_point_size) as i32;
                        self.emit_gs_lane0_guarded(|this| {
                            let s = this.fb.ins().extractlane(comps_vec[0], 0);
                            this.fb.ins().store(
                                MemFlagsData::trusted(),
                                s,
                                this.ctx_ptr,
                                field_off,
                            );
                        });
                    }
                    BuiltIn::ClipDistance | BuiltIn::CullDistance => {
                        let is_clip = builtin == BuiltIn::ClipDistance;
                        let start = comp.unwrap_or(0);
                        let field_off = if is_clip {
                            offset_of!(GeometryWaveContext, cur_clip_dist) as i32
                        } else {
                            offset_of!(GeometryWaveContext, cur_cull_dist) as i32
                        };
                        if dyn_comp.is_some() {
                            let cnt = arr_len.clamp(1, 8);
                            if is_clip {
                                self.vs_clip_dist_count = self.vs_clip_dist_count.max(cnt);
                            } else {
                                self.vs_cull_dist_count = self.vs_cull_dist_count.max(cnt);
                            }
                        } else {
                            for i in 0..comps_vec.len() {
                                let c = start + i;
                                if c < 8 {
                                    if is_clip {
                                        self.vs_clip_dist_count =
                                            self.vs_clip_dist_count.max(c + 1);
                                    } else {
                                        self.vs_cull_dist_count =
                                            self.vs_cull_dist_count.max(c + 1);
                                    }
                                }
                            }
                        }
                        self.emit_gs_lane0_guarded(|this| {
                            let mf = MemFlagsData::trusted();
                            if let Some(dc_var) = dyn_comp {
                                let dv = this.fb.use_var(dc_var);
                                let d0 = this.fb.ins().extractlane(dv, 0);
                                let raw = if start == 0 {
                                    d0
                                } else {
                                    this.fb.ins().iadd_imm_u(d0, start as i64)
                                };
                                let zero_i = this.fb.ins().iconst(types::I32, 0);
                                let max_i = this.fb.ins().iconst(types::I32, 7);
                                let c0 = this.fb.ins().smax(raw, zero_i);
                                let c = this.fb.ins().smin(c0, max_i);
                                let c64 = this.fb.ins().uextend(types::I64, c);
                                let bo = this.fb.ins().ishl_imm_u(c64, 2);
                                let addr = this.fb.ins().iadd(this.ctx_ptr, bo);
                                let s = this.fb.ins().extractlane(comps_vec[0], 0);
                                this.fb.ins().store(mf, s, addr, field_off);
                            } else {
                                for (i, &v) in comps_vec.iter().enumerate() {
                                    let c = start + i;
                                    if c < 8 {
                                        let s = this.fb.ins().extractlane(v, 0);
                                        this.fb.ins().store(
                                            mf,
                                            s,
                                            this.ctx_ptr,
                                            field_off + (c * 4) as i32,
                                        );
                                    }
                                }
                            }
                        });
                    }
                    BuiltIn::PrimitiveId => {
                        self.gs_writes_prim_id = true;
                        let field_off = offset_of!(GeometryWaveContext, cur_prim_id) as i32;
                        self.emit_gs_lane0_guarded(|this| {
                            let s = this.fb.ins().extractlane(comps_vec[0], 0);
                            this.fb.ins().store(
                                MemFlagsData::trusted(),
                                s,
                                this.ctx_ptr,
                                field_off,
                            );
                        });
                    }
                    BuiltIn::Layer => {
                        self.gs_writes_layer = true;
                        let field_off = offset_of!(GeometryWaveContext, cur_layer) as i32;
                        self.emit_gs_lane0_guarded(|this| {
                            let s = this.fb.ins().extractlane(comps_vec[0], 0);
                            this.fb.ins().store(
                                MemFlagsData::trusted(),
                                s,
                                this.ctx_ptr,
                                field_off,
                            );
                        });
                    }
                    BuiltIn::ViewportIndex => {
                        self.gs_writes_viewport_index = true;
                        let field_off = offset_of!(GeometryWaveContext, cur_viewport_index) as i32;
                        self.emit_gs_lane0_guarded(|this| {
                            let s = this.fb.ins().extractlane(comps_vec[0], 0);
                            this.fb.ins().store(
                                MemFlagsData::trusted(),
                                s,
                                this.ctx_ptr,
                                field_off,
                            );
                        });
                    }
                    other => {
                        return Err(CompileError::Unsupported(format!(
                            "unsupported GS output BuiltIn store {other:?}"
                        )));
                    }
                }
            }
            PtrVal::Builtin {
                builtin: BuiltIn::Position,
                is_output,
                comp,
                dyn_comp,
                ..
            } => {
                if self.stage != CompileStage::Vertex || !is_output {
                    return Err(CompileError::Unsupported(format!(
                        "BuiltIn::Position store is not valid in {:?} stage (output={is_output})",
                        self.stage
                    )));
                }
                if comps.is_empty()
                    || comps
                        .iter()
                        .any(|&v| self.fb.func.dfg.value_type(v) != types::F32X4)
                {
                    return Err(CompileError::Unsupported(
                        "BuiltIn::Position store requires non-empty f32 components".into(),
                    ));
                }
                let base_addr = self.fb.ins().iadd(self.vs_out_pos_ptr, self.strip_byte_off);
                let mask = self.fb.use_var(self.exec_mask_var);
                let start = comp.unwrap_or(0);
                if let Some(dc_var) = dyn_comp {
                    let dv = self.fb.use_var(dc_var);
                    let zero_i = self.fb.ins().iconst(types::I32, 0);
                    let max_i = self.fb.ins().iconst(types::I32, 3);
                    for lane in 0..4u8 {
                        let m_lane = self.fb.ins().extractlane(mask, lane);
                        let active = self.fb.ins().icmp_imm_u(IntCC::NotEqual, m_lane, 0);
                        let st_blk = self.fb.create_block();
                        let jn_blk = self.fb.create_block();
                        self.fb.ins().brif(active, st_blk, &[], jn_blk, &[]);
                        self.fb.switch_to_block(st_blk);
                        self.fb.seal_block(st_blk);
                        let d = self.fb.ins().extractlane(dv, lane);
                        let raw = self.fb.ins().iadd_imm_u(d, start as i64);
                        let c0 = self.fb.ins().smax(raw, zero_i);
                        let c = self.fb.ins().smin(c0, max_i);
                        let c64 = self.fb.ins().uextend(types::I64, c);
                        let bo = self.fb.ins().ishl_imm_u(c64, 8);
                        let addr = self.fb.ins().iadd(base_addr, bo);
                        let s = self.fb.ins().extractlane(comps[0], lane);
                        self.fb
                            .ins()
                            .store(MemFlagsData::new(), s, addr, (lane as i32) * 4);
                        self.fb.ins().jump(jn_blk, &[]);
                        self.fb.switch_to_block(jn_blk);
                        self.fb.seal_block(jn_blk);
                    }
                } else {
                    for (i, &v) in comps.iter().enumerate() {
                        let c = start + i;
                        if c < 4 {
                            let off = (c * 256) as i32;
                            let vty = self.fb.func.dfg.value_type(v);
                            let old = self.fb.ins().load(vty, MemFlagsData::new(), base_addr, off);
                            let blended = self.masked_select(mask, v, old);
                            self.fb
                                .ins()
                                .store(MemFlagsData::new(), blended, base_addr, off);
                        }
                    }
                }
            }
            PtrVal::Builtin {
                builtin: BuiltIn::FragDepth,
                is_output,
                ..
            } => {
                if self.stage != CompileStage::Fragment || !is_output {
                    return Err(CompileError::Unsupported(format!(
                        "BuiltIn::FragDepth store is not valid in {:?} stage (output={is_output})",
                        self.stage
                    )));
                }
                if comps.is_empty() || self.fb.func.dfg.value_type(comps[0]) != types::F32X4 {
                    return Err(CompileError::Unsupported(
                        "BuiltIn::FragDepth store requires an f32 scalar value".into(),
                    ));
                }
                self.writes_depth = true;
                let addr = self
                    .fb
                    .ins()
                    .iadd(self.fs_out_depth_ptr, self.strip_byte_off);
                let is_uncond_top =
                    self.cf_depth == 0 && !self.any_lane_killed_or_returned && self.call_depth == 0;
                if is_uncond_top {
                    self.fb
                        .ins()
                        .store(MemFlagsData::trusted(), comps[0], addr, 0);
                } else {
                    let old_d = self
                        .fb
                        .ins()
                        .load(types::F32X4, MemFlagsData::new(), addr, 0);
                    let mask = self.fb.use_var(self.exec_mask_var);
                    let blended = self.masked_select(mask, comps[0], old_d);
                    self.fb.ins().store(MemFlagsData::new(), blended, addr, 0);
                }
            }
            PtrVal::Builtin {
                builtin: BuiltIn::FragStencilRefEXT,
                is_output,
                ..
            } => {
                if self.stage != CompileStage::Fragment || !is_output {
                    return Err(CompileError::Unsupported(format!(
                        "BuiltIn::FragStencilRefEXT store is not valid in {:?} stage (output={is_output})",
                        self.stage
                    )));
                }
                if comps.is_empty()
                    || !matches!(
                        self.fb.func.dfg.value_type(comps[0]),
                        types::I32X4 | types::F32X4
                    )
                {
                    return Err(CompileError::Unsupported(
                        "BuiltIn::FragStencilRefEXT store requires a 32-bit scalar value".into(),
                    ));
                }
                let non_null =
                    self.fb
                        .ins()
                        .icmp_imm_u(IntCC::NotEqual, self.fs_out_stencil_ref_ptr, 0);
                let store_blk = self.fb.create_block();
                let join_blk = self.fb.create_block();
                self.fb.ins().brif(non_null, store_blk, &[], join_blk, &[]);
                self.fb.switch_to_block(store_blk);
                self.maybe_seal(store_blk);
                let addr = self
                    .fb
                    .ins()
                    .iadd(self.fs_out_stencil_ref_ptr, self.strip_byte_off);
                let sv = if self.fb.func.dfg.value_type(comps[0]) == types::I32X4 {
                    comps[0]
                } else {
                    self.fb
                        .ins()
                        .bitcast(types::I32X4, MemFlagsData::new(), comps[0])
                };
                let is_uncond_top =
                    self.cf_depth == 0 && !self.any_lane_killed_or_returned && self.call_depth == 0;
                if is_uncond_top {
                    self.fb.ins().store(MemFlagsData::trusted(), sv, addr, 0);
                } else {
                    let old_s = self
                        .fb
                        .ins()
                        .load(types::I32X4, MemFlagsData::trusted(), addr, 0);
                    let mask = self.fb.use_var(self.exec_mask_var);
                    let blended = self.masked_select(mask, sv, old_s);
                    self.fb
                        .ins()
                        .store(MemFlagsData::trusted(), blended, addr, 0);
                }
                self.fb.ins().jump(join_blk, &[]);
                self.fb.switch_to_block(join_blk);
                self.maybe_seal(join_blk);
            }
            PtrVal::Builtin {
                builtin: BuiltIn::SampleMask,
                is_output,
                comp,
                dyn_comp,
                ..
            } => {
                if self.stage != CompileStage::Fragment || !is_output {
                    return Err(CompileError::Unsupported(format!(
                        "BuiltIn::SampleMask store is not valid in {:?} stage (output={is_output})",
                        self.stage
                    )));
                }
                if comps.is_empty() || self.fb.func.dfg.value_type(comps[0]) != types::I32X4 {
                    return Err(CompileError::Unsupported(
                        "BuiltIn::SampleMask store requires a 32-bit integer value".into(),
                    ));
                }
                if comp.unwrap_or(0) == 0 {
                    let non_null =
                        self.fb
                            .ins()
                            .icmp_imm_u(IntCC::NotEqual, self.fs_sample_mask_out_ptr, 0);
                    let store_blk = self.fb.create_block();
                    let join_blk = self.fb.create_block();
                    self.fb.ins().brif(non_null, store_blk, &[], join_blk, &[]);
                    self.fb.switch_to_block(store_blk);
                    self.maybe_seal(store_blk);
                    let addr = self
                        .fb
                        .ins()
                        .iadd(self.fs_sample_mask_out_ptr, self.strip_byte_off);
                    let mut mask = self.fb.use_var(self.exec_mask_var);
                    if let Some(dc) = dyn_comp {
                        let dv = self.fb.use_var(dc);
                        let z = self.splat_i32(0);
                        let is0 = self.fb.ins().icmp(IntCC::Equal, dv, z);
                        mask = self.fb.ins().band(mask, is0);
                    }
                    let old_m = self
                        .fb
                        .ins()
                        .load(types::I32X4, MemFlagsData::trusted(), addr, 0);
                    let blended = self.masked_select(mask, comps[0], old_m);
                    self.fb
                        .ins()
                        .store(MemFlagsData::trusted(), blended, addr, 0);
                    self.fb.ins().jump(join_blk, &[]);
                    self.fb.switch_to_block(join_blk);
                    self.maybe_seal(join_blk);
                }
            }
            PtrVal::Builtin {
                builtin: BuiltIn::PointSize,
                is_output,
                ..
            } => {
                if self.stage != CompileStage::Vertex || !is_output {
                    return Err(CompileError::Unsupported(format!(
                        "BuiltIn::PointSize store is not valid in {:?} stage (output={is_output})",
                        self.stage
                    )));
                }
                if comps.is_empty() || self.fb.func.dfg.value_type(comps[0]) != types::F32X4 {
                    return Err(CompileError::Unsupported(
                        "BuiltIn::PointSize store requires an f32 scalar value".into(),
                    ));
                }
                let non_null =
                    self.fb
                        .ins()
                        .icmp_imm_u(IntCC::NotEqual, self.vs_out_point_size_ptr, 0);
                let mask = self.fb.use_var(self.exec_mask_var);
                let store_blk = self.fb.create_block();
                let join_blk = self.fb.create_block();
                self.fb.ins().brif(non_null, store_blk, &[], join_blk, &[]);
                self.fb.switch_to_block(store_blk);
                self.fb.seal_block(store_blk);
                let addr = self
                    .fb
                    .ins()
                    .iadd(self.vs_out_point_size_ptr, self.strip_byte_off);
                let old = self
                    .fb
                    .ins()
                    .load(types::F32X4, MemFlagsData::new(), addr, 0);
                let blended = self.masked_select(mask, comps[0], old);
                self.fb.ins().store(MemFlagsData::new(), blended, addr, 0);
                self.fb.ins().jump(join_blk, &[]);
                self.fb.switch_to_block(join_blk);
                self.fb.seal_block(join_blk);
            }
            PtrVal::Builtin {
                builtin: BuiltIn::Layer,
                is_output,
                ..
            } => {
                if self.stage != CompileStage::Vertex || !is_output {
                    return Err(CompileError::Unsupported(format!(
                        "BuiltIn::Layer store is not valid in {:?} stage (output={is_output})",
                        self.stage
                    )));
                }
                if comps.is_empty() || self.fb.func.dfg.value_type(comps[0]) != types::I32X4 {
                    return Err(CompileError::Unsupported(
                        "BuiltIn::Layer store requires a 32-bit integer value".into(),
                    ));
                }
                self.gs_writes_layer = true;
                let non_null = self
                    .fb
                    .ins()
                    .icmp_imm_u(IntCC::NotEqual, self.vs_out_layer_ptr, 0);
                let mask = self.fb.use_var(self.exec_mask_var);
                let store_blk = self.fb.create_block();
                let join_blk = self.fb.create_block();
                self.fb.ins().brif(non_null, store_blk, &[], join_blk, &[]);
                self.fb.switch_to_block(store_blk);
                self.fb.seal_block(store_blk);
                let addr = self
                    .fb
                    .ins()
                    .iadd(self.vs_out_layer_ptr, self.strip_byte_off);
                let old = self
                    .fb
                    .ins()
                    .load(types::I32X4, MemFlagsData::new(), addr, 0);
                let blended = self.masked_select(mask, comps[0], old);
                self.fb.ins().store(MemFlagsData::new(), blended, addr, 0);
                self.fb.ins().jump(join_blk, &[]);
                self.fb.switch_to_block(join_blk);
                self.fb.seal_block(join_blk);
            }
            PtrVal::Builtin {
                builtin: BuiltIn::ViewportIndex,
                is_output,
                ..
            } => {
                if self.stage != CompileStage::Vertex || !is_output {
                    return Err(CompileError::Unsupported(format!(
                        "BuiltIn::ViewportIndex store is not valid in {:?} stage (output={is_output})",
                        self.stage
                    )));
                }
                if comps.is_empty() || self.fb.func.dfg.value_type(comps[0]) != types::I32X4 {
                    return Err(CompileError::Unsupported(
                        "BuiltIn::ViewportIndex store requires a 32-bit integer value".into(),
                    ));
                }
                self.gs_writes_viewport_index = true;
                let non_null =
                    self.fb
                        .ins()
                        .icmp_imm_u(IntCC::NotEqual, self.vs_out_viewport_index_ptr, 0);
                let mask = self.fb.use_var(self.exec_mask_var);
                let store_blk = self.fb.create_block();
                let join_blk = self.fb.create_block();
                self.fb.ins().brif(non_null, store_blk, &[], join_blk, &[]);
                self.fb.switch_to_block(store_blk);
                self.fb.seal_block(store_blk);
                let addr = self
                    .fb
                    .ins()
                    .iadd(self.vs_out_viewport_index_ptr, self.strip_byte_off);
                let old = self
                    .fb
                    .ins()
                    .load(types::I32X4, MemFlagsData::new(), addr, 0);
                let blended = self.masked_select(mask, comps[0], old);
                self.fb.ins().store(MemFlagsData::new(), blended, addr, 0);
                self.fb.ins().jump(join_blk, &[]);
                self.fb.switch_to_block(join_blk);
                self.fb.seal_block(join_blk);
            }
            PtrVal::Builtin {
                builtin: BuiltIn::ClipDistance,
                is_output,
                comp,
                dyn_comp,
                arr_len,
                ..
            } => {
                if self.stage != CompileStage::Vertex || !is_output {
                    return Err(CompileError::Unsupported(format!(
                        "BuiltIn::ClipDistance store is not valid in {:?} stage (output={is_output})",
                        self.stage
                    )));
                }
                if comps.is_empty()
                    || comps
                        .iter()
                        .any(|&v| self.fb.func.dfg.value_type(v) != types::F32X4)
                {
                    return Err(CompileError::Unsupported(
                        "BuiltIn::ClipDistance store requires non-empty f32 components".into(),
                    ));
                }
                let start = comp.unwrap_or(0);
                let non_null =
                    self.fb
                        .ins()
                        .icmp_imm_u(IntCC::NotEqual, self.vs_out_clip_dist_ptr, 0);
                let mask = self.fb.use_var(self.exec_mask_var);
                let store_blk = self.fb.create_block();
                let join_blk = self.fb.create_block();
                self.fb.ins().brif(non_null, store_blk, &[], join_blk, &[]);
                self.fb.switch_to_block(store_blk);
                self.fb.seal_block(store_blk);
                let base = self
                    .fb
                    .ins()
                    .iadd(self.vs_out_clip_dist_ptr, self.strip_byte_off);
                if let Some(dc_var) = dyn_comp {
                    self.vs_clip_dist_count = self.vs_clip_dist_count.max(arr_len.clamp(1, 8));
                    let dv = self.fb.use_var(dc_var);
                    let zero_i = self.fb.ins().iconst(types::I32, 0);
                    let max_i = self.fb.ins().iconst(types::I32, 7);
                    for lane in 0..4u8 {
                        let m_lane = self.fb.ins().extractlane(mask, lane);
                        let active = self.fb.ins().icmp_imm_u(IntCC::NotEqual, m_lane, 0);
                        let st_blk = self.fb.create_block();
                        let jn_blk = self.fb.create_block();
                        self.fb.ins().brif(active, st_blk, &[], jn_blk, &[]);
                        self.fb.switch_to_block(st_blk);
                        self.fb.seal_block(st_blk);
                        let d = self.fb.ins().extractlane(dv, lane);
                        let raw = self.fb.ins().iadd_imm_u(d, start as i64);
                        let c0 = self.fb.ins().smax(raw, zero_i);
                        let c = self.fb.ins().smin(c0, max_i);
                        let c64 = self.fb.ins().uextend(types::I64, c);
                        let bo = self.fb.ins().ishl_imm_u(c64, 8);
                        let addr = self.fb.ins().iadd(base, bo);
                        let s = self.fb.ins().extractlane(comps[0], lane);
                        self.fb
                            .ins()
                            .store(MemFlagsData::new(), s, addr, (lane as i32) * 4);
                        self.fb.ins().jump(jn_blk, &[]);
                        self.fb.switch_to_block(jn_blk);
                        self.fb.seal_block(jn_blk);
                    }
                } else {
                    for (i, &v) in comps.iter().enumerate() {
                        let c = start + i;
                        if c < 8 {
                            self.vs_clip_dist_count = self.vs_clip_dist_count.max(c + 1);
                            let off = (c * 256) as i32;
                            let old =
                                self.fb
                                    .ins()
                                    .load(types::F32X4, MemFlagsData::new(), base, off);
                            let blended = self.masked_select(mask, v, old);
                            self.fb.ins().store(MemFlagsData::new(), blended, base, off);
                        }
                    }
                }
                self.fb.ins().jump(join_blk, &[]);
                self.fb.switch_to_block(join_blk);
                self.fb.seal_block(join_blk);
            }
            PtrVal::Builtin {
                builtin: BuiltIn::CullDistance,
                is_output,
                comp,
                dyn_comp,
                arr_len,
                ..
            } => {
                if self.stage != CompileStage::Vertex || !is_output {
                    return Err(CompileError::Unsupported(format!(
                        "BuiltIn::CullDistance store is not valid in {:?} stage (output={is_output})",
                        self.stage
                    )));
                }
                if comps.is_empty()
                    || comps
                        .iter()
                        .any(|&v| self.fb.func.dfg.value_type(v) != types::F32X4)
                {
                    return Err(CompileError::Unsupported(
                        "BuiltIn::CullDistance store requires non-empty f32 components".into(),
                    ));
                }
                let start = comp.unwrap_or(0);
                let non_null =
                    self.fb
                        .ins()
                        .icmp_imm_u(IntCC::NotEqual, self.vs_out_cull_dist_ptr, 0);
                let mask = self.fb.use_var(self.exec_mask_var);
                let store_blk = self.fb.create_block();
                let join_blk = self.fb.create_block();
                self.fb.ins().brif(non_null, store_blk, &[], join_blk, &[]);
                self.fb.switch_to_block(store_blk);
                self.fb.seal_block(store_blk);
                let base = self
                    .fb
                    .ins()
                    .iadd(self.vs_out_cull_dist_ptr, self.strip_byte_off);
                if let Some(dc_var) = dyn_comp {
                    self.vs_cull_dist_count = self.vs_cull_dist_count.max(arr_len.clamp(1, 8));
                    let dv = self.fb.use_var(dc_var);
                    let zero_i = self.fb.ins().iconst(types::I32, 0);
                    let max_i = self.fb.ins().iconst(types::I32, 7);
                    for lane in 0..4u8 {
                        let m_lane = self.fb.ins().extractlane(mask, lane);
                        let active = self.fb.ins().icmp_imm_u(IntCC::NotEqual, m_lane, 0);
                        let st_blk = self.fb.create_block();
                        let jn_blk = self.fb.create_block();
                        self.fb.ins().brif(active, st_blk, &[], jn_blk, &[]);
                        self.fb.switch_to_block(st_blk);
                        self.fb.seal_block(st_blk);
                        let d = self.fb.ins().extractlane(dv, lane);
                        let raw = self.fb.ins().iadd_imm_u(d, start as i64);
                        let c0 = self.fb.ins().smax(raw, zero_i);
                        let c = self.fb.ins().smin(c0, max_i);
                        let c64 = self.fb.ins().uextend(types::I64, c);
                        let bo = self.fb.ins().ishl_imm_u(c64, 8);
                        let addr = self.fb.ins().iadd(base, bo);
                        let s = self.fb.ins().extractlane(comps[0], lane);
                        self.fb
                            .ins()
                            .store(MemFlagsData::new(), s, addr, (lane as i32) * 4);
                        self.fb.ins().jump(jn_blk, &[]);
                        self.fb.switch_to_block(jn_blk);
                        self.fb.seal_block(jn_blk);
                    }
                } else {
                    for (i, &v) in comps.iter().enumerate() {
                        let c = start + i;
                        if c < 8 {
                            self.vs_cull_dist_count = self.vs_cull_dist_count.max(c + 1);
                            let off = (c * 256) as i32;
                            let old =
                                self.fb
                                    .ins()
                                    .load(types::F32X4, MemFlagsData::new(), base, off);
                            let blended = self.masked_select(mask, v, old);
                            self.fb.ins().store(MemFlagsData::new(), blended, base, off);
                        }
                    }
                }
                self.fb.ins().jump(join_blk, &[]);
                self.fb.switch_to_block(join_blk);
                self.fb.seal_block(join_blk);
            }
            PtrVal::VsOutput {
                scalar_slot,
                dyn_slot,
                pointee_ty,
            } => {
                let mut leaves = Vec::new();
                collect_stage_io_leaf_slots(self.spv, pointee_ty, scalar_slot, &mut leaves);
                let base_addr = self
                    .fb
                    .ins()
                    .iadd(self.vs_out_attrs_ptr, self.strip_byte_off);
                let mask = self.fb.use_var(self.exec_mask_var);
                if let Some(dv) = dyn_slot {
                    let dyn_v = self.fb.use_var(dv);
                    let zero_i = self.fb.ins().iconst(types::I32, 0);
                    let max_i = self
                        .fb
                        .ins()
                        .iconst(types::I32, (MAX_VARYING_SCALARS - 1) as i64);
                    for ((slot, _), &v) in leaves.iter().zip(comps.iter()) {
                        for lane in 0..4u8 {
                            let m_lane = self.fb.ins().extractlane(mask, lane);
                            let active = self.fb.ins().icmp_imm_u(IntCC::NotEqual, m_lane, 0);
                            let st_blk = self.fb.create_block();
                            let jn_blk = self.fb.create_block();
                            self.fb.ins().brif(active, st_blk, &[], jn_blk, &[]);
                            self.fb.switch_to_block(st_blk);
                            self.fb.seal_block(st_blk);
                            let d = self.fb.ins().extractlane(dyn_v, lane);
                            let raw = self.fb.ins().iadd_imm_u(d, *slot as i64);
                            let c0 = self.fb.ins().smax(raw, zero_i);
                            let c = self.fb.ins().smin(c0, max_i);
                            let c64 = self.fb.ins().uextend(types::I64, c);
                            let bo = self.fb.ins().ishl_imm_u(c64, 8);
                            let addr = self.fb.ins().iadd(base_addr, bo);
                            let s = self.fb.ins().extractlane(v, lane);
                            self.fb
                                .ins()
                                .store(MemFlagsData::new(), s, addr, (lane as i32) * 4);
                            self.fb.ins().jump(jn_blk, &[]);
                            self.fb.switch_to_block(jn_blk);
                            self.fb.seal_block(jn_blk);
                        }
                    }
                } else {
                    for ((slot, _), &v) in leaves.iter().zip(comps.iter()) {
                        let slot = *slot;
                        if slot < MAX_VARYING_SCALARS {
                            self.max_varying_scalars = self.max_varying_scalars.max(slot + 1);
                            let off = (slot * 256) as i32;
                            let vty = self.fb.func.dfg.value_type(v);
                            let old = self.fb.ins().load(vty, MemFlagsData::new(), base_addr, off);
                            let blended = self.masked_select(mask, v, old);
                            self.fb
                                .ins()
                                .store(MemFlagsData::new(), blended, base_addr, off);
                        }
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
                let base_addr = self
                    .fb
                    .ins()
                    .iadd(self.fs_out_color_ptr, self.strip_byte_off);
                let is_uncond_top =
                    self.cf_depth == 0 && !self.any_lane_killed_or_returned && self.call_depth == 0;
                let mask = if is_uncond_top {
                    None
                } else {
                    Some(self.fb.use_var(self.exec_mask_var))
                };
                if dyn_loc.is_some() || dyn_comp.is_some() {
                    if dyn_loc.is_some() {
                        for l in location..8 {
                            self.fs_color_output_mask |= 1u8 << (l as u8);
                        }
                    } else if location == 8 {
                        self.fs_writes_dual_src = true;
                    } else if location < 8 {
                        self.fs_color_output_mask |= 1u8 << (location as u8);
                    }
                    let loc_v = if let Some(dl) = dyn_loc {
                        let d = self.fb.use_var(dl);
                        let b = self.splat_i32(location as i32);
                        self.fb.ins().iadd(d, b)
                    } else {
                        self.splat_i32(location as i32)
                    };
                    let comp_v = if let Some(dc) = dyn_comp {
                        let d = self.fb.use_var(dc);
                        let b = self.splat_i32(comp_offset as i32);
                        self.fb.ins().iadd(d, b)
                    } else {
                        self.splat_i32(comp_offset as i32)
                    };
                    let elem_stride = match self.spv.types.get(&pointee_ty) {
                        Some(SpirvType::Array { elem_ty, .. }) => {
                            self.type_component_types(*elem_ty).len().max(1)
                        }
                        _ => comps.len().max(4),
                    };
                    let eff_mask = mask.unwrap_or_else(|| self.fb.use_var(self.exec_mask_var));
                    for (i, &raw_v) in comps.iter().enumerate() {
                        let vt = self.fb.func.dfg.value_type(raw_v);
                        let v = if vt == types::F32X4 {
                            raw_v
                        } else if vt == types::I32X4 {
                            self.fb
                                .ins()
                                .bitcast(types::F32X4, MemFlagsData::new(), raw_v)
                        } else {
                            return Err(CompileError::Unsupported(
                                "fragment color output requires 32-bit component type".into(),
                            ));
                        };
                        let loc_add = (i / elem_stride) as i64;
                        let comp_add = (i % elem_stride) as i64;
                        for lane in 0..4u8 {
                            let m_lane = self.fb.ins().extractlane(eff_mask, lane);
                            let active = self.fb.ins().icmp_imm_u(IntCC::NotEqual, m_lane, 0);
                            let l0 = self.fb.ins().extractlane(loc_v, lane);
                            let ll = if loc_add == 0 {
                                l0
                            } else {
                                self.fb.ins().iadd_imm_u(l0, loc_add)
                            };
                            let c0 = self.fb.ins().extractlane(comp_v, lane);
                            let cc = if comp_add == 0 {
                                c0
                            } else {
                                self.fb.ins().iadd_imm_u(c0, comp_add)
                            };
                            let l_ok = self.fb.ins().icmp_imm_u(IntCC::UnsignedLessThan, ll, 9);
                            let c_ok = self.fb.ins().icmp_imm_u(IntCC::UnsignedLessThan, cc, 4);
                            let ok0 = self.fb.ins().band(active, l_ok);
                            let ok = self.fb.ins().band(ok0, c_ok);
                            let st_blk = self.fb.create_block();
                            let jn_blk = self.fb.create_block();
                            self.fb.ins().brif(ok, st_blk, &[], jn_blk, &[]);
                            self.fb.switch_to_block(st_blk);
                            self.fb.seal_block(st_blk);
                            let l64 = self.fb.ins().uextend(types::I64, ll);
                            let c64 = self.fb.ins().uextend(types::I64, cc);
                            let loc_off = self.fb.ins().ishl_imm_u(l64, 10);
                            let comp_off = self.fb.ins().ishl_imm_u(c64, 8);
                            let off = self.fb.ins().iadd(loc_off, comp_off);
                            let addr = self.fb.ins().iadd(base_addr, off);
                            let sv = self.fb.ins().extractlane(v, lane);
                            self.fb
                                .ins()
                                .store(MemFlagsData::new(), sv, addr, (lane as i32) * 4);
                            self.fb.ins().jump(jn_blk, &[]);
                            self.fb.switch_to_block(jn_blk);
                            self.fb.seal_block(jn_blk);
                        }
                    }
                    return Ok(());
                }
                let elem_stride = match self.spv.types.get(&pointee_ty) {
                    Some(SpirvType::Array { elem_ty, .. }) => {
                        self.type_component_types(*elem_ty).len().max(1)
                    }
                    _ => comps.len().max(4),
                };
                for (i, &raw_v) in comps.iter().enumerate() {
                    let eff_loc = location + (i / elem_stride);
                    let c = comp_offset + (i % elem_stride);
                    if eff_loc < 9 && c < 4 {
                        if eff_loc == 8 {
                            self.fs_writes_dual_src = true;
                        } else {
                            self.fs_color_output_mask |= 1u8 << (eff_loc as u8);
                        }
                        let vt = self.fb.func.dfg.value_type(raw_v);
                        let v = if vt == types::F32X4 {
                            raw_v
                        } else if vt == types::I32X4 {
                            self.fb
                                .ins()
                                .bitcast(types::F32X4, MemFlagsData::new(), raw_v)
                        } else {
                            return Err(CompileError::Unsupported(
                                "fragment color output requires 32-bit component type".into(),
                            ));
                        };
                        let byte_off = (eff_loc * 1024 + c * 256) as i32;
                        if let Some(m) = mask {
                            let old_v = self.fb.ins().load(
                                types::F32X4,
                                MemFlagsData::new(),
                                base_addr,
                                byte_off,
                            );
                            let blended = self.masked_select(m, v, old_v);
                            self.fb
                                .ins()
                                .store(MemFlagsData::new(), blended, base_addr, byte_off);
                        } else {
                            self.fs_uncond_color_comp_mask[eff_loc] |= 1u8 << (c as u8);
                            self.fb
                                .ins()
                                .store(MemFlagsData::trusted(), v, base_addr, byte_off);
                        }
                    }
                }
            }
            PtrVal::Buffer {
                set,
                binding,
                arr_elem,
                dyn_binding,
                const_offset,
                byte_offset,
                pointee_ty,
                matrix_stride,
                row_major,
                is_readonly_ubo,
                is_desc_array,
            } => {
                if is_desc_array {
                    return Err(CompileError::Unsupported(
                        "OpStore to descriptor array is not permitted".into(),
                    ));
                }
                if is_readonly_ubo {
                    return Ok(());
                }
                self.verify_store_comps_match(pointee_ty, comps, "Buffer")?;
                if let Some(dv) = dyn_binding {
                    // Validate layout arithmetic, then take the fast single-lookup vectorized
                    // path whenever all 4 lanes reference the same descriptor index.
                    self.typed_mem_byte_extent(pointee_ty, matrix_stride, row_major)
                        .ok_or_else(|| {
                            CompileError::Unsupported(
                                "unbounded or overflowing dynamic descriptor store extent".into(),
                            )
                        })?;
                    let b_v = self.fb.use_var(dv);
                    let b0 = self.fb.ins().extractlane(b_v, 0);
                    let b0_splat = self.fb.ins().splat(types::I32X4, b0);
                    let diff = self.fb.ins().icmp(IntCC::NotEqual, b_v, b0_splat);
                    let any_diff = self.fb.ins().vany_true(diff);
                    let uni_blk = self.fb.create_block();
                    let div_blk = self.fb.create_block();
                    let merge_blk = self.fb.create_block();
                    self.fb.ins().brif(any_diff, div_blk, &[], uni_blk, &[]);

                    self.fb.switch_to_block(uni_blk);
                    self.maybe_seal(uni_blk);
                    let (base_ptr, size_u64) =
                        self.load_buffer_base_and_size_for_binding_idx(set, binding, b0);
                    let bo = self.eval_ptr_byte_offset(const_offset, byte_offset);
                    let mut cursor = 0usize;
                    self.emit_store_typed_mem(
                        base_ptr,
                        size_u64,
                        bo,
                        0,
                        pointee_ty,
                        matrix_stride,
                        row_major,
                        comps,
                        &mut cursor,
                    )?;
                    self.fb.ins().jump(merge_blk, &[]);

                    self.fb.switch_to_block(div_blk);
                    self.maybe_seal(div_blk);
                    let (raw_vals, bounds) = self.emit_ptr_to_raw_addrs_and_bounds(&ptr)?;
                    let mut cursor = 0usize;
                    self.emit_store_typed_raw(
                        raw_vals,
                        bounds,
                        0,
                        pointee_ty,
                        matrix_stride,
                        row_major,
                        comps,
                        &mut cursor,
                    )?;
                    self.fb.ins().jump(merge_blk, &[]);

                    self.fb.switch_to_block(merge_blk);
                    self.maybe_seal(merge_blk);
                } else {
                    let (base_ptr, size_u64) =
                        self.load_buffer_base_and_size_elem(set, binding, arr_elem, None);
                    let bo = self.eval_ptr_byte_offset(const_offset, byte_offset);
                    let mut cursor = 0usize;
                    self.emit_store_typed_mem(
                        base_ptr,
                        size_u64,
                        bo,
                        0,
                        pointee_ty,
                        matrix_stride,
                        row_major,
                        comps,
                        &mut cursor,
                    )?;
                }
            }
            PtrVal::Workgroup {
                const_offset,
                byte_offset,
                pointee_ty,
                matrix_stride,
                row_major,
            } => {
                if self.stage != CompileStage::Compute {
                    return Err(CompileError::Unsupported(format!(
                        "StorageClass::Workgroup store is not valid in {:?} stage",
                        self.stage
                    )));
                }
                self.verify_store_comps_match(pointee_ty, comps, "Workgroup")?;
                let bo = self.eval_ptr_byte_offset(const_offset, byte_offset);
                let mut cursor = 0usize;
                self.emit_store_typed_mem(
                    self.workgroup_mem_ptr,
                    self.workgroup_mem_size_u64,
                    bo,
                    0,
                    pointee_ty,
                    matrix_stride,
                    row_major,
                    comps,
                    &mut cursor,
                )?;
            }
            PtrVal::RawAddr {
                addrs,
                bounds,
                pointee_ty,
                matrix_stride,
                row_major,
                is_image: _,
                is_readonly,
            } => {
                if is_readonly {
                    return Err(CompileError::Unsupported(
                        "OpStore to read-only pointer is not permitted".into(),
                    ));
                }
                self.verify_store_comps_match(pointee_ty, comps, "RawAddr")?;
                let raw_vals = [
                    self.fb.use_var(addrs[0]),
                    self.fb.use_var(addrs[1]),
                    self.fb.use_var(addrs[2]),
                    self.fb.use_var(addrs[3]),
                ];
                let bounds_vals = bounds.map(|(bv, ev)| {
                    (
                        [
                            self.fb.use_var(bv[0]),
                            self.fb.use_var(bv[1]),
                            self.fb.use_var(bv[2]),
                            self.fb.use_var(bv[3]),
                        ],
                        [
                            self.fb.use_var(ev[0]),
                            self.fb.use_var(ev[1]),
                            self.fb.use_var(ev[2]),
                            self.fb.use_var(ev[3]),
                        ],
                    )
                });
                let mut cursor = 0usize;
                self.emit_store_typed_raw(
                    raw_vals,
                    bounds_vals,
                    0,
                    pointee_ty,
                    matrix_stride,
                    row_major,
                    comps,
                    &mut cursor,
                )?;
            }
            _ => {
                return Err(CompileError::Unsupported(
                    "OpStore to non-writable pointer".into(),
                ));
            }
        }
        Ok(())
    }

    fn verify_store_comps_match(
        &self,
        pointee_ty: u32,
        comps: &[Value],
        kind: &str,
    ) -> Result<(), CompileError> {
        if pointee_ty == 0 || !self.spv.types.contains_key(&pointee_ty) {
            return Err(CompileError::Unsupported(format!(
                "OpStore to {kind} pointer requires a valid pointee type (got %{pointee_ty})"
            )));
        }
        let expected = self.type_component_types(pointee_ty);
        let matches = comps.len() == expected.len()
            && comps
                .iter()
                .zip(expected.iter())
                .all(|(&cv, &et)| self.fb.func.dfg.value_type(cv) == et);
        if !matches {
            return Err(CompileError::Unsupported(format!(
                "OpStore to {kind} pointee %{pointee_ty} component/type mismatch (expected {} component(s), got {})",
                expected.len(),
                comps.len()
            )));
        }
        Ok(())
    }

    pub(super) fn ptr_pointee_ty(ptr: &PtrVal) -> u32 {
        match ptr {
            PtrVal::Local { pointee_ty, .. }
            | PtrVal::Buffer { pointee_ty, .. }
            | PtrVal::PushConstant { pointee_ty, .. }
            | PtrVal::Workgroup { pointee_ty, .. }
            | PtrVal::RawAddr { pointee_ty, .. }
            | PtrVal::VsInput { pointee_ty, .. }
            | PtrVal::VsOutput { pointee_ty, .. }
            | PtrVal::FsInput { pointee_ty, .. }
            | PtrVal::FsOutput { pointee_ty, .. }
            | PtrVal::GsInputBuiltin { pointee_ty, .. }
            | PtrVal::GsInputVarying { pointee_ty, .. }
            | PtrVal::GsOutput { pointee_ty, .. }
            | PtrVal::GsInputArray {
                array_ty: pointee_ty,
                ..
            }
            | PtrVal::GsInputBlock {
                struct_ty: pointee_ty,
                ..
            }
            | PtrVal::Builtin { pointee_ty, .. }
            | PtrVal::StageBlock {
                struct_ty: pointee_ty,
                ..
            }
            | PtrVal::UniformConstant { pointee_ty, .. }
            | PtrVal::RayQuery { pointee_ty, .. } => *pointee_ty,
        }
    }
}
