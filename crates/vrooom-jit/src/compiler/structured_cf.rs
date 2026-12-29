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

//! Structured SPIR-V control flow (`emit_region`, `emit_region_inner`, loops, switches,
//! `OpPhi` updates), helper call inlining (`emit_function_call`), and cross-strip subgroup
//! synchronization helpers.
//!
//! ## Sections
//! - `update_target_phis` / `masked_select*`: SSA phi lowering and SIMD lane selection
//! - `find_switch_fallthrough` / `emit_branch_arm` / `emit_region*` / `emit_loop_branch`:
//!   structured selection, switch, and loop lowering with subgroup/fuel lockstep sync
//! - `emit_function_call`: depth-bounded helper inlining with pointer & resource binding
//! - `emit_subgroup_yield` / `emit_sg_*` / `region_*`: cross-strip subgroup sync analysis

use super::*;

impl<'a> WaveLowerer<'a> {
    pub(super) fn update_target_phis(
        &mut self,
        from_label: u32,
        target_label: u32,
    ) -> Result<(), CompileError> {
        let Some(&target_blk) = self.blocks_by_label.get(&target_label) else {
            return Ok(());
        };
        let mask = self.fb.use_var(self.exec_mask_var);
        // Two-phase snapshot + commit: SPIR-V `OpPhi` instructions at the head of a block take
        // effect simultaneously, so cyclic swaps (`a' = b; b' = a`) MUST read all incoming values
        // before defining any phi variable.
        let mut pending: Vec<(Vec<Variable>, Vec<Value>)> = Vec::new();
        for inst in &target_blk.instructions {
            if inst.op != Op::Phi {
                break;
            }
            let Some(res_id) = inst.result_id else {
                continue;
            };
            let Some(vars) = self.phi_vars.get(&res_id).cloned() else {
                continue;
            };
            let mut i = 2;
            while i + 1 < inst.operands.len() {
                let val_id = inst.operands[i];
                let pred_lbl = inst.operands[i + 1];
                if pred_lbl == from_label {
                    let mut is_non_bda_ptr_phi = false;
                    if let Some(res_ty) = self.ssa_types.get(&res_id).copied() {
                        if let Some(SpirvType::Pointer { storage_class, .. }) =
                            self.spv.types.get(&res_ty)
                        {
                            if *storage_class == StorageClass::Image {
                                return Err(CompileError::Unsupported(
                                    "OpPhi on StorageClass::Image pointer is not permitted".into(),
                                ));
                            }
                            self.verify_ptr_storage_class(res_ty, val_id, "OpPhi")?;
                            is_non_bda_ptr_phi =
                                *storage_class != StorageClass::PhysicalStorageBuffer;
                        }
                    }
                    let (incoming, ptr_bounds_opt) = if is_non_bda_ptr_phi {
                        let p = self.resolve_ptr(val_id)?;
                        if self.ptr_is_readonly(&p) {
                            return Err(CompileError::Unsupported(format!(
                                "OpPhi %{res_id} cannot carry read-only pointer %{val_id}"
                            )));
                        }
                        let (addrs, bounds) = self.emit_ptr_to_raw_addrs_and_bounds(&p)?;
                        (addrs.to_vec(), bounds)
                    } else {
                        (self.eval_val(val_id)?.as_components(), None)
                    };
                    let old_vals: Vec<Value> = vars.iter().map(|&v| self.fb.use_var(v)).collect();
                    if old_vals.is_empty()
                        && self
                            .ssa_types
                            .get(&res_id)
                            .is_some_and(|&ty| self.type_component_types(ty).is_empty())
                    {
                        break;
                    }
                    if incoming.len() != old_vals.len() {
                        return Err(CompileError::Unsupported(format!(
                            "OpPhi %{res_id} component count mismatch ({} vs {})",
                            incoming.len(),
                            old_vals.len()
                        )));
                    }
                    for (ci, (&iv, &ov)) in incoming.iter().zip(old_vals.iter()).enumerate() {
                        let it = self.fb.func.dfg.value_type(iv);
                        let ot = self.fb.func.dfg.value_type(ov);
                        if it != ot {
                            return Err(CompileError::Unsupported(format!(
                                "OpPhi %{res_id} comp {ci} type mismatch: var={ot} vs incoming={it}"
                            )));
                        }
                    }
                    let merged = self.masked_select_slice(mask, &incoming, &old_vals);
                    pending.push((vars.clone(), merged));
                    if let Some((b_vars, e_vars)) = self.phi_ptr_bounds.get(&res_id).copied() {
                        let (in_b, in_e) = if let Some((bb, ee)) = ptr_bounds_opt {
                            (bb, ee)
                        } else if let Ok(p) = self.resolve_ptr(val_id) {
                            if let Ok((_, Some((bb, ee)))) =
                                self.emit_ptr_to_raw_addrs_and_bounds(&p)
                            {
                                (bb, ee)
                            } else {
                                // Never synthesize unbounded `[0, u64::MAX]` bounds for a
                                // bounded-pointer OpPhi; reject out-of-bounds cleanly.
                                let z = self.fb.ins().iconst(types::I64, 0);
                                ([z; 4], [z; 4])
                            }
                        } else {
                            let z = self.fb.ins().iconst(types::I64, 0);
                            ([z; 4], [z; 4])
                        };
                        let old_b: Vec<Value> =
                            b_vars.iter().map(|&v| self.fb.use_var(v)).collect();
                        let old_e: Vec<Value> =
                            e_vars.iter().map(|&v| self.fb.use_var(v)).collect();
                        let merged_b = self.masked_select_slice(mask, &in_b, &old_b);
                        let merged_e = self.masked_select_slice(mask, &in_e, &old_e);
                        pending.push((b_vars.to_vec(), merged_b));
                        pending.push((e_vars.to_vec(), merged_e));
                    }
                }
                i += 2;
            }
        }
        for (vars, merged) in pending {
            for (&var, &mv) in vars.iter().zip(merged.iter()) {
                self.fb.def_var(var, mv);
            }
        }
        Ok(())
    }

    pub(super) fn const_i32x4(&mut self, vals: [i32; 4]) -> Value {
        let mut bytes = [0u8; 16];
        for (i, &v) in vals.iter().enumerate() {
            bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        let c = self
            .fb
            .func
            .dfg
            .constants
            .insert(ConstantData::from(bytes.as_slice()));
        self.fb.ins().vconst(types::I32X4, c)
    }

    pub(super) fn const_f32x4(&mut self, vals: [f32; 4]) -> Value {
        let mut bytes = [0u8; 16];
        for (i, &v) in vals.iter().enumerate() {
            bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        let c = self
            .fb
            .func
            .dfg
            .constants
            .insert(ConstantData::from(bytes.as_slice()));
        self.fb.ins().vconst(types::F32X4, c)
    }

    pub(super) fn masked_select(
        &mut self,
        mask_i32x4: Value,
        true_v: Value,
        false_v: Value,
    ) -> Value {
        let vty = self.fb.func.dfg.value_type(true_v);
        if vty == types::F32X4 {
            let ti = self
                .fb
                .ins()
                .bitcast(types::I32X4, MemFlagsData::new(), true_v);
            let fi = self
                .fb
                .ins()
                .bitcast(types::I32X4, MemFlagsData::new(), false_v);
            let sel = self.fb.ins().bitselect(mask_i32x4, ti, fi);
            self.fb
                .ins()
                .bitcast(types::F32X4, MemFlagsData::new(), sel)
        } else {
            self.fb.ins().bitselect(mask_i32x4, true_v, false_v)
        }
    }

    pub(super) fn masked_select_slice(
        &mut self,
        mask_i32x4: Value,
        true_vals: &[Value],
        false_vals: &[Value],
    ) -> Vec<Value> {
        let n = true_vals.len().min(false_vals.len());
        let mut out = Vec::with_capacity(n);
        let mut i = 0;
        while i < n {
            let vty = self.fb.func.dfg.value_type(true_vals[i]);
            if (vty == types::I64 || vty == types::F64) && i + 4 <= n {
                for lane in 0..4u8 {
                    let m = self.fb.ins().extractlane(mask_i32x4, lane);
                    let on = self.fb.ins().icmp_imm_u(IntCC::NotEqual, m, 0);
                    let sel = self.fb.ins().select(
                        on,
                        true_vals[i + lane as usize],
                        false_vals[i + lane as usize],
                    );
                    out.push(sel);
                }
                i += 4;
            } else {
                out.push(self.masked_select(mask_i32x4, true_vals[i], false_vals[i]));
                i += 1;
            }
        }
        out
    }

    /// Follow the structured fallthrough exit of a switch case block `start` to see if it
    /// linearly exits into another target in `target_set` (excluding `merge_block`).
    pub(super) fn find_switch_fallthrough(
        &self,
        start: u32,
        merge_block: u32,
        target_set: &std::collections::HashSet<u32>,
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

    /// Emit one arm of a conditional branch after setting `exec_mask_var` and updating
    /// target `OpPhi`s. Direct jumps to `stop_target` or an enclosing switch/loop merge,
    /// continue, or fallthrough target update the enclosing construct's masks instead of
    /// recursively re-entering the enclosing construct.
    pub(super) fn emit_branch_arm(
        &mut self,
        arm_block: u32,
        stop_target: Option<u32>,
        loop_ctx: Option<LoopCtx>,
        switch_ctx: Option<&SwitchCtx>,
    ) -> Result<(), CompileError> {
        if let Some(sc) = switch_ctx {
            if arm_block == sc.merge_label {
                let em = self.fb.use_var(self.exec_mask_var);
                let not_em = self.fb.ins().bnot(em);
                let old_a = self.fb.use_var(sc.active_var);
                let new_a = self.fb.ins().band(old_a, not_em);
                self.fb.def_var(sc.active_var, new_a);
                let z = self.splat_i32(0);
                self.fb.def_var(self.exec_mask_var, z);
                return Ok(());
            }
        }
        if let Some(lc) = loop_ctx {
            if arm_block == lc.continue_label {
                let em = self.fb.use_var(self.exec_mask_var);
                let old_c = self.fb.use_var(lc.loop_cont_var);
                let new_c = self.fb.ins().bor(old_c, em);
                self.fb.def_var(lc.loop_cont_var, new_c);
                if let Some(sc) = switch_ctx {
                    let not_em = self.fb.ins().bnot(em);
                    let old_sa = self.fb.use_var(sc.active_var);
                    let new_sa = self.fb.ins().band(old_sa, not_em);
                    self.fb.def_var(sc.active_var, new_sa);
                }
                let z = self.splat_i32(0);
                self.fb.def_var(self.exec_mask_var, z);
                return Ok(());
            }
            if arm_block == lc.merge_label {
                let em = self.fb.use_var(self.exec_mask_var);
                let not_em = self.fb.ins().bnot(em);
                let old_a = self.fb.use_var(lc.loop_active_var);
                let new_a = self.fb.ins().band(old_a, not_em);
                self.fb.def_var(lc.loop_active_var, new_a);
                if let Some(sc) = switch_ctx {
                    let old_sa = self.fb.use_var(sc.active_var);
                    let new_sa = self.fb.ins().band(old_sa, not_em);
                    self.fb.def_var(sc.active_var, new_sa);
                }
                let z = self.splat_i32(0);
                self.fb.def_var(self.exec_mask_var, z);
                return Ok(());
            }
        }
        if Some(arm_block) == stop_target {
            return Ok(());
        }
        if let Some(sc) = switch_ctx {
            if let Some(&fall_var) = sc.target_masks.get(&arm_block) {
                let em = self.fb.use_var(self.exec_mask_var);
                let old_m = self.fb.use_var(fall_var);
                let new_m = self.fb.ins().bor(old_m, em);
                self.fb.def_var(fall_var, new_m);
                let not_em = self.fb.ins().bnot(em);
                let old_a = self.fb.use_var(sc.active_var);
                let new_a = self.fb.ins().band(old_a, not_em);
                self.fb.def_var(sc.active_var, new_a);
                let z = self.splat_i32(0);
                self.fb.def_var(self.exec_mask_var, z);
                return Ok(());
            }
        }
        self.emit_region(arm_block, stop_target, loop_ctx, switch_ctx)
    }

    /// Returns `true` when `arm_lbl` is a single straight-line block exiting directly to
    /// `merge_block` containing only a small sequence of trap-free, lane-independent ALU and
    /// `Function`/`Private` local-variable ops (no calls, divisions, barriers, kills, global
    /// memory ops, derivatives, or `OpPhi`s), making branchless predicated execution in the
    /// caller's Cranelift block both 100% sound and faster than emitting CFG branches.
    fn can_if_convert_selection_arm(
        &self,
        arm_lbl: u32,
        merge_block: u32,
        max_insts: usize,
    ) -> bool {
        if self.has_barrier_coroutine
            || arm_lbl == merge_block
            || self.region_active.contains(&arm_lbl)
        {
            return false;
        }
        let Some(&arm_blk) = self.blocks_by_label.get(&arm_lbl) else {
            return false;
        };
        if arm_blk.merge.is_some()
            || arm_blk.instructions.len() > max_insts
            || !matches!(arm_blk.terminator, BlockTerminator::Branch(t) if t == merge_block)
        {
            return false;
        }
        let mut arm_local_ptrs: HashSet<u32> = HashSet::new();
        let is_safe_local_ptr = |id: u32, local_ptrs: &HashSet<u32>| -> bool {
            if local_ptrs.contains(&id) {
                return true;
            }
            if self.local_vars.contains_key(&id) {
                return !self.local_ptr_bounds.contains_key(&id)
                    && !self
                        .local_var_tys
                        .get(&id)
                        .is_some_and(|&t| self.type_contains_non_bda_ptr(t));
            }
            matches!(
                self.ptrs.get(&id),
                Some(PtrVal::Local {
                    pointee_ty,
                    ptr_bounds: None,
                    ..
                }) if !self.type_contains_non_bda_ptr(*pointee_ty)
            )
        };
        for inst in &arm_blk.instructions {
            match inst.op {
                Op::Nop | Op::Undef => {}
                Op::CopyObject => {
                    if let Some(rt) = inst.result_type {
                        if matches!(self.spv.types.get(&rt), Some(SpirvType::Pointer { .. })) {
                            let Some(&base) = inst.operands.get(2) else {
                                return false;
                            };
                            if !is_safe_local_ptr(base, &arm_local_ptrs) {
                                return false;
                            }
                            if let Some(rid) = inst.result_id {
                                arm_local_ptrs.insert(rid);
                            }
                        }
                    }
                }
                Op::AccessChain | Op::InBoundsAccessChain => {
                    let Some(&base) = inst.operands.get(2) else {
                        return false;
                    };
                    if !is_safe_local_ptr(base, &arm_local_ptrs) {
                        return false;
                    }
                    if let Some(rt) = inst.result_type {
                        if let Some(SpirvType::Pointer { pointee_ty, .. }) = self.spv.types.get(&rt)
                        {
                            if self.type_contains_non_bda_ptr(*pointee_ty) {
                                return false;
                            }
                        }
                    }
                    if let Some(rid) = inst.result_id {
                        arm_local_ptrs.insert(rid);
                    }
                }
                Op::Load => {
                    let Some(&ptr_id) = inst.operands.get(2) else {
                        return false;
                    };
                    // Reject Vulkan Memory Model fences/volatile loads.
                    if inst.operands.get(3).is_some_and(|&m| (m & 0x11) != 0) {
                        return false;
                    }
                    if !is_safe_local_ptr(ptr_id, &arm_local_ptrs) {
                        return false;
                    }
                }
                Op::Store => {
                    let Some(&ptr_id) = inst.operands.first() else {
                        return false;
                    };
                    if inst.operands.get(2).is_some_and(|&m| (m & 0x09) != 0) {
                        return false;
                    }
                    if !is_safe_local_ptr(ptr_id, &arm_local_ptrs) {
                        return false;
                    }
                }
                Op::Bitcast | Op::Select => {
                    if inst.result_type.is_some_and(|rt| {
                        matches!(self.spv.types.get(&rt), Some(SpirvType::Pointer { .. }))
                    }) {
                        return false;
                    }
                }
                Op::FNegate
                | Op::FAdd
                | Op::FSub
                | Op::FMul
                | Op::SNegate
                | Op::IAdd
                | Op::ISub
                | Op::IMul
                | Op::ShiftRightLogical
                | Op::ShiftRightArithmetic
                | Op::ShiftLeftLogical
                | Op::BitwiseOr
                | Op::BitwiseXor
                | Op::BitwiseAnd
                | Op::Not
                | Op::LogicalEqual
                | Op::LogicalNotEqual
                | Op::LogicalOr
                | Op::LogicalAnd
                | Op::LogicalNot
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
                | Op::QuantizeToF16
                | Op::CompositeConstruct
                | Op::CompositeExtract
                | Op::CompositeInsert
                | Op::VectorShuffle
                | Op::VectorTimesScalar
                | Op::MatrixTimesScalar
                | Op::VectorTimesMatrix
                | Op::MatrixTimesVector
                | Op::Dot => {}
                Op::ExtInst => {
                    // Only cheap trap-free, lane-independent GLSL.std.450 ops (no transcendentals,
                    // no sqrt/div, no InterpolateAt*, no Modf/Frexp pointer writes).
                    let ext_set = inst.operands.get(2).copied().unwrap_or(0);
                    let ext_op = inst.operands.get(3).copied().unwrap_or(0);
                    if self.spv.glsl_std_450_id != Some(ext_set)
                        || !matches!(ext_op, 1..=10 | 37..=46 | 48..=50 | 79..=81)
                    {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        true
    }

    pub(super) fn emit_region(
        &mut self,
        start_label: u32,
        stop_label: Option<u32>,
        loop_ctx: Option<LoopCtx>,
        switch_ctx: Option<&SwitchCtx>,
    ) -> Result<(), CompileError> {
        const MAX_REGION_DEPTH: u32 = 128;
        if self.region_depth >= MAX_REGION_DEPTH {
            return Err(CompileError::Unsupported(
                "control-flow region nesting exceeds maximum depth (128)".into(),
            ));
        }
        self.region_depth += 1;
        let mut entered: Vec<u32> = Vec::new();
        let res =
            self.emit_region_inner(start_label, stop_label, loop_ctx, switch_ctx, &mut entered);
        for lbl in entered {
            self.region_active.remove(&lbl);
        }
        self.region_depth -= 1;
        res
    }

    pub(super) fn emit_region_inner(
        &mut self,
        start_label: u32,
        stop_label: Option<u32>,
        loop_ctx: Option<LoopCtx>,
        switch_ctx: Option<&SwitchCtx>,
        entered: &mut Vec<u32>,
    ) -> Result<(), CompileError> {
        let mut cur_label = start_label;
        loop {
            if Some(cur_label) == stop_label {
                return Ok(());
            }
            const MAX_EMITTED_BLOCKS: u32 = 16_384;
            self.emitted_blocks = self.emitted_blocks.saturating_add(1);
            if self.emitted_blocks > MAX_EMITTED_BLOCKS {
                return Err(CompileError::Unsupported(
                    "CFG block emission budget exceeded (possible exponential diamond CFG)".into(),
                ));
            }
            if !self.region_active.insert(cur_label) {
                return Err(CompileError::Unsupported(format!(
                    "unstructured CFG cycle at block %{cur_label}"
                )));
            }
            entered.push(cur_label);
            let &blk = self
                .blocks_by_label
                .get(&cur_label)
                .ok_or_else(|| CompileError::Unsupported(format!("missing block %{cur_label}")))?;

            let is_loop_hdr = matches!(blk.merge, Some(MergeInfo::Loop { .. }));
            if !is_loop_hdr {
                let check_skip = self.call_depth == 0
                    && !self.wave_tex_skip_entry.is_empty()
                    && cur_label == self.wave_tex_entry_label;
                for (inst_idx, inst) in blk.instructions.iter().enumerate() {
                    if inst.op == Op::Phi
                        || (check_skip && self.wave_tex_skip_entry.contains(&inst_idx))
                    {
                        continue;
                    }
                    self.emit_inst(inst)?;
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
                    let bar_start = self.barriers.len();
                    let sync_sel = self.has_cross_strip_subgroup_ops
                        && self
                            .region_has_subgroup_sync(&[*true_block, *false_block], &[merge_block]);
                    let saved_mask = self.fb.use_var(self.exec_mask_var);
                    let cond_v = self.eval_val(*cond_id)?.as_scalar()?;

                    let empty_else = *false_block == merge_block && *true_block != merge_block;
                    let empty_then = *true_block == merge_block && *false_block != merge_block;
                    let arm_is_enclosing_target = |lbl: u32| -> bool {
                        loop_ctx.is_some_and(|lc| lbl == lc.merge_label || lbl == lc.continue_label)
                            || switch_ctx.is_some_and(|sc| {
                                lbl == sc.merge_label || sc.target_masks.contains_key(&lbl)
                            })
                    };
                    let merge_has_phi = self
                        .blocks_by_label
                        .get(&merge_block)
                        .is_some_and(|mb| mb.instructions.first().is_some_and(|i| i.op == Op::Phi));

                    // Tier 1a: Branchless predicated if-conversion for tiny pure 1-arm selections
                    // (0 extra Cranelift blocks — collapses straight-line `if (cond) { x = ...; }`
                    // ladders like 432-stage shader chains into a single basic block!).
                    let single_arm_ifconv = if !sync_sel && (empty_else || empty_then) {
                        let arm_lbl = if empty_else {
                            *true_block
                        } else {
                            *false_block
                        };
                        if !arm_is_enclosing_target(arm_lbl)
                            && self.can_if_convert_selection_arm(arm_lbl, merge_block, 16)
                        {
                            Some((arm_lbl, empty_else))
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    // Tier 1b: Branchless predicated if-conversion for tiny pure 2-arm diamonds
                    // (`if (cond) { ... } else { ... }` with <= 16 total trap-free local/ALU ops).
                    let two_arm_ifconv = !sync_sel
                        && !empty_else
                        && !empty_then
                        && *true_block != *false_block
                        && !arm_is_enclosing_target(*true_block)
                        && !arm_is_enclosing_target(*false_block)
                        && self.can_if_convert_selection_arm(*true_block, merge_block, 12)
                        && self.can_if_convert_selection_arm(*false_block, merge_block, 12)
                        && (self.blocks_by_label[true_block].instructions.len()
                            + self.blocks_by_label[false_block].instructions.len()
                            <= 16);

                    if let Some((arm_lbl, is_then)) = single_arm_ifconv {
                        let arm_mask = if is_then {
                            self.fb.ins().band(saved_mask, cond_v)
                        } else {
                            let not_c = self.fb.ins().bnot(cond_v);
                            self.fb.ins().band(saved_mask, not_c)
                        };
                        if merge_has_phi {
                            let empty_mask = if is_then {
                                let not_c = self.fb.ins().bnot(cond_v);
                                self.fb.ins().band(saved_mask, not_c)
                            } else {
                                self.fb.ins().band(saved_mask, cond_v)
                            };
                            self.fb.def_var(self.exec_mask_var, empty_mask);
                            self.update_target_phis(cur_label, merge_block)?;
                        }
                        self.emitted_blocks = self.emitted_blocks.saturating_add(1);
                        let saved_cf = self.cf_depth;
                        self.cf_depth = saved_cf + 1;
                        self.push_cf_arm();
                        self.fb.def_var(self.exec_mask_var, arm_mask);
                        let &arm_blk = &self.blocks_by_label[&arm_lbl];
                        let mut arm_err = Ok(());
                        for inst in &arm_blk.instructions {
                            if let Err(e) = self.emit_inst(inst) {
                                arm_err = Err(e);
                                break;
                            }
                        }
                        if arm_err.is_ok() && merge_has_phi {
                            arm_err = self.update_target_phis(arm_lbl, merge_block);
                        }
                        self.pop_cf_arm();
                        self.cf_depth = saved_cf;
                        self.fb.def_var(self.exec_mask_var, saved_mask);
                        arm_err?;
                        cur_label = merge_block;
                        continue;
                    }

                    if two_arm_ifconv {
                        let then_mask = self.fb.ins().band(saved_mask, cond_v);
                        let not_cond = self.fb.ins().bnot(cond_v);
                        let else_mask = self.fb.ins().band(saved_mask, not_cond);
                        self.emitted_blocks = self.emitted_blocks.saturating_add(2);
                        let saved_cf = self.cf_depth;
                        self.cf_depth = saved_cf + 1;

                        self.push_cf_arm();
                        self.fb.def_var(self.exec_mask_var, then_mask);
                        let &then_blk = &self.blocks_by_label[true_block];
                        let mut err = Ok(());
                        for inst in &then_blk.instructions {
                            if let Err(e) = self.emit_inst(inst) {
                                err = Err(e);
                                break;
                            }
                        }
                        if err.is_ok() && merge_has_phi {
                            err = self.update_target_phis(*true_block, merge_block);
                        }
                        self.pop_cf_arm();

                        if err.is_ok() {
                            self.push_cf_arm();
                            self.fb.def_var(self.exec_mask_var, else_mask);
                            let &else_blk = &self.blocks_by_label[false_block];
                            for inst in &else_blk.instructions {
                                if let Err(e) = self.emit_inst(inst) {
                                    err = Err(e);
                                    break;
                                }
                            }
                            if err.is_ok() && merge_has_phi {
                                err = self.update_target_phis(*false_block, merge_block);
                            }
                            self.pop_cf_arm();
                        }

                        self.cf_depth = saved_cf;
                        self.fb.def_var(self.exec_mask_var, saved_mask);
                        err?;
                        cur_label = merge_block;
                        continue;
                    }

                    // Tier 2: 2-block empty-arm `Selection` (`if (cond) { ... }` with no `else`,
                    // or inverted): drops `clif_check_else`, `clif_else`, and `else_mask_var`.
                    if !sync_sel && (empty_else || empty_then) {
                        let (saved_mask_var, sm_idx) =
                            self.new_scoped_tracked_var(types::I32X4, saved_mask, bar_start);
                        let (arm_block, arm_mask) = if empty_else {
                            if merge_has_phi {
                                let not_c = self.fb.ins().bnot(cond_v);
                                let empty_m = self.fb.ins().band(saved_mask, not_c);
                                self.fb.def_var(self.exec_mask_var, empty_m);
                                self.update_target_phis(cur_label, merge_block)?;
                            }
                            (*true_block, self.fb.ins().band(saved_mask, cond_v))
                        } else {
                            if merge_has_phi {
                                let empty_m = self.fb.ins().band(saved_mask, cond_v);
                                self.fb.def_var(self.exec_mask_var, empty_m);
                                self.update_target_phis(cur_label, merge_block)?;
                            }
                            let not_c = self.fb.ins().bnot(cond_v);
                            (*false_block, self.fb.ins().band(saved_mask, not_c))
                        };

                        let clif_arm = self.fb.create_block();
                        let clif_merge = self.fb.create_block();
                        let any_arm = self.fb.ins().vany_true(arm_mask);
                        self.fb.ins().brif(any_arm, clif_arm, &[], clif_merge, &[]);

                        self.fb.switch_to_block(clif_arm);
                        self.maybe_seal(clif_arm);
                        self.push_cf_arm();
                        self.fb.def_var(self.exec_mask_var, arm_mask);
                        self.update_target_phis(cur_label, arm_block)?;
                        let saved_cf = self.cf_depth;
                        let saved_early_events = self.early_exit_events;
                        let saved_blen = self.cf_boundary_labels.len();
                        self.cf_boundary_labels.push(merge_block);
                        self.cf_depth = saved_cf + 1;
                        self.emit_branch_arm(arm_block, Some(merge_block), loop_ctx, switch_ctx)?;
                        self.pop_cf_arm();
                        self.cf_depth = saved_cf;
                        self.cf_boundary_labels.truncate(saved_blen);
                        self.fb.ins().jump(clif_merge, &[]);

                        self.fb.switch_to_block(clif_merge);
                        self.maybe_seal(clif_merge);
                        if self.barriers.len() > bar_start {
                            self.live_bar_epoch = self.live_bar_epoch.saturating_add(1);
                        }
                        let alive = self.fb.use_var(self.alive_mask_var);
                        let sm_val = self.fb.use_var(saved_mask_var);
                        let mut restored = self.fb.ins().band(sm_val, alive);
                        if let Some(lc) = loop_ctx {
                            let la = self.fb.use_var(lc.loop_active_var);
                            let lcont = self.fb.use_var(lc.loop_cont_var);
                            let not_cont = self.fb.ins().bnot(lcont);
                            let active_not_cont = self.fb.ins().band(la, not_cont);
                            restored = self.fb.ins().band(restored, active_not_cont);
                        }
                        if let Some(sc) = switch_ctx {
                            let sa = self.fb.use_var(sc.active_var);
                            restored = self.fb.ins().band(restored, sa);
                        }
                        self.fb.def_var(self.exec_mask_var, restored);
                        self.close_scoped_vars(&[sm_idx], bar_start);
                        if self.early_exit_events != saved_early_events {
                            let safe_barrier_exit = !self.has_barrier_coroutine
                                || (!self.has_cross_strip_subgroup_ops
                                    && self.barriers.len() >= self.total_barriers_in_func
                                    && loop_ctx.is_none());
                            if safe_barrier_exit {
                                let exit_target = if self.call_depth == 0 {
                                    self.main_early_exit_blk
                                } else {
                                    self.fn_early_exit_stack.last().copied().flatten()
                                };
                                if let Some(exit_b) = exit_target {
                                    let any_alive = self.fb.ins().vany_true(alive);
                                    let clif_cont = self.fb.create_block();
                                    self.fb.ins().brif(any_alive, clif_cont, &[], exit_b, &[]);
                                    self.fb.switch_to_block(clif_cont);
                                    self.maybe_seal(clif_cont);
                                }
                            }
                        }
                        cur_label = merge_block;
                        continue;
                    }

                    let (saved_mask_var, sm_idx) =
                        self.new_scoped_tracked_var(types::I32X4, saved_mask, bar_start);
                    let then_mask = self.fb.ins().band(saved_mask, cond_v);
                    let not_cond = self.fb.ins().bnot(cond_v);
                    let else_mask = self.fb.ins().band(saved_mask, not_cond);
                    let (else_mask_var, em_idx) =
                        self.new_scoped_tracked_var(types::I32X4, else_mask, bar_start);

                    let clif_then = self.fb.create_block();
                    let clif_check_else = self.fb.create_block();
                    let clif_else = self.fb.create_block();
                    let clif_merge = self.fb.create_block();

                    let (then_mask_var_opt, tm_idx, sg_else_var_opt, sge_idx, any_then) =
                        if sync_sel {
                            let (tmv, tidx) =
                                self.new_scoped_tracked_var(types::I32X4, then_mask, bar_start);
                            let (at, ae) = self.emit_sg_any_pair_sync(then_mask, else_mask);
                            let (aev, aeidx) =
                                self.new_scoped_tracked_var(types::I8, ae, bar_start);
                            (Some(tmv), tidx, Some(aev), aeidx, at)
                        } else {
                            let at = self.fb.ins().vany_true(then_mask);
                            (None, None, None, None, at)
                        };
                    self.fb
                        .ins()
                        .brif(any_then, clif_then, &[], clif_check_else, &[]);

                    self.fb.switch_to_block(clif_then);
                    self.maybe_seal(clif_then);
                    self.push_cf_arm();
                    let tm_val = match then_mask_var_opt {
                        Some(tmv) => self.fb.use_var(tmv),
                        None => then_mask,
                    };
                    self.fb.def_var(self.exec_mask_var, tm_val);
                    self.update_target_phis(cur_label, *true_block)?;
                    let saved_cf = self.cf_depth;
                    let saved_early_events = self.early_exit_events;
                    let saved_blen = self.cf_boundary_labels.len();
                    self.cf_boundary_labels.push(merge_block);
                    self.cf_depth = saved_cf + 1;
                    self.emit_branch_arm(*true_block, Some(merge_block), loop_ctx, switch_ctx)?;
                    self.pop_cf_arm();
                    self.fb.ins().jump(clif_check_else, &[]);

                    self.fb.switch_to_block(clif_check_else);
                    self.maybe_seal(clif_check_else);
                    let any_else = match sg_else_var_opt {
                        Some(aev) => self.fb.use_var(aev),
                        None => {
                            let em_chk = self.fb.use_var(else_mask_var);
                            self.fb.ins().vany_true(em_chk)
                        }
                    };
                    self.fb
                        .ins()
                        .brif(any_else, clif_else, &[], clif_merge, &[]);

                    self.fb.switch_to_block(clif_else);
                    self.maybe_seal(clif_else);
                    self.push_cf_arm();
                    let em_val = self.fb.use_var(else_mask_var);
                    self.fb.def_var(self.exec_mask_var, em_val);
                    self.update_target_phis(cur_label, *false_block)?;
                    self.emit_branch_arm(*false_block, Some(merge_block), loop_ctx, switch_ctx)?;
                    self.pop_cf_arm();
                    self.cf_depth = saved_cf;
                    self.cf_boundary_labels.truncate(saved_blen);
                    self.fb.ins().jump(clif_merge, &[]);

                    self.fb.switch_to_block(clif_merge);
                    self.maybe_seal(clif_merge);
                    if self.barriers.len() > bar_start {
                        self.live_bar_epoch = self.live_bar_epoch.saturating_add(1);
                    }
                    let alive = self.fb.use_var(self.alive_mask_var);
                    let sm_val = self.fb.use_var(saved_mask_var);
                    let mut restored = self.fb.ins().band(sm_val, alive);
                    if let Some(lc) = loop_ctx {
                        let la = self.fb.use_var(lc.loop_active_var);
                        let lcont = self.fb.use_var(lc.loop_cont_var);
                        let not_cont = self.fb.ins().bnot(lcont);
                        let active_not_cont = self.fb.ins().band(la, not_cont);
                        restored = self.fb.ins().band(restored, active_not_cont);
                    }
                    if let Some(sc) = switch_ctx {
                        let sa = self.fb.use_var(sc.active_var);
                        restored = self.fb.ins().band(restored, sa);
                    }
                    self.fb.def_var(self.exec_mask_var, restored);
                    self.close_scoped_vars(&[sm_idx, em_idx, tm_idx, sge_idx], bar_start);
                    // Short-circuit immediately to strip/function epilogue whenever ALL 4 lanes
                    // in this strip have returned or discarded (e.g. SSAO early-out / update_lightmap / alpha-test)!
                    if self.early_exit_events != saved_early_events {
                        let safe_barrier_exit = !self.has_barrier_coroutine
                            || (!self.has_cross_strip_subgroup_ops
                                && self.barriers.len() >= self.total_barriers_in_func
                                && loop_ctx.is_none());
                        if safe_barrier_exit {
                            let exit_target = if self.call_depth == 0 {
                                self.main_early_exit_blk
                            } else {
                                self.fn_early_exit_stack.last().copied().flatten()
                            };
                            if let Some(exit_b) = exit_target {
                                let any_alive = self.fb.ins().vany_true(alive);
                                let clif_cont = self.fb.create_block();
                                self.fb.ins().brif(any_alive, clif_cont, &[], exit_b, &[]);
                                self.fb.switch_to_block(clif_cont);
                                self.maybe_seal(clif_cont);
                            }
                        }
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
                    let bar_start = self.barriers.len();
                    let saved_mask = self.fb.use_var(self.exec_mask_var);
                    let (saved_mask_var, sm_idx) =
                        self.new_scoped_tracked_var(types::I32X4, saved_mask, bar_start);
                    let sel_comps = self.eval_val(*selector_id)?.as_components();
                    let sel_is_i64 = sel_comps.len() == 4
                        && self.fb.func.dfg.value_type(sel_comps[0]) == types::I64;
                    if !sel_is_i64
                        && (sel_comps.is_empty()
                            || self.fb.func.dfg.value_type(sel_comps[0]) != types::I32X4)
                    {
                        return Err(CompileError::Unsupported(
                            "OpSwitch selector must be a 32-bit or 64-bit integer scalar".into(),
                        ));
                    }

                    // Compute per-target initial lane masks + default mask.
                    let mut matched_any = self.splat_i32(0);
                    let mut merge_direct_mask = self.splat_i32(0);
                    let mut unique_order: Vec<u32> = Vec::new();
                    let mut init_masks: HashMap<u32, Value> = HashMap::new();
                    let mut add_target = |tgt: u32, m: Value, fb: &mut FunctionBuilder<'a>| {
                        if let Some(prev) = init_masks.get_mut(&tgt) {
                            *prev = fb.ins().bor(*prev, m);
                        } else {
                            unique_order.push(tgt);
                            init_masks.insert(tgt, m);
                        }
                    };
                    for &(lit, tgt) in targets {
                        let eq = if sel_is_i64 {
                            let lit_v = self.fb.ins().iconst(types::I64, lit as i64);
                            let mut lane_m = self.splat_i32(0);
                            let neg1 = self.fb.ins().iconst(types::I32, -1);
                            let zero32 = self.fb.ins().iconst(types::I32, 0);
                            for lane in 0..4u8 {
                                let c = self.fb.ins().icmp(
                                    IntCC::Equal,
                                    sel_comps[lane as usize],
                                    lit_v,
                                );
                                let lv = self.fb.ins().select(c, neg1, zero32);
                                lane_m = self.fb.ins().insertlane(lane_m, lv, lane);
                            }
                            lane_m
                        } else {
                            let lit_v = self.splat_i32(lit as i32);
                            self.fb.ins().icmp(IntCC::Equal, sel_comps[0], lit_v)
                        };
                        let m = self.fb.ins().band(saved_mask, eq);
                        matched_any = self.fb.ins().bor(matched_any, m);
                        if tgt == merge_block {
                            merge_direct_mask = self.fb.ins().bor(merge_direct_mask, m);
                        } else {
                            add_target(tgt, m, &mut self.fb);
                        }
                    }
                    let not_matched = self.fb.ins().bnot(matched_any);
                    let def_m = self.fb.ins().band(saved_mask, not_matched);
                    if *default_block == merge_block {
                        merge_direct_mask = self.fb.ins().bor(merge_direct_mask, def_m);
                    } else {
                        add_target(*default_block, def_m, &mut self.fb);
                    }

                    // Update any merge_block OpPhis for lanes jumping straight to merge_block.
                    if targets.iter().any(|&(_, t)| t == merge_block)
                        || *default_block == merge_block
                    {
                        self.fb.def_var(self.exec_mask_var, merge_direct_mask);
                        self.update_target_phis(cur_label, merge_block)?;
                    }

                    // Order targets topologically with respect to case fallthrough edges.
                    let target_set: std::collections::HashSet<u32> =
                        unique_order.iter().copied().collect();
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
                    let mut emitted_set: std::collections::HashSet<u32> =
                        std::collections::HashSet::new();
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

                    let sync_sw = self.has_cross_strip_subgroup_ops
                        && self.region_has_subgroup_sync(&ordered, &[merge_block]);
                    let mut sw_scoped_idxs: Vec<Option<usize>> =
                        Vec::with_capacity(ordered.len() * 2 + 2);
                    sw_scoped_idxs.push(sm_idx);
                    let mut target_masks: HashMap<u32, Variable> = HashMap::new();
                    let mut init_mask_vars: HashMap<u32, Variable> = HashMap::new();
                    for &t in &ordered {
                        let init_v = init_masks[&t];
                        let (tv, tidx) =
                            self.new_scoped_tracked_var(types::I32X4, init_v, bar_start);
                        target_masks.insert(t, tv);
                        sw_scoped_idxs.push(tidx);
                        if self.has_barrier_coroutine {
                            let (iv, iidx) =
                                self.new_scoped_tracked_var(types::I32X4, init_v, bar_start);
                            init_mask_vars.insert(t, iv);
                            sw_scoped_idxs.push(iidx);
                        }
                    }
                    let z_init = self.splat_i32(0);
                    let (sw_active_var, sw_idx) =
                        self.new_scoped_tracked_var(types::I32X4, z_init, bar_start);
                    sw_scoped_idxs.push(sw_idx);
                    let inner_sw = SwitchCtx {
                        merge_label: merge_block,
                        active_var: sw_active_var,
                        target_masks,
                    };

                    let saved_cf = self.cf_depth;
                    self.cf_depth = saved_cf + 1;
                    for &tgt in &ordered {
                        let m_var = inner_sw.target_masks[&tgt];
                        let m_val = self.fb.use_var(m_var);
                        let any = if sync_sw {
                            self.emit_sg_any_sync(m_val)
                        } else {
                            self.fb.ins().vany_true(m_val)
                        };
                        let clif_case = self.fb.create_block();
                        let clif_next = self.fb.create_block();
                        self.fb.ins().brif(any, clif_case, &[], clif_next, &[]);

                        self.fb.switch_to_block(clif_case);
                        self.maybe_seal(clif_case);
                        self.push_cf_arm();
                        // Update `OpPhi` entries from `cur_label` using ONLY the direct-entry
                        // mask `init_masks[&tgt]` so lanes that fell through from a previous case
                        // keep their fallthrough phi values instead of being overwritten!
                        let direct_m = match init_mask_vars.get(&tgt) {
                            Some(&iv) => self.fb.use_var(iv),
                            None => init_masks[&tgt],
                        };
                        self.fb.def_var(self.exec_mask_var, direct_m);
                        self.update_target_phis(cur_label, tgt)?;
                        let cm = self.fb.use_var(m_var);
                        self.fb.def_var(self.exec_mask_var, cm);
                        self.fb.def_var(inner_sw.active_var, cm);
                        let saved_blen = self.cf_boundary_labels.len();
                        self.cf_boundary_labels.push(merge_block);
                        for &other in &ordered {
                            if other != tgt {
                                self.cf_boundary_labels.push(other);
                            }
                        }
                        self.emit_region(tgt, Some(merge_block), loop_ctx, Some(&inner_sw))?;
                        self.pop_cf_arm();
                        self.cf_boundary_labels.truncate(saved_blen);
                        self.fb.ins().jump(clif_next, &[]);

                        self.fb.switch_to_block(clif_next);
                        self.maybe_seal(clif_next);
                    }
                    self.cf_depth = saved_cf;
                    if self.barriers.len() > bar_start {
                        self.live_bar_epoch = self.live_bar_epoch.saturating_add(1);
                    }

                    let alive = self.fb.use_var(self.alive_mask_var);
                    let sm_val = self.fb.use_var(saved_mask_var);
                    let mut restored = self.fb.ins().band(sm_val, alive);
                    if let Some(lc) = loop_ctx {
                        let la = self.fb.use_var(lc.loop_active_var);
                        let lcont = self.fb.use_var(lc.loop_cont_var);
                        let not_cont = self.fb.ins().bnot(lcont);
                        let active_not_cont = self.fb.ins().band(la, not_cont);
                        restored = self.fb.ins().band(restored, active_not_cont);
                    }
                    if let Some(sc) = switch_ctx {
                        let sa = self.fb.use_var(sc.active_var);
                        restored = self.fb.ins().band(restored, sa);
                    }
                    self.fb.def_var(self.exec_mask_var, restored);
                    self.close_scoped_vars(&sw_scoped_idxs, bar_start);
                    cur_label = merge_block;
                }

                (
                    Some(MergeInfo::Loop {
                        merge_block,
                        continue_block,
                    }),
                    term,
                ) => {
                    // Only the outermost loop declares them: an inner loop is entered again on
                    // every outer iteration, and would reset the reads of lanes that already left.
                    let is_outermost_loop = self.outer_loop_pre_init_vars.is_none();
                    let clock_reads = if loop_ctx.is_none() {
                        self.declare_loop_clock_reads(cur_label, merge_block)
                    } else {
                        Vec::new()
                    };
                    if is_outermost_loop {
                        self.outer_loop_pre_init_vars = Some(clock_reads);
                    } else if let Some(outer_vars) = self.outer_loop_pre_init_vars.as_mut() {
                        outer_vars.extend(clock_reads);
                    }
                    let bar_start = self.barriers.len();
                    let sync_loop = self.has_cross_strip_subgroup_ops
                        && self.region_has_subgroup_sync(&[cur_label], &[merge_block]);
                    let outer_mask = self.fb.use_var(self.exec_mask_var);
                    let (outer_mask_var, om_idx) =
                        self.new_scoped_tracked_var(types::I32X4, outer_mask, bar_start);
                    let (loop_active_var, la_idx) =
                        self.new_scoped_tracked_var(types::I32X4, outer_mask, bar_start);
                    let zero_m = self.splat_i32(0);
                    let (loop_cont_var, lc_idx) =
                        self.new_scoped_tracked_var(types::I32X4, zero_m, bar_start);
                    let (cont_alive_var, ca_idx) = if sync_loop {
                        let (v, idx) = self.new_scoped_tracked_var(types::I32X4, zero_m, bar_start);
                        (Some(v), idx)
                    } else {
                        (None, None)
                    };
                    let sync_hdr_exit = sync_loop
                        && self.region_can_exit_or_return(continue_block, cur_label, merge_block);
                    let (hdr_mask_var, hm_idx) = if sync_hdr_exit {
                        let (v, idx) = self.new_scoped_tracked_var(types::I32X4, zero_m, bar_start);
                        (Some(v), idx)
                    } else {
                        (None, None)
                    };

                    let inner_ctx = LoopCtx {
                        header_label: cur_label,
                        merge_label: merge_block,
                        continue_label: continue_block,
                        loop_active_var,
                        loop_cont_var,
                    };

                    let pre_init_blk = self.fb.create_block();
                    let pre_guard_blk = self.fb.create_block();
                    let clif_hdr = self.fb.create_block();
                    let clif_body = self.fb.create_block();
                    let clif_hdr_term = self.fb.create_block();
                    let clif_cont = self.fb.create_block();
                    let clif_cont_exec = self.fb.create_block();
                    let clif_merge = self.fb.create_block();

                    // Jump to `pre_init_blk` (left unvisited until after `hdr_blk.instructions`
                    // finishes emitting in `clif_body`) so every Cranelift `Variable` declared
                    // by `hdr_blk.instructions` can be zero-initialized before `pre_guard_blk`
                    // while keeping every block properly filled before `switch_to_block`.
                    self.fb.ins().jump(pre_init_blk, &[]);
                    self.maybe_seal(pre_init_blk);

                    // Pre-header guard keeps `clif_merge` out of `clif_hdr`'s domtree children
                    // so Cranelift egraph LICM stays active inside every SPIR-V loop!
                    self.fb.switch_to_block(pre_guard_blk);
                    let init_alive = self.fb.use_var(self.alive_mask_var);
                    let init_mask = self.fb.ins().band(outer_mask, init_alive);
                    let init_any = if sync_loop {
                        self.emit_sg_any_sync(init_mask)
                    } else {
                        self.fb.ins().vany_true(init_mask)
                    };
                    self.fb.ins().brif(init_any, clif_hdr, &[], clif_merge, &[]);

                    self.fb.switch_to_block(clif_hdr);
                    let la = self.fb.use_var(loop_active_var);
                    let alive = self.fb.use_var(self.alive_mask_var);
                    let cur_loop_mask = self.fb.ins().band(la, alive);
                    if let Some(hmv) = hdr_mask_var {
                        // `continue_block` can branch to `merge_block` or `OpReturn`
                        // (e.g. `do { ... } while (cond)`), so `cur_loop_mask` may become 0
                        // on the back-edge; sync across the subgroup to avoid a phantom
                        // extra body iteration with `exec_mask == 0`.
                        self.fb.def_var(hmv, cur_loop_mask);
                        let any_active = self.emit_sg_any_sync(cur_loop_mask);
                        self.fb
                            .ins()
                            .brif(any_active, clif_body, &[], clif_merge, &[]);
                    } else if sync_loop {
                        self.fb.ins().jump(clif_body, &[]);
                    } else {
                        let any_active = self.fb.ins().vany_true(cur_loop_mask);
                        self.fb
                            .ins()
                            .brif(any_active, clif_body, &[], clif_merge, &[]);
                    }

                    self.fb.switch_to_block(clif_body);
                    self.maybe_seal(clif_body);
                    if self.cur_func_has_barriers {
                        self.live_bar_epoch = self.live_bar_epoch.saturating_add(1);
                    }
                    self.push_cf_arm();
                    let body_loop_mask = match hdr_mask_var {
                        Some(hmv) => self.fb.use_var(hmv),
                        None => cur_loop_mask,
                    };
                    self.fb.def_var(self.exec_mask_var, body_loop_mask);
                    let z = self.splat_i32(0);
                    self.fb.def_var(loop_cont_var, z);

                    // Enter loop cf_depth BEFORE emitting header instructions inside `clif_body`:
                    // `clif_body` does not dominate `clif_merge`, and iteration 2+ runs with a
                    // potentially divergent `exec_mask_var`, so header varying pulls must not
                    // populate `fs_strip_varying_cache` and header stores must stay lane-masked.
                    let saved_cf = self.cf_depth;
                    let saved_blen = self.cf_boundary_labels.len();
                    self.cf_boundary_labels.push(merge_block);
                    self.cf_boundary_labels.push(continue_block);
                    self.cf_depth = saved_cf + 1;

                    // Emit the loop header's non-Phi instructions ONCE here inside `clif_body`
                    // (only when at least one lane is active in the loop), deferring zero-init of
                    // newly declared Cranelift variables to the outermost enclosing loop's
                    // `pre_init_blk` so `clif_merge` stays strictly dominated and nested inner
                    // loops never wipe exited outer lanes on outer iteration 2+.
                    {
                        let check_skip = self.call_depth == 0
                            && !self.wave_tex_skip_entry.is_empty()
                            && cur_label == self.wave_tex_entry_label;
                        self.hdr_var_recording.push(Vec::new());
                        let mut hdr_err = Ok(());
                        for (inst_idx, inst) in blk.instructions.iter().enumerate() {
                            if inst.op == Op::Phi
                                || (check_skip && self.wave_tex_skip_entry.contains(&inst_idx))
                            {
                                continue;
                            }
                            if let Err(e) = self.emit_inst(inst) {
                                hdr_err = Err(e);
                                break;
                            }
                        }
                        let hdr_new_vars = self.hdr_var_recording.pop().unwrap_or_default();
                        hdr_err?;
                        if let Some(outer_vars) = self.outer_loop_pre_init_vars.as_mut() {
                            outer_vars.extend(hdr_new_vars);
                        }
                        self.fb.ins().jump(clif_hdr_term, &[]);
                        if !is_outermost_loop {
                            self.fb.switch_to_block(pre_init_blk);
                            self.fb.ins().jump(pre_guard_blk, &[]);
                            self.maybe_seal(pre_guard_blk);
                        }
                        self.fb.switch_to_block(clif_hdr_term);
                        self.maybe_seal(clif_hdr_term);
                    }

                    match term {
                        BlockTerminator::Branch(target) => {
                            self.update_target_phis(cur_label, *target)?;
                            if *target == continue_block {
                                let em = self.fb.use_var(self.exec_mask_var);
                                let old_c = self.fb.use_var(inner_ctx.loop_cont_var);
                                let new_c = self.fb.ins().bor(old_c, em);
                                self.fb.def_var(inner_ctx.loop_cont_var, new_c);
                            } else if *target == merge_block {
                                let em = self.fb.use_var(self.exec_mask_var);
                                let not_em = self.fb.ins().bnot(em);
                                let old_a = self.fb.use_var(inner_ctx.loop_active_var);
                                let new_a = self.fb.ins().band(old_a, not_em);
                                self.fb.def_var(inner_ctx.loop_active_var, new_a);
                            } else {
                                self.push_cf_arm();
                                self.emit_region(
                                    *target,
                                    Some(merge_block),
                                    Some(inner_ctx),
                                    None,
                                )?;
                                self.pop_cf_arm();
                            }
                        }
                        BlockTerminator::BranchConditional {
                            cond_id,
                            true_block,
                            false_block,
                        } => {
                            if *true_block == merge_block || *false_block == merge_block {
                                self.emit_loop_branch(
                                    cur_label,
                                    *cond_id,
                                    *true_block,
                                    *false_block,
                                    inner_ctx,
                                    None,
                                )?;
                            } else if *true_block == *false_block {
                                let _ = self.eval_val(*cond_id)?;
                                self.update_target_phis(cur_label, *true_block)?;
                                self.push_cf_arm();
                                self.emit_branch_arm(
                                    *true_block,
                                    Some(merge_block),
                                    Some(inner_ctx),
                                    None,
                                )?;
                                self.pop_cf_arm();
                            } else {
                                let arm_bar_start = self.barriers.len();
                                let saved_m = self.fb.use_var(self.exec_mask_var);
                                let cond_v = self.eval_val(*cond_id)?.as_scalar()?;
                                let then_m = self.fb.ins().band(saved_m, cond_v);
                                let not_c = self.fb.ins().bnot(cond_v);
                                let else_m = self.fb.ins().band(saved_m, not_c);
                                let (else_m_var, em_idx) = self.new_scoped_tracked_var(
                                    types::I32X4,
                                    else_m,
                                    arm_bar_start,
                                );
                                let clif_then = self.fb.create_block();
                                let clif_chk_else = self.fb.create_block();
                                let clif_else = self.fb.create_block();
                                let clif_done = self.fb.create_block();
                                let sync_arm = sync_loop
                                    && self.region_has_subgroup_sync(
                                        &[*true_block, *false_block],
                                        &[merge_block, continue_block, cur_label],
                                    );
                                let (then_m_var_opt, tm_idx, sg_else_var_opt, sge_idx, any_then) =
                                    if sync_arm {
                                        let (tmv, tidx) = self.new_scoped_tracked_var(
                                            types::I32X4,
                                            then_m,
                                            arm_bar_start,
                                        );
                                        let (at, ae) = self.emit_sg_any_pair_sync(then_m, else_m);
                                        let (aev, aeidx) = self.new_scoped_tracked_var(
                                            types::I8,
                                            ae,
                                            arm_bar_start,
                                        );
                                        (Some(tmv), tidx, Some(aev), aeidx, at)
                                    } else {
                                        let at = self.fb.ins().vany_true(then_m);
                                        (None, None, None, None, at)
                                    };
                                self.fb
                                    .ins()
                                    .brif(any_then, clif_then, &[], clif_chk_else, &[]);

                                self.fb.switch_to_block(clif_then);
                                self.maybe_seal(clif_then);
                                self.push_cf_arm();
                                let tm_val = match then_m_var_opt {
                                    Some(tmv) => self.fb.use_var(tmv),
                                    None => then_m,
                                };
                                self.fb.def_var(self.exec_mask_var, tm_val);
                                self.update_target_phis(cur_label, *true_block)?;
                                self.emit_branch_arm(
                                    *true_block,
                                    Some(merge_block),
                                    Some(inner_ctx),
                                    None,
                                )?;
                                self.pop_cf_arm();
                                self.fb.ins().jump(clif_chk_else, &[]);

                                self.fb.switch_to_block(clif_chk_else);
                                self.maybe_seal(clif_chk_else);
                                let any_else = match sg_else_var_opt {
                                    Some(aev) => self.fb.use_var(aev),
                                    None => {
                                        let em_chk = self.fb.use_var(else_m_var);
                                        self.fb.ins().vany_true(em_chk)
                                    }
                                };
                                self.fb.ins().brif(any_else, clif_else, &[], clif_done, &[]);

                                self.fb.switch_to_block(clif_else);
                                self.maybe_seal(clif_else);
                                self.push_cf_arm();
                                let em_val = self.fb.use_var(else_m_var);
                                self.fb.def_var(self.exec_mask_var, em_val);
                                self.update_target_phis(cur_label, *false_block)?;
                                self.emit_branch_arm(
                                    *false_block,
                                    Some(merge_block),
                                    Some(inner_ctx),
                                    None,
                                )?;
                                self.pop_cf_arm();
                                self.fb.ins().jump(clif_done, &[]);

                                self.fb.switch_to_block(clif_done);
                                self.maybe_seal(clif_done);
                                self.close_scoped_vars(&[em_idx, tm_idx, sge_idx], arm_bar_start);
                            }
                        }
                        _ => {
                            return Err(CompileError::Unsupported(format!(
                                "unsupported loop header terminator in %{cur_label}"
                            )));
                        }
                    }
                    self.fb.ins().jump(clif_cont, &[]);

                    self.fb.switch_to_block(clif_cont);
                    self.maybe_seal(clif_cont);
                    let cont_m = self.fb.use_var(loop_cont_var);
                    let alive2 = self.fb.use_var(self.alive_mask_var);
                    let cont_alive = self.fb.ins().band(cont_m, alive2);
                    #[cfg(feature = "hardened")]
                    let any_cont = {
                        let f_cur = self.fb.use_var(self.loop_fuel_var);
                        let f_next = self.fb.ins().iadd_imm_s(f_cur, -1);
                        self.fb.def_var(self.loop_fuel_var, f_next);
                        if let Some(cav) = cont_alive_var {
                            // Synchronize `(any(cont_alive) && !any(f_next <= 0))` across
                            // all strips in lockstep so per-strip fuel differences from earlier
                            // divergent loops can never split strips across a `sync_loop` exit.
                            self.fb.def_var(cav, cont_alive);
                            let out_of_fuel =
                                self.fb
                                    .ins()
                                    .icmp_imm_s(IntCC::SignedLessThanOrEqual, f_next, 0);
                            let neg1 = self.fb.ins().iconst(types::I32, -1);
                            let zero = self.fb.ins().iconst(types::I32, 0);
                            let oof_s = self.fb.ins().select(out_of_fuel, neg1, zero);
                            let oof_v = self.fb.ins().splat(types::I32X4, oof_s);
                            let (any_c, any_oof) = self.emit_sg_any_pair_sync(cont_alive, oof_v);
                            let all_have_fuel = self.fb.ins().icmp_imm_u(IntCC::Equal, any_oof, 0);
                            self.fb.ins().band(any_c, all_have_fuel)
                        } else {
                            let any_c = self.fb.ins().vany_true(cont_alive);
                            let has_fuel =
                                self.fb
                                    .ins()
                                    .icmp_imm_s(IntCC::SignedGreaterThan, f_next, 0);
                            self.fb.ins().band(any_c, has_fuel)
                        }
                    };
                    #[cfg(not(feature = "hardened"))]
                    let any_cont = if let Some(cav) = cont_alive_var {
                        self.fb.def_var(cav, cont_alive);
                        self.emit_sg_any_sync(cont_alive)
                    } else {
                        self.fb.ins().vany_true(cont_alive)
                    };
                    self.fb
                        .ins()
                        .brif(any_cont, clif_cont_exec, &[], clif_merge, &[]);

                    self.fb.switch_to_block(clif_cont_exec);
                    self.maybe_seal(clif_cont_exec);
                    let ca_val = match cont_alive_var {
                        Some(cav) => self.fb.use_var(cav),
                        None => cont_alive,
                    };
                    self.fb.def_var(self.exec_mask_var, ca_val);
                    let z_cont = self.splat_i32(0);
                    self.fb.def_var(loop_cont_var, z_cont);
                    if continue_block != cur_label {
                        self.push_cf_arm();
                        self.cf_boundary_labels.truncate(saved_blen);
                        self.cf_boundary_labels.push(merge_block);
                        self.cf_boundary_labels.push(cur_label);
                        self.emit_region(continue_block, Some(cur_label), Some(inner_ctx), None)?;
                        self.pop_cf_arm();
                    }
                    self.cf_boundary_labels.truncate(saved_blen);
                    self.pop_cf_arm();
                    self.cf_depth = saved_cf;
                    self.fb.ins().jump(clif_hdr, &[]);
                    if is_outermost_loop {
                        let pre_init_vars =
                            self.outer_loop_pre_init_vars.take().unwrap_or_default();
                        self.fb.switch_to_block(pre_init_blk);
                        for (var, vty) in pre_init_vars {
                            let zv = self.zero_vec(vty);
                            self.fb.def_var(var, zv);
                            self.record_var_def(var);
                        }
                        self.fb.ins().jump(pre_guard_blk, &[]);
                        self.maybe_seal(pre_guard_blk);
                    }
                    self.maybe_seal(clif_hdr);

                    self.fb.switch_to_block(clif_merge);
                    self.maybe_seal(clif_merge);
                    if self.barriers.len() > bar_start {
                        self.live_bar_epoch = self.live_bar_epoch.saturating_add(1);
                    }
                    let alive3 = self.fb.use_var(self.alive_mask_var);
                    let om_val = self.fb.use_var(outer_mask_var);
                    let mut restored = self.fb.ins().band(om_val, alive3);
                    if let Some(sc) = switch_ctx {
                        let sa = self.fb.use_var(sc.active_var);
                        restored = self.fb.ins().band(restored, sa);
                    }
                    self.fb.def_var(self.exec_mask_var, restored);
                    self.close_scoped_vars(&[om_idx, la_idx, lc_idx, ca_idx, hm_idx], bar_start);
                    cur_label = merge_block;
                }

                (None, BlockTerminator::Branch(target)) => {
                    self.update_target_phis(cur_label, *target)?;
                    if let Some(sc) = switch_ctx {
                        if *target == sc.merge_label {
                            let em = self.fb.use_var(self.exec_mask_var);
                            let not_em = self.fb.ins().bnot(em);
                            let old_a = self.fb.use_var(sc.active_var);
                            let new_a = self.fb.ins().band(old_a, not_em);
                            self.fb.def_var(sc.active_var, new_a);
                            let z = self.splat_i32(0);
                            self.fb.def_var(self.exec_mask_var, z);
                            return Ok(());
                        }
                    }
                    if let Some(lc) = loop_ctx {
                        if *target == lc.continue_label {
                            let em = self.fb.use_var(self.exec_mask_var);
                            let old_c = self.fb.use_var(lc.loop_cont_var);
                            let new_c = self.fb.ins().bor(old_c, em);
                            self.fb.def_var(lc.loop_cont_var, new_c);
                            if let Some(sc) = switch_ctx {
                                let not_em = self.fb.ins().bnot(em);
                                let old_sa = self.fb.use_var(sc.active_var);
                                let new_sa = self.fb.ins().band(old_sa, not_em);
                                self.fb.def_var(sc.active_var, new_sa);
                            }
                            let z = self.splat_i32(0);
                            self.fb.def_var(self.exec_mask_var, z);
                            return Ok(());
                        }
                        if *target == lc.merge_label {
                            let em = self.fb.use_var(self.exec_mask_var);
                            let not_em = self.fb.ins().bnot(em);
                            let old_a = self.fb.use_var(lc.loop_active_var);
                            let new_a = self.fb.ins().band(old_a, not_em);
                            self.fb.def_var(lc.loop_active_var, new_a);
                            if let Some(sc) = switch_ctx {
                                let old_sa = self.fb.use_var(sc.active_var);
                                let new_sa = self.fb.ins().band(old_sa, not_em);
                                self.fb.def_var(sc.active_var, new_sa);
                            }
                            let z = self.splat_i32(0);
                            self.fb.def_var(self.exec_mask_var, z);
                            return Ok(());
                        }
                    }
                    if Some(*target) == stop_label {
                        return Ok(());
                    }
                    if let Some(sc) = switch_ctx {
                        if let Some(&fall_var) = sc.target_masks.get(target) {
                            let em = self.fb.use_var(self.exec_mask_var);
                            let old_m = self.fb.use_var(fall_var);
                            let new_m = self.fb.ins().bor(old_m, em);
                            self.fb.def_var(fall_var, new_m);
                            let not_em = self.fb.ins().bnot(em);
                            let old_a = self.fb.use_var(sc.active_var);
                            let new_a = self.fb.ins().band(old_a, not_em);
                            self.fb.def_var(sc.active_var, new_a);
                            let z = self.splat_i32(0);
                            self.fb.def_var(self.exec_mask_var, z);
                            return Ok(());
                        }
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
                    let is_loop_exit_branch = loop_ctx.is_some_and(|lc| {
                        *true_block == lc.merge_label || *false_block == lc.merge_label
                    });
                    if is_loop_exit_branch {
                        self.emit_loop_branch(
                            cur_label,
                            *cond_id,
                            *true_block,
                            *false_block,
                            loop_ctx.unwrap(),
                            switch_ctx,
                        )?;
                        return Ok(());
                    }
                    let is_loop_cont_branch = loop_ctx.is_some_and(|lc| {
                        *true_block == lc.continue_label || *false_block == lc.continue_label
                    });
                    if is_loop_cont_branch {
                        let lc = loop_ctx.unwrap();
                        let cur_mask = self.fb.use_var(self.exec_mask_var);
                        let cond_v = self.eval_val(*cond_id)?.as_scalar()?;
                        let (body_blk, body_mask, cont_mask) = if *true_block == lc.continue_label {
                            let not_c = self.fb.ins().bnot(cond_v);
                            (
                                *false_block,
                                self.fb.ins().band(cur_mask, not_c),
                                self.fb.ins().band(cur_mask, cond_v),
                            )
                        } else {
                            let not_c = self.fb.ins().bnot(cond_v);
                            (
                                *true_block,
                                self.fb.ins().band(cur_mask, cond_v),
                                self.fb.ins().band(cur_mask, not_c),
                            )
                        };
                        let bar_start = self.barriers.len();
                        let (body_mask_var, bm_idx) =
                            self.new_scoped_tracked_var(types::I32X4, body_mask, bar_start);
                        // Update continue block OpPhis and mark continuing lanes.
                        self.fb.def_var(self.exec_mask_var, cont_mask);
                        self.update_target_phis(cur_label, lc.continue_label)?;
                        let old_c = self.fb.use_var(lc.loop_cont_var);
                        let new_c = self.fb.ins().bor(old_c, cont_mask);
                        self.fb.def_var(lc.loop_cont_var, new_c);

                        let clif_body = self.fb.create_block();
                        let clif_done = self.fb.create_block();
                        let sync_body = self.has_cross_strip_subgroup_ops
                            && self.region_has_subgroup_sync(
                                &[body_blk],
                                &[lc.merge_label, lc.continue_label, lc.header_label],
                            );
                        let any_body = if sync_body {
                            self.emit_sg_any_sync(body_mask)
                        } else {
                            self.fb.ins().vany_true(body_mask)
                        };
                        self.fb.ins().brif(any_body, clif_body, &[], clif_done, &[]);

                        self.fb.switch_to_block(clif_body);
                        self.maybe_seal(clif_body);
                        self.push_cf_arm();
                        let bm = self.fb.use_var(body_mask_var);
                        self.fb.def_var(self.exec_mask_var, bm);
                        self.update_target_phis(cur_label, body_blk)?;
                        let saved_cf = self.cf_depth;
                        self.cf_depth = saved_cf + 1;
                        self.emit_branch_arm(body_blk, stop_label, loop_ctx, switch_ctx)?;
                        self.pop_cf_arm();
                        self.cf_depth = saved_cf;
                        self.fb.ins().jump(clif_done, &[]);

                        self.fb.switch_to_block(clif_done);
                        self.maybe_seal(clif_done);
                        let z = self.splat_i32(0);
                        self.fb.def_var(self.exec_mask_var, z);
                        self.close_scoped_vars(&[bm_idx], bar_start);
                        return Ok(());
                    }
                    // Structured selection exit without OpSelectionMerge (e.g. one arm branches
                    // to the enclosing selection's merge block / stop_label and the other
                    // terminates with OpKill / OpTerminateInvocation / OpReturn).
                    let bar_start = self.barriers.len();
                    let sync_sel = self.has_cross_strip_subgroup_ops
                        && self.region_has_subgroup_sync(&[*true_block, *false_block], &[]);
                    let saved_mask = self.fb.use_var(self.exec_mask_var);
                    let (saved_mask_var, sm_idx) =
                        self.new_scoped_tracked_var(types::I32X4, saved_mask, bar_start);
                    let cond_v = self.eval_val(*cond_id)?.as_scalar()?;
                    let then_mask = self.fb.ins().band(saved_mask, cond_v);
                    let not_cond = self.fb.ins().bnot(cond_v);
                    let else_mask = self.fb.ins().band(saved_mask, not_cond);
                    let (else_mask_var, em_idx) =
                        self.new_scoped_tracked_var(types::I32X4, else_mask, bar_start);

                    let clif_then = self.fb.create_block();
                    let clif_check_else = self.fb.create_block();
                    let clif_else = self.fb.create_block();
                    let clif_merge = self.fb.create_block();

                    let (then_mask_var_opt, tm_idx, sg_else_var_opt, sge_idx, any_then) =
                        if sync_sel {
                            let (tmv, tidx) =
                                self.new_scoped_tracked_var(types::I32X4, then_mask, bar_start);
                            let (at, ae) = self.emit_sg_any_pair_sync(then_mask, else_mask);
                            let (aev, aeidx) =
                                self.new_scoped_tracked_var(types::I8, ae, bar_start);
                            (Some(tmv), tidx, Some(aev), aeidx, at)
                        } else {
                            let at = self.fb.ins().vany_true(then_mask);
                            (None, None, None, None, at)
                        };
                    self.fb
                        .ins()
                        .brif(any_then, clif_then, &[], clif_check_else, &[]);

                    self.fb.switch_to_block(clif_then);
                    self.maybe_seal(clif_then);
                    self.push_cf_arm();
                    let tm_val = match then_mask_var_opt {
                        Some(tmv) => self.fb.use_var(tmv),
                        None => then_mask,
                    };
                    self.fb.def_var(self.exec_mask_var, tm_val);
                    self.update_target_phis(cur_label, *true_block)?;
                    let saved_cf = self.cf_depth;
                    self.cf_depth = saved_cf + 1;
                    self.emit_branch_arm(*true_block, stop_label, loop_ctx, switch_ctx)?;
                    self.pop_cf_arm();
                    self.fb.ins().jump(clif_check_else, &[]);

                    self.fb.switch_to_block(clif_check_else);
                    self.maybe_seal(clif_check_else);
                    let any_else = match sg_else_var_opt {
                        Some(aev) => self.fb.use_var(aev),
                        None => {
                            let em_chk = self.fb.use_var(else_mask_var);
                            self.fb.ins().vany_true(em_chk)
                        }
                    };
                    self.fb
                        .ins()
                        .brif(any_else, clif_else, &[], clif_merge, &[]);

                    self.fb.switch_to_block(clif_else);
                    self.maybe_seal(clif_else);
                    self.push_cf_arm();
                    let em_val = self.fb.use_var(else_mask_var);
                    self.fb.def_var(self.exec_mask_var, em_val);
                    self.update_target_phis(cur_label, *false_block)?;
                    self.emit_branch_arm(*false_block, stop_label, loop_ctx, switch_ctx)?;
                    self.pop_cf_arm();
                    self.cf_depth = saved_cf;
                    self.fb.ins().jump(clif_merge, &[]);

                    self.fb.switch_to_block(clif_merge);
                    self.maybe_seal(clif_merge);
                    if self.barriers.len() > bar_start {
                        self.live_bar_epoch = self.live_bar_epoch.saturating_add(1);
                    }
                    let alive = self.fb.use_var(self.alive_mask_var);
                    let sm_val = self.fb.use_var(saved_mask_var);
                    let mut restored = self.fb.ins().band(sm_val, alive);
                    if let Some(lc) = loop_ctx {
                        let la = self.fb.use_var(lc.loop_active_var);
                        let lcont = self.fb.use_var(lc.loop_cont_var);
                        let not_cont = self.fb.ins().bnot(lcont);
                        let active_not_cont = self.fb.ins().band(la, not_cont);
                        restored = self.fb.ins().band(restored, active_not_cont);
                    }
                    if let Some(sc) = switch_ctx {
                        let sa = self.fb.use_var(sc.active_var);
                        restored = self.fb.ins().band(restored, sa);
                    }
                    self.fb.def_var(self.exec_mask_var, restored);
                    self.close_scoped_vars(&[sm_idx, em_idx, tm_idx, sge_idx], bar_start);
                    return Ok(());
                }

                (_, BlockTerminator::Kill) => {
                    self.uses_discard = true;
                    self.any_lane_killed_or_returned = true;
                    self.early_exit_events = self.early_exit_events.wrapping_add(1);
                    let em = self.fb.use_var(self.exec_mask_var);
                    let not_em = self.fb.ins().bnot(em);
                    if let Some(live_var) = self.fs_live_mask_var {
                        let live = self.fb.use_var(live_var);
                        let new_live = self.fb.ins().band(live, not_em);
                        self.fb.def_var(live_var, new_live);
                    }
                    if let Some(killed_var) = self.fs_killed_mask_var {
                        let killed = self.fb.use_var(killed_var);
                        let new_killed = self.fb.ins().bor(killed, em);
                        self.fb.def_var(killed_var, new_killed);
                    }
                    let alive = self.fb.use_var(self.alive_mask_var);
                    let new_alive = self.fb.ins().band(alive, not_em);
                    self.fb.def_var(self.alive_mask_var, new_alive);
                    let z = self.splat_i32(0);
                    self.fb.def_var(self.exec_mask_var, z);
                    return Ok(());
                }

                (_, BlockTerminator::Return) => {
                    if self.cf_depth > 0 {
                        if self.call_depth == 0 {
                            self.any_lane_killed_or_returned = true;
                        } else {
                            self.callee_early_returned = true;
                        }
                    }
                    self.early_exit_events = self.early_exit_events.wrapping_add(1);
                    let em = self.fb.use_var(self.exec_mask_var);
                    let not_em = self.fb.ins().bnot(em);
                    let alive = self.fb.use_var(self.alive_mask_var);
                    let new_alive = self.fb.ins().band(alive, not_em);
                    self.fb.def_var(self.alive_mask_var, new_alive);
                    let z = self.splat_i32(0);
                    self.fb.def_var(self.exec_mask_var, z);
                    return Ok(());
                }

                (_, BlockTerminator::ReturnValue(val_id)) => {
                    if self.cf_depth > 0 {
                        if self.call_depth == 0 {
                            self.any_lane_killed_or_returned = true;
                        } else {
                            self.callee_early_returned = true;
                        }
                    }
                    self.early_exit_events = self.early_exit_events.wrapping_add(1);
                    let em = self.fb.use_var(self.exec_mask_var);
                    if let Some(ret_slot) = self.call_ret_stack.last().cloned() {
                        let is_non_bda_ptr_ret = matches!(
                            self.spv.types.get(&ret_slot.ret_ty),
                            Some(SpirvType::Pointer { storage_class, .. })
                                if *storage_class != StorageClass::PhysicalStorageBuffer
                        );
                        let (ret_comps, ret_bounds_opt) = if is_non_bda_ptr_ret {
                            self.verify_ptr_storage_class(
                                ret_slot.ret_ty,
                                *val_id,
                                "OpReturnValue",
                            )?;
                            let p = self.resolve_ptr(*val_id)?;
                            let is_ro = self.ptr_is_readonly(&p);
                            let is_img = matches!(p, PtrVal::RawAddr { is_image: true, .. });
                            if let Some(slot_mut) = self.call_ret_stack.last_mut() {
                                slot_mut.ptr_is_readonly |= is_ro;
                                slot_mut.ptr_is_image |= is_img;
                            }
                            let (addrs, bounds) = self.emit_ptr_to_raw_addrs_and_bounds(&p)?;
                            (addrs.to_vec(), bounds)
                        } else {
                            (self.eval_val(*val_id)?.as_components(), None)
                        };
                        let ret_vars = &ret_slot.vars;
                        let is_empty_struct_ret = ret_vars.is_empty()
                            && self.type_component_types(ret_slot.ret_ty).is_empty();
                        if !is_empty_struct_ret {
                            if ret_comps.len() != ret_vars.len() {
                                return Err(CompileError::Unsupported(format!(
                                    "OpReturnValue %{val_id} component count mismatch ({} vs {})",
                                    ret_comps.len(),
                                    ret_vars.len()
                                )));
                            }
                            if self.is_uncond_local_lane() {
                                for (&var, &val) in ret_vars.iter().zip(ret_comps.iter()) {
                                    self.fb.def_var(var, val);
                                }
                            } else {
                                let old_vals: Vec<Value> =
                                    ret_vars.iter().map(|&v| self.fb.use_var(v)).collect();
                                for (ci, (&rv, &ov)) in
                                    ret_comps.iter().zip(old_vals.iter()).enumerate()
                                {
                                    let rt = self.fb.func.dfg.value_type(rv);
                                    let ot = self.fb.func.dfg.value_type(ov);
                                    if rt != ot {
                                        return Err(CompileError::Unsupported(format!(
                                            "OpReturnValue %{val_id} comp {ci} type mismatch: ret_var={ot} vs val={rt}"
                                        )));
                                    }
                                }
                                let blended = self.masked_select_slice(em, &ret_comps, &old_vals);
                                for (&var, &val) in ret_vars.iter().zip(blended.iter()) {
                                    self.fb.def_var(var, val);
                                }
                            }
                        }
                        if let Some((b_vars, e_vars)) = ret_slot.ptr_bounds {
                            let (in_b, in_e) = ret_bounds_opt.unwrap_or_else(|| {
                                let z = self.fb.ins().iconst(types::I64, 0);
                                ([z; 4], [z; 4])
                            });
                            if self.is_uncond_local_lane() {
                                for (&var, &val) in b_vars.iter().zip(in_b.iter()) {
                                    self.fb.def_var(var, val);
                                }
                                for (&var, &val) in e_vars.iter().zip(in_e.iter()) {
                                    self.fb.def_var(var, val);
                                }
                            } else {
                                let old_b: Vec<Value> =
                                    b_vars.iter().map(|&v| self.fb.use_var(v)).collect();
                                let old_e: Vec<Value> =
                                    e_vars.iter().map(|&v| self.fb.use_var(v)).collect();
                                let mb = self.masked_select_slice(em, &in_b, &old_b);
                                let me = self.masked_select_slice(em, &in_e, &old_e);
                                for (&var, &val) in b_vars.iter().zip(mb.iter()) {
                                    self.fb.def_var(var, val);
                                }
                                for (&var, &val) in e_vars.iter().zip(me.iter()) {
                                    self.fb.def_var(var, val);
                                }
                            }
                        }
                    } else {
                        let _ = self.eval_val(*val_id)?;
                    }
                    let not_em = self.fb.ins().bnot(em);
                    let alive = self.fb.use_var(self.alive_mask_var);
                    let new_alive = self.fb.ins().band(alive, not_em);
                    self.fb.def_var(self.alive_mask_var, new_alive);
                    let z = self.splat_i32(0);
                    self.fb.def_var(self.exec_mask_var, z);
                    return Ok(());
                }

                (_, BlockTerminator::Unreachable) => return Ok(()),

                (_, other) => {
                    return Err(CompileError::Unsupported(format!(
                        "unsupported terminator in %{cur_label}: {other:?}"
                    )));
                }
            }
        }
    }

    pub(super) fn emit_loop_branch(
        &mut self,
        from_label: u32,
        cond_id: u32,
        true_block: u32,
        false_block: u32,
        lc: LoopCtx,
        switch_ctx: Option<&SwitchCtx>,
    ) -> Result<(), CompileError> {
        let cur_mask = self.fb.use_var(self.exec_mask_var);
        let cond_v = self.eval_val(cond_id)?.as_scalar()?;

        let (stay_blk, stay_mask, exit_mask) = if false_block == lc.merge_label {
            let stay = self.fb.ins().band(cur_mask, cond_v);
            let not_c = self.fb.ins().bnot(cond_v);
            let exit = self.fb.ins().band(cur_mask, not_c);
            (true_block, stay, exit)
        } else if true_block == lc.merge_label {
            let not_c = self.fb.ins().bnot(cond_v);
            let stay = self.fb.ins().band(cur_mask, not_c);
            let exit = self.fb.ins().band(cur_mask, cond_v);
            (false_block, stay, exit)
        } else {
            return Err(CompileError::Unsupported(format!(
                "loop conditional in %{from_label} does not target merge %{0}",
                lc.merge_label
            )));
        };

        let not_exit = self.fb.ins().bnot(exit_mask);
        let la = self.fb.use_var(lc.loop_active_var);
        let new_la = self.fb.ins().band(la, not_exit);
        self.fb.def_var(lc.loop_active_var, new_la);
        if let Some(sc) = switch_ctx {
            let old_sa = self.fb.use_var(sc.active_var);
            let new_sa = self.fb.ins().band(old_sa, not_exit);
            self.fb.def_var(sc.active_var, new_sa);
        }

        // Update any OpPhi nodes in the loop merge block for lanes taking the exit edge.
        self.fb.def_var(self.exec_mask_var, exit_mask);
        self.update_target_phis(from_label, lc.merge_label)?;

        let bar_start = self.barriers.len();
        let sync_stay = self.has_cross_strip_subgroup_ops
            && stay_blk != lc.continue_label
            && stay_blk != lc.header_label
            && self.region_has_subgroup_sync(
                &[stay_blk],
                &[lc.merge_label, lc.continue_label, lc.header_label],
            );
        let (stay_mask_var, stay_idx) =
            self.new_scoped_tracked_var(types::I32X4, stay_mask, bar_start);
        let clif_stay = self.fb.create_block();
        let clif_done = self.fb.create_block();
        let any_stay = if sync_stay {
            self.emit_sg_any_sync(stay_mask)
        } else {
            self.fb.ins().vany_true(stay_mask)
        };
        self.fb.ins().brif(any_stay, clif_stay, &[], clif_done, &[]);

        self.fb.switch_to_block(clif_stay);
        self.maybe_seal(clif_stay);
        self.push_cf_arm();
        let sm = self.fb.use_var(stay_mask_var);
        self.fb.def_var(self.exec_mask_var, sm);
        self.update_target_phis(from_label, stay_blk)?;
        if stay_blk == lc.continue_label {
            let old_c = self.fb.use_var(lc.loop_cont_var);
            let new_c = self.fb.ins().bor(old_c, sm);
            self.fb.def_var(lc.loop_cont_var, new_c);
        } else if stay_blk == lc.header_label {
            // Conditional back-edge from continue block (e.g. do-while loop):
            // header phis are already updated above; clif_cont_exec jumps to clif_hdr.
        } else {
            self.emit_region(stay_blk, Some(lc.merge_label), Some(lc), None)?;
        }
        self.pop_cf_arm();
        self.fb.ins().jump(clif_done, &[]);

        self.fb.switch_to_block(clif_done);
        self.maybe_seal(clif_done);
        let sm_done = self.fb.use_var(stay_mask_var);
        self.fb.def_var(self.exec_mask_var, sm_done);
        self.close_scoped_vars(&[stay_idx], bar_start);
        Ok(())
    }

    /// Inline a SPIR-V helper function call (`OpFunctionCall`), supporting value parameters,
    /// `in`/`out`/`inout` pointer parameters, resource parameters, nested/repeated calls,
    /// divergent early `OpReturn`/`OpReturnValue`, and `OpControlBarrier`.
    pub(super) fn emit_function_call(&mut self, inst: &SpirvInst) -> Result<(), CompileError> {
        let (ret_ty, rid) = self.inst_result_pair(inst)?;
        let callee_id = inst.operands[2];
        let arg_ids = &inst.operands[3..];

        if self.call_depth >= 16 {
            return Err(CompileError::Unsupported(
                "OpFunctionCall inlining depth exceeded 16 (recursion not allowed in SPIR-V)"
                    .into(),
            ));
        }
        let callee = self.spv.functions.get(&callee_id).ok_or_else(|| {
            CompileError::Unsupported(format!("OpFunctionCall missing callee %{callee_id}"))
        })?;

        if arg_ids.len() != callee.params.len() {
            return Err(CompileError::Unsupported(format!(
                "OpFunctionCall argument count mismatch for callee %{callee_id}: expected {}, got {}",
                callee.params.len(),
                arg_ids.len()
            )));
        }

        // Fast path: direct `CallConv::Tail` call to a pre-compiled outlined pure helper.
        if let (Some(spec), Some(&func_ref)) = (
            self.outlined_plan.specs.get(&callee_id).cloned(),
            self.outlined_func_refs.get(&callee_id),
        ) {
            let can_use_outlined = (!spec.has_written_ptr_param
                || self.outlined_plan.dead_copy_in_calls.contains(&rid))
                && (ret_ty == spec.ret_ty
                    || self.type_component_types(ret_ty) == spec.ret_comp_tys);
            if can_use_outlined {
                if self.call_depth + spec.max_subdepth >= 16 {
                    return Err(CompileError::Unsupported(
                        "OpFunctionCall inlining depth exceeded 16 (recursion not allowed in SPIR-V)"
                            .into(),
                    ));
                }
                let mut call_args: Vec<Value> = Vec::with_capacity(arg_ids.len() * 4 + 2);
                call_args.push(self.fb.use_var(self.exec_mask_var));
                #[cfg(feature = "hardened")]
                call_args.push(self.fb.use_var(self.loop_fuel_var));

                let mut args_ok = true;
                for ((param_ty, param_id, kind), &arg_id) in spec.params.iter().zip(arg_ids.iter())
                {
                    match kind {
                        OutlinedParamKind::Value { comp_tys } => {
                            let comps = self.eval_val(arg_id)?.as_components();
                            if comps.len() != comp_tys.len()
                                || comps
                                    .iter()
                                    .zip(comp_tys.iter())
                                    .any(|(&v, &et)| self.fb.func.dfg.value_type(v) != et)
                            {
                                args_ok = false;
                                break;
                            }
                            call_args.extend_from_slice(&comps);
                        }
                        OutlinedParamKind::FunctionPtrCopyIn {
                            pointee_ty,
                            comp_tys,
                            ..
                        } => {
                            self.verify_ptr_storage_class(*param_ty, arg_id, "OpFunctionCall")?;
                            let p = self.resolve_ptr(arg_id)?;
                            if *pointee_ty != 0 && Self::ptr_pointee_ty(&p) != *pointee_ty {
                                return Err(CompileError::Unsupported(format!(
                                    "OpFunctionCall pointer pointee mismatch for param %{param_id}: expected %{pointee_ty}, got %{}",
                                    Self::ptr_pointee_ty(&p)
                                )));
                            }
                            let comps = self.load_from_ptr(p, *pointee_ty)?.as_components();
                            if comps.len() != comp_tys.len()
                                || comps
                                    .iter()
                                    .zip(comp_tys.iter())
                                    .any(|(&v, &et)| self.fb.func.dfg.value_type(v) != et)
                            {
                                args_ok = false;
                                break;
                            }
                            call_args.extend_from_slice(&comps);
                        }
                    }
                }
                if args_ok {
                    let call_inst = self.fb.ins().call(func_ref, &call_args);
                    let results: Vec<Value> = self.fb.inst_results(call_inst).to_vec();
                    #[cfg(feature = "hardened")]
                    let ret_slice = {
                        if let Some(&fuel_out) = results.last() {
                            self.fb.def_var(self.loop_fuel_var, fuel_out);
                        }
                        &results[..results.len().saturating_sub(1)]
                    };
                    #[cfg(not(feature = "hardened"))]
                    let ret_slice = &results[..];
                    if !spec.ret_comp_tys.is_empty() {
                        let rv = if ret_slice.len() == 1 {
                            SimdVal::Scalar(ret_slice[0])
                        } else {
                            SimdVal::Vector(ret_slice.to_vec())
                        };
                        self.define_ssa(rid, ret_ty, rv);
                    }
                    return Ok(());
                }
            }
        }

        // 1. Evaluate / resolve all arguments in the caller's scope before mutating tables.
        let mut bound_ptrs: Vec<(u32, u32, PtrVal)> = Vec::new();
        let mut bound_res: Vec<(u32, ResourceVal)> = Vec::new();
        let mut bound_vals: Vec<(u32, u32, SimdVal)> = Vec::new();
        for (&(param_ty, param_id), &arg_id) in callee.params.iter().zip(arg_ids.iter()) {
            match self.spv.types.get(&param_ty) {
                Some(&SpirvType::Pointer {
                    pointee_ty: param_pt,
                    ..
                }) => {
                    self.verify_ptr_storage_class(param_ty, arg_id, "OpFunctionCall")?;
                    let p = self.resolve_ptr(arg_id)?;
                    if param_pt != 0 && Self::ptr_pointee_ty(&p) != param_pt {
                        return Err(CompileError::Unsupported(format!(
                            "OpFunctionCall pointer pointee mismatch for param %{param_id}: expected %{param_pt}, got %{}",
                            Self::ptr_pointee_ty(&p)
                        )));
                    }
                    let cloned = self.clone_ptr_fresh(p);
                    bound_ptrs.push((param_id, param_ty, cloned));
                }
                Some(
                    SpirvType::Image { .. } | SpirvType::Sampler | SpirvType::SampledImage { .. },
                ) => {
                    if let Some(&r) = self.resources.get(&arg_id) {
                        bound_res.push((param_id, r));
                    } else if let Ok(PtrVal::UniformConstant {
                        set,
                        binding,
                        arr_elem,
                        dyn_binding,
                        pointee_ty,
                    }) = self.resolve_ptr(arg_id)
                    {
                        let r = match self.spv.types.get(&pointee_ty) {
                            Some(SpirvType::SampledImage { image_ty }) => {
                                ResourceVal::SampledImage {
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
                                }
                            }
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
                        bound_res.push((param_id, r));
                    }
                }
                _ => {
                    let v = self.eval_val(arg_id)?;
                    bound_vals.push((param_id, param_ty, v));
                }
            }
        }

        // 2. Save caller scope & execution masks in tracked variables.
        let callee_blocks: HashMap<u32, &'a SpirvBlock> =
            callee.blocks.iter().map(|b| (b.label_id, b)).collect();
        let saved_blocks = core::mem::replace(&mut self.blocks_by_label, callee_blocks);
        let saved_ssa_vars = core::mem::take(&mut self.ssa_vars);
        let saved_ssa_types = core::mem::take(&mut self.ssa_types);
        let saved_ptrs = core::mem::take(&mut self.ptrs);
        let saved_resources = core::mem::take(&mut self.resources);
        let saved_local_vars = self.local_vars.clone();
        let saved_local_var_tys = self.local_var_tys.clone();
        let saved_local_ptr_bounds = self.local_ptr_bounds.clone();
        let saved_ray_query_vars = self.ray_query_vars.clone();
        let saved_phi_vars = core::mem::take(&mut self.phi_vars);
        let saved_phi_ptr_bounds = core::mem::take(&mut self.phi_ptr_bounds);
        let saved_cf_boundaries = core::mem::take(&mut self.cf_boundary_labels);

        let spill_cand_start = self.spill_candidates.len();
        let bar_start = self.barriers.len();
        let caller_alive = self.fb.use_var(self.alive_mask_var);
        let caller_alive_var = self.new_tracked_var(types::I32X4, caller_alive);
        let caller_exec = self.fb.use_var(self.exec_mask_var);
        let caller_exec_var = self.new_tracked_var(types::I32X4, caller_exec);
        let caller_killed_var = self.fs_killed_mask_var.map(|kv| {
            let caller_killed = self.fb.use_var(kv);
            self.new_tracked_var(types::I32X4, caller_killed)
        });
        self.fb.def_var(self.alive_mask_var, caller_exec);

        let callee_has_barriers = self.has_barrier_coroutine
            && (count_barriers_in_func(self.spv, callee, 0) > 0
                || (self.has_cross_strip_subgroup_ops
                    && func_has_cross_strip_subgroup_ops(self.spv, callee, 0)));
        let callee_plan = self.get_or_build_ssa_plan(callee);
        let saved_ssa_plan = core::mem::replace(&mut self.ssa_plan, callee_plan);
        let saved_cur_func_bar =
            core::mem::replace(&mut self.cur_func_has_barriers, callee_has_barriers);
        self.push_cf_arm();

        // 3. Bind callee parameters, OpPhis, and function-local variables.
        for (pid, pty, p) in bound_ptrs {
            self.ptrs.insert(pid, p);
            self.ssa_types.insert(pid, pty);
        }
        for (pid, r) in bound_res {
            self.resources.insert(pid, r);
        }
        for (pid, pty, v) in bound_vals {
            self.define_ssa(pid, pty, v);
        }
        for blk in &callee.blocks {
            for binst in &blk.instructions {
                if binst.op == Op::Phi {
                    if let (Some(ty_id), Some(res_id)) = (binst.result_type, binst.result_id) {
                        let comp_tys = self.type_component_types(ty_id);
                        let mut vars = Vec::with_capacity(comp_tys.len());
                        for &vty in &comp_tys {
                            let z = self.zero_vec(vty);
                            vars.push(self.new_tracked_var(vty, z));
                        }
                        self.phi_vars.insert(res_id, vars);
                        if matches!(
                            self.spv.types.get(&ty_id),
                            Some(SpirvType::Pointer {
                                storage_class: StorageClass::StorageBuffer
                                    | StorageClass::Workgroup
                                    | StorageClass::Uniform,
                                ..
                            })
                        ) {
                            let z = self.fb.ins().iconst(types::I64, 0);
                            let bv = [
                                self.new_tracked_var(types::I64, z),
                                self.new_tracked_var(types::I64, z),
                                self.new_tracked_var(types::I64, z),
                                self.new_tracked_var(types::I64, z),
                            ];
                            let ev = [
                                self.new_tracked_var(types::I64, z),
                                self.new_tracked_var(types::I64, z),
                                self.new_tracked_var(types::I64, z),
                                self.new_tracked_var(types::I64, z),
                            ];
                            self.phi_ptr_bounds.insert(res_id, (bv, ev));
                        }
                        self.ssa_types.insert(res_id, ty_id);
                    }
                }
            }
        }
        let callee_dyn_locals = collect_dyn_indexed_locals(self.spv, callee, false);
        for lv in &callee.local_vars {
            if let Some(rq_count) = self.ray_query_elem_count(lv.pointee_ty) {
                let storage = self.alloc_ray_query_storage(rq_count)?;
                let rq_ptr = self.emit_rq_base_ptr(storage);
                let cnt = self.fb.ins().iconst(types::I32, rq_count as i64);
                self.fb.ins().call(self.math.rq_zero, &[rq_ptr, cnt]);
                self.ray_query_vars
                    .insert(lv.id, (storage, rq_count, lv.pointee_ty));
                continue;
            }
            let has_non_bda_ptr_lv = self.type_contains_non_bda_ptr(lv.pointee_ty);
            let comp_tys = self.type_component_types(lv.pointee_ty);
            let storage = if has_non_bda_ptr_lv {
                let mut vars = Vec::with_capacity(comp_tys.len());
                let z64 = self.fb.ins().iconst(types::I64, 0);
                if matches!(
                    self.spv.types.get(&lv.pointee_ty),
                    Some(SpirvType::Pointer { .. })
                ) {
                    let (addrs, in_b, in_e) = if let Some(init_id) = lv.initializer {
                        self.verify_ptr_storage_class(lv.pointee_ty, init_id, "OpVariable")?;
                        let p = self.resolve_ptr(init_id)?;
                        if self.ptr_is_readonly(&p) {
                            return Err(CompileError::Unsupported(format!(
                                "OpVariable cannot initialize mutable pointer local with read-only pointer %{init_id}"
                            )));
                        }
                        let (a, b_opt) = self.emit_ptr_to_raw_addrs_and_bounds(&p)?;
                        let (ib, ie) = b_opt.unwrap_or(([z64; 4], [z64; 4]));
                        (a, ib, ie)
                    } else {
                        ([z64; 4], [z64; 4], [z64; 4])
                    };
                    for i in 0..4 {
                        vars.push(self.new_tracked_var(types::I64, addrs[i]));
                    }
                    let bv = (0..4)
                        .map(|i| self.new_tracked_var(types::I64, in_b[i]))
                        .collect();
                    let ev = (0..4)
                        .map(|i| self.new_tracked_var(types::I64, in_e[i]))
                        .collect();
                    self.local_ptr_bounds.insert(lv.id, (bv, ev));
                } else {
                    for &vty in &comp_tys {
                        let z = self.zero_vec(vty);
                        vars.push(self.new_tracked_var(vty, z));
                    }
                    let n_vars = vars.len();
                    let bv = (0..n_vars)
                        .map(|_| self.new_tracked_var(types::I64, z64))
                        .collect();
                    let ev = (0..n_vars)
                        .map(|_| self.new_tracked_var(types::I64, z64))
                        .collect();
                    self.local_ptr_bounds.insert(lv.id, (bv, ev));
                }
                LocalStorage::Vars(vars)
            } else {
                let is_dyn = callee_dyn_locals.contains(&lv.id);
                let storage = self.declare_local_storage(lv.pointee_ty, &comp_tys, is_dyn);
                match &storage {
                    LocalStorage::Slot { slot, comp_tys } => {
                        self.init_local_slot(*slot, comp_tys, lv.initializer)?;
                    }
                    LocalStorage::Vars(vars) => {
                        self.init_local_vars(vars, &comp_tys, lv.initializer, false)?;
                    }
                }
                storage
            };
            self.local_vars.insert(lv.id, storage);
            self.local_var_tys.insert(lv.id, lv.pointee_ty);
        }

        let is_void = matches!(self.spv.types.get(&ret_ty), Some(SpirvType::Void));
        let mut ret_ptr_info: Option<(StorageClass, u32)> = None;
        if !is_void {
            let mut ptr_bounds = None;
            if let Some(SpirvType::Pointer {
                storage_class,
                pointee_ty,
            }) = self.spv.types.get(&ret_ty).cloned()
            {
                if storage_class == StorageClass::Image {
                    return Err(CompileError::Unsupported(
                        "OpFunctionCall cannot return StorageClass::Image pointer".into(),
                    ));
                }
                if storage_class != StorageClass::PhysicalStorageBuffer {
                    if !is_first_class_ptr_sc(storage_class) {
                        return Err(CompileError::Unsupported(format!(
                            "OpFunctionCall cannot return non-first-class pointer ({storage_class:?})"
                        )));
                    }
                    let z = self.fb.ins().iconst(types::I64, 0);
                    let bv = [
                        self.new_tracked_var(types::I64, z),
                        self.new_tracked_var(types::I64, z),
                        self.new_tracked_var(types::I64, z),
                        self.new_tracked_var(types::I64, z),
                    ];
                    let ev = [
                        self.new_tracked_var(types::I64, z),
                        self.new_tracked_var(types::I64, z),
                        self.new_tracked_var(types::I64, z),
                        self.new_tracked_var(types::I64, z),
                    ];
                    ptr_bounds = Some((bv, ev));
                    ret_ptr_info = Some((storage_class, pointee_ty));
                }
            }
            let ret_tys = self.type_component_types(ret_ty);
            let mut rvars = Vec::with_capacity(ret_tys.len());
            for &vty in &ret_tys {
                let z = self.zero_vec(vty);
                rvars.push(self.new_tracked_var(vty, z));
            }
            self.call_ret_stack.push(CallRetSlot {
                ret_ty,
                vars: rvars,
                ptr_bounds,
                ptr_is_readonly: false,
                ptr_is_image: false,
            });
        }

        // 4. Emit callee body inline!
        let fn_done_blk = self.fb.create_block();
        self.fn_early_exit_stack.push(if !callee_has_barriers {
            Some(fn_done_blk)
        } else {
            None
        });
        // Keep `callee_early_returned` monotonic into nested callees: if an outer callee
        // already executed a divergent `OpReturn`, the nested callee still has inactive lanes
        // at `cf_depth == 0` and must keep local stores lane-masked.
        let saved_callee_early_ret = self.callee_early_returned;
        let saved_hdr_rec = core::mem::take(&mut self.hdr_var_recording);
        let saved_outer_loop_pre_init = self.outer_loop_pre_init_vars.take();
        let saved_early_events = self.early_exit_events;
        self.call_depth += 1;
        let emit_res = if let Some(first_blk) = callee.blocks.first() {
            self.emit_region(first_blk.label_id, None, None, None)
        } else {
            Ok(())
        };
        self.call_depth -= 1;
        self.pop_cf_arm();
        self.ssa_plan = saved_ssa_plan;
        self.cur_func_has_barriers = saved_cur_func_bar;
        self.outer_loop_pre_init_vars = saved_outer_loop_pre_init;
        self.hdr_var_recording = saved_hdr_rec;
        self.callee_early_returned = saved_callee_early_ret;
        self.fn_early_exit_stack.pop();
        // Propagate only Kill events to caller; callee Return stays scoped to callee!
        if !(self.stage == CompileStage::Fragment && self.uses_discard) {
            self.early_exit_events = saved_early_events;
        }
        if emit_res.is_ok() {
            self.fb.ins().jump(fn_done_blk, &[]);
            self.fb.switch_to_block(fn_done_blk);
            self.maybe_seal(fn_done_blk);
        }

        let ret_slot_opt = if !is_void {
            self.call_ret_stack.pop()
        } else {
            None
        };

        // 5. Restore caller scope & masks.
        self.blocks_by_label = saved_blocks;
        self.ssa_vars = saved_ssa_vars;
        self.ssa_types = saved_ssa_types;
        self.ptrs = saved_ptrs;
        self.resources = saved_resources;
        self.local_vars = saved_local_vars;
        self.local_var_tys = saved_local_var_tys;
        self.local_ptr_bounds = saved_local_ptr_bounds;
        self.ray_query_vars = saved_ray_query_vars;
        self.phi_vars = saved_phi_vars;
        self.phi_ptr_bounds = saved_phi_ptr_bounds;
        self.cf_boundary_labels = saved_cf_boundaries;

        emit_res?;

        let mut ca = self.fb.use_var(caller_alive_var);
        let ce = self.fb.use_var(caller_exec_var);
        if self.is_uncond_local_lane()
            && !(self.stage == CompileStage::Fragment && self.uses_discard)
        {
            self.fb.def_var(self.alive_mask_var, ca);
            self.fb.def_var(self.exec_mask_var, ce);
        } else {
            if self.stage == CompileStage::Fragment && self.uses_discard {
                // Only clear lanes permanently killed by `OpKill`/`OpTerminateInvocation` inside
                // the callee; preserve fragment helper lanes and `OpDemoteToHelperInvocation`
                // lanes so screen-space derivatives remain valid after returning!
                if let (Some(ckv), Some(fkv)) = (caller_killed_var, self.fs_killed_mask_var) {
                    let prev_k = self.fb.use_var(ckv);
                    let cur_k = self.fb.use_var(fkv);
                    let not_prev_k = self.fb.ins().bnot(prev_k);
                    let new_k = self.fb.ins().band(cur_k, not_prev_k);
                    let not_new_k = self.fb.ins().bnot(new_k);
                    ca = self.fb.ins().band(ca, not_new_k);
                }
            }
            self.fb.def_var(self.alive_mask_var, ca);
            let ce_alive = self.fb.ins().band(ce, ca);
            self.fb.def_var(self.exec_mask_var, ce_alive);
        }

        if self.has_barrier_coroutine {
            let bar_end = self.barriers.len();
            if bar_end == bar_start {
                // Zero barriers executed inside this inlined helper: drop all callee-scoped
                // spill candidates so they never bloat the coroutine spill frame!
                self.spill_candidates.truncate(spill_cand_start);
            } else {
                for entry in &mut self.spill_candidates[spill_cand_start..] {
                    if matches!(entry.2, SpillPolicy::Always) {
                        entry.2 = SpillPolicy::BarrierRange(bar_start, bar_end);
                    }
                }
            }
        }

        if let Some(slot) = ret_slot_opt {
            if let Some((sc, pointee_ty)) = ret_ptr_info {
                if slot.vars.len() == 4 {
                    // Materialize SSA `Value`s from callee return variables and register via
                    // `define_raw_addr_ptr` so fresh caller-scoped `Tracked` variables are
                    // allocated (the callee's `slot.vars`/`slot.ptr_bounds` spill candidates
                    // were truncated/scoped to `bar_start..bar_end` above).
                    let addrs_vals = [
                        self.fb.use_var(slot.vars[0]),
                        self.fb.use_var(slot.vars[1]),
                        self.fb.use_var(slot.vars[2]),
                        self.fb.use_var(slot.vars[3]),
                    ];
                    let bounds_vals = slot.ptr_bounds.map(|(bv, ev)| {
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
                    self.define_raw_addr_ptr(
                        rid,
                        ret_ty,
                        addrs_vals,
                        bounds_vals,
                        pointee_ty,
                        slot.ptr_is_image || sc == StorageClass::Image,
                        slot.ptr_is_readonly || sc == StorageClass::PushConstant,
                    );
                }
            } else {
                let vals: Vec<Value> = slot.vars.iter().map(|&v| self.fb.use_var(v)).collect();
                let rv = if vals.len() == 1 {
                    SimdVal::Scalar(vals[0])
                } else {
                    SimdVal::Vector(vals)
                };
                self.define_ssa(rid, ret_ty, rv);
            }
        }
        Ok(())
    }

    /// Emit a subgroup-local cooperative phase yield (`SG_PHASE_BIT`) so all `K = G / 4` strips
    /// of the current subgroup synchronize over `cu.sg_scratch` without stalling other subgroups.
    pub(super) fn emit_subgroup_yield(&mut self) {
        let phase_id = ((self.barriers.len() + 1) as u32) | SG_PHASE_BIT;
        let save_blk = self.fb.create_block();
        let resume_blk = self.fb.create_block();
        self.fb.ins().jump(save_blk, &[]);
        self.barriers.push((phase_id, save_blk, resume_blk));
        self.live_bar_epoch = self.live_bar_epoch.saturating_add(1);
        self.fb.switch_to_block(resume_blk);
    }

    /// Store one `u64` value for the current SIMD4 strip into `sg_scratch_write + base_off + strip * 8`.
    pub(super) fn emit_sg_store_strip_u64(&mut self, base_off: usize, val_u64: Value) {
        let cur_strip = self
            .strip_var_opt
            .map(|sv| self.fb.use_var(sv))
            .unwrap_or_else(|| self.fb.ins().iconst(types::I32, 0));
        let s64 = self.fb.ins().uextend(types::I64, cur_strip);
        let byte_off = self.fb.ins().ishl_imm_u(s64, 3);
        let addr = self.fb.ins().iadd(self.sg_scratch_write_ptr, byte_off);
        self.fb
            .ins()
            .store(MemFlagsData::trusted(), val_u64, addr, base_off as i32);
    }

    /// Bitwise-OR all `K = subgroup_size / 4` strip `u64` entries starting at `sg_scratch_read + base_off`.
    pub(super) fn emit_sg_or_scratch_u64(&mut self, base_off: usize) -> Value {
        let k = (self.subgroup_size / 4).clamp(1, 16) as usize;
        let mf = MemFlagsData::trusted();
        let mut acc = self
            .fb
            .ins()
            .load(types::I64, mf, self.sg_scratch_read_ptr, base_off as i32);
        for s in 1..k {
            let v = self.fb.ins().load(
                types::I64,
                mf,
                self.sg_scratch_read_ptr,
                (base_off + s * 8) as i32,
            );
            acc = self.fb.ins().bor(acc, v);
        }
        acc
    }

    /// Subgroup-wide `vany_true(mask_v)` across all `K = G / 4` strips (preserves lockstep
    /// execution & maximal reconvergence on divergent branches/loops containing subgroup ops).
    pub(super) fn emit_sg_any_sync(&mut self, mask_v: Value) -> Value {
        let local_any = self.fb.ins().vany_true(mask_v);
        let any64 = self.fb.ins().uextend(types::I64, local_any);
        self.emit_sg_store_strip_u64(offset_of!(SubgroupScratch, strip_pred), any64);
        self.emit_subgroup_yield();
        let combined = self.emit_sg_or_scratch_u64(offset_of!(SubgroupScratch, strip_pred));
        self.fb.ins().icmp_imm_u(IntCC::NotEqual, combined, 0)
    }

    /// Subgroup-wide `(vany_true(mask_a), vany_true(mask_b))` combined into a single yield.
    pub(super) fn emit_sg_any_pair_sync(&mut self, mask_a: Value, mask_b: Value) -> (Value, Value) {
        let la = self.fb.ins().vany_true(mask_a);
        let lb = self.fb.ins().vany_true(mask_b);
        let a64 = self.fb.ins().uextend(types::I64, la);
        let b64 = self.fb.ins().uextend(types::I64, lb);
        let b_sh = self.fb.ins().ishl_imm_u(b64, 1);
        let packed = self.fb.ins().bor(a64, b_sh);
        self.emit_sg_store_strip_u64(offset_of!(SubgroupScratch, strip_pred), packed);
        self.emit_subgroup_yield();
        let combined = self.emit_sg_or_scratch_u64(offset_of!(SubgroupScratch, strip_pred));
        let bit0 = self.fb.ins().band_imm_u(combined, 1);
        let bit1 = self.fb.ins().band_imm_u(combined, 2);
        (
            self.fb.ins().icmp_imm_u(IntCC::NotEqual, bit0, 0),
            self.fb.ins().icmp_imm_u(IntCC::NotEqual, bit1, 0),
        )
    }

    /// Declares the result Variables of every `OpReadClockKHR` in the loop from `header` to
    /// `merge` and marks those reads for lane blending. Returns the Variables, so that the
    /// caller can zero-initialize them before the loop is entered.
    fn declare_loop_clock_reads(
        &mut self,
        header: u32,
        merge: u32,
    ) -> Vec<(Variable, types::Type)> {
        let mut visited: HashSet<u32> = HashSet::from([merge]);
        let mut stack = vec![header];
        let mut targets = Vec::new();
        let mut reads = Vec::new();
        while let Some(lbl) = stack.pop() {
            if !visited.insert(lbl) {
                continue;
            }
            let Some(&blk) = self.blocks_by_label.get(&lbl) else {
                continue;
            };
            for inst in &blk.instructions {
                let (Op::ReadClockKHR, Some(ty), Some(id)) =
                    (inst.op, inst.result_type, inst.result_id)
                else {
                    continue;
                };
                let vars: Vec<_> = self
                    .type_component_types(ty)
                    .into_iter()
                    .map(|vty| (self.declare_tracked_var_opt(vty), vty))
                    .collect();
                let binding = SsaBinding::VarVec(vars.iter().map(|v| v.0).collect());
                self.ssa_vars.insert(id, binding);
                // `define_ssa` lane-blends only the values its plan lists as escaping a loop.
                std::sync::Arc::make_mut(&mut self.ssa_plan)
                    .loop_escaping_ids
                    .insert(id);
                reads.extend(vars);
            }
            spirv_terminator_targets(&blk.terminator, &mut targets);
            stack.append(&mut targets);
        }
        reads
    }

    /// Returns `true` if any basic block reachable from `start_labels` without crossing
    /// `extra_stops` or any active enclosing structured control-flow boundary in
    /// `self.cf_boundary_labels` executes a cross-strip subgroup op, workgroup barrier,
    /// or helper call containing one.
    pub(super) fn region_has_subgroup_sync(
        &self,
        start_labels: &[u32],
        extra_stops: &[u32],
    ) -> bool {
        if !self.has_cross_strip_subgroup_ops {
            return false;
        }
        let mut visited: HashSet<u32> = HashSet::new();
        let mut stack: Vec<u32> = start_labels.to_vec();
        while let Some(lbl) = stack.pop() {
            if extra_stops.contains(&lbl)
                || self.cf_boundary_labels.contains(&lbl)
                || !visited.insert(lbl)
            {
                continue;
            }
            let Some(&blk) = self.blocks_by_label.get(&lbl) else {
                continue;
            };
            for inst in &blk.instructions {
                if is_cross_strip_subgroup_inst(self.spv, inst) {
                    return true;
                }
                if inst.op == Op::ControlBarrier
                    && is_workgroup_control_barrier(self.spv, &inst.operands)
                {
                    return true;
                }
                if inst.op == Op::FunctionCall && inst.operands.len() >= 3 {
                    if let Some(callee) = self.spv.functions.get(&inst.operands[2]) {
                        if func_has_cross_strip_subgroup_ops(self.spv, callee, 0)
                            || count_barriers_in_func(self.spv, callee, 0) > 0
                        {
                            return true;
                        }
                    }
                }
            }
            match &blk.terminator {
                BlockTerminator::Branch(t) => stack.push(*t),
                BlockTerminator::BranchConditional {
                    true_block,
                    false_block,
                    ..
                } => {
                    stack.push(*true_block);
                    stack.push(*false_block);
                }
                BlockTerminator::Switch {
                    default_block,
                    targets,
                    ..
                } => {
                    stack.push(*default_block);
                    for &(_, t) in targets {
                        stack.push(t);
                    }
                }
                _ => {}
            }
        }
        false
    }

    /// Returns `true` if any block reachable from `start` (without crossing `header` or
    /// `merge`) can exit to `merge` or terminate early (`OpReturn`/`OpKill`/`OpUnreachable`),
    /// such as a `do { ... } while (cond);` loop whose exit branch lives in `continue_block`.
    pub(super) fn region_can_exit_or_return(&self, start: u32, header: u32, merge: u32) -> bool {
        if start == merge {
            return true;
        }
        let mut visited: HashSet<u32> = HashSet::new();
        let mut stack: Vec<u32> = vec![start];
        while let Some(lbl) = stack.pop() {
            if lbl == merge {
                return true;
            }
            if lbl == header || !visited.insert(lbl) {
                continue;
            }
            let Some(&blk) = self.blocks_by_label.get(&lbl) else {
                continue;
            };
            for inst in &blk.instructions {
                if matches!(
                    inst.op,
                    Op::Kill | Op::TerminateInvocation | Op::DemoteToHelperInvocation
                ) {
                    return true;
                }
            }
            match &blk.terminator {
                BlockTerminator::Branch(t) => stack.push(*t),
                BlockTerminator::BranchConditional {
                    true_block,
                    false_block,
                    ..
                } => {
                    stack.push(*true_block);
                    stack.push(*false_block);
                }
                BlockTerminator::Switch {
                    default_block,
                    targets,
                    ..
                } => {
                    stack.push(*default_block);
                    for &(_, t) in targets {
                        stack.push(t);
                    }
                }
                _ => return true,
            }
        }
        false
    }
}
