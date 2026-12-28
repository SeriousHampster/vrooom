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

//! SPIR-V `OpGroupNonUniform*` subgroup lowering across narrow (W=4) and wide
//! (`subgroup_size ∈ {8, 16, 32, 64}`) cooperative strip execution.
//!
//! ## Sections
//! - `emit_sg_store_*` / `emit_sg_load_comp_elem`: `SubgroupScratch` exchange helpers
//! - `emit_subgroup_identity` / `emit_subgroup_combine`: arithmetic/bitwise reduction identities
//! - `emit_subgroup_op`: elect, vote, ballot, broadcast, shuffle, quad, and clustered/scan ops

use super::*;

impl<'a> WaveLowerer<'a> {
    /// Emit the 4-bit shifted active-lane mask `(active_4bits as u64) << (cur_strip * 4)`
    /// and store it into `sg_scratch.strip_active[cur_strip]`.
    fn emit_sg_store_active_mask(&mut self) {
        let active4 = self.emit_active_bitmask_i32();
        let active64 = self.fb.ins().uextend(types::I64, active4);
        let cur_strip = self
            .strip_var_opt
            .map(|sv| self.fb.use_var(sv))
            .unwrap_or_else(|| self.fb.ins().iconst(types::I32, 0));
        let shift = self.fb.ins().ishl_imm_u(cur_strip, 2);
        let shift64 = self.fb.ins().uextend(types::I64, shift);
        let shifted = self.fb.ins().ishl(active64, shift64);
        self.emit_sg_store_strip_u64(offset_of!(SubgroupScratch, strip_active), shifted);
    }

    /// Emit a 4-bit predicate mask `pred_4bits & active_4bits` shifted by `cur_strip * 4`
    /// and store it into `sg_scratch.strip_pred[cur_strip]`.
    fn emit_sg_store_pred_mask(&mut self, pred: Value) {
        let active_bits = self.emit_active_bitmask_i32();
        let zero_v = self.zero_vec(types::I32X4);
        let nz = self.fb.ins().icmp(IntCC::NotEqual, pred, zero_v);
        let pred_hb = self.fb.ins().vhigh_bits(types::I8, nz);
        let pred_bits = self.fb.ins().uextend(types::I32, pred_hb);
        let masked = self.fb.ins().band(pred_bits, active_bits);
        let m64 = self.fb.ins().uextend(types::I64, masked);
        let cur_strip = self
            .strip_var_opt
            .map(|sv| self.fb.use_var(sv))
            .unwrap_or_else(|| self.fb.ins().iconst(types::I32, 0));
        let shift = self.fb.ins().ishl_imm_u(cur_strip, 2);
        let shift64 = self.fb.ins().uextend(types::I64, shift);
        let shifted = self.fb.ins().ishl(m64, shift64);
        self.emit_sg_store_strip_u64(offset_of!(SubgroupScratch, strip_pred), shifted);
    }

    /// Store all logical components (up to 4) of `comps` for the current strip into
    /// `sg_scratch.data32[c][strip*4..]` or `sg_scratch.data64[c][strip*4..]`.
    /// Returns `(scalar_ty, logical_comp_idx)` for each stored component.
    fn emit_sg_store_comps_lanes(
        &mut self,
        comps: &[Value],
    ) -> Result<Vec<(types::Type, usize)>, CompileError> {
        let cur_strip = self
            .strip_var_opt
            .map(|sv| self.fb.use_var(sv))
            .unwrap_or_else(|| self.fb.ins().iconst(types::I32, 0));
        let s64 = self.fb.ins().uextend(types::I64, cur_strip);
        let off16 = self.fb.ins().ishl_imm_u(s64, 4);
        let off32 = self.fb.ins().ishl_imm_u(s64, 5);
        let mf = MemFlagsData::trusted();
        let mut meta = Vec::with_capacity(4);
        let mut pos = 0usize;
        let mut comp_idx = 0usize;
        while pos < comps.len() {
            if comp_idx >= 4 {
                return Err(CompileError::Unsupported(
                    "cross-strip subgroup op exceeds 4 components".into(),
                ));
            }
            let vty = self.fb.func.dfg.value_type(comps[pos]);
            if vty == types::I64 || vty == types::F64 {
                let base_off = (offset_of!(SubgroupScratch, data64) + comp_idx * 512) as i32;
                let base_ptr = self.fb.ins().iadd(self.sg_scratch_write_ptr, off32);
                for lane in 0..4usize {
                    self.fb.ins().store(
                        mf,
                        comps[pos + lane],
                        base_ptr,
                        base_off + (lane * 8) as i32,
                    );
                }
                meta.push((vty, comp_idx));
                pos += 4;
            } else {
                let sty = if vty == types::F32X4 {
                    types::F32
                } else {
                    types::I32
                };
                let base_off = (offset_of!(SubgroupScratch, data32) + comp_idx * 256) as i32;
                let base_ptr = self.fb.ins().iadd(self.sg_scratch_write_ptr, off16);
                self.fb.ins().store(mf, comps[pos], base_ptr, base_off);
                meta.push((sty, comp_idx));
                pos += 1;
            }
            comp_idx += 1;
        }
        Ok(meta)
    }

    /// Load scalar element `lane_idx_i32` (`0..G`, masked to `G-1`) of logical component
    /// `comp_idx` with scalar type `sty` from `sg_scratch.data32` or `data64`.
    fn emit_sg_load_comp_elem(
        &mut self,
        sty: types::Type,
        comp_idx: usize,
        lane_idx_i32: Value,
    ) -> Value {
        let clamped = self
            .fb
            .ins()
            .band_imm_u(lane_idx_i32, (self.subgroup_size - 1) as i64);
        let idx64 = self.fb.ins().uextend(types::I64, clamped);
        let mf = MemFlagsData::trusted();
        if sty == types::I64 || sty == types::F64 {
            let byte_off = self.fb.ins().ishl_imm_u(idx64, 3);
            let addr = self.fb.ins().iadd(self.sg_scratch_read_ptr, byte_off);
            let base_off = (offset_of!(SubgroupScratch, data64) + comp_idx * 512) as i32;
            self.fb.ins().load(sty, mf, addr, base_off)
        } else {
            let byte_off = self.fb.ins().ishl_imm_u(idx64, 2);
            let addr = self.fb.ins().iadd(self.sg_scratch_read_ptr, byte_off);
            let base_off = (offset_of!(SubgroupScratch, data32) + comp_idx * 256) as i32;
            self.fb.ins().load(sty, mf, addr, base_off)
        }
    }

    fn emit_subgroup_identity(&mut self, op_kind: Op, sty: types::Type, int_bits: u32) -> Value {
        match (op_kind, sty) {
            (Op::GroupNonUniformFAdd, types::F64) => self.fb.ins().f64const(0.0),
            (Op::GroupNonUniformFAdd, _) => self.fb.ins().f32const(0.0),
            (Op::GroupNonUniformFMul, types::F64) => self.fb.ins().f64const(1.0),
            (Op::GroupNonUniformFMul, _) => self.fb.ins().f32const(1.0),
            (Op::GroupNonUniformFMin, types::F64) => self.fb.ins().f64const(f64::INFINITY),
            (Op::GroupNonUniformFMin, _) => self.fb.ins().f32const(f32::INFINITY),
            (Op::GroupNonUniformFMax, types::F64) => self.fb.ins().f64const(f64::NEG_INFINITY),
            (Op::GroupNonUniformFMax, _) => self.fb.ins().f32const(f32::NEG_INFINITY),
            (Op::GroupNonUniformIMul, _) => self.fb.ins().iconst(sty, 1),
            (Op::GroupNonUniformSMin, types::I64) => self.fb.ins().iconst(sty, i64::MAX),
            (Op::GroupNonUniformSMin, _) => {
                let max_v = match int_bits {
                    8 => i8::MAX as i64,
                    16 => i16::MAX as i64,
                    _ => i32::MAX as i64,
                };
                self.fb.ins().iconst(sty, max_v)
            }
            (Op::GroupNonUniformSMax, types::I64) => self.fb.ins().iconst(sty, i64::MIN),
            (Op::GroupNonUniformSMax, _) => {
                let min_v = match int_bits {
                    8 => i8::MIN as i64,
                    16 => i16::MIN as i64,
                    _ => i32::MIN as i64,
                };
                self.fb.ins().iconst(sty, min_v)
            }
            (Op::GroupNonUniformUMin, _) => {
                let umax_v = match int_bits {
                    8 => u8::MAX as i64,
                    16 => u16::MAX as i64,
                    _ => -1,
                };
                self.fb.ins().iconst(sty, umax_v)
            }
            (Op::GroupNonUniformBitwiseAnd | Op::GroupNonUniformLogicalAnd, _) => {
                self.fb.ins().iconst(sty, -1)
            }
            _ => self.fb.ins().iconst(sty, 0),
        }
    }

    fn emit_subgroup_combine(
        fb: &mut FunctionBuilder<'a>,
        op_kind: Op,
        a: Value,
        b: Value,
    ) -> Value {
        match op_kind {
            Op::GroupNonUniformIAdd => fb.ins().iadd(a, b),
            Op::GroupNonUniformFAdd => fb.ins().fadd(a, b),
            Op::GroupNonUniformIMul => fb.ins().imul(a, b),
            Op::GroupNonUniformFMul => fb.ins().fmul(a, b),
            Op::GroupNonUniformSMin => {
                let c = fb.ins().icmp(IntCC::SignedLessThan, a, b);
                fb.ins().select(c, a, b)
            }
            Op::GroupNonUniformUMin => {
                let c = fb.ins().icmp(IntCC::UnsignedLessThan, a, b);
                fb.ins().select(c, a, b)
            }
            Op::GroupNonUniformFMin => {
                let a_nan = fb.ins().fcmp(FloatCC::Unordered, a, a);
                let b_nan = fb.ins().fcmp(FloatCC::Unordered, b, b);
                let mn = fb.ins().fmin(a, b);
                let r1 = fb.ins().select(b_nan, a, mn);
                fb.ins().select(a_nan, b, r1)
            }
            Op::GroupNonUniformSMax => {
                let c = fb.ins().icmp(IntCC::SignedGreaterThan, a, b);
                fb.ins().select(c, a, b)
            }
            Op::GroupNonUniformUMax => {
                let c = fb.ins().icmp(IntCC::UnsignedGreaterThan, a, b);
                fb.ins().select(c, a, b)
            }
            Op::GroupNonUniformFMax => {
                let a_nan = fb.ins().fcmp(FloatCC::Unordered, a, a);
                let b_nan = fb.ins().fcmp(FloatCC::Unordered, b, b);
                let mx = fb.ins().fmax(a, b);
                let r1 = fb.ins().select(b_nan, a, mx);
                fb.ins().select(a_nan, b, r1)
            }
            Op::GroupNonUniformBitwiseAnd | Op::GroupNonUniformLogicalAnd => fb.ins().band(a, b),
            Op::GroupNonUniformBitwiseOr | Op::GroupNonUniformLogicalOr => fb.ins().bor(a, b),
            _ => fb.ins().bxor(a, b),
        }
    }

    pub(super) fn emit_subgroup_op(&mut self, inst: &SpirvInst) -> Result<(), CompileError> {
        let (rt, rid) = self.inst_result_pair(inst)?;
        let ops = &inst.operands;
        let sg = self.subgroup_size;
        // Strip-local wide-subgroup ballot ops use `subgroup_local_id_v` and 64-bit ballot words
        // whenever `sg > 4`, even when the shader has no yielding cross-strip ops (`PR34-1`).
        let wide_sg = self.stage == CompileStage::Compute && sg > 4;
        let wide = wide_sg && self.has_cross_strip_subgroup_ops;
        let g_mask_u64: u64 = if sg >= 64 { u64::MAX } else { (1u64 << sg) - 1 };

        // Validate ballot vector components are I32X4 before extractlane/uextend in wide/narrow paths.
        let check_ballot_vec =
            |fb: &FunctionBuilder<'a>, bv: &[Value]| -> Result<(), CompileError> {
                if bv.is_empty()
                    || !bv
                        .iter()
                        .all(|&x| fb.func.dfg.value_type(x) == types::I32X4)
                {
                    return Err(CompileError::Unsupported(
                        "GroupNonUniformBallot* requires I32X4 ballot vector".into(),
                    ));
                }
                Ok(())
            };
        let _ = &check_ballot_vec;
        let out = match inst.op {
            Op::GroupNonUniformElect => {
                if wide {
                    self.emit_sg_store_active_mask();
                    self.emit_subgroup_yield();
                    let act =
                        self.emit_sg_or_scratch_u64(offset_of!(SubgroupScratch, strip_active));
                    let first64 = self.fb.ins().ctz(act);
                    let first32 = self.fb.ins().ireduce(types::I32, first64);
                    let first_v = self.fb.ins().splat(types::I32X4, first32);
                    let eq_v = self
                        .fb
                        .ins()
                        .icmp(IntCC::Equal, self.subgroup_local_id_v, first_v);
                    SimdVal::Scalar(eq_v)
                } else {
                    let first = self.emit_first_active_lane_i32();
                    let neg1 = self.fb.ins().iconst(types::I32, -1);
                    let zero = self.fb.ins().iconst(types::I32, 0);
                    let mut v = self.splat_i32(0);
                    for lane in 0..4u8 {
                        let is_first = self.fb.ins().icmp_imm_u(IntCC::Equal, first, lane as i64);
                        let m = self.fb.ins().select(is_first, neg1, zero);
                        v = self.fb.ins().insertlane(v, m, lane);
                    }
                    SimdVal::Scalar(v)
                }
            }
            Op::GroupNonUniformAll
            | Op::GroupNonUniformAny
            | Op::GroupNonUniformQuadAllKHR
            | Op::GroupNonUniformQuadAnyKHR => {
                let is_quad = matches!(
                    inst.op,
                    Op::GroupNonUniformQuadAllKHR | Op::GroupNonUniformQuadAnyKHR
                );
                let pred_op_idx = if is_quad { 2 } else { 3 };
                let pred = self.eval_val(ops[pred_op_idx])?.as_scalar()?;
                let is_all = matches!(
                    inst.op,
                    Op::GroupNonUniformAll | Op::GroupNonUniformQuadAllKHR
                );
                if wide && !is_quad {
                    self.emit_sg_store_active_mask();
                    self.emit_sg_store_pred_mask(pred);
                    self.emit_subgroup_yield();
                    let act =
                        self.emit_sg_or_scratch_u64(offset_of!(SubgroupScratch, strip_active));
                    let prd = self.emit_sg_or_scratch_u64(offset_of!(SubgroupScratch, strip_pred));
                    let res_b = if is_all {
                        self.fb.ins().icmp(IntCC::Equal, prd, act)
                    } else {
                        self.fb.ins().icmp_imm_u(IntCC::NotEqual, prd, 0)
                    };
                    let neg1 = self.fb.ins().iconst(types::I32, -1);
                    let zero = self.fb.ins().iconst(types::I32, 0);
                    let s = self.fb.ins().select(res_b, neg1, zero);
                    SimdVal::Scalar(self.fb.ins().splat(types::I32X4, s))
                } else {
                    let active_bits = self.emit_active_bitmask_i32();
                    let zero = self.fb.ins().iconst(types::I32, 0);
                    let mut pred_bits = zero;
                    for lane in 0..4u8 {
                        let p = self.fb.ins().extractlane(pred, lane);
                        let on = self.fb.ins().icmp_imm_u(IntCC::NotEqual, p, 0);
                        let b = self.fb.ins().iconst(types::I32, 1i64 << lane);
                        let add = self.fb.ins().select(on, b, zero);
                        pred_bits = self.fb.ins().bor(pred_bits, add);
                    }
                    let masked = self.fb.ins().band(pred_bits, active_bits);
                    let res_b = if is_all {
                        self.fb.ins().icmp(IntCC::Equal, masked, active_bits)
                    } else {
                        self.fb.ins().icmp_imm_u(IntCC::NotEqual, masked, 0)
                    };
                    let neg1 = self.fb.ins().iconst(types::I32, -1);
                    let s = self.fb.ins().select(res_b, neg1, zero);
                    SimdVal::Scalar(self.fb.ins().splat(types::I32X4, s))
                }
            }
            Op::GroupNonUniformAllEqual => {
                let mut val = self.eval_val(ops[3])?;
                if let Some(op_ty) = self.value_type_id(ops[3]) {
                    if let Some((w, _)) = self.int_scalar_info(op_ty) {
                        if w == 8 || w == 16 {
                            val =
                                self.map_unary(&val, |s, v| s.normalize_small_int_vec(v, w, false));
                        }
                    }
                }
                let comps = val.as_components();
                if wide {
                    self.emit_sg_store_active_mask();
                    let meta = self.emit_sg_store_comps_lanes(&comps)?;
                    self.emit_subgroup_yield();
                    let act =
                        self.emit_sg_or_scratch_u64(offset_of!(SubgroupScratch, strip_active));
                    let first64 = self.fb.ins().ctz(act);
                    let first32 = self.fb.ins().ireduce(types::I32, first64);
                    let mut refs = Vec::with_capacity(meta.len());
                    for &(sty, cidx) in &meta {
                        refs.push(self.emit_sg_load_comp_elem(sty, cidx, first32));
                    }
                    let rem_var = self.fb.declare_var(types::I64);
                    let eq_var = self.fb.declare_var(types::I8);
                    self.fb.def_var(rem_var, act);
                    let one8 = self.fb.ins().iconst(types::I8, 1);
                    self.fb.def_var(eq_var, one8);
                    let hdr = self.fb.create_block();
                    let body = self.fb.create_block();
                    let done = self.fb.create_block();
                    self.fb.ins().jump(hdr, &[]);
                    self.fb.switch_to_block(hdr);
                    let rem = self.fb.use_var(rem_var);
                    let has_more = self.fb.ins().icmp_imm_u(IntCC::NotEqual, rem, 0);
                    self.fb.ins().brif(has_more, body, &[], done, &[]);
                    self.fb.switch_to_block(body);
                    let lane64 = self.fb.ins().ctz(rem);
                    let lane32 = self.fb.ins().ireduce(types::I32, lane64);
                    let rem_m1 = self.fb.ins().iadd_imm_u(rem, -1);
                    let rem_next = self.fb.ins().band(rem, rem_m1);
                    self.fb.def_var(rem_var, rem_next);
                    let mut cur_eq = self.fb.use_var(eq_var);
                    for (&(sty, cidx), &rv) in meta.iter().zip(refs.iter()) {
                        let lv = self.emit_sg_load_comp_elem(sty, cidx, lane32);
                        let cmp = if sty == types::F32 || sty == types::F64 {
                            self.fb.ins().fcmp(FloatCC::Equal, lv, rv)
                        } else {
                            self.fb.ins().icmp(IntCC::Equal, lv, rv)
                        };
                        cur_eq = self.fb.ins().band(cur_eq, cmp);
                    }
                    self.fb.def_var(eq_var, cur_eq);
                    self.fb.ins().jump(hdr, &[]);
                    self.fb.switch_to_block(done);
                    let all_eq = self.fb.use_var(eq_var);
                    let neg1 = self.fb.ins().iconst(types::I32, -1);
                    let zero = self.fb.ins().iconst(types::I32, 0);
                    let s = self.fb.ins().select(all_eq, neg1, zero);
                    SimdVal::Scalar(self.fb.ins().splat(types::I32X4, s))
                } else {
                    let first = self.emit_first_active_lane_i32();
                    let mask = self.fb.use_var(self.exec_mask_var);
                    let mut all_eq = self.fb.ins().iconst(types::I8, 1);
                    let mut pos = 0usize;
                    while pos < comps.len() {
                        let (lanes, sty, step) = self.extract_4_lanes(&comps, pos);
                        let ref_val = self.select_lane_4(lanes, first);
                        for lane in 0..4u8 {
                            let m = self.fb.ins().extractlane(mask, lane);
                            let active = self.fb.ins().icmp_imm_u(IntCC::NotEqual, m, 0);
                            let eq = if sty == types::F32 || sty == types::F64 {
                                self.fb
                                    .ins()
                                    .fcmp(FloatCC::Equal, lanes[lane as usize], ref_val)
                            } else {
                                self.fb
                                    .ins()
                                    .icmp(IntCC::Equal, lanes[lane as usize], ref_val)
                            };
                            let one = self.fb.ins().iconst(types::I8, 1);
                            let lane_ok = self.fb.ins().select(active, eq, one);
                            all_eq = self.fb.ins().band(all_eq, lane_ok);
                        }
                        pos += step;
                    }
                    let neg1 = self.fb.ins().iconst(types::I32, -1);
                    let zero = self.fb.ins().iconst(types::I32, 0);
                    let s = self.fb.ins().select(all_eq, neg1, zero);
                    SimdVal::Scalar(self.fb.ins().splat(types::I32X4, s))
                }
            }
            Op::GroupNonUniformBroadcast
            | Op::GroupNonUniformBroadcastFirst
            | Op::GroupNonUniformQuadBroadcast => {
                let comps = self.eval_val(ops[3])?.as_components();
                let is_quad = inst.op == Op::GroupNonUniformQuadBroadcast;
                let mut out_comps = Vec::with_capacity(comps.len());
                if wide && !is_quad {
                    if inst.op == Op::GroupNonUniformBroadcastFirst {
                        self.emit_sg_store_active_mask();
                        let meta = self.emit_sg_store_comps_lanes(&comps)?;
                        self.emit_subgroup_yield();
                        let act =
                            self.emit_sg_or_scratch_u64(offset_of!(SubgroupScratch, strip_active));
                        let first64 = self.fb.ins().ctz(act);
                        let first32 = self.fb.ins().ireduce(types::I32, first64);
                        for &(sty, cidx) in &meta {
                            let chosen = self.emit_sg_load_comp_elem(sty, cidx, first32);
                            self.pack_4_lanes(
                                [chosen, chosen, chosen, chosen],
                                sty,
                                &mut out_comps,
                            );
                        }
                    } else {
                        let bar_start = self.barriers.len();
                        let id_v = self.eval_val(ops[4])?.as_scalar()?;
                        let (id_var, id_idx) =
                            self.new_scoped_tracked_var(types::I32X4, id_v, bar_start);
                        let meta = self.emit_sg_store_comps_lanes(&comps)?;
                        self.emit_subgroup_yield();
                        let id_resumed = self.fb.use_var(id_var);
                        let id_lanes = [
                            self.fb.ins().extractlane(id_resumed, 0),
                            self.fb.ins().extractlane(id_resumed, 1),
                            self.fb.ins().extractlane(id_resumed, 2),
                            self.fb.ins().extractlane(id_resumed, 3),
                        ];
                        for &(sty, cidx) in &meta {
                            let out_l = [
                                self.emit_sg_load_comp_elem(sty, cidx, id_lanes[0]),
                                self.emit_sg_load_comp_elem(sty, cidx, id_lanes[1]),
                                self.emit_sg_load_comp_elem(sty, cidx, id_lanes[2]),
                                self.emit_sg_load_comp_elem(sty, cidx, id_lanes[3]),
                            ];
                            self.pack_4_lanes(out_l, sty, &mut out_comps);
                        }
                        self.close_scoped_vars(&[id_idx], bar_start);
                    }
                } else if inst.op == Op::GroupNonUniformBroadcastFirst {
                    let target_idx = self.emit_first_active_lane_i32();
                    let mut pos = 0usize;
                    while pos < comps.len() {
                        let (lanes, sty, step) = self.extract_4_lanes(&comps, pos);
                        let chosen = self.select_lane_4(lanes, target_idx);
                        self.pack_4_lanes([chosen, chosen, chosen, chosen], sty, &mut out_comps);
                        pos += step;
                    }
                } else {
                    let id_v = self.eval_val(ops[4])?.as_scalar()?;
                    let id_lanes = [
                        self.fb.ins().extractlane(id_v, 0),
                        self.fb.ins().extractlane(id_v, 1),
                        self.fb.ins().extractlane(id_v, 2),
                        self.fb.ins().extractlane(id_v, 3),
                    ];
                    let mut pos = 0usize;
                    while pos < comps.len() {
                        let (lanes, sty, step) = self.extract_4_lanes(&comps, pos);
                        let out_l = [
                            self.select_lane_4(lanes, id_lanes[0]),
                            self.select_lane_4(lanes, id_lanes[1]),
                            self.select_lane_4(lanes, id_lanes[2]),
                            self.select_lane_4(lanes, id_lanes[3]),
                        ];
                        self.pack_4_lanes(out_l, sty, &mut out_comps);
                        pos += step;
                    }
                }
                if out_comps.len() == 1 {
                    SimdVal::Scalar(out_comps[0])
                } else {
                    SimdVal::Vector(out_comps)
                }
            }
            Op::GroupNonUniformBallot => {
                let pred = self.eval_val(ops[3])?.as_scalar()?;
                if wide {
                    self.emit_sg_store_pred_mask(pred);
                    self.emit_subgroup_yield();
                    let ballot64 =
                        self.emit_sg_or_scratch_u64(offset_of!(SubgroupScratch, strip_pred));
                    let lo32 = self.fb.ins().ireduce(types::I32, ballot64);
                    let hi64 = self.fb.ins().ushr_imm_u(ballot64, 32);
                    let hi32 = self.fb.ins().ireduce(types::I32, hi64);
                    let x = self.fb.ins().splat(types::I32X4, lo32);
                    let y = self.fb.ins().splat(types::I32X4, hi32);
                    let z = self.splat_i32(0);
                    SimdVal::Vector(vec![x, y, z, z])
                } else {
                    let active_bits = self.emit_active_bitmask_i32();
                    let zero = self.fb.ins().iconst(types::I32, 0);
                    let mut pred_bits = zero;
                    for lane in 0..4u8 {
                        let p = self.fb.ins().extractlane(pred, lane);
                        let on = self.fb.ins().icmp_imm_u(IntCC::NotEqual, p, 0);
                        let b = self.fb.ins().iconst(types::I32, 1i64 << lane);
                        let add = self.fb.ins().select(on, b, zero);
                        pred_bits = self.fb.ins().bor(pred_bits, add);
                    }
                    let ballot = self.fb.ins().band(pred_bits, active_bits);
                    let x = self.fb.ins().splat(types::I32X4, ballot);
                    let z = self.splat_i32(0);
                    SimdVal::Vector(vec![x, z, z, z])
                }
            }
            Op::GroupNonUniformInverseBallot => {
                let bv = self.eval_val(ops[3])?.as_components();
                if bv.is_empty() {
                    return Err(CompileError::Unsupported(
                        "GroupNonUniformInverseBallot requires non-empty ballot vector".into(),
                    ));
                }
                let neg1 = self.fb.ins().iconst(types::I32, -1);
                let zero = self.fb.ins().iconst(types::I32, 0);
                let mut v = self.splat_i32(0);
                if wide_sg {
                    for lane in 0..4u8 {
                        let lid = self.fb.ins().extractlane(self.subgroup_local_id_v, lane);
                        let w0 = self.fb.ins().extractlane(bv[0], lane);
                        let word = if bv.len() > 1 {
                            let w1 = self.fb.ins().extractlane(bv[1], lane);
                            let hi = self.fb.ins().icmp_imm_u(
                                IntCC::UnsignedGreaterThanOrEqual,
                                lid,
                                32,
                            );
                            self.fb.ins().select(hi, w1, w0)
                        } else {
                            w0
                        };
                        let bit_idx = self.fb.ins().band_imm_u(lid, 31);
                        let shifted = self.fb.ins().ushr(word, bit_idx);
                        let bit = self.fb.ins().band_imm_u(shifted, 1);
                        let on = self.fb.ins().icmp_imm_u(IntCC::NotEqual, bit, 0);
                        let m = self.fb.ins().select(on, neg1, zero);
                        v = self.fb.ins().insertlane(v, m, lane);
                    }
                } else {
                    for lane in 0..4u8 {
                        let w = self.fb.ins().extractlane(bv[0], lane);
                        let bit = self.fb.ins().band_imm_u(w, 1i64 << lane);
                        let on = self.fb.ins().icmp_imm_u(IntCC::NotEqual, bit, 0);
                        let m = self.fb.ins().select(on, neg1, zero);
                        v = self.fb.ins().insertlane(v, m, lane);
                    }
                }
                SimdVal::Scalar(v)
            }
            Op::GroupNonUniformBallotBitExtract => {
                let bv = self.eval_val(ops[3])?.as_components();
                if bv.len() < 4 {
                    return Err(CompileError::Unsupported(
                        "GroupNonUniformBallotBitExtract requires uvec4 ballot".into(),
                    ));
                }
                check_ballot_vec(&self.fb, &bv)?;
                let idx_v = self.eval_val(ops[4])?.as_scalar()?;
                if self.fb.func.dfg.value_type(idx_v) != types::I32X4 {
                    return Err(CompileError::Unsupported(
                        "GroupNonUniformBallotBitExtract index must be I32X4".into(),
                    ));
                }
                let neg1 = self.fb.ins().iconst(types::I32, -1);
                let zero = self.fb.ins().iconst(types::I32, 0);
                let mut v = self.splat_i32(0);
                for lane in 0..4u8 {
                    let idx = self.fb.ins().extractlane(idx_v, lane);
                    let word_idx = self.fb.ins().ushr_imm_u(idx, 5);
                    let bit_idx = self.fb.ins().band_imm_u(idx, 31);
                    let w0 = self.fb.ins().extractlane(bv[0], lane);
                    let w1 = self.fb.ins().extractlane(bv[1], lane);
                    let w2 = self.fb.ins().extractlane(bv[2], lane);
                    let w3 = self.fb.ins().extractlane(bv[3], lane);
                    let word = self.select_lane_4([w0, w1, w2, w3], word_idx);
                    let shifted = self.fb.ins().ushr(word, bit_idx);
                    let bit = self.fb.ins().band_imm_u(shifted, 1);
                    let on = self.fb.ins().icmp_imm_u(IntCC::NotEqual, bit, 0);
                    let m = self.fb.ins().select(on, neg1, zero);
                    v = self.fb.ins().insertlane(v, m, lane);
                }
                SimdVal::Scalar(v)
            }
            Op::GroupNonUniformBallotBitCount => {
                let group_op = ops[3];
                let bv = self.eval_val(ops[4])?.as_components();
                check_ballot_vec(&self.fb, &bv)?;
                let mut v = self.splat_i32(0);
                if wide_sg {
                    let gm_v = self.fb.ins().iconst(types::I64, g_mask_u64 as i64);
                    let one64 = self.fb.ins().iconst(types::I64, 1);
                    let all64 = self.fb.ins().iconst(types::I64, -1);
                    let c63 = self.fb.ins().iconst(types::I64, 63);
                    for lane in 0..4u8 {
                        let w0 = self.fb.ins().extractlane(bv[0], lane);
                        let mut b64 = self.fb.ins().uextend(types::I64, w0);
                        if bv.len() > 1 {
                            let w1 = self.fb.ins().extractlane(bv[1], lane);
                            let w1_64 = self.fb.ins().uextend(types::I64, w1);
                            let w1_hi = self.fb.ins().ishl_imm_u(w1_64, 32);
                            b64 = self.fb.ins().bor(b64, w1_hi);
                        }
                        let masked = match group_op {
                            1 => {
                                let lid = self.fb.ins().extractlane(self.subgroup_local_id_v, lane);
                                let lid64 = self.fb.ins().uextend(types::I64, lid);
                                let rsh = self.fb.ins().isub(c63, lid64);
                                let le = self.fb.ins().ushr(all64, rsh);
                                let m = self.fb.ins().band(le, gm_v);
                                self.fb.ins().band(b64, m)
                            }
                            2 => {
                                let lid = self.fb.ins().extractlane(self.subgroup_local_id_v, lane);
                                let lid64 = self.fb.ins().uextend(types::I64, lid);
                                let sh = self.fb.ins().ishl(one64, lid64);
                                let lt = self.fb.ins().iadd_imm_u(sh, -1);
                                let m = self.fb.ins().band(lt, gm_v);
                                self.fb.ins().band(b64, m)
                            }
                            _ => self.fb.ins().band(b64, gm_v),
                        };
                        let cnt64 = self.fb.ins().popcnt(masked);
                        let cnt32 = self.fb.ins().ireduce(types::I32, cnt64);
                        v = self.fb.ins().insertlane(v, cnt32, lane);
                    }
                } else {
                    let le_masks = [1i64, 3, 7, 15];
                    let lt_masks = [0i64, 1, 3, 7];
                    for lane in 0..4u8 {
                        let w0 = self.fb.ins().extractlane(bv[0], lane);
                        let m = match group_op {
                            1 => le_masks[lane as usize],
                            2 => lt_masks[lane as usize],
                            _ => 0xF,
                        };
                        let bits = self.fb.ins().band_imm_u(w0, m);
                        let cnt = self.fb.ins().popcnt(bits);
                        v = self.fb.ins().insertlane(v, cnt, lane);
                    }
                }
                SimdVal::Scalar(v)
            }
            Op::GroupNonUniformBallotFindLSB | Op::GroupNonUniformBallotFindMSB => {
                let is_lsb = inst.op == Op::GroupNonUniformBallotFindLSB;
                let bv = self.eval_val(ops[3])?.as_components();
                check_ballot_vec(&self.fb, &bv)?;
                let mut v = self.splat_i32(0);
                if wide_sg {
                    let gm_v = self.fb.ins().iconst(types::I64, g_mask_u64 as i64);
                    let c63 = self.fb.ins().iconst(types::I32, 63);
                    for lane in 0..4u8 {
                        let w0 = self.fb.ins().extractlane(bv[0], lane);
                        let mut b64 = self.fb.ins().uextend(types::I64, w0);
                        if bv.len() > 1 {
                            let w1 = self.fb.ins().extractlane(bv[1], lane);
                            let w1_64 = self.fb.ins().uextend(types::I64, w1);
                            let w1_hi = self.fb.ins().ishl_imm_u(w1_64, 32);
                            b64 = self.fb.ins().bor(b64, w1_hi);
                        }
                        let bits = self.fb.ins().band(b64, gm_v);
                        let r = if is_lsb {
                            let z = self.fb.ins().ctz(bits);
                            self.fb.ins().ireduce(types::I32, z)
                        } else {
                            let lz64 = self.fb.ins().clz(bits);
                            let lz32 = self.fb.ins().ireduce(types::I32, lz64);
                            self.fb.ins().isub(c63, lz32)
                        };
                        v = self.fb.ins().insertlane(v, r, lane);
                    }
                } else {
                    let c31 = self.fb.ins().iconst(types::I32, 31);
                    for lane in 0..4u8 {
                        let w0 = self.fb.ins().extractlane(bv[0], lane);
                        let bits = self.fb.ins().band_imm_u(w0, 0xF);
                        let r = if is_lsb {
                            self.fb.ins().ctz(bits)
                        } else {
                            let lz = self.fb.ins().clz(bits);
                            self.fb.ins().isub(c31, lz)
                        };
                        v = self.fb.ins().insertlane(v, r, lane);
                    }
                }
                SimdVal::Scalar(v)
            }
            Op::GroupNonUniformShuffle
            | Op::GroupNonUniformShuffleXor
            | Op::GroupNonUniformShuffleUp
            | Op::GroupNonUniformShuffleDown
            | Op::GroupNonUniformQuadSwap
            | Op::GroupNonUniformRotateKHR => {
                let comps = self.eval_val(ops[3])?.as_components();
                let rot_cs_opt = if inst.op == Op::GroupNonUniformRotateKHR {
                    Some(
                        ops.get(5)
                            .and_then(|&cid| self.const_u32(cid))
                            .unwrap_or(sg)
                            .clamp(1, sg),
                    )
                } else {
                    None
                };
                let needs_wide = wide
                    && inst.op != Op::GroupNonUniformQuadSwap
                    && rot_cs_opt.map(|cs| cs > 4).unwrap_or(true);
                let mut out_comps = Vec::with_capacity(comps.len());
                if needs_wide {
                    let bar_start = self.barriers.len();
                    let arg_v = self.eval_val(ops[4])?.as_scalar()?;
                    let (arg_var, arg_idx) =
                        self.new_scoped_tracked_var(types::I32X4, arg_v, bar_start);
                    let meta = self.emit_sg_store_comps_lanes(&comps)?;
                    self.emit_subgroup_yield();
                    let arg_resumed = self.fb.use_var(arg_var);
                    let mut src_lanes = [Value::from_u32(0); 4];
                    if let Some(cs) = rot_cs_opt {
                        let cs_mask = (cs - 1) as i64;
                        let base_mask = !cs_mask;
                        for lane in 0..4u8 {
                            let d = self.fb.ins().extractlane(arg_resumed, lane);
                            let lid = self.fb.ins().extractlane(self.subgroup_local_id_v, lane);
                            let lane_base = self.fb.ins().band_imm_u(lid, base_mask);
                            let sum = self.fb.ins().iadd(lid, d);
                            let wrapped = self.fb.ins().band_imm_u(sum, cs_mask);
                            src_lanes[lane as usize] = self.fb.ins().bor(wrapped, lane_base);
                        }
                    } else {
                        for lane in 0..4u8 {
                            let a = self.fb.ins().extractlane(arg_resumed, lane);
                            let lid = self.fb.ins().extractlane(self.subgroup_local_id_v, lane);
                            src_lanes[lane as usize] = match inst.op {
                                Op::GroupNonUniformShuffle => a,
                                Op::GroupNonUniformShuffleXor => self.fb.ins().bxor(lid, a),
                                Op::GroupNonUniformShuffleUp => self.fb.ins().isub(lid, a),
                                _ => self.fb.ins().iadd(lid, a),
                            };
                        }
                    }
                    for &(sty, cidx) in &meta {
                        let out_l = [
                            self.emit_sg_load_comp_elem(sty, cidx, src_lanes[0]),
                            self.emit_sg_load_comp_elem(sty, cidx, src_lanes[1]),
                            self.emit_sg_load_comp_elem(sty, cidx, src_lanes[2]),
                            self.emit_sg_load_comp_elem(sty, cidx, src_lanes[3]),
                        ];
                        self.pack_4_lanes(out_l, sty, &mut out_comps);
                    }
                    self.close_scoped_vars(&[arg_idx], bar_start);
                } else {
                    let mut src_lanes = [Value::from_u32(0); 4];
                    if inst.op == Op::GroupNonUniformQuadSwap {
                        let dir = self.const_u32(ops[4]).unwrap_or(0);
                        let xor_m = match dir {
                            0 => 1u8,
                            1 => 2u8,
                            _ => 3u8,
                        };
                        for lane in 0..4u8 {
                            src_lanes[lane as usize] =
                                self.fb.ins().iconst(types::I32, (lane ^ xor_m) as i64);
                        }
                    } else if inst.op == Op::GroupNonUniformRotateKHR {
                        let delta_v = self.eval_val(ops[4])?.as_scalar()?;
                        let cs = rot_cs_opt.unwrap_or(4).clamp(1, 4);
                        let cs_mask = (cs - 1) as i64;
                        let base_mask = !cs_mask;
                        for lane in 0..4u8 {
                            let d = self.fb.ins().extractlane(delta_v, lane);
                            let lane_base = (lane as i64) & base_mask;
                            let sum = self.fb.ins().iadd_imm_u(d, lane as i64);
                            let wrapped = self.fb.ins().band_imm_u(sum, cs_mask);
                            src_lanes[lane as usize] = self.fb.ins().bor_imm_u(wrapped, lane_base);
                        }
                    } else {
                        let arg_v = self.eval_val(ops[4])?.as_scalar()?;
                        for lane in 0..4u8 {
                            let a = self.fb.ins().extractlane(arg_v, lane);
                            let l_const = self.fb.ins().iconst(types::I32, lane as i64);
                            src_lanes[lane as usize] = match inst.op {
                                Op::GroupNonUniformShuffle => a,
                                Op::GroupNonUniformShuffleXor => self.fb.ins().bxor(l_const, a),
                                Op::GroupNonUniformShuffleUp => self.fb.ins().isub(l_const, a),
                                _ => self.fb.ins().iadd(l_const, a),
                            };
                        }
                    }
                    let mut pos = 0usize;
                    while pos < comps.len() {
                        let (lanes, sty, step) = self.extract_4_lanes(&comps, pos);
                        let mut out_l = [lanes[0]; 4];
                        for lane in 0..4 {
                            out_l[lane] = self.select_lane_4(lanes, src_lanes[lane]);
                        }
                        self.pack_4_lanes(out_l, sty, &mut out_comps);
                        pos += step;
                    }
                }
                if out_comps.len() == 1 {
                    SimdVal::Scalar(out_comps[0])
                } else {
                    SimdVal::Vector(out_comps)
                }
            }
            _ => {
                // Arithmetic / Bitwise / Logical Subgroup Reductions & Scans
                let group_op = ops[3];
                let op_kind = inst.op;
                let int_bits = self.int_scalar_info(rt).map(|(w, _)| w).unwrap_or(32);
                let mut val = self.eval_val(ops[4])?;
                if int_bits == 8 || int_bits == 16 {
                    if matches!(
                        op_kind,
                        Op::GroupNonUniformSMin
                            | Op::GroupNonUniformSMax
                            | Op::GroupNonUniformUMin
                            | Op::GroupNonUniformUMax
                    ) {
                        let signed =
                            matches!(op_kind, Op::GroupNonUniformSMin | Op::GroupNonUniformSMax);
                        val = self
                            .map_unary(&val, |s, v| s.normalize_small_int_vec(v, int_bits, signed));
                    }
                }
                let comps = val.as_components();
                let cluster_size = ops
                    .get(5)
                    .and_then(|&cid| self.const_u32(cid))
                    .unwrap_or(sg);
                let needs_wide = wide && !(group_op == 3 && cluster_size <= 4);

                let mask = self.fb.use_var(self.exec_mask_var);
                let mut active_b = [Value::from_u32(0); 4];
                for lane in 0..4u8 {
                    let m = self.fb.ins().extractlane(mask, lane);
                    active_b[lane as usize] = self.fb.ins().icmp_imm_u(IntCC::NotEqual, m, 0);
                }

                let mut out_comps = Vec::with_capacity(comps.len());
                if needs_wide {
                    let bar_start = self.barriers.len();
                    let is_scan = group_op == 1 || group_op == 2;
                    let mut saved_comp_vars: Vec<Variable> = Vec::new();
                    let mut scoped_idxs: Vec<Option<usize>> = Vec::new();
                    if is_scan {
                        for &cv in &comps {
                            let cty = self.fb.func.dfg.value_type(cv);
                            let (v, idx) = self.new_scoped_tracked_var(cty, cv, bar_start);
                            saved_comp_vars.push(v);
                            scoped_idxs.push(idx);
                        }
                    }

                    // 1. Store this strip's active mask and its 4-lane reduced value per component
                    //    into `sg_scratch.data32[c][cur_strip]` / `data64[c][cur_strip]`.
                    self.emit_sg_store_active_mask();
                    let cur_strip = self
                        .strip_var_opt
                        .map(|sv| self.fb.use_var(sv))
                        .unwrap_or_else(|| self.fb.ins().iconst(types::I32, 0));
                    let s64 = self.fb.ins().uextend(types::I64, cur_strip);
                    let off4 = self.fb.ins().ishl_imm_u(s64, 2);
                    let off8 = self.fb.ins().ishl_imm_u(s64, 3);
                    let mf = MemFlagsData::trusted();
                    let mut meta: Vec<(types::Type, usize)> = Vec::with_capacity(4);
                    let mut pos = 0usize;
                    let mut cidx = 0usize;
                    while pos < comps.len() {
                        if cidx >= 4 {
                            return Err(CompileError::Unsupported(
                                "cross-strip subgroup reduction exceeds 4 components".into(),
                            ));
                        }
                        let (raw, sty, step) = self.extract_4_lanes(&comps, pos);
                        let id_val = self.emit_subgroup_identity(op_kind, sty, int_bits);
                        let mut has_acc = self.fb.ins().iconst(types::I8, 0);
                        let mut acc = id_val;
                        for lane in 0..4 {
                            let comb =
                                Self::emit_subgroup_combine(&mut self.fb, op_kind, acc, raw[lane]);
                            let next = self.fb.ins().select(has_acc, comb, raw[lane]);
                            acc = self.fb.ins().select(active_b[lane], next, acc);
                            has_acc = self.fb.ins().bor(has_acc, active_b[lane]);
                        }
                        if sty == types::I64 || sty == types::F64 {
                            let base_off =
                                (offset_of!(SubgroupScratch, data64) + cidx * 512) as i32;
                            let addr = self.fb.ins().iadd(self.sg_scratch_write_ptr, off8);
                            self.fb.ins().store(mf, acc, addr, base_off);
                        } else {
                            let base_off =
                                (offset_of!(SubgroupScratch, data32) + cidx * 256) as i32;
                            let addr = self.fb.ins().iadd(self.sg_scratch_write_ptr, off4);
                            self.fb.ins().store(mf, acc, addr, base_off);
                        }
                        meta.push((sty, cidx));
                        pos += step;
                        cidx += 1;
                    }

                    // 2. Yield so all K = G / 4 strips finish writing their strip reductions!
                    self.emit_subgroup_yield();

                    // 3. Combine strips `[p_start, p_end)` in L1 `sg_scratch` (pure Cranelift loop).
                    let k_strips = (sg / 4).clamp(2, 16);
                    let cur_strip_r = self
                        .strip_var_opt
                        .map(|sv| self.fb.use_var(sv))
                        .unwrap_or_else(|| self.fb.ins().iconst(types::I32, 0));
                    let (p_start, p_end) = if is_scan {
                        (self.fb.ins().iconst(types::I32, 0), cur_strip_r)
                    } else if group_op == 3 {
                        let cs_strips = (cluster_size / 4).clamp(2, k_strips);
                        let ps = self
                            .fb
                            .ins()
                            .band_imm_u(cur_strip_r, !((cs_strips - 1) as i64));
                        let pe = self.fb.ins().iadd_imm_u(ps, cs_strips as i64);
                        (ps, pe)
                    } else {
                        (
                            self.fb.ins().iconst(types::I32, 0),
                            self.fb.ins().iconst(types::I32, k_strips as i64),
                        )
                    };

                    let resumed_comps: Vec<Value> = if is_scan {
                        saved_comp_vars
                            .iter()
                            .map(|&v| self.fb.use_var(v))
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let resumed_active_b: [Value; 4] = if is_scan {
                        let m_r = self.fb.use_var(self.exec_mask_var);
                        let mut ab = [Value::from_u32(0); 4];
                        for lane in 0..4u8 {
                            let ml = self.fb.ins().extractlane(m_r, lane);
                            ab[lane as usize] = self.fb.ins().icmp_imm_u(IntCC::NotEqual, ml, 0);
                        }
                        ab
                    } else {
                        [Value::from_u32(0); 4]
                    };

                    let mut rpos = 0usize;
                    for &(sty, cidx) in &meta {
                        let id_val = self.emit_subgroup_identity(op_kind, sty, int_bits);
                        let p_var = self.fb.declare_var(types::I32);
                        let acc_var = self.fb.declare_var(sty);
                        let has_var = self.fb.declare_var(types::I8);
                        self.fb.def_var(p_var, p_start);
                        self.fb.def_var(acc_var, id_val);
                        let z8 = self.fb.ins().iconst(types::I8, 0);
                        self.fb.def_var(has_var, z8);

                        let hdr = self.fb.create_block();
                        let body = self.fb.create_block();
                        let active_blk = self.fb.create_block();
                        let step_blk = self.fb.create_block();
                        let done = self.fb.create_block();
                        self.fb.ins().jump(hdr, &[]);

                        self.fb.switch_to_block(hdr);
                        let p = self.fb.use_var(p_var);
                        let more = self.fb.ins().icmp(IntCC::UnsignedLessThan, p, p_end);
                        self.fb.ins().brif(more, body, &[], done, &[]);

                        self.fb.switch_to_block(body);
                        let p64 = self.fb.ins().uextend(types::I64, p);
                        let sa_off = self.fb.ins().ishl_imm_u(p64, 3);
                        let sa_addr = self.fb.ins().iadd(self.sg_scratch_read_ptr, sa_off);
                        let sa = self.fb.ins().load(
                            types::I64,
                            mf,
                            sa_addr,
                            offset_of!(SubgroupScratch, strip_active) as i32,
                        );
                        let sa_nz = self.fb.ins().icmp_imm_u(IntCC::NotEqual, sa, 0);
                        self.fb.ins().brif(sa_nz, active_blk, &[], step_blk, &[]);

                        self.fb.switch_to_block(active_blk);
                        let sv = if sty == types::I64 || sty == types::F64 {
                            let d_off = self.fb.ins().ishl_imm_u(p64, 3);
                            let d_addr = self.fb.ins().iadd(self.sg_scratch_read_ptr, d_off);
                            let base_off =
                                (offset_of!(SubgroupScratch, data64) + cidx * 512) as i32;
                            self.fb.ins().load(sty, mf, d_addr, base_off)
                        } else {
                            let d_off = self.fb.ins().ishl_imm_u(p64, 2);
                            let d_addr = self.fb.ins().iadd(self.sg_scratch_read_ptr, d_off);
                            let base_off =
                                (offset_of!(SubgroupScratch, data32) + cidx * 256) as i32;
                            self.fb.ins().load(sty, mf, d_addr, base_off)
                        };
                        let cur_acc = self.fb.use_var(acc_var);
                        let cur_has = self.fb.use_var(has_var);
                        let comb = Self::emit_subgroup_combine(&mut self.fb, op_kind, cur_acc, sv);
                        let next_acc = self.fb.ins().select(cur_has, comb, sv);
                        self.fb.def_var(acc_var, next_acc);
                        let one8 = self.fb.ins().iconst(types::I8, 1);
                        self.fb.def_var(has_var, one8);
                        self.fb.ins().jump(step_blk, &[]);

                        self.fb.switch_to_block(step_blk);
                        let p_next = self.fb.ins().iadd_imm_u(p, 1);
                        self.fb.def_var(p_var, p_next);
                        self.fb.ins().jump(hdr, &[]);

                        self.fb.switch_to_block(done);
                        let mut acc = self.fb.use_var(acc_var);
                        let mut has_acc = self.fb.use_var(has_var);

                        let res_l = if is_scan {
                            let (raw, _, step) = self.extract_4_lanes(&resumed_comps, rpos);
                            rpos += step;
                            let mut out_l = [id_val; 4];
                            for lane in 0..4 {
                                if group_op == 2 {
                                    out_l[lane] = acc;
                                }
                                let comb = Self::emit_subgroup_combine(
                                    &mut self.fb,
                                    op_kind,
                                    acc,
                                    raw[lane],
                                );
                                let next = self.fb.ins().select(has_acc, comb, raw[lane]);
                                acc = self.fb.ins().select(resumed_active_b[lane], next, acc);
                                has_acc = self.fb.ins().bor(has_acc, resumed_active_b[lane]);
                                if group_op == 1 {
                                    out_l[lane] = acc;
                                }
                            }
                            out_l
                        } else {
                            [acc, acc, acc, acc]
                        };
                        self.pack_4_lanes(res_l, sty, &mut out_comps);
                    }
                    if !scoped_idxs.is_empty() {
                        self.close_scoped_vars(&scoped_idxs, bar_start);
                    }
                } else {
                    let z8 = self.fb.ins().iconst(types::I8, 0);
                    let mut pos = 0usize;
                    while pos < comps.len() {
                        let (raw, sty, step) = self.extract_4_lanes(&comps, pos);
                        let id_val = self.emit_subgroup_identity(op_kind, sty, int_bits);
                        // Track `has_acc` (matching the wide path) so inactive lanes never inject
                        // `+Inf`/`-Inf`/`+0.0` identity values into `FMin`/`FMax`/`FAdd` with
                        // active `NaN` or `-0.0` lanes.
                        let res_l = match group_op {
                            1 => {
                                let mut acc = id_val;
                                let mut has_acc = z8;
                                let mut out_l = [id_val; 4];
                                for lane in 0..4 {
                                    let comb = Self::emit_subgroup_combine(
                                        &mut self.fb,
                                        op_kind,
                                        acc,
                                        raw[lane],
                                    );
                                    let next = self.fb.ins().select(has_acc, comb, raw[lane]);
                                    acc = self.fb.ins().select(active_b[lane], next, acc);
                                    has_acc = self.fb.ins().bor(has_acc, active_b[lane]);
                                    out_l[lane] = acc;
                                }
                                out_l
                            }
                            2 => {
                                let mut acc = id_val;
                                let mut has_acc = z8;
                                let mut out_l = [id_val; 4];
                                for lane in 0..4 {
                                    out_l[lane] = acc;
                                    let comb = Self::emit_subgroup_combine(
                                        &mut self.fb,
                                        op_kind,
                                        acc,
                                        raw[lane],
                                    );
                                    let next = self.fb.ins().select(has_acc, comb, raw[lane]);
                                    acc = self.fb.ins().select(active_b[lane], next, acc);
                                    has_acc = self.fb.ins().bor(has_acc, active_b[lane]);
                                }
                                out_l
                            }
                            3 if cluster_size == 1 => {
                                let mut out_l = [id_val; 4];
                                for lane in 0..4 {
                                    out_l[lane] =
                                        self.fb.ins().select(active_b[lane], raw[lane], id_val);
                                }
                                out_l
                            }
                            3 if cluster_size == 2 => {
                                let c01 = Self::emit_subgroup_combine(
                                    &mut self.fb,
                                    op_kind,
                                    raw[0],
                                    raw[1],
                                );
                                let both01 = self.fb.ins().band(active_b[0], active_b[1]);
                                let only0 = self.fb.ins().select(active_b[0], raw[0], id_val);
                                let one01 = self.fb.ins().select(active_b[1], raw[1], only0);
                                let a = self.fb.ins().select(both01, c01, one01);

                                let c23 = Self::emit_subgroup_combine(
                                    &mut self.fb,
                                    op_kind,
                                    raw[2],
                                    raw[3],
                                );
                                let both23 = self.fb.ins().band(active_b[2], active_b[3]);
                                let only2 = self.fb.ins().select(active_b[2], raw[2], id_val);
                                let one23 = self.fb.ins().select(active_b[3], raw[3], only2);
                                let b = self.fb.ins().select(both23, c23, one23);
                                [a, a, b, b]
                            }
                            _ => {
                                let mut acc = id_val;
                                let mut has_acc = z8;
                                for lane in 0..4 {
                                    let comb = Self::emit_subgroup_combine(
                                        &mut self.fb,
                                        op_kind,
                                        acc,
                                        raw[lane],
                                    );
                                    let next = self.fb.ins().select(has_acc, comb, raw[lane]);
                                    acc = self.fb.ins().select(active_b[lane], next, acc);
                                    has_acc = self.fb.ins().bor(has_acc, active_b[lane]);
                                }
                                [acc, acc, acc, acc]
                            }
                        };
                        self.pack_4_lanes(res_l, sty, &mut out_comps);
                        pos += step;
                    }
                }
                if out_comps.len() == 1 {
                    SimdVal::Scalar(out_comps[0])
                } else {
                    SimdVal::Vector(out_comps)
                }
            }
        };
        let out = self.normalize_int_result(out, rt);
        self.define_ssa(rid, rt, out);
        Ok(())
    }
}
