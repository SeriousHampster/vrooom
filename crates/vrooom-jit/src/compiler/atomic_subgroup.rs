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

//! Atomic operations, integer dot products, subgroup operations, and integer/float comparisons.

use super::*;

impl<'a> WaveLowerer<'a> {
    pub(super) fn emit_atomic(
        &mut self,
        inst: &SpirvInst,
        op_code: u32,
        has_result: bool,
    ) -> Result<(), CompileError> {
        let ops = &inst.operands;
        let (ptr_id, val_id, cmp_id, implicit_one) = match inst.op {
            Op::AtomicStore => (ops[0], Some(ops[3]), None, false),
            Op::AtomicLoad => (ops[2], None, None, false),
            Op::AtomicIIncrement | Op::AtomicIDecrement => (ops[2], None, None, true),
            Op::AtomicCompareExchange | Op::AtomicCompareExchangeWeak => {
                (ops[2], Some(ops[6]), Some(ops[7]), false)
            }
            _ => (ops[2], Some(ops[5]), None, false),
        };
        enum AtomicTarget {
            Bounded {
                base_ptr: Value,
                size_u64: Value,
                byte_offset: Value,
            },
            /// Already bounds-checked per-lane addresses from `resolve_dyn_buffer_lane_addrs`.
            DynChecked([Value; 4]),
            Raw([Value; 4], Option<([Value; 4], [Value; 4])>),
        }
        let ptr_val = self.resolve_ptr(ptr_id)?;
        let ptr_pointee_ty = match ptr_val {
            PtrVal::Buffer { pointee_ty, .. }
            | PtrVal::Workgroup { pointee_ty, .. }
            | PtrVal::RawAddr { pointee_ty, .. } => pointee_ty,
            _ => 0,
        };
        let elem_ty = inst
            .result_type
            .or_else(|| val_id.and_then(|vid| self.value_type_id(vid)))
            .unwrap_or(ptr_pointee_ty);
        let is_u64 = matches!(
            self.spv.types.get(&elem_ty),
            Some(SpirvType::Int { width: 64, .. })
        );
        let atomic_bytes: u64 = if is_u64 { 8 } else { 4 };
        let target = match ptr_val {
            PtrVal::Buffer {
                set,
                binding,
                dyn_binding,
                byte_offset,
                ..
            } => {
                if let Some(dv) = dyn_binding {
                    let raw = self.resolve_dyn_buffer_lane_addrs(set, dv, byte_offset, atomic_bytes);
                    AtomicTarget::DynChecked(raw)
                } else {
                    let (base_ptr, size_u64) = self.load_buffer_base_and_size(set, binding, None);
                    let bo = self.fb.use_var(byte_offset);
                    AtomicTarget::Bounded {
                        base_ptr,
                        size_u64,
                        byte_offset: bo,
                    }
                }
            }
            PtrVal::Workgroup { byte_offset, .. } => {
                let bo = self.fb.use_var(byte_offset);
                AtomicTarget::Bounded {
                    base_ptr: self.workgroup_mem_ptr,
                    size_u64: self.workgroup_mem_size_u64,
                    byte_offset: bo,
                }
            }
            PtrVal::RawAddr { addrs, bounds, .. } => AtomicTarget::Raw(
                [
                    self.fb.use_var(addrs[0]),
                    self.fb.use_var(addrs[1]),
                    self.fb.use_var(addrs[2]),
                    self.fb.use_var(addrs[3]),
                ],
                bounds.map(|(bv, ev)| {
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
                }),
            ),
            _ => {
                return Err(CompileError::Unsupported(
                    "atomic op requires a storage buffer, workgroup, image texel, or BDA pointer"
                        .into(),
                ))
            }
        };

        let exec = self.fb.use_var(self.exec_mask_var);
        let eff_mask = if self.stage == CompileStage::Fragment {
            let live = self.fb.use_var(self.fs_live_mask_var);
            self.fb.ins().band(exec, live)
        } else {
            exec
        };
        let op_const = self.fb.ins().iconst(types::I32, op_code as i64);
        let zero_i32 = self.fb.ins().iconst(types::I32, 0);

        if is_u64 {
            let zero_i64 = self.fb.ins().iconst(types::I64, 0);
            let eight_u64 = self.fb.ins().iconst(types::I64, 8);
            let val_lanes: [Value; 4] = if let Some(vid) = val_id {
                let cs = self.eval_val(vid)?.as_components();
                if cs.len() < 4 || self.fb.func.dfg.value_type(cs[0]) != types::I64 {
                    return Err(CompileError::Unsupported(
                        "64-bit atomic value operand must be a 64-bit scalar".into(),
                    ));
                }
                [cs[0], cs[1], cs[2], cs[3]]
            } else if implicit_one {
                let one_i64 = self.fb.ins().iconst(types::I64, 1);
                [one_i64; 4]
            } else {
                [zero_i64; 4]
            };
            let cmp_lanes: [Value; 4] = if let Some(cid) = cmp_id {
                let cs = self.eval_val(cid)?.as_components();
                if cs.len() < 4 || self.fb.func.dfg.value_type(cs[0]) != types::I64 {
                    return Err(CompileError::Unsupported(
                        "64-bit atomic comparator operand must be a 64-bit scalar".into(),
                    ));
                }
                [cs[0], cs[1], cs[2], cs[3]]
            } else {
                [zero_i64; 4]
            };
            let mut res_lanes = [zero_i64; 4];
            for lane in 0..4u8 {
                let m_lane = self.fb.ins().extractlane(eff_mask, lane);
                let active = self.fb.ins().icmp_imm_u(IntCC::NotEqual, m_lane, 0);
                let atom_blk = self.fb.create_block();
                let skip_blk = self.fb.create_block();
                let join_blk = self.fb.create_block();
                self.fb.append_block_param(join_blk, types::I64);
                self.fb.ins().brif(active, atom_blk, &[], skip_blk, &[]);

                self.fb.switch_to_block(atom_blk);
                self.fb.seal_block(atom_blk);
                let (base_p, sz_u64, off_s) = match target {
                    AtomicTarget::Bounded {
                        base_ptr,
                        size_u64,
                        byte_offset,
                    } => (base_ptr, size_u64, self.fb.ins().extractlane(byte_offset, lane)),
                    AtomicTarget::Raw(addrs, bounds) => {
                        let a = addrs[lane as usize];
                        let safe_a = if let Some((b_lo, b_hi)) = bounds {
                            let lo = b_lo[lane as usize];
                            let hi = b_hi[lane as usize];
                            let ge_lo =
                                self.fb.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, a, lo);
                            let le_hi =
                                self.fb.ins().icmp(IntCC::UnsignedLessThanOrEqual, a, hi);
                            let rem = self.fb.ins().isub(hi, a);
                            let fits = self.fb.ins().icmp_imm_u(
                                IntCC::UnsignedGreaterThanOrEqual,
                                rem,
                                8,
                            );
                            let ok0 = self.fb.ins().band(ge_lo, le_hi);
                            let ok = self.fb.ins().band(ok0, fits);
                            self.fb.ins().select(ok, a, zero_i64)
                        } else {
                            #[cfg(feature = "hardened")]
                            {
                                let sz_v = self.fb.ins().iconst(types::I64, 8);
                                let call =
                                    self.fb.ins().call(self.math.hardened_check_bda, &[a, sz_v]);
                                self.fb.inst_results(call)[0]
                            }
                            #[cfg(not(feature = "hardened"))]
                            {
                                a
                            }
                        };
                        (safe_a, eight_u64, zero_i32)
                    }
                    AtomicTarget::DynChecked(addrs) => (addrs[lane as usize], eight_u64, zero_i32),
                };
                let call = self.fb.ins().call(
                    self.math.atomic_u64,
                    &[
                        base_p,
                        sz_u64,
                        off_s,
                        op_const,
                        val_lanes[lane as usize],
                        cmp_lanes[lane as usize],
                    ],
                );
                let ret = self.fb.inst_results(call)[0];
                self.fb.ins().jump(join_blk, &[ret.into()]);

                self.fb.switch_to_block(skip_blk);
                self.fb.seal_block(skip_blk);
                self.fb.ins().jump(join_blk, &[zero_i64.into()]);

                self.fb.switch_to_block(join_blk);
                self.fb.seal_block(join_blk);
                res_lanes[lane as usize] = self.fb.block_params(join_blk)[0];
            }
            if has_result {
                let (rt, rid) = self.inst_result_pair(inst)?;
                self.define_ssa(rid, rt, SimdVal::Vector(res_lanes.to_vec()));
            }
            return Ok(());
        }

        let val_v = if let Some(vid) = val_id {
            let v = self.eval_val(vid)?.as_scalar()?;
            if self.fb.func.dfg.value_type(v) == types::F32X4 {
                self.fb.ins().bitcast(types::I32X4, MemFlagsData::new(), v)
            } else {
                v
            }
        } else if implicit_one {
            self.splat_i32(1)
        } else {
            self.splat_i32(0)
        };
        let cmp_v = if let Some(cid) = cmp_id {
            let v = self.eval_val(cid)?.as_scalar()?;
            if self.fb.func.dfg.value_type(v) == types::F32X4 {
                self.fb.ins().bitcast(types::I32X4, MemFlagsData::new(), v)
            } else {
                v
            }
        } else {
            self.splat_i32(0)
        };

        let four_u64 = self.fb.ins().iconst(types::I64, 4);
        let mut res_v = self.splat_i32(0);

        for lane in 0..4u8 {
            let m_lane = self.fb.ins().extractlane(eff_mask, lane);
            let active = self.fb.ins().icmp_imm_u(IntCC::NotEqual, m_lane, 0);
            let atom_blk = self.fb.create_block();
            let skip_blk = self.fb.create_block();
            let join_blk = self.fb.create_block();
            self.fb.append_block_param(join_blk, types::I32);

            self.fb.ins().brif(active, atom_blk, &[], skip_blk, &[]);

            self.fb.switch_to_block(atom_blk);
            self.fb.seal_block(atom_blk);
            let (base_p, sz_u64, off_s) = match target {
                AtomicTarget::Bounded {
                    base_ptr,
                    size_u64,
                    byte_offset,
                } => (base_ptr, size_u64, self.fb.ins().extractlane(byte_offset, lane)),
                AtomicTarget::DynChecked(addrs) => (addrs[lane as usize], four_u64, zero_i32),
                AtomicTarget::Raw(addrs, bounds) => {
                    let a = addrs[lane as usize];
                    let safe_a = if let Some((b_lo, b_hi)) = bounds {
                        let lo = b_lo[lane as usize];
                        let hi = b_hi[lane as usize];
                        let ge_lo = self.fb.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, a, lo);
                        let le_hi = self.fb.ins().icmp(IntCC::UnsignedLessThanOrEqual, a, hi);
                        let rem = self.fb.ins().isub(hi, a);
                        let fits =
                            self.fb
                                .ins()
                                .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, rem, 4);
                        let ok0 = self.fb.ins().band(ge_lo, le_hi);
                        let ok = self.fb.ins().band(ok0, fits);
                        let zero_i64 = self.fb.ins().iconst(types::I64, 0);
                        self.fb.ins().select(ok, a, zero_i64)
                    } else {
                        #[cfg(feature = "hardened")]
                        {
                            let call = self
                                .fb
                                .ins()
                                .call(self.math.hardened_check_bda, &[a, four_u64]);
                            self.fb.inst_results(call)[0]
                        }
                        #[cfg(not(feature = "hardened"))]
                        {
                            a
                        }
                    };
                    (safe_a, four_u64, zero_i32)
                }
            };
            let val_s = self.fb.ins().extractlane(val_v, lane);
            let cmp_s = self.fb.ins().extractlane(cmp_v, lane);
            let call = self.fb.ins().call(
                self.math.atomic_u32,
                &[base_p, sz_u64, off_s, op_const, val_s, cmp_s],
            );
            let ret = self.fb.inst_results(call)[0];
            self.fb.ins().jump(join_blk, &[ret.into()]);

            self.fb.switch_to_block(skip_blk);
            self.fb.seal_block(skip_blk);
            self.fb.ins().jump(join_blk, &[zero_i32.into()]);

            self.fb.switch_to_block(join_blk);
            self.fb.seal_block(join_blk);
            let lane_r = self.fb.block_params(join_blk)[0];
            res_v = self.fb.ins().insertlane(res_v, lane_r, lane);
        }

        if has_result {
            let (rt, rid) = self.inst_result_pair(inst)?;
            let out_v = if self.clif_scalar_vec_ty(rt) == types::F32X4 {
                self.fb
                    .ins()
                    .bitcast(types::F32X4, MemFlagsData::new(), res_v)
            } else {
                res_v
            };
            self.define_ssa(rid, rt, SimdVal::Scalar(out_v));
        }
        Ok(())
    }

    pub(super) fn emit_active_bitmask_i32(&mut self) -> Value {
        let mask = self.fb.use_var(self.exec_mask_var);
        let zero = self.fb.ins().iconst(types::I32, 0);
        let mut bits = zero;
        for lane in 0..4u8 {
            let m = self.fb.ins().extractlane(mask, lane);
            let on = self.fb.ins().icmp_imm_u(IntCC::NotEqual, m, 0);
            let b = self.fb.ins().iconst(types::I32, 1i64 << lane);
            let add = self.fb.ins().select(on, b, zero);
            bits = self.fb.ins().bor(bits, add);
        }
        bits
    }

    pub(super) fn emit_first_active_lane_i32(&mut self) -> Value {
        let mask = self.fb.use_var(self.exec_mask_var);
        let mut first = self.fb.ins().iconst(types::I32, 0);
        for lane in (0..4u8).rev() {
            let m = self.fb.ins().extractlane(mask, lane);
            let on = self.fb.ins().icmp_imm_u(IntCC::NotEqual, m, 0);
            let c = self.fb.ins().iconst(types::I32, lane as i64);
            first = self.fb.ins().select(on, c, first);
        }
        first
    }

    pub(super) fn select_lane_4(&mut self, lanes: [Value; 4], idx_i32: Value) -> Value {
        let idx = self.fb.ins().band_imm_u(idx_i32, 3);
        let eq1 = self.fb.ins().icmp_imm_u(IntCC::Equal, idx, 1);
        let v01 = self.fb.ins().select(eq1, lanes[1], lanes[0]);
        let eq2 = self.fb.ins().icmp_imm_u(IntCC::Equal, idx, 2);
        let v012 = self.fb.ins().select(eq2, lanes[2], v01);
        let eq3 = self.fb.ins().icmp_imm_u(IntCC::Equal, idx, 3);
        self.fb.ins().select(eq3, lanes[3], v012)
    }

    pub(super) fn extract_4_lanes(&mut self, comps: &[Value], pos: usize) -> ([Value; 4], types::Type, usize) {
        let vty = self.fb.func.dfg.value_type(comps[pos]);
        if vty == types::I64 {
            (
                [comps[pos], comps[pos + 1], comps[pos + 2], comps[pos + 3]],
                types::I64,
                4,
            )
        } else {
            let scalar_ty = if vty == types::F32X4 {
                types::F32
            } else {
                types::I32
            };
            let l0 = self.fb.ins().extractlane(comps[pos], 0);
            let l1 = self.fb.ins().extractlane(comps[pos], 1);
            let l2 = self.fb.ins().extractlane(comps[pos], 2);
            let l3 = self.fb.ins().extractlane(comps[pos], 3);
            ([l0, l1, l2, l3], scalar_ty, 1)
        }
    }

    pub(super) fn pack_4_lanes(&mut self, lanes: [Value; 4], scalar_ty: types::Type, out: &mut Vec<Value>) {
        if scalar_ty == types::I64 {
            out.extend_from_slice(&lanes);
        } else {
            let vty = if scalar_ty == types::F32 {
                types::F32X4
            } else {
                types::I32X4
            };
            let mut v = self.zero_vec(vty);
            for lane in 0..4u8 {
                v = self.fb.ins().insertlane(v, lanes[lane as usize], lane);
            }
            out.push(v);
        }
    }

    pub(super) fn extend_int_scalar_to_i64(&mut self, val: Value, width: u32, signed: bool) -> Value {
        if self.fb.func.dfg.value_type(val) == types::I64 {
            return val;
        }
        match width {
            8 => {
                if signed {
                    let sh = self.fb.ins().ishl_imm_u(val, 24);
                    let sx = self.fb.ins().sshr_imm_u(sh, 24);
                    self.fb.ins().sextend(types::I64, sx)
                } else {
                    let m = self.fb.ins().band_imm_u(val, 0xFF);
                    self.fb.ins().uextend(types::I64, m)
                }
            }
            16 => {
                if signed {
                    let sh = self.fb.ins().ishl_imm_u(val, 16);
                    let sx = self.fb.ins().sshr_imm_u(sh, 16);
                    self.fb.ins().sextend(types::I64, sx)
                } else {
                    let m = self.fb.ins().band_imm_u(val, 0xFFFF);
                    self.fb.ins().uextend(types::I64, m)
                }
            }
            _ => {
                if signed {
                    self.fb.ins().sextend(types::I64, val)
                } else {
                    self.fb.ins().uextend(types::I64, val)
                }
            }
        }
    }

    pub(super) fn extract_dot_elements_i64(
        &mut self,
        comps: &[Value],
        elem_w: u32,
        is_packed: bool,
        signed: bool,
    ) -> Vec<[Value; 4]> {
        if is_packed {
            let v = comps[0];
            let mut out = Vec::with_capacity(4);
            for byte_idx in 0..4u32 {
                let mut lanes = [Value::from_u32(0); 4];
                for lane in 0..4u8 {
                    let raw = self.fb.ins().extractlane(v, lane);
                    let shifted = if byte_idx == 0 {
                        raw
                    } else {
                        self.fb.ins().ushr_imm_u(raw, (byte_idx * 8) as i64)
                    };
                    lanes[lane as usize] = self.extend_int_scalar_to_i64(shifted, 8, signed);
                }
                out.push(lanes);
            }
            return out;
        }
        let is_64 = !comps.is_empty() && self.fb.func.dfg.value_type(comps[0]) == types::I64;
        if is_64 {
            let n = comps.len() / 4;
            let mut out = Vec::with_capacity(n);
            for c in 0..n {
                out.push([
                    comps[c * 4],
                    comps[c * 4 + 1],
                    comps[c * 4 + 2],
                    comps[c * 4 + 3],
                ]);
            }
            out
        } else {
            let mut out = Vec::with_capacity(comps.len());
            for &v in comps {
                let mut lanes = [Value::from_u32(0); 4];
                for lane in 0..4u8 {
                    let raw = self.fb.ins().extractlane(v, lane);
                    lanes[lane as usize] = self.extend_int_scalar_to_i64(raw, elem_w, signed);
                }
                out.push(lanes);
            }
            out
        }
    }

    /// Returns true on x86-64 hosts whose Cranelift ISA enables AVX-VNNI or AVX512-VNNI
    /// (allowing Cranelift ISLE to fold mixed-signedness 4x8-bit dot-accumulate into `vpdpbusd`).
    #[cfg(target_arch = "x86_64")]
    fn x86_has_vnni() -> bool {
        static HAS_VNNI: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAS_VNNI.get_or_init(|| {
            crate::jit_arena::cached_native_isa("speed")
                .map(|isa| {
                    let mut avx = false;
                    let mut avx_vnni = false;
                    let mut avx512vl = false;
                    let mut avx512vnni = false;
                    for flag in isa.isa_flags() {
                        match flag.name {
                            "has_avx" => avx = flag.as_bool().unwrap_or(false),
                            "has_avx_vnni" => avx_vnni = flag.as_bool().unwrap_or(false),
                            "has_avx512vl" => avx512vl = flag.as_bool().unwrap_or(false),
                            "has_avx512vnni" => avx512vnni = flag.as_bool().unwrap_or(false),
                            _ => {}
                        }
                    }
                    (avx && avx_vnni) || (avx512vl && avx512vnni)
                })
                .unwrap_or(false)
        })
    }

    /// Pure Cranelift SIMD IR lowering for non-saturating 4x8-bit packed `OpSDot`/`OpUDot`/`OpSUDot`
    /// returning 4 lanes in `I32X4` (zero scalar lane extraction, zero Rust callouts).
    ///
    /// - On AArch64: emits Cranelift's `smull`/`umull` + `saddlp`/`uaddlp` + `addp` tree, which
    ///   Cranelift ISLE automatically folds with a following `iadd` into hardware `sdot`/`usdot`
    ///   when `FEAT_DotProd`/`FEAT_I8MM` are available.
    /// - On x86-64: emits Cranelift's `vpdpbusd` tree for mixed signedness on VNNI hosts, and
    ///   otherwise emits Cranelift's `vpmaddwd` + `vphaddd` tree (exact for all three signedness
    ///   modes since `[-128, 127]` and `[0, 255]` both fit losslessly in signed `i16`).
    fn emit_packed_4x8_dot_i32x4(
        &mut self,
        a_vec: Value,
        b_vec: Value,
        a_signed: bool,
        b_signed: bool,
    ) -> Value {
        let mf = MemFlagsData::new().with_endianness(cranelift_codegen::ir::Endianness::Little);
        let a_i8 = self.fb.ins().bitcast(types::I8X16, mf, a_vec);
        let b_i8 = self.fb.ins().bitcast(types::I8X16, mf, b_vec);

        #[cfg(target_arch = "aarch64")]
        {
            if a_signed && b_signed {
                let a_lo = self.fb.ins().swiden_low(a_i8);
                let b_lo = self.fb.ins().swiden_low(b_i8);
                let lo = self.fb.ins().imul(a_lo, b_lo);
                let a_hi = self.fb.ins().swiden_high(a_i8);
                let b_hi = self.fb.ins().swiden_high(b_i8);
                let hi = self.fb.ins().imul(a_hi, b_hi);
                let lo_l = self.fb.ins().swiden_low(lo);
                let lo_h = self.fb.ins().swiden_high(lo);
                let p_lo = self.fb.ins().iadd_pairwise(lo_l, lo_h);
                let hi_l = self.fb.ins().swiden_low(hi);
                let hi_h = self.fb.ins().swiden_high(hi);
                let p_hi = self.fb.ins().iadd_pairwise(hi_l, hi_h);
                return self.fb.ins().iadd_pairwise(p_lo, p_hi);
            }
            if a_signed && !b_signed {
                // Put unsigned `b` first in `imul(uwiden(b), swiden(a))` to match AArch64 `usdot`.
                let b_lo = self.fb.ins().uwiden_low(b_i8);
                let a_lo = self.fb.ins().swiden_low(a_i8);
                let lo = self.fb.ins().imul(b_lo, a_lo);
                let b_hi = self.fb.ins().uwiden_high(b_i8);
                let a_hi = self.fb.ins().swiden_high(a_i8);
                let hi = self.fb.ins().imul(b_hi, a_hi);
                let lo_l = self.fb.ins().swiden_low(lo);
                let lo_h = self.fb.ins().swiden_high(lo);
                let p_lo = self.fb.ins().iadd_pairwise(lo_l, lo_h);
                let hi_l = self.fb.ins().swiden_low(hi);
                let hi_h = self.fb.ins().swiden_high(hi);
                let p_hi = self.fb.ins().iadd_pairwise(hi_l, hi_h);
                return self.fb.ins().iadd_pairwise(p_lo, p_hi);
            }
            // Unsigned * unsigned: `u8 * u8` fits in unsigned `u16` (`[0, 65025]`), so widen
            // products unsigned (`uaddlp16`).
            let a_lo = self.fb.ins().uwiden_low(a_i8);
            let b_lo = self.fb.ins().uwiden_low(b_i8);
            let lo = self.fb.ins().imul(a_lo, b_lo);
            let a_hi = self.fb.ins().uwiden_high(a_i8);
            let b_hi = self.fb.ins().uwiden_high(b_i8);
            let hi = self.fb.ins().imul(a_hi, b_hi);
            let lo_l = self.fb.ins().uwiden_low(lo);
            let lo_h = self.fb.ins().uwiden_high(lo);
            let p_lo = self.fb.ins().iadd_pairwise(lo_l, lo_h);
            let hi_l = self.fb.ins().uwiden_low(hi);
            let hi_h = self.fb.ins().uwiden_high(hi);
            let p_hi = self.fb.ins().iadd_pairwise(hi_l, hi_h);
            return self.fb.ins().iadd_pairwise(p_lo, p_hi);
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            #[cfg(target_arch = "x86_64")]
            if a_signed && !b_signed && Self::x86_has_vnni() {
                // Exact Cranelift x64 ISLE `vpdpbusd` tree (`a` signed, `b` unsigned).
                let a_lo = self.fb.ins().swiden_low(a_i8);
                let b_lo = self.fb.ins().uwiden_low(b_i8);
                let lo = self.fb.ins().imul(a_lo, b_lo);
                let a_hi = self.fb.ins().swiden_high(a_i8);
                let b_hi = self.fb.ins().uwiden_high(b_i8);
                let hi = self.fb.ins().imul(a_hi, b_hi);
                let lo_l = self.fb.ins().swiden_low(lo);
                let lo_h = self.fb.ins().swiden_high(lo);
                let p_lo = self.fb.ins().iadd_pairwise(lo_l, lo_h);
                let hi_l = self.fb.ins().swiden_low(hi);
                let hi_h = self.fb.ins().swiden_high(hi);
                let p_hi = self.fb.ins().iadd_pairwise(hi_l, hi_h);
                return self.fb.ins().iadd_pairwise(p_lo, p_hi);
            }

            // Exact Cranelift x64 `pmaddwd` + `phaddd` tree:
            // Widen each byte to signed `i16` (`[-128, 127]` or `[0, 255]`, both lossless in `i16`),
            // then `iadd_pairwise(imul(swiden_low, swiden_low), imul(swiden_high, swiden_high))`
            // lowers to a single `vpmaddwd` per half and `iadd_pairwise(p_lo, p_hi)` to `vphaddd`.
            let a_lo = if a_signed {
                self.fb.ins().swiden_low(a_i8)
            } else {
                self.fb.ins().uwiden_low(a_i8)
            };
            let b_lo = if b_signed {
                self.fb.ins().swiden_low(b_i8)
            } else {
                self.fb.ins().uwiden_low(b_i8)
            };
            let a_hi = if a_signed {
                self.fb.ins().swiden_high(a_i8)
            } else {
                self.fb.ins().uwiden_high(a_i8)
            };
            let b_hi = if b_signed {
                self.fb.ins().swiden_high(b_i8)
            } else {
                self.fb.ins().uwiden_high(b_i8)
            };
            let a_lo_l = self.fb.ins().swiden_low(a_lo);
            let b_lo_l = self.fb.ins().swiden_low(b_lo);
            let m_lo_l = self.fb.ins().imul(a_lo_l, b_lo_l);
            let a_lo_h = self.fb.ins().swiden_high(a_lo);
            let b_lo_h = self.fb.ins().swiden_high(b_lo);
            let m_lo_h = self.fb.ins().imul(a_lo_h, b_lo_h);
            let p_lo = self.fb.ins().iadd_pairwise(m_lo_l, m_lo_h);

            let a_hi_l = self.fb.ins().swiden_low(a_hi);
            let b_hi_l = self.fb.ins().swiden_low(b_hi);
            let m_hi_l = self.fb.ins().imul(a_hi_l, b_hi_l);
            let a_hi_h = self.fb.ins().swiden_high(a_hi);
            let b_hi_h = self.fb.ins().swiden_high(b_hi);
            let m_hi_h = self.fb.ins().imul(a_hi_h, b_hi_h);
            let p_hi = self.fb.ins().iadd_pairwise(m_hi_l, m_hi_h);

            self.fb.ins().iadd_pairwise(p_lo, p_hi)
        }
    }

    pub(super) fn emit_integer_dot_product(&mut self, inst: &SpirvInst) -> Result<(), CompileError> {
        let (rt, rid) = self.inst_result_pair(inst)?;
        let ops = &inst.operands;
        let is_accsat = matches!(
            inst.op,
            Op::SDotAccSat | Op::UDotAccSat | Op::SUDotAccSat
        );
        let a_signed = matches!(
            inst.op,
            Op::SDot | Op::SUDot | Op::SDotAccSat | Op::SUDotAccSat
        );
        let b_signed = matches!(inst.op, Op::SDot | Op::SDotAccSat);
        let acc_signed = matches!(inst.op, Op::SDotAccSat | Op::SUDotAccSat);

        let a_comps = self.eval_val(ops[2])?.as_components();
        let b_comps = self.eval_val(ops[3])?.as_components();
        let in_ty_id = self.value_type_id(ops[2]);
        let packed_idx = if is_accsat { 5 } else { 4 };
        let is_packed = ops.len() > packed_idx
            || in_ty_id.is_some_and(|tid| matches!(self.spv.types.get(&tid), Some(SpirvType::Int { .. })));
        let elem_w = if is_packed {
            8
        } else {
            in_ty_id
                .and_then(|tid| self.int_scalar_info(tid))
                .map(|(w, _)| w)
                .unwrap_or(32)
        };
        let (res_w, res_signed) = self.int_scalar_info(rt).unwrap_or((32, acc_signed));

        // Fast pure-SIMD Cranelift IR path for `<= 32-bit` dot products, including 32-bit
        // saturating accumulate (`Op*DotAccSat`) on 8-bit / packed 4x8-bit inputs (where
        // |dot| <= 16 * 255 * 255 << i32::MAX, so intermediate dot never overflows 32 bits).
        let fast_non_sat = !is_accsat && res_w <= 32;
        let fast_accsat_32 = is_accsat
            && res_w == 32
            && (is_packed || (elem_w == 8 && a_comps.len().min(b_comps.len()) <= 16));
        if (fast_non_sat || fast_accsat_32)
            && !a_comps.is_empty()
            && !b_comps.is_empty()
            && self.fb.func.dfg.value_type(a_comps[0]) == types::I32X4
            && self.fb.func.dfg.value_type(b_comps[0]) == types::I32X4
        {
            let acc_v_opt = if fast_accsat_32 {
                let acc_comps = self.eval_val(ops[4])?.as_components();
                if !acc_comps.is_empty() && self.fb.func.dfg.value_type(acc_comps[0]) == types::I32X4 {
                    Some(acc_comps[0])
                } else {
                    None
                }
            } else {
                None
            };
            if fast_non_sat || acc_v_opt.is_some() {
                let dot = if is_packed {
                    self.emit_packed_4x8_dot_i32x4(a_comps[0], b_comps[0], a_signed, b_signed)
                } else {
                    let count = a_comps.len().min(b_comps.len());
                    let mut sum = self.splat_i32(0);
                    for c in 0..count {
                        let av = self.normalize_small_int_vec(a_comps[c], elem_w, a_signed);
                        let bv = self.normalize_small_int_vec(b_comps[c], elem_w, b_signed);
                        let prod = self.fb.ins().imul(av, bv);
                        sum = if c == 0 {
                            prod
                        } else {
                            self.fb.ins().iadd(sum, prod)
                        };
                    }
                    sum
                };
                let res_v = if let Some(acc_v) = acc_v_opt {
                    // Put `dot` on LHS so Cranelift ISLE can fold `iadd(iadd_pairwise(..), acc)`
                    // into hardware sdot/usdot/vpdpbusd before the saturating clamp!
                    let sum = self.fb.ins().iadd(dot, acc_v);
                    if acc_signed {
                        // Signed i32 saturation: overflow iff sign(acc) == sign(dot) != sign(sum).
                        let x_acc = self.fb.ins().bxor(sum, acc_v);
                        let x_dot = self.fb.ins().bxor(sum, dot);
                        let ovf_bits = self.fb.ins().band(x_acc, x_dot);
                        let ovf_mask = self.fb.ins().sshr_imm_u(ovf_bits, 31);
                        let acc_sign = self.fb.ins().sshr_imm_u(acc_v, 31);
                        let max_i32 = self.splat_i32(i32::MAX);
                        let clamp_val = self.fb.ins().bxor(acc_sign, max_i32);
                        self.fb.ins().bitselect(ovf_mask, clamp_val, sum)
                    } else {
                        // Unsigned u32 saturation: overflow iff sum <u acc_v.
                        let ovf = self.fb.ins().icmp(IntCC::UnsignedLessThan, sum, acc_v);
                        self.fb.ins().bor(sum, ovf)
                    }
                } else {
                    self.normalize_small_int_vec(dot, res_w, res_signed)
                };
                self.define_ssa(rid, rt, SimdVal::Scalar(res_v));
                return Ok(());
            }
        }

        let a_elems = self.extract_dot_elements_i64(&a_comps, elem_w, is_packed, a_signed);
        let b_elems = self.extract_dot_elements_i64(&b_comps, elem_w, is_packed, b_signed);
        let count = a_elems.len().min(b_elems.len());
        if is_accsat && count > 16 {
            return Err(CompileError::Unsupported(
                "Op*DotAccSat operand element count exceeds 16".into(),
            ));
        }

        let mut lane_res = [Value::from_u32(0); 4];
        if !is_accsat {
            for lane in 0..4 {
                let mut sum = self.fb.ins().iconst(types::I64, 0);
                for c in 0..count {
                    let prod = self.fb.ins().imul(a_elems[c][lane], b_elems[c][lane]);
                    sum = self.fb.ins().iadd(sum, prod);
                }
                lane_res[lane] = sum;
            }
        } else {
            let acc_comps = self.eval_val(ops[4])?.as_components();
            let acc_is_64 =
                !acc_comps.is_empty() && self.fb.func.dfg.value_type(acc_comps[0]) == types::I64;
            let a_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 0);
            let b_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 128);
            let flags_u32 = (a_signed as u32)
                | ((b_signed as u32) << 1)
                | ((acc_signed as u32) << 2)
                | ((res_w & 0xFF) << 8);
            let count_v = self.fb.ins().iconst(types::I32, count as i64);
            let flags_v = self.fb.ins().iconst(types::I32, flags_u32 as i64);
            let mf = MemFlagsData::trusted();
            for lane in 0..4 {
                for c in 0..count {
                    let off = (c * 8) as i32;
                    self.fb.ins().store(mf, a_elems[c][lane], a_ptr, off);
                    self.fb.ins().store(mf, b_elems[c][lane], b_ptr, off);
                }
                let acc64 = if acc_is_64 {
                    acc_comps[lane]
                } else {
                    let raw = self.fb.ins().extractlane(acc_comps[0], lane as u8);
                    self.extend_int_scalar_to_i64(raw, res_w, acc_signed)
                };
                let call = self.fb.ins().call(
                    self.math.idot_accsat_64,
                    &[a_ptr, b_ptr, acc64, count_v, flags_v],
                );
                lane_res[lane] = self.fb.inst_results(call)[0];
            }
        }

        let out = if res_w == 64 {
            SimdVal::Vector(lane_res.to_vec())
        } else {
            let mut v = self.splat_i32(0);
            for lane in 0..4u8 {
                let s = self.fb.ins().ireduce(types::I32, lane_res[lane as usize]);
                v = self.fb.ins().insertlane(v, s, lane);
            }
            SimdVal::Scalar(self.normalize_small_int_vec(v, res_w, res_signed))
        };
        self.define_ssa(rid, rt, out);
        Ok(())
    }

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
    fn emit_sg_store_comps_lanes(&mut self, comps: &[Value]) -> Result<Vec<(types::Type, usize)>, CompileError> {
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
                    self.fb
                        .ins()
                        .store(mf, comps[pos + lane], base_ptr, base_off + (lane * 8) as i32);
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

    fn emit_subgroup_combine(fb: &mut FunctionBuilder<'a>, op_kind: Op, a: Value, b: Value) -> Value {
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
        let wide = self.stage == CompileStage::Compute && sg > 4;
        let g_mask_u64: u64 = if sg >= 64 { u64::MAX } else { (1u64 << sg) - 1 };

        let out = match inst.op {
            Op::GroupNonUniformElect => {
                if wide {
                    self.emit_sg_store_active_mask();
                    self.emit_subgroup_yield();
                    let act = self.emit_sg_or_scratch_u64(offset_of!(SubgroupScratch, strip_active));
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
                    let act = self.emit_sg_or_scratch_u64(offset_of!(SubgroupScratch, strip_active));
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
                            val = self.map_unary(&val, |s, v| s.normalize_small_int_vec(v, w, false));
                        }
                    }
                }
                let comps = val.as_components();
                if wide {
                    self.emit_sg_store_active_mask();
                    let meta = self.emit_sg_store_comps_lanes(&comps)?;
                    self.emit_subgroup_yield();
                    let act = self.emit_sg_or_scratch_u64(offset_of!(SubgroupScratch, strip_active));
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
                            self.pack_4_lanes([chosen, chosen, chosen, chosen], sty, &mut out_comps);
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
                if wide {
                    for lane in 0..4u8 {
                        let lid = self.fb.ins().extractlane(self.subgroup_local_id_v, lane);
                        let w0 = self.fb.ins().extractlane(bv[0], lane);
                        let word = if bv.len() > 1 {
                            let w1 = self.fb.ins().extractlane(bv[1], lane);
                            let hi = self.fb.ins().icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, lid, 32);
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
                let idx_v = self.eval_val(ops[4])?.as_scalar()?;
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
                if bv.is_empty() {
                    return Err(CompileError::Unsupported(
                        "GroupNonUniformBallotBitCount requires non-empty ballot vector".into(),
                    ));
                }
                let mut v = self.splat_i32(0);
                if wide {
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
                let mut v = self.splat_i32(0);
                if wide {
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
                        val = self.map_unary(&val, |s, v| s.normalize_small_int_vec(v, int_bits, signed));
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
                            let comb = Self::emit_subgroup_combine(&mut self.fb, op_kind, acc, raw[lane]);
                            let next = self.fb.ins().select(has_acc, comb, raw[lane]);
                            acc = self.fb.ins().select(active_b[lane], next, acc);
                            has_acc = self.fb.ins().bor(has_acc, active_b[lane]);
                        }
                        if sty == types::I64 || sty == types::F64 {
                            let base_off = (offset_of!(SubgroupScratch, data64) + cidx * 512) as i32;
                            let addr = self.fb.ins().iadd(self.sg_scratch_write_ptr, off8);
                            self.fb.ins().store(mf, acc, addr, base_off);
                        } else {
                            let base_off = (offset_of!(SubgroupScratch, data32) + cidx * 256) as i32;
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
                        saved_comp_vars.iter().map(|&v| self.fb.use_var(v)).collect()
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
                    let mut pos = 0usize;
                    while pos < comps.len() {
                        let (raw, sty, step) = self.extract_4_lanes(&comps, pos);
                        let id_val = self.emit_subgroup_identity(op_kind, sty, int_bits);
                        let mut v = [id_val; 4];
                        for lane in 0..4 {
                            v[lane] = self.fb.ins().select(active_b[lane], raw[lane], id_val);
                        }
                        let res_l = match group_op {
                            1 => {
                                let s0 = v[0];
                                let s1 = Self::emit_subgroup_combine(&mut self.fb, op_kind, s0, v[1]);
                                let s2 = Self::emit_subgroup_combine(&mut self.fb, op_kind, s1, v[2]);
                                let s3 = Self::emit_subgroup_combine(&mut self.fb, op_kind, s2, v[3]);
                                [s0, s1, s2, s3]
                            }
                            2 => {
                                let s0 = id_val;
                                let s1 = v[0];
                                let s2 = Self::emit_subgroup_combine(&mut self.fb, op_kind, v[0], v[1]);
                                let s3 = Self::emit_subgroup_combine(&mut self.fb, op_kind, s2, v[2]);
                                [s0, s1, s2, s3]
                            }
                            3 if cluster_size == 1 => v,
                            3 if cluster_size == 2 => {
                                let a = Self::emit_subgroup_combine(&mut self.fb, op_kind, v[0], v[1]);
                                let b = Self::emit_subgroup_combine(&mut self.fb, op_kind, v[2], v[3]);
                                [a, a, b, b]
                            }
                            _ => {
                                let r01 = Self::emit_subgroup_combine(&mut self.fb, op_kind, v[0], v[1]);
                                let r23 = Self::emit_subgroup_combine(&mut self.fb, op_kind, v[2], v[3]);
                                let r = Self::emit_subgroup_combine(&mut self.fb, op_kind, r01, r23);
                                [r, r, r, r]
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

    pub(super) fn emit_icmp(&mut self, inst: &SpirvInst, cc: IntCC) -> Result<(), CompileError> {
        let (rt, rid) = self.inst_result_pair(inst)?;
        let (mut a, mut b) = (
            self.eval_val(inst.operands[2])?,
            self.eval_val(inst.operands[3])?,
        );
        if let Some(op_ty) = self.value_type_id(inst.operands[2]) {
            if let Some((w, _)) = self.int_scalar_info(op_ty) {
                if w == 8 || w == 16 {
                    let signed_cc = matches!(
                        cc,
                        IntCC::SignedLessThan
                            | IntCC::SignedLessThanOrEqual
                            | IntCC::SignedGreaterThan
                            | IntCC::SignedGreaterThanOrEqual
                    );
                    a = self.map_unary(&a, |s, v| s.normalize_small_int_vec(v, w, signed_cc));
                    b = self.map_unary(&b, |s, v| s.normalize_small_int_vec(v, w, signed_cc));
                }
            }
        }
        let ac = a.as_components();
        let bc = b.as_components();
        if ac.is_empty() || ac.len() != bc.len() {
            return Err(CompileError::Unsupported(format!(
                "emit_icmp operand component mismatch ({} vs {})",
                ac.len(),
                bc.len()
            )));
        }
        let a_ty = self.fb.func.dfg.value_type(ac[0]);
        let b_ty = self.fb.func.dfg.value_type(bc[0]);
        if a_ty != b_ty {
            return Err(CompileError::Unsupported(format!(
                "emit_icmp operand type mismatch ({a_ty} vs {b_ty})"
            )));
        }
        let r = if a_ty == types::I64 {
            let n_logical = ac.len() / 4;
            if n_logical == 0 {
                return Err(CompileError::Unsupported(
                    "emit_icmp I64 requires 4 lanes per logical component".into(),
                ));
            }
            let neg1 = self.fb.ins().iconst(types::I32, -1);
            let zero = self.fb.ins().iconst(types::I32, 0);
            let mut out = Vec::with_capacity(n_logical);
            for g in 0..n_logical {
                let mut mv = self.splat_i32(0);
                for lane in 0..4u8 {
                    let c = self.fb.ins().icmp(
                        cc,
                        ac[g * 4 + lane as usize],
                        bc[g * 4 + lane as usize],
                    );
                    let m = self.fb.ins().select(c, neg1, zero);
                    mv = self.fb.ins().insertlane(mv, m, lane);
                }
                out.push(mv);
            }
            if out.len() == 1 {
                SimdVal::Scalar(out[0])
            } else {
                SimdVal::Vector(out)
            }
        } else {
            self.map_binary(&a, &b, |s, x, y| s.fb.ins().icmp(cc, x, y))
        };
        self.define_ssa(rid, rt, r);
        Ok(())
    }

    pub(super) fn emit_fcmp(&mut self, inst: &SpirvInst, cc: FloatCC) -> Result<(), CompileError> {
        let (rt, rid) = self.inst_result_pair(inst)?;
        let (a, b) = (
            self.eval_val(inst.operands[2])?,
            self.eval_val(inst.operands[3])?,
        );
        let r = self.map_binary(&a, &b, |s, x, y| s.fb.ins().fcmp(cc, x, y));
        self.define_ssa(rid, rt, r);
        Ok(())
    }
}
