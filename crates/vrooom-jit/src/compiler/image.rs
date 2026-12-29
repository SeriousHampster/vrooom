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

//! Image sampling, gather, fetch, read, write, query, inline 2D fast paths,
//! `OpArrayLength`, and `OpImageTexelPointer` lowering.
//!
//! ## Sections
//! - Resource Metadata & Offset Decoders: `resolve_resource`, `is_image_*`, `register_sample_site`, `decode_const_ivec2*`.
//! - General Sampling & Storage Ops: `emit_image_sample`, `emit_image_gather`, `emit_image_query_lod`, `emit_image_fetch_or_read`, `emit_image_write`.
//! - Inline 2D Fast Paths: `emit_static_img_ptr`, `emit_img_linear_2d_header`, `emit_inline_image_{gather,fetch,write}_2d`, `emit_inline_sample_lod_rg16f_2d`.
//! - Queries & Buffer/Texel Pointers: `emit_image_query_samples`, `emit_image_query_size`, `emit_array_length`, `emit_image_texel_pointer`.

use super::*;

impl<'a> WaveLowerer<'a> {
    pub(super) fn resolve_resource(&self, id: u32) -> Result<ResourceVal, CompileError> {
        self.resources.get(&id).copied().ok_or_else(|| {
            CompileError::Unsupported(format!("unresolved image/sampler resource %{id}"))
        })
    }

    pub(super) fn is_image_arrayed(&self, image_ty: u32) -> bool {
        matches!(
            self.spv.types.get(&image_ty),
            Some(SpirvType::Image { arrayed, .. }) if *arrayed != 0
        )
    }

    pub(super) fn is_image_ms(&self, image_ty: u32) -> bool {
        matches!(
            self.spv.types.get(&image_ty),
            Some(SpirvType::Image { ms, .. }) if *ms != 0
        )
    }

    pub(super) fn image_dim(&self, image_ty: u32) -> u32 {
        match self.spv.types.get(&image_ty) {
            Some(SpirvType::Image { dim, .. }) => *dim,
            _ => 1, // default 2D
        }
    }

    pub(super) fn image_spirv_format(&self, image_ty: u32) -> u32 {
        match self.spv.types.get(&image_ty) {
            Some(SpirvType::Image { format, .. }) => *format,
            _ => 0, // ImageFormat::Unknown
        }
    }

    pub(super) fn register_sample_site(&mut self, desc: SampleSiteDesc) -> Option<usize> {
        if let Some(pos) = self.sample_sites.iter().position(|s| *s == desc) {
            return Some(pos);
        }
        if self.sample_sites.len() < MAX_SAMPLE_SITES {
            let idx = self.sample_sites.len();
            self.sample_sites.push(desc);
            Some(idx)
        } else {
            None
        }
    }

    pub(super) fn decode_const_ivec2_i32(&self, id: u32) -> (i32, i32) {
        match self.spv.consts.get(&id) {
            Some(SpirvConst::Composite { constituents, .. }) => {
                let ox = constituents
                    .first()
                    .and_then(|&cid| self.const_u32(cid))
                    .unwrap_or(0) as i32;
                let oy = constituents
                    .get(1)
                    .and_then(|&cid| self.const_u32(cid))
                    .unwrap_or(0) as i32;
                (ox, oy)
            }
            Some(SpirvConst::Scalar { bits, .. }) => (*bits as i32, 0),
            _ => (0, 0),
        }
    }

    pub(super) fn decode_const_ivec2_array4(&self, id: u32) -> [(i32, i32); 4] {
        let mut out = [(0i32, 0i32); 4];
        if let Some(SpirvConst::Composite { constituents, .. }) = self.spv.consts.get(&id) {
            for (i, &elem_id) in constituents.iter().take(4).enumerate() {
                out[i] = self.decode_const_ivec2_i32(elem_id);
            }
        }
        out
    }

    pub(super) fn decode_const_ivec2(&self, id: u32) -> (i8, i8) {
        match self.spv.consts.get(&id) {
            Some(SpirvConst::Composite { constituents, .. }) => {
                let ox = constituents
                    .first()
                    .and_then(|&cid| self.const_u32(cid))
                    .unwrap_or(0) as i32 as i8;
                let oy = constituents
                    .get(1)
                    .and_then(|&cid| self.const_u32(cid))
                    .unwrap_or(0) as i32 as i8;
                (ox, oy)
            }
            Some(SpirvConst::Scalar { bits, .. }) => (*bits as i32 as i8, 0),
            _ => (0, 0),
        }
    }

    pub(super) fn emit_image_sample(
        &mut self,
        inst: &SpirvInst,
        is_explicit: bool,
        is_dref: bool,
        is_proj: bool,
    ) -> Result<(), CompileError> {
        let (rt, rid) = self.inst_result_pair(inst)?;
        if !is_dref && self.type_component_types(rt).len() > 4 {
            return Err(CompileError::Unsupported(
                "OpImageSample result type exceeds 4 components".into(),
            ));
        }
        if self.call_depth == 0 {
            if let Some(&ready) = self.wave_tex_ready.get(&rid) {
                let mf = MemFlagsData::trusted();
                let data_base = offset_of!(TexWaveRequest, data) as i32;
                let req_ptr = self.fb.ins().stack_addr(self.ptr_ty, ready.slot, 0);
                let lane_base = self.fb.ins().iadd(req_ptr, self.strip_byte_off);
                if ready.is_dref {
                    let r = self.fb.ins().load(types::F32X4, mf, lane_base, data_base);
                    self.define_ssa(rid, rt, SimdVal::Scalar(r));
                } else {
                    let comp_tys = self.type_component_types(rt);
                    if comp_tys.len() <= 1 {
                        let vty = comp_tys.first().copied().unwrap_or(types::F32X4);
                        let r = self.fb.ins().load(vty, mf, lane_base, data_base);
                        self.define_ssa(rid, rt, SimdVal::Scalar(r));
                    } else {
                        let mut comps = Vec::with_capacity(comp_tys.len());
                        for (c, vty) in comp_tys.into_iter().enumerate() {
                            let v = self.fb.ins().load(
                                vty,
                                mf,
                                lane_base,
                                data_base + (c as i32) * 256,
                            );
                            comps.push(v);
                        }
                        self.define_ssa(rid, rt, SimdVal::Vector(comps));
                    }
                }
                return Ok(());
            }
        }
        let ops = &inst.operands;
        let res = self.resolve_resource(ops[2])?;
        let (
            img_set,
            img_binding,
            img_arr_elem,
            img_dyn_binding,
            samp_set,
            samp_binding,
            samp_arr_elem,
            samp_dyn_binding,
            samp_is_combined,
            image_ty,
        ) = match res {
            ResourceVal::SampledImage {
                img_set,
                img_binding,
                img_arr_elem,
                img_dyn_binding,
                samp_set,
                samp_binding,
                samp_arr_elem,
                samp_dyn_binding,
                samp_is_combined,
                image_ty,
            } => (
                img_set,
                img_binding,
                img_arr_elem,
                img_dyn_binding,
                samp_set,
                samp_binding,
                samp_arr_elem,
                samp_dyn_binding,
                samp_is_combined,
                image_ty,
            ),
            ResourceVal::Image {
                set,
                binding,
                arr_elem,
                dyn_binding,
                image_ty,
            } => (
                set,
                binding,
                arr_elem,
                dyn_binding,
                set,
                binding,
                arr_elem,
                dyn_binding,
                false,
                image_ty,
            ),
            _ => {
                return Err(CompileError::Unsupported(
                    "image sample operand is not a SampledImage".into(),
                ))
            }
        };

        let dim = self.image_dim(image_ty);
        let is_arrayed = self.is_image_arrayed(image_ty);
        let is_1d = dim == 0;
        let is_3d = dim == 2;
        let is_cube = dim == 3;
        let dim_kind: u8 = match dim {
            0 => 1,
            2 => 2,
            3 => 3,
            _ => 0,
        };

        let coord = self.eval_val(ops[3])?.as_components();
        if coord.is_empty() {
            return Err(CompileError::Unsupported(
                "image sample coordinate operand has 0 components".into(),
            ));
        }
        let (u_v, v_v, w_v, cube_arr_v, proj_q_v) = if is_proj {
            if !coord
                .iter()
                .all(|&c| self.fb.func.dfg.value_type(c) == types::F32X4)
            {
                return Err(CompileError::Unsupported(
                    "projected image sample requires 32-bit float coordinates".into(),
                ));
            }
            let q_idx = match dim {
                0 => 1usize,
                2 => 3usize,
                _ => 2usize,
            }
            .min(coord.len().saturating_sub(1));
            let q_v = coord[q_idx];
            let u = self.fb.ins().fdiv(coord[0], q_v);
            let v = if dim == 0 {
                self.splat_f32(0.0)
            } else {
                let c1 = coord.get(1).copied().unwrap_or_else(|| self.splat_f32(0.0));
                self.fb.ins().fdiv(c1, q_v)
            };
            let w = if is_3d && coord.len() >= 4 {
                Some(self.fb.ins().fdiv(coord[2], q_v))
            } else {
                None
            };
            (u, v, w, None, Some(q_v))
        } else {
            let u = coord[0];
            let v = coord.get(1).copied().unwrap_or_else(|| self.splat_f32(0.0));
            let w = if (is_3d || is_cube || (is_arrayed && !is_1d)) && coord.len() >= 3 {
                Some(coord[2])
            } else {
                None
            };
            let cube_arr = if is_cube && is_arrayed && coord.len() >= 4 {
                Some(coord[3])
            } else {
                None
            };
            (u, v, w, cube_arr, None)
        };

        let dref_v = if is_dref {
            let d = self.eval_val(ops[4])?.as_scalar()?;
            if let Some(q_v) = proj_q_v {
                if self.fb.func.dfg.value_type(d) != types::F32X4 {
                    return Err(CompileError::Unsupported(
                        "projected image Dref operand must be 32-bit float".into(),
                    ));
                }
                Some(self.fb.ins().fdiv(d, q_v))
            } else {
                Some(d)
            }
        } else {
            None
        };

        let mask_idx = if is_dref { 5 } else { 4 };
        let mut bias_id: Option<u32> = None;
        let mut lod_id: Option<u32> = None;
        let mut grad_ids: Option<(u32, u32)> = None;
        let mut const_offset_id: Option<u32> = None;
        let mut dyn_offset_id: Option<u32> = None;
        let mut min_lod_id: Option<u32> = None;
        if ops.len() > mask_idx {
            let mask = ops[mask_idx];
            let mut cursor = mask_idx + 1;
            if (mask & 0x0001) != 0 && cursor < ops.len() {
                bias_id = Some(ops[cursor]);
                cursor += 1;
            }
            if (mask & 0x0002) != 0 && cursor < ops.len() {
                lod_id = Some(ops[cursor]);
                cursor += 1;
            }
            if (mask & 0x0004) != 0 && cursor + 1 < ops.len() {
                grad_ids = Some((ops[cursor], ops[cursor + 1]));
                cursor += 2;
            }
            if (mask & 0x0008) != 0 && cursor < ops.len() {
                const_offset_id = Some(ops[cursor]);
                cursor += 1;
            }
            if (mask & 0x0010) != 0 && cursor < ops.len() {
                dyn_offset_id = Some(ops[cursor]);
                cursor += 1;
            }
            if (mask & 0x0020) != 0 && cursor < ops.len() {
                cursor += 1;
            }
            if (mask & 0x0040) != 0 && cursor < ops.len() {
                cursor += 1;
            }
            if (mask & 0x0080) != 0 && cursor < ops.len() {
                min_lod_id = Some(ops[cursor]);
                cursor += 1;
            }
            let _ = cursor;
        }

        let mut flags_u32 = 0u32;
        if is_explicit {
            flags_u32 |= SAMPLE_FLAG_EXPLICIT_LOD;
        }
        if is_dref {
            flags_u32 |= SAMPLE_FLAG_DREF;
        }
        if bias_id.is_some() {
            flags_u32 |= SAMPLE_FLAG_BIAS;
        }
        if is_arrayed {
            flags_u32 |= SAMPLE_FLAG_ARRAYED;
        }
        if is_1d {
            flags_u32 |= SAMPLE_FLAG_DIM_1D;
        }
        if is_3d {
            flags_u32 |= SAMPLE_FLAG_DIM_3D;
        }
        if is_cube {
            flags_u32 |= SAMPLE_FLAG_DIM_CUBE;
        }
        if grad_ids.is_some() {
            flags_u32 |= SAMPLE_FLAG_HAS_GRAD;
        }
        if min_lod_id.is_some() {
            flags_u32 |= SAMPLE_FLAG_HAS_MIN_LOD;
        }
        // Use per-lane dynamic offset scratch slots whenever `Offset` (0x0010) is used, or for
        // 3D `ConstOffset` (which needs a 3rd Z offset component beyond the 2x i8 flag encoding).
        let dyn_offset_src = dyn_offset_id.or(if is_3d { const_offset_id } else { None });
        if dyn_offset_src.is_some() {
            flags_u32 |= SAMPLE_FLAG_DYN_OFFSET;
        } else if let Some(cid) = const_offset_id {
            let (ox, oy) = self.decode_const_ivec2(cid);
            flags_u32 |=
                SAMPLE_FLAG_CONST_OFFSET | ((ox as u8 as u32) << 16) | ((oy as u8 as u32) << 24);
        }

        let extra_v = if let Some(dv) = dref_v {
            dv
        } else if is_explicit && grad_ids.is_none() {
            if let Some(lid) = lod_id {
                self.eval_val(lid)?.as_scalar()?
            } else {
                self.splat_f32(0.0)
            }
        } else if let Some(bid) = bias_id {
            self.eval_val(bid)?.as_scalar()?
        } else {
            self.splat_f32(0.0)
        };

        let flags_v = self.fb.ins().iconst(types::I32, flags_u32 as i64);

        // Zero-FFI inline fast path for explicit-LOD NEAREST + CLAMP_TO_EDGE on linear 2D RG16F
        // (hot inner loop in vkQuake XeGTAO `ssao_evaluate.comp` depth pyramid taps!).
        // Checked BEFORE any `tex_scratch_slot` stack stores so the fast path has zero stack traffic.
        let is_db_op = self.is_db_set(img_set) || self.is_db_set(samp_set);
        let can_inline_lod_rg16f = !is_db_op
            && is_explicit
            && !is_dref
            && !is_arrayed
            && !is_3d
            && !is_cube
            && !is_1d
            && const_offset_id.is_none()
            && dyn_offset_id.is_none()
            && grad_ids.is_none()
            && min_lod_id.is_none()
            && img_dyn_binding.is_none()
            && samp_dyn_binding.is_none()
            && (img_set as usize) < MAX_DESCRIPTOR_SETS
            && (samp_set as usize) < MAX_DESCRIPTOR_SETS
            && self.fb.func.dfg.value_type(extra_v) == types::F32X4
            && !crate::texture::kill_tex_enabled();
        if can_inline_lod_rg16f {
            let comp_tys = self.type_component_types(rt);
            if !comp_tys.is_empty() && comp_tys[0] == types::F32X4 {
                if let Some(comps) = self.emit_inline_sample_lod_rg16f_2d(
                    img_set,
                    img_binding,
                    samp_set,
                    samp_binding,
                    u_v,
                    v_v,
                    extra_v,
                    flags_v,
                    dim_kind,
                    &comp_tys,
                ) {
                    if comps.len() == 1 {
                        self.define_ssa(rid, rt, SimdVal::Scalar(comps[0]));
                    } else {
                        self.define_ssa(rid, rt, SimdVal::Vector(comps));
                    }
                    return Ok(());
                }
            }
        }

        let u4_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 0);
        let v4_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 16);
        let extra4_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 32);
        let out_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 64);

        self.fb.ins().store(MemFlagsData::new(), u_v, u4_ptr, 0);
        self.fb.ins().store(MemFlagsData::new(), v_v, v4_ptr, 0);
        self.fb
            .ins()
            .store(MemFlagsData::new(), extra_v, extra4_ptr, 0);
        if let Some(wv) = w_v {
            self.fb.ins().store(MemFlagsData::new(), wv, out_ptr, 0);
        }
        if let Some(cav) = cube_arr_v {
            self.fb.ins().store(MemFlagsData::new(), cav, out_ptr, 16);
        } else if is_dref && is_explicit && grad_ids.is_none() {
            let lod_v = if let Some(lid) = lod_id {
                self.eval_val(lid)?.as_scalar()?
            } else {
                self.splat_f32(0.0)
            };
            self.fb.ins().store(MemFlagsData::new(), lod_v, out_ptr, 16);
        }
        if let Some(mlid) = min_lod_id {
            let mlv = self.eval_val(mlid)?.as_scalar()?;
            self.fb.ins().store(MemFlagsData::new(), mlv, out_ptr, 32);
        }
        if is_dref {
            if let Some(bid) = bias_id {
                let bv = self.eval_val(bid)?.as_scalar()?;
                self.fb.ins().store(MemFlagsData::new(), bv, out_ptr, 48);
            } else if cube_arr_v.is_some() && is_explicit && grad_ids.is_none() {
                // `out_ptr + 16` holds the cube-array layer; explicit LOD is mutually exclusive
                // with `Bias`, so reuse `out_ptr + 48`.
                let lod_v = if let Some(lid) = lod_id {
                    self.eval_val(lid)?.as_scalar()?
                } else {
                    self.splat_f32(0.0)
                };
                self.fb.ins().store(MemFlagsData::new(), lod_v, out_ptr, 48);
            }
        }
        if let Some((dx_id, dy_id)) = grad_ids {
            let dx = self.eval_val(dx_id)?.as_components();
            let dy = self.eval_val(dy_id)?.as_components();
            let zero_f = self.splat_f32(0.0);
            let dx_u = dx[0];
            let dx_v = dx.get(1).copied().unwrap_or(zero_f);
            let dx_w = dx.get(2).copied().unwrap_or(zero_f);
            let dy_u = dy[0];
            let dy_v = dy.get(1).copied().unwrap_or(zero_f);
            let dy_w = dy.get(2).copied().unwrap_or(zero_f);
            self.fb.ins().store(MemFlagsData::new(), dx_u, out_ptr, 64);
            self.fb.ins().store(MemFlagsData::new(), dx_v, out_ptr, 80);
            self.fb.ins().store(MemFlagsData::new(), dy_u, out_ptr, 96);
            self.fb.ins().store(MemFlagsData::new(), dy_v, out_ptr, 112);
            // Store 3rd gradient component (Cube / 3D `textureGrad`) past `img_sb4`/`samp_sb4`/`mask4`.
            self.fb.ins().store(MemFlagsData::new(), dx_w, out_ptr, 176);
            self.fb.ins().store(MemFlagsData::new(), dy_w, out_ptr, 192);
        }
        if let Some(oid) = dyn_offset_src {
            let oc = self.eval_val(oid)?.as_components();
            let zero_i = self.splat_i32(0);
            let ox_v = oc.first().copied().unwrap_or(zero_i);
            let oy_v = oc.get(1).copied().unwrap_or(zero_i);
            let oz_v = oc.get(2).copied().unwrap_or(zero_i);
            if self.fb.func.dfg.value_type(ox_v) != types::I32X4
                || self.fb.func.dfg.value_type(oy_v) != types::I32X4
                || self.fb.func.dfg.value_type(oz_v) != types::I32X4
            {
                return Err(CompileError::Unsupported(
                    "OpImageSample dynamic offset must be <=32-bit integer".into(),
                ));
            }
            self.fb.ins().store(MemFlagsData::new(), ox_v, out_ptr, 208);
            self.fb.ins().store(MemFlagsData::new(), oy_v, out_ptr, 224);
            self.fb.ins().store(MemFlagsData::new(), oz_v, out_ptr, 240);
        }

        if is_db_op {
            if img_dyn_binding.is_some() || samp_dyn_binding.is_some() {
                let mask_v = self.fb.use_var(self.exec_mask_var);
                let img_diff = if let Some(dv) = img_dyn_binding {
                    let v = self.fb.use_var(dv);
                    let l0 = self.fb.ins().extractlane(v, 0);
                    let s0 = self.fb.ins().splat(types::I32X4, l0);
                    let ne = self.fb.ins().icmp(IntCC::NotEqual, v, s0);
                    self.fb.ins().vany_true(ne)
                } else {
                    self.fb.ins().iconst(types::I8, 0)
                };
                let samp_diff = if let Some(dv) = samp_dyn_binding {
                    let v = self.fb.use_var(dv);
                    let l0 = self.fb.ins().extractlane(v, 0);
                    let s0 = self.fb.ins().splat(types::I32X4, l0);
                    let ne = self.fb.ins().icmp(IntCC::NotEqual, v, s0);
                    self.fb.ins().vany_true(ne)
                } else {
                    self.fb.ins().iconst(types::I8, 0)
                };
                let any_diff = self.fb.ins().bor(img_diff, samp_diff);
                let no_diff = self.fb.ins().icmp_imm_u(IntCC::Equal, any_diff, 0);
                let all_active = self.fb.ins().vall_true(mask_v);
                let uniform_fast = self.fb.ins().band(all_active, no_diff);
                let uni_blk = self.fb.create_block();
                let nu_blk = self.fb.create_block();
                let join_blk = self.fb.create_block();
                self.fb.ins().brif(uniform_fast, uni_blk, &[], nu_blk, &[]);

                self.fb.switch_to_block(uni_blk);
                self.maybe_seal(uni_blk);
                let img_ptr0 = self.emit_any_img_ptr_lane(
                    img_set,
                    img_binding,
                    img_arr_elem,
                    img_dyn_binding,
                    0,
                );
                let samp_ptr0 = self.emit_any_samp_ptr_lane(
                    samp_set,
                    samp_binding,
                    samp_arr_elem,
                    samp_dyn_binding,
                    0,
                    samp_is_combined,
                );
                self.fb.ins().call(
                    self.math.sample_2d_db,
                    &[
                        img_ptr0, samp_ptr0, u4_ptr, v4_ptr, extra4_ptr, flags_v, out_ptr,
                    ],
                );
                self.fb.ins().jump(join_blk, &[]);

                self.fb.switch_to_block(nu_blk);
                self.maybe_seal(nu_blk);
                let (img_ptrs4_ptr, samp_ptrs4_ptr, mask4_ptr) = self.emit_db_img_samp_ptrs4(
                    img_set,
                    img_binding,
                    img_arr_elem,
                    img_dyn_binding,
                    samp_set,
                    samp_binding,
                    samp_arr_elem,
                    samp_dyn_binding,
                    samp_is_combined,
                    mask_v,
                );
                self.fb.ins().call(
                    self.math.sample_2d_nu_db,
                    &[
                        img_ptrs4_ptr,
                        samp_ptrs4_ptr,
                        mask4_ptr,
                        u4_ptr,
                        v4_ptr,
                        extra4_ptr,
                        flags_v,
                        out_ptr,
                    ],
                );
                self.fb.ins().jump(join_blk, &[]);

                self.fb.switch_to_block(join_blk);
                self.maybe_seal(join_blk);
            } else {
                let img_ptr = self.emit_any_img_ptr_static(img_set, img_binding, img_arr_elem);
                let samp_ptr = self.emit_any_samp_ptr_static(
                    samp_set,
                    samp_binding,
                    samp_arr_elem,
                    samp_is_combined,
                );
                self.fb.ins().call(
                    self.math.sample_2d_db,
                    &[
                        img_ptr, samp_ptr, u4_ptr, v4_ptr, extra4_ptr, flags_v, out_ptr,
                    ],
                );
            }
        } else if img_dyn_binding.is_some() || samp_dyn_binding.is_some() {
            let img_sb4_v = self.emit_sb_i32x4(img_set, img_binding, img_dyn_binding);
            let samp_sb4_v = self.emit_sb_i32x4(samp_set, samp_binding, samp_dyn_binding);
            let mask_v = self.fb.use_var(self.exec_mask_var);
            let img_sb0 = self.fb.ins().extractlane(img_sb4_v, 0);
            let samp_sb0 = self.fb.ins().extractlane(samp_sb4_v, 0);
            let img_diff = if img_dyn_binding.is_some() {
                let s0 = self.fb.ins().splat(types::I32X4, img_sb0);
                let ne = self.fb.ins().icmp(IntCC::NotEqual, img_sb4_v, s0);
                self.fb.ins().vany_true(ne)
            } else {
                self.fb.ins().iconst(types::I8, 0)
            };
            let samp_diff = if samp_dyn_binding.is_some() {
                let s0 = self.fb.ins().splat(types::I32X4, samp_sb0);
                let ne = self.fb.ins().icmp(IntCC::NotEqual, samp_sb4_v, s0);
                self.fb.ins().vany_true(ne)
            } else {
                self.fb.ins().iconst(types::I8, 0)
            };
            let any_diff = self.fb.ins().bor(img_diff, samp_diff);
            let no_diff = self.fb.ins().icmp_imm_u(IntCC::Equal, any_diff, 0);
            let all_active = self.fb.ins().vall_true(mask_v);
            let uniform_fast = self.fb.ins().band(all_active, no_diff);
            let uni_blk = self.fb.create_block();
            let nu_blk = self.fb.create_block();
            let join_blk = self.fb.create_block();
            self.fb.ins().brif(uniform_fast, uni_blk, &[], nu_blk, &[]);

            self.fb.switch_to_block(uni_blk);
            self.maybe_seal(uni_blk);
            self.fb.ins().call(
                self.math.sample_2d_uniform_dyn,
                &[
                    self.desc_table_ptr,
                    img_sb0,
                    samp_sb0,
                    u4_ptr,
                    v4_ptr,
                    extra4_ptr,
                    flags_v,
                    out_ptr,
                ],
            );
            self.fb.ins().jump(join_blk, &[]);

            self.fb.switch_to_block(nu_blk);
            self.maybe_seal(nu_blk);
            let img_sb4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 192);
            let samp_sb4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 208);
            let mask4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 224);
            self.fb
                .ins()
                .store(MemFlagsData::new(), img_sb4_v, img_sb4_ptr, 0);
            self.fb
                .ins()
                .store(MemFlagsData::new(), samp_sb4_v, samp_sb4_ptr, 0);
            self.fb
                .ins()
                .store(MemFlagsData::new(), mask_v, mask4_ptr, 0);
            self.fb.ins().call(
                self.math.sample_2d_nu,
                &[
                    self.desc_table_ptr,
                    img_sb4_ptr,
                    samp_sb4_ptr,
                    mask4_ptr,
                    u4_ptr,
                    v4_ptr,
                    extra4_ptr,
                    flags_v,
                    out_ptr,
                ],
            );
            self.fb.ins().jump(join_blk, &[]);

            self.fb.switch_to_block(join_blk);
            self.maybe_seal(join_blk);
        } else {
            let img_sb_v = self.emit_sb_i32(img_set, img_binding, None);
            let samp_sb_v = self.emit_sb_i32(samp_set, samp_binding, None);
            let args = [
                self.desc_table_ptr,
                img_sb_v,
                samp_sb_v,
                u4_ptr,
                v4_ptr,
                extra4_ptr,
                flags_v,
                out_ptr,
            ];
            let site_opt = if (img_set as usize) < MAX_DESCRIPTOR_SETS
                && (samp_set as usize) < MAX_DESCRIPTOR_SETS
            {
                let site_desc = SampleSiteDesc {
                    img_set: img_set as u8,
                    img_binding,
                    samp_set: samp_set as u8,
                    samp_binding,
                    is_explicit_lod: is_explicit,
                    is_dref,
                    is_arrayed,
                    has_bias: bias_id.is_some(),
                    has_offset: const_offset_id.is_some() || dyn_offset_id.is_some(),
                    has_grad: grad_ids.is_some(),
                    has_min_lod: min_lod_id.is_some(),
                    dim_kind,
                };
                self.register_sample_site(site_desc)
            } else {
                None
            };
            if let Some(site_id) = site_opt {
                let fn_off = (offset_of!(DescriptorTable, site_fns)
                    + site_id * core::mem::size_of::<usize>()) as i32;
                let fn_ptr = self.fb.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly().with_can_move(),
                    self.desc_table_ptr,
                    fn_off,
                );
                self.fb
                    .ins()
                    .call_indirect(self.math.sample_2d_sig, fn_ptr, &args);
            } else {
                self.fb.ins().call(self.math.sample_2d, &args);
            }
        }

        if is_dref {
            let r = self
                .fb
                .ins()
                .load(types::F32X4, MemFlagsData::new(), out_ptr, 0);
            self.define_ssa(rid, rt, SimdVal::Scalar(r));
        } else {
            let comp_tys = self.type_component_types(rt);
            if comp_tys.is_empty()
                || comp_tys.len() > 4
                || !comp_tys
                    .iter()
                    .all(|&t| t == types::F32X4 || t == types::I32X4)
            {
                return Err(CompileError::Unsupported(
                    "OpImageSample result type must be 1..=4 lanes of 32-bit float/int".into(),
                ));
            }
            if comp_tys.len() == 1 {
                let r = self
                    .fb
                    .ins()
                    .load(comp_tys[0], MemFlagsData::new(), out_ptr, 0);
                self.define_ssa(rid, rt, SimdVal::Scalar(r));
            } else {
                let mut comps = Vec::with_capacity(comp_tys.len());
                for (c, vty) in comp_tys.into_iter().enumerate() {
                    let v = self
                        .fb
                        .ins()
                        .load(vty, MemFlagsData::new(), out_ptr, (c * 16) as i32);
                    comps.push(v);
                }
                self.define_ssa(rid, rt, SimdVal::Vector(comps));
            }
        }
        Ok(())
    }

    pub(super) fn emit_image_gather(
        &mut self,
        inst: &SpirvInst,
        is_dref: bool,
    ) -> Result<(), CompileError> {
        let (rt, rid) = self.inst_result_pair(inst)?;
        if self.type_component_types(rt).len() > 4 {
            return Err(CompileError::Unsupported(
                "OpImageGather result type exceeds 4 components".into(),
            ));
        }
        let ops = &inst.operands;
        let res = self.resolve_resource(ops[2])?;
        let (
            img_set,
            img_binding,
            img_arr_elem,
            img_dyn_binding,
            samp_set,
            samp_binding,
            samp_arr_elem,
            samp_dyn_binding,
            samp_is_combined,
            image_ty,
        ) = match res {
            ResourceVal::SampledImage {
                img_set,
                img_binding,
                img_arr_elem,
                img_dyn_binding,
                samp_set,
                samp_binding,
                samp_arr_elem,
                samp_dyn_binding,
                samp_is_combined,
                image_ty,
            } => (
                img_set,
                img_binding,
                img_arr_elem,
                img_dyn_binding,
                samp_set,
                samp_binding,
                samp_arr_elem,
                samp_dyn_binding,
                samp_is_combined,
                image_ty,
            ),
            ResourceVal::Image {
                set,
                binding,
                arr_elem,
                dyn_binding,
                image_ty,
            } => (
                set,
                binding,
                arr_elem,
                dyn_binding,
                set,
                binding,
                arr_elem,
                dyn_binding,
                false,
                image_ty,
            ),
            _ => {
                return Err(CompileError::Unsupported(
                    "image gather operand is not a SampledImage".into(),
                ))
            }
        };

        let dim = self.image_dim(image_ty);
        let is_arrayed = self.is_image_arrayed(image_ty);
        let is_cube = dim == 3;
        let coord = self.eval_val(ops[3])?.as_components();
        if coord.is_empty() {
            return Err(CompileError::Unsupported(
                "image gather coordinate operand has 0 components".into(),
            ));
        }
        let u_v = coord[0];
        let v_v = coord.get(1).copied().unwrap_or_else(|| self.splat_f32(0.0));
        let w_v = if (is_arrayed || is_cube) && coord.len() >= 3 {
            Some(coord[2])
        } else {
            None
        };
        let cube_arr_v = if is_cube && is_arrayed && coord.len() >= 4 {
            Some(coord[3])
        } else {
            None
        };

        let mut flags_u32 = 0u32;
        if is_arrayed {
            flags_u32 |= SAMPLE_FLAG_ARRAYED;
        }
        if is_cube {
            flags_u32 |= SAMPLE_FLAG_DIM_CUBE;
        }
        let extra_v = if is_dref {
            flags_u32 |= SAMPLE_FLAG_DREF;
            let v = self.eval_val(ops[4])?.as_scalar()?;
            if self.fb.func.dfg.value_type(v) != types::F32X4 {
                return Err(CompileError::Unsupported(
                    "OpImageDrefGather Dref operand must be f32".into(),
                ));
            }
            v
        } else if let Some(comp) = self.const_u32(ops[4]) {
            flags_u32 |= (comp & 3) << 12;
            self.splat_f32(0.0)
        } else {
            flags_u32 |= SAMPLE_FLAG_DYN_COMP;
            let v = self.eval_val(ops[4])?.as_scalar()?;
            if self.fb.func.dfg.value_type(v) != types::I32X4 {
                return Err(CompileError::Unsupported(
                    "OpImageGather dynamic component must be <=32-bit integer".into(),
                ));
            }
            v
        };

        let mut dyn_offset_v: Option<(Value, Value)> = None;
        let mut const_offsets_arr: Option<[(i32, i32); 4]> = None;
        if ops.len() > 5 {
            let mask = ops[5];
            let mut cursor = 6;
            if (mask & 0x0001) != 0 && cursor < ops.len() {
                cursor += 1;
            }
            if (mask & 0x0002) != 0 && cursor < ops.len() {
                cursor += 1;
            }
            if (mask & 0x0004) != 0 && cursor + 1 < ops.len() {
                cursor += 2;
            }
            if (mask & 0x0008) != 0 && cursor < ops.len() {
                let (ox, oy) = self.decode_const_ivec2(ops[cursor]);
                flags_u32 |= SAMPLE_FLAG_CONST_OFFSET
                    | ((ox as u8 as u32) << 16)
                    | ((oy as u8 as u32) << 24);
                cursor += 1;
            }
            if (mask & 0x0010) != 0 && cursor < ops.len() {
                let off_comps = self.eval_val(ops[cursor])?.as_components();
                if off_comps.is_empty() {
                    return Err(CompileError::Unsupported(
                        "OpImageGather dynamic offset has 0 components".into(),
                    ));
                }
                let ox = off_comps[0];
                let oy = off_comps
                    .get(1)
                    .copied()
                    .unwrap_or_else(|| self.splat_i32(0));
                if self.fb.func.dfg.value_type(ox) != types::I32X4
                    || self.fb.func.dfg.value_type(oy) != types::I32X4
                {
                    return Err(CompileError::Unsupported(
                        "OpImageGather dynamic offset must be <=32-bit integer".into(),
                    ));
                }
                dyn_offset_v = Some((ox, oy));
                flags_u32 |= SAMPLE_FLAG_DYN_OFFSET;
                cursor += 1;
            }
            if (mask & 0x0020) != 0 && cursor < ops.len() {
                const_offsets_arr = Some(self.decode_const_ivec2_array4(ops[cursor]));
                flags_u32 |= SAMPLE_FLAG_CONST_OFFSETS;
                cursor += 1;
            }
            let _ = cursor;
        }

        let flags_v = self.fb.ins().iconst(types::I32, flags_u32 as i64);

        // Zero-FFI inline fast path for 2D linear CLAMP_TO_EDGE `textureGather[Offset]`
        // on `R8_UNORM` & `R16G16_SFLOAT` (zero stack traffic on the fast path!).
        let const_comp_opt = if !is_dref {
            self.const_u32(ops[4])
        } else {
            None
        };
        let is_db_op = self.is_db_set(img_set) || self.is_db_set(samp_set);
        let can_inline_gather = !is_db_op
            && !is_dref
            && !is_arrayed
            && !is_cube
            && dyn_offset_v.is_none()
            && const_offsets_arr.is_none()
            && img_dyn_binding.is_none()
            && samp_dyn_binding.is_none()
            && (img_set as usize) < MAX_DESCRIPTOR_SETS
            && (samp_set as usize) < MAX_DESCRIPTOR_SETS
            && const_comp_opt.is_some_and(|c| c <= 1)
            && !crate::texture::kill_tex_enabled();
        if can_inline_gather {
            let comp_tys = self.type_component_types(rt);
            if comp_tys.len() == 4 && comp_tys.iter().all(|&t| t == types::F32X4) {
                let const_comp = const_comp_opt.unwrap() as usize;
                let (ox, oy) = if (flags_u32 & SAMPLE_FLAG_CONST_OFFSET) != 0 {
                    (
                        ((flags_u32 >> 16) & 0xFF) as u8 as i8 as i32,
                        ((flags_u32 >> 24) & 0xFF) as u8 as i8 as i32,
                    )
                } else {
                    (0, 0)
                };
                let comps = self.emit_inline_image_gather_2d(
                    img_set,
                    img_binding,
                    samp_set,
                    samp_binding,
                    u_v,
                    v_v,
                    extra_v,
                    const_comp,
                    ox,
                    oy,
                    flags_v,
                );
                self.define_ssa(rid, rt, SimdVal::Vector(comps));
                return Ok(());
            }
        }

        let u4_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 0);
        let v4_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 16);
        let extra4_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 32);
        let out_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 64);

        self.fb.ins().store(MemFlagsData::new(), u_v, u4_ptr, 0);
        self.fb.ins().store(MemFlagsData::new(), v_v, v4_ptr, 0);
        self.fb
            .ins()
            .store(MemFlagsData::new(), extra_v, extra4_ptr, 0);
        if let Some(wv) = w_v {
            self.fb.ins().store(MemFlagsData::new(), wv, out_ptr, 0);
        }
        if let Some(cav) = cube_arr_v {
            self.fb.ins().store(MemFlagsData::new(), cav, out_ptr, 16);
        }
        if let Some((ox, oy)) = dyn_offset_v {
            self.fb.ins().store(MemFlagsData::new(), ox, out_ptr, 32);
            self.fb.ins().store(MemFlagsData::new(), oy, out_ptr, 48);
        } else if let Some(offs) = const_offsets_arr {
            for (k, (ox, oy)) in offs.iter().enumerate() {
                let vx = self.fb.ins().iconst(types::I32, *ox as i64);
                let vy = self.fb.ins().iconst(types::I32, *oy as i64);
                self.fb
                    .ins()
                    .store(MemFlagsData::new(), vx, out_ptr, (32 + k * 8) as i32);
                self.fb
                    .ins()
                    .store(MemFlagsData::new(), vy, out_ptr, (32 + k * 8 + 4) as i32);
            }
        }

        if is_db_op {
            if img_dyn_binding.is_some() || samp_dyn_binding.is_some() {
                let mask_v = self.fb.use_var(self.exec_mask_var);
                let (img_ptrs4_ptr, samp_ptrs4_ptr, mask4_ptr) = self.emit_db_img_samp_ptrs4(
                    img_set,
                    img_binding,
                    img_arr_elem,
                    img_dyn_binding,
                    samp_set,
                    samp_binding,
                    samp_arr_elem,
                    samp_dyn_binding,
                    samp_is_combined,
                    mask_v,
                );
                self.fb.ins().call(
                    self.math.image_gather_nu_db,
                    &[
                        img_ptrs4_ptr,
                        samp_ptrs4_ptr,
                        mask4_ptr,
                        u4_ptr,
                        v4_ptr,
                        extra4_ptr,
                        flags_v,
                        out_ptr,
                    ],
                );
            } else {
                let img_ptr = self.emit_any_img_ptr_static(img_set, img_binding, img_arr_elem);
                let samp_ptr = self.emit_any_samp_ptr_static(
                    samp_set,
                    samp_binding,
                    samp_arr_elem,
                    samp_is_combined,
                );
                self.fb.ins().call(
                    self.math.image_gather_db,
                    &[
                        img_ptr, samp_ptr, u4_ptr, v4_ptr, extra4_ptr, flags_v, out_ptr,
                    ],
                );
            }
        } else if img_dyn_binding.is_some() || samp_dyn_binding.is_some() {
            let img_sb4_v = self.emit_sb_i32x4(img_set, img_binding, img_dyn_binding);
            let samp_sb4_v = self.emit_sb_i32x4(samp_set, samp_binding, samp_dyn_binding);
            let mask_v = self.fb.use_var(self.exec_mask_var);
            let img_sb4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 192);
            let samp_sb4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 208);
            let mask4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 224);
            self.fb
                .ins()
                .store(MemFlagsData::new(), img_sb4_v, img_sb4_ptr, 0);
            self.fb
                .ins()
                .store(MemFlagsData::new(), samp_sb4_v, samp_sb4_ptr, 0);
            self.fb
                .ins()
                .store(MemFlagsData::new(), mask_v, mask4_ptr, 0);
            self.fb.ins().call(
                self.math.image_gather_nu,
                &[
                    self.desc_table_ptr,
                    img_sb4_ptr,
                    samp_sb4_ptr,
                    mask4_ptr,
                    u4_ptr,
                    v4_ptr,
                    extra4_ptr,
                    flags_v,
                    out_ptr,
                ],
            );
        } else {
            let img_sb_v = self.emit_sb_i32(img_set, img_binding, None);
            let samp_sb_v = self.emit_sb_i32(samp_set, samp_binding, None);
            self.fb.ins().call(
                self.math.image_gather,
                &[
                    self.desc_table_ptr,
                    img_sb_v,
                    samp_sb_v,
                    u4_ptr,
                    v4_ptr,
                    extra4_ptr,
                    flags_v,
                    out_ptr,
                ],
            );
        }

        let comp_tys = self.type_component_types(rt);
        if comp_tys.is_empty()
            || comp_tys.len() > 4
            || !comp_tys
                .iter()
                .all(|&t| t == types::F32X4 || t == types::I32X4)
        {
            return Err(CompileError::Unsupported(
                "OpImageGather result type must be 1..=4 lanes of 32-bit float/int".into(),
            ));
        }
        let mut comps = Vec::with_capacity(comp_tys.len());
        for (c, vty) in comp_tys.into_iter().enumerate() {
            let v = self
                .fb
                .ins()
                .load(vty, MemFlagsData::new(), out_ptr, (c * 16) as i32);
            comps.push(v);
        }
        self.define_ssa(rid, rt, SimdVal::Vector(comps));
        Ok(())
    }

    pub(super) fn emit_image_query_lod(&mut self, inst: &SpirvInst) -> Result<(), CompileError> {
        let (rt, rid) = self.inst_result_pair(inst)?;
        let ops = &inst.operands;
        let (
            img_set,
            img_binding,
            img_arr_elem,
            img_dyn_binding,
            samp_set,
            samp_binding,
            samp_arr_elem,
            samp_dyn_binding,
            samp_is_combined,
        ) = match self.resolve_resource(ops[2])? {
            ResourceVal::SampledImage {
                img_set,
                img_binding,
                img_arr_elem,
                img_dyn_binding,
                samp_set,
                samp_binding,
                samp_arr_elem,
                samp_dyn_binding,
                samp_is_combined,
                ..
            } => (
                img_set,
                img_binding,
                img_arr_elem,
                img_dyn_binding,
                samp_set,
                samp_binding,
                samp_arr_elem,
                samp_dyn_binding,
                samp_is_combined,
            ),
            ResourceVal::Image {
                set,
                binding,
                arr_elem,
                dyn_binding,
                ..
            } => (
                set,
                binding,
                arr_elem,
                dyn_binding,
                set,
                binding,
                arr_elem,
                dyn_binding,
                false,
            ),
            _ => {
                return Err(CompileError::Unsupported(
                    "OpImageQueryLod operand is not a SampledImage".into(),
                ))
            }
        };
        let coord = self.eval_val(ops[3])?.as_components();
        if coord.is_empty() {
            return Err(CompileError::Unsupported(
                "OpImageQueryLod coordinate operand has 0 components".into(),
            ));
        }
        let u_v = coord[0];
        let v_v = coord.get(1).copied().unwrap_or_else(|| self.splat_f32(0.0));
        let w_v = coord.get(2).copied().unwrap_or_else(|| self.splat_f32(0.0));
        let u4_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 0);
        let v4_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 16);
        let out_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 64);
        self.fb.ins().store(MemFlagsData::new(), u_v, u4_ptr, 0);
        self.fb.ins().store(MemFlagsData::new(), v_v, v4_ptr, 0);
        self.fb.ins().store(MemFlagsData::new(), w_v, out_ptr, 0);

        let is_db_op = self.is_db_set(img_set) || self.is_db_set(samp_set);
        if is_db_op {
            if img_dyn_binding.is_some() || samp_dyn_binding.is_some() {
                let mask_v = self.fb.use_var(self.exec_mask_var);
                let (img_ptrs4_ptr, samp_ptrs4_ptr, mask4_ptr) = self.emit_db_img_samp_ptrs4(
                    img_set,
                    img_binding,
                    img_arr_elem,
                    img_dyn_binding,
                    samp_set,
                    samp_binding,
                    samp_arr_elem,
                    samp_dyn_binding,
                    samp_is_combined,
                    mask_v,
                );
                self.fb.ins().call(
                    self.math.image_query_lod_nu_db,
                    &[
                        img_ptrs4_ptr,
                        samp_ptrs4_ptr,
                        mask4_ptr,
                        u4_ptr,
                        v4_ptr,
                        out_ptr,
                    ],
                );
            } else {
                let img_ptr = self.emit_any_img_ptr_static(img_set, img_binding, img_arr_elem);
                let samp_ptr = self.emit_any_samp_ptr_static(
                    samp_set,
                    samp_binding,
                    samp_arr_elem,
                    samp_is_combined,
                );
                self.fb.ins().call(
                    self.math.image_query_lod_db,
                    &[img_ptr, samp_ptr, u4_ptr, v4_ptr, out_ptr],
                );
            }
        } else if img_dyn_binding.is_some() || samp_dyn_binding.is_some() {
            let img_sb4_v = self.emit_sb_i32x4(img_set, img_binding, img_dyn_binding);
            let samp_sb4_v = self.emit_sb_i32x4(samp_set, samp_binding, samp_dyn_binding);
            let mask_v = self.fb.use_var(self.exec_mask_var);
            let img_sb4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 192);
            let samp_sb4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 208);
            let mask4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 224);
            self.fb
                .ins()
                .store(MemFlagsData::new(), img_sb4_v, img_sb4_ptr, 0);
            self.fb
                .ins()
                .store(MemFlagsData::new(), samp_sb4_v, samp_sb4_ptr, 0);
            self.fb
                .ins()
                .store(MemFlagsData::new(), mask_v, mask4_ptr, 0);
            self.fb.ins().call(
                self.math.image_query_lod_nu,
                &[
                    self.desc_table_ptr,
                    img_sb4_ptr,
                    samp_sb4_ptr,
                    mask4_ptr,
                    u4_ptr,
                    v4_ptr,
                    out_ptr,
                ],
            );
        } else {
            let img_sb_v = self.emit_sb_i32(img_set, img_binding, None);
            let samp_sb_v = self.emit_sb_i32(samp_set, samp_binding, None);
            self.fb.ins().call(
                self.math.image_query_lod,
                &[
                    self.desc_table_ptr,
                    img_sb_v,
                    samp_sb_v,
                    u4_ptr,
                    v4_ptr,
                    out_ptr,
                ],
            );
        }
        let x = self
            .fb
            .ins()
            .load(types::F32X4, MemFlagsData::new(), out_ptr, 0);
        let y = self
            .fb
            .ins()
            .load(types::F32X4, MemFlagsData::new(), out_ptr, 16);
        self.define_ssa(rid, rt, SimdVal::Vector(vec![x, y]));
        Ok(())
    }

    pub(super) fn emit_image_fetch_or_read(
        &mut self,
        inst: &SpirvInst,
    ) -> Result<(), CompileError> {
        let (rt, rid) = self.inst_result_pair(inst)?;
        if self.type_component_types(rt).len() > 4 {
            return Err(CompileError::Unsupported(
                "OpImageFetch/OpImageRead result type exceeds 4 components".into(),
            ));
        }
        let ops = &inst.operands;
        let (set, binding, arr_elem, dyn_binding, image_ty) = match self.resolve_resource(ops[2])? {
            ResourceVal::Image {
                set,
                binding,
                arr_elem,
                dyn_binding,
                image_ty,
            } => (set, binding, arr_elem, dyn_binding, image_ty),
            ResourceVal::SampledImage {
                img_set,
                img_binding,
                img_arr_elem,
                img_dyn_binding,
                image_ty,
                ..
            } => (
                img_set,
                img_binding,
                img_arr_elem,
                img_dyn_binding,
                image_ty,
            ),
            _ => {
                return Err(CompileError::Unsupported(
                    "OpImageFetch/Read operand is not an image".into(),
                ))
            }
        };
        let dim = self.image_dim(image_ty);
        let is_arrayed = self.is_image_arrayed(image_ty);
        let is_1d = dim == 0;
        let is_3d = dim == 2;
        let is_cube = dim == 3;
        let is_buf = dim == 5;
        let is_subpass = dim == 6;
        let coord = self.eval_val(ops[3])?.as_components();
        if coord.is_empty()
            || !coord
                .iter()
                .all(|&v| self.fb.func.dfg.value_type(v) == types::I32X4)
        {
            return Err(CompileError::Unsupported(
                "OpImageFetch/Read coordinate must be <=32-bit integer".into(),
            ));
        }
        let (mut x_v, mut y_v) = if is_subpass && self.stage == CompileStage::Fragment {
            // Dim::SubpassData (`subpassLoad`): coord is relative offset to integer gl_FragCoord.xy
            let fx = self.fb.ins().fcvt_to_sint_sat(types::I32X4, self.fs_px_v);
            let fy = self.fb.ins().fcvt_to_sint_sat(types::I32X4, self.fs_py_v);
            let ox = coord[0];
            let oy = coord.get(1).copied().unwrap_or_else(|| self.splat_i32(0));
            (self.fb.ins().iadd(fx, ox), self.fb.ins().iadd(fy, oy))
        } else {
            (
                coord[0],
                coord.get(1).copied().unwrap_or_else(|| self.splat_i32(0)),
            )
        };
        let mut z_coord = coord.get(2).copied();

        let mut lod_id: Option<u32> = None;
        let mut const_offset_id: Option<u32> = None;
        let mut offset_id: Option<u32> = None;
        let mut sample_id: Option<u32> = None;
        if ops.len() > 4 {
            let mask = ops[4];
            let mut cursor = 5;
            if (mask & 0x0001) != 0 && cursor < ops.len() {
                cursor += 1; // Bias
            }
            if (mask & 0x0002) != 0 && cursor < ops.len() {
                lod_id = Some(ops[cursor]);
                cursor += 1; // Lod
            }
            if (mask & 0x0004) != 0 && cursor + 1 < ops.len() {
                cursor += 2; // Grad (dx, dy)
            }
            if (mask & 0x0008) != 0 && cursor < ops.len() {
                const_offset_id = Some(ops[cursor]);
                cursor += 1; // ConstOffset
            }
            if (mask & 0x0010) != 0 && cursor < ops.len() {
                offset_id = Some(ops[cursor]);
                cursor += 1; // Offset
            }
            if (mask & 0x0020) != 0 && cursor < ops.len() {
                cursor += 1; // ConstOffsets
            }
            if (mask & 0x0040) != 0 && cursor < ops.len() {
                sample_id = Some(ops[cursor]);
                cursor += 1; // Sample
            }
            let _ = cursor;
        }
        for oid in [const_offset_id, offset_id].into_iter().flatten() {
            let off_comps = self.eval_val(oid)?.as_components();
            if !off_comps
                .iter()
                .all(|&v| self.fb.func.dfg.value_type(v) == types::I32X4)
            {
                return Err(CompileError::Unsupported(
                    "OpImageFetch/Read offset must be <=32-bit integer".into(),
                ));
            }
            if !off_comps.is_empty() {
                x_v = self.fb.ins().iadd(x_v, off_comps[0]);
            }
            if !is_1d && off_comps.len() >= 2 {
                y_v = self.fb.ins().iadd(y_v, off_comps[1]);
            }
            if is_3d && off_comps.len() >= 3 {
                if let Some(zc) = z_coord {
                    z_coord = Some(self.fb.ins().iadd(zc, off_comps[2]));
                }
            }
        }

        let mut flags_u32 = 0u32;
        if is_arrayed || is_cube {
            flags_u32 |= SAMPLE_FLAG_ARRAYED;
        }
        if is_1d {
            flags_u32 |= SAMPLE_FLAG_DIM_1D;
        }
        if is_3d {
            flags_u32 |= SAMPLE_FLAG_DIM_3D;
        }
        if is_buf {
            flags_u32 |= SAMPLE_FLAG_DIM_BUFFER;
        }

        let x4_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 0);
        let y4_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 16);
        let extra4_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 32);
        let out_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 64);

        let eval_i32x4_opt =
            |this: &mut Self, id: u32, what: &str| -> Result<Value, CompileError> {
                let v = this.eval_val(id)?.as_scalar()?;
                if this.fb.func.dfg.value_type(v) != types::I32X4 {
                    return Err(CompileError::Unsupported(format!(
                        "OpImageFetch/Read {what} must be <=32-bit integer"
                    )));
                }
                Ok(v)
            };
        let mut subpass_sample_v_opt: Option<Value> = None;
        let extra_v = if is_subpass && self.stage == CompileStage::Fragment {
            flags_u32 |= SAMPLE_FLAG_ARRAYED;
            if let Some(sid) = sample_id {
                flags_u32 |= SAMPLE_FLAG_HAS_SAMPLE;
                subpass_sample_v_opt = Some(eval_i32x4_opt(self, sid, "sample")?);
            }
            self.view_index_v
        } else if (is_3d || is_cube || (is_arrayed && !is_1d)) && z_coord.is_some() {
            if let Some(sid) = sample_id {
                flags_u32 |= SAMPLE_FLAG_HAS_SAMPLE;
                let s_v = eval_i32x4_opt(self, sid, "sample")?;
                self.fb.ins().store(MemFlagsData::new(), s_v, out_ptr, 0);
            } else if let Some(lid) = lod_id {
                flags_u32 |= SAMPLE_FLAG_EXPLICIT_LOD;
                let lod_v = eval_i32x4_opt(self, lid, "lod")?;
                self.fb.ins().store(MemFlagsData::new(), lod_v, out_ptr, 0);
            }
            z_coord.unwrap()
        } else if let Some(sid) = sample_id {
            flags_u32 |= SAMPLE_FLAG_HAS_SAMPLE;
            let s_v = eval_i32x4_opt(self, sid, "sample")?;
            if is_arrayed || is_3d || is_cube {
                self.fb.ins().store(MemFlagsData::new(), s_v, out_ptr, 0);
                self.splat_i32(0)
            } else {
                s_v
            }
        } else if let Some(lid) = lod_id {
            flags_u32 |= SAMPLE_FLAG_EXPLICIT_LOD;
            let lod_v = eval_i32x4_opt(self, lid, "lod")?;
            if is_arrayed || is_3d || is_cube {
                self.fb.ins().store(MemFlagsData::new(), lod_v, out_ptr, 0);
                self.splat_i32(0)
            } else {
                lod_v
            }
        } else {
            self.splat_i32(0)
        };

        let flags_v = self.fb.ins().iconst(types::I32, flags_u32 as i64);

        // Zero-FFI inline fast path for linear 2D `texelFetch` / `imageLoad` / `subpassLoad`
        // (1× and MSAA 2DMS) when `lod == 0` (checked BEFORE `tex_scratch_slot` stores).
        let lod_is_zero = match lod_id {
            None => true,
            Some(lid) => self.const_u32(lid) == Some(0),
        };
        let is_db_op = self.is_db_set(set);
        let is_frag_subpass = is_subpass && self.stage == CompileStage::Fragment;
        let can_inline_fetch = !is_db_op
            && dyn_binding.is_none()
            && (set as usize) < MAX_DESCRIPTOR_SETS
            && !is_1d
            && !is_3d
            && !is_cube
            && !is_arrayed
            && !is_buf
            && (!is_subpass || is_frag_subpass)
            && lod_is_zero
            && !crate::texture::kill_tex_enabled();
        if can_inline_fetch {
            let comp_tys = self.type_component_types(rt);
            if !comp_tys.is_empty()
                && (comp_tys[0] == types::F32X4 || comp_tys[0] == types::I32X4)
                && self.fb.func.dfg.value_type(x_v) == types::I32X4
                && self.fb.func.dfg.value_type(y_v) == types::I32X4
            {
                let spv_fmt = self.image_spirv_format(image_ty);
                let sample_v_opt = if is_frag_subpass {
                    subpass_sample_v_opt
                } else if sample_id.is_some() {
                    Some(extra_v)
                } else {
                    None
                };
                let comps = self.emit_inline_image_fetch_2d(
                    set,
                    binding,
                    spv_fmt,
                    is_frag_subpass,
                    x_v,
                    y_v,
                    extra_v,
                    sample_v_opt,
                    flags_v,
                    &comp_tys,
                );
                if matches!(spv_fmt, 2 | 7 | 9) {
                    self.exact_f16_ssa.insert(rid);
                }
                if comps.len() <= 1 {
                    self.define_ssa(rid, rt, SimdVal::Scalar(comps[0]));
                } else {
                    self.define_ssa(rid, rt, SimdVal::Vector(comps));
                }
                return Ok(());
            }
        }

        if let Some(s_v) = subpass_sample_v_opt {
            self.fb.ins().store(MemFlagsData::new(), s_v, out_ptr, 0);
        }
        self.fb.ins().store(MemFlagsData::new(), x_v, x4_ptr, 0);
        self.fb.ins().store(MemFlagsData::new(), y_v, y4_ptr, 0);
        self.fb
            .ins()
            .store(MemFlagsData::new(), extra_v, extra4_ptr, 0);

        if is_db_op {
            if dyn_binding.is_some() {
                let mask_v = self.fb.use_var(self.exec_mask_var);
                let (img_ptrs4_ptr, mask4_ptr) =
                    self.emit_db_img_ptrs4(set, binding, arr_elem, dyn_binding, Some(mask_v));
                self.fb.ins().call(
                    self.math.image_fetch_nu_db,
                    &[
                        img_ptrs4_ptr,
                        mask4_ptr,
                        x4_ptr,
                        y4_ptr,
                        extra4_ptr,
                        flags_v,
                        out_ptr,
                    ],
                );
            } else {
                let img_ptr = self.emit_any_img_ptr_static(set, binding, arr_elem);
                self.fb.ins().call(
                    self.math.image_fetch_db,
                    &[img_ptr, x4_ptr, y4_ptr, extra4_ptr, flags_v, out_ptr],
                );
            }
        } else if dyn_binding.is_some() {
            let img_sb4_v = self.emit_sb_i32x4(set, binding, dyn_binding);
            let mask_v = self.fb.use_var(self.exec_mask_var);
            let img_sb4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 192);
            let mask4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 224);
            self.fb
                .ins()
                .store(MemFlagsData::new(), img_sb4_v, img_sb4_ptr, 0);
            self.fb
                .ins()
                .store(MemFlagsData::new(), mask_v, mask4_ptr, 0);
            self.fb.ins().call(
                self.math.image_fetch_nu,
                &[
                    self.desc_table_ptr,
                    img_sb4_ptr,
                    mask4_ptr,
                    x4_ptr,
                    y4_ptr,
                    extra4_ptr,
                    flags_v,
                    out_ptr,
                ],
            );
        } else {
            let img_sb_v = self.emit_sb_i32(set, binding, None);
            self.fb.ins().call(
                self.math.image_fetch,
                &[
                    self.desc_table_ptr,
                    img_sb_v,
                    x4_ptr,
                    y4_ptr,
                    extra4_ptr,
                    flags_v,
                    out_ptr,
                ],
            );
        }

        let comp_tys = self.type_component_types(rt);
        if comp_tys.is_empty()
            || comp_tys.len() > 4
            || !comp_tys
                .iter()
                .all(|&t| t == types::F32X4 || t == types::I32X4)
        {
            return Err(CompileError::Unsupported(
                "OpImageFetch/OpImageRead result type must be 1..=4 lanes of 32-bit float/int"
                    .into(),
            ));
        }
        if comp_tys.len() == 1 {
            let r = self
                .fb
                .ins()
                .load(comp_tys[0], MemFlagsData::new(), out_ptr, 0);
            self.define_ssa(rid, rt, SimdVal::Scalar(r));
        } else {
            let mut comps = Vec::with_capacity(comp_tys.len());
            for (c, vty) in comp_tys.into_iter().enumerate() {
                let v = self
                    .fb
                    .ins()
                    .load(vty, MemFlagsData::new(), out_ptr, (c * 16) as i32);
                comps.push(v);
            }
            self.define_ssa(rid, rt, SimdVal::Vector(comps));
        }
        Ok(())
    }

    pub(super) fn emit_image_write(&mut self, inst: &SpirvInst) -> Result<(), CompileError> {
        let ops = &inst.operands;
        let (set, binding, arr_elem, dyn_binding, image_ty) = match self.resolve_resource(ops[0])? {
            ResourceVal::Image {
                set,
                binding,
                arr_elem,
                dyn_binding,
                image_ty,
            } => (set, binding, arr_elem, dyn_binding, image_ty),
            ResourceVal::SampledImage {
                img_set,
                img_binding,
                img_arr_elem,
                img_dyn_binding,
                image_ty,
                ..
            } => (
                img_set,
                img_binding,
                img_arr_elem,
                img_dyn_binding,
                image_ty,
            ),
            _ => {
                return Err(CompileError::Unsupported(
                    "OpImageWrite operand is not an image".into(),
                ))
            }
        };
        let dim = self.image_dim(image_ty);
        let is_arrayed = self.is_image_arrayed(image_ty);
        let is_3d = dim == 2;
        let is_cube = dim == 3;
        let coord = self.eval_val(ops[1])?.as_components();
        if coord.is_empty()
            || !coord
                .iter()
                .all(|&v| self.fb.func.dfg.value_type(v) == types::I32X4)
        {
            return Err(CompileError::Unsupported(
                "OpImageWrite coordinate must be <=32-bit integer".into(),
            ));
        }
        let x_v = coord[0];
        let y_v = coord.get(1).copied().unwrap_or_else(|| self.splat_i32(0));
        let texel = self.eval_val(ops[2])?.as_components();
        if !texel.iter().all(|&v| {
            let ty = self.fb.func.dfg.value_type(v);
            ty == types::F32X4 || ty == types::I32X4
        }) {
            return Err(CompileError::Unsupported(
                "OpImageWrite texel must be <=32-bit float/int".into(),
            ));
        }

        let exec = self.fb.use_var(self.exec_mask_var);
        let eff_mask = if let Some(flv) = self.fs_live_mask_var {
            let live = self.fb.use_var(flv);
            self.fb.ins().band(exec, live)
        } else {
            exec
        };

        let mut sample_id: Option<u32> = None;
        if ops.len() > 3 {
            let mask = ops[3];
            let mut cursor = 4;
            if (mask & 0x0001) != 0 && cursor < ops.len() {
                cursor += 1;
            }
            if (mask & 0x0002) != 0 && cursor < ops.len() {
                cursor += 1;
            }
            if (mask & 0x0004) != 0 && cursor + 1 < ops.len() {
                cursor += 2;
            }
            if (mask & 0x0008) != 0 && cursor < ops.len() {
                cursor += 1;
            }
            if (mask & 0x0010) != 0 && cursor < ops.len() {
                cursor += 1;
            }
            if (mask & 0x0020) != 0 && cursor < ops.len() {
                cursor += 1;
            }
            if (mask & 0x0040) != 0 && cursor < ops.len() {
                sample_id = Some(ops[cursor]);
                cursor += 1;
            }
            let _ = cursor;
        }

        let zero_f = self.splat_f32(0.0);

        // Zero-FFI inline fast path for linear 2D `imageStore` (`R8`, `RG16F`, `RGBA8`/`BGRA8`, `A2B10G10R10`).
        // Checked BEFORE `tex_scratch_slot` stores so the fast path emits zero stack writes!
        let is_db_op = self.is_db_set(set);
        let can_inline_write = !is_db_op
            && dyn_binding.is_none()
            && (set as usize) < MAX_DESCRIPTOR_SETS
            && !is_3d
            && !is_cube
            && !is_arrayed
            && sample_id.is_none()
            && !texel.is_empty()
            && texel
                .iter()
                .all(|&v| self.fb.func.dfg.value_type(v) == types::F32X4)
            && self.fb.func.dfg.value_type(x_v) == types::I32X4
            && self.fb.func.dfg.value_type(y_v) == types::I32X4;
        if can_inline_write {
            let spv_fmt = self.image_spirv_format(image_ty);
            let r_v = texel[0];
            let g_v = texel.get(1).copied().unwrap_or(zero_f);
            let b_v = texel.get(2).copied().unwrap_or(zero_f);
            let a_v = texel.get(3).copied().unwrap_or(zero_f);
            self.emit_inline_image_write_2d(
                set,
                binding,
                spv_fmt,
                x_v,
                y_v,
                eff_mask,
                [r_v, g_v, b_v, a_v],
            );
            return Ok(());
        }

        let x4_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 0);
        let y4_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 16);
        let mask4_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 48);
        let rgba4_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 64);

        self.fb.ins().store(MemFlagsData::new(), x_v, x4_ptr, 0);
        self.fb.ins().store(MemFlagsData::new(), y_v, y4_ptr, 0);
        self.fb
            .ins()
            .store(MemFlagsData::new(), eff_mask, mask4_ptr, 0);

        for c in 0..4usize {
            let cv = texel.get(c).copied().unwrap_or(zero_f);
            self.fb
                .ins()
                .store(MemFlagsData::new(), cv, rgba4_ptr, (c * 16) as i32);
        }

        let layer_ptr = if (is_arrayed || is_3d || is_cube) && coord.len() >= 3 {
            let lp = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 32);
            self.fb.ins().store(MemFlagsData::new(), coord[2], lp, 0);
            lp
        } else {
            self.fb.ins().iconst(self.ptr_ty, 0)
        };

        let sample_ptr = if let Some(sid) = sample_id {
            let s_v = self.eval_val(sid)?.as_scalar()?;
            if self.fb.func.dfg.value_type(s_v) != types::I32X4 {
                return Err(CompileError::Unsupported(
                    "OpImageWrite sample operand must be <=32-bit integer".into(),
                ));
            }
            let sp = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 128);
            self.fb.ins().store(MemFlagsData::new(), s_v, sp, 0);
            sp
        } else {
            self.fb.ins().iconst(self.ptr_ty, 0)
        };

        if is_db_op {
            if dyn_binding.is_some() {
                let (img_ptrs4_ptr, _) =
                    self.emit_db_img_ptrs4(set, binding, arr_elem, dyn_binding, None);
                self.fb.ins().call(
                    self.math.image_write_nu_db,
                    &[
                        img_ptrs4_ptr,
                        x4_ptr,
                        y4_ptr,
                        mask4_ptr,
                        rgba4_ptr,
                        layer_ptr,
                        sample_ptr,
                    ],
                );
            } else {
                let img_ptr = self.emit_any_img_ptr_static(set, binding, arr_elem);
                self.fb.ins().call(
                    self.math.image_write_db,
                    &[
                        img_ptr, x4_ptr, y4_ptr, mask4_ptr, rgba4_ptr, layer_ptr, sample_ptr,
                    ],
                );
            }
        } else if dyn_binding.is_some() {
            let img_sb4_v = self.emit_sb_i32x4(set, binding, dyn_binding);
            let img_sb4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 192);
            self.fb
                .ins()
                .store(MemFlagsData::new(), img_sb4_v, img_sb4_ptr, 0);
            self.fb.ins().call(
                self.math.image_write_nu,
                &[
                    self.desc_table_ptr,
                    img_sb4_ptr,
                    x4_ptr,
                    y4_ptr,
                    mask4_ptr,
                    rgba4_ptr,
                    layer_ptr,
                    sample_ptr,
                ],
            );
        } else {
            let img_sb_v = self.emit_sb_i32(set, binding, None);
            self.fb.ins().call(
                self.math.image_write,
                &[
                    self.desc_table_ptr,
                    img_sb_v,
                    x4_ptr,
                    y4_ptr,
                    mask4_ptr,
                    rgba4_ptr,
                    layer_ptr,
                    sample_ptr,
                ],
            );
        }
        Ok(())
    }

    /// Resolve `*const DescriptorImageBinding` for a static `(set, binding)`, honoring
    /// 2-level paged `DescriptorTable::set_ext[set].images_dir` for extended/bindless sets.
    /// All loads are `readonly + can_move` so Cranelift LICM hoists them out of wave loops.
    pub(super) fn emit_static_img_ptr(&mut self, set: u32, binding: u32) -> (Value, Value) {
        let ro = MemFlagsData::trusted().with_readonly().with_can_move();
        let iset = (set as usize).min(MAX_DESCRIPTOR_SETS - 1);
        let ibind = binding as usize;
        let page_idx = ibind >> DESC_PAGE_SHIFT;
        let slot_in_page = ibind & DESC_PAGE_MASK;
        let ext_base =
            offset_of!(DescriptorTable, set_ext) + iset * core::mem::size_of::<DescriptorSetExt>();
        let ext_dir = self.fb.ins().load(
            self.ptr_ty,
            ro,
            self.desc_table_ptr,
            (ext_base + offset_of!(DescriptorSetExt, images_dir)) as i32,
        );
        let is_inline = self.fb.ins().icmp_imm_u(IntCC::Equal, ext_dir, 0);
        let has_ext = self.fb.ins().icmp_imm_u(IntCC::NotEqual, ext_dir, 0);
        let ext_len = self.fb.ins().load(
            types::I32,
            ro,
            self.desc_table_ptr,
            (ext_base + offset_of!(DescriptorSetExt, images_len)) as i32,
        );
        let ext_in_bounds =
            self.fb
                .ins()
                .icmp_imm_u(IntCC::UnsignedGreaterThan, ext_len, ibind as i64);
        let ext_ok = self.fb.ins().band(has_ext, ext_in_bounds);
        let valid = if ibind < MAX_BINDINGS_PER_SET {
            self.fb.ins().bor(is_inline, ext_ok)
        } else {
            ext_ok
        };
        let empty_dir = self
            .fb
            .ins()
            .iconst(self.ptr_ty, empty_img_dir_ptr() as usize as i64);
        let safe_dir = self.fb.ins().select(ext_ok, ext_dir, empty_dir);
        let page_off_const = self.fb.ins().iconst(
            self.ptr_ty,
            (page_idx * core::mem::size_of::<*const DescriptorImageBinding>()) as i64,
        );
        let zero_ptr = self.fb.ins().iconst(self.ptr_ty, 0);
        let safe_page_off = self.fb.ins().select(ext_ok, page_off_const, zero_ptr);
        let dir_entry = self.fb.ins().iadd(safe_dir, safe_page_off);
        let page_ptr = self.fb.ins().load(self.ptr_ty, ro, dir_entry, 0);
        let ext_elem = self.fb.ins().iadd_imm_u(
            page_ptr,
            (slot_in_page * core::mem::size_of::<DescriptorImageBinding>()) as i64,
        );
        let fallback_ptr = if ibind < MAX_BINDINGS_PER_SET {
            let inline_off = (offset_of!(DescriptorTable, images)
                + (iset * MAX_BINDINGS_PER_SET + ibind)
                    * core::mem::size_of::<DescriptorImageBinding>())
                as i64;
            self.fb.ins().iadd_imm_u(self.desc_table_ptr, inline_off)
        } else {
            self.fb
                .ins()
                .iconst(self.ptr_ty, EMPTY_IMG_PAGE.as_ptr() as usize as i64)
        };
        let img_ptr = self.fb.ins().select(ext_ok, ext_elem, fallback_ptr);
        // An allocated table slot can hold a null descriptor. Its size, levels
        // and sample count are all zero, regardless of the ABI defaults.
        let data = self.fb.ins().load(
            self.ptr_ty,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, ptr) as i32,
        );
        let bound = self.fb.ins().icmp_imm_u(IntCC::NotEqual, data, 0);
        (img_ptr, self.fb.ins().band(valid, bound))
    }

    /// Resolve `*const DescriptorSamplerBinding` for a static `(set, binding)`, honoring
    /// 2-level paged `DescriptorTable::set_ext[set].samplers_dir` for extended/bindless sets.
    pub(super) fn emit_static_samp_ptr(&mut self, set: u32, binding: u32) -> (Value, Value) {
        let ro = MemFlagsData::trusted().with_readonly().with_can_move();
        let sset = (set as usize).min(MAX_DESCRIPTOR_SETS - 1);
        let sbind = binding as usize;
        let page_idx = sbind >> DESC_PAGE_SHIFT;
        let slot_in_page = sbind & DESC_PAGE_MASK;
        let ext_base =
            offset_of!(DescriptorTable, set_ext) + sset * core::mem::size_of::<DescriptorSetExt>();
        let ext_dir = self.fb.ins().load(
            self.ptr_ty,
            ro,
            self.desc_table_ptr,
            (ext_base + offset_of!(DescriptorSetExt, samplers_dir)) as i32,
        );
        let is_inline = self.fb.ins().icmp_imm_u(IntCC::Equal, ext_dir, 0);
        let has_ext = self.fb.ins().icmp_imm_u(IntCC::NotEqual, ext_dir, 0);
        let ext_len = self.fb.ins().load(
            types::I32,
            ro,
            self.desc_table_ptr,
            (ext_base + offset_of!(DescriptorSetExt, samplers_len)) as i32,
        );
        let ext_in_bounds =
            self.fb
                .ins()
                .icmp_imm_u(IntCC::UnsignedGreaterThan, ext_len, sbind as i64);
        let ext_ok = self.fb.ins().band(has_ext, ext_in_bounds);
        let valid = if sbind < MAX_BINDINGS_PER_SET {
            self.fb.ins().bor(is_inline, ext_ok)
        } else {
            ext_ok
        };
        let empty_dir = self
            .fb
            .ins()
            .iconst(self.ptr_ty, empty_samp_dir_ptr() as usize as i64);
        let safe_dir = self.fb.ins().select(ext_ok, ext_dir, empty_dir);
        let page_off_const = self.fb.ins().iconst(
            self.ptr_ty,
            (page_idx * core::mem::size_of::<*const DescriptorSamplerBinding>()) as i64,
        );
        let zero_ptr = self.fb.ins().iconst(self.ptr_ty, 0);
        let safe_page_off = self.fb.ins().select(ext_ok, page_off_const, zero_ptr);
        let dir_entry = self.fb.ins().iadd(safe_dir, safe_page_off);
        let page_ptr = self.fb.ins().load(self.ptr_ty, ro, dir_entry, 0);
        let ext_elem = self.fb.ins().iadd_imm_u(
            page_ptr,
            (slot_in_page * core::mem::size_of::<DescriptorSamplerBinding>()) as i64,
        );
        let fallback_ptr = if sbind < MAX_BINDINGS_PER_SET {
            let inline_off = (offset_of!(DescriptorTable, samplers)
                + (sset * MAX_BINDINGS_PER_SET + sbind)
                    * core::mem::size_of::<DescriptorSamplerBinding>())
                as i64;
            self.fb.ins().iadd_imm_u(self.desc_table_ptr, inline_off)
        } else {
            self.fb
                .ins()
                .iconst(self.ptr_ty, EMPTY_SAMP_PAGE.as_ptr() as usize as i64)
        };
        let samp_ptr = self.fb.ins().select(ext_ok, ext_elem, fallback_ptr);
        (samp_ptr, valid)
    }

    /// Resolve `*const DescriptorImageBinding` for a dynamic binding index on a traditional /
    /// push-descriptor set (used when paired with a descriptor-buffer sampler in a hybrid pipeline).
    fn emit_trad_dyn_img_ptr(&mut self, set: u32, b_idx_i32: Value) -> Value {
        let empty = self
            .fb
            .ins()
            .iconst(self.ptr_ty, EMPTY_IMG_PAGE.as_ptr() as usize as i64);
        if (set as usize) >= MAX_DESCRIPTOR_SETS {
            return empty;
        }
        let ro = MemFlagsData::trusted().with_readonly().with_can_move();
        let set_clamped = set as usize;
        let ext_base_off = (offset_of!(DescriptorTable, set_ext)
            + set_clamped * core::mem::size_of::<DescriptorSetExt>())
            as i32;
        let ext_dir = self.fb.ins().load(
            self.ptr_ty,
            ro,
            self.desc_table_ptr,
            ext_base_off + offset_of!(DescriptorSetExt, images_dir) as i32,
        );
        let ext_len = self.fb.ins().load(
            types::I32,
            ro,
            self.desc_table_ptr,
            ext_base_off + offset_of!(DescriptorSetExt, images_len) as i32,
        );
        let ext_dir_nz = self.fb.ins().icmp_imm_u(IntCC::NotEqual, ext_dir, 0);
        let ext_len_nz = self.fb.ins().icmp_imm_u(IntCC::NotEqual, ext_len, 0);
        let has_ext = self.fb.ins().band(ext_dir_nz, ext_len_nz);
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
            .iconst(self.ptr_ty, empty_img_dir_ptr() as usize as i64);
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
        let ext_page_ptr = self.fb.ins().load(self.ptr_ty, ro, dir_entry, 0);
        let inline_off = (offset_of!(DescriptorTable, images)
            + set_clamped * MAX_BINDINGS_PER_SET * core::mem::size_of::<DescriptorImageBinding>())
            as i64;
        let inline_base = self.fb.ins().iadd_imm_u(self.desc_table_ptr, inline_off);
        let page_base = self.fb.ins().select(has_ext, ext_page_ptr, inline_base);
        let slot_ptr_idx = if self.ptr_ty == types::I64 {
            self.fb.ins().uextend(types::I64, slot_in_page)
        } else {
            slot_in_page
        };
        const _: () = assert!(core::mem::size_of::<DescriptorImageBinding>() == 128);
        let elem_off = self.fb.ins().ishl_imm_u(slot_ptr_idx, 7);
        let elem_ptr = self.fb.ins().iadd(page_base, elem_off);
        self.fb.ins().select(in_bounds, elem_ptr, empty)
    }

    /// Resolve `*const DescriptorSamplerBinding` for a dynamic binding index on a traditional /
    /// push-descriptor set.
    fn emit_trad_dyn_samp_ptr(&mut self, set: u32, b_idx_i32: Value) -> Value {
        let empty = self
            .fb
            .ins()
            .iconst(self.ptr_ty, EMPTY_SAMP_PAGE.as_ptr() as usize as i64);
        if (set as usize) >= MAX_DESCRIPTOR_SETS {
            return empty;
        }
        let ro = MemFlagsData::trusted().with_readonly().with_can_move();
        let set_clamped = set as usize;
        let ext_base_off = (offset_of!(DescriptorTable, set_ext)
            + set_clamped * core::mem::size_of::<DescriptorSetExt>())
            as i32;
        let ext_dir = self.fb.ins().load(
            self.ptr_ty,
            ro,
            self.desc_table_ptr,
            ext_base_off + offset_of!(DescriptorSetExt, samplers_dir) as i32,
        );
        let ext_len = self.fb.ins().load(
            types::I32,
            ro,
            self.desc_table_ptr,
            ext_base_off + offset_of!(DescriptorSetExt, samplers_len) as i32,
        );
        let ext_dir_nz = self.fb.ins().icmp_imm_u(IntCC::NotEqual, ext_dir, 0);
        let ext_len_nz = self.fb.ins().icmp_imm_u(IntCC::NotEqual, ext_len, 0);
        let has_ext = self.fb.ins().band(ext_dir_nz, ext_len_nz);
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
            .iconst(self.ptr_ty, empty_samp_dir_ptr() as usize as i64);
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
        let ext_page_ptr = self.fb.ins().load(self.ptr_ty, ro, dir_entry, 0);
        let inline_off = (offset_of!(DescriptorTable, samplers)
            + set_clamped * MAX_BINDINGS_PER_SET * core::mem::size_of::<DescriptorSamplerBinding>())
            as i64;
        let inline_base = self.fb.ins().iadd_imm_u(self.desc_table_ptr, inline_off);
        let page_base = self.fb.ins().select(has_ext, ext_page_ptr, inline_base);
        let slot_ptr_idx = if self.ptr_ty == types::I64 {
            self.fb.ins().uextend(types::I64, slot_in_page)
        } else {
            slot_in_page
        };
        const _: () = assert!(core::mem::size_of::<DescriptorSamplerBinding>() == 64);
        let elem_off = self.fb.ins().ishl_imm_u(slot_ptr_idx, 6);
        let elem_ptr = self.fb.ins().iadd(page_base, elem_off);
        self.fb.ins().select(in_bounds, elem_ptr, empty)
    }

    /// Resolve `*const DescriptorImageBinding` from a `VK_EXT_descriptor_buffer` set for
    /// `(set, vk_binding, elem_idx_i32)` with branchless fallback to `EMPTY_IMG_PAGE`.
    fn emit_db_img_ptr_scalar(&mut self, set: u32, vk_binding: u32, elem_idx_i32: Value) -> Value {
        let empty = self
            .fb
            .ins()
            .iconst(self.ptr_ty, EMPTY_IMG_PAGE.as_ptr() as usize as i64);
        let Some((_, b)) = self.db_binding_for(set, vk_binding) else {
            return empty;
        };
        let (elem_addr, ok) =
            self.emit_db_elem_addr(set, b, elem_idx_i32, DB_DESC_SIZE_IMAGE as u64);
        self.fb.ins().select(ok, elem_addr, empty)
    }

    /// Resolve `*const DescriptorSamplerBinding` from a `VK_EXT_descriptor_buffer` set for
    /// `(set, vk_binding, elem_idx_i32)`, honoring embedded / layout immutable samplers and
    /// combined-image-sampler `+128` byte offsets, with branchless fallback to `EMPTY_SAMP_PAGE`.
    fn emit_db_samp_ptr_scalar(
        &mut self,
        set: u32,
        vk_binding: u32,
        elem_idx_i32: Value,
        samp_is_combined: bool,
    ) -> Value {
        let empty = self
            .fb
            .ins()
            .iconst(self.ptr_ty, EMPTY_SAMP_PAGE.as_ptr() as usize as i64);
        let Some((_, b)) = self.db_binding_for(set, vk_binding) else {
            return empty;
        };
        if b.has_imm_samplers {
            let ro = MemFlagsData::trusted().with_readonly().with_can_move();
            let set_idx = (set as usize).min(MAX_DESCRIPTOR_SETS - 1);
            let emb_ptr_off = (offset_of!(DescriptorTable, db_embedded_samplers)
                + set_idx * core::mem::size_of::<*const DescriptorSamplerBinding>())
                as i32;
            let emb_len_off = (offset_of!(DescriptorTable, db_embedded_sampler_lens)
                + set_idx * core::mem::size_of::<u32>()) as i32;
            let emb_ptr = self
                .fb
                .ins()
                .load(self.ptr_ty, ro, self.desc_table_ptr, emb_ptr_off);
            let emb_len = self
                .fb
                .ins()
                .load(types::I32, ro, self.desc_table_ptr, emb_len_off);
            let ptr_nz = self.fb.ins().icmp_imm_u(IntCC::NotEqual, emb_ptr, 0);
            let cnt_ok =
                self.fb
                    .ins()
                    .icmp_imm_u(IntCC::UnsignedLessThan, elem_idx_i32, b.count as i64);
            let base_c = self.fb.ins().iconst(types::I32, b.imm_sampler_base as i64);
            let idx = self.fb.ins().iadd(base_c, elem_idx_i32);
            let no_ovf = self
                .fb
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, idx, base_c);
            let len_ok = self.fb.ins().icmp(IntCC::UnsignedLessThan, idx, emb_len);
            let ok0 = self.fb.ins().band(ptr_nz, cnt_ok);
            let ok1 = self.fb.ins().band(no_ovf, len_ok);
            let ok = self.fb.ins().band(ok0, ok1);
            let zero_i = self.fb.ins().iconst(types::I32, 0);
            let safe_idx = self.fb.ins().select(ok, idx, zero_i);
            let idx_ptr = if self.ptr_ty == types::I64 {
                self.fb.ins().uextend(types::I64, safe_idx)
            } else {
                safe_idx
            };
            const _: () = assert!(core::mem::size_of::<DescriptorSamplerBinding>() == 64);
            let off = self.fb.ins().ishl_imm_u(idx_ptr, 6);
            let addr = self.fb.ins().iadd(emb_ptr, off);
            return self.fb.ins().select(ok, addr, empty);
        }
        let (addr, ok) = if samp_is_combined || b.is_combined {
            let (elem_addr, ok) =
                self.emit_db_elem_addr(set, b, elem_idx_i32, DB_DESC_SIZE_COMBINED as u64);
            let samp_addr = self
                .fb
                .ins()
                .iadd_imm_u(elem_addr, DB_DESC_SIZE_IMAGE as i64);
            (samp_addr, ok)
        } else {
            self.emit_db_elem_addr(set, b, elem_idx_i32, DB_DESC_SIZE_SAMPLER as u64)
        };
        self.fb.ins().select(ok, addr, empty)
    }

    pub(super) fn emit_any_img_ptr_static(
        &mut self,
        set: u32,
        binding: u32,
        arr_elem: u32,
    ) -> Value {
        if self.is_db_set(set) {
            let idx_c = self.fb.ins().iconst(types::I32, arr_elem as i64);
            self.emit_db_img_ptr_scalar(set, binding, idx_c)
        } else {
            self.emit_static_img_ptr(set, binding).0
        }
    }

    pub(super) fn emit_any_samp_ptr_static(
        &mut self,
        set: u32,
        binding: u32,
        arr_elem: u32,
        samp_is_combined: bool,
    ) -> Value {
        if self.is_db_set(set) {
            let idx_c = self.fb.ins().iconst(types::I32, arr_elem as i64);
            self.emit_db_samp_ptr_scalar(set, binding, idx_c, samp_is_combined)
        } else {
            self.emit_static_samp_ptr(set, binding).0
        }
    }

    fn emit_any_img_ptr_lane(
        &mut self,
        set: u32,
        binding: u32,
        arr_elem: u32,
        dyn_binding: Option<Variable>,
        lane: u8,
    ) -> Value {
        if let Some(dv) = dyn_binding {
            let b_v = self.fb.use_var(dv);
            let idx_s = self.fb.ins().extractlane(b_v, lane);
            if self.is_db_set(set) {
                self.emit_db_img_ptr_scalar(set, binding, idx_s)
            } else {
                self.emit_trad_dyn_img_ptr(set, idx_s)
            }
        } else {
            self.emit_any_img_ptr_static(set, binding, arr_elem)
        }
    }

    fn emit_any_samp_ptr_lane(
        &mut self,
        set: u32,
        binding: u32,
        arr_elem: u32,
        dyn_binding: Option<Variable>,
        lane: u8,
        samp_is_combined: bool,
    ) -> Value {
        if let Some(dv) = dyn_binding {
            let b_v = self.fb.use_var(dv);
            let idx_s = self.fb.ins().extractlane(b_v, lane);
            if self.is_db_set(set) {
                self.emit_db_samp_ptr_scalar(set, binding, idx_s, samp_is_combined)
            } else {
                self.emit_trad_dyn_samp_ptr(set, idx_s)
            }
        } else {
            self.emit_any_samp_ptr_static(set, binding, arr_elem, samp_is_combined)
        }
    }

    /// Populate `[img_ptr; 4]` at `tex_scratch_slot + 320` (and optional `mask4` at `+384`).
    fn emit_db_img_ptrs4(
        &mut self,
        set: u32,
        binding: u32,
        arr_elem: u32,
        dyn_binding: Option<Variable>,
        mask_v: Option<Value>,
    ) -> (Value, Value) {
        let img_ptrs4_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 320);
        let ptr_sz = self.ptr_ty.bytes() as i32;
        for lane in 0..4u8 {
            let p = self.emit_any_img_ptr_lane(set, binding, arr_elem, dyn_binding, lane);
            self.fb.ins().store(
                MemFlagsData::new(),
                p,
                img_ptrs4_ptr,
                (lane as i32) * ptr_sz,
            );
        }
        let mask4_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 384);
        if let Some(mv) = mask_v {
            self.fb.ins().store(MemFlagsData::new(), mv, mask4_ptr, 0);
        }
        (img_ptrs4_ptr, mask4_ptr)
    }

    /// Populate `[img_ptr; 4]` at `tex_scratch_slot + 320`, `[samp_ptr; 4]` at `+352`, and
    /// `mask4` at `+384`.
    #[allow(clippy::too_many_arguments)]
    fn emit_db_img_samp_ptrs4(
        &mut self,
        img_set: u32,
        img_binding: u32,
        img_arr_elem: u32,
        img_dyn_binding: Option<Variable>,
        samp_set: u32,
        samp_binding: u32,
        samp_arr_elem: u32,
        samp_dyn_binding: Option<Variable>,
        samp_is_combined: bool,
        mask_v: Value,
    ) -> (Value, Value, Value) {
        let (img_ptrs4_ptr, mask4_ptr) = self.emit_db_img_ptrs4(
            img_set,
            img_binding,
            img_arr_elem,
            img_dyn_binding,
            Some(mask_v),
        );
        let samp_ptrs4_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 352);
        let ptr_sz = self.ptr_ty.bytes() as i32;
        for lane in 0..4u8 {
            let p = self.emit_any_samp_ptr_lane(
                samp_set,
                samp_binding,
                samp_arr_elem,
                samp_dyn_binding,
                lane,
                samp_is_combined,
            );
            self.fb.ins().store(
                MemFlagsData::new(),
                p,
                samp_ptrs4_ptr,
                (lane as i32) * ptr_sz,
            );
        }
        (img_ptrs4_ptr, samp_ptrs4_ptr, mask4_ptr)
    }

    #[inline]
    pub(super) fn emit_mip_dim_i32(&mut self, base: Value, abs_mip: Value) -> Value {
        let c31 = self.fb.ins().iconst(types::I32, 31);
        let c1 = self.fb.ins().iconst(types::I32, 1);
        let sh = self.fb.ins().umin(abs_mip, c31);
        let shifted = self.fb.ins().ushr(base, sh);
        self.fb.ins().umax(shifted, c1)
    }

    /// Emit LICM-hoistable `readonly + can_move` header checks & base plane pointer/stride
    /// for a static `(set, binding)` linear 2D `DescriptorImageBinding` at `base_mip`.
    pub(super) fn emit_img_linear_2d_header(
        &mut self,
        set: u32,
        binding: u32,
        need_identity_swizzle: bool,
        allow_msaa: bool,
        allow_2d_array: bool,
    ) -> InlineImg2DHeader {
        let ro = MemFlagsData::trusted().with_readonly().with_can_move();
        let (img_ptr, valid) = self.emit_static_img_ptr(set, binding);
        let ptr = self.fb.ins().load(
            self.ptr_ty,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, ptr) as i32,
        );
        let size_u64 = self.fb.ins().load(
            types::I64,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, size) as i32,
        );
        let width = self.fb.ins().load(
            types::I32,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, width) as i32,
        );
        let height = self.fb.ins().load(
            types::I32,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, height) as i32,
        );
        let format_i32 = self.fb.ins().load(
            types::I32,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, format) as i32,
        );
        let bpp_i32 = self.fb.ins().uload8(
            types::I32,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, bpp) as i32,
        );
        let base_mip_raw = self.fb.ins().uload8(
            types::I32,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, base_mip) as i32,
        );
        let base_layer = self.fb.ins().uload16(
            types::I32,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, base_layer) as i32,
        );
        let view_type = self.fb.ins().uload8(
            types::I32,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, view_type) as i32,
        );
        let aspect_mask_i32 = self.fb.ins().uload8(
            types::I32,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, aspect_mask) as i32,
        );
        let layer_stride = self.fb.ins().load(
            types::I64,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, layer_stride) as i32,
        );
        let samples_raw = self.fb.ins().uload8(
            types::I32,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, samples) as i32,
        );
        let one_i32 = self.fb.ins().iconst(types::I32, 1);
        let samples_i32 = self.fb.ins().umax(samples_raw, one_i32);
        let raw_aux_q0 = self.fb.ins().load(
            types::I64,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, aux) as i32,
        );
        let is_msaa = self
            .fb
            .ins()
            .icmp_imm_u(IntCC::UnsignedGreaterThan, samples_raw, 1);
        let zero_u64 = self.fb.ins().iconst(types::I64, 0);
        let sample_stride_u64 = self.fb.ins().select(is_msaa, raw_aux_q0, zero_u64);
        let layout_kind = self.fb.ins().load(
            types::I8,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, layout_kind) as i32,
        );
        let chroma_flags = self.fb.ins().load(
            types::I8,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, chroma_flags) as i32,
        );
        let pixel_stride_i32 = self.fb.ins().uload8(
            types::I32,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, plane0_pixel_stride) as i32,
        );

        // ImageState::to_descriptor_binding folds base_mip into ptr/width/height/mip0_stride;
        // bail to the general runtime if a non-zero base_mip descriptor is ever encountered.
        let base_mip_ok = self.fb.ins().icmp_imm_u(IntCC::Equal, base_mip_raw, 0);
        let mw_i32 = width;
        let mh_i32 = height;
        let stride_u32 = self.fb.ins().load(
            types::I32,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, mip0_stride) as i32,
        );
        let stride_u64 = self.fb.ins().uextend(types::I64, stride_u32);

        let bl_u64 = self.fb.ins().uextend(types::I64, base_layer);
        let layer_off = self.fb.ins().imul(bl_u64, layer_stride);
        let layer_hi = self.fb.ins().umulhi(bl_u64, layer_stride);
        let mut no_ovf = self.fb.ins().icmp_imm_u(IntCC::Equal, layer_hi, 0);
        no_ovf = self.fb.ins().band(no_ovf, base_mip_ok);
        let base_off = layer_off;
        let base_ptr = self.fb.ins().iadd(ptr, base_off);

        // Plane capacity check: base_off + (samples - 1) * sample_stride + (mh - 1) * stride + mw * bpp <= size.
        let mh_m1 = self.fb.ins().iadd_imm_u(mh_i32, -1);
        let mh_m1_u64 = self.fb.ins().uextend(types::I64, mh_m1);
        let rows_span = self.fb.ins().imul(mh_m1_u64, stride_u64);
        let rows_hi = self.fb.ins().umulhi(mh_m1_u64, stride_u64);
        let rows_no_ovf = self.fb.ins().icmp_imm_u(IntCC::Equal, rows_hi, 0);
        no_ovf = self.fb.ins().band(no_ovf, rows_no_ovf);
        let mw_u64 = self.fb.ins().uextend(types::I64, mw_i32);
        let bpp_u64 = self.fb.ins().uextend(types::I64, bpp_i32);
        let last_row = self.fb.ins().imul(mw_u64, bpp_u64);
        let last_row_hi = self.fb.ins().umulhi(mw_u64, bpp_u64);
        let last_row_no_ovf = self.fb.ins().icmp_imm_u(IntCC::Equal, last_row_hi, 0);
        no_ovf = self.fb.ins().band(no_ovf, last_row_no_ovf);
        let pe1 = self.fb.ins().iadd(base_off, rows_span);
        let pe1_no_ovf = self
            .fb
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, pe1, base_off);
        no_ovf = self.fb.ins().band(no_ovf, pe1_no_ovf);
        let mut plane_end = self.fb.ins().iadd(pe1, last_row);
        let pe2_no_ovf = self
            .fb
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, plane_end, pe1);
        no_ovf = self.fb.ins().band(no_ovf, pe2_no_ovf);
        if allow_msaa {
            let sm1 = self.fb.ins().iadd_imm_u(samples_i32, -1);
            let sm1_u64 = self.fb.ins().uextend(types::I64, sm1);
            let s_span = self.fb.ins().imul(sm1_u64, sample_stride_u64);
            let s_hi = self.fb.ins().umulhi(sm1_u64, sample_stride_u64);
            let s_no_ovf = self.fb.ins().icmp_imm_u(IntCC::Equal, s_hi, 0);
            no_ovf = self.fb.ins().band(no_ovf, s_no_ovf);
            let prev_end = plane_end;
            plane_end = self.fb.ins().iadd(prev_end, s_span);
            let pe3_no_ovf =
                self.fb
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, plane_end, prev_end);
            no_ovf = self.fb.ins().band(no_ovf, pe3_no_ovf);
        }

        let ptr_ok = self.fb.ins().icmp_imm_u(IntCC::NotEqual, ptr, 0);
        let layout_ok = self.fb.ins().icmp_imm_u(IntCC::Equal, layout_kind, 0);
        let pixel_stride_ok =
            self.fb
                .ins()
                .icmp(IntCC::UnsignedLessThanOrEqual, pixel_stride_i32, bpp_i32);
        let uncached_bit = self.fb.ins().band_imm_u(chroma_flags, 0x80u8 as i64);
        let cached_ok = self.fb.ins().icmp_imm_u(IntCC::Equal, uncached_bit, 0);
        let vt_2d = self.fb.ins().icmp_imm_u(IntCC::Equal, view_type, 1); // VK_IMAGE_VIEW_TYPE_2D
        let vt_ok = if allow_2d_array {
            let vt_2da = self.fb.ins().icmp_imm_u(IntCC::Equal, view_type, 5); // VK_IMAGE_VIEW_TYPE_2D_ARRAY
            self.fb.ins().bor(vt_2d, vt_2da)
        } else {
            vt_2d
        };
        let w_ok = self.fb.ins().icmp_imm_u(IntCC::SignedGreaterThan, width, 0);
        let h_ok = self
            .fb
            .ins()
            .icmp_imm_u(IntCC::SignedGreaterThan, height, 0);
        let cap_ok = self
            .fb
            .ins()
            .icmp(IntCC::UnsignedLessThanOrEqual, plane_end, size_u64);
        let stride_ok = self
            .fb
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, stride_u64, last_row);

        let mut ok = self.fb.ins().band(valid, ptr_ok);
        ok = self.fb.ins().band(ok, no_ovf);
        ok = self.fb.ins().band(ok, layout_ok);
        ok = self.fb.ins().band(ok, pixel_stride_ok);
        ok = self.fb.ins().band(ok, cached_ok);
        ok = self.fb.ins().band(ok, vt_ok);
        ok = self.fb.ins().band(ok, w_ok);
        ok = self.fb.ins().band(ok, h_ok);
        ok = self.fb.ins().band(ok, cap_ok);
        ok = self.fb.ins().band(ok, stride_ok);
        if !allow_msaa {
            let s1_ok = self
                .fb
                .ins()
                .icmp_imm_u(IntCC::UnsignedLessThanOrEqual, samples_raw, 1);
            ok = self.fb.ins().band(ok, s1_ok);
        }
        if need_identity_swizzle {
            let swiz_u32 = self.fb.ins().load(
                types::I32,
                ro,
                img_ptr,
                offset_of!(DescriptorImageBinding, swizzle) as i32,
            );
            let sw_zero = self.fb.ins().icmp_imm_u(IntCC::Equal, swiz_u32, 0);
            let sw_rgba = self
                .fb
                .ins()
                .icmp_imm_u(IntCC::Equal, swiz_u32, 0x0605_0403i64);
            let sw_ok = self.fb.ins().bor(sw_zero, sw_rgba);
            ok = self.fb.ins().band(ok, sw_ok);
        }

        InlineImg2DHeader {
            #[cfg(feature = "workload-hist")]
            img_ptr,
            base_ptr,
            stride_u64,
            mw_i32,
            mh_i32,
            format_i32,
            bpp_i32,
            aspect_mask_i32,
            samples_i32,
            sample_stride_u64,
            common_ok_i8: ok,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_inline_image_gather_2d(
        &mut self,
        img_set: u32,
        img_binding: u32,
        samp_set: u32,
        samp_binding: u32,
        u_v: Value,
        v_v: Value,
        extra_v: Value,
        const_comp: usize,
        ox: i32,
        oy: i32,
        flags_v: Value,
    ) -> Vec<Value> {
        let ro = MemFlagsData::trusted().with_readonly().with_can_move();
        let hdr = self.emit_img_linear_2d_header(img_set, img_binding, true, false, false);
        let (samp_ptr, samp_valid) = self.emit_static_samp_ptr(samp_set, samp_binding);
        let au = self.fb.ins().load(
            types::I8,
            ro,
            samp_ptr,
            offset_of!(DescriptorSamplerBinding, address_u) as i32,
        );
        let av = self.fb.ins().load(
            types::I8,
            ro,
            samp_ptr,
            offset_of!(DescriptorSamplerBinding, address_v) as i32,
        );
        let unnorm = self.fb.ins().load(
            types::I8,
            ro,
            samp_ptr,
            offset_of!(DescriptorSamplerBinding, unnormalized) as i32,
        );
        let ycbcr_en = self.fb.ins().load(
            types::I8,
            ro,
            samp_ptr,
            offset_of!(DescriptorSamplerBinding, ycbcr_enable) as i32,
        );
        let au_ok = self.fb.ins().icmp_imm_u(IntCC::Equal, au, 2); // CLAMP_TO_EDGE
        let av_ok = self.fb.ins().icmp_imm_u(IntCC::Equal, av, 2);
        let un_ok = self.fb.ins().icmp_imm_u(IntCC::Equal, unnorm, 0);
        let yc_ok = self.fb.ins().icmp_imm_u(IntCC::Equal, ycbcr_en, 0);
        let mut base_ok = if ox.unsigned_abs() <= 16384 && oy.unsigned_abs() <= 16384 {
            self.fb.ins().band(hdr.common_ok_i8, samp_valid)
        } else {
            self.fb.ins().iconst(types::I8, 0)
        };
        base_ok = self.fb.ins().band(base_ok, au_ok);
        base_ok = self.fb.ins().band(base_ok, av_ok);
        base_ok = self.fb.ins().band(base_ok, un_ok);
        base_ok = self.fb.ins().band(base_ok, yc_ok);

        let is_r8 = if const_comp == 0 {
            let f9 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 9); // R8_UNORM
            let b1 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.bpp_i32, 1);
            let r8_f = self.fb.ins().band(f9, b1);
            self.fb.ins().band(base_ok, r8_f)
        } else {
            self.fb.ins().iconst(types::I8, 0)
        };
        let f83 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 83); // R16G16_SFLOAT
        let b4 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.bpp_i32, 4);
        let rg16_f = self.fb.ins().band(f83, b4);
        let is_rg16f = self.fb.ins().band(base_ok, rg16_f);

        let r8_blk = self.fb.create_block();
        let chk_rg16_blk = self.fb.create_block();
        let rg16_blk = self.fb.create_block();
        let slow_blk = self.fb.create_block();
        let join_blk = self.fb.create_block();
        for _ in 0..4 {
            self.fb.append_block_param(join_blk, types::F32X4);
        }

        // Vectorized 4-lane gather coordinate computation (shared by R8 & RG16F fast paths).
        let emit_coords = |this: &mut Self| -> (Value, Value, Value, Value) {
            let mw_f = this.fb.ins().fcvt_from_uint(types::F32, hdr.mw_i32);
            let mh_f = this.fb.ins().fcvt_from_uint(types::F32, hdr.mh_i32);
            let mw_fv = this.fb.ins().splat(types::F32X4, mw_f);
            let mh_fv = this.fb.ins().splat(types::F32X4, mh_f);
            let half = this.splat_f32(-0.5);
            // Unfused `fmul` + `fadd(-0.5)` matches `scalar_ops.rs::sample_gather_2d` at `k + 0.5`.
            let mu = this.fb.ins().fmul(u_v, mw_fv);
            let mv = this.fb.ins().fmul(v_v, mh_fv);
            let su = this.fb.ins().fadd(mu, half);
            let sv = this.fb.ins().fadd(mv, half);
            let fx = this.fb.ins().floor(su);
            let fy = this.fb.ins().floor(sv);
            let x0_raw = this.fb.ins().fcvt_to_sint_sat(types::I32X4, fx);
            let y0_raw = this.fb.ins().fcvt_to_sint_sat(types::I32X4, fy);
            // Pre-clamp `x0`/`y0` away from `i32::{MIN,MAX}` so adding `ox`/`oy` (|off| <= 16384)
            // and `+ 1` can never wrap on `±Inf` or huge coordinates.
            let lo_guard = this.splat_i32(-1_000_000);
            let hi_guard = this.splat_i32(1_000_000);
            let x0_g = this.fb.ins().smax(x0_raw, lo_guard);
            let y0_g = this.fb.ins().smax(y0_raw, lo_guard);
            let mut x0 = this.fb.ins().smin(x0_g, hi_guard);
            let mut y0 = this.fb.ins().smin(y0_g, hi_guard);
            if ox != 0 {
                let ox_v = this.splat_i32(ox);
                x0 = this.fb.ins().iadd(x0, ox_v);
            }
            if oy != 0 {
                let oy_v = this.splat_i32(oy);
                y0 = this.fb.ins().iadd(y0, oy_v);
            }
            let z_v = this.splat_i32(0);
            let one_v = this.splat_i32(1);
            let max_x = this.fb.ins().iadd_imm_u(hdr.mw_i32, -1);
            let max_y = this.fb.ins().iadd_imm_u(hdr.mh_i32, -1);
            let max_xv = this.fb.ins().splat(types::I32X4, max_x);
            let max_yv = this.fb.ins().splat(types::I32X4, max_y);
            let x1 = this.fb.ins().iadd(x0, one_v);
            let y1 = this.fb.ins().iadd(y0, one_v);
            let x0_lo = this.fb.ins().smax(x0, z_v);
            let x1_lo = this.fb.ins().smax(x1, z_v);
            let y0_lo = this.fb.ins().smax(y0, z_v);
            let y1_lo = this.fb.ins().smax(y1, z_v);
            let cx0 = this.fb.ins().smin(x0_lo, max_xv);
            let cx1 = this.fb.ins().smin(x1_lo, max_xv);
            let cy0 = this.fb.ins().smin(y0_lo, max_yv);
            let cy1 = this.fb.ins().smin(y1_lo, max_yv);
            (cx0, cx1, cy0, cy1)
        };

        self.fb.ins().brif(is_r8, r8_blk, &[], chk_rg16_blk, &[]);

        // Fast path 1: R8_UNORM (`ssao_filter` 7× per strip!).
        self.fb.switch_to_block(r8_blk);
        self.maybe_seal(r8_blk);
        {
            #[cfg(feature = "workload-hist")]
            {
                let op_v = self
                    .fb
                    .ins()
                    .iconst(types::I32, crate::hist::ImgOpKind::Gather as i64);
                let z_v = self.fb.ins().iconst(types::I32, 0);
                self.fb
                    .ins()
                    .call(self.math.hist_inline_img_op, &[op_v, hdr.img_ptr, z_v]);
            }
            let (cx0, cx1, cy0, cy1) = emit_coords(self);
            let mf = MemFlagsData::trusted();
            let mut c0 = self.zero_vec(types::I32X4);
            let mut c1 = self.zero_vec(types::I32X4);
            let mut c2 = self.zero_vec(types::I32X4);
            let mut c3 = self.zero_vec(types::I32X4);
            for lane in 0..4u8 {
                let ex0 = self.fb.ins().extractlane(cx0, lane);
                let ex1 = self.fb.ins().extractlane(cx1, lane);
                let ey0 = self.fb.ins().extractlane(cy0, lane);
                let ey1 = self.fb.ins().extractlane(cy1, lane);
                let lx0 = self.fb.ins().uextend(types::I64, ex0);
                let lx1 = self.fb.ins().uextend(types::I64, ex1);
                let ly0 = self.fb.ins().uextend(types::I64, ey0);
                let ly1 = self.fb.ins().uextend(types::I64, ey1);
                let o0 = self.fb.ins().imul(ly0, hdr.stride_u64);
                let o1 = self.fb.ins().imul(ly1, hdr.stride_u64);
                let r0 = self.fb.ins().iadd(hdr.base_ptr, o0);
                let r1 = self.fb.ins().iadd(hdr.base_ptr, o1);
                let p0 = self.fb.ins().iadd(r1, lx0);
                let p1 = self.fb.ins().iadd(r1, lx1);
                let p2 = self.fb.ins().iadd(r0, lx1);
                let p3 = self.fb.ins().iadd(r0, lx0);
                let raw0 = self.fb.ins().load(types::I8, mf, p0, 0);
                let raw1 = self.fb.ins().load(types::I8, mf, p1, 0);
                let raw2 = self.fb.ins().load(types::I8, mf, p2, 0);
                let raw3 = self.fb.ins().load(types::I8, mf, p3, 0);
                let b0 = self.fb.ins().uextend(types::I32, raw0);
                let b1 = self.fb.ins().uextend(types::I32, raw1);
                let b2 = self.fb.ins().uextend(types::I32, raw2);
                let b3 = self.fb.ins().uextend(types::I32, raw3);
                c0 = self.fb.ins().insertlane(c0, b0, lane);
                c1 = self.fb.ins().insertlane(c1, b1, lane);
                c2 = self.fb.ins().insertlane(c2, b2, lane);
                c3 = self.fb.ins().insertlane(c3, b3, lane);
            }
            let inv255 = self.splat_f32(1.0 / 255.0);
            let fc0 = self.fb.ins().fcvt_from_uint(types::F32X4, c0);
            let fc1 = self.fb.ins().fcvt_from_uint(types::F32X4, c1);
            let fc2 = self.fb.ins().fcvt_from_uint(types::F32X4, c2);
            let fc3 = self.fb.ins().fcvt_from_uint(types::F32X4, c3);
            let f0 = self.fb.ins().fmul(fc0, inv255);
            let f1 = self.fb.ins().fmul(fc1, inv255);
            let f2 = self.fb.ins().fmul(fc2, inv255);
            let f3 = self.fb.ins().fmul(fc3, inv255);
            self.fb
                .ins()
                .jump(join_blk, &[f0.into(), f1.into(), f2.into(), f3.into()]);
        }

        // Fast path 2: R16G16_SFLOAT (`ssao_evaluate` depth gathers!).
        self.fb.switch_to_block(chk_rg16_blk);
        self.maybe_seal(chk_rg16_blk);
        self.fb.ins().brif(is_rg16f, rg16_blk, &[], slow_blk, &[]);

        self.fb.switch_to_block(rg16_blk);
        self.maybe_seal(rg16_blk);
        {
            #[cfg(feature = "workload-hist")]
            {
                let op_v = self
                    .fb
                    .ins()
                    .iconst(types::I32, crate::hist::ImgOpKind::Gather as i64);
                let z_v = self.fb.ins().iconst(types::I32, 0);
                self.fb
                    .ins()
                    .call(self.math.hist_inline_img_op, &[op_v, hdr.img_ptr, z_v]);
            }
            let (cx0, cx1, cy0, cy1) = emit_coords(self);
            let mf = MemFlagsData::trusted();
            let comp_off = (const_comp * 2) as i32;
            let mut c0 = self.zero_vec(types::I32X4);
            let mut c1 = self.zero_vec(types::I32X4);
            let mut c2 = self.zero_vec(types::I32X4);
            let mut c3 = self.zero_vec(types::I32X4);
            for lane in 0..4u8 {
                let ex0 = self.fb.ins().extractlane(cx0, lane);
                let ex1 = self.fb.ins().extractlane(cx1, lane);
                let ey0 = self.fb.ins().extractlane(cy0, lane);
                let ey1 = self.fb.ins().extractlane(cy1, lane);
                let lx0_u = self.fb.ins().uextend(types::I64, ex0);
                let lx1_u = self.fb.ins().uextend(types::I64, ex1);
                let lx0 = self.fb.ins().ishl_imm_u(lx0_u, 2);
                let lx1 = self.fb.ins().ishl_imm_u(lx1_u, 2);
                let ly0 = self.fb.ins().uextend(types::I64, ey0);
                let ly1 = self.fb.ins().uextend(types::I64, ey1);
                let o0 = self.fb.ins().imul(ly0, hdr.stride_u64);
                let o1 = self.fb.ins().imul(ly1, hdr.stride_u64);
                let r0 = self.fb.ins().iadd(hdr.base_ptr, o0);
                let r1 = self.fb.ins().iadd(hdr.base_ptr, o1);
                let p0 = self.fb.ins().iadd(r1, lx0);
                let p1 = self.fb.ins().iadd(r1, lx1);
                let p2 = self.fb.ins().iadd(r0, lx1);
                let p3 = self.fb.ins().iadd(r0, lx0);
                let raw0 = self.fb.ins().load(types::I16, mf, p0, comp_off);
                let raw1 = self.fb.ins().load(types::I16, mf, p1, comp_off);
                let raw2 = self.fb.ins().load(types::I16, mf, p2, comp_off);
                let raw3 = self.fb.ins().load(types::I16, mf, p3, comp_off);
                let h0 = self.fb.ins().uextend(types::I32, raw0);
                let h1 = self.fb.ins().uextend(types::I32, raw1);
                let h2 = self.fb.ins().uextend(types::I32, raw2);
                let h3 = self.fb.ins().uextend(types::I32, raw3);
                c0 = self.fb.ins().insertlane(c0, h0, lane);
                c1 = self.fb.ins().insertlane(c1, h1, lane);
                c2 = self.fb.ins().insertlane(c2, h2, lane);
                c3 = self.fb.ins().insertlane(c3, h3, lane);
            }
            let f0 = self.emit_f16x4_to_f32x4(c0);
            let f1 = self.emit_f16x4_to_f32x4(c1);
            let f2 = self.emit_f16x4_to_f32x4(c2);
            let f3 = self.emit_f16x4_to_f32x4(c3);
            self.fb
                .ins()
                .jump(join_blk, &[f0.into(), f1.into(), f2.into(), f3.into()]);
        }

        // Cold fallback: call `vrooom_image_gather_quad`.
        self.fb.switch_to_block(slow_blk);
        self.maybe_seal(slow_blk);
        {
            let u4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 0);
            let v4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 16);
            let extra4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 32);
            let out_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 64);
            let mf = MemFlagsData::new();
            self.fb.ins().store(mf, u_v, u4_ptr, 0);
            self.fb.ins().store(mf, v_v, v4_ptr, 0);
            self.fb.ins().store(mf, extra_v, extra4_ptr, 0);
            let img_sb_v = self.emit_sb_i32(img_set, img_binding, None);
            let samp_sb_v = self.emit_sb_i32(samp_set, samp_binding, None);
            self.fb.ins().call(
                self.math.image_gather,
                &[
                    self.desc_table_ptr,
                    img_sb_v,
                    samp_sb_v,
                    u4_ptr,
                    v4_ptr,
                    extra4_ptr,
                    flags_v,
                    out_ptr,
                ],
            );
            let f0 = self.fb.ins().load(types::F32X4, mf, out_ptr, 0);
            let f1 = self.fb.ins().load(types::F32X4, mf, out_ptr, 16);
            let f2 = self.fb.ins().load(types::F32X4, mf, out_ptr, 32);
            let f3 = self.fb.ins().load(types::F32X4, mf, out_ptr, 48);
            self.fb
                .ins()
                .jump(join_blk, &[f0.into(), f1.into(), f2.into(), f3.into()]);
        }

        self.fb.switch_to_block(join_blk);
        self.maybe_seal(join_blk);
        self.fb.block_params(join_blk).to_vec()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_inline_image_fetch_2d(
        &mut self,
        set: u32,
        binding: u32,
        spv_fmt: u32,
        is_subpass: bool,
        x_v: Value,
        y_v: Value,
        extra_v: Value,
        sample_v_opt: Option<Value>,
        flags_v: Value,
        comp_tys: &[types::Type],
    ) -> Vec<Value> {
        let is_float = comp_tys[0] == types::F32X4;
        let ret_ty = comp_tys[0];
        let mut hdr =
            self.emit_img_linear_2d_header(set, binding, true, sample_v_opt.is_some(), is_subpass);
        if is_subpass {
            let vi0 = self.fb.ins().extractlane(self.view_index_v, 0);
            let vi_ok = self.fb.ins().icmp_imm_u(IntCC::Equal, vi0, 0);
            hdr.common_ok_i8 = self.fb.ins().band(hdr.common_ok_i8, vi_ok);
        }

        let has_stencil_bit = self.fb.ins().band_imm_u(hdr.aspect_mask_i32, 4);
        let has_depth_bit = self.fb.ins().band_imm_u(hdr.aspect_mask_i32, 2);
        let st_nz = self
            .fb
            .ins()
            .icmp_imm_u(IntCC::NotEqual, has_stencil_bit, 0);
        let dp_z = self.fb.ins().icmp_imm_u(IntCC::Equal, has_depth_bit, 0);
        let stencil_only = self.fb.ins().band(st_nz, dp_z);
        let not_stencil_only = self.fb.ins().icmp_imm_u(IntCC::Equal, stencil_only, 0);

        // Single SIMD all-4-lanes in-bounds check: eliminates 4× per-lane `brif` diamonds from
        // every format arm (cuts IR blocks by ~10×, zero branches inside loads!). Any edge quad
        // with an OOB lane falls through cleanly to `slow_blk` (`vrooom_image_fetch_quad`).
        let mw_v = self.fb.ins().splat(types::I32X4, hdr.mw_i32);
        let mh_v = self.fb.ins().splat(types::I32X4, hdr.mh_i32);
        let x_oob = self
            .fb
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, x_v, mw_v);
        let y_oob = self
            .fb
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, y_v, mh_v);
        let mut oob_v = self.fb.ins().bor(x_oob, y_oob);
        if let Some(sv) = sample_v_opt {
            let s_lim = self.fb.ins().splat(types::I32X4, hdr.samples_i32);
            let s_oob = self
                .fb
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, sv, s_lim);
            oob_v = self.fb.ins().bor(oob_v, s_oob);
        }
        let any_oob = self.fb.ins().vany_true(oob_v);
        let all_ib = self.fb.ins().icmp_imm_u(IntCC::Equal, any_oob, 0);
        hdr.common_ok_i8 = self.fb.ins().band(hdr.common_ok_i8, all_ib);

        let join_blk = self.fb.create_block();
        for _ in 0..4 {
            self.fb.append_block_param(join_blk, ret_ty);
        }
        let slow_blk = self.fb.create_block();
        let fast_blk = self.fb.create_block();
        self.fb
            .ins()
            .brif(hdr.common_ok_i8, fast_blk, &[], slow_blk, &[]);
        self.fb.switch_to_block(fast_blk);
        self.maybe_seal(fast_blk);

        #[cfg(feature = "workload-hist")]
        {
            let op_v = self.fb.ins().iconst(
                types::I32,
                if is_subpass {
                    crate::hist::ImgOpKind::SubpassLoad as i64
                } else {
                    crate::hist::ImgOpKind::Fetch as i64
                },
            );
            let lod_flag = self
                .fb
                .ins()
                .band_imm_u(flags_v, SAMPLE_FLAG_EXPLICIT_LOD as i64);
            self.fb
                .ins()
                .call(self.math.hist_inline_img_op, &[op_v, hdr.img_ptr, lod_flag]);
        }

        // Straight-line branchless 4-lane loads (all 4 lanes proven in-bounds by `all_ib`).
        let emit_load_lanes = |this: &mut Self,
                               elem_bytes: u8,
                               signed_ext: bool,
                               bpp_override: Option<u32>,
                               extra_byte_off: Value|
         -> Value {
            let mf = MemFlagsData::trusted();
            let bpp_u64 = match bpp_override {
                Some(b) => this.fb.ins().iconst(types::I64, b as i64),
                None => this.fb.ins().uextend(types::I64, hdr.bpp_i32),
            };
            let mut out_raw = this.zero_vec(types::I32X4);
            for lane in 0..4u8 {
                let lx = this.fb.ins().extractlane(x_v, lane);
                let ly = this.fb.ins().extractlane(y_v, lane);
                let ly64 = this.fb.ins().uextend(types::I64, ly);
                let lx64 = this.fb.ins().uextend(types::I64, lx);
                let row_off = this.fb.ins().imul(ly64, hdr.stride_u64);
                let col_off = this.fb.ins().imul(lx64, bpp_u64);
                let mut addr = this.fb.ins().iadd(hdr.base_ptr, row_off);
                addr = this.fb.ins().iadd(addr, col_off);
                if let Some(sv) = sample_v_opt {
                    let ls = this.fb.ins().extractlane(sv, lane);
                    let ls64 = this.fb.ins().uextend(types::I64, ls);
                    let s_off = this.fb.ins().imul(ls64, hdr.sample_stride_u64);
                    addr = this.fb.ins().iadd(addr, s_off);
                }
                addr = this.fb.ins().iadd(addr, extra_byte_off);
                let loaded = if elem_bytes == 1 {
                    let b = this.fb.ins().load(types::I8, mf, addr, 0);
                    if signed_ext {
                        this.fb.ins().sextend(types::I32, b)
                    } else {
                        this.fb.ins().uextend(types::I32, b)
                    }
                } else if elem_bytes == 2 {
                    let h = this.fb.ins().load(types::I16, mf, addr, 0);
                    if signed_ext {
                        this.fb.ins().sextend(types::I32, h)
                    } else {
                        this.fb.ins().uextend(types::I32, h)
                    }
                } else {
                    this.fb.ins().load(types::I32, mf, addr, 0)
                };
                out_raw = this.fb.ins().insertlane(out_raw, loaded, lane);
            }
            out_raw
        };
        let emit_load_lanes_u64 = |this: &mut Self| -> (Value, Value) {
            let mf = MemFlagsData::trusted();
            let bpp_u64 = this.fb.ins().iconst(types::I64, 8);
            let mut out_lo = this.zero_vec(types::I32X4);
            let mut out_hi = this.zero_vec(types::I32X4);
            for lane in 0..4u8 {
                let lx = this.fb.ins().extractlane(x_v, lane);
                let ly = this.fb.ins().extractlane(y_v, lane);
                let ly64 = this.fb.ins().uextend(types::I64, ly);
                let lx64 = this.fb.ins().uextend(types::I64, lx);
                let row_off = this.fb.ins().imul(ly64, hdr.stride_u64);
                let col_off = this.fb.ins().imul(lx64, bpp_u64);
                let mut addr = this.fb.ins().iadd(hdr.base_ptr, row_off);
                addr = this.fb.ins().iadd(addr, col_off);
                if let Some(sv) = sample_v_opt {
                    let ls = this.fb.ins().extractlane(sv, lane);
                    let ls64 = this.fb.ins().uextend(types::I64, ls);
                    let s_off = this.fb.ins().imul(ls64, hdr.sample_stride_u64);
                    addr = this.fb.ins().iadd(addr, s_off);
                }
                let lo = this.fb.ins().load(types::I32, mf, addr, 0);
                let hi = this.fb.ins().load(types::I32, mf, addr, 4);
                out_lo = this.fb.ins().insertlane(out_lo, lo, lane);
                out_hi = this.fb.ins().insertlane(out_hi, hi, lane);
            }
            (out_lo, out_hi)
        };

        let zero_u64 = self.fb.ins().iconst(types::I64, 0);
        if is_float {
            let b4 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.bpp_i32, 4);
            let want_rgba16f = spv_fmt == 0 || spv_fmt == 2; // Unknown or Rgba16f
            let want_rg16f = spv_fmt == 0 || spv_fmt == 7; // Unknown or Rg16f
            let want_r16f = spv_fmt == 0 || spv_fmt == 9; // Unknown or R16f
            let want_f32 = spv_fmt == 0 || spv_fmt == 3; // Unknown or R32f
            let want_r8 = spv_fmt == 0 || spv_fmt == 15; // Unknown or R8
            let want_rgb10a2 = spv_fmt == 0 || spv_fmt == 11; // Unknown or Rgb10A2
            let want_rgba8 = spv_fmt == 0 || spv_fmt == 4; // Unknown or Rgba8
            let want_d24 = spv_fmt == 0;

            let mut cur_done = false;
            let mut next_chk: Option<Block> = None;
            let switch_to_chk = |this: &mut Self, next_chk: &mut Option<Block>| {
                if let Some(cb) = next_chk.take() {
                    this.fb.switch_to_block(cb);
                    this.maybe_seal(cb);
                }
            };
            let emit_branch = |this: &mut Self,
                               cond: Value,
                               next_chk: &mut Option<Block>,
                               cur_done: &mut bool,
                               body: &mut dyn FnMut(&mut Self)| {
                let hit_blk = this.fb.create_block();
                let miss_blk = this.fb.create_block();
                this.fb.ins().brif(cond, hit_blk, &[], miss_blk, &[]);
                this.fb.switch_to_block(hit_blk);
                this.maybe_seal(hit_blk);
                body(this);
                *next_chk = Some(miss_blk);
                *cur_done = true;
            };

            // Check hottest format first depending on fetch kind (`sampler2DMS` -> D32/D32S8,
            // `subpassLoad` -> RGBA16F/R8, general `sampler2D` -> RG16F/R8/D32/RGBA8).
            let order: [u8; 8] = if is_subpass {
                [0, 5, 2, 6, 3, 1, 4, 7] // rgba16f, r8, r16f, rgba8, rgb10a2, rg16f, f32, d24
            } else if sample_v_opt.is_some() {
                [4, 6, 3, 0, 5, 1, 2, 7] // f32/d32s8, rgba8, rgb10a2, rgba16f, r8, rg16f, r16f, d24
            } else {
                [1, 5, 4, 6, 3, 0, 2, 7] // rg16f, r8, f32/d32s8, rgba8, rgb10a2, rgba16f, r16f, d24
            };
            for &kind in &order {
                match kind {
                    0 if want_rgba16f => {
                        switch_to_chk(self, &mut next_chk);
                        let f97 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 97);
                        let b8 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.bpp_i32, 8);
                        let cond = self.fb.ins().band(f97, b8);
                        emit_branch(self, cond, &mut next_chk, &mut cur_done, &mut |s| {
                            let (lo, hi) = emit_load_lanes_u64(s);
                            let m16 = s.splat_i32(0xFFFF);
                            let r_h = s.fb.ins().band(lo, m16);
                            let g_h = s.fb.ins().ushr_imm_u(lo, 16);
                            let b_h = s.fb.ins().band(hi, m16);
                            let a_h = s.fb.ins().ushr_imm_u(hi, 16);
                            let r = s.emit_f16x4_to_f32x4(r_h);
                            let g = s.emit_f16x4_to_f32x4(g_h);
                            let b = s.emit_f16x4_to_f32x4(b_h);
                            let a = s.emit_f16x4_to_f32x4(a_h);
                            s.fb.ins()
                                .jump(join_blk, &[r.into(), g.into(), b.into(), a.into()]);
                        });
                    }
                    1 if want_rg16f => {
                        switch_to_chk(self, &mut next_chk);
                        let f83 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 83);
                        let cond = self.fb.ins().band(f83, b4);
                        emit_branch(self, cond, &mut next_chk, &mut cur_done, &mut |s| {
                            let raw = emit_load_lanes(s, 4, false, Some(4), zero_u64);
                            let m16 = s.splat_i32(0xFFFF);
                            let lo = s.fb.ins().band(raw, m16);
                            let hi = s.fb.ins().ushr_imm_u(raw, 16);
                            let r = s.emit_f16x4_to_f32x4(lo);
                            let g = s.emit_f16x4_to_f32x4(hi);
                            let z = s.splat_f32(0.0);
                            let one = s.splat_f32(1.0);
                            s.fb.ins()
                                .jump(join_blk, &[r.into(), g.into(), z.into(), one.into()]);
                        });
                    }
                    2 if want_r16f => {
                        switch_to_chk(self, &mut next_chk);
                        let f76 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 76);
                        let b2 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.bpp_i32, 2);
                        let cond = self.fb.ins().band(f76, b2);
                        emit_branch(self, cond, &mut next_chk, &mut cur_done, &mut |s| {
                            let raw = emit_load_lanes(s, 2, false, Some(2), zero_u64);
                            let r = s.emit_f16x4_to_f32x4(raw);
                            let z = s.splat_f32(0.0);
                            let one = s.splat_f32(1.0);
                            s.fb.ins()
                                .jump(join_blk, &[r.into(), z.into(), z.into(), one.into()]);
                        });
                    }
                    3 if want_rgb10a2 => {
                        switch_to_chk(self, &mut next_chk);
                        let f64 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 64);
                        let cond = self.fb.ins().band(f64, b4);
                        emit_branch(self, cond, &mut next_chk, &mut cur_done, &mut |s| {
                            let raw = emit_load_lanes(s, 4, false, Some(4), zero_u64);
                            let m10 = s.splat_i32(0x3FF);
                            let inv1023 = s.splat_f32(1.0 / 1023.0);
                            let inv3 = s.splat_f32(1.0 / 3.0);
                            let g_sh = s.fb.ins().ushr_imm_u(raw, 10);
                            let b_sh = s.fb.ins().ushr_imm_u(raw, 20);
                            let r_i = s.fb.ins().band(raw, m10);
                            let g_i = s.fb.ins().band(g_sh, m10);
                            let b_i = s.fb.ins().band(b_sh, m10);
                            let a_i = s.fb.ins().ushr_imm_u(raw, 30);
                            let rf = s.fb.ins().fcvt_from_uint(types::F32X4, r_i);
                            let gf = s.fb.ins().fcvt_from_uint(types::F32X4, g_i);
                            let bf = s.fb.ins().fcvt_from_uint(types::F32X4, b_i);
                            let af = s.fb.ins().fcvt_from_uint(types::F32X4, a_i);
                            let r = s.fb.ins().fmul(rf, inv1023);
                            let g = s.fb.ins().fmul(gf, inv1023);
                            let b = s.fb.ins().fmul(bf, inv1023);
                            let a = s.fb.ins().fmul(af, inv3);
                            s.fb.ins()
                                .jump(join_blk, &[r.into(), g.into(), b.into(), a.into()]);
                        });
                    }
                    4 if want_f32 => {
                        switch_to_chk(self, &mut next_chk);
                        let f100 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 100);
                        let f126 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 126);
                        let f130 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 130);
                        let b_ge4 = self.fb.ins().icmp_imm_u(
                            IntCC::UnsignedGreaterThanOrEqual,
                            hdr.bpp_i32,
                            4,
                        );
                        let d32_a = self.fb.ins().bor(f100, f126);
                        let d32_b = self.fb.ins().band(f130, not_stencil_only);
                        let d32_f = self.fb.ins().bor(d32_a, d32_b);
                        let cond = self.fb.ins().band(d32_f, b_ge4);
                        emit_branch(self, cond, &mut next_chk, &mut cur_done, &mut |s| {
                            let raw = emit_load_lanes(s, 4, false, None, zero_u64);
                            let r = s.fb.ins().bitcast(types::F32X4, MemFlagsData::new(), raw);
                            let z = s.splat_f32(0.0);
                            let one = s.splat_f32(1.0);
                            s.fb.ins()
                                .jump(join_blk, &[r.into(), z.into(), z.into(), one.into()]);
                        });
                    }
                    5 if want_r8 => {
                        switch_to_chk(self, &mut next_chk);
                        let f9 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 9);
                        let b1 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.bpp_i32, 1);
                        let cond = self.fb.ins().band(f9, b1);
                        emit_branch(self, cond, &mut next_chk, &mut cur_done, &mut |s| {
                            let raw = emit_load_lanes(s, 1, false, Some(1), zero_u64);
                            let inv255 = s.splat_f32(1.0 / 255.0);
                            let rf = s.fb.ins().fcvt_from_uint(types::F32X4, raw);
                            let r = s.fb.ins().fmul(rf, inv255);
                            let z = s.splat_f32(0.0);
                            let one = s.splat_f32(1.0);
                            s.fb.ins()
                                .jump(join_blk, &[r.into(), z.into(), z.into(), one.into()]);
                        });
                    }
                    6 if want_rgba8 => {
                        switch_to_chk(self, &mut next_chk);
                        let f37 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 37);
                        let f51 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 51);
                        let f44 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 44);
                        let rgba_a = self.fb.ins().bor(f37, f51);
                        let rgba_f = self.fb.ins().bor(rgba_a, f44);
                        let cond = self.fb.ins().band(rgba_f, b4);
                        emit_branch(self, cond, &mut next_chk, &mut cur_done, &mut |s| {
                            let raw = emit_load_lanes(s, 4, false, Some(4), zero_u64);
                            let m8 = s.splat_i32(0xFF);
                            let inv255 = s.splat_f32(1.0 / 255.0);
                            let g_sh = s.fb.ins().ushr_imm_u(raw, 8);
                            let b_sh = s.fb.ins().ushr_imm_u(raw, 16);
                            let c0_i = s.fb.ins().band(raw, m8);
                            let g_i = s.fb.ins().band(g_sh, m8);
                            let c2_i = s.fb.ins().band(b_sh, m8);
                            let a_i = s.fb.ins().ushr_imm_u(raw, 24);
                            let c0f = s.fb.ins().fcvt_from_uint(types::F32X4, c0_i);
                            let gf = s.fb.ins().fcvt_from_uint(types::F32X4, g_i);
                            let c2f = s.fb.ins().fcvt_from_uint(types::F32X4, c2_i);
                            let af = s.fb.ins().fcvt_from_uint(types::F32X4, a_i);
                            let c0 = s.fb.ins().fmul(c0f, inv255);
                            let g = s.fb.ins().fmul(gf, inv255);
                            let c2 = s.fb.ins().fmul(c2f, inv255);
                            let a = s.fb.ins().fmul(af, inv255);
                            let r = s.fb.ins().select(f44, c2, c0);
                            let b = s.fb.ins().select(f44, c0, c2);
                            s.fb.ins()
                                .jump(join_blk, &[r.into(), g.into(), b.into(), a.into()]);
                        });
                    }
                    7 if want_d24 => {
                        switch_to_chk(self, &mut next_chk);
                        let f129 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 129);
                        let f125 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 125);
                        let d24_f = self.fb.ins().bor(f129, f125);
                        let d24_m = self.fb.ins().band(d24_f, not_stencil_only);
                        let cond = self.fb.ins().band(d24_m, b4);
                        emit_branch(self, cond, &mut next_chk, &mut cur_done, &mut |s| {
                            let raw = emit_load_lanes(s, 4, false, Some(4), zero_u64);
                            let m24 = s.splat_i32(0x00FF_FFFF);
                            let d_i = s.fb.ins().band(raw, m24);
                            let d24_max = s.splat_f32(16_777_215.0);
                            let df = s.fb.ins().fcvt_from_uint(types::F32X4, d_i);
                            let r = s.fb.ins().fdiv(df, d24_max);
                            let z = s.splat_f32(0.0);
                            let one = s.splat_f32(1.0);
                            s.fb.ins()
                                .jump(join_blk, &[r.into(), z.into(), z.into(), one.into()]);
                        });
                    }
                    _ => {}
                }
            }

            if let Some(cb) = next_chk.take() {
                self.fb.switch_to_block(cb);
                self.maybe_seal(cb);
                self.fb.ins().jump(slow_blk, &[]);
            } else if !cur_done {
                self.fb.ins().jump(slow_blk, &[]);
            }
        } else {
            // Integer/unsigned return (`R32_UINT`/`R32_SINT`, `R16_UINT`/`R16_SINT`, or stencil `D24S8`/`D32S8`/`S8`).
            let f98 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 98); // R32_UINT
            let f99 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 99); // R32_SINT
            let b4 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.bpp_i32, 4);
            let r32_f = self.fb.ins().bor(f98, f99);
            let is_r32u = self.fb.ins().band(r32_f, b4);

            let f74 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 74); // R16_UINT (hilbert_lut!)
            let f75 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 75); // R16_SINT
            let b2 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.bpp_i32, 2);
            let is_r16u = self.fb.ins().band(f74, b2);
            let is_r16s = self.fb.ins().band(f75, b2);

            let f127 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 127); // S8_UINT
            let f129 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 129); // D24_S8
            let f130 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 130); // D32_S8
            let st_29_30 = self.fb.ins().bor(f129, f130);
            let is_st_fmt = self.fb.ins().bor(f127, st_29_30);
            let st_asp = self.fb.ins().bor(stencil_only, f127);
            let c0_32 = self.fb.ins().iconst(types::I32, 0);
            let c3_32 = self.fb.ins().iconst(types::I32, 3);
            let c4_32 = self.fb.ins().iconst(types::I32, 4);
            let st_off_0 = self.fb.ins().select(f129, c3_32, c0_32);
            let st_off_32 = self.fb.ins().select(f130, c4_32, st_off_0);
            let bpp_gt_st = self
                .fb
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, hdr.bpp_i32, st_off_32);
            let is_st_0 = self.fb.ins().band(st_asp, is_st_fmt);
            let is_stencil_fetch = self.fb.ins().band(is_st_0, bpp_gt_st);

            let r32u_blk = self.fb.create_block();
            let chk_r16u_blk = self.fb.create_block();
            let r16u_blk = self.fb.create_block();
            let chk_r16s_blk = self.fb.create_block();
            let r16s_blk = self.fb.create_block();
            let chk_st_blk = self.fb.create_block();
            let st_blk = self.fb.create_block();

            self.fb
                .ins()
                .brif(is_r32u, r32u_blk, &[], chk_r16u_blk, &[]);

            self.fb.switch_to_block(r32u_blk);
            self.maybe_seal(r32u_blk);
            {
                let raw = emit_load_lanes(self, 4, false, Some(4), zero_u64);
                let z = self.splat_i32(0);
                let one = self.splat_i32(1);
                self.fb
                    .ins()
                    .jump(join_blk, &[raw.into(), z.into(), z.into(), one.into()]);
            }

            self.fb.switch_to_block(chk_r16u_blk);
            self.maybe_seal(chk_r16u_blk);
            self.fb
                .ins()
                .brif(is_r16u, r16u_blk, &[], chk_r16s_blk, &[]);

            self.fb.switch_to_block(r16u_blk);
            self.maybe_seal(r16u_blk);
            {
                let raw = emit_load_lanes(self, 2, false, Some(2), zero_u64);
                let z = self.splat_i32(0);
                let one = self.splat_i32(1);
                self.fb
                    .ins()
                    .jump(join_blk, &[raw.into(), z.into(), z.into(), one.into()]);
            }

            self.fb.switch_to_block(chk_r16s_blk);
            self.maybe_seal(chk_r16s_blk);
            self.fb.ins().brif(is_r16s, r16s_blk, &[], chk_st_blk, &[]);

            self.fb.switch_to_block(r16s_blk);
            self.maybe_seal(r16s_blk);
            {
                let raw = emit_load_lanes(self, 2, true, Some(2), zero_u64);
                let z = self.splat_i32(0);
                let one = self.splat_i32(1);
                self.fb
                    .ins()
                    .jump(join_blk, &[raw.into(), z.into(), z.into(), one.into()]);
            }

            self.fb.switch_to_block(chk_st_blk);
            self.maybe_seal(chk_st_blk);
            self.fb
                .ins()
                .brif(is_stencil_fetch, st_blk, &[], slow_blk, &[]);

            self.fb.switch_to_block(st_blk);
            self.maybe_seal(st_blk);
            {
                let c0 = self.fb.ins().iconst(types::I64, 0);
                let c3 = self.fb.ins().iconst(types::I64, 3);
                let c4 = self.fb.ins().iconst(types::I64, 4);
                let off0 = self.fb.ins().select(f129, c3, c0);
                let st_off = self.fb.ins().select(f130, c4, off0);
                let raw = emit_load_lanes(self, 1, false, None, st_off);
                let z = self.splat_i32(0);
                let one = self.splat_i32(1);
                self.fb
                    .ins()
                    .jump(join_blk, &[raw.into(), z.into(), z.into(), one.into()]);
            }
        }

        // Cold fallback: call `vrooom_image_fetch_quad`.
        self.fb.switch_to_block(slow_blk);
        self.maybe_seal(slow_blk);
        {
            let x4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 0);
            let y4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 16);
            let extra4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 32);
            let out_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 64);
            let mf = MemFlagsData::new();
            self.fb.ins().store(mf, x_v, x4_ptr, 0);
            self.fb.ins().store(mf, y_v, y4_ptr, 0);
            self.fb.ins().store(mf, extra_v, extra4_ptr, 0);
            if is_subpass {
                if let Some(sv) = sample_v_opt {
                    self.fb.ins().store(mf, sv, out_ptr, 0);
                }
            }
            let img_sb_v = self.emit_sb_i32(set, binding, None);
            self.fb.ins().call(
                self.math.image_fetch,
                &[
                    self.desc_table_ptr,
                    img_sb_v,
                    x4_ptr,
                    y4_ptr,
                    extra4_ptr,
                    flags_v,
                    out_ptr,
                ],
            );
            let c0 = self.fb.ins().load(ret_ty, mf, out_ptr, 0);
            let c1 = self.fb.ins().load(ret_ty, mf, out_ptr, 16);
            let c2 = self.fb.ins().load(ret_ty, mf, out_ptr, 32);
            let c3 = self.fb.ins().load(ret_ty, mf, out_ptr, 48);
            self.fb
                .ins()
                .jump(join_blk, &[c0.into(), c1.into(), c2.into(), c3.into()]);
        }

        self.fb.switch_to_block(join_blk);
        self.maybe_seal(join_blk);
        let params = self.fb.block_params(join_blk);
        let n = comp_tys.len().min(4);
        params[..n].to_vec()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_inline_image_write_2d(
        &mut self,
        set: u32,
        binding: u32,
        spv_fmt: u32,
        x_v: Value,
        y_v: Value,
        eff_mask: Value,
        rgba: [Value; 4],
    ) {
        let hdr = self.emit_img_linear_2d_header(set, binding, false, false, false);
        let b4 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.bpp_i32, 4);
        let slow_blk = self.fb.create_block();
        let join_blk = self.fb.create_block();

        let emit_store_lanes = |this: &mut Self, elem_bytes: u8, packed_v: Value| {
            let mf = MemFlagsData::trusted();
            for lane in 0..4u8 {
                let m = this.fb.ins().extractlane(eff_mask, lane);
                let lx = this.fb.ins().extractlane(x_v, lane);
                let ly = this.fb.ins().extractlane(y_v, lane);
                let m_ok = this.fb.ins().icmp_imm_u(IntCC::NotEqual, m, 0);
                let x_ok = this.fb.ins().icmp(IntCC::UnsignedLessThan, lx, hdr.mw_i32);
                let y_ok = this.fb.ins().icmp(IntCC::UnsignedLessThan, ly, hdr.mh_i32);
                let xy_ok = this.fb.ins().band(x_ok, y_ok);
                let ok = this.fb.ins().band(m_ok, xy_ok);

                let st_blk = this.fb.create_block();
                let next_blk = this.fb.create_block();
                this.fb.ins().brif(ok, st_blk, &[], next_blk, &[]);

                this.fb.switch_to_block(st_blk);
                this.maybe_seal(st_blk);
                let ly64 = this.fb.ins().uextend(types::I64, ly);
                let row_off = this.fb.ins().imul(ly64, hdr.stride_u64);
                let lx64 = this.fb.ins().uextend(types::I64, lx);
                let col_off = if elem_bytes == 1 {
                    lx64
                } else {
                    this.fb.ins().ishl_imm_u(lx64, 2)
                };
                let row_ptr = this.fb.ins().iadd(hdr.base_ptr, row_off);
                let addr = this.fb.ins().iadd(row_ptr, col_off);
                let val_i32 = this.fb.ins().extractlane(packed_v, lane);
                if elem_bytes == 1 {
                    let b = this.fb.ins().ireduce(types::I8, val_i32);
                    this.fb.ins().store(mf, b, addr, 0);
                } else {
                    this.fb.ins().store(mf, val_i32, addr, 0);
                }
                this.fb.ins().jump(next_blk, &[]);

                this.fb.switch_to_block(next_blk);
                this.maybe_seal(next_blk);
            }
        };

        let clamp_u8 = |this: &mut Self, v: Value| -> Value {
            let z = this.splat_f32(0.0);
            let one = this.splat_f32(1.0);
            let s255 = this.splat_f32(255.0);
            let half = this.splat_f32(0.5);
            let c0 = this.fb.ins().fmax(v, z);
            let c = this.fb.ins().fmin(c0, one);
            let sc = this.fast_fma(c, s255, half);
            this.fb.ins().fcvt_to_uint_sat(types::I32X4, sc)
        };

        let want_r8 = spv_fmt == 0 || spv_fmt == 15;
        let want_rg16f = spv_fmt == 0 || spv_fmt == 7;
        let want_rgba8 = spv_fmt == 0 || spv_fmt == 4;
        let want_rgb10a2 = spv_fmt == 0 || spv_fmt == 11;

        let mut emitted = false;
        let mut next_chk: Option<Block> = None;
        let switch_to_chk = |this: &mut Self, next_chk: &mut Option<Block>| {
            if let Some(cb) = next_chk.take() {
                this.fb.switch_to_block(cb);
                this.maybe_seal(cb);
            }
        };
        let emit_branch = |this: &mut Self,
                           cond: Value,
                           next_chk: &mut Option<Block>,
                           emitted: &mut bool,
                           body: &mut dyn FnMut(&mut Self)| {
            let hit_blk = this.fb.create_block();
            let miss_blk = this.fb.create_block();
            this.fb.ins().brif(cond, hit_blk, &[], miss_blk, &[]);
            this.fb.switch_to_block(hit_blk);
            this.maybe_seal(hit_blk);
            #[cfg(feature = "workload-hist")]
            {
                let op_v = this
                    .fb
                    .ins()
                    .iconst(types::I32, crate::hist::ImgOpKind::Write as i64);
                let z_v = this.fb.ins().iconst(types::I32, 0);
                this.fb
                    .ins()
                    .call(this.math.hist_inline_img_op, &[op_v, hdr.img_ptr, z_v]);
            }
            body(this);
            this.fb.ins().jump(join_blk, &[]);
            *next_chk = Some(miss_blk);
            *emitted = true;
        };

        if want_r8 {
            switch_to_chk(self, &mut next_chk);
            let f9 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 9);
            let b1 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.bpp_i32, 1);
            let m = self.fb.ins().band(f9, b1);
            let cond = self.fb.ins().band(hdr.common_ok_i8, m);
            emit_branch(self, cond, &mut next_chk, &mut emitted, &mut |s| {
                let r_u8 = clamp_u8(s, rgba[0]);
                emit_store_lanes(s, 1, r_u8);
            });
        }
        if want_rg16f {
            switch_to_chk(self, &mut next_chk);
            let f83 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 83);
            let m = self.fb.ins().band(f83, b4);
            let cond = self.fb.ins().band(hdr.common_ok_i8, m);
            emit_branch(self, cond, &mut next_chk, &mut emitted, &mut |s| {
                let h0 = s.emit_f32x4_to_f16x4_rte(rgba[0]);
                let h1 = s.emit_f32x4_to_f16x4_rte(rgba[1]);
                let m16 = s.splat_i32(0xFFFF);
                let lo = s.fb.ins().band(h0, m16);
                let hi = s.fb.ins().ishl_imm_u(h1, 16);
                let packed = s.fb.ins().bor(lo, hi);
                emit_store_lanes(s, 4, packed);
            });
        }
        if want_rgba8 {
            switch_to_chk(self, &mut next_chk);
            let f37 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 37);
            let f51 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 51);
            let f44 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 44);
            let rgba_a = self.fb.ins().bor(f37, f51);
            let rgba_f = self.fb.ins().bor(rgba_a, f44);
            let m = self.fb.ins().band(rgba_f, b4);
            let cond = self.fb.ins().band(hdr.common_ok_i8, m);
            emit_branch(self, cond, &mut next_chk, &mut emitted, &mut |s| {
                let r_u8 = clamp_u8(s, rgba[0]);
                let g_u8 = clamp_u8(s, rgba[1]);
                let b_u8 = clamp_u8(s, rgba[2]);
                let a_u8 = clamp_u8(s, rgba[3]);
                let c0 = s.fb.ins().select(f44, b_u8, r_u8);
                let c2 = s.fb.ins().select(f44, r_u8, b_u8);
                let g_sh = s.fb.ins().ishl_imm_u(g_u8, 8);
                let c2_sh = s.fb.ins().ishl_imm_u(c2, 16);
                let a_sh = s.fb.ins().ishl_imm_u(a_u8, 24);
                let p01 = s.fb.ins().bor(c0, g_sh);
                let p23 = s.fb.ins().bor(c2_sh, a_sh);
                let packed = s.fb.ins().bor(p01, p23);
                emit_store_lanes(s, 4, packed);
            });
        }
        if want_rgb10a2 {
            switch_to_chk(self, &mut next_chk);
            let f64 = self.fb.ins().icmp_imm_u(IntCC::Equal, hdr.format_i32, 64);
            let m = self.fb.ins().band(f64, b4);
            let cond = self.fb.ins().band(hdr.common_ok_i8, m);
            emit_branch(self, cond, &mut next_chk, &mut emitted, &mut |s| {
                let z = s.splat_f32(0.0);
                let one = s.splat_f32(1.0);
                let s1023 = s.splat_f32(1023.0);
                let s3 = s.splat_f32(3.0);
                let half = s.splat_f32(0.5);
                let cl = |this: &mut Self, v: Value, scale: Value| -> Value {
                    let c0 = this.fb.ins().fmax(v, z);
                    let c = this.fb.ins().fmin(c0, one);
                    let sc = this.fast_fma(c, scale, half);
                    this.fb.ins().fcvt_to_uint_sat(types::I32X4, sc)
                };
                let r10 = cl(s, rgba[0], s1023);
                let g10 = cl(s, rgba[1], s1023);
                let b10 = cl(s, rgba[2], s1023);
                let a2 = cl(s, rgba[3], s3);
                let g_sh = s.fb.ins().ishl_imm_u(g10, 10);
                let b_sh = s.fb.ins().ishl_imm_u(b10, 20);
                let a_sh = s.fb.ins().ishl_imm_u(a2, 30);
                let p01 = s.fb.ins().bor(r10, g_sh);
                let p23 = s.fb.ins().bor(b_sh, a_sh);
                let packed = s.fb.ins().bor(p01, p23);
                emit_store_lanes(s, 4, packed);
            });
        }

        if let Some(cb) = next_chk.take() {
            self.fb.switch_to_block(cb);
            self.maybe_seal(cb);
            self.fb.ins().jump(slow_blk, &[]);
        } else if !emitted {
            self.fb.ins().jump(slow_blk, &[]);
        }

        self.fb.switch_to_block(slow_blk);
        self.maybe_seal(slow_blk);
        {
            let x4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 0);
            let y4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 16);
            let mask4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 48);
            let rgba4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 64);
            let null_ptr = self.fb.ins().iconst(self.ptr_ty, 0);
            let mf = MemFlagsData::new();
            self.fb.ins().store(mf, x_v, x4_ptr, 0);
            self.fb.ins().store(mf, y_v, y4_ptr, 0);
            self.fb.ins().store(mf, eff_mask, mask4_ptr, 0);
            for (c, &cv) in rgba.iter().enumerate() {
                self.fb.ins().store(mf, cv, rgba4_ptr, (c * 16) as i32);
            }
            let img_sb_v = self.emit_sb_i32(set, binding, None);
            self.fb.ins().call(
                self.math.image_write,
                &[
                    self.desc_table_ptr,
                    img_sb_v,
                    x4_ptr,
                    y4_ptr,
                    mask4_ptr,
                    rgba4_ptr,
                    null_ptr,
                    null_ptr,
                ],
            );
            self.fb.ins().jump(join_blk, &[]);
        }

        self.fb.switch_to_block(join_blk);
        self.maybe_seal(join_blk);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_inline_sample_lod_rg16f_2d(
        &mut self,
        img_set: u32,
        img_binding: u32,
        samp_set: u32,
        samp_binding: u32,
        u_v: Value,
        v_v: Value,
        lod_v: Value,
        flags_v: Value,
        dim_kind: u8,
        comp_tys: &[types::Type],
    ) -> Option<Vec<Value>> {
        let ro = MemFlagsData::trusted().with_readonly().with_can_move();
        let (img_ptr, img_valid) = self.emit_static_img_ptr(img_set, img_binding);
        let (samp_ptr, samp_valid) = self.emit_static_samp_ptr(samp_set, samp_binding);

        let ptr = self.fb.ins().load(
            self.ptr_ty,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, ptr) as i32,
        );
        let size_u64 = self.fb.ins().load(
            types::I64,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, size) as i32,
        );
        let width = self.fb.ins().load(
            types::I32,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, width) as i32,
        );
        let height = self.fb.ins().load(
            types::I32,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, height) as i32,
        );
        let format_i32 = self.fb.ins().load(
            types::I32,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, format) as i32,
        );
        let bpp_i32 = self.fb.ins().uload8(
            types::I32,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, bpp) as i32,
        );
        let base_mip = self.fb.ins().uload8(
            types::I32,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, base_mip) as i32,
        );
        let mip_count_raw = self.fb.ins().uload8(
            types::I32,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, mip_count) as i32,
        );
        let base_layer = self.fb.ins().uload16(
            types::I32,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, base_layer) as i32,
        );
        let layer_stride = self.fb.ins().load(
            types::I64,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, layer_stride) as i32,
        );
        let mip0_stride_u32 = self.fb.ins().load(
            types::I32,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, mip0_stride) as i32,
        );
        let mip0_stride_u64 = self.fb.ins().uextend(types::I64, mip0_stride_u32);
        let view_type = self.fb.ins().uload8(
            types::I32,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, view_type) as i32,
        );
        let swiz_u32 = self.fb.ins().load(
            types::I32,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, swizzle) as i32,
        );
        let layout_kind = self.fb.ins().load(
            types::I8,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, layout_kind) as i32,
        );
        let chroma_flags = self.fb.ins().load(
            types::I8,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, chroma_flags) as i32,
        );
        let pixel_stride_i32 = self.fb.ins().uload8(
            types::I32,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, plane0_pixel_stride) as i32,
        );
        let samples_i32 = self.fb.ins().uload8(
            types::I32,
            ro,
            img_ptr,
            offset_of!(DescriptorImageBinding, samples) as i32,
        );

        let min_f = self.fb.ins().load(
            types::I8,
            ro,
            samp_ptr,
            offset_of!(DescriptorSamplerBinding, min_filter) as i32,
        );
        let ycbcr_en = self.fb.ins().load(
            types::I8,
            ro,
            samp_ptr,
            offset_of!(DescriptorSamplerBinding, ycbcr_enable) as i32,
        );
        let mag_f = self.fb.ins().load(
            types::I8,
            ro,
            samp_ptr,
            offset_of!(DescriptorSamplerBinding, mag_filter) as i32,
        );
        let mip_m = self.fb.ins().load(
            types::I8,
            ro,
            samp_ptr,
            offset_of!(DescriptorSamplerBinding, mipmap_mode) as i32,
        );
        let au = self.fb.ins().load(
            types::I8,
            ro,
            samp_ptr,
            offset_of!(DescriptorSamplerBinding, address_u) as i32,
        );
        let av = self.fb.ins().load(
            types::I8,
            ro,
            samp_ptr,
            offset_of!(DescriptorSamplerBinding, address_v) as i32,
        );
        let unnorm = self.fb.ins().load(
            types::I8,
            ro,
            samp_ptr,
            offset_of!(DescriptorSamplerBinding, unnormalized) as i32,
        );
        let min_lod_s = self.fb.ins().load(
            types::F32,
            ro,
            samp_ptr,
            offset_of!(DescriptorSamplerBinding, min_lod) as i32,
        );
        let max_lod_s = self.fb.ins().load(
            types::F32,
            ro,
            samp_ptr,
            offset_of!(DescriptorSamplerBinding, max_lod) as i32,
        );
        let lod_bias_s = self.fb.ins().load(
            types::F32,
            ro,
            samp_ptr,
            offset_of!(DescriptorSamplerBinding, mip_lod_bias) as i32,
        );

        let mut ok = self.fb.ins().band(img_valid, samp_valid);
        let c_ptr = self.fb.ins().icmp_imm_u(IntCC::NotEqual, ptr, 0);
        ok = self.fb.ins().band(ok, c_ptr);
        let c_lay = self.fb.ins().icmp_imm_u(IntCC::Equal, layout_kind, 0);
        ok = self.fb.ins().band(ok, c_lay);
        let c_pstride =
            self.fb
                .ins()
                .icmp(IntCC::UnsignedLessThanOrEqual, pixel_stride_i32, bpp_i32);
        ok = self.fb.ins().band(ok, c_pstride);
        let unc = self.fb.ins().band_imm_u(chroma_flags, 0x80u8 as i64);
        let c_unc = self.fb.ins().icmp_imm_u(IntCC::Equal, unc, 0);
        ok = self.fb.ins().band(ok, c_unc);
        let c_vt = self.fb.ins().icmp_imm_u(IntCC::Equal, view_type, 1);
        ok = self.fb.ins().band(ok, c_vt);
        let c_fmt = self.fb.ins().icmp_imm_u(IntCC::Equal, format_i32, 83);
        ok = self.fb.ins().band(ok, c_fmt);
        let c_bpp = self.fb.ins().icmp_imm_u(IntCC::Equal, bpp_i32, 4);
        ok = self.fb.ins().band(ok, c_bpp);
        let sw_z = self.fb.ins().icmp_imm_u(IntCC::Equal, swiz_u32, 0);
        let sw_id = self
            .fb
            .ins()
            .icmp_imm_u(IntCC::Equal, swiz_u32, 0x0605_0403i64);
        let sw_ok = self.fb.ins().bor(sw_z, sw_id);
        ok = self.fb.ins().band(ok, sw_ok);
        let c_min = self.fb.ins().icmp_imm_u(IntCC::Equal, min_f, 0);
        ok = self.fb.ins().band(ok, c_min);
        let c_mag = self.fb.ins().icmp_imm_u(IntCC::Equal, mag_f, 0);
        ok = self.fb.ins().band(ok, c_mag);
        let c_mip = self.fb.ins().icmp_imm_u(IntCC::Equal, mip_m, 0);
        ok = self.fb.ins().band(ok, c_mip);
        let c_au = self.fb.ins().icmp_imm_u(IntCC::Equal, au, 2);
        ok = self.fb.ins().band(ok, c_au);
        let c_av = self.fb.ins().icmp_imm_u(IntCC::Equal, av, 2);
        ok = self.fb.ins().band(ok, c_av);
        let c_un = self.fb.ins().icmp_imm_u(IntCC::Equal, unnorm, 0);
        ok = self.fb.ins().band(ok, c_un);
        let c_samp = self
            .fb
            .ins()
            .icmp_imm_u(IntCC::UnsignedLessThanOrEqual, samples_i32, 1);
        ok = self.fb.ins().band(ok, c_samp);
        let c_yc = self.fb.ins().icmp_imm_u(IntCC::Equal, ycbcr_en, 0);
        ok = self.fb.ins().band(ok, c_yc);
        let c_w = self.fb.ins().icmp_imm_u(IntCC::SignedGreaterThan, width, 0);
        ok = self.fb.ins().band(ok, c_w);
        let c_h = self
            .fb
            .ins()
            .icmp_imm_u(IntCC::SignedGreaterThan, height, 0);
        ok = self.fb.ins().band(ok, c_h);
        let c_bm = self.fb.ins().icmp_imm_u(IntCC::Equal, base_mip, 0);
        ok = self.fb.ins().band(ok, c_bm);

        let fast_blk = self.fb.create_block();
        let slow_blk = self.fb.create_block();
        let join_blk = self.fb.create_block();
        for _ in 0..4 {
            self.fb.append_block_param(join_blk, types::F32X4);
        }

        self.fb.ins().brif(ok, fast_blk, &[], slow_blk, &[]);

        // Inline SIMD fast path for NEAREST + CLAMP_TO_EDGE RG16F mip pyramid!
        self.fb.switch_to_block(fast_blk);
        self.maybe_seal(fast_blk);
        {
            #[cfg(feature = "workload-hist")]
            {
                self.fb
                    .ins()
                    .call(self.math.hist_inline_sample, &[img_ptr, samp_ptr, flags_v]);
            }
            let one_i = self.fb.ins().iconst(types::I32, 1);
            let mip_cnt = self.fb.ins().umax(mip_count_raw, one_i);
            let max_mip_idx = self.fb.ins().iadd_imm_u(mip_cnt, -1);
            let max_mip_f = self.fb.ins().fcvt_from_uint(types::F32, max_mip_idx);
            let zero_f = self.fb.ins().f32const(0.0);
            let min_lod_c = self.fb.ins().fmax(min_lod_s, zero_f);
            let max_lod_0 = self.fb.ins().fmin(max_lod_s, max_mip_f);
            let max_lod_c = self.fb.ins().fmax(max_lod_0, min_lod_c);
            let min_clamped = self.fb.ins().fmin(min_lod_c, max_lod_c);

            // Vulkan §16.7.1: explicit Lod sets lambda_base = Lod, then adds
            // clamp(sampler.mipLodBias, -maxSamplerLodBias, +maxSamplerLodBias) (NaN -> 0).
            let is_bias_nan = self
                .fb
                .ins()
                .fcmp(FloatCC::NotEqual, lod_bias_s, lod_bias_s);
            let finite_bias = self.fb.ins().select(is_bias_nan, zero_f, lod_bias_s);
            let max_bias_f = self
                .fb
                .ins()
                .f32const(vrooom_tex::texture::MAX_SAMPLER_LOD_BIAS);
            let neg_max_bias_f = self
                .fb
                .ins()
                .f32const(-vrooom_tex::texture::MAX_SAMPLER_LOD_BIAS);
            let clamped_bias_hi = self.fb.ins().fmin(finite_bias, max_bias_f);
            let clamped_bias_s = self.fb.ins().fmax(clamped_bias_hi, neg_max_bias_f);
            let lod_bias_v = self.fb.ins().splat(types::F32X4, clamped_bias_s);
            let min_cl_v = self.fb.ins().splat(types::F32X4, min_clamped);
            let max_l_v = self.fb.ins().splat(types::F32X4, max_lod_c);
            let biased = self.fb.ins().fadd(lod_v, lod_bias_v);
            let cl_lo = self.fb.ins().fmax(biased, min_cl_v);
            let clamped = self.fb.ins().fmin(cl_lo, max_l_v);
            let half_v = self.splat_f32(0.5);
            let cl_p5 = self.fb.ins().fadd(clamped, half_v);
            let c_ceil = self.fb.ins().ceil(cl_p5);
            let c_int = self.fb.ins().fcvt_to_sint_sat(types::I32X4, c_ceil);
            let one_v = self.splat_i32(1);
            let zero_v = self.splat_i32(0);
            let max_mip_v = self.fb.ins().splat(types::I32X4, max_mip_idx);
            let rel_raw = self.fb.ins().isub(c_int, one_v);
            let rel_lo = self.fb.ins().smax(rel_raw, zero_v);
            let rel_mip = self.fb.ins().smin(rel_lo, max_mip_v);
            let base_mip_v = self.fb.ins().splat(types::I32X4, base_mip);
            let c15_v = self.splat_i32(15);
            let abs_sum = self.fb.ins().iadd(base_mip_v, rel_mip);
            let abs_mip_v = self.fb.ins().umin(abs_sum, c15_v);

            let bl64 = self.fb.ins().uextend(types::I64, base_layer);
            let layer_off = self.fb.ins().imul(bl64, layer_stride);
            let layer_hi = self.fb.ins().umulhi(bl64, layer_stride);
            let layer_no_wrap = self.fb.ins().icmp_imm_u(IntCC::Equal, layer_hi, 0);
            let zero_i32 = self.fb.ins().iconst(types::I32, 0);
            let mf = MemFlagsData::trusted();

            // Fast path when all 4 lanes of the 2×2 quad select the same mip level (~99% of
            // SSAO pyramid queries): 4-wide SIMD coord/clamp math, 1 mip header load, 1 bounds
            // check, and 4 straight-line branchless texel loads.
            let am0 = self.fb.ins().extractlane(abs_mip_v, 0);
            let am0_splat = self.fb.ins().splat(types::I32X4, am0);
            let diff_mip = self.fb.ins().icmp(IntCC::NotEqual, abs_mip_v, am0_splat);
            let any_diff = self.fb.ins().vany_true(diff_mip);
            let uni_blk = self.fb.create_block();
            let uni_ld_blk = self.fb.create_block();
            let div_blk = self.fb.create_block();
            let vec_join = self.fb.create_block();
            self.fb.append_block_param(vec_join, types::I32X4);
            self.fb.ins().brif(any_diff, div_blk, &[], uni_blk, &[]);

            self.fb.switch_to_block(uni_blk);
            self.maybe_seal(uni_blk);
            let mw0 = self.emit_mip_dim_i32(width, am0);
            let mh0 = self.emit_mip_dim_i32(height, am0);
            let zero_u64 = self.fb.ins().iconst(types::I64, 0);
            let is_m0_0 = self.fb.ins().icmp_imm_u(IntCC::Equal, am0, 0);
            let am0_safe = self.fb.ins().umax(am0, one_i);
            let am0_idx = self.fb.ins().iadd_imm_u(am0_safe, -1);
            let am0_idx64 = self.fb.ins().uextend(types::I64, am0_idx);
            let mo_sh0 = self.fb.ins().ishl_imm_u(am0_idx64, 2);
            let mo_ptr0 = self.fb.ins().iadd(img_ptr, mo_sh0);
            let mip_off0_div64 = self.fb.ins().load(
                types::I32,
                ro,
                mo_ptr0,
                offset_of!(DescriptorImageBinding, aux) as i32,
            );
            let mip_off0_u64 = self.fb.ins().uextend(types::I64, mip_off0_div64);
            let mip_off0_nz = self.fb.ins().ishl_imm_u(mip_off0_u64, 6);
            let mip_off0 = self.fb.ins().select(is_m0_0, zero_u64, mip_off0_nz);
            let mw0_64 = self.fb.ins().uextend(types::I64, mw0);
            let row_bytes0 = self.fb.ins().ishl_imm_u(mw0_64, 2);
            let rb0_p63 = self.fb.ins().iadd_imm_u(row_bytes0, 63);
            let canon_stride0 = self.fb.ins().band_imm_u(rb0_p63, !63i64);
            let stride0 = self
                .fb
                .ins()
                .select(is_m0_0, mip0_stride_u64, canon_stride0);
            let plane_off0 = self.fb.ins().iadd(layer_off, mip_off0);
            let max_y0 = self.fb.ins().iadd_imm_u(mh0, -1);
            let max_y0_64 = self.fb.ins().uextend(types::I64, max_y0);
            let last_row_off = self.fb.ins().imul(max_y0_64, stride0);
            let plane_span = self.fb.ins().iadd(last_row_off, row_bytes0);
            let plane_end = self.fb.ins().iadd(plane_off0, plane_span);
            let b_ok0 =
                self.fb
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, plane_off0, layer_off);
            let b_ok_sp =
                self.fb
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, plane_span, last_row_off);
            let b_ok_pe = self
                .fb
                .ins()
                .icmp(IntCC::UnsignedLessThanOrEqual, plane_off0, plane_end);
            let b_ok1 = self
                .fb
                .ins()
                .icmp(IntCC::UnsignedLessThanOrEqual, plane_end, size_u64);
            let b_a = self.fb.ins().band(layer_no_wrap, b_ok0);
            let b_b = self.fb.ins().band(b_ok_sp, b_ok_pe);
            let b_c = self.fb.ins().band(b_a, b_b);
            let plane_in_bounds = self.fb.ins().band(b_c, b_ok1);
            self.fb
                .ins()
                .brif(plane_in_bounds, uni_ld_blk, &[], div_blk, &[]);

            self.fb.switch_to_block(uni_ld_blk);
            self.maybe_seal(uni_ld_blk);
            {
                let mw0_f = self.fb.ins().fcvt_from_uint(types::F32, mw0);
                let mh0_f = self.fb.ins().fcvt_from_uint(types::F32, mh0);
                let mw0_fv = self.fb.ins().splat(types::F32X4, mw0_f);
                let mh0_fv = self.fb.ins().splat(types::F32X4, mh0_f);
                let mu_v = self.fb.ins().fmul(u_v, mw0_fv);
                let mv_v = self.fb.ins().fmul(v_v, mh0_fv);
                let fx_v = self.fb.ins().floor(mu_v);
                let fy_v = self.fb.ins().floor(mv_v);
                let ix_v = self.fb.ins().fcvt_to_sint_sat(types::I32X4, fx_v);
                let iy_v = self.fb.ins().fcvt_to_sint_sat(types::I32X4, fy_v);
                let max_x0 = self.fb.ins().iadd_imm_u(mw0, -1);
                let max_x0_v = self.fb.ins().splat(types::I32X4, max_x0);
                let max_y0_v = self.fb.ins().splat(types::I32X4, max_y0);
                let cx_lo = self.fb.ins().smax(ix_v, zero_v);
                let cy_lo = self.fb.ins().smax(iy_v, zero_v);
                let cx_v = self.fb.ins().smin(cx_lo, max_x0_v);
                let cy_v = self.fb.ins().smin(cy_lo, max_y0_v);
                let plane_ptr = self.fb.ins().iadd(ptr, plane_off0);
                let mut u_raw = self.zero_vec(types::I32X4);
                for lane in 0..4u8 {
                    let cx = self.fb.ins().extractlane(cx_v, lane);
                    let cy = self.fb.ins().extractlane(cy_v, lane);
                    let cx64 = self.fb.ins().uextend(types::I64, cx);
                    let cy64 = self.fb.ins().uextend(types::I64, cy);
                    let r_off = self.fb.ins().imul(cy64, stride0);
                    let c_off = self.fb.ins().ishl_imm_u(cx64, 2);
                    let off = self.fb.ins().iadd(r_off, c_off);
                    let addr = self.fb.ins().iadd(plane_ptr, off);
                    let word = self.fb.ins().load(types::I32, mf, addr, 0);
                    u_raw = self.fb.ins().insertlane(u_raw, word, lane);
                }
                self.fb.ins().jump(vec_join, &[u_raw.into()]);
            }

            self.fb.switch_to_block(div_blk);
            self.maybe_seal(div_blk);
            {
                let mut div_raw = self.zero_vec(types::I32X4);
                for lane in 0..4u8 {
                    let am = self.fb.ins().extractlane(abs_mip_v, lane);
                    let mw = self.emit_mip_dim_i32(width, am);
                    let mh = self.emit_mip_dim_i32(height, am);
                    let mw_f = self.fb.ins().fcvt_from_uint(types::F32, mw);
                    let mh_f = self.fb.ins().fcvt_from_uint(types::F32, mh);
                    let lu = self.fb.ins().extractlane(u_v, lane);
                    let lv = self.fb.ins().extractlane(v_v, lane);
                    let mu = self.fb.ins().fmul(lu, mw_f);
                    let mv = self.fb.ins().fmul(lv, mh_f);
                    let fx = self.fb.ins().floor(mu);
                    let fy = self.fb.ins().floor(mv);
                    let ix = self.fb.ins().fcvt_to_sint_sat(types::I32, fx);
                    let iy = self.fb.ins().fcvt_to_sint_sat(types::I32, fy);
                    let max_x = self.fb.ins().iadd_imm_u(mw, -1);
                    let max_y = self.fb.ins().iadd_imm_u(mh, -1);
                    let ix_lo = self.fb.ins().smax(ix, zero_i32);
                    let iy_lo = self.fb.ins().smax(iy, zero_i32);
                    let cx = self.fb.ins().smin(ix_lo, max_x);
                    let cy = self.fb.ins().smin(iy_lo, max_y);

                    let zero_u64 = self.fb.ins().iconst(types::I64, 0);
                    let is_m0 = self.fb.ins().icmp_imm_u(IntCC::Equal, am, 0);
                    let am_safe = self.fb.ins().umax(am, one_i);
                    let am_idx = self.fb.ins().iadd_imm_u(am_safe, -1);
                    let am_idx64 = self.fb.ins().uextend(types::I64, am_idx);
                    let mo_sh = self.fb.ins().ishl_imm_u(am_idx64, 2);
                    let mo_ptr = self.fb.ins().iadd(img_ptr, mo_sh);
                    let mip_off_div64 = self.fb.ins().load(
                        types::I32,
                        ro,
                        mo_ptr,
                        offset_of!(DescriptorImageBinding, aux) as i32,
                    );
                    let mip_off_u64 = self.fb.ins().uextend(types::I64, mip_off_div64);
                    let mip_off_nz = self.fb.ins().ishl_imm_u(mip_off_u64, 6);
                    let mip_off = self.fb.ins().select(is_m0, zero_u64, mip_off_nz);
                    let mw_64 = self.fb.ins().uextend(types::I64, mw);
                    let rb_div = self.fb.ins().ishl_imm_u(mw_64, 2);
                    let rb_p63 = self.fb.ins().iadd_imm_u(rb_div, 63);
                    let canon_stride = self.fb.ins().band_imm_u(rb_p63, !63i64);
                    let stride = self.fb.ins().select(is_m0, mip0_stride_u64, canon_stride);
                    let cy64 = self.fb.ins().uextend(types::I64, cy);
                    let cx64 = self.fb.ins().uextend(types::I64, cx);
                    let row_off = self.fb.ins().imul(cy64, stride);
                    let col_off = self.fb.ins().ishl_imm_u(cx64, 2);
                    let p0 = self.fb.ins().iadd(layer_off, mip_off);
                    let nw0 = self
                        .fb
                        .ins()
                        .icmp(IntCC::UnsignedGreaterThanOrEqual, p0, layer_off);
                    let p1 = self.fb.ins().iadd(p0, row_off);
                    let nw1 = self
                        .fb
                        .ins()
                        .icmp(IntCC::UnsignedGreaterThanOrEqual, p1, p0);
                    let off = self.fb.ins().iadd(p1, col_off);
                    let nw2 = self
                        .fb
                        .ins()
                        .icmp(IntCC::UnsignedGreaterThanOrEqual, off, p1);
                    let end = self.fb.ins().iadd_imm_u(off, 4);
                    let nw3 = self
                        .fb
                        .ins()
                        .icmp(IntCC::UnsignedGreaterThanOrEqual, end, off);
                    let in_sz = self
                        .fb
                        .ins()
                        .icmp(IntCC::UnsignedLessThanOrEqual, end, size_u64);
                    let ok_a = self.fb.ins().band(layer_no_wrap, nw0);
                    let ok_b = self.fb.ins().band(nw1, nw2);
                    let ok_c = self.fb.ins().band(nw3, in_sz);
                    let ok_ab = self.fb.ins().band(ok_a, ok_b);
                    let in_b = self.fb.ins().band(ok_ab, ok_c);

                    let ld_blk = self.fb.create_block();
                    let oob_blk = self.fb.create_block();
                    let l_join = self.fb.create_block();
                    self.fb.append_block_param(l_join, types::I32);
                    self.fb.ins().brif(in_b, ld_blk, &[], oob_blk, &[]);

                    self.fb.switch_to_block(ld_blk);
                    self.maybe_seal(ld_blk);
                    let addr = self.fb.ins().iadd(ptr, off);
                    let word = self.fb.ins().load(types::I32, mf, addr, 0);
                    self.fb.ins().jump(l_join, &[word.into()]);

                    self.fb.switch_to_block(oob_blk);
                    self.maybe_seal(oob_blk);
                    self.fb.ins().jump(l_join, &[zero_i32.into()]);

                    self.fb.switch_to_block(l_join);
                    self.maybe_seal(l_join);
                    let w = self.fb.block_params(l_join)[0];
                    div_raw = self.fb.ins().insertlane(div_raw, w, lane);
                }
                self.fb.ins().jump(vec_join, &[div_raw.into()]);
            }

            self.fb.switch_to_block(vec_join);
            self.maybe_seal(vec_join);
            let raw_vec = self.fb.block_params(vec_join)[0];
            let m16 = self.splat_i32(0xFFFF);
            let lo = self.fb.ins().band(raw_vec, m16);
            let hi = self.fb.ins().ushr_imm_u(raw_vec, 16);
            let r = self.emit_f16x4_to_f32x4(lo);
            let g = self.emit_f16x4_to_f32x4(hi);
            let z = self.splat_f32(0.0);
            let one = self.splat_f32(1.0);
            self.fb
                .ins()
                .jump(join_blk, &[r.into(), g.into(), z.into(), one.into()]);
        }

        // Cold fallback: call specialized `site_fns` or `sample_2d`.
        self.fb.switch_to_block(slow_blk);
        self.maybe_seal(slow_blk);
        {
            let u4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 0);
            let v4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 16);
            let extra4_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 32);
            let out_ptr = self
                .fb
                .ins()
                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 64);
            let mf = MemFlagsData::new();
            self.fb.ins().store(mf, u_v, u4_ptr, 0);
            self.fb.ins().store(mf, v_v, v4_ptr, 0);
            self.fb.ins().store(mf, lod_v, extra4_ptr, 0);
            let img_sb_v = self.emit_sb_i32(img_set, img_binding, None);
            let samp_sb_v = self.emit_sb_i32(samp_set, samp_binding, None);
            let args = [
                self.desc_table_ptr,
                img_sb_v,
                samp_sb_v,
                u4_ptr,
                v4_ptr,
                extra4_ptr,
                flags_v,
                out_ptr,
            ];
            let site_desc = SampleSiteDesc {
                img_set: img_set as u8,
                img_binding,
                samp_set: samp_set as u8,
                samp_binding,
                is_explicit_lod: true,
                is_dref: false,
                is_arrayed: false,
                has_bias: false,
                has_offset: false,
                has_grad: false,
                has_min_lod: false,
                dim_kind,
            };
            if let Some(site_id) = self.register_sample_site(site_desc) {
                let fn_off = (offset_of!(DescriptorTable, site_fns)
                    + site_id * core::mem::size_of::<usize>()) as i32;
                let fn_ptr = self
                    .fb
                    .ins()
                    .load(self.ptr_ty, ro, self.desc_table_ptr, fn_off);
                self.fb
                    .ins()
                    .call_indirect(self.math.sample_2d_sig, fn_ptr, &args);
            } else {
                self.fb.ins().call(self.math.sample_2d, &args);
            }
            let c0 = self.fb.ins().load(types::F32X4, mf, out_ptr, 0);
            let c1 = self.fb.ins().load(types::F32X4, mf, out_ptr, 16);
            let c2 = self.fb.ins().load(types::F32X4, mf, out_ptr, 32);
            let c3 = self.fb.ins().load(types::F32X4, mf, out_ptr, 48);
            self.fb
                .ins()
                .jump(join_blk, &[c0.into(), c1.into(), c2.into(), c3.into()]);
        }

        self.fb.switch_to_block(join_blk);
        self.maybe_seal(join_blk);
        let params = self.fb.block_params(join_blk);
        let n = comp_tys.len().min(4);
        Some(params[..n].to_vec())
    }

    pub(super) fn emit_image_query_samples(
        &mut self,
        inst: &SpirvInst,
    ) -> Result<(), CompileError> {
        let (rt, rid) = self.inst_result_pair(inst)?;
        let ops = &inst.operands;
        let (set, binding, arr_elem, dyn_binding) = match self.resolve_resource(ops[2])? {
            ResourceVal::Image {
                set,
                binding,
                arr_elem,
                dyn_binding,
                ..
            } => (set, binding, arr_elem, dyn_binding),
            ResourceVal::SampledImage {
                img_set,
                img_binding,
                img_arr_elem,
                img_dyn_binding,
                ..
            } => (img_set, img_binding, img_arr_elem, img_dyn_binding),
            _ => {
                return Err(CompileError::Unsupported(
                    "OpImageQuerySamples operand is not an image".into(),
                ))
            }
        };
        if self.is_db_set(set) {
            let s_v = if dyn_binding.is_some() {
                let mut out_v = self.splat_i32(0);
                for lane in 0..4u8 {
                    let img_ptr =
                        self.emit_any_img_ptr_lane(set, binding, arr_elem, dyn_binding, lane);
                    let call = self
                        .fb
                        .ins()
                        .call(self.math.image_query_samples_db, &[img_ptr]);
                    let s = self.fb.inst_results(call)[0];
                    out_v = self.fb.ins().insertlane(out_v, s, lane);
                }
                out_v
            } else {
                let img_ptr = self.emit_any_img_ptr_static(set, binding, arr_elem);
                let call = self
                    .fb
                    .ins()
                    .call(self.math.image_query_samples_db, &[img_ptr]);
                let s = self.fb.inst_results(call)[0];
                self.fb.ins().splat(types::I32X4, s)
            };
            self.define_ssa(rid, rt, SimdVal::Scalar(s_v));
            return Ok(());
        }
        if dyn_binding.is_none() && (set as usize) < MAX_DESCRIPTOR_SETS {
            let ro = MemFlagsData::trusted().with_readonly().with_can_move();
            let (img_ptr, valid) = self.emit_static_img_ptr(set, binding);
            let raw = self.fb.ins().uload8(
                types::I32,
                ro,
                img_ptr,
                offset_of!(DescriptorImageBinding, samples) as i32,
            );
            let one = self.fb.ins().iconst(types::I32, 1);
            let clamped = self.fb.ins().umax(raw, one);
            let zero = self.fb.ins().iconst(types::I32, 0);
            let s = self.fb.ins().select(valid, clamped, zero);
            let s_v = self.fb.ins().splat(types::I32X4, s);
            self.define_ssa(rid, rt, SimdVal::Scalar(s_v));
            return Ok(());
        }
        let s_v = if dyn_binding.is_some() {
            let sb4 = self.emit_sb_i32x4(set, binding, dyn_binding);
            let mut out_v = self.splat_i32(0);
            for lane in 0..4u8 {
                let sb_s = self.fb.ins().extractlane(sb4, lane);
                let call = self
                    .fb
                    .ins()
                    .call(self.math.image_query_samples, &[self.desc_table_ptr, sb_s]);
                let s = self.fb.inst_results(call)[0];
                out_v = self.fb.ins().insertlane(out_v, s, lane);
            }
            out_v
        } else {
            let img_sb_v = self.emit_sb_i32(set, binding, None);
            let call = self.fb.ins().call(
                self.math.image_query_samples,
                &[self.desc_table_ptr, img_sb_v],
            );
            let s = self.fb.inst_results(call)[0];
            self.fb.ins().splat(types::I32X4, s)
        };
        self.define_ssa(rid, rt, SimdVal::Scalar(s_v));
        Ok(())
    }

    pub(super) fn emit_image_query_size(
        &mut self,
        inst: &SpirvInst,
        has_lod: bool,
        levels_only: bool,
    ) -> Result<(), CompileError> {
        let (rt, rid) = self.inst_result_pair(inst)?;
        let ops = &inst.operands;
        let (set, binding, arr_elem, dyn_binding) = match self.resolve_resource(ops[2])? {
            ResourceVal::Image {
                set,
                binding,
                arr_elem,
                dyn_binding,
                ..
            } => (set, binding, arr_elem, dyn_binding),
            ResourceVal::SampledImage {
                img_set,
                img_binding,
                img_arr_elem,
                img_dyn_binding,
                ..
            } => (img_set, img_binding, img_arr_elem, img_dyn_binding),
            _ => {
                return Err(CompileError::Unsupported(
                    "OpImageQuerySize operand is not an image".into(),
                ))
            }
        };

        let is_db_op = self.is_db_set(set);
        // Fast zero-FFI LICM-hoistable inline path for static (set, binding) with no or constant lod.
        let const_lod_opt = if !has_lod {
            Some(0i32)
        } else {
            self.const_u32(ops[3]).map(|u| u as i32)
        };
        if !is_db_op
            && dyn_binding.is_none()
            && (set as usize) < MAX_DESCRIPTOR_SETS
            && (levels_only || const_lod_opt.is_some())
        {
            let ro = MemFlagsData::trusted().with_readonly().with_can_move();
            let (img_ptr, valid) = self.emit_static_img_ptr(set, binding);
            let zero = self.fb.ins().iconst(types::I32, 0);
            let one = self.fb.ins().iconst(types::I32, 1);
            let mip_cnt_raw = self.fb.ins().uload8(
                types::I32,
                ro,
                img_ptr,
                offset_of!(DescriptorImageBinding, mip_count) as i32,
            );
            let mip_cnt = self.fb.ins().umax(mip_cnt_raw, one);
            if levels_only {
                let res = self.fb.ins().select(valid, mip_cnt, zero);
                let mips_v = self.fb.ins().splat(types::I32X4, res);
                self.define_ssa(rid, rt, SimdVal::Scalar(mips_v));
                return Ok(());
            }
            let lod_raw = const_lod_opt.unwrap_or(0);
            let lod_ok = if lod_raw < 0 {
                self.fb.ins().iconst(types::I8, 0)
            } else {
                let lod_v = self.fb.ins().iconst(types::I32, lod_raw as i64);
                self.fb.ins().icmp(IntCC::UnsignedLessThan, lod_v, mip_cnt)
            };
            let eff_valid = self.fb.ins().band(valid, lod_ok);
            let lod_c = lod_raw.max(0) as u32;
            let lod_v = self.fb.ins().iconst(types::I32, lod_c as i64);
            let max_mip_idx = self.fb.ins().iadd_imm_u(mip_cnt, -1);
            let clamped_lod = self.fb.ins().umin(lod_v, max_mip_idx);
            let base_mip = self.fb.ins().uload8(
                types::I32,
                ro,
                img_ptr,
                offset_of!(DescriptorImageBinding, base_mip) as i32,
            );
            let abs_mip = self.fb.ins().iadd(base_mip, clamped_lod);
            let width = self.fb.ins().load(
                types::I32,
                ro,
                img_ptr,
                offset_of!(DescriptorImageBinding, width) as i32,
            );
            let w_dim = self.emit_mip_dim_i32(width, abs_mip);
            let w = self.fb.ins().select(eff_valid, w_dim, zero);
            let n = self.type_component_types(rt).len();
            if n == 1 {
                let w_v = self.fb.ins().splat(types::I32X4, w);
                self.define_ssa(rid, rt, SimdVal::Scalar(w_v));
                return Ok(());
            }
            let view_type = self.fb.ins().uload8(
                types::I32,
                ro,
                img_ptr,
                offset_of!(DescriptorImageBinding, view_type) as i32,
            );
            let height = self.fb.ins().load(
                types::I32,
                ro,
                img_ptr,
                offset_of!(DescriptorImageBinding, height) as i32,
            );
            let layer_cnt_raw = self.fb.ins().uload16(
                types::I32,
                ro,
                img_ptr,
                offset_of!(DescriptorImageBinding, layer_count) as i32,
            );
            let layer_cnt = self.fb.ins().umax(layer_cnt_raw, one);
            let h_mip = self.emit_mip_dim_i32(height, abs_mip);
            let is_1d_arr = self.fb.ins().icmp_imm_u(IntCC::Equal, view_type, 4);
            let h_raw = self.fb.ins().select(is_1d_arr, layer_cnt, h_mip);
            let h = self.fb.ins().select(eff_valid, h_raw, zero);
            let w_v = self.fb.ins().splat(types::I32X4, w);
            let h_v = self.fb.ins().splat(types::I32X4, h);
            if n == 2 {
                self.define_ssa(rid, rt, SimdVal::Vector(vec![w_v, h_v]));
                return Ok(());
            }
            let depth = self.fb.ins().load(
                types::I32,
                ro,
                img_ptr,
                offset_of!(DescriptorImageBinding, depth) as i32,
            );
            let d_mip = self.emit_mip_dim_i32(depth, abs_mip);
            let is_3d = self.fb.ins().icmp_imm_u(IntCC::Equal, view_type, 2);
            let is_cube_arr = self.fb.ins().icmp_imm_u(IntCC::Equal, view_type, 6);
            let six = self.fb.ins().iconst(types::I32, 6);
            let cube_cnt_raw = self.fb.ins().udiv(layer_cnt_raw, six);
            let cube_cnt = self.fb.ins().umax(cube_cnt_raw, one);
            let non_3d = self.fb.ins().select(is_cube_arr, cube_cnt, layer_cnt);
            let d_raw = self.fb.ins().select(is_3d, d_mip, non_3d);
            let d = self.fb.ins().select(eff_valid, d_raw, zero);
            let l_v = self.fb.ins().splat(types::I32X4, d);
            self.define_ssa(rid, rt, SimdVal::Vector(vec![w_v, h_v, l_v]));
            return Ok(());
        }

        let out_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 48);

        if has_lod || dyn_binding.is_some() {
            let lod_v = if has_lod {
                self.eval_val(ops[3])?.as_scalar()?
            } else {
                self.splat_i32(0)
            };
            let sb4 = (!is_db_op).then(|| self.emit_sb_i32x4(set, binding, dyn_binding));
            let mut w_v = self.splat_i32(0);
            let mut h_v = self.splat_i32(0);
            let mut l_v = self.splat_i32(0);
            let mut m_v = self.splat_i32(0);
            for lane in 0..4u8 {
                let lod_s = self.fb.ins().extractlane(lod_v, lane);
                if is_db_op {
                    let img_ptr =
                        self.emit_any_img_ptr_lane(set, binding, arr_elem, dyn_binding, lane);
                    self.fb
                        .ins()
                        .call(self.math.image_query_size_db, &[img_ptr, lod_s, out_ptr]);
                } else {
                    let sb_s = self.fb.ins().extractlane(sb4.unwrap(), lane);
                    self.fb.ins().call(
                        self.math.image_query_size,
                        &[self.desc_table_ptr, sb_s, lod_s, out_ptr],
                    );
                }
                if levels_only {
                    let mips = self
                        .fb
                        .ins()
                        .load(types::I32, MemFlagsData::new(), out_ptr, 12);
                    m_v = self.fb.ins().insertlane(m_v, mips, lane);
                } else {
                    let w = self
                        .fb
                        .ins()
                        .load(types::I32, MemFlagsData::new(), out_ptr, 0);
                    let h = self
                        .fb
                        .ins()
                        .load(types::I32, MemFlagsData::new(), out_ptr, 4);
                    let d = self
                        .fb
                        .ins()
                        .load(types::I32, MemFlagsData::new(), out_ptr, 8);
                    w_v = self.fb.ins().insertlane(w_v, w, lane);
                    h_v = self.fb.ins().insertlane(h_v, h, lane);
                    l_v = self.fb.ins().insertlane(l_v, d, lane);
                }
            }
            if levels_only {
                self.define_ssa(rid, rt, SimdVal::Scalar(m_v));
            } else {
                let n = self.type_component_types(rt).len();
                let val = match n {
                    1 => SimdVal::Scalar(w_v),
                    2 => SimdVal::Vector(vec![w_v, h_v]),
                    _ => SimdVal::Vector(vec![w_v, h_v, l_v]),
                };
                self.define_ssa(rid, rt, val);
            }
            return Ok(());
        }

        let zero = self.fb.ins().iconst(types::I32, 0);
        if is_db_op {
            let img_ptr = self.emit_any_img_ptr_static(set, binding, arr_elem);
            self.fb
                .ins()
                .call(self.math.image_query_size_db, &[img_ptr, zero, out_ptr]);
        } else {
            let img_sb_v = self.emit_sb_i32(set, binding, None);
            self.fb.ins().call(
                self.math.image_query_size,
                &[self.desc_table_ptr, img_sb_v, zero, out_ptr],
            );
        }
        if levels_only {
            let mips = self
                .fb
                .ins()
                .load(types::I32, MemFlagsData::new(), out_ptr, 12);
            let mips_v = self.fb.ins().splat(types::I32X4, mips);
            self.define_ssa(rid, rt, SimdVal::Scalar(mips_v));
        } else {
            let w = self
                .fb
                .ins()
                .load(types::I32, MemFlagsData::new(), out_ptr, 0);
            let h = self
                .fb
                .ins()
                .load(types::I32, MemFlagsData::new(), out_ptr, 4);
            let d = self
                .fb
                .ins()
                .load(types::I32, MemFlagsData::new(), out_ptr, 8);
            let w_v = self.fb.ins().splat(types::I32X4, w);
            let h_v = self.fb.ins().splat(types::I32X4, h);
            let l_v = self.fb.ins().splat(types::I32X4, d);
            let n = self.type_component_types(rt).len();
            let val = match n {
                1 => SimdVal::Scalar(w_v),
                2 => SimdVal::Vector(vec![w_v, h_v]),
                _ => SimdVal::Vector(vec![w_v, h_v, l_v]),
            };
            self.define_ssa(rid, rt, val);
        }
        Ok(())
    }

    pub(super) fn emit_array_length(&mut self, inst: &SpirvInst) -> Result<(), CompileError> {
        let (rt, rid) = self.inst_result_pair(inst)?;
        let ptr = self.resolve_ptr(inst.operands[2])?;
        let member_idx = inst.operands[3] as usize;
        let (set, binding, arr_elem, dyn_binding, pointee_ty) = match ptr {
            PtrVal::Buffer {
                set,
                binding,
                arr_elem,
                dyn_binding,
                pointee_ty,
                ..
            } => (set, binding, arr_elem, dyn_binding, pointee_ty),
            _ => {
                return Err(CompileError::Unsupported(
                    "OpArrayLength requires a Buffer struct pointer".into(),
                ))
            }
        };
        let (member_off, elem_stride) = match self.spv.types.get(&pointee_ty) {
            Some(SpirvType::Struct {
                member_tys,
                member_offsets,
                ..
            }) => {
                let off = member_offsets.get(member_idx).copied().unwrap_or(0) as u64;
                let stride = match member_tys
                    .get(member_idx)
                    .and_then(|t| self.spv.types.get(t))
                {
                    Some(SpirvType::RuntimeArray { elem_ty, stride }) => {
                        if *stride != 0 {
                            *stride as u64
                        } else {
                            self.spv.type_byte_size(*elem_ty).max(4) as u64
                        }
                    }
                    _ => 4,
                };
                (off, stride)
            }
            _ => (0, 4),
        };
        let off_c = self.fb.ins().iconst(types::I64, member_off as i64);
        let zero64 = self.fb.ins().iconst(types::I64, 0);
        let len_v = if let Some(dv) = dyn_binding {
            let b_v = self.fb.use_var(dv);
            let mut out_v = self.splat_i32(0);
            for lane in 0..4u8 {
                let b_lane = self.fb.ins().extractlane(b_v, lane);
                let (_base_ptr, size_u64) =
                    self.load_buffer_base_and_size_for_binding_idx(set, binding, b_lane);
                let has_tail = self
                    .fb
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThan, size_u64, off_c);
                let diff = self.fb.ins().isub(size_u64, off_c);
                let avail = self.fb.ins().select(has_tail, diff, zero64);
                let len_u64 = self.fb.ins().udiv_imm_u(avail, elem_stride as i64);
                let len_i32 = self.fb.ins().ireduce(types::I32, len_u64);
                out_v = self.fb.ins().insertlane(out_v, len_i32, lane);
            }
            out_v
        } else {
            let (_base_ptr, size_u64) =
                self.load_buffer_base_and_size_elem(set, binding, arr_elem, None);
            let has_tail = self
                .fb
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, size_u64, off_c);
            let diff = self.fb.ins().isub(size_u64, off_c);
            let avail = self.fb.ins().select(has_tail, diff, zero64);
            let len_u64 = self.fb.ins().udiv_imm_u(avail, elem_stride as i64);
            let len_i32 = self.fb.ins().ireduce(types::I32, len_u64);
            self.fb.ins().splat(types::I32X4, len_i32)
        };
        self.define_ssa(rid, rt, SimdVal::Scalar(len_v));
        Ok(())
    }

    pub(super) fn emit_image_texel_pointer(
        &mut self,
        inst: &SpirvInst,
    ) -> Result<(), CompileError> {
        let (rt, rid) = self.inst_result_pair(inst)?;
        let ops = &inst.operands;
        let (set, binding, arr_elem, dyn_binding, image_ty) = match self.resolve_ptr(ops[2]) {
            Ok(PtrVal::UniformConstant {
                set,
                binding,
                arr_elem,
                dyn_binding,
                pointee_ty,
            }) => (set, binding, arr_elem, dyn_binding, pointee_ty),
            _ => match self.resolve_resource(ops[2])? {
                ResourceVal::Image {
                    set,
                    binding,
                    arr_elem,
                    dyn_binding,
                    image_ty,
                } => (set, binding, arr_elem, dyn_binding, image_ty),
                ResourceVal::SampledImage {
                    img_set,
                    img_binding,
                    img_arr_elem,
                    img_dyn_binding,
                    image_ty,
                    ..
                } => (
                    img_set,
                    img_binding,
                    img_arr_elem,
                    img_dyn_binding,
                    image_ty,
                ),
                _ => {
                    return Err(CompileError::Unsupported(
                        "OpImageTexelPointer requires an image pointer".into(),
                    ))
                }
            },
        };
        let dim = self.image_dim(image_ty);
        let is_arrayed = self.is_image_arrayed(image_ty);
        let is_ms = self.is_image_ms(image_ty);
        let is_cube = dim == 3;
        let mut flags_u32 = 0u32;
        if is_arrayed || is_cube {
            flags_u32 |= SAMPLE_FLAG_ARRAYED;
        }
        if is_ms {
            flags_u32 |= SAMPLE_FLAG_HAS_SAMPLE;
        }
        if dim == 0 {
            flags_u32 |= SAMPLE_FLAG_DIM_1D;
        } else if dim == 2 {
            flags_u32 |= SAMPLE_FLAG_DIM_3D;
        } else if dim == 5 {
            flags_u32 |= SAMPLE_FLAG_DIM_BUFFER;
        }
        let coord = self.eval_val(ops[3])?.as_components();
        if coord.is_empty() {
            return Err(CompileError::Unsupported(
                "OpImageTexelPointer coordinate operand has 0 components".into(),
            ));
        }
        let x_v = coord[0];
        let y_v = coord.get(1).copied().unwrap_or_else(|| self.splat_i32(0));
        let z_v = coord.get(2).copied().unwrap_or_else(|| self.splat_i32(0));
        let sample_v = if is_ms && ops.len() > 4 {
            self.eval_val(ops[4])?.as_scalar()?
        } else {
            self.splat_i32(0)
        };

        let elem_ty = match self.spv.types.get(&rt) {
            Some(SpirvType::Pointer {
                storage_class: StorageClass::Image,
                pointee_ty,
            }) => *pointee_ty,
            _ => {
                return Err(CompileError::Unsupported(
                    "OpImageTexelPointer result type must be StorageClass::Image pointer".into(),
                ));
            }
        };
        // Per Vulkan SPIR-V §16.1, OpImageTexelPointer pointee MUST be a 32-bit or 64-bit
        // scalar integer/float. Rejecting oversized aggregate pointee types prevents forged
        // `bound_hi` values past the image allocation.
        let elem_bytes: i64 = match self.spv.types.get(&elem_ty) {
            Some(SpirvType::Int { width: 32, .. }) | Some(SpirvType::Float { width: 32 }) => 4,
            Some(SpirvType::Int { width: 64, .. }) => 8,
            _ => {
                return Err(CompileError::Unsupported(
                    "OpImageTexelPointer requires a 32-bit or 64-bit scalar pointee type".into(),
                ));
            }
        };
        if elem_bytes == 8 {
            flags_u32 |= SAMPLE_FLAG_TEXEL_64BIT;
        }
        let is_db_op = self.is_db_set(set);
        let img_sb4_v = (!is_db_op).then(|| self.emit_sb_i32x4(set, binding, dyn_binding));
        let flags_v = self.fb.ins().iconst(types::I32, flags_u32 as i64);
        let addrs_vals: [Value; 4] = std::array::from_fn(|lane| {
            let xs = self.fb.ins().extractlane(x_v, lane as u8);
            let ys = self.fb.ins().extractlane(y_v, lane as u8);
            let zs = self.fb.ins().extractlane(z_v, lane as u8);
            let ss = self.fb.ins().extractlane(sample_v, lane as u8);
            let call = if is_db_op {
                let img_ptr =
                    self.emit_any_img_ptr_lane(set, binding, arr_elem, dyn_binding, lane as u8);
                self.fb.ins().call(
                    self.math.image_texel_ptr_db,
                    &[img_ptr, xs, ys, zs, ss, flags_v],
                )
            } else {
                let sb_s = self.fb.ins().extractlane(img_sb4_v.unwrap(), lane as u8);
                self.fb.ins().call(
                    self.math.image_texel_ptr,
                    &[self.desc_table_ptr, sb_s, xs, ys, zs, ss, flags_v],
                )
            };
            self.fb.inst_results(call)[0]
        });
        let zero_i64 = self.fb.ins().iconst(types::I64, 0);
        let bound_lo_vals = addrs_vals;
        let bound_hi_vals: [Value; 4] = std::array::from_fn(|lane| {
            let v = addrs_vals[lane];
            let is_nz = self.fb.ins().icmp_imm_u(IntCC::NotEqual, v, 0);
            let hi_nz = self.fb.ins().iadd_imm_u(v, elem_bytes);
            self.fb.ins().select(is_nz, hi_nz, zero_i64)
        });
        self.define_raw_addr_ptr(
            rid,
            rt,
            addrs_vals,
            Some((bound_lo_vals, bound_hi_vals)),
            elem_ty,
            true,
            false,
        );
        Ok(())
    }
}
