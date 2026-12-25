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

//! Wide-wave function emission (prologues/epilogues, barrier coroutines, wave-tex prepasses),
//! PHI updates, structured control flow (`emit_region*`), and function calls.
//!
//! ## Sections
//! - `emit_wave_function`: Stage prologues/epilogues, pull-model FS barycentrics, strip loop, barrier coroutine.
//! - `emit_fs_prepass_quad_coords` / `emit_fs_tile_frag_z`: Shared FS quad coordinates & tile-local depth plane.
//! - `emit_wave_tex_store_coords` / `emit_fast_persp_preeval_call` / `try_direct_wave_tex_level0` / `emit_wave_tex_prepasses`: Batched wave-tex prepasses.
//! - `update_target_phis` / `masked_select*` / `find_switch_fallthrough`: PHI lowering and lane-mask helpers.
//! - `emit_branch_arm` / `emit_region*` / `emit_loop_branch`: Structured CFG lowering (selections, loops, switches).
//! - `emit_function_call`: Inlined/divergent function calls with pointer/resource parameter binding.

use super::*;

impl<'a> WaveLowerer<'a> {
    pub(super) fn emit_wave_function(&mut self) -> Result<(), CompileError> {
        let entry_blk = self.fb.create_block();
        self.fb.append_block_params_for_function_params(entry_blk);
        self.fb.switch_to_block(entry_blk);
        self.fb.seal_block(entry_blk);

        self.ctx_ptr = self.fb.block_params(entry_blk)[0];
        let flags = MemFlagsData::trusted();

        // Load stage-specific uniform wave prologue (amortized across W = 4 / 16 / 64 lanes!).
        let (wave_width, exec_mask_u64, local_linear_base) = match self.stage {
            CompileStage::Compute => {
                let ww = self.fb.ins().load(
                    types::I32,
                    flags,
                    self.ctx_ptr,
                    offset_of!(ComputeWaveContext, wave_width) as i32,
                );
                let llb = self.fb.ins().load(
                    types::I32,
                    flags,
                    self.ctx_ptr,
                    offset_of!(ComputeWaveContext, local_linear_base) as i32,
                );
                let em = self.fb.ins().load(
                    types::I64,
                    flags,
                    self.ctx_ptr,
                    offset_of!(ComputeWaveContext, exec_mask) as i32,
                );
                let wg_base = offset_of!(ComputeWaveContext, workgroup_id) as i32;
                let nwg_base = offset_of!(ComputeWaveContext, num_workgroups) as i32;
                let lsz_base = offset_of!(ComputeWaveContext, local_size) as i32;
                for i in 0..3 {
                    let off = (i * 4) as i32;
                    self.wg_id[i] =
                        self.fb.ins().load(types::I32, flags, self.ctx_ptr, wg_base + off);
                    self.num_wg[i] =
                        self.fb.ins().load(types::I32, flags, self.ctx_ptr, nwg_base + off);
                    self.local_sz[i] =
                        self.fb.ins().load(types::I32, flags, self.ctx_ptr, lsz_base + off);
                }
                self.desc_table_ptr = self.fb.ins().load(
                    self.ptr_ty,
                    flags,
                    self.ctx_ptr,
                    offset_of!(ComputeWaveContext, descriptors) as i32,
                );
                self.push_const_ptr = self.fb.ins().load(
                    self.ptr_ty,
                    flags,
                    self.ctx_ptr,
                    offset_of!(ComputeWaveContext, push_constants) as i32,
                );
                self.push_const_size = self.fb.ins().load(
                    types::I32,
                    flags,
                    self.ctx_ptr,
                    offset_of!(ComputeWaveContext, push_constants_size) as i32,
                );
                self.resume_phase = self.fb.ins().load(
                    types::I32,
                    flags,
                    self.ctx_ptr,
                    offset_of!(ComputeWaveContext, resume_phase) as i32,
                );
                self.workgroup_mem_ptr = self.fb.ins().load(
                    self.ptr_ty,
                    flags,
                    self.ctx_ptr,
                    offset_of!(ComputeWaveContext, workgroup_mem) as i32,
                );
                let lds_sz32 = self.fb.ins().load(
                    types::I32,
                    flags,
                    self.ctx_ptr,
                    offset_of!(ComputeWaveContext, workgroup_mem_size) as i32,
                );
                let lds_sz64 = self.fb.ins().uextend(types::I64, lds_sz32);
                let lds_nz = self
                    .fb
                    .ins()
                    .icmp_imm_u(IntCC::NotEqual, self.workgroup_mem_ptr, 0);
                let lds_zero64 = self.fb.ins().iconst(types::I64, 0);
                self.workgroup_mem_size_u64 = self.fb.ins().select(lds_nz, lds_sz64, lds_zero64);
                let sp_stride32 = self.fb.ins().load(
                    types::I32,
                    flags,
                    self.ctx_ptr,
                    offset_of!(ComputeWaveContext, spill_stride) as i32,
                );
                self.spill_stride_u64 = self.fb.ins().uextend(types::I64, sp_stride32);
                self.spill_ptr = self.fb.ins().load(
                    self.ptr_ty,
                    flags,
                    self.ctx_ptr,
                    offset_of!(ComputeWaveContext, spill_ptr) as i32,
                );
                self.sg_scratch_write_ptr = self.fb.ins().load(
                    self.ptr_ty,
                    flags,
                    self.ctx_ptr,
                    offset_of!(ComputeWaveContext, sg_scratch_write) as i32,
                );
                self.sg_scratch_read_ptr = self.fb.ins().load(
                    self.ptr_ty,
                    flags,
                    self.ctx_ptr,
                    offset_of!(ComputeWaveContext, sg_scratch_read) as i32,
                );
                let z_yield = self.fb.ins().iconst(types::I32, 0);
                self.fb.def_var(self.yield_phase_var, z_yield);
                (ww, em, llb)
            }
            CompileStage::Vertex => {
                let ww = self.fb.ins().load(
                    types::I32,
                    flags,
                    self.ctx_ptr,
                    offset_of!(VertexWaveContext, wave_width) as i32,
                );
                let inst_idx = self.fb.ins().load(
                    types::I32,
                    flags,
                    self.ctx_ptr,
                    offset_of!(VertexWaveContext, instance_index) as i32,
                );
                self.vs_instance_v = self.fb.ins().splat(types::I32X4, inst_idx);
                let em = self.fb.ins().load(
                    types::I64,
                    flags,
                    self.ctx_ptr,
                    offset_of!(VertexWaveContext, exec_mask) as i32,
                );
                self.vs_vertex_indices_ptr = self.fb.ins().load(
                    self.ptr_ty,
                    flags,
                    self.ctx_ptr,
                    offset_of!(VertexWaveContext, vertex_indices) as i32,
                );
                self.vs_in_attrs_ptr = self.fb.ins().load(
                    self.ptr_ty,
                    flags,
                    self.ctx_ptr,
                    offset_of!(VertexWaveContext, in_attrs) as i32,
                );
                self.vs_out_pos_ptr = self.fb.ins().load(
                    self.ptr_ty,
                    flags,
                    self.ctx_ptr,
                    offset_of!(VertexWaveContext, out_pos) as i32,
                );
                self.vs_out_attrs_ptr = self.fb.ins().load(
                    self.ptr_ty,
                    flags,
                    self.ctx_ptr,
                    offset_of!(VertexWaveContext, out_attrs) as i32,
                );
                self.desc_table_ptr = self.fb.ins().load(
                    self.ptr_ty,
                    flags,
                    self.ctx_ptr,
                    offset_of!(VertexWaveContext, descriptors) as i32,
                );
                self.push_const_ptr = self.fb.ins().load(
                    self.ptr_ty,
                    flags,
                    self.ctx_ptr,
                    offset_of!(VertexWaveContext, push_constants) as i32,
                );
                self.push_const_size = self.fb.ins().load(
                    types::I32,
                    flags,
                    self.ctx_ptr,
                    offset_of!(VertexWaveContext, push_constants_size) as i32,
                );
                let base_v = self.fb.ins().load(
                    types::I32,
                    flags,
                    self.ctx_ptr,
                    offset_of!(VertexWaveContext, base_vertex) as i32,
                );
                self.vs_base_vertex_v = self.fb.ins().splat(types::I32X4, base_v);
                let base_i = self.fb.ins().load(
                    types::I32,
                    flags,
                    self.ctx_ptr,
                    offset_of!(VertexWaveContext, base_instance) as i32,
                );
                self.vs_base_instance_v = self.fb.ins().splat(types::I32X4, base_i);
                let draw_i = self.fb.ins().load(
                    types::I32,
                    flags,
                    self.ctx_ptr,
                    offset_of!(VertexWaveContext, draw_index) as i32,
                );
                self.vs_draw_index_v = self.fb.ins().splat(types::I32X4, draw_i);
                self.vs_out_point_size_ptr = self.fb.ins().load(
                    self.ptr_ty,
                    flags,
                    self.ctx_ptr,
                    offset_of!(VertexWaveContext, out_point_size) as i32,
                );
                self.vs_out_clip_dist_ptr = self.fb.ins().load(
                    self.ptr_ty,
                    flags,
                    self.ctx_ptr,
                    offset_of!(VertexWaveContext, out_clip_dist) as i32,
                );
                self.vs_out_cull_dist_ptr = self.fb.ins().load(
                    self.ptr_ty,
                    flags,
                    self.ctx_ptr,
                    offset_of!(VertexWaveContext, out_cull_dist) as i32,
                );
                self.vs_out_viewport_index_ptr = self.fb.ins().load(
                    self.ptr_ty,
                    flags,
                    self.ctx_ptr,
                    offset_of!(VertexWaveContext, out_viewport_index) as i32,
                );
                let view_i = self.fb.ins().load(
                    types::I32,
                    flags.with_readonly(),
                    self.ctx_ptr,
                    offset_of!(VertexWaveContext, view_index) as i32,
                );
                self.view_index_v = self.fb.ins().splat(types::I32X4, view_i);
                (ww, em, Value::from_u32(0))
            }
            CompileStage::Geometry => {
                self.gs_in_verts_ptr = self.fb.ins().load(
                    self.ptr_ty,
                    flags,
                    self.ctx_ptr,
                    offset_of!(GeometryWaveContext, in_verts) as i32,
                );
                self.gs_in_vert_count = self.fb.ins().load(
                    types::I32,
                    flags,
                    self.ctx_ptr,
                    offset_of!(GeometryWaveContext, in_vert_count) as i32,
                );
                let in_pid = self.fb.ins().load(
                    types::I32,
                    flags,
                    self.ctx_ptr,
                    offset_of!(GeometryWaveContext, in_prim_id) as i32,
                );
                self.gs_in_prim_id_v = self.fb.ins().splat(types::I32X4, in_pid);
                let inv_id = self.fb.ins().load(
                    types::I32,
                    flags,
                    self.ctx_ptr,
                    offset_of!(GeometryWaveContext, invocation_id) as i32,
                );
                self.gs_invocation_id_v = self.fb.ins().splat(types::I32X4, inv_id);
                self.desc_table_ptr = self.fb.ins().load(
                    self.ptr_ty,
                    flags,
                    self.ctx_ptr,
                    offset_of!(GeometryWaveContext, descriptors) as i32,
                );
                self.push_const_ptr = self.fb.ins().load(
                    self.ptr_ty,
                    flags,
                    self.ctx_ptr,
                    offset_of!(GeometryWaveContext, push_constants) as i32,
                );
                self.push_const_size = self.fb.ins().load(
                    types::I32,
                    flags,
                    self.ctx_ptr,
                    offset_of!(GeometryWaveContext, push_constants_size) as i32,
                );
                let view_i = self.fb.ins().load(
                    types::I32,
                    flags.with_readonly(),
                    self.ctx_ptr,
                    offset_of!(GeometryWaveContext, view_index) as i32,
                );
                self.view_index_v = self.fb.ins().splat(types::I32X4, view_i);
                // Execute a single invocation in lane 0 (wave_width = 4 -> 1 strip, exec_mask = 0x1).
                let ww = self.fb.ins().iconst(types::I32, 4);
                let em = self.fb.ins().iconst(types::I64, 1);
                (ww, em, Value::from_u32(0))
            }
            CompileStage::Fragment => {
                // Prologue loads stay pinned in entry_blk (no `can_move`); loop-body `tri` loads use
                // `ro_flags` (`readonly + can_move`) so Cranelift LICM hoists them into entry_blk too!
                let pflags = MemFlagsData::trusted().with_readonly();
                let is_fast_aff = self.fs_variant == FsVariant::FullAffineNoDepth;
                let is_fast_persp = self.fs_variant == FsVariant::FastPerspNoDepth;
                let is_fast_nodepth = is_fast_aff || is_fast_persp;
                let use_simd_preeval = is_fast_persp && !self.fs_static.uses_nopersp_varyings;
                let ww = if is_fast_nodepth {
                    self.fb.ins().iconst(types::I32, 64)
                } else {
                    self.fb.ins().load(
                        types::I32,
                        pflags,
                        self.ctx_ptr,
                        offset_of!(FragmentWaveContext, wave_width) as i32,
                    )
                };
                self.fs_quad_base = if is_fast_nodepth {
                    self.fb.ins().iconst(types::I32, 0)
                } else {
                    self.fb.ins().load(
                        types::I32,
                        pflags,
                        self.ctx_ptr,
                        offset_of!(FragmentWaveContext, quad_base) as i32,
                    )
                };
                let tile_px_x = self.fb.ins().load(
                    types::I32,
                    pflags,
                    self.ctx_ptr,
                    offset_of!(FragmentWaveContext, tile_px_x) as i32,
                );
                let tile_px_y = self.fb.ins().load(
                    types::I32,
                    pflags,
                    self.ctx_ptr,
                    offset_of!(FragmentWaveContext, tile_px_y) as i32,
                );
                self.fs_tile_px_x = tile_px_x;
                self.fs_tile_px_y = tile_px_y;
                let em = if is_fast_aff {
                    self.fb.ins().iconst(types::I64, -1)
                } else {
                    self.fb.ins().load(
                        types::I64,
                        pflags,
                        self.ctx_ptr,
                        offset_of!(FragmentWaveContext, exec_mask) as i32,
                    )
                };
                if !is_fast_nodepth && self.fs_static.needs_live_mask {
                    self.fs_initial_live_mask_u64 = self.fb.ins().load(
                        types::I64,
                        flags,
                        self.ctx_ptr,
                        offset_of!(FragmentWaveContext, live_mask) as i32,
                    );
                }
                self.fs_tri_ptr = self.fb.ins().load(
                    self.ptr_ty,
                    pflags,
                    self.ctx_ptr,
                    offset_of!(FragmentWaveContext, tri) as i32,
                );
                let view_i = self.fb.ins().load(
                    types::I32,
                    pflags,
                    self.ctx_ptr,
                    offset_of!(FragmentWaveContext, view_index) as i32,
                );
                self.view_index_v = self.fb.ins().splat(types::I32X4, view_i);
                if !use_simd_preeval {
                    self.fs_z_lut_ptr = self.fb.ins().load(
                        self.ptr_ty,
                        pflags,
                        self.ctx_ptr,
                        offset_of!(FragmentWaveContext, z_lut) as i32,
                    );
                }
                self.fs_out_color_ptr = self.fb.ins().load(
                    self.ptr_ty,
                    pflags,
                    self.ctx_ptr,
                    offset_of!(FragmentWaveContext, out_color) as i32,
                );
                if !is_fast_nodepth {
                    self.fs_out_depth_ptr = self.fb.ins().load(
                        self.ptr_ty,
                        pflags,
                        self.ctx_ptr,
                        offset_of!(FragmentWaveContext, out_depth) as i32,
                    );
                }
                self.desc_table_ptr = self.fb.ins().load(
                    self.ptr_ty,
                    pflags,
                    self.ctx_ptr,
                    offset_of!(FragmentWaveContext, descriptors) as i32,
                );
                self.push_const_ptr = self.fb.ins().load(
                    self.ptr_ty,
                    pflags,
                    self.ctx_ptr,
                    offset_of!(FragmentWaveContext, push_constants) as i32,
                );
                self.push_const_size = self.fb.ins().load(
                    types::I32,
                    pflags,
                    self.ctx_ptr,
                    offset_of!(FragmentWaveContext, push_constants_size) as i32,
                );

                // Compute quad (0,0) evaluation coordinates and base barycentrics ONCE per wave!
                // Skipped completely on FastPerspNoDepth when native-SIMD wave pre-evaluation
                // handles all smooth varyings directly from `(tri, tile_px_x, tile_px_y)`.
                if !use_simd_preeval {
                    let tx_f = self.fb.ins().fcvt_from_sint(types::F32, tile_px_x);
                    let ty_f = self.fb.ins().fcvt_from_sint(types::F32, tile_px_y);
                    let (px_q0, py_q0) = if is_fast_nodepth {
                        let tx_v = self.fb.ins().splat(types::F32X4, tx_f);
                        let ty_v = self.fb.ins().splat(types::F32X4, ty_f);
                        let off_x = self.const_f32x4([0.5, 1.5, 0.5, 1.5]);
                        let off_y = self.const_f32x4([0.5, 0.5, 1.5, 1.5]);
                        (
                            self.fb.ins().fadd(tx_v, off_x),
                            self.fb.ins().fadd(ty_v, off_y),
                        )
                    } else {
                        let spx_s = self.fb.ins().load(
                            types::F32,
                            pflags,
                            self.ctx_ptr,
                            offset_of!(FragmentWaveContext, sample_pos_x) as i32,
                        );
                        let spy_s = self.fb.ins().load(
                            types::F32,
                            pflags,
                            self.ctx_ptr,
                            offset_of!(FragmentWaveContext, sample_pos_y) as i32,
                        );
                        self.fs_sample_pos_x_v = self.fb.ins().splat(types::F32X4, spx_s);
                        self.fs_sample_pos_y_v = self.fb.ins().splat(types::F32X4, spy_s);
                        let tx_s = self.fb.ins().fadd(tx_f, spx_s);
                        let ty_s = self.fb.ins().fadd(ty_f, spy_s);
                        let tx_v = self.fb.ins().splat(types::F32X4, tx_s);
                        let ty_v = self.fb.ins().splat(types::F32X4, ty_s);
                        let off_x = self.const_f32x4([0.0, 1.0, 0.0, 1.0]);
                        let off_y = self.const_f32x4([0.0, 0.0, 1.0, 1.0]);
                        self.fs_cx_quad0_v = self.fb.ins().fadd(self.fs_sample_pos_x_v, off_x);
                        self.fs_cy_quad0_v = self.fb.ins().fadd(self.fs_sample_pos_y_v, off_y);
                        (
                            self.fb.ins().fadd(tx_v, off_x),
                            self.fb.ins().fadd(ty_v, off_y),
                        )
                    };
                    self.fs_px_quad0_v = px_q0;
                    self.fs_py_quad0_v = py_q0;

                    let x0_s = self.fb.ins().load(
                        types::F32,
                        pflags,
                        self.fs_tri_ptr,
                        offset_of!(TriangleSetup, x0) as i32,
                    );
                    let y0_s = self.fb.ins().load(
                        types::F32,
                        pflags,
                        self.fs_tri_ptr,
                        offset_of!(TriangleSetup, y0) as i32,
                    );
                    let db1_dx_s = self.fb.ins().load(
                        types::F32,
                        pflags,
                        self.fs_tri_ptr,
                        offset_of!(TriangleSetup, db1_dx) as i32,
                    );
                    let db1_dy_s = self.fb.ins().load(
                        types::F32,
                        pflags,
                        self.fs_tri_ptr,
                        offset_of!(TriangleSetup, db1_dy) as i32,
                    );
                    let db2_dx_s = self.fb.ins().load(
                        types::F32,
                        pflags,
                        self.fs_tri_ptr,
                        offset_of!(TriangleSetup, db2_dx) as i32,
                    );
                    let db2_dy_s = self.fb.ins().load(
                        types::F32,
                        pflags,
                        self.fs_tri_ptr,
                        offset_of!(TriangleSetup, db2_dy) as i32,
                    );
                    let x0_v = self.fb.ins().splat(types::F32X4, x0_s);
                    let y0_v = self.fb.ins().splat(types::F32X4, y0_s);
                    let db1_dx_v = self.fb.ins().splat(types::F32X4, db1_dx_s);
                    let db1_dy_v = self.fb.ins().splat(types::F32X4, db1_dy_s);
                    let db2_dx_v = self.fb.ins().splat(types::F32X4, db2_dx_s);
                    let db2_dy_v = self.fb.ins().splat(types::F32X4, db2_dy_s);
                    let dx0 = self.fb.ins().fsub(px_q0, x0_v);
                    let dy0 = self.fb.ins().fsub(py_q0, y0_v);
                    let b1_t0 = self.fb.ins().fmul(dx0, db1_dx_v);
                    let b1_q0 = self.fb.ins().fma(dy0, db1_dy_v, b1_t0);
                    let b2_t0 = self.fb.ins().fmul(dx0, db2_dx_v);
                    let b2_q0 = self.fb.ins().fma(dy0, db2_dy_v, b2_t0);
                    self.fs_b1_quad0_v = b1_q0;
                    self.fs_b2_quad0_v = b2_q0;

                    // Wave-invariant affine & depth-skip flags (scalars — zero XMM register pressure!).
                    if !is_fast_aff {
                        let q0_s = self.fb.ins().load(
                            types::F32,
                            pflags,
                            self.fs_tri_ptr,
                            offset_of!(TriangleSetup, q0) as i32,
                        );
                        let q1_s = self.fb.ins().load(
                            types::F32,
                            pflags,
                            self.fs_tri_ptr,
                            offset_of!(TriangleSetup, q1) as i32,
                        );
                        let q2_s = self.fb.ins().load(
                            types::F32,
                            pflags,
                            self.fs_tri_ptr,
                            offset_of!(TriangleSetup, q2) as i32,
                        );
                        let eq1 = self.fb.ins().fcmp(FloatCC::Equal, q1_s, q0_s);
                        let eq2 = self.fb.ins().fcmp(FloatCC::Equal, q2_s, q0_s);
                        let abs_q0 = self.fb.ins().fabs(q0_s);
                        let eps_s = self.fb.ins().f32const(1e-20);
                        let q_ok = self.fb.ins().fcmp(FloatCC::GreaterThanOrEqual, abs_q0, eps_s);
                        let eq12 = self.fb.ins().band(eq1, eq2);
                        self.fs_is_affine = self.fb.ins().band(eq12, q_ok);

                        if !is_fast_nodepth {
                            // Compute tile-local linear screen-space Z plane `(z_org, dz_dx, dz_dy)`
                            // in f64 -> f32 ONCE per wave, matching `TriangleSetup::tile_z_plane`
                            // bit-for-bit so multi-pass `VK_COMPARE_OP_EQUAL` is invariant across
                            // Early-Z, fused Early-DS, and JIT FS depth evaluation.
                            let tx64 = self.fb.ins().fcvt_from_sint(types::F64, tile_px_x);
                            let ty64 = self.fb.ins().fcvt_from_sint(types::F64, tile_px_y);
                            let x0_64 = self.fb.ins().fpromote(types::F64, x0_s);
                            let y0_64 = self.fb.ins().fpromote(types::F64, y0_s);
                            let dx0_64 = self.fb.ins().fsub(tx64, x0_64);
                            let dy0_64 = self.fb.ins().fsub(ty64, y0_64);
                            let db1_dx64 = self.fb.ins().fpromote(types::F64, db1_dx_s);
                            let db1_dy64 = self.fb.ins().fpromote(types::F64, db1_dy_s);
                            let db2_dx64 = self.fb.ins().fpromote(types::F64, db2_dx_s);
                            let db2_dy64 = self.fb.ins().fpromote(types::F64, db2_dy_s);
                            let z0_s = self.fb.ins().load(
                                types::F32,
                                pflags,
                                self.fs_tri_ptr,
                                offset_of!(TriangleSetup, z0) as i32,
                            );
                            let dz10_s = self.fb.ins().load(
                                types::F32,
                                pflags,
                                self.fs_tri_ptr,
                                offset_of!(TriangleSetup, dz10) as i32,
                            );
                            let dz20_s = self.fb.ins().load(
                                types::F32,
                                pflags,
                                self.fs_tri_ptr,
                                offset_of!(TriangleSetup, dz20) as i32,
                            );
                            let z0_64 = self.fb.ins().fpromote(types::F64, z0_s);
                            let dz10_64 = self.fb.ins().fpromote(types::F64, dz10_s);
                            let dz20_64 = self.fb.ins().fpromote(types::F64, dz20_s);
                            let t_dx1 = self.fb.ins().fmul(db1_dx64, dz10_64);
                            let t_dx2 = self.fb.ins().fmul(db2_dx64, dz20_64);
                            let dz_dx64 = self.fb.ins().fadd(t_dx1, t_dx2);
                            let t_dy1 = self.fb.ins().fmul(db1_dy64, dz10_64);
                            let t_dy2 = self.fb.ins().fmul(db2_dy64, dz20_64);
                            let dz_dy64 = self.fb.ins().fadd(t_dy1, t_dy2);
                            let b1_0_a = self.fb.ins().fmul(dx0_64, db1_dx64);
                            let b1_0_b = self.fb.ins().fmul(dy0_64, db1_dy64);
                            let b1_0 = self.fb.ins().fadd(b1_0_a, b1_0_b);
                            let b2_0_a = self.fb.ins().fmul(dx0_64, db2_dx64);
                            let b2_0_b = self.fb.ins().fmul(dy0_64, db2_dy64);
                            let b2_0 = self.fb.ins().fadd(b2_0_a, b2_0_b);
                            let z_t1 = self.fb.ins().fmul(b1_0, dz10_64);
                            let z_t2 = self.fb.ins().fmul(b2_0, dz20_64);
                            let z_t3 = self.fb.ins().fadd(z0_64, z_t1);
                            let z_org64 = self.fb.ins().fadd(z_t3, z_t2);
                            let z_org_s = self.fb.ins().fdemote(types::F32, z_org64);
                            let dz_dx_s = self.fb.ins().fdemote(types::F32, dz_dx64);
                            let dz_dy_s = self.fb.ins().fdemote(types::F32, dz_dy64);
                            self.fs_z_org_v = self.fb.ins().splat(types::F32X4, z_org_s);
                            self.fs_dz_dx_v = self.fb.ins().splat(types::F32X4, dz_dx_s);
                            self.fs_dz_dy_v = self.fb.ins().splat(types::F32X4, dz_dy_s);

                            let ctx_flags = self.fb.ins().load(
                                types::I32,
                                pflags,
                                self.ctx_ptr,
                                offset_of!(FragmentWaveContext, flags) as i32,
                            );
                            let skip_bit = self
                                .fb
                                .ins()
                                .band_imm_u(ctx_flags, FS_FLAG_SKIP_DEPTH as i64);
                            self.fs_skip_depth =
                                self.fb.ins().icmp_imm_u(IntCC::NotEqual, skip_bit, 0);
                        }
                    }
                }

                // In fast no-depth variants, hoist flat varyings into prologue registers.
                if is_fast_nodepth {
                    let slots = self.fs_static.pulled_input_slots.clone();
                    for (slot, flat, _) in slots {
                        if flat {
                            let base_off = (offset_of!(TriangleSetup, varyings) + slot * 12) as i32;
                            let p0_s =
                                self.fb.ins().load(types::F32, pflags, self.fs_tri_ptr, base_off);
                            let p0_v = self.fb.ins().splat(types::F32X4, p0_s);
                            self.fs_hoisted_varyings
                                .insert(slot, HoistedVarying::Flat(p0_v));
                        }
                    }
                    self.fs_hoisted_all_linear = false;
                }

                // Load optional builtins ONLY if referenced by the fragment shader!
                let ff_neg1 = self.fb.ins().iconst(types::I32, -1);
                let ff_zero = self.fb.ins().iconst(types::I32, 0);
                if self.fs_static.uses_front_facing {
                    let ff_raw = self.fb.ins().load(
                        types::I32,
                        pflags,
                        self.fs_tri_ptr,
                        offset_of!(TriangleSetup, is_front_facing) as i32,
                    );
                    let ff_bool = self.fb.ins().icmp_imm_u(IntCC::NotEqual, ff_raw, 0);
                    let ff_mask = self.fb.ins().select(ff_bool, ff_neg1, ff_zero);
                    self.fs_front_facing_v = self.fb.ins().splat(types::I32X4, ff_mask);
                }
                if self.fs_static.uses_prim_id {
                    let pid_raw = self.fb.ins().load(
                        types::I32,
                        pflags,
                        self.fs_tri_ptr,
                        offset_of!(TriangleSetup, prim_id) as i32,
                    );
                    self.fs_prim_id_v = self.fb.ins().splat(types::I32X4, pid_raw);
                }
                if self.fs_static.uses_layer {
                    let layer_raw = self.fb.ins().load(
                        types::I32,
                        pflags,
                        self.fs_tri_ptr,
                        offset_of!(TriangleSetup, layer) as i32,
                    );
                    self.fs_layer_v = self.fb.ins().splat(types::I32X4, layer_raw);
                }
                if self.fs_static.uses_viewport_index {
                    let vp_raw = self.fb.ins().load(
                        types::I32,
                        pflags,
                        self.fs_tri_ptr,
                        offset_of!(TriangleSetup, viewport_index) as i32,
                    );
                    self.fs_viewport_index_v = self.fb.ins().splat(types::I32X4, vp_raw);
                }
                if self.fs_static.uses_point_coord {
                    let isp_raw = self.fb.ins().load(
                        types::I32,
                        pflags,
                        self.fs_tri_ptr,
                        offset_of!(TriangleSetup, is_point) as i32,
                    );
                    let isp_bool = self.fb.ins().icmp_imm_u(IntCC::NotEqual, isp_raw, 0);
                    let isp_mask = self.fb.ins().select(isp_bool, ff_neg1, ff_zero);
                    self.fs_is_point_mask_v = self.fb.ins().splat(types::I32X4, isp_mask);
                    let pmin_x = self.fb.ins().load(
                        types::F32,
                        pflags,
                        self.fs_tri_ptr,
                        offset_of!(TriangleSetup, point_min_x) as i32,
                    );
                    let pmin_y = self.fb.ins().load(
                        types::F32,
                        pflags,
                        self.fs_tri_ptr,
                        offset_of!(TriangleSetup, point_min_y) as i32,
                    );
                    let pinv = self.fb.ins().load(
                        types::F32,
                        pflags,
                        self.fs_tri_ptr,
                        offset_of!(TriangleSetup, point_inv_size) as i32,
                    );
                    self.fs_point_min_x_v = self.fb.ins().splat(types::F32X4, pmin_x);
                    self.fs_point_min_y_v = self.fb.ins().splat(types::F32X4, pmin_y);
                    self.fs_point_inv_size_v = self.fb.ins().splat(types::F32X4, pinv);
                }
                if !is_fast_nodepth {
                    if self.fs_static.uses_sample_id || self.fs_static.uses_sample_mask_in {
                        let sid_s = self.fb.ins().load(
                            types::I32,
                            pflags,
                            self.ctx_ptr,
                            offset_of!(FragmentWaveContext, sample_id) as i32,
                        );
                        self.fs_sample_id_v = self.fb.ins().splat(types::I32X4, sid_s);
                    }
                    if self.fs_static.uses_sample_mask_in {
                        self.fs_sample_mask_in_ptr = self.fb.ins().load(
                            self.ptr_ty,
                            pflags,
                            self.ctx_ptr,
                            offset_of!(FragmentWaveContext, sample_mask_in) as i32,
                        );
                    }
                    if self.fs_static.writes_sample_mask {
                        self.fs_sample_mask_out_ptr = self.fb.ins().load(
                            self.ptr_ty,
                            pflags,
                            self.ctx_ptr,
                            offset_of!(FragmentWaveContext, sample_mask_out) as i32,
                        );
                    }
                    if self.fs_static.writes_stencil_ref {
                        self.fs_out_stencil_ref_ptr = self.fb.ins().load(
                            self.ptr_ty,
                            pflags,
                            self.ctx_ptr,
                            offset_of!(FragmentWaveContext, out_stencil_ref) as i32,
                        );
                    }
                    if self.fs_static.uses_centroid_interp {
                        self.fs_centroid_dx_ptr = self.fb.ins().load(
                            self.ptr_ty,
                            pflags,
                            self.ctx_ptr,
                            offset_of!(FragmentWaveContext, centroid_dx) as i32,
                        );
                        self.fs_centroid_dy_ptr = self.fb.ins().load(
                            self.ptr_ty,
                            pflags,
                            self.ctx_ptr,
                            offset_of!(FragmentWaveContext, centroid_dy) as i32,
                        );
                    }
                }
                (ww, em, Value::from_u32(0))
            }
        };

        // Pre-declare OpPhi and function-local SSA variables.
        for blk in &self.func.blocks {
            for inst in &blk.instructions {
                if inst.op == Op::Phi {
                    if let (Some(ty_id), Some(res_id)) = (inst.result_type, inst.result_id) {
                        let comp_tys = self.type_component_types(ty_id);
                        let mut vars = Vec::with_capacity(comp_tys.len());
                        for &vty in &comp_tys {
                            let z = self.zero_vec(vty);
                            let var = self.new_tracked_var(vty, z);
                            vars.push(var);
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
        for lv in &self.func.local_vars {
            if let Some(rq_count) = self.ray_query_elem_count(lv.pointee_ty) {
                let storage = self.alloc_ray_query_storage(rq_count)?;
                self.ray_query_vars
                    .insert(lv.id, (storage, rq_count, lv.pointee_ty));
                continue;
            }
            let comp_tys = self.type_component_types(lv.pointee_ty);
            let mut vars = Vec::with_capacity(comp_tys.len());
            for &vty in &comp_tys {
                let z = self.zero_vec(vty);
                let var = self.new_tracked_var(vty, z);
                vars.push(var);
            }
            let n_vars = vars.len();
            self.local_vars.insert(lv.id, vars);
            self.local_var_tys.insert(lv.id, lv.pointee_ty);
            if self.type_contains_non_bda_ptr(lv.pointee_ty) {
                let z = self.fb.ins().iconst(types::I64, 0);
                let bv: Vec<Variable> = (0..n_vars)
                    .map(|_| self.new_tracked_var(types::I64, z))
                    .collect();
                let ev: Vec<Variable> = (0..n_vars)
                    .map(|_| self.new_tracked_var(types::I64, z))
                    .collect();
                self.local_ptr_bounds.insert(lv.id, (bv, ev));
            }
        }
        // Also pre-declare module-scope Private storage-class variables (e.g. GLSL globals).
        let private_globals: Vec<(u32, u32)> = self
            .spv
            .global_vars
            .values()
            .filter(|gv| gv.storage_class == StorageClass::Private)
            .map(|gv| (gv.id, gv.pointee_ty))
            .collect();
        for (gv_id, pointee_ty) in private_globals {
            if let Some(rq_count) = self.ray_query_elem_count(pointee_ty) {
                let storage = self.alloc_ray_query_storage(rq_count)?;
                self.ray_query_vars
                    .insert(gv_id, (storage, rq_count, pointee_ty));
                continue;
            }
            let comp_tys = self.type_component_types(pointee_ty);
            let mut vars = Vec::with_capacity(comp_tys.len());
            for &vty in &comp_tys {
                let z = self.zero_vec(vty);
                let var = self.new_tracked_var(vty, z);
                vars.push(var);
            }
            let n_vars = vars.len();
            self.local_vars.insert(gv_id, vars);
            self.local_var_tys.insert(gv_id, pointee_ty);
            if self.type_contains_non_bda_ptr(pointee_ty) {
                let z = self.fb.ins().iconst(types::I64, 0);
                let bv: Vec<Variable> = (0..n_vars)
                    .map(|_| self.new_tracked_var(types::I64, z))
                    .collect();
                let ev: Vec<Variable> = (0..n_vars)
                    .map(|_| self.new_tracked_var(types::I64, z))
                    .collect();
                self.local_ptr_bounds.insert(gv_id, (bv, ev));
            }
        }

        // Bottom-tested do-while strip loop: `strip = 0 .. (wave_width >> 2)` (1 for W=4, 4 for W=16, 16 for W=64).
        #[cfg(feature = "hardened")]
        {
            let init_fuel = self.fb.ins().iconst(types::I32, 1_000_000);
            self.fb.def_var(self.loop_fuel_var, init_fuel);
        }
        // Using a pre-header guard + bottom-tested back-edge keeps `exit_blk` out of `loop_hdr`'s domtree
        // children, which both saves 1 branch/iter AND preserves Cranelift's egraph LICM `loop_stack`!
        let is_fast_fs =
            self.stage == CompileStage::Fragment && self.fs_variant == FsVariant::FullAffineNoDepth;
        let is_fast_persp =
            self.stage == CompileStage::Fragment && self.fs_variant == FsVariant::FastPerspNoDepth;
        let is_fast_nodepth = is_fast_fs || is_fast_persp;
        let use_fs_ctz_loop =
            self.stage == CompileStage::Fragment && !is_fast_fs && !self.has_barrier_coroutine;
        let bit_lanes_v = self.const_i32x4([1, 2, 4, 8]);
        let all_ones_v = self.splat_i32(-1);
        let num_strips = if is_fast_nodepth {
            self.fb.ins().iconst(types::I32, 16)
        } else {
            self.fb.ins().ushr_imm_u(wave_width, 2)
        };
        let fs_active_qmask_opt = if use_fs_ctz_loop {
            let s1 = self.fb.ins().ushr_imm_u(exec_mask_u64, 1);
            let a0 = self.fb.ins().bor(exec_mask_u64, s1);
            let s2 = self.fb.ins().ushr_imm_u(a0, 2);
            let a1 = self.fb.ins().bor(a0, s2);
            let nib = self
                .fb
                .ins()
                .band_imm_u(a1, 0x1111_1111_1111_1111u64 as i64);
            let n1 = self.fb.ins().ushr_imm_u(nib, 3);
            let p1 = self.fb.ins().bor(nib, n1);
            let p1 = self
                .fb
                .ins()
                .band_imm_u(p1, 0x0303_0303_0303_0303u64 as i64);
            let n2 = self.fb.ins().ushr_imm_u(p1, 6);
            let p2 = self.fb.ins().bor(p1, n2);
            let p2 = self
                .fb
                .ins()
                .band_imm_u(p2, 0x000F_000F_000F_000Fu64 as i64);
            let n3 = self.fb.ins().ushr_imm_u(p2, 12);
            let p3 = self.fb.ins().bor(p2, n3);
            let p3 = self
                .fb
                .ins()
                .band_imm_u(p3, 0x0000_00FF_0000_00FFu64 as i64);
            let n4 = self.fb.ins().ushr_imm_u(p3, 24);
            let p4 = self.fb.ins().bor(p3, n4);
            let qm_raw = self.fb.ins().ireduce(types::I32, p4);
            let qm16 = self.fb.ins().band_imm_u(qm_raw, 0xFFFF);
            if is_fast_persp {
                Some(qm16)
            } else {
                let sixteen = self.fb.ins().iconst(types::I32, 16);
                let ns_clamped = self.fb.ins().umin(num_strips, sixteen);
                let one32 = self.fb.ins().iconst(types::I32, 1);
                let hi_bit = self.fb.ins().ishl(one32, ns_clamped);
                let valid_mask = self.fb.ins().iadd_imm_u(hi_bit, -1);
                Some(self.fb.ins().band(qm16, valid_mask))
            }
        } else {
            None
        };
        if self.stage == CompileStage::Fragment && !self.has_barrier_coroutine {
            self.emit_wave_tex_prepasses(
                is_fast_fs,
                is_fast_persp,
                wave_width,
                num_strips,
                exec_mask_u64,
                fs_active_qmask_opt,
                bit_lanes_v,
                all_ones_v,
            )?;
            if is_fast_persp && !self.fs_static.uses_nopersp_varyings && !self.fs_preeval_done {
                if let Some(qm) = fs_active_qmask_opt {
                    let smooth_slots: Vec<usize> = self
                        .fs_static
                        .pulled_input_slots
                        .iter()
                        .filter_map(|&(s, flat, nopersp)| (!flat && !nopersp).then_some(s))
                        .collect();
                    if !smooth_slots.is_empty() {
                        let run_blk = self.fb.create_block();
                        let done_blk = self.fb.create_block();
                        let any = self.fb.ins().icmp_imm_u(IntCC::NotEqual, qm, 0);
                        self.fb.ins().brif(any, run_blk, &[], done_blk, &[]);
                        self.fb.switch_to_block(run_blk);
                        self.maybe_seal(run_blk);
                        if smooth_slots.len() <= 16 {
                            self.emit_fast_persp_preeval_call(qm, &[], &smooth_slots, false);
                        } else {
                            self.emit_fast_persp_preeval_call(qm, &[], &[], true);
                        }
                        self.fb.ins().jump(done_blk, &[]);
                        self.fb.switch_to_block(done_blk);
                        self.maybe_seal(done_blk);
                    } else {
                        self.fs_preeval_done = true;
                        self.wave_tex_skip_main_bary = true;
                    }
                }
            }
        }
        let strip_var = self.fb.declare_var(types::I32);
        self.strip_var_opt = Some(strip_var);
        let zero_i32 = self.fb.ins().iconst(types::I32, 0);
        self.fb.def_var(strip_var, zero_i32);
        let fs_rem_var_opt = fs_active_qmask_opt.map(|qm| {
            let rv = self.fb.declare_var(types::I32);
            self.fb.def_var(rv, qm);
            rv
        });

        let loop_hdr = self.fb.create_block();
        let strip_next = self.fb.create_block();
        let exit_blk = self.fb.create_block();

        let (strip, shift_amt, shift_i64) = if is_fast_fs {
            self.fb.ins().jump(loop_hdr, &[]);
            self.fb.switch_to_block(loop_hdr);
            let strip = self.fb.use_var(strip_var);
            let strip_u64 = self.fb.ins().uextend(types::I64, strip);
            self.strip_byte_off = self.fb.ins().ishl_imm_u(strip_u64, 4);
            self.fb.def_var(self.exec_mask_var, all_ones_v);
            self.fb.def_var(self.alive_mask_var, all_ones_v);
            self.fb.def_var(self.fs_live_mask_var, all_ones_v);
            let zero_km = self.splat_i32(0);
            self.fb.def_var(self.fs_killed_mask_var, zero_km);
            (strip, zero_i32, strip_u64)
        } else if let (Some(qm), Some(rem_var)) = (fs_active_qmask_opt, fs_rem_var_opt) {
            let any_quads = self.fb.ins().icmp_imm_u(IntCC::NotEqual, qm, 0);
            self.fb.ins().brif(any_quads, loop_hdr, &[], exit_blk, &[]);
            self.fb.switch_to_block(loop_hdr);
            let rem = self.fb.use_var(rem_var);
            let strip = self.fb.ins().ctz(rem);
            self.fb.def_var(strip_var, strip);
            let rem_m1 = self.fb.ins().iadd_imm_u(rem, -1);
            let rem_next = self.fb.ins().band(rem, rem_m1);
            self.fb.def_var(rem_var, rem_next);

            let strip_u64 = self.fb.ins().uextend(types::I64, strip);
            self.strip_byte_off = self.fb.ins().ishl_imm_u(strip_u64, 4);

            if is_fast_persp {
                self.fb.def_var(self.exec_mask_var, all_ones_v);
                self.fb.def_var(self.alive_mask_var, all_ones_v);
                self.fb.def_var(self.fs_live_mask_var, all_ones_v);
                let zero_km = self.splat_i32(0);
                self.fb.def_var(self.fs_killed_mask_var, zero_km);
                (strip, zero_i32, strip_u64)
            } else {
                let shift_amt = self.fb.ins().ishl_imm_u(strip, 2); // strip * 4
                let shift_i64 = self.fb.ins().uextend(types::I64, shift_amt);
                let shifted = self.fb.ins().ushr(exec_mask_u64, shift_i64);
                let nibble = self.fb.ins().band_imm_u(shifted, 0xF);

                let nib_i32 = self.fb.ins().ireduce(types::I32, nibble);
                let nib_v = self.fb.ins().splat(types::I32X4, nib_i32);
                let masked_bits = self.fb.ins().band(nib_v, bit_lanes_v);
                let strip_mask = self.fb.ins().icmp(IntCC::Equal, masked_bits, bit_lanes_v);
                self.fb.def_var(self.exec_mask_var, strip_mask);
                self.fb.def_var(self.alive_mask_var, strip_mask);
                if self.fs_static.needs_live_mask {
                    let live_shifted = self
                        .fb
                        .ins()
                        .ushr(self.fs_initial_live_mask_u64, shift_i64);
                    let live_nibble = self.fb.ins().band_imm_u(live_shifted, 0xF);
                    let lnib_i32 = self.fb.ins().ireduce(types::I32, live_nibble);
                    let lnib_v = self.fb.ins().splat(types::I32X4, lnib_i32);
                    let lmasked = self.fb.ins().band(lnib_v, bit_lanes_v);
                    let live_strip_mask = self.fb.ins().icmp(IntCC::Equal, lmasked, bit_lanes_v);
                    self.fb.def_var(self.fs_live_mask_var, live_strip_mask);
                } else {
                    self.fb.def_var(self.fs_live_mask_var, strip_mask);
                }
                let zero_km = self.splat_i32(0);
                self.fb.def_var(self.fs_killed_mask_var, zero_km);
                (strip, shift_amt, shift_i64)
            }
        } else {
            let has_strips = self.fb.ins().icmp_imm_u(IntCC::NotEqual, num_strips, 0);
            self.fb.ins().brif(has_strips, loop_hdr, &[], exit_blk, &[]);

            // `loop_hdr` IS the sparse-strip check; `exit_blk` is dominated by `entry_blk`, NOT `loop_hdr`!
            self.fb.switch_to_block(loop_hdr);
            let strip = self.fb.use_var(strip_var);
            let strip_body = self.fb.create_block();
            let shift_amt = self.fb.ins().ishl_imm_u(strip, 2); // strip * 4
            let shift_i64 = self.fb.ins().uextend(types::I64, shift_amt);
            let shifted = self.fb.ins().ushr(exec_mask_u64, shift_i64);
            let nibble = self.fb.ins().band_imm_u(shifted, 0xF);
            let has_any = self.fb.ins().icmp_imm_u(IntCC::NotEqual, nibble, 0);
            self.fb.ins().brif(has_any, strip_body, &[], strip_next, &[]);

            self.fb.switch_to_block(strip_body);
            self.maybe_seal(strip_body);

            // Byte offset for SOA `[slot][64]` arrays: `(strip * 4) * 4 = strip << 4`.
            let strip_u64 = self.fb.ins().uextend(types::I64, strip);
            self.strip_byte_off = self.fb.ins().ishl_imm_u(strip_u64, 4);

            // 3-instruction SIMD nibble->I32X4 mask unpack (zero scalar bit loops / insertlanes!).
            let nib_i32 = self.fb.ins().ireduce(types::I32, nibble);
            let nib_v = self.fb.ins().splat(types::I32X4, nib_i32);
            let masked_bits = self.fb.ins().band(nib_v, bit_lanes_v);
            let strip_mask = self.fb.ins().icmp(IntCC::Equal, masked_bits, bit_lanes_v);
            self.fb.def_var(self.exec_mask_var, strip_mask);
            self.fb.def_var(self.alive_mask_var, strip_mask);
            if self.stage == CompileStage::Fragment && self.fs_static.needs_live_mask {
                let live_shifted = self.fb.ins().ushr(self.fs_initial_live_mask_u64, shift_i64);
                let live_nibble = self.fb.ins().band_imm_u(live_shifted, 0xF);
                let lnib_i32 = self.fb.ins().ireduce(types::I32, live_nibble);
                let lnib_v = self.fb.ins().splat(types::I32X4, lnib_i32);
                let lmasked = self.fb.ins().band(lnib_v, bit_lanes_v);
                let live_strip_mask = self.fb.ins().icmp(IntCC::Equal, lmasked, bit_lanes_v);
                self.fb.def_var(self.fs_live_mask_var, live_strip_mask);
            } else {
                self.fb.def_var(self.fs_live_mask_var, strip_mask);
            }
            let zero_km = self.splat_i32(0);
            self.fb.def_var(self.fs_killed_mask_var, zero_km);
            (strip, shift_amt, shift_i64)
        };

        // Stage-specific per-strip setup!
        match self.stage {
            CompileStage::Compute => {
                let strip_base = self.fb.ins().iadd(local_linear_base, shift_amt);
                let lx_const = self.local_size[0].max(1) as i64;
                let ly_const = self.local_size[1].max(1) as i64;
                let lxy_const = lx_const * ly_const;
                let mut local_idx_v = self.splat_i32(0);
                let mut lid_x_v = self.splat_i32(0);
                let mut lid_y_v = self.splat_i32(0);
                let mut lid_z_v = self.splat_i32(0);
                if self.derivative_group_quads
                    && lx_const >= 2
                    && ly_const >= 2
                    && (lx_const & 1) == 0
                    && (ly_const & 1) == 0
                {
                    // VK_KHR_compute_shader_derivatives: DerivativeGroupQuadsKHR maps each
                    // 4-lane strip q = strip_base >> 2 directly to a 2×2 quad in (x, y)!
                    let qx_cnt = lx_const / 2;
                    let qy_cnt = ly_const / 2;
                    let qxy_cnt = qx_cnt * qy_cnt;
                    let q = self.fb.ins().ushr_imm_u(strip_base, 2);
                    let qx = self.fb.ins().urem_imm_u(q, qx_cnt);
                    let q_tmp = self.fb.ins().udiv_imm_u(q, qx_cnt);
                    let qy = self.fb.ins().urem_imm_u(q_tmp, qy_cnt);
                    let lz = self.fb.ins().udiv_imm_u(q, qxy_cnt);
                    let qx2 = self.fb.ins().ishl_imm_u(qx, 1);
                    let qy2 = self.fb.ins().ishl_imm_u(qy, 1);
                    let lz_lxy = self.fb.ins().imul_imm_u(lz, lxy_const);
                    for lane in 0..4u8 {
                        let lx = self.fb.ins().iadd_imm_u(qx2, (lane & 1) as i64);
                        let ly = self.fb.ins().iadd_imm_u(qy2, (lane >> 1) as i64);
                        let ly_lx = self.fb.ins().imul_imm_u(ly, lx_const);
                        let lin_xy = self.fb.ins().iadd(ly_lx, lx);
                        let lin = self.fb.ins().iadd(lz_lxy, lin_xy);
                        local_idx_v = self.fb.ins().insertlane(local_idx_v, lin, lane);
                        lid_x_v = self.fb.ins().insertlane(lid_x_v, lx, lane);
                        lid_y_v = self.fb.ins().insertlane(lid_y_v, ly, lane);
                        lid_z_v = self.fb.ins().insertlane(lid_z_v, lz, lane);
                    }
                } else if ly_const == 1
                    && self.local_size[2].max(1) == 1
                    && (lx_const & 3) == 0
                {
                    // 1D `[N, 1, 1]` workgroup fast path (N % 4 == 0): 2 SIMD ops instead of
                    // 12 scalar udiv/urem + 16 insertlanes per strip per barrier phase.
                    let sb_v = self.fb.ins().splat(types::I32X4, strip_base);
                    let lanes0123 = self.const_i32x4([0, 1, 2, 3]);
                    local_idx_v = self.fb.ins().iadd(sb_v, lanes0123);
                    lid_x_v = local_idx_v;
                } else {
                    for lane in 0..4u8 {
                        let lin = self.fb.ins().iadd_imm_u(strip_base, lane as i64);
                        local_idx_v = self.fb.ins().insertlane(local_idx_v, lin, lane);
                        let lx = self.fb.ins().urem_imm_u(lin, lx_const);
                        let tmp = self.fb.ins().udiv_imm_u(lin, lx_const);
                        let ly = self.fb.ins().urem_imm_u(tmp, ly_const);
                        let lz = self.fb.ins().udiv_imm_u(lin, lxy_const);
                        lid_x_v = self.fb.ins().insertlane(lid_x_v, lx, lane);
                        lid_y_v = self.fb.ins().insertlane(lid_y_v, ly, lane);
                        lid_z_v = self.fb.ins().insertlane(lid_z_v, lz, lane);
                    }
                }
                self.local_idx_v = local_idx_v;
                let sg_shift = self.subgroup_size.trailing_zeros() as i64;
                let sub_id_s = self.fb.ins().ushr_imm_u(strip_base, sg_shift);
                self.subgroup_id_v = self.fb.ins().splat(types::I32X4, sub_id_s);
                if self.subgroup_size > 4 {
                    let sub_base = self
                        .fb
                        .ins()
                        .band_imm_u(strip_base, (self.subgroup_size - 1) as i64);
                    let sub_base_v = self.fb.ins().splat(types::I32X4, sub_base);
                    let lanes0123 = self.const_i32x4([0, 1, 2, 3]);
                    self.subgroup_local_id_v = self.fb.ins().iadd(sub_base_v, lanes0123);
                }
                self.local_id_v = [lid_x_v, lid_y_v, lid_z_v];
                for axis in 0..3 {
                    let base = self.fb.ins().imul(self.wg_id[axis], self.local_sz[axis]);
                    let base_v = self.fb.ins().splat(types::I32X4, base);
                    self.global_id_v[axis] = self.fb.ins().iadd(base_v, self.local_id_v[axis]);
                }
            }
            CompileStage::Vertex => {
                let addr = self.fb.ins().iadd(self.vs_vertex_indices_ptr, self.strip_byte_off);
                self.vs_vertex_idx_v = self.fb.ins().load(types::I32X4, MemFlagsData::new(), addr, 0);
            }
            CompileStage::Geometry => {}
            CompileStage::Fragment => {
                let ro_flags = MemFlagsData::trusted().with_readonly().with_can_move();
                if self.wave_tex_skip_main_bary || self.fs_preeval_done {
                    // Wave-tex prepass level 0 (or native-SIMD wave pre-evaluator) already computed
                    // `(persp_i, persp_j)` / smooth varyings for every active quad: reload from L1
                    // stack slots if needed, and compute `ox/oy/b1/b2/z` ONLY inside `!fs_skip_depth`.
                    if let (Some(pi_slot), Some(pj_slot)) =
                        (self.wave_tex_saved_pi_slot, self.wave_tex_saved_pj_slot)
                    {
                        let mf = MemFlagsData::trusted();
                        let pi_base = self.fb.ins().stack_addr(self.ptr_ty, pi_slot, 0);
                        let pj_base = self.fb.ins().stack_addr(self.ptr_ty, pj_slot, 0);
                        let pi_addr = self.fb.ins().iadd(pi_base, self.strip_byte_off);
                        let pj_addr = self.fb.ins().iadd(pj_base, self.strip_byte_off);
                        self.fs_persp_i_v = self.fb.ins().load(types::F32X4, mf, pi_addr, 0);
                        self.fs_persp_j_v = self.fb.ins().load(types::F32X4, mf, pj_addr, 0);
                    }
                    if !is_fast_nodepth {
                        let d_compute_blk = self.fb.create_block();
                        let d_after_blk = self.fb.create_block();
                        self.fb.ins().brif(
                            self.fs_skip_depth,
                            d_after_blk,
                            &[],
                            d_compute_blk,
                            &[],
                        );
                        self.fb.switch_to_block(d_compute_blk);
                        self.maybe_seal(d_compute_blk);
                        let q_idx = self.fb.ins().iadd(self.fs_quad_base, strip);
                        let q_off = self.fb.ins().ishl_imm_u(q_idx, 3);
                        let q_off64 = self.fb.ins().uextend(types::I64, q_off);
                        let lut_addr = self.fb.ins().iadd(self.fs_z_lut_ptr, q_off64);
                        let ox_s = self.fb.ins().load(types::F32, ro_flags, lut_addr, 0);
                        let oy_s = self.fb.ins().load(types::F32, ro_flags, lut_addr, 4);
                        let ox_v = self.fb.ins().splat(types::F32X4, ox_s);
                        let oy_v = self.fb.ins().splat(types::F32X4, oy_s);
                        let frag_z = self.emit_fs_tile_frag_z(ox_v, oy_v);
                        let d_addr =
                            self.fb.ins().iadd(self.fs_out_depth_ptr, self.strip_byte_off);
                        self.fb
                            .ins()
                            .store(MemFlagsData::trusted(), frag_z, d_addr, 0);
                        self.fb.ins().jump(d_after_blk, &[]);
                        self.fb.switch_to_block(d_after_blk);
                        self.maybe_seal(d_after_blk);
                    }
                } else {
                let q_idx = if is_fast_nodepth {
                    strip
                } else {
                    self.fb.ins().iadd(self.fs_quad_base, strip)
                };
                // Load f32 quad offsets (ox, oy) directly from 128-byte Z_QUAD_F32_LUT (2 vbroadcastss!).
                let q_off = self.fb.ins().ishl_imm_u(q_idx, 3);
                let q_off64 = self.fb.ins().uextend(types::I64, q_off);
                let lut_addr = self.fb.ins().iadd(self.fs_z_lut_ptr, q_off64);
                let ox_s = self.fb.ins().load(types::F32, ro_flags, lut_addr, 0);
                let oy_s = self.fb.ins().load(types::F32, ro_flags, lut_addr, 4);
                let ox_v = self.fb.ins().splat(types::F32X4, ox_s);
                let oy_v = self.fb.ins().splat(types::F32X4, oy_s);
                self.fs_ox_v = ox_v;
                self.fs_oy_v = oy_v;

                if self.fs_static.uses_pixel_xy() {
                    self.fs_px_v = self.fb.ins().fadd(self.fs_px_quad0_v, ox_v);
                    self.fs_py_v = self.fb.ins().fadd(self.fs_py_quad0_v, oy_v);
                }

                // Compute linear barycentrics (b1, b2) unless FullAffineNoDepth already hoisted
                // every varying into screen-space linear planes (v_quad0, dv_dx, dv_dy)!
                if !is_fast_fs || !self.fs_hoisted_all_linear {
                    let db1_dx_s = self.fb.ins().load(
                        types::F32,
                        ro_flags,
                        self.fs_tri_ptr,
                        offset_of!(TriangleSetup, db1_dx) as i32,
                    );
                    let db1_dy_s = self.fb.ins().load(
                        types::F32,
                        ro_flags,
                        self.fs_tri_ptr,
                        offset_of!(TriangleSetup, db1_dy) as i32,
                    );
                    let db2_dx_s = self.fb.ins().load(
                        types::F32,
                        ro_flags,
                        self.fs_tri_ptr,
                        offset_of!(TriangleSetup, db2_dx) as i32,
                    );
                    let db2_dy_s = self.fb.ins().load(
                        types::F32,
                        ro_flags,
                        self.fs_tri_ptr,
                        offset_of!(TriangleSetup, db2_dy) as i32,
                    );
                    let db1_dx_v = self.fb.ins().splat(types::F32X4, db1_dx_s);
                    let db1_dy_v = self.fb.ins().splat(types::F32X4, db1_dy_s);
                    let db2_dx_v = self.fb.ins().splat(types::F32X4, db2_dx_s);
                    let db2_dy_v = self.fb.ins().splat(types::F32X4, db2_dy_s);
                    let b1_t = self.fb.ins().fma(ox_v, db1_dx_v, self.fs_b1_quad0_v);
                    let b1 = self.fb.ins().fma(oy_v, db1_dy_v, b1_t);
                    let b2_t = self.fb.ins().fma(ox_v, db2_dx_v, self.fs_b2_quad0_v);
                    let b2 = self.fb.ins().fma(oy_v, db2_dy_v, b2_t);
                    self.fs_b1_v = b1;
                    self.fs_b2_v = b2;

                    if is_fast_fs {
                        self.fs_persp_i_v = b1;
                        self.fs_persp_j_v = b2;
                    } else {
                        // Perspective-correct barycentrics (I, J): skip vdivps completely for affine tris!
                        if self.fs_static.uses_smooth_varyings || self.fs_static.uses_frag_coord {
                            let affine_blk = self.fb.create_block();
                            let persp_blk = self.fb.create_block();
                            let bary_join = self.fb.create_block();
                            self.fb.append_block_param(bary_join, types::F32X4); // persp_i
                            self.fb.append_block_param(bary_join, types::F32X4); // persp_j
                            if self.fs_static.uses_frag_coord {
                                self.fb.append_block_param(bary_join, types::F32X4); // q
                            }
                            self.fb
                                .ins()
                                .brif(self.fs_is_affine, affine_blk, &[], persp_blk, &[]);

                            self.fb.switch_to_block(affine_blk);
                            self.maybe_seal(affine_blk);
                            if self.fs_static.uses_frag_coord {
                                let q0_s = self.fb.ins().load(
                                    types::F32,
                                    ro_flags,
                                    self.fs_tri_ptr,
                                    offset_of!(TriangleSetup, q0) as i32,
                                );
                                let q0_v = self.fb.ins().splat(types::F32X4, q0_s);
                                self.fb
                                    .ins()
                                    .jump(bary_join, &[b1.into(), b2.into(), q0_v.into()]);
                            } else {
                                self.fb.ins().jump(bary_join, &[b1.into(), b2.into()]);
                            }

                            self.fb.switch_to_block(persp_blk);
                            self.maybe_seal(persp_blk);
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
                            let q_tmp = self.fb.ins().fma(b1, dq10_v, q0_v);
                            let q = self.fb.ins().fma(b2, dq20_v, q_tmp);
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
                            if self.fs_static.uses_frag_coord {
                                self.fb
                                    .ins()
                                    .jump(bary_join, &[pi.into(), pj.into(), q.into()]);
                            } else {
                                self.fb.ins().jump(bary_join, &[pi.into(), pj.into()]);
                            }

                            self.fb.switch_to_block(bary_join);
                            self.maybe_seal(bary_join);
                            let params = self.fb.block_params(bary_join);
                            self.fs_persp_i_v = params[0];
                            self.fs_persp_j_v = params[1];
                            if self.fs_static.uses_frag_coord {
                                self.fs_q_v = params[2];
                            }
                        }

                        // Depth interpolation & out_depth store: completely skipped when FS_FLAG_SKIP_DEPTH
                        // (or fast no-depth variant) and shader doesn't read gl_FragCoord.z!
                        if is_fast_nodepth {
                            // Guaranteed no-depth variant: never write out_depth.
                        } else if self.fs_static.uses_frag_coord {
                            let frag_z = self.emit_fs_tile_frag_z(ox_v, oy_v);
                            self.fs_frag_z_v = frag_z;

                            let d_store_blk = self.fb.create_block();
                            let d_after_blk = self.fb.create_block();
                            self.fb.ins().brif(
                                self.fs_skip_depth,
                                d_after_blk,
                                &[],
                                d_store_blk,
                                &[],
                            );
                            self.fb.switch_to_block(d_store_blk);
                            self.maybe_seal(d_store_blk);
                            let d_addr =
                                self.fb.ins().iadd(self.fs_out_depth_ptr, self.strip_byte_off);
                            self.fb
                                .ins()
                                .store(MemFlagsData::trusted(), frag_z, d_addr, 0);
                            self.fb.ins().jump(d_after_blk, &[]);
                            self.fb.switch_to_block(d_after_blk);
                            self.maybe_seal(d_after_blk);
                        } else {
                            let d_compute_blk = self.fb.create_block();
                            let d_after_blk = self.fb.create_block();
                            self.fb.ins().brif(
                                self.fs_skip_depth,
                                d_after_blk,
                                &[],
                                d_compute_blk,
                                &[],
                            );
                            self.fb.switch_to_block(d_compute_blk);
                            self.maybe_seal(d_compute_blk);
                            let frag_z = self.emit_fs_tile_frag_z(ox_v, oy_v);
                            let d_addr =
                                self.fb.ins().iadd(self.fs_out_depth_ptr, self.strip_byte_off);
                            self.fb
                                .ins()
                                .store(MemFlagsData::trusted(), frag_z, d_addr, 0);
                            self.fb.ins().jump(d_after_blk, &[]);
                            self.fb.switch_to_block(d_after_blk);
                            self.maybe_seal(d_after_blk);
                        }
                    }
                }
                }
            }
        }

        // For barrier-enabled compute shaders, dispatch BEFORE zero-initializing spilled vars:
        // strip_body -> dispatch_blk
        //   -> resume_phase == phase_id[k] ? restore_blk[k] -> resume_blk[k]
        //   -> else (phase 0)              : strip_init_blk -> normal_entry_blk
        // Resume phases skip zero-initializing variables that are immediately reloaded.
        let coro_blocks = if self.has_barrier_coroutine {
            let strip_init_blk = self.fb.create_block();
            let dispatch_blk = self.fb.create_block();
            let normal_entry_blk = self.fb.create_block();
            self.fb.ins().jump(dispatch_blk, &[]);
            self.fb.switch_to_block(normal_entry_blk);
            Some((strip_init_blk, dispatch_blk, normal_entry_blk))
        } else {
            None
        };

        // Reset function-local and Private module-scope variables for this strip (phase 0).
        let local_inits: Vec<(u32, Option<u32>)> = self
            .func
            .local_vars
            .iter()
            .map(|lv| (lv.id, lv.initializer))
            .collect();
        for (lv_id, init_opt) in local_inits {
            if let Some(&(storage, rq_count, _)) = self.ray_query_vars.get(&lv_id) {
                let rq_ptr = self.emit_rq_base_ptr(storage);
                let cnt = self.fb.ins().iconst(types::I32, rq_count as i64);
                self.fb.ins().call(self.math.rq_zero, &[rq_ptr, cnt]);
                continue;
            }
            let vars = self.local_vars[&lv_id].clone();
            if let Some((b_vars, e_vars)) = self.local_ptr_bounds.get(&lv_id).cloned() {
                let pty = self.local_var_tys[&lv_id];
                if let Some(init_id) = init_opt {
                    if matches!(self.spv.types.get(&pty), Some(SpirvType::Pointer { .. })) {
                        self.verify_ptr_storage_class(pty, init_id, "OpVariable")?;
                        let p = self.resolve_ptr(init_id)?;
                        let (addrs, bounds_opt) = self.emit_ptr_to_raw_addrs_and_bounds(&p)?;
                        let (in_b, in_e) = bounds_opt.unwrap_or_else(|| {
                            let z = self.fb.ins().iconst(types::I64, 0);
                            ([z; 4], [z; 4])
                        });
                        for i in 0..4.min(vars.len()) {
                            self.fb.def_var(vars[i], addrs[i]);
                            self.fb.def_var(b_vars[i], in_b[i]);
                            self.fb.def_var(e_vars[i], in_e[i]);
                        }
                    } else {
                        // Aggregate of pointers initialized to Null/Undef (e.g. OpConstantNull).
                        let comp_tys = self.type_component_types(pty);
                        let z64 = self.fb.ins().iconst(types::I64, 0);
                        for (i, (&var, &vty)) in vars.iter().zip(comp_tys.iter()).enumerate() {
                            let z = self.zero_vec(vty);
                            self.fb.def_var(var, z);
                            self.fb.def_var(b_vars[i], z64);
                            self.fb.def_var(e_vars[i], z64);
                        }
                    }
                } else {
                    let comp_tys = self.type_component_types(pty);
                    let z64 = self.fb.ins().iconst(types::I64, 0);
                    for (i, (&var, &vty)) in vars.iter().zip(comp_tys.iter()).enumerate() {
                        let z = self.zero_vec(vty);
                        self.fb.def_var(var, z);
                        self.fb.def_var(b_vars[i], z64);
                        self.fb.def_var(e_vars[i], z64);
                    }
                }
            } else if let Some(init_id) = init_opt {
                let init_comps = self.eval_val(init_id)?.as_components();
                for (&var, &val) in vars.iter().zip(init_comps.iter()) {
                    self.fb.def_var(var, val);
                }
            } else {
                let comp_tys = self.type_component_types(self.local_var_tys[&lv_id]);
                for (var, vty) in vars.into_iter().zip(comp_tys) {
                    let z = self.zero_vec(vty);
                    self.fb.def_var(var, z);
                }
            }
        }
        let priv_inits: Vec<(u32, Option<u32>)> = self
            .spv
            .global_vars
            .values()
            .filter(|gv| gv.storage_class == StorageClass::Private)
            .map(|gv| (gv.id, gv.initializer))
            .collect();
        for (gv_id, init_opt) in priv_inits {
            if let Some(&(storage, rq_count, _)) = self.ray_query_vars.get(&gv_id) {
                let rq_ptr = self.emit_rq_base_ptr(storage);
                let cnt = self.fb.ins().iconst(types::I32, rq_count as i64);
                self.fb.ins().call(self.math.rq_zero, &[rq_ptr, cnt]);
                continue;
            }
            let vars = self.local_vars[&gv_id].clone();
            if let Some((b_vars, e_vars)) = self.local_ptr_bounds.get(&gv_id).cloned() {
                let pty = self.local_var_tys[&gv_id];
                if let Some(init_id) = init_opt {
                    if matches!(self.spv.types.get(&pty), Some(SpirvType::Pointer { .. })) {
                        self.verify_ptr_storage_class(pty, init_id, "OpVariable")?;
                        let p = self.resolve_ptr(init_id)?;
                        let (addrs, bounds_opt) = self.emit_ptr_to_raw_addrs_and_bounds(&p)?;
                        let (in_b, in_e) = bounds_opt.unwrap_or_else(|| {
                            let z = self.fb.ins().iconst(types::I64, 0);
                            ([z; 4], [z; 4])
                        });
                        for i in 0..4.min(vars.len()) {
                            self.fb.def_var(vars[i], addrs[i]);
                            self.fb.def_var(b_vars[i], in_b[i]);
                            self.fb.def_var(e_vars[i], in_e[i]);
                        }
                    } else {
                        let comp_tys = self.type_component_types(pty);
                        let z64 = self.fb.ins().iconst(types::I64, 0);
                        for (i, (&var, &vty)) in vars.iter().zip(comp_tys.iter()).enumerate() {
                            let z = self.zero_vec(vty);
                            self.fb.def_var(var, z);
                            self.fb.def_var(b_vars[i], z64);
                            self.fb.def_var(e_vars[i], z64);
                        }
                    }
                } else {
                    let comp_tys = self.type_component_types(pty);
                    let z64 = self.fb.ins().iconst(types::I64, 0);
                    for (i, (&var, &vty)) in vars.iter().zip(comp_tys.iter()).enumerate() {
                        let z = self.zero_vec(vty);
                        self.fb.def_var(var, z);
                        self.fb.def_var(b_vars[i], z64);
                        self.fb.def_var(e_vars[i], z64);
                    }
                }
            } else if let Some(init_id) = init_opt {
                let init_comps = self.eval_val(init_id)?.as_components();
                for (&var, &val) in vars.iter().zip(init_comps.iter()) {
                    self.fb.def_var(var, val);
                }
            } else {
                let comp_tys = self.type_component_types(self.local_var_tys[&gv_id]);
                for (var, vty) in vars.into_iter().zip(comp_tys) {
                    let z = self.zero_vec(vty);
                    self.fb.def_var(var, z);
                }
            }
        }
        self.ptrs.clear();
        self.resources.clear();
        self.ssa_vars.clear();
        self.fs_strip_varying_cache.clear();
        self.fs_strip_centroid_bary = [None, None];
        self.sincos_cache.clear();
        self.cf_depth = 0;
        self.any_lane_killed_or_returned = false;
        self.callee_early_returned = false;
        self.early_exit_events = 0;

        // Apply SPIR-V `OpVariable` initializers on `StorageClass::Output` interface variables.
        if matches!(
            self.stage,
            CompileStage::Vertex | CompileStage::Geometry | CompileStage::Fragment
        ) {
            let ep_iface: Option<&[u32]> = self
                .spv
                .entry_points
                .iter()
                .find(|ep| ep.func_id == self.func.id)
                .map(|ep| ep.interface_vars.as_slice());
            let out_inits: Vec<(u32, u32)> = self
                .spv
                .global_vars
                .values()
                .filter(|gv| {
                    gv.storage_class == StorageClass::Output
                        && ep_iface
                            .map_or(true, |iface| iface.is_empty() || iface.contains(&gv.id))
                })
                .filter_map(|gv| gv.initializer.map(|init_id| (gv.id, init_id)))
                .collect();
            for (gv_id, init_id) in out_inits {
                if let Ok(ptr) = self.resolve_ptr(gv_id) {
                    let init_comps = self.eval_val(init_id)?.as_components();
                    self.emit_store_to_ptr(ptr, &init_comps)?;
                }
            }
        }

        let body_done_blk = self.fb.create_block();
        self.main_early_exit_blk = Some(body_done_blk);
        if let Some(first_blk) = self.func.blocks.first() {
            let start_label = first_blk.label_id;
            self.emit_region(start_label, None, None, None)?;
        }
        self.main_early_exit_blk = None;
        self.fb.ins().jump(body_done_blk, &[]);
        self.fb.switch_to_block(body_done_blk);
        self.maybe_seal(body_done_blk);

        // If fragment shader used discard/OpKill, clear discarded lane bits in ctx.live_mask.
        if self.stage == CompileStage::Fragment && self.uses_discard {
            let surv = self.fb.use_var(self.fs_live_mask_var);
            let mut surv_nib = self.fb.ins().iconst(types::I64, 0);
            for lane in 0..4u8 {
                let lv = self.fb.ins().extractlane(surv, lane);
                let on = self.fb.ins().icmp_imm_u(IntCC::NotEqual, lv, 0);
                let bit = self.fb.ins().iconst(types::I64, 1i64 << lane);
                let zero64 = self.fb.ins().iconst(types::I64, 0);
                let add = self.fb.ins().select(on, bit, zero64);
                surv_nib = self.fb.ins().bor(surv_nib, add);
            }
            let clear_mask_nibble = self.fb.ins().iconst(types::I64, 0xF);
            let shifted_clear = self.fb.ins().ishl(clear_mask_nibble, shift_i64);
            let keep_other = self.fb.ins().bnot(shifted_clear);
            let shifted_surv = self.fb.ins().ishl(surv_nib, shift_i64);
            let live_off = offset_of!(FragmentWaveContext, live_mask) as i32;
            let cur_live = self.fb.ins().load(types::I64, flags, self.ctx_ptr, live_off);
            let masked_live = self.fb.ins().band(cur_live, keep_other);
            let kept_this = self.fb.ins().band(cur_live, shifted_surv);
            let new_live = self.fb.ins().bor(masked_live, kept_this);
            self.fb.ins().store(flags, new_live, self.ctx_ptr, live_off);
        }

        self.fb.ins().jump(strip_next, &[]);

        // Fill coroutine init, dispatch, save, and restore blocks using exact
        // live-across-barrier analysis so temporaries confined to a single phase
        // (or barrier-free helpers/branches/loops) are NEVER spilled or zero-inited!
        if let Some((strip_init_blk, dispatch_blk, normal_entry_blk)) = coro_blocks {
            let all_barriers = self.barriers.clone();
            let n_bar = all_barriers.len();

            // Compute exact per-barrier `before[bi]` (blocks that can reach `save_blk[bi]`)
            // and `after[bi]` (blocks reachable from `resume_blk[bi]`), treating each barrier's
            // `(save_blk -> resume_blk)` pair as a logical CFG edge inside one strip body.
            let mut before_sets: Vec<std::collections::HashSet<Block>> = Vec::with_capacity(n_bar);
            let mut after_sets: Vec<std::collections::HashSet<Block>> = Vec::with_capacity(n_bar);
            if n_bar > 0 {
                let cfg =
                    cranelift_codegen::flowgraph::ControlFlowGraph::with_function(self.fb.func);
                let mut save_to_resume: HashMap<Block, Block> = HashMap::with_capacity(n_bar);
                let mut resume_to_save: HashMap<Block, Block> = HashMap::with_capacity(n_bar);
                for &(_phase_id, save_blk, resume_blk) in &all_barriers {
                    save_to_resume.insert(save_blk, resume_blk);
                    resume_to_save.insert(resume_blk, save_blk);
                }
                for &(_phase_id, save_blk, resume_blk) in &all_barriers {
                    let mut bset: std::collections::HashSet<Block> =
                        std::collections::HashSet::new();
                    let mut work: Vec<Block> = vec![save_blk];
                    bset.insert(save_blk);
                    while let Some(b) = work.pop() {
                        for pred in cfg.pred_iter(b) {
                            let pb = pred.block;
                            if pb != strip_init_blk
                                && pb != dispatch_blk
                                && pb != loop_hdr
                                && bset.insert(pb)
                            {
                                work.push(pb);
                            }
                        }
                        if let Some(&prev_save) = resume_to_save.get(&b) {
                            if bset.insert(prev_save) {
                                work.push(prev_save);
                            }
                        }
                    }
                    before_sets.push(bset);

                    let mut aset: std::collections::HashSet<Block> =
                        std::collections::HashSet::new();
                    work.clear();
                    work.push(resume_blk);
                    aset.insert(resume_blk);
                    while let Some(b) = work.pop() {
                        for sb in cfg.succ_iter(b) {
                            if sb != strip_next && sb != exit_blk && aset.insert(sb) {
                                work.push(sb);
                            }
                        }
                        if let Some(&next_resume) = save_to_resume.get(&b) {
                            if aset.insert(next_resume) {
                                work.push(next_resume);
                            }
                        }
                    }
                    after_sets.push(aset);
                }
            }

            // Filter spill candidates to ONLY variables live across >= 1 barrier,
            // packing offsets tightly and building per-barrier save/restore lists.
            let mut union_spills: Vec<(Variable, types::Type, u32)> = Vec::new();
            let mut per_barrier_spills: Vec<Vec<(Variable, types::Type, u32)>> =
                vec![Vec::new(); n_bar];
            const MAX_SPILL_FRAME_BYTES: u32 = 16 * 1024 * 1024;
            self.spill_next_off = self
                .ray_query_spill_bytes
                .checked_add(15)
                .map(|v| v & !15)
                .ok_or_else(|| {
                    CompileError::Unsupported("barrier coroutine spill frame size overflow".into())
                })?;
            if self.spill_next_off > MAX_SPILL_FRAME_BYTES {
                return Err(CompileError::Unsupported(
                    "barrier coroutine spill frame exceeds 16 MiB cap".into(),
                ));
            }

            if n_bar > 0 {
                let mut seen_vars: std::collections::HashSet<u32> =
                    std::collections::HashSet::new();
                for &(var, vty, policy) in &self.spill_candidates {
                    let vid = var.as_u32();
                    if !seen_vars.insert(vid) {
                        continue;
                    }
                    let mut live_bars: Vec<usize> = Vec::new();
                    match policy {
                        SpillPolicy::Always => {
                            live_bars.extend(0..n_bar);
                        }
                        SpillPolicy::BarrierRange(s, e) => {
                            let hi = e.min(n_bar);
                            if s < hi {
                                live_bars.extend(s..hi);
                            }
                        }
                        SpillPolicy::Tracked => {
                            let Some(defs) = self.var_def_blks.get(&vid) else {
                                continue;
                            };
                            let Some(uses) = self.var_use_blks.get(&vid) else {
                                continue;
                            };
                            if defs.is_empty() || uses.is_empty() {
                                continue;
                            }
                            // Fast exact check: OpControlBarrier always splits the Cranelift block
                            // (`jump save_blk; switch_to_block(resume_blk)`), so any SSA/Ptr var
                            // defined and used exclusively within ONE basic block can NEVER cross
                            // any barrier (even inside a loop containing a barrier!).
                            if defs.len() == 1 && uses.iter().all(|&u| u == defs[0]) {
                                continue;
                            }
                            for bi in 0..n_bar {
                                if defs.iter().any(|b| before_sets[bi].contains(b))
                                    && uses.iter().any(|b| after_sets[bi].contains(b))
                                {
                                    live_bars.push(bi);
                                }
                            }
                        }
                    }
                    if live_bars.is_empty() {
                        continue;
                    }
                    let (align, sz) = if vty == types::I32X4 || vty == types::F32X4 {
                        (16u32, 16u32)
                    } else if vty == types::I64 || vty == types::F64 {
                        (8u32, 8u32)
                    } else {
                        (4u32, 4u32)
                    };
                    let aligned = self
                        .spill_next_off
                        .checked_add(align - 1)
                        .map(|v| v & !(align - 1))
                        .ok_or_else(|| {
                            CompileError::Unsupported(
                                "barrier coroutine spill frame size overflow".into(),
                            )
                        })?;
                    let next_off = aligned.checked_add(sz).ok_or_else(|| {
                        CompileError::Unsupported(
                            "barrier coroutine spill frame size overflow".into(),
                        )
                    })?;
                    if next_off > MAX_SPILL_FRAME_BYTES {
                        return Err(CompileError::Unsupported(
                            "barrier coroutine spill frame exceeds 16 MiB cap".into(),
                        ));
                    }
                    self.spill_next_off = next_off;
                    let off = aligned;
                    union_spills.push((var, vty, off));
                    for bi in live_bars {
                        per_barrier_spills[bi].push((var, vty, off));
                    }
                }
            }

            // 1. strip_init_blk (phase 0 only): zero-initialize variables spilled across >= 1 barrier
            //    (excluding exec/alive masks & hardened loop_fuel_var), then jump to normal_entry_blk.
            self.fb.switch_to_block(strip_init_blk);
            for &(var, vty, _) in &union_spills {
                #[cfg(feature = "hardened")]
                if var == self.loop_fuel_var {
                    continue;
                }
                if var != self.exec_mask_var && var != self.alive_mask_var {
                    let z = self.zero_vec(vty);
                    self.fb.def_var(var, z);
                }
            }
            self.fb.ins().jump(normal_entry_blk, &[]);

            // 2. For each barrier: save/restore ONLY variables live across that specific barrier!
            let mut restore_targets: Vec<(u32, Block)> = Vec::with_capacity(n_bar);
            for (bi, &(phase_id, save_blk, resume_blk)) in all_barriers.iter().enumerate() {
                let b_spills = &per_barrier_spills[bi];
                self.fb.switch_to_block(save_blk);
                let cur_strip = self.fb.use_var(strip_var);
                let cur_strip_u64 = self.fb.ins().uextend(types::I64, cur_strip);
                let frame_off = self.fb.ins().imul(cur_strip_u64, self.spill_stride_u64);
                let frame_ptr = self.fb.ins().iadd(self.spill_ptr, frame_off);
                let mf = MemFlagsData::new();
                for &(var, _vty, byte_off) in b_spills {
                    let v = self.fb.use_var(var);
                    self.fb.ins().store(mf, v, frame_ptr, byte_off as i32);
                }
                let p_const = self.fb.ins().iconst(types::I32, phase_id as i64);
                self.fb.def_var(self.yield_phase_var, p_const);
                self.fb.ins().jump(strip_next, &[]);

                let restore_blk = self.fb.create_block();
                self.fb.switch_to_block(restore_blk);
                let r_strip = self.fb.use_var(strip_var);
                let r_strip_u64 = self.fb.ins().uextend(types::I64, r_strip);
                let r_off = self.fb.ins().imul(r_strip_u64, self.spill_stride_u64);
                let r_ptr = self.fb.ins().iadd(self.spill_ptr, r_off);
                let mut loaded_vars: std::collections::HashSet<u32> =
                    std::collections::HashSet::with_capacity(b_spills.len());
                for &(var, vty, byte_off) in b_spills {
                    let v = self.fb.ins().load(vty, mf, r_ptr, byte_off as i32);
                    self.fb.def_var(var, v);
                    loaded_vars.insert(var.as_u32());
                }
                // Zero-init only spilled vars NOT loaded at this barrier (keeps SSA defined
                // along arbitrary downstream phi merges without touching loaded vars).
                for &(var, vty, _) in &union_spills {
                    if loaded_vars.contains(&var.as_u32()) {
                        continue;
                    }
                    #[cfg(feature = "hardened")]
                    if var == self.loop_fuel_var {
                        continue;
                    }
                    if var != self.exec_mask_var && var != self.alive_mask_var {
                        let z = self.zero_vec(vty);
                        self.fb.def_var(var, z);
                    }
                }
                self.fb.ins().jump(resume_blk, &[]);
                restore_targets.push((phase_id, restore_blk));
            }

            // 3. dispatch_blk: chain compare `resume_phase == phase_id -> restore_blk`, else `strip_init_blk`.
            self.fb.switch_to_block(dispatch_blk);
            if restore_targets.is_empty() {
                self.fb.ins().jump(strip_init_blk, &[]);
            } else {
                let mut cur_check = dispatch_blk;
                for (idx, &(phase_id, restore_blk)) in restore_targets.iter().enumerate() {
                    if idx > 0 {
                        self.fb.switch_to_block(cur_check);
                    }
                    let is_match =
                        self.fb
                            .ins()
                            .icmp_imm_u(IntCC::Equal, self.resume_phase, phase_id as i64);
                    let fallthrough = if idx + 1 < restore_targets.len() {
                        self.fb.create_block()
                    } else {
                        strip_init_blk
                    };
                    self.fb.ins().brif(is_match, restore_blk, &[], fallthrough, &[]);
                    cur_check = fallthrough;
                }
            }
        }

        self.fb.switch_to_block(strip_next);
        self.maybe_seal(strip_next);
        if let Some(rem_var) = fs_rem_var_opt {
            let rem_cur = self.fb.use_var(rem_var);
            let more_strips = self.fb.ins().icmp_imm_u(IntCC::NotEqual, rem_cur, 0);
            self.fb
                .ins()
                .brif(more_strips, loop_hdr, &[], exit_blk, &[]);
        } else {
            let cur_strip = self.fb.use_var(strip_var);
            let next_strip = self.fb.ins().iadd_imm_u(cur_strip, 1);
            self.fb.def_var(strip_var, next_strip);
            let more_strips = self
                .fb
                .ins()
                .icmp(IntCC::UnsignedLessThan, next_strip, num_strips);
            self.fb
                .ins()
                .brif(more_strips, loop_hdr, &[], exit_blk, &[]);
        }
        self.maybe_seal(loop_hdr);

        self.fb.switch_to_block(exit_blk);
        self.maybe_seal(exit_blk);
        if self.stage == CompileStage::Compute {
            let ret = self.fb.use_var(self.yield_phase_var);
            self.fb.ins().return_(&[ret]);
        } else {
            self.fb.ins().return_(&[]);
        }
        if self.has_barrier_coroutine {
            self.fb.seal_all_blocks();
        }
        Ok(())
    }

    pub(super) fn emit_fs_prepass_quad_coords(&mut self, strip: Value, is_fast_fs: bool) {
        let ro_flags = MemFlagsData::trusted().with_readonly().with_can_move();
        let q_idx = if is_fast_fs {
            strip
        } else {
            self.fb.ins().iadd(self.fs_quad_base, strip)
        };
        let q_off = self.fb.ins().ishl_imm_u(q_idx, 3);
        let q_off64 = self.fb.ins().uextend(types::I64, q_off);
        let lut_addr = self.fb.ins().iadd(self.fs_z_lut_ptr, q_off64);
        let ox_s = self.fb.ins().load(types::F32, ro_flags, lut_addr, 0);
        let oy_s = self.fb.ins().load(types::F32, ro_flags, lut_addr, 4);
        let ox_v = self.fb.ins().splat(types::F32X4, ox_s);
        let oy_v = self.fb.ins().splat(types::F32X4, oy_s);
        self.fs_ox_v = ox_v;
        self.fs_oy_v = oy_v;

        if self.fs_static.uses_pixel_xy() {
            self.fs_px_v = self.fb.ins().fadd(self.fs_px_quad0_v, ox_v);
            self.fs_py_v = self.fb.ins().fadd(self.fs_py_quad0_v, oy_v);
        }

        if !is_fast_fs || !self.fs_hoisted_all_linear {
            let db1_dx_s = self.fb.ins().load(types::F32, ro_flags, self.fs_tri_ptr, offset_of!(TriangleSetup, db1_dx) as i32);
            let db1_dy_s = self.fb.ins().load(types::F32, ro_flags, self.fs_tri_ptr, offset_of!(TriangleSetup, db1_dy) as i32);
            let db2_dx_s = self.fb.ins().load(types::F32, ro_flags, self.fs_tri_ptr, offset_of!(TriangleSetup, db2_dx) as i32);
            let db2_dy_s = self.fb.ins().load(types::F32, ro_flags, self.fs_tri_ptr, offset_of!(TriangleSetup, db2_dy) as i32);
            let db1_dx_v = self.fb.ins().splat(types::F32X4, db1_dx_s);
            let db1_dy_v = self.fb.ins().splat(types::F32X4, db1_dy_s);
            let db2_dx_v = self.fb.ins().splat(types::F32X4, db2_dx_s);
            let db2_dy_v = self.fb.ins().splat(types::F32X4, db2_dy_s);
            let b1_t = self.fb.ins().fma(ox_v, db1_dx_v, self.fs_b1_quad0_v);
            let b1 = self.fb.ins().fma(oy_v, db1_dy_v, b1_t);
            let b2_t = self.fb.ins().fma(ox_v, db2_dx_v, self.fs_b2_quad0_v);
            let b2 = self.fb.ins().fma(oy_v, db2_dy_v, b2_t);
            self.fs_b1_v = b1;
            self.fs_b2_v = b2;
            if is_fast_fs {
                self.fs_persp_i_v = b1;
                self.fs_persp_j_v = b2;
            } else {
                if self.fs_static.uses_smooth_varyings || self.fs_static.uses_frag_coord {
                    let affine_blk = self.fb.create_block();
                    let persp_blk = self.fb.create_block();
                    let bary_join = self.fb.create_block();
                    self.fb.append_block_param(bary_join, types::F32X4);
                    self.fb.append_block_param(bary_join, types::F32X4);
                    if self.fs_static.uses_frag_coord {
                        self.fb.append_block_param(bary_join, types::F32X4);
                    }
                    self.fb.ins().brif(self.fs_is_affine, affine_blk, &[], persp_blk, &[]);
                    self.fb.switch_to_block(affine_blk);
                    self.maybe_seal(affine_blk);
                    if self.fs_static.uses_frag_coord {
                        let q0_s = self.fb.ins().load(types::F32, ro_flags, self.fs_tri_ptr, offset_of!(TriangleSetup, q0) as i32);
                        let q0_v = self.fb.ins().splat(types::F32X4, q0_s);
                        self.fb.ins().jump(bary_join, &[b1.into(), b2.into(), q0_v.into()]);
                    } else {
                        self.fb.ins().jump(bary_join, &[b1.into(), b2.into()]);
                    }
                    self.fb.switch_to_block(persp_blk);
                    self.maybe_seal(persp_blk);
                    let q0_s = self.fb.ins().load(types::F32, ro_flags, self.fs_tri_ptr, offset_of!(TriangleSetup, q0) as i32);
                    let q1_s = self.fb.ins().load(types::F32, ro_flags, self.fs_tri_ptr, offset_of!(TriangleSetup, q1) as i32);
                    let q2_s = self.fb.ins().load(types::F32, ro_flags, self.fs_tri_ptr, offset_of!(TriangleSetup, q2) as i32);
                    let q0_v = self.fb.ins().splat(types::F32X4, q0_s);
                    let q1_v = self.fb.ins().splat(types::F32X4, q1_s);
                    let q2_v = self.fb.ins().splat(types::F32X4, q2_s);
                    let dq10_v = self.fb.ins().fsub(q1_v, q0_v);
                    let dq20_v = self.fb.ins().fsub(q2_v, q0_v);
                    let q_tmp = self.fb.ins().fma(b1, dq10_v, q0_v);
                    let q = self.fb.ins().fma(b2, dq20_v, q_tmp);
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
                    if self.fs_static.uses_frag_coord {
                        self.fb.ins().jump(bary_join, &[pi.into(), pj.into(), q.into()]);
                    } else {
                        self.fb.ins().jump(bary_join, &[pi.into(), pj.into()]);
                    }
                    self.fb.switch_to_block(bary_join);
                    self.maybe_seal(bary_join);
                    let params = self.fb.block_params(bary_join);
                    self.fs_persp_i_v = params[0];
                    self.fs_persp_j_v = params[1];
                    if self.fs_static.uses_frag_coord {
                        self.fs_q_v = params[2];
                    }
                }
                if self.fs_static.uses_frag_coord {
                    self.fs_frag_z_v = self.emit_fs_tile_frag_z(ox_v, oy_v);
                }
            }
        }
    }

    /// Evaluate per-quad `frag_z` from the wave-prologue tile-local linear Z plane
    /// `(fs_z_org_v, fs_dz_dx_v, fs_dz_dy_v)` using the exact 2-FMA order shared with
    /// `early_z_tile_*` / `early_ds_tile_*` and `TriangleSetup::eval_tile_depth_unclamped`.
    fn emit_fs_tile_frag_z(&mut self, ox_v: Value, oy_v: Value) -> Value {
        let ro_flags = MemFlagsData::trusted().with_readonly().with_can_move();
        let cx_v = self.fb.ins().fadd(self.fs_cx_quad0_v, ox_v);
        let cy_v = self.fb.ins().fadd(self.fs_cy_quad0_v, oy_v);
        let z_tmp = self.fb.ins().fma(cx_v, self.fs_dz_dx_v, self.fs_z_org_v);
        let frag_z_raw = self.fb.ins().fma(cy_v, self.fs_dz_dy_v, z_tmp);
        let zmin_s = self.fb.ins().load(
            types::F32,
            ro_flags,
            self.fs_tri_ptr,
            offset_of!(TriangleSetup, z_clamp_min) as i32,
        );
        let zmax_s = self.fb.ins().load(
            types::F32,
            ro_flags,
            self.fs_tri_ptr,
            offset_of!(TriangleSetup, z_clamp_max) as i32,
        );
        let zmin_v = self.fb.ins().splat(types::F32X4, zmin_s);
        let zmax_v = self.fb.ins().splat(types::F32X4, zmax_s);
        let frag_z_lo = self.fb.ins().fmax(frag_z_raw, zmin_v);
        self.fb.ins().fmin(frag_z_lo, zmax_v)
    }

    pub(super) fn emit_wave_tex_store_coords(
        &mut self,
        inst: &SpirvInst,
        plan: &WaveTexSamplePlan,
        slot: StackSlot,
    ) -> Result<(), CompileError> {
        let ops = &inst.operands;
        let dim = match plan.site_desc.dim_kind {
            1 => 0u32,
            2 => 2u32,
            3 => 3u32,
            _ => 1u32,
        };
        let is_1d = dim == 0;
        let is_3d = dim == 2;
        let is_cube = dim == 3;
        let is_arrayed = plan.site_desc.is_arrayed;
        let coord = self.eval_val(ops[3])?.as_components();
        let (u_v, v_v, w_v, proj_q_v) = if plan.is_proj {
            let q_idx = match dim {
                0 => 1usize,
                2 => 3usize,
                _ => 2usize,
            }
            .min(coord.len().saturating_sub(1));
            let q_v = coord[q_idx];
            let u = self.fb.ins().fdiv(coord[0], q_v);
            let v = if is_1d {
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
            (u, v, w, Some(q_v))
        } else {
            let u = coord[0];
            let v = coord.get(1).copied().unwrap_or_else(|| self.splat_f32(0.0));
            let w = if (is_3d || is_cube || (is_arrayed && !is_1d)) && coord.len() >= 3 {
                Some(coord[2])
            } else {
                None
            };
            (u, v, w, None)
        };
        let extra_v = if plan.uniform_lod_offset.is_some() {
            None
        } else if plan.is_dref {
            let d = self.eval_val(ops[4])?.as_scalar()?;
            Some(if let Some(qv) = proj_q_v {
                self.fb.ins().fdiv(d, qv)
            } else {
                d
            })
        } else if plan.is_explicit || plan.site_desc.has_bias {
            let mask_idx = 4usize;
            let mask = ops.get(mask_idx).copied().unwrap_or(0);
            let mut c = mask_idx + 1;
            let mut bias_id = None;
            let mut lod_id = None;
            if (mask & 0x0001) != 0 && c < ops.len() {
                bias_id = Some(ops[c]);
                c += 1;
            }
            if (mask & 0x0002) != 0 && c < ops.len() {
                lod_id = Some(ops[c]);
            }
            let id_opt = if plan.is_explicit { lod_id } else { bias_id };
            Some(if let Some(id) = id_opt {
                self.eval_val(id)?.as_scalar()?
            } else {
                self.splat_f32(0.0)
            })
        } else {
            None
        };

        let mf = MemFlagsData::trusted();
        let data_base = offset_of!(TexWaveRequest, data) as i32;
        let req_ptr = self.fb.ins().stack_addr(self.ptr_ty, slot, 0);
        let lane_base = self.fb.ins().iadd(req_ptr, self.strip_byte_off);
        self.fb.ins().store(mf, u_v, lane_base, data_base);
        self.fb.ins().store(mf, v_v, lane_base, data_base + 256);
        if let Some(wv) = w_v {
            self.fb.ins().store(mf, wv, lane_base, data_base + 512);
        }
        if let Some(ev) = extra_v {
            self.fb.ins().store(mf, ev, lane_base, data_base + 768);
        }
        Ok(())
    }

    pub(super) fn emit_fast_persp_preeval_call(
        &mut self,
        qm: Value,
        direct_dsts: &[(Value, usize)],
        smooth_slots: &[usize],
        need_bary: bool,
    ) {
        let mf = MemFlagsData::trusted();
        let mut all_dsts: Vec<(Value, usize)> =
            Vec::with_capacity(direct_dsts.len() + smooth_slots.len());
        all_dsts.extend_from_slice(direct_dsts);
        for &slot in smooth_slots {
            if !self.fs_preeval_varyings.contains_key(&slot) {
                let sslot = self.fb.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    256,
                    4,
                ));
                self.fs_preeval_varyings.insert(slot, sslot);
                let ptr = self.fb.ins().stack_addr(self.ptr_ty, sslot, 0);
                all_dsts.push((ptr, slot));
            }
        }
        let (out_pi_ptr, out_pj_ptr) = if need_bary {
            let pi_slot = *self.wave_tex_saved_pi_slot.get_or_insert_with(|| {
                self.fb.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    256,
                    4,
                ))
            });
            let pj_slot = *self.wave_tex_saved_pj_slot.get_or_insert_with(|| {
                self.fb.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    256,
                    4,
                ))
            });
            (
                self.fb.ins().stack_addr(self.ptr_ty, pi_slot, 0),
                self.fb.ins().stack_addr(self.ptr_ty, pj_slot, 0),
            )
        } else {
            let null_p = self.fb.ins().iconst(self.ptr_ty, 0);
            (null_p, null_p)
        };
        if all_dsts.is_empty() && !need_bary {
            self.fs_preeval_done = true;
            self.wave_tex_skip_main_bary = true;
            return;
        }
        let dsts_ptr = if all_dsts.is_empty() {
            self.fb.ins().iconst(self.ptr_ty, 0)
        } else {
            let stride = core::mem::size_of::<WaveVaryingDst>() as u32;
            let arr_slot = self.fb.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                (all_dsts.len() as u32) * stride,
                3,
            ));
            let base = self.fb.ins().stack_addr(self.ptr_ty, arr_slot, 0);
            for (k, &(dst_ptr, slot)) in all_dsts.iter().enumerate() {
                let off = (k * (stride as usize)) as i32;
                self.fb
                    .ins()
                    .store(mf, dst_ptr, base, off + offset_of!(WaveVaryingDst, dst) as i32);
                let slot_v = self.fb.ins().iconst(types::I32, slot as i64);
                self.fb.ins().store(
                    mf,
                    slot_v,
                    base,
                    off + offset_of!(WaveVaryingDst, slot) as i32,
                );
            }
            base
        };
        let num_slots_v = self.fb.ins().iconst(types::I32, all_dsts.len() as i64);
        self.fb.ins().call(
            self.math.eval_wave_persp_varyings,
            &[
                self.fs_tri_ptr,
                self.fs_tile_px_x,
                self.fs_tile_px_y,
                qm,
                out_pi_ptr,
                out_pj_ptr,
                dsts_ptr,
                num_slots_v,
            ],
        );
        self.fs_preeval_done = true;
        self.wave_tex_skip_main_bary = true;
    }

    fn try_direct_wave_tex_level0(
        spv: &SpirvModule,
        entry_blk: &SpirvBlock,
        plan: &WaveTexPlan,
        inst_to_sample: &HashMap<usize, usize>,
    ) -> Option<Vec<(usize, usize, usize)>> {
        if plan.levels_insts.len() != 1 || plan.levels_samples.is_empty() {
            return None;
        }
        // Check all level-0 samples are plain 2D non-arrayed, non-proj, non-dref, no per-lane extra.
        for &s_idx in &plan.levels_samples[0] {
            let s = &plan.samples[s_idx];
            if s.site_desc.dim_kind != 0
                || s.site_desc.is_arrayed
                || s.is_proj
                || s.is_dref
                || ((s.is_explicit || s.site_desc.has_bias) && s.uniform_lod_offset.is_none())
            {
                return None;
            }
        }
        // Track constant-offset smooth FsInput pointers and smooth slot vectors through level 0.
        #[derive(Clone)]
        enum DirectPtr {
            SmoothInput { base_slot: usize, ty_id: u32 },
        }
        let mut ptrs: HashMap<u32, DirectPtr> = HashMap::new();
        for gv in spv.global_vars.values() {
            if gv.storage_class == StorageClass::Input
                && gv.decorations.builtin.is_none()
                && !gv.decorations.flat
                && !gv.decorations.no_perspective
                && !gv.decorations.sample
            {
                let loc = gv.decorations.location.unwrap_or(0) as usize;
                let comp = gv.decorations.component.unwrap_or(0) as usize;
                ptrs.insert(
                    gv.id,
                    DirectPtr::SmoothInput {
                        base_slot: loc * 4 + comp,
                        ty_id: gv.pointee_ty,
                    },
                );
            }
        }
        let mut vals: HashMap<u32, Vec<usize>> = HashMap::new();
        let mut out_uvs: Vec<(usize, usize, usize)> = Vec::with_capacity(plan.levels_samples[0].len());

        for &inst_idx in &plan.levels_insts[0] {
            let inst = &entry_blk.instructions[inst_idx];
            if let Some(&s_idx) = inst_to_sample
                .get(&inst_idx)
                .filter(|&&si| plan.samples[si].level == 0)
            {
                let coord_id = *inst.operands.get(3)?;
                let slots = vals.get(&coord_id)?;
                if slots.len() < 2 {
                    return None;
                }
                out_uvs.push((s_idx, slots[0], slots[1]));
                continue;
            }
            if let Some(&alias_id) = plan.load_alias.get(&inst_idx) {
                let rid = inst.result_id?;
                let v = vals.get(&alias_id)?.clone();
                vals.insert(rid, v);
                continue;
            }
            match inst.op {
                Op::Load => {
                    let rid = inst.result_id?;
                    let rty = inst.result_type?;
                    let ptr_id = *inst.operands.get(2)?;
                    if spv
                        .global_vars
                        .get(&ptr_id)
                        .is_some_and(|g| g.storage_class == StorageClass::UniformConstant)
                    {
                        continue;
                    }
                    // Restrict direct Op::Load to f32 scalar / f32 vector only: aggregates
                    // (Struct / Array / Matrix) flatten differently from Op::CompositeExtract
                    // member indices and carry per-member interpolation qualifiers; let
                    // Op::AccessChain handle aggregate members instead.
                    let is_f32_scalar_or_vec = match spv.types.get(&rty) {
                        Some(SpirvType::Float { width: 32 }) => true,
                        Some(SpirvType::Vector { elem_ty, .. }) => {
                            matches!(spv.types.get(elem_ty), Some(SpirvType::Float { width: 32 }))
                        }
                        _ => false,
                    };
                    if !is_f32_scalar_or_vec {
                        return None;
                    }
                    let DirectPtr::SmoothInput { base_slot, .. } = ptrs.get(&ptr_id)?;
                    let mut leaves = Vec::new();
                    collect_stage_io_leaf_slots(spv, rty, *base_slot, &mut leaves);
                    if leaves.is_empty() || leaves.iter().any(|&(_, t)| t != types::F32X4) {
                        return None;
                    }
                    vals.insert(rid, leaves.into_iter().map(|(s, _)| s).collect());
                }
                Op::SampledImage | Op::Image => {}
                Op::CopyObject => {
                    let rid = inst.result_id?;
                    let src = *inst.operands.get(2)?;
                    if let Some(p) = ptrs.get(&src).cloned() {
                        ptrs.insert(rid, p);
                    } else if let Some(v) = vals.get(&src).cloned() {
                        vals.insert(rid, v);
                    } else {
                        return None;
                    }
                }
                Op::AccessChain | Op::InBoundsAccessChain => {
                    let rid = inst.result_id?;
                    let base_id = *inst.operands.get(2)?;
                    let DirectPtr::SmoothInput {
                        mut base_slot,
                        mut ty_id,
                    } = ptrs.get(&base_id)?.clone();
                    for &idx_id in &inst.operands[3..] {
                        let k = match spv.consts.get(&idx_id) {
                            Some(SpirvConst::Scalar { bits, .. }) => *bits as usize,
                            _ => return None,
                        };
                        match spv.types.get(&ty_id) {
                            Some(SpirvType::Struct { member_tys, .. }) => {
                                let mty = *member_tys.get(k)?;
                                if spv.member_builtins.contains_key(&(ty_id, k as u32))
                                    || spv.member_flat.contains(&(ty_id, k as u32))
                                    || spv.member_no_perspective.contains(&(ty_id, k as u32))
                                    || spv.member_sample.contains(&(ty_id, k as u32))
                                {
                                    return None;
                                }
                                base_slot = stage_io_member_slot(spv, ty_id, k, base_slot);
                                ty_id = mty;
                            }
                            Some(SpirvType::Vector { elem_ty, count }) => {
                                if k >= (*count as usize) {
                                    return None;
                                }
                                base_slot = base_slot.checked_add(k)?;
                                ty_id = *elem_ty;
                            }
                            Some(SpirvType::Array {
                                elem_ty,
                                len_const_id,
                                ..
                            }) => {
                                if let Some(arr_len) = spv.const_as_u32(*len_const_id) {
                                    if k >= (arr_len as usize) {
                                        return None;
                                    }
                                }
                                let locs = stage_io_type_locations(spv, *elem_ty).max(1);
                                let delta = k.checked_mul(locs)?.checked_mul(4)?;
                                base_slot = base_slot.checked_add(delta)?;
                                ty_id = *elem_ty;
                            }
                            _ => return None,
                        }
                    }
                    ptrs.insert(rid, DirectPtr::SmoothInput { base_slot, ty_id });
                }
                Op::CompositeExtract => {
                    let rid = inst.result_id?;
                    let src = *inst.operands.get(2)?;
                    let sv = vals.get(&src)?;
                    if inst.operands.len() != 4 {
                        return None;
                    }
                    let idx = inst.operands[3] as usize;
                    vals.insert(rid, vec![*sv.get(idx)?]);
                }
                Op::CompositeConstruct => {
                    let rid = inst.result_id?;
                    let mut out = Vec::new();
                    for &op_id in &inst.operands[2..] {
                        out.extend_from_slice(vals.get(&op_id)?);
                    }
                    vals.insert(rid, out);
                }
                Op::VectorShuffle => {
                    let rid = inst.result_id?;
                    let v1 = vals.get(inst.operands.get(2)?)?;
                    let v2 = vals.get(inst.operands.get(3)?)?;
                    let n1 = v1.len();
                    let mut out = Vec::new();
                    for &sel in &inst.operands[4..] {
                        let s = sel as usize;
                        if s < n1 {
                            out.push(v1[s]);
                        } else {
                            out.push(*v2.get(s - n1)?);
                        }
                    }
                    vals.insert(rid, out);
                }
                _ => return None,
            }
        }
        if out_uvs.len() == plan.levels_samples[0].len() {
            Some(out_uvs)
        } else {
            None
        }
    }

    pub(super) fn emit_wave_tex_prepasses(
        &mut self,
        is_fast_fs: bool,
        is_fast_persp: bool,
        wave_width: Value,
        num_strips: Value,
        exec_mask_u64: Value,
        fs_active_qmask_opt: Option<Value>,
        bit_lanes_v: Value,
        all_ones_v: Value,
    ) -> Result<(), CompileError> {
        let plan = plan_wave_tex_batches(self.spv, self.func);
        if plan.samples.is_empty() {
            return Ok(());
        }
        let Some(entry_blk) = self.func.blocks.first() else {
            return Ok(());
        };
        let req_size = core::mem::size_of::<TexWaveRequest>() as u32;
        let mut slots = Vec::with_capacity(plan.samples.len());
        let mut site_ids = Vec::with_capacity(plan.samples.len());
        let mut inst_to_sample = HashMap::with_capacity(plan.samples.len());
        for (i, s) in plan.samples.iter().enumerate() {
            let Some(sid) = self.register_sample_site(s.site_desc) else {
                return Ok(());
            };
            let slot = self
                .fb
                .create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, req_size, 4));
            slots.push(slot);
            site_ids.push(sid);
            inst_to_sample.insert(s.inst_idx, i);
        }

        // FastPerspNoDepth + direct level-0 smooth UV texture batch: replace Loop 1 completely
        // with ONE native-SIMD `eval_wave_persp_varyings` call writing UVs directly into
        // `TexWaveRequest.data[0..1]` and main-loop smooth varyings into L1 stack slots!
        if is_fast_persp && !self.fs_static.uses_nopersp_varyings {
            if let Some(qm) = fs_active_qmask_opt {
                if let Some(direct_uvs) =
                    Self::try_direct_wave_tex_level0(self.spv, entry_blk, &plan, &inst_to_sample)
                {
                    self.wave_tex_entry_label = entry_blk.label_id;
                    self.wave_tex_skip_entry = plan.skip_in_entry_block.clone();
                    let run_blk = self.fb.create_block();
                    let done_blk = self.fb.create_block();
                    let any = self.fb.ins().icmp_imm_u(IntCC::NotEqual, qm, 0);
                    self.fb.ins().brif(any, run_blk, &[], done_blk, &[]);
                    self.fb.switch_to_block(run_blk);
                    self.maybe_seal(run_blk);

                    let data_base = offset_of!(TexWaveRequest, data) as i64;
                    let mut direct_dsts = Vec::with_capacity(direct_uvs.len() * 2);
                    for &(s_idx, u_slot, v_slot) in &direct_uvs {
                        let req_ptr = self.fb.ins().stack_addr(self.ptr_ty, slots[s_idx], 0);
                        let u_ptr = self.fb.ins().iadd_imm_u(req_ptr, data_base);
                        let v_ptr = self.fb.ins().iadd_imm_u(req_ptr, data_base + 256);
                        direct_dsts.push((u_ptr, u_slot));
                        direct_dsts.push((v_ptr, v_slot));
                    }
                    let (main_slots, need_bary): (&[usize], bool) =
                        if !plan.main_conservative && plan.main_smooth_slots.len() <= 16 {
                            (&plan.main_smooth_slots, false)
                        } else {
                            (&[], plan.main_needs_persp)
                        };
                    self.emit_fast_persp_preeval_call(qm, &direct_dsts, main_slots, need_bary);

                    let mf = MemFlagsData::trusted();
                    let qmask_i16 = self.fb.ins().ireduce(types::I16, qm);
                    let lane_cnt = self.fb.ins().iconst(types::I32, 64);
                    for &s_idx in &plan.levels_samples[0] {
                        let s = &plan.samples[s_idx];
                        let slot = slots[s_idx];
                        let req_ptr = self.fb.ins().stack_addr(self.ptr_ty, slot, 0);
                        let iset = (s.img_set as usize).min(MAX_DESCRIPTOR_SETS - 1);
                        let ibind = (s.img_binding as usize).min(MAX_BINDINGS_PER_SET - 1);
                        let sset = (s.samp_set as usize).min(MAX_DESCRIPTOR_SETS - 1);
                        let sbind = (s.samp_binding as usize).min(MAX_BINDINGS_PER_SET - 1);
                        let img_off = (offset_of!(DescriptorTable, images)
                            + (iset * MAX_BINDINGS_PER_SET + ibind)
                                * core::mem::size_of::<DescriptorImageBinding>())
                            as i64;
                        let samp_off = (offset_of!(DescriptorTable, samplers)
                            + (sset * MAX_BINDINGS_PER_SET + sbind)
                                * core::mem::size_of::<DescriptorSamplerBinding>())
                            as i64;
                        let img_ptr = self.fb.ins().iadd_imm_u(self.desc_table_ptr, img_off);
                        let samp_ptr = self.fb.ins().iadd_imm_u(self.desc_table_ptr, samp_off);
                        let flags_v = self.fb.ins().iconst(types::I32, s.flags as i64);
                        let lod_off_v = self.fb.ins().f32const(s.uniform_lod_offset.unwrap_or(0.0));
                        self.fb.ins().store(
                            mf,
                            img_ptr,
                            req_ptr,
                            offset_of!(TexWaveRequest, img) as i32,
                        );
                        self.fb.ins().store(
                            mf,
                            samp_ptr,
                            req_ptr,
                            offset_of!(TexWaveRequest, samp) as i32,
                        );
                        self.fb.ins().store(
                            mf,
                            lane_cnt,
                            req_ptr,
                            offset_of!(TexWaveRequest, lane_count) as i32,
                        );
                        self.fb.ins().store(
                            mf,
                            flags_v,
                            req_ptr,
                            offset_of!(TexWaveRequest, flags) as i32,
                        );
                        self.fb.ins().store(
                            mf,
                            lod_off_v,
                            req_ptr,
                            offset_of!(TexWaveRequest, lod_offset) as i32,
                        );
                        self.fb.ins().store(
                            mf,
                            qmask_i16,
                            req_ptr,
                            offset_of!(TexWaveRequest, active_quad_mask) as i32,
                        );
                        let fn_off = (offset_of!(DescriptorTable, site_wave_fns)
                            + site_ids[s_idx] * core::mem::size_of::<usize>())
                            as i32;
                        let fn_ptr = self.fb.ins().load(
                            self.ptr_ty,
                            mf.with_readonly(),
                            self.desc_table_ptr,
                            fn_off,
                        );
                        self.fb
                            .ins()
                            .call_indirect(self.math.sample_wave_sig, fn_ptr, &[req_ptr]);
                        self.wave_tex_ready.insert(
                            s.result_id,
                            WaveTexSlotInfo {
                                slot,
                                is_dref: s.is_dref,
                            },
                        );
                    }
                    self.fb.ins().jump(done_blk, &[]);
                    self.fb.switch_to_block(done_blk);
                    self.maybe_seal(done_blk);
                    return Ok(());
                }

                // Non-direct wave-tex (UV math / dependent taps / 3D / cube): still pre-evaluate
                // all smooth varyings once in native-width SIMD so Loop 1 & Loop 2 skip barycentrics!
                let smooth_slots: Vec<usize> = self
                    .fs_static
                    .pulled_input_slots
                    .iter()
                    .filter_map(|&(s, flat, nopersp)| (!flat && !nopersp).then_some(s))
                    .collect();
                if !smooth_slots.is_empty() {
                    let run_blk = self.fb.create_block();
                    let done_blk = self.fb.create_block();
                    let any = self.fb.ins().icmp_imm_u(IntCC::NotEqual, qm, 0);
                    self.fb.ins().brif(any, run_blk, &[], done_blk, &[]);
                    self.fb.switch_to_block(run_blk);
                    self.maybe_seal(run_blk);
                    if smooth_slots.len() <= 16 {
                        self.emit_fast_persp_preeval_call(qm, &[], &smooth_slots, false);
                    } else {
                        self.emit_fast_persp_preeval_call(qm, &[], &[], true);
                    }
                    self.fb.ins().jump(done_blk, &[]);
                    self.fb.switch_to_block(done_blk);
                    self.maybe_seal(done_blk);
                } else {
                    self.fs_preeval_done = true;
                    self.wave_tex_skip_main_bary = true;
                }
            }
        }

        // Can the main strip loop skip recomputing `(b1, b2, persp_i, persp_j)`?
        let can_skip_main_bary = !self.fs_preeval_done
            && !self.fs_static.uses_pixel_xy()
            && !plan.main_needs_linear_bary
            && if is_fast_fs {
                !plan.main_needs_persp
            } else {
                !plan.main_needs_persp || self.fs_static.uses_smooth_varyings
            };
        let mut save_persp_slots: Option<(StackSlot, StackSlot)> = None;
        if can_skip_main_bary {
            self.wave_tex_skip_main_bary = true;
            if !is_fast_fs && plan.main_needs_persp {
                let pi_slot = self.fb.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    256,
                    4,
                ));
                let pj_slot = self.fb.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    256,
                    4,
                ));
                self.wave_tex_saved_pi_slot = Some(pi_slot);
                self.wave_tex_saved_pj_slot = Some(pj_slot);
                save_persp_slots = Some((pi_slot, pj_slot));
            }
        }

        self.wave_tex_entry_label = entry_blk.label_id;
        self.wave_tex_skip_entry = plan.skip_in_entry_block.clone();
        let active_qmask_var = self.fb.declare_var(types::I32);
        let init_qmask = if is_fast_fs {
            self.fb.ins().iconst(types::I32, 0xFFFF)
        } else if let Some(qm) = fs_active_qmask_opt {
            qm
        } else {
            self.fb.ins().iconst(types::I32, 0)
        };
        self.fb.def_var(active_qmask_var, init_qmask);

        for lvl in 0..plan.levels_insts.len() {
            let strip_var = self.fb.declare_var(types::I32);
            let zero_i32 = self.fb.ins().iconst(types::I32, 0);
            self.fb.def_var(strip_var, zero_i32);
            let rem_var_opt = fs_active_qmask_opt.map(|qm| {
                let rv = self.fb.declare_var(types::I32);
                self.fb.def_var(rv, qm);
                rv
            });
            let loop_hdr = self.fb.create_block();
            let strip_next = self.fb.create_block();
            let after_loop = self.fb.create_block();

            let strip = if is_fast_fs {
                self.fb.ins().jump(loop_hdr, &[]);
                self.fb.switch_to_block(loop_hdr);
                let s = self.fb.use_var(strip_var);
                let su64 = self.fb.ins().uextend(types::I64, s);
                self.strip_byte_off = self.fb.ins().ishl_imm_u(su64, 4);
                self.fb.def_var(self.exec_mask_var, all_ones_v);
                self.fb.def_var(self.alive_mask_var, all_ones_v);
                self.fb.def_var(self.fs_live_mask_var, all_ones_v);
                s
            } else if let (Some(qm), Some(rem_var)) = (fs_active_qmask_opt, rem_var_opt) {
                let any = self.fb.ins().icmp_imm_u(IntCC::NotEqual, qm, 0);
                self.fb.ins().brif(any, loop_hdr, &[], after_loop, &[]);
                self.fb.switch_to_block(loop_hdr);
                let rem = self.fb.use_var(rem_var);
                let s = self.fb.ins().ctz(rem);
                let rem_m1 = self.fb.ins().iadd_imm_u(rem, -1);
                let rem_next = self.fb.ins().band(rem, rem_m1);
                self.fb.def_var(rem_var, rem_next);
                let su64 = self.fb.ins().uextend(types::I64, s);
                self.strip_byte_off = self.fb.ins().ishl_imm_u(su64, 4);
                if is_fast_persp {
                    self.fb.def_var(self.exec_mask_var, all_ones_v);
                } else {
                    let shift_amt = self.fb.ins().ishl_imm_u(s, 2);
                    let shift_i64 = self.fb.ins().uextend(types::I64, shift_amt);
                    let shifted = self.fb.ins().ushr(exec_mask_u64, shift_i64);
                    let nibble = self.fb.ins().band_imm_u(shifted, 0xF);
                    let nib_i32 = self.fb.ins().ireduce(types::I32, nibble);
                    let nib_v = self.fb.ins().splat(types::I32X4, nib_i32);
                    let masked = self.fb.ins().band(nib_v, bit_lanes_v);
                    let exec_v = self.fb.ins().icmp(IntCC::Equal, masked, bit_lanes_v);
                    self.fb.def_var(self.exec_mask_var, exec_v);
                }
                self.fb.def_var(self.alive_mask_var, all_ones_v);
                self.fb.def_var(self.fs_live_mask_var, all_ones_v);
                s
            } else {
                let run_check = if lvl == 0 {
                    self.fb.ins().icmp_imm_u(IntCC::NotEqual, num_strips, 0)
                } else {
                    let am = self.fb.use_var(active_qmask_var);
                    self.fb.ins().icmp_imm_u(IntCC::NotEqual, am, 0)
                };
                self.fb.ins().brif(run_check, loop_hdr, &[], after_loop, &[]);
                self.fb.switch_to_block(loop_hdr);
                let s = self.fb.use_var(strip_var);
                let strip_body = self.fb.create_block();
                let shift_amt = self.fb.ins().ishl_imm_u(s, 2);
                let shift_i64 = self.fb.ins().uextend(types::I64, shift_amt);
                let shifted = self.fb.ins().ushr(exec_mask_u64, shift_i64);
                let nibble = self.fb.ins().band_imm_u(shifted, 0xF);
                let has_any = self.fb.ins().icmp_imm_u(IntCC::NotEqual, nibble, 0);
                self.fb.ins().brif(has_any, strip_body, &[], strip_next, &[]);
                self.fb.switch_to_block(strip_body);
                self.maybe_seal(strip_body);
                if lvl == 0 {
                    let one = self.fb.ins().iconst(types::I32, 1);
                    let qbit = self.fb.ins().ishl(one, s);
                    let cur = self.fb.use_var(active_qmask_var);
                    let upd = self.fb.ins().bor(cur, qbit);
                    self.fb.def_var(active_qmask_var, upd);
                }
                let su64 = self.fb.ins().uextend(types::I64, s);
                self.strip_byte_off = self.fb.ins().ishl_imm_u(su64, 4);
                let nib_i32 = self.fb.ins().ireduce(types::I32, nibble);
                let nib_v = self.fb.ins().splat(types::I32X4, nib_i32);
                let masked = self.fb.ins().band(nib_v, bit_lanes_v);
                let exec_v = self.fb.ins().icmp(IntCC::Equal, masked, bit_lanes_v);
                self.fb.def_var(self.exec_mask_var, exec_v);
                self.fb.def_var(self.alive_mask_var, all_ones_v);
                self.fb.def_var(self.fs_live_mask_var, all_ones_v);
                s
            };

            if self.fs_preeval_done {
                if let (Some(pi_slot), Some(pj_slot)) =
                    (self.wave_tex_saved_pi_slot, self.wave_tex_saved_pj_slot)
                {
                    let mf = MemFlagsData::trusted();
                    let pi_base = self.fb.ins().stack_addr(self.ptr_ty, pi_slot, 0);
                    let pj_base = self.fb.ins().stack_addr(self.ptr_ty, pj_slot, 0);
                    let pi_addr = self.fb.ins().iadd(pi_base, self.strip_byte_off);
                    let pj_addr = self.fb.ins().iadd(pj_base, self.strip_byte_off);
                    self.fs_persp_i_v = self.fb.ins().load(types::F32X4, mf, pi_addr, 0);
                    self.fs_persp_j_v = self.fb.ins().load(types::F32X4, mf, pj_addr, 0);
                }
            } else {
                self.emit_fs_prepass_quad_coords(strip, is_fast_fs);
                if lvl == 0 {
                    if let Some((pi_slot, pj_slot)) = save_persp_slots {
                        let mf = MemFlagsData::trusted();
                        let pi_base = self.fb.ins().stack_addr(self.ptr_ty, pi_slot, 0);
                        let pj_base = self.fb.ins().stack_addr(self.ptr_ty, pj_slot, 0);
                        let pi_addr = self.fb.ins().iadd(pi_base, self.strip_byte_off);
                        let pj_addr = self.fb.ins().iadd(pj_base, self.strip_byte_off);
                        self.fb.ins().store(mf, self.fs_persp_i_v, pi_addr, 0);
                        self.fb.ins().store(mf, self.fs_persp_j_v, pj_addr, 0);
                    }
                }
            }
            self.ptrs.clear();
            self.resources.clear();
            self.ssa_vars.clear();
            self.fs_strip_varying_cache.clear();
            self.fs_strip_centroid_bary = [None, None];
            self.sincos_cache.clear();
            self.cf_depth = 0;

            for &inst_idx in &plan.levels_insts[lvl] {
                let inst = &entry_blk.instructions[inst_idx];
                if let Some(&s_idx) = inst_to_sample
                    .get(&inst_idx)
                    .filter(|&&si| plan.samples[si].level == lvl)
                {
                    self.emit_wave_tex_store_coords(inst, &plan.samples[s_idx], slots[s_idx])?;
                } else if let Some(&alias_val_id) = plan.load_alias.get(&inst_idx) {
                    let (rt, rid) = self.inst_result_pair(inst)?;
                    let v = self.eval_val(alias_val_id)?;
                    self.define_ssa(rid, rt, v);
                } else {
                    self.emit_inst(inst)?;
                }
            }

            self.fb.ins().jump(strip_next, &[]);
            self.fb.switch_to_block(strip_next);
            self.maybe_seal(strip_next);
            if let Some(rem_var) = rem_var_opt {
                let rem_cur = self.fb.use_var(rem_var);
                let more = self.fb.ins().icmp_imm_u(IntCC::NotEqual, rem_cur, 0);
                self.fb.ins().brif(more, loop_hdr, &[], after_loop, &[]);
            } else {
                let cur_s = self.fb.use_var(strip_var);
                let next_s = self.fb.ins().iadd_imm_u(cur_s, 1);
                self.fb.def_var(strip_var, next_s);
                let more = self.fb.ins().icmp(IntCC::UnsignedLessThan, next_s, num_strips);
                self.fb.ins().brif(more, loop_hdr, &[], after_loop, &[]);
            }
            self.maybe_seal(loop_hdr);

            self.fb.switch_to_block(after_loop);
            self.maybe_seal(after_loop);

            let done_blk = if is_fast_fs {
                after_loop
            } else {
                let d = self.fb.create_block();
                let e = self.fb.create_block();
                let am = self.fb.use_var(active_qmask_var);
                let any = self.fb.ins().icmp_imm_u(IntCC::NotEqual, am, 0);
                self.fb.ins().brif(any, d, &[], e, &[]);
                self.fb.switch_to_block(d);
                self.maybe_seal(d);
                e
            };

            let mf = MemFlagsData::trusted();
            let qmask_val = self.fb.use_var(active_qmask_var);
            let qmask_i16 = self.fb.ins().ireduce(types::I16, qmask_val);
            let lane_cnt = if is_fast_fs {
                self.fb.ins().iconst(types::I32, 64)
            } else {
                wave_width
            };
            for &s_idx in &plan.levels_samples[lvl] {
                let s = &plan.samples[s_idx];
                let slot = slots[s_idx];
                let req_ptr = self.fb.ins().stack_addr(self.ptr_ty, slot, 0);
                let iset = (s.img_set as usize).min(MAX_DESCRIPTOR_SETS - 1);
                let ibind = (s.img_binding as usize).min(MAX_BINDINGS_PER_SET - 1);
                let sset = (s.samp_set as usize).min(MAX_DESCRIPTOR_SETS - 1);
                let sbind = (s.samp_binding as usize).min(MAX_BINDINGS_PER_SET - 1);
                let img_off = (offset_of!(DescriptorTable, images)
                    + (iset * MAX_BINDINGS_PER_SET + ibind)
                        * core::mem::size_of::<DescriptorImageBinding>()) as i64;
                let samp_off = (offset_of!(DescriptorTable, samplers)
                    + (sset * MAX_BINDINGS_PER_SET + sbind)
                        * core::mem::size_of::<DescriptorSamplerBinding>()) as i64;
                let img_ptr = self.fb.ins().iadd_imm_u(self.desc_table_ptr, img_off);
                let samp_ptr = self.fb.ins().iadd_imm_u(self.desc_table_ptr, samp_off);
                let flags_v = self.fb.ins().iconst(types::I32, s.flags as i64);
                let lod_off_v = self.fb.ins().f32const(s.uniform_lod_offset.unwrap_or(0.0));
                self.fb.ins().store(mf, img_ptr, req_ptr, offset_of!(TexWaveRequest, img) as i32);
                self.fb.ins().store(mf, samp_ptr, req_ptr, offset_of!(TexWaveRequest, samp) as i32);
                self.fb.ins().store(mf, lane_cnt, req_ptr, offset_of!(TexWaveRequest, lane_count) as i32);
                self.fb.ins().store(mf, flags_v, req_ptr, offset_of!(TexWaveRequest, flags) as i32);
                self.fb.ins().store(mf, lod_off_v, req_ptr, offset_of!(TexWaveRequest, lod_offset) as i32);
                self.fb.ins().store(mf, qmask_i16, req_ptr, offset_of!(TexWaveRequest, active_quad_mask) as i32);

                let fn_off = (offset_of!(DescriptorTable, site_wave_fns)
                    + site_ids[s_idx] * core::mem::size_of::<usize>()) as i32;
                let fn_ptr = self.fb.ins().load(self.ptr_ty, mf.with_readonly(), self.desc_table_ptr, fn_off);
                self.fb.ins().call_indirect(self.math.sample_wave_sig, fn_ptr, &[req_ptr]);

                self.wave_tex_ready.insert(
                    s.result_id,
                    WaveTexSlotInfo {
                        slot,
                        is_dref: s.is_dref,
                    },
                );
            }

            if !is_fast_fs {
                self.fb.ins().jump(done_blk, &[]);
                self.fb.switch_to_block(done_blk);
                self.maybe_seal(done_blk);
            }
        }
        Ok(())
    }

    pub(super) fn update_target_phis(&mut self, from_label: u32, target_label: u32) -> Result<(), CompileError> {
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
                        let (addrs, bounds) = self.emit_ptr_to_raw_addrs_and_bounds(&p)?;
                        (addrs.to_vec(), bounds)
                    } else {
                        (self.eval_val(val_id)?.as_components(), None)
                    };
                    let old_vals: Vec<Value> = vars.iter().map(|&v| self.fb.use_var(v)).collect();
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
                            if let Ok((_, Some((bb, ee)))) = self.emit_ptr_to_raw_addrs_and_bounds(&p)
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

    pub(super) fn masked_select(&mut self, mask_i32x4: Value, true_v: Value, false_v: Value) -> Value {
        let vty = self.fb.func.dfg.value_type(true_v);
        if vty == types::F32X4 {
            let ti = self.fb.ins().bitcast(types::I32X4, MemFlagsData::new(), true_v);
            let fi = self.fb.ins().bitcast(types::I32X4, MemFlagsData::new(), false_v);
            let sel = self.fb.ins().bitselect(mask_i32x4, ti, fi);
            self.fb.ins().bitcast(types::F32X4, MemFlagsData::new(), sel)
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
            if self.fb.func.dfg.value_type(true_vals[i]) == types::I64 && i + 4 <= n {
                for lane in 0..4u8 {
                    let m = self.fb.ins().extractlane(mask_i32x4, lane);
                    let on = self.fb.ins().icmp_imm_u(IntCC::NotEqual, m, 0);
                    let sel = self
                        .fb
                        .ins()
                        .select(on, true_vals[i + lane as usize], false_vals[i + lane as usize]);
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

    pub(super) fn emit_region(
        &mut self,
        start_label: u32,
        stop_label: Option<u32>,
        loop_ctx: Option<LoopCtx>,
        switch_ctx: Option<&SwitchCtx>,
    ) -> Result<(), CompileError> {
        const MAX_REGION_DEPTH: u32 = 64;
        if self.region_depth >= MAX_REGION_DEPTH {
            return Err(CompileError::Unsupported(
                "control-flow region nesting exceeds maximum depth (64)".into(),
            ));
        }
        self.region_depth += 1;
        let mut entered: Vec<u32> = Vec::new();
        let res = self.emit_region_inner(start_label, stop_label, loop_ctx, switch_ctx, &mut entered);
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

            let check_skip = self.call_depth == 0
                && !self.wave_tex_skip_entry.is_empty()
                && cur_label == self.wave_tex_entry_label;
            for (inst_idx, inst) in blk.instructions.iter().enumerate() {
                if inst.op == Op::Phi || (check_skip && self.wave_tex_skip_entry.contains(&inst_idx))
                {
                    continue;
                }
                self.emit_inst(inst)?;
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
                        && self.region_has_subgroup_sync(
                            &[*true_block, *false_block],
                            &[merge_block],
                        );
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
                    self.fb.ins().brif(any_then, clif_then, &[], clif_check_else, &[]);

                    self.fb.switch_to_block(clif_then);
                    self.maybe_seal(clif_then);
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
                    self.fb.ins().brif(any_else, clif_else, &[], clif_merge, &[]);

                    self.fb.switch_to_block(clif_else);
                    self.maybe_seal(clif_else);
                    let em_val = self.fb.use_var(else_mask_var);
                    self.fb.def_var(self.exec_mask_var, em_val);
                    self.update_target_phis(cur_label, *false_block)?;
                    self.emit_branch_arm(*false_block, Some(merge_block), loop_ctx, switch_ctx)?;
                    self.cf_depth = saved_cf;
                    self.cf_boundary_labels.truncate(saved_blen);
                    self.fb.ins().jump(clif_merge, &[]);

                    self.fb.switch_to_block(clif_merge);
                    self.maybe_seal(clif_merge);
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
                                let c = self.fb.ins().icmp(IntCC::Equal, sel_comps[lane as usize], lit_v);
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
                        self.cf_boundary_labels.truncate(saved_blen);
                        self.fb.ins().jump(clif_next, &[]);

                        self.fb.switch_to_block(clif_next);
                        self.maybe_seal(clif_next);
                    }
                    self.cf_depth = saved_cf;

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

                    let inner_ctx = LoopCtx {
                        header_label: cur_label,
                        merge_label: merge_block,
                        continue_label: continue_block,
                        loop_active_var,
                        loop_cont_var,
                    };

                    let clif_hdr = self.fb.create_block();
                    let clif_body = self.fb.create_block();
                    let clif_cont = self.fb.create_block();
                    let clif_cont_exec = self.fb.create_block();
                    let clif_merge = self.fb.create_block();

                    // Pre-header guard keeps `clif_merge` out of `clif_hdr`'s domtree children
                    // so Cranelift egraph LICM stays active inside every SPIR-V loop!
                    let init_alive = self.fb.use_var(self.alive_mask_var);
                    let init_mask = self.fb.ins().band(outer_mask, init_alive);
                    let init_any = if sync_loop {
                        self.emit_sg_any_sync(init_mask)
                    } else {
                        self.fb.ins().vany_true(init_mask)
                    };
                    self.fb
                        .ins()
                        .brif(init_any, clif_hdr, &[], clif_merge, &[]);

                    self.fb.switch_to_block(clif_hdr);
                    let la = self.fb.use_var(loop_active_var);
                    let alive = self.fb.use_var(self.alive_mask_var);
                    let cur_loop_mask = self.fb.ins().band(la, alive);
                    if sync_loop {
                        self.fb.ins().jump(clif_body, &[]);
                    } else {
                        let any_active = self.fb.ins().vany_true(cur_loop_mask);
                        self.fb.ins().brif(any_active, clif_body, &[], clif_merge, &[]);
                    }

                    self.fb.switch_to_block(clif_body);
                    self.maybe_seal(clif_body);
                    self.fb.def_var(self.exec_mask_var, cur_loop_mask);
                    let z = self.splat_i32(0);
                    self.fb.def_var(loop_cont_var, z);

                    let saved_cf = self.cf_depth;
                    let saved_blen = self.cf_boundary_labels.len();
                    self.cf_boundary_labels.push(merge_block);
                    self.cf_boundary_labels.push(continue_block);
                    self.cf_depth = saved_cf + 1;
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
                                self.emit_region(*target, Some(merge_block), Some(inner_ctx), None)?;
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
                                )?;
                            } else if *true_block == *false_block {
                                let _ = self.eval_val(*cond_id)?;
                                self.update_target_phis(cur_label, *true_block)?;
                                self.emit_branch_arm(
                                    *true_block,
                                    Some(merge_block),
                                    Some(inner_ctx),
                                    None,
                                )?;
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
                                let em_val = self.fb.use_var(else_m_var);
                                self.fb.def_var(self.exec_mask_var, em_val);
                                self.update_target_phis(cur_label, *false_block)?;
                                self.emit_branch_arm(
                                    *false_block,
                                    Some(merge_block),
                                    Some(inner_ctx),
                                    None,
                                )?;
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
                    let any_cont = if let Some(cav) = cont_alive_var {
                        self.fb.def_var(cav, cont_alive);
                        self.emit_sg_any_sync(cont_alive)
                    } else {
                        self.fb.ins().vany_true(cont_alive)
                    };
                    #[cfg(feature = "hardened")]
                    let any_cont = {
                        let f_cur = self.fb.use_var(self.loop_fuel_var);
                        let f_next = self.fb.ins().iadd_imm_s(f_cur, -1);
                        self.fb.def_var(self.loop_fuel_var, f_next);
                        let has_fuel = self.fb.ins().icmp_imm_s(IntCC::SignedGreaterThan, f_next, 0);
                        self.fb.ins().band(any_cont, has_fuel)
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
                    self.cf_boundary_labels.truncate(saved_blen);
                    self.cf_boundary_labels.push(merge_block);
                    self.cf_boundary_labels.push(cur_label);
                    self.emit_region(continue_block, Some(cur_label), Some(inner_ctx), None)?;
                    self.cf_boundary_labels.truncate(saved_blen);
                    if let Some(&hdr_blk) = self.blocks_by_label.get(&cur_label) {
                        for inst in &hdr_blk.instructions {
                            if inst.op != Op::Phi {
                                self.emit_inst(inst)?;
                            }
                        }
                    }
                    self.cf_depth = saved_cf;
                    self.fb.ins().jump(clif_hdr, &[]);
                    self.maybe_seal(clif_hdr);

                    self.fb.switch_to_block(clif_merge);
                    self.maybe_seal(clif_merge);
                    let alive3 = self.fb.use_var(self.alive_mask_var);
                    let om_val = self.fb.use_var(outer_mask_var);
                    let mut restored = self.fb.ins().band(om_val, alive3);
                    if let Some(sc) = switch_ctx {
                        let sa = self.fb.use_var(sc.active_var);
                        restored = self.fb.ins().band(restored, sa);
                    }
                    self.fb.def_var(self.exec_mask_var, restored);
                    self.close_scoped_vars(&[om_idx, la_idx, lc_idx, ca_idx], bar_start);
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
                        let bm = self.fb.use_var(body_mask_var);
                        self.fb.def_var(self.exec_mask_var, bm);
                        self.update_target_phis(cur_label, body_blk)?;
                        let saved_cf = self.cf_depth;
                        self.cf_depth = saved_cf + 1;
                        self.emit_branch_arm(body_blk, stop_label, loop_ctx, switch_ctx)?;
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
                    let tm_val = match then_mask_var_opt {
                        Some(tmv) => self.fb.use_var(tmv),
                        None => then_mask,
                    };
                    self.fb.def_var(self.exec_mask_var, tm_val);
                    self.update_target_phis(cur_label, *true_block)?;
                    let saved_cf = self.cf_depth;
                    self.cf_depth = saved_cf + 1;
                    self.emit_branch_arm(*true_block, stop_label, loop_ctx, switch_ctx)?;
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
                    self.fb.ins().brif(any_else, clif_else, &[], clif_merge, &[]);

                    self.fb.switch_to_block(clif_else);
                    self.maybe_seal(clif_else);
                    let em_val = self.fb.use_var(else_mask_var);
                    self.fb.def_var(self.exec_mask_var, em_val);
                    self.update_target_phis(cur_label, *false_block)?;
                    self.emit_branch_arm(*false_block, stop_label, loop_ctx, switch_ctx)?;
                    self.cf_depth = saved_cf;
                    self.fb.ins().jump(clif_merge, &[]);

                    self.fb.switch_to_block(clif_merge);
                    self.maybe_seal(clif_merge);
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
                    let live = self.fb.use_var(self.fs_live_mask_var);
                    let new_live = self.fb.ins().band(live, not_em);
                    self.fb.def_var(self.fs_live_mask_var, new_live);
                    let killed = self.fb.use_var(self.fs_killed_mask_var);
                    let new_killed = self.fb.ins().bor(killed, em);
                    self.fb.def_var(self.fs_killed_mask_var, new_killed);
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
                            let (addrs, bounds) = self.emit_ptr_to_raw_addrs_and_bounds(&p)?;
                            (addrs.to_vec(), bounds)
                        } else {
                            (self.eval_val(*val_id)?.as_components(), None)
                        };
                        let ret_vars = &ret_slot.vars;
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
                            for (ci, (&rv, &ov)) in ret_comps.iter().zip(old_vals.iter()).enumerate()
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

        // 1. Evaluate / resolve all arguments in the caller's scope before mutating tables.
        let mut bound_ptrs: Vec<(u32, u32, PtrVal)> = Vec::new();
        let mut bound_res: Vec<(u32, ResourceVal)> = Vec::new();
        let mut bound_vals: Vec<(u32, u32, SimdVal)> = Vec::new();
        for (&(param_ty, param_id), &arg_id) in callee.params.iter().zip(arg_ids.iter()) {
            match self.spv.types.get(&param_ty) {
                Some(SpirvType::Pointer { .. }) => {
                    self.verify_ptr_storage_class(param_ty, arg_id, "OpFunctionCall")?;
                    let p = self.resolve_ptr(arg_id)?;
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
                        dyn_binding,
                        pointee_ty,
                    }) = self.resolve_ptr(arg_id)
                    {
                        let r = match self.spv.types.get(&pointee_ty) {
                            Some(SpirvType::SampledImage { image_ty }) => {
                                ResourceVal::SampledImage {
                                    img_set: set,
                                    img_binding: binding,
                                    img_dyn_binding: dyn_binding,
                                    samp_set: set,
                                    samp_binding: binding,
                                    samp_dyn_binding: dyn_binding,
                                    image_ty: *image_ty,
                                }
                            }
                            Some(SpirvType::Sampler) => ResourceVal::Sampler {
                                set,
                                binding,
                                dyn_binding,
                            },
                            _ => ResourceVal::Image {
                                set,
                                binding,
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
        let caller_killed = self.fb.use_var(self.fs_killed_mask_var);
        let caller_killed_var = self.new_tracked_var(types::I32X4, caller_killed);
        self.fb.def_var(self.alive_mask_var, caller_exec);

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
            let mut vars = Vec::with_capacity(comp_tys.len());
            if has_non_bda_ptr_lv {
                let z64 = self.fb.ins().iconst(types::I64, 0);
                if matches!(self.spv.types.get(&lv.pointee_ty), Some(SpirvType::Pointer { .. })) {
                    let (addrs, in_b, in_e) = if let Some(init_id) = lv.initializer {
                        self.verify_ptr_storage_class(lv.pointee_ty, init_id, "OpVariable")?;
                        let p = self.resolve_ptr(init_id)?;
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
            } else if let Some(init_id) = lv.initializer {
                let init_comps = self.eval_val(init_id)?.as_components();
                for (&vty, &val) in comp_tys.iter().zip(init_comps.iter()) {
                    vars.push(self.new_tracked_var(vty, val));
                }
            } else {
                for &vty in &comp_tys {
                    let z = self.zero_vec(vty);
                    vars.push(self.new_tracked_var(vty, z));
                }
            }
            self.local_vars.insert(lv.id, vars);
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
            });
        }

        // 4. Emit callee body inline!
        let fn_done_blk = self.fb.create_block();
        let callee_has_barriers = self.has_barrier_coroutine
            && (count_barriers_in_func(self.spv, callee, 0) > 0
                || (self.has_cross_strip_subgroup_ops
                    && func_has_cross_strip_subgroup_ops(self.spv, callee, 0)));
        self.fn_early_exit_stack.push(if !callee_has_barriers {
            Some(fn_done_blk)
        } else {
            None
        });
        let saved_callee_early_ret = core::mem::replace(&mut self.callee_early_returned, false);
        let saved_early_events = self.early_exit_events;
        self.call_depth += 1;
        let emit_res = if let Some(first_blk) = callee.blocks.first() {
            self.emit_region(first_blk.label_id, None, None, None)
        } else {
            Ok(())
        };
        self.call_depth -= 1;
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
        if self.is_uncond_local_lane() && !(self.stage == CompileStage::Fragment && self.uses_discard)
        {
            self.fb.def_var(self.alive_mask_var, ca);
            self.fb.def_var(self.exec_mask_var, ce);
        } else {
            if self.stage == CompileStage::Fragment && self.uses_discard {
                // Only clear lanes permanently killed by `OpKill`/`OpTerminateInvocation` inside
                // the callee; preserve fragment helper lanes and `OpDemoteToHelperInvocation`
                // lanes so screen-space derivatives remain valid after returning!
                let prev_k = self.fb.use_var(caller_killed_var);
                let cur_k = self.fb.use_var(self.fs_killed_mask_var);
                let not_prev_k = self.fb.ins().bnot(prev_k);
                let new_k = self.fb.ins().band(cur_k, not_prev_k);
                let not_new_k = self.fb.ins().bnot(new_k);
                ca = self.fb.ins().band(ca, not_new_k);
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
            if let Some((_sc, pointee_ty)) = ret_ptr_info {
                if slot.vars.len() == 4 {
                    self.ptrs.insert(
                        rid,
                        PtrVal::RawAddr {
                            addrs: [slot.vars[0], slot.vars[1], slot.vars[2], slot.vars[3]],
                            bounds: slot.ptr_bounds,
                            pointee_ty,
                            matrix_stride: 0,
                            row_major: false,
                            is_image: false,
                        },
                    );
                    self.ssa_types.insert(rid, ret_ty);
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
}
