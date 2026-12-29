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

//! Core `WaveLowerer` state, SIMD/pointer/resource value types, f16 quantization,
//! ray-query lowering, and SSA/constant evaluation.

use super::*;

// ============================================================================
// Unified Wide-Wave SIMD Lowerer (Compute / Vertex / Pull-Model Fragment)
// ============================================================================

#[derive(Clone)]
pub(super) enum SimdVal {
    Scalar(Value),      // F32X4 or I32X4 (bools = I32X4 -1/0 per lane)
    Vector(Vec<Value>), // 2..4 components, each F32X4 or I32X4
}

impl SimdVal {
    pub(super) fn as_scalar(&self) -> Result<Value, CompileError> {
        match self {
            Self::Scalar(v) => Ok(*v),
            Self::Vector(_) => Err(CompileError::Unsupported(
                "expected scalar SimdVal, found vector".into(),
            )),
        }
    }

    pub(super) fn as_components(&self) -> Vec<Value> {
        match self {
            Self::Scalar(v) => vec![*v],
            Self::Vector(vs) => vs.clone(),
        }
    }
}

#[derive(Clone)]
pub(super) enum SsaBinding {
    DirectScalar {
        def_blk: Block,
        arm: u32,
        epoch: u32,
        val: Value,
    },
    DirectVec {
        def_blk: Block,
        arm: u32,
        epoch: u32,
        vals: Vec<Value>,
    },
    VarScalar(Variable),
    VarVec(Vec<Variable>),
}

#[derive(Copy, Clone, Debug)]
pub(super) enum RayQueryStorage {
    /// Lives on the Cranelift stack (non-barrier shaders).
    Stack(StackSlot),
    /// Lives persistently inside the per-strip coroutine spill buffer (barrier shaders).
    Spill(u32),
}

/// Maximum cumulative `StackSlot` bytes per entry Cranelift function reserved for
/// `LocalStorage::Slot` backing of large/dynamically-indexed `Function`/`Private` arrays.
pub(super) const MAX_LOCAL_STACK_SLOT_BYTES: usize = 64 * 1024;
/// Tighter per-function `StackSlot` budget inside outlined `CallConv::Tail` helpers so even a
/// maximum 15-deep outlined call chain stays bounded (`64 KiB + 15 * 2 KiB = 94 KiB`) on small
/// Android (512 KiB–1 MiB) and musl worker thread stacks.
pub(super) const MAX_OUTLINED_LOCAL_STACK_SLOT_BYTES: usize = 2 * 1024;

#[derive(Clone)]
pub(super) enum LocalStorage {
    /// Traditional Cranelift SSA `Variable`s (1 per flattened component).
    Vars(Vec<Variable>),
    /// 16-byte-aligned Cranelift `StackSlot` storing `comp_tys.len()` SIMD4 (`F32X4`/`I32X4`)
    /// components contiguously (`comp_i` at byte offset `i * 16`, lane `L` at `i * 16 + L * 4`).
    Slot {
        slot: StackSlot,
        comp_tys: Vec<types::Type>,
    },
}

impl LocalStorage {
    #[inline]
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Vars(vs) => vs.len(),
            Self::Slot { comp_tys, .. } => comp_tys.len(),
        }
    }

    #[cfg(feature = "hardened")]
    #[inline]
    pub(super) fn same_allocation(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Vars(a), Self::Vars(b)) => !a.is_empty() && a.first() == b.first(),
            (Self::Slot { slot: a, .. }, Self::Slot { slot: b, .. }) => a == b,
            _ => false,
        }
    }
}

#[derive(Clone)]
pub(super) enum PtrVal {
    Local {
        storage: LocalStorage,
        comp_offset: usize,
        dyn_comp_offset: Option<Variable>,
        /// Per-lane OOB mask (`I32X4`, `-1` if any dynamic index was out of `[0, dim_len)`).
        dyn_oob: Option<Variable>,
        /// GCD stride (in flattened components) of dynamic index terms (0 if static).
        dyn_stride: usize,
        /// Exact maximum sum of `(dim_len - 1) * elem_stride` across dynamic index terms.
        dyn_max_offset: usize,
        pointee_ty: u32,
        /// Companion `(base, end)` byte-address bounds parallel to `vars` when this
        /// `Function`/`Private` variable (or aggregate thereof) holds non-BDA `VariablePointers`.
        ptr_bounds: Option<(Vec<Variable>, Vec<Variable>)>,
    },
    Builtin {
        builtin: BuiltIn,
        is_output: bool,
        comp: Option<usize>,
        dyn_comp: Option<Variable>,
        arr_len: usize,
        pointee_ty: u32,
    },
    /// Struct interface block (`Block`) containing BuiltIn and/or user varying members.
    StageBlock {
        struct_ty: u32,
        base_slot: usize,
        is_output: bool,
        flat: bool,
        no_perspective: bool,
        centroid: bool,
    },
    /// Vertex shader input attribute (`Location(loc)`).
    VsInput {
        scalar_slot: usize,
        dyn_slot: Option<Variable>,
        pointee_ty: u32,
    },
    /// Vertex shader output varying (`Location(loc)`).
    VsOutput {
        scalar_slot: usize,
        dyn_slot: Option<Variable>,
        pointee_ty: u32,
    },
    /// Geometry shader input array before vertex index is consumed (`gl_in[]`, `in T foo[]`, `in Block foo[]`, or builtin arrays).
    GsInputArray {
        builtin: Option<BuiltIn>,
        base_slot: usize,
        array_ty: u32,
        vert_ty: u32,
    },
    /// Geometry shader input interface block for one vertex (`gl_in[i]` or `gs_in[i]`).
    GsInputBlock {
        vert_ptr: Variable,
        struct_ty: u32,
        base_slot: usize,
    },
    /// Geometry shader per-vertex BuiltIn input (`gl_in[i].gl_Position` / `PointSize` / `ClipDistance` / `CullDistance`).
    GsInputBuiltin {
        vert_ptr: Variable,
        builtin: BuiltIn,
        comp: Option<usize>,
        dyn_comp: Option<Variable>,
        pointee_ty: u32,
    },
    /// Geometry shader per-vertex user varying input (`v_in[i]` / `gs_in[i].member`).
    GsInputVarying {
        vert_ptr: Variable,
        scalar_slot: usize,
        dyn_slot: Option<Variable>,
        pointee_ty: u32,
    },
    /// Geometry shader user varying output (`Location(loc)`).
    GsOutput {
        scalar_slot: usize,
        dyn_slot: Option<Variable>,
        pointee_ty: u32,
    },
    /// Fragment shader pull-model varying input (`Location(loc)`).
    FsInput {
        scalar_slot: usize,
        dyn_slot: Option<Variable>,
        flat: bool,
        no_perspective: bool,
        centroid: bool,
        pointee_ty: u32,
    },
    /// Fragment shader color output (`Location(loc)`).
    FsOutput {
        location: usize,
        comp_offset: usize,
        dyn_loc: Option<Variable>,
        dyn_comp: Option<Variable>,
        pointee_ty: u32,
    },
    Buffer {
        set: u32,
        binding: u32,
        /// For `VK_EXT_descriptor_buffer` sets, the 0-based constant array element index within
        /// `binding` (keeping `binding` as the exact `vk_binding` for layout lookup). Always `0`
        /// for traditional descriptor sets where array indices are folded into `binding`.
        arr_elem: u32,
        dyn_binding: Option<Variable>, // I32 dynamic descriptor binding / element index
        is_desc_array: bool,
        is_readonly_ubo: bool,
        const_offset: Option<u32>,
        byte_offset: Option<Variable>, // I32X4 (None when static const_offset is exact)
        pointee_ty: u32,
        matrix_stride: u32,
        row_major: bool,
    },
    PushConstant {
        const_offset: Option<u32>,
        byte_offset: Option<Variable>, // I32X4 (None when static const_offset is exact)
        pointee_ty: u32,
        matrix_stride: u32,
        row_major: bool,
    },
    /// Per-CU 64 KiB Workgroup shared memory (`StorageClass::Workgroup` / LDS).
    Workgroup {
        const_offset: Option<u32>,
        byte_offset: Option<Variable>, // I32X4 (None when static const_offset is exact)
        pointee_ty: u32,
        matrix_stride: u32,
        row_major: bool,
    },
    UniformConstant {
        set: u32,
        binding: u32,
        /// For `VK_EXT_descriptor_buffer` sets, the 0-based constant array element index within
        /// `binding` (keeping `binding` as the exact `vk_binding`). Always `0` for traditional sets.
        arr_elem: u32,
        dyn_binding: Option<Variable>, // I32 dynamic descriptor binding / element index
        pointee_ty: u32,
    },
    /// 64-bit per-lane raw device address (`VK_KHR_buffer_device_address` / `PhysicalStorageBuffer`,
    /// or bounded `VariablePointersStorageBuffer` pointers lowered via `OpSelect`/`OpPhi`).
    RawAddr {
        addrs: [Variable; 4], // [I64; 4]
        /// Optional `(base, end)` byte-address bounds per lane for robustBufferAccess clamping.
        /// `None` for unbounded `PhysicalStorageBuffer` (BDA) addresses.
        bounds: Option<([Variable; 4], [Variable; 4])>,
        pointee_ty: u32,
        matrix_stride: u32,
        row_major: bool,
        /// True when derived from `OpImageTexelPointer` (forbids `OpPtrAccessChain` even after `OpCopyObject`).
        is_image: bool,
        /// True when derived from a read-only UBO or PushConstant (forbids `OpStore` and `OpAtomic*`).
        is_readonly: bool,
    },
    /// Pointer to a `Function`/`Private` `OpTypeRayQueryKHR` scalar or array.
    RayQuery {
        storage: RayQueryStorage,
        elem_offset: usize,
        dyn_elem_offset: Option<Variable>, // I32X4 element offset
        total_elems: usize,
        pointee_ty: u32,
    },
}

impl PtrVal {
    /// Return a copy of this pointer with its `pointee_ty` updated while preserving
    /// storage class, buffer/workgroup identity, and bounds provenance (for pointer `OpBitcast`).
    pub(super) fn with_pointee_ty(mut self, new_pointee: u32) -> Self {
        // The matrix layout describes the old pointee, e.g. the stride between the components of
        // a row-major column. Any other type at the same address is laid out on its own terms.
        match &mut self {
            PtrVal::Buffer {
                pointee_ty,
                matrix_stride,
                row_major,
                ..
            }
            | PtrVal::PushConstant {
                pointee_ty,
                matrix_stride,
                row_major,
                ..
            }
            | PtrVal::Workgroup {
                pointee_ty,
                matrix_stride,
                row_major,
                ..
            }
            | PtrVal::RawAddr {
                pointee_ty,
                matrix_stride,
                row_major,
                ..
            } if *pointee_ty != new_pointee => {
                *matrix_stride = 0;
                *row_major = false;
            }
            _ => {}
        }
        match &mut self {
            PtrVal::Local { pointee_ty, .. }
            | PtrVal::Builtin { pointee_ty, .. }
            | PtrVal::VsInput { pointee_ty, .. }
            | PtrVal::VsOutput { pointee_ty, .. }
            | PtrVal::GsInputBuiltin { pointee_ty, .. }
            | PtrVal::GsInputVarying { pointee_ty, .. }
            | PtrVal::GsOutput { pointee_ty, .. }
            | PtrVal::FsInput { pointee_ty, .. }
            | PtrVal::FsOutput { pointee_ty, .. }
            | PtrVal::Buffer { pointee_ty, .. }
            | PtrVal::PushConstant { pointee_ty, .. }
            | PtrVal::Workgroup { pointee_ty, .. }
            | PtrVal::UniformConstant { pointee_ty, .. }
            | PtrVal::RawAddr { pointee_ty, .. }
            | PtrVal::RayQuery { pointee_ty, .. } => {
                *pointee_ty = new_pointee;
            }
            PtrVal::StageBlock { struct_ty, .. } | PtrVal::GsInputBlock { struct_ty, .. } => {
                *struct_ty = new_pointee;
            }
            PtrVal::GsInputArray { array_ty, .. } => {
                *array_ty = new_pointee;
            }
        }
        self
    }

    /// Invoke `f` on every dynamically-tracked `Variable` carried by this pointer
    /// (excluding `Local::vars`, which are tracked via `local_vars`).
    pub(super) fn for_each_tracked_var(&self, mut f: impl FnMut(Variable)) {
        match self {
            PtrVal::Local {
                dyn_comp_offset,
                dyn_oob,
                ..
            } => {
                if let Some(v) = *dyn_comp_offset {
                    f(v);
                }
                if let Some(v) = *dyn_oob {
                    f(v);
                }
            }
            PtrVal::Builtin { dyn_comp, .. } => {
                if let Some(v) = *dyn_comp {
                    f(v);
                }
            }
            PtrVal::VsInput { dyn_slot, .. }
            | PtrVal::VsOutput { dyn_slot, .. }
            | PtrVal::GsOutput { dyn_slot, .. }
            | PtrVal::FsInput { dyn_slot, .. } => {
                if let Some(v) = *dyn_slot {
                    f(v);
                }
            }
            PtrVal::GsInputBlock { vert_ptr, .. } => {
                f(*vert_ptr);
            }
            PtrVal::GsInputBuiltin {
                vert_ptr, dyn_comp, ..
            } => {
                f(*vert_ptr);
                if let Some(v) = *dyn_comp {
                    f(v);
                }
            }
            PtrVal::GsInputVarying {
                vert_ptr, dyn_slot, ..
            } => {
                f(*vert_ptr);
                if let Some(v) = *dyn_slot {
                    f(v);
                }
            }
            PtrVal::Buffer {
                dyn_binding,
                byte_offset,
                ..
            } => {
                if let Some(v) = *byte_offset {
                    f(v);
                }
                if let Some(v) = *dyn_binding {
                    f(v);
                }
            }
            PtrVal::PushConstant { byte_offset, .. } | PtrVal::Workgroup { byte_offset, .. } => {
                if let Some(v) = *byte_offset {
                    f(v);
                }
            }
            PtrVal::UniformConstant { dyn_binding, .. } => {
                if let Some(v) = *dyn_binding {
                    f(v);
                }
            }
            PtrVal::RawAddr { addrs, bounds, .. } => {
                for &v in addrs {
                    f(v);
                }
                if let Some((bases, ends)) = bounds {
                    for &v in bases {
                        f(v);
                    }
                    for &v in ends {
                        f(v);
                    }
                }
            }
            PtrVal::RayQuery {
                dyn_elem_offset, ..
            } => {
                if let Some(v) = *dyn_elem_offset {
                    f(v);
                }
            }
            PtrVal::FsOutput {
                dyn_loc, dyn_comp, ..
            } => {
                if let Some(v) = *dyn_loc {
                    f(v);
                }
                if let Some(v) = *dyn_comp {
                    f(v);
                }
            }
            PtrVal::StageBlock { .. } | PtrVal::GsInputArray { .. } => {}
        }
    }
}

/// Determines which `OpControlBarrier` phases require spilling a Cranelift `Variable`.
#[derive(Copy, Clone, Debug)]
pub(super) enum SpillPolicy {
    /// Always live across all barriers (e.g. exec_mask, alive_mask, entry-fn local_vars & phi_vars).
    Always,
    /// Only live across barriers whose index is in `start..end` (e.g. Selection/Loop/Switch/Call masks).
    BarrierRange(usize, usize),
    /// CFG-tracked variable (SSA & PtrVal vars): live at barrier `bi` iff some def block can reach
    /// `save_blk[bi]` AND some use block is reachable from `resume_blk[bi]` (and not single-block-only).
    Tracked,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum MemElemKind {
    U8,
    I8,
    U16,
    I16,
    F16,
    I32,
    F32,
    I64,
}

impl MemElemKind {
    #[inline]
    pub(super) fn byte_size(self) -> i64 {
        match self {
            MemElemKind::U8 | MemElemKind::I8 => 1,
            MemElemKind::U16 | MemElemKind::I16 | MemElemKind::F16 => 2,
            MemElemKind::I32 | MemElemKind::F32 => 4,
            MemElemKind::I64 => 8,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub(super) enum ResourceVal {
    Image {
        set: u32,
        binding: u32,
        arr_elem: u32,
        dyn_binding: Option<Variable>,
        image_ty: u32,
    },
    Sampler {
        set: u32,
        binding: u32,
        arr_elem: u32,
        dyn_binding: Option<Variable>,
    },
    SampledImage {
        img_set: u32,
        img_binding: u32,
        img_arr_elem: u32,
        img_dyn_binding: Option<Variable>,
        samp_set: u32,
        samp_binding: u32,
        samp_arr_elem: u32,
        samp_dyn_binding: Option<Variable>,
        samp_is_combined: bool,
        image_ty: u32,
    },
}

#[derive(Copy, Clone)]
pub(super) struct LoopCtx {
    pub(super) header_label: u32,
    pub(super) merge_label: u32,
    pub(super) continue_label: u32,
    pub(super) loop_active_var: Variable,
    pub(super) loop_cont_var: Variable,
}

pub(super) struct SwitchCtx {
    pub(super) merge_label: u32,
    pub(super) active_var: Variable,
    pub(super) target_masks: HashMap<u32, Variable>,
}

#[derive(Clone)]
pub(super) struct CallRetSlot {
    pub(super) ret_ty: u32,
    pub(super) vars: Vec<Variable>,
    pub(super) ptr_bounds: Option<([Variable; 4], [Variable; 4])>,
    pub(super) ptr_is_readonly: bool,
    pub(super) ptr_is_image: bool,
}

pub(super) struct WaveLowerer<'a> {
    pub(super) spv: &'a SpirvModule,
    pub(super) func: &'a SpirvFunction,
    pub(super) stage: CompileStage,
    pub(super) blocks_by_label: HashMap<u32, &'a SpirvBlock>,
    pub(super) local_size: [u32; 3],
    pub(super) subgroup_size: u32,
    pub(super) derivative_group_quads: bool,
    pub(super) rounding_mode_rtz_16: bool,
    pub(super) ptr_ty: types::Type,
    pub(super) fb: FunctionBuilder<'a>,
    pub(super) math: MathHelperRefs,

    // Shared wave-prologue values
    pub(super) ctx_ptr: Value,
    pub(super) desc_table_ptr: Value,
    pub(super) push_const_ptr: Value,
    pub(super) push_const_size: Value,
    pub(super) strip_byte_off: Value, // i64 = (strip * 4) * 4 = strip << 4 (for SOA [slot][64] arrays!)
    pub(super) view_index_v: Value,

    // Compute-specific uniform & per-strip state
    pub(super) wg_id: [Value; 3],
    pub(super) num_wg: [Value; 3],
    pub(super) local_sz: [Value; 3],
    pub(super) local_id_v: [Value; 3],
    pub(super) global_id_v: [Value; 3],
    pub(super) local_idx_v: Value,
    pub(super) subgroup_id_v: Value,
    pub(super) subgroup_local_id_v: Value,
    pub(super) sg_scratch_write_ptr: Value,
    pub(super) sg_scratch_read_ptr: Value,
    pub(super) workgroup_mem_ptr: Value,
    pub(super) workgroup_mem_size_u64: Value,
    pub(super) resume_phase: Value,
    pub(super) spill_ptr: Value,
    pub(super) spill_stride_u64: Value,
    pub(super) lds_var_offsets: HashMap<u32, u32>,
    pub(super) workgroup_mem_bytes: u32,

    // Cooperative OpControlBarrier / cross-strip subgroup coroutine state (Compute only)
    pub(super) has_barrier_coroutine: bool,
    pub(super) has_cross_strip_subgroup_ops: bool,
    pub(super) total_barriers_in_func: usize,
    pub(super) spill_candidates: Vec<(Variable, types::Type, SpillPolicy)>,
    pub(super) var_def_blks: HashMap<u32, Vec<Block>>,
    pub(super) var_use_blks: HashMap<u32, Vec<Block>>,
    pub(super) spill_next_off: u32,
    pub(super) barriers: Vec<(u32, Block, Block)>, // (phase_id, save_blk, resume_blk)
    pub(super) yield_phase_var: Option<Variable>,

    // Vertex-specific uniform & per-strip state
    pub(super) vs_instance_v: Value,
    pub(super) vs_base_vertex_v: Value,
    pub(super) vs_base_instance_v: Value,
    pub(super) vs_draw_index_v: Value,
    pub(super) vs_vertex_idx_v: Value,
    pub(super) vs_vertex_indices_ptr: Value,
    pub(super) vs_in_attrs_ptr: Value,
    pub(super) vs_out_pos_ptr: Value,
    pub(super) vs_out_attrs_ptr: Value,
    pub(super) vs_out_point_size_ptr: Value,
    pub(super) vs_out_clip_dist_ptr: Value,
    pub(super) vs_out_cull_dist_ptr: Value,
    pub(super) vs_out_viewport_index_ptr: Value,
    pub(super) vs_out_layer_ptr: Value,
    pub(super) vs_clip_dist_count: usize,
    pub(super) vs_cull_dist_count: usize,

    // Geometry-specific uniform state
    pub(super) gs_in_verts_ptr: Value,
    pub(super) gs_in_vert_count: Value,
    pub(super) gs_in_prim_id_v: Value,
    pub(super) gs_invocation_id_v: Value,
    pub(super) gs_writes_prim_id: bool,
    pub(super) gs_writes_layer: bool,
    pub(super) gs_writes_viewport_index: bool,

    // Fragment-specific uniform (loaded ONCE per wave!) & per-quad barycentric state
    pub(super) fs_variant: FsVariant,
    pub(super) fs_static: FsStaticInfo,
    pub(super) fs_tri_ptr: Value,
    pub(super) fs_z_lut_ptr: Value,
    pub(super) fs_out_color_ptr: Value,
    pub(super) fs_out_depth_ptr: Value,
    pub(super) fs_quad_base: Value,
    pub(super) fs_tile_px_x: Value,
    pub(super) fs_tile_px_y: Value,
    pub(super) fs_initial_live_mask_u64: Value,
    pub(super) fs_front_facing_v: Value,
    pub(super) fs_prim_id_v: Value,
    pub(super) fs_layer_v: Value,
    pub(super) fs_viewport_index_v: Value,
    pub(super) fs_is_point_mask_v: Value,
    pub(super) fs_point_min_x_v: Value,
    pub(super) fs_point_min_y_v: Value,
    pub(super) fs_point_inv_size_v: Value,
    pub(super) fs_sample_id_v: Value,
    pub(super) fs_sample_pos_x_v: Value,
    pub(super) fs_sample_pos_y_v: Value,
    pub(super) fs_sample_mask_in_ptr: Value,
    pub(super) fs_sample_mask_out_ptr: Value,
    pub(super) fs_out_stencil_ref_ptr: Value,
    pub(super) fs_centroid_dx_ptr: Value,
    pub(super) fs_centroid_dy_ptr: Value,
    pub(super) fs_px_quad0_v: Value,
    pub(super) fs_py_quad0_v: Value,
    pub(super) fs_cx_quad0_v: Value,
    pub(super) fs_cy_quad0_v: Value,
    pub(super) fs_z_org_v: Value,
    pub(super) fs_dz_dx_v: Value,
    pub(super) fs_dz_dy_v: Value,
    pub(super) fs_b1_quad0_v: Value,
    pub(super) fs_b2_quad0_v: Value,
    pub(super) fs_is_affine: Value,
    pub(super) fs_skip_depth: Value,
    pub(super) fs_hoisted_all_linear: bool,
    pub(super) fs_hoisted_varyings: HashMap<usize, HoistedVarying>,
    pub(super) fs_preeval_varyings: HashMap<usize, StackSlot>,
    pub(super) fs_preeval_done: bool,
    pub(super) fs_strip_varying_cache: HashMap<(usize, bool, bool), Value>,
    pub(super) fs_strip_centroid_bary: [Option<(Value, Value)>; 2],
    // Per-quad computed values
    pub(super) fs_ox_v: Value,
    pub(super) fs_oy_v: Value,
    pub(super) fs_px_v: Value,
    pub(super) fs_py_v: Value,
    pub(super) fs_b1_v: Value,
    pub(super) fs_b2_v: Value,
    pub(super) fs_q_v: Value,
    pub(super) fs_persp_i_v: Value,
    pub(super) fs_persp_j_v: Value,
    pub(super) fs_bary_inited: bool,
    pub(super) fs_persp_inited: bool,
    pub(super) fs_frag_z_v: Value,
    pub(super) fs_live_mask_var: Option<Variable>,
    /// Lanes permanently terminated by `OpKill` / `OpTerminateInvocation` (distinct from helper
    /// lanes and `OpDemoteToHelperInvocation` lanes, which must stay active for derivatives!).
    pub(super) fs_killed_mask_var: Option<Variable>,

    // Per-strip execution masks & control-flow nesting state
    pub(super) exec_mask_var: Variable,
    pub(super) alive_mask_var: Variable,
    #[cfg(feature = "hardened")]
    pub(super) loop_fuel_var: Variable,
    pub(super) cf_depth: u32,
    pub(super) cf_boundary_labels: Vec<u32>,
    pub(super) region_depth: u32,
    pub(super) region_active: HashSet<u32>,
    pub(super) any_lane_killed_or_returned: bool,
    pub(super) callee_early_returned: bool,
    pub(super) early_exit_events: u32,
    pub(super) main_early_exit_blk: Option<Block>,
    pub(super) fn_early_exit_stack: Vec<Option<Block>>,
    pub(super) sincos_cache: HashMap<(Block, Value), (Value, Value)>,

    // Metadata gathered during lowering
    pub(super) max_varying_scalars: usize,
    pub(super) uses_discard: bool,
    pub(super) writes_depth: bool,
    pub(super) fs_color_output_mask: u8,
    pub(super) fs_writes_dual_src: bool,
    pub(super) fs_uncond_color_comp_mask: [u8; 9],
    pub(super) sample_sites: Vec<SampleSiteDesc>,
    pub(super) tex_scratch_slot: StackSlot,
    #[cfg(feature = "hardened")]
    pub(super) db_buf_out_slot: StackSlot,
    pub(super) wave_tex_ready: HashMap<u32, WaveTexSlotInfo>,
    pub(super) wave_tex_skip_entry: HashSet<usize>,
    pub(super) wave_tex_entry_label: u32,
    pub(super) wave_tex_saved_pi_slot: Option<StackSlot>,
    pub(super) wave_tex_saved_pj_slot: Option<StackSlot>,
    pub(super) wave_tex_skip_main_bary: bool,

    // SSA / local / pointer / descriptor resource tables & inlined call stack
    pub(super) ssa_vars: HashMap<u32, SsaBinding>,
    pub(super) ssa_types: HashMap<u32, u32>,
    pub(super) ssa_plan: Arc<FuncSsaPlan>,
    pub(super) func_ssa_plans: HashMap<u32, Arc<FuncSsaPlan>>,
    pub(super) cur_func_has_barriers: bool,
    pub(super) live_cf_stack: Vec<u32>,
    pub(super) next_cf_arm_id: u32,
    pub(super) live_bar_epoch: u32,
    /// SSA IDs whose FP32 lane values are already exact IEEE-754 binary16 values.
    pub(super) exact_f16_ssa: HashSet<u32>,
    pub(super) ptrs: HashMap<u32, PtrVal>,
    pub(super) resources: HashMap<u32, ResourceVal>,
    pub(super) local_vars: HashMap<u32, LocalStorage>,
    pub(super) local_var_tys: HashMap<u32, u32>,
    pub(super) var_types: HashMap<u32, types::Type>,
    pub(super) local_ptr_bounds: HashMap<u32, (Vec<Variable>, Vec<Variable>)>,
    pub(super) local_slot_bytes_used: usize,
    pub(super) dyn_indexed_locals: HashSet<u32>,
    pub(super) outlined_plan: Arc<OutlinedHelperPlan>,
    pub(super) outlined_func_refs: HashMap<u32, cranelift_codegen::ir::FuncRef>,
    pub(super) is_outlined_helper: bool,
    pub(super) has_hw_fma: bool,
    pub(super) block_const_cache: HashMap<(Block, types::Type, u32), Value>,
    pub(super) ray_query_vars: HashMap<u32, (RayQueryStorage, usize, u32)>,
    pub(super) ray_query_storage_bytes: u32,
    pub(super) rq_scratch_slot: Option<StackSlot>,
    pub(super) strip_var_opt: Option<Variable>,
    pub(super) phi_vars: HashMap<u32, Vec<Variable>>,
    pub(super) phi_ptr_bounds: HashMap<u32, ([Variable; 4], [Variable; 4])>,
    pub(super) call_ret_stack: Vec<CallRetSlot>,
    pub(super) call_depth: usize,
    /// Total SPIR-V basic-block emissions across `emit_region` to prevent exponential diamond-CFG DoS.
    pub(super) emitted_blocks: u32,
    /// Stack of variable lists recorded during loop-header emission so newly declared Cranelift
    /// variables are zero-initialized in the loop's pre-header block for SSA dominance.
    pub(super) hdr_var_recording: Vec<Vec<(Variable, types::Type)>>,
    /// Deferred zero-init variables for the outermost enclosing loop's `pre_init_blk` (so inner
    /// loops never wipe exited outer lanes on outer iteration 2+).
    pub(super) outer_loop_pre_init_vars: Option<Vec<(Variable, types::Type)>>,
    /// Optional `VK_EXT_descriptor_buffer` pipeline layout for specialized descriptor-buffer
    /// lowering (`None` for traditional descriptor-set pipelines).
    pub(super) db_layout: Option<&'a DbPipelineLayoutDesc>,
}

/// Returns `true` if `OpControlBarrier` has execution scope <= `Scope::Workgroup` (2),
/// requiring a workgroup coroutine yield. Subgroup (3) and Invocation (4) barriers execute
/// in lockstep within a single SIMD4 strip and only require a memory fence.
pub(super) fn is_workgroup_control_barrier(spv: &SpirvModule, ops: &[u32]) -> bool {
    let Some(&exec_scope_id) = ops.first() else {
        return false;
    };
    spv.const_as_u32(exec_scope_id)
        .map(|s| s <= 2)
        .unwrap_or(true)
}

/// Returns `true` if `OpControlBarrier` has execution scope == `Scope::Subgroup` (3).
pub(super) fn is_subgroup_control_barrier(spv: &SpirvModule, ops: &[u32]) -> bool {
    ops.first()
        .and_then(|&id| spv.const_as_u32(id))
        .is_some_and(|s| s == 3)
}

/// Returns `true` if `OpMemoryBarrier` has memory scope <= `Scope::Subgroup` (3), so lanes
/// across different SIMD4 strips of a wide subgroup (`G > 4`) must synchronize execution order
/// (e.g. `subgroupMemoryBarrierShared()` ordering LDS writes between lanes of the same subgroup).
pub(super) fn is_subgroup_memory_barrier(spv: &SpirvModule, ops: &[u32]) -> bool {
    ops.first()
        .and_then(|&id| spv.const_as_u32(id))
        .map(|s| s <= 3)
        .unwrap_or(true)
}

/// Returns `true` if `inst` requires cross-strip coordination when `subgroup_size > 4`.
/// Quad ops, `InverseBallot`, `BallotBitExtract/BitCount/FindLSB/FindMSB`, and clustered ops
/// with `cluster_size <= 4` remain 100% strip-local with zero coroutine overhead.
pub(super) fn is_cross_strip_subgroup_inst(spv: &SpirvModule, inst: &SpirvInst) -> bool {
    match inst.op {
        Op::ControlBarrier => is_subgroup_control_barrier(spv, &inst.operands),
        Op::MemoryBarrier => is_subgroup_memory_barrier(spv, &inst.operands),
        Op::GroupNonUniformElect
        | Op::GroupNonUniformAll
        | Op::GroupNonUniformAny
        | Op::GroupNonUniformAllEqual
        | Op::GroupNonUniformBroadcast
        | Op::GroupNonUniformBroadcastFirst
        | Op::GroupNonUniformBallot
        | Op::GroupNonUniformShuffle
        | Op::GroupNonUniformShuffleXor
        | Op::GroupNonUniformShuffleUp
        | Op::GroupNonUniformShuffleDown => true,
        Op::GroupNonUniformRotateKHR => inst
            .operands
            .get(5)
            .and_then(|&cid| spv.const_as_u32(cid))
            .map(|cs| cs > 4)
            .unwrap_or(true),
        Op::GroupNonUniformIAdd
        | Op::GroupNonUniformFAdd
        | Op::GroupNonUniformIMul
        | Op::GroupNonUniformFMul
        | Op::GroupNonUniformSMin
        | Op::GroupNonUniformUMin
        | Op::GroupNonUniformFMin
        | Op::GroupNonUniformSMax
        | Op::GroupNonUniformUMax
        | Op::GroupNonUniformFMax
        | Op::GroupNonUniformBitwiseAnd
        | Op::GroupNonUniformBitwiseOr
        | Op::GroupNonUniformBitwiseXor
        | Op::GroupNonUniformLogicalAnd
        | Op::GroupNonUniformLogicalOr
        | Op::GroupNonUniformLogicalXor => {
            if inst.operands.get(3) == Some(&3) {
                inst.operands
                    .get(5)
                    .and_then(|&cid| spv.const_as_u32(cid))
                    .map(|cs| cs > 4)
                    .unwrap_or(true)
            } else {
                true
            }
        }
        _ => false,
    }
}

/// Returns `true` if `func` (or any transitively called helper up to depth 16) executes at least
/// one instruction that requires cross-strip coordination when `subgroup_size > 4`.
/// Memoized by `(func_id, depth)` so dense call DAGs run in linear time.
pub(super) fn func_has_cross_strip_subgroup_ops(
    spv: &SpirvModule,
    func: &SpirvFunction,
    depth: usize,
) -> bool {
    fn go(
        spv: &SpirvModule,
        func: &SpirvFunction,
        depth: usize,
        memo: &mut HashMap<(u32, usize), bool>,
        visiting: &mut HashSet<u32>,
    ) -> bool {
        if depth > 16 {
            return false;
        }
        if let Some(&cached) = memo.get(&(func.id, depth)) {
            return cached;
        }
        if !visiting.insert(func.id) {
            return false;
        }
        let mut found = false;
        'outer: for blk in &func.blocks {
            for inst in &blk.instructions {
                if is_cross_strip_subgroup_inst(spv, inst) {
                    found = true;
                    break 'outer;
                }
                if inst.op == Op::FunctionCall && inst.operands.len() >= 3 {
                    if let Some(callee) = spv.functions.get(&inst.operands[2]) {
                        if go(spv, callee, depth + 1, memo, visiting) {
                            found = true;
                            break 'outer;
                        }
                    }
                }
            }
        }
        visiting.remove(&func.id);
        memo.insert((func.id, depth), found);
        found
    }
    go(spv, func, depth, &mut HashMap::new(), &mut HashSet::new())
}

/// Count total workgroup-scoped `OpControlBarrier` instructions statically reachable in `func`
/// (including inlined `OpFunctionCall` callees up to depth 16).
/// Memoized by `(func_id, depth)` so dense call DAGs cannot trigger exponential $k^{16}$ recursion.
pub(super) fn count_barriers_in_func(
    spv: &SpirvModule,
    func: &SpirvFunction,
    depth: usize,
) -> usize {
    fn go(
        spv: &SpirvModule,
        func: &SpirvFunction,
        depth: usize,
        memo: &mut HashMap<(u32, usize), usize>,
        visiting: &mut HashSet<u32>,
    ) -> usize {
        if depth > 16 {
            return 0;
        }
        if let Some(&cached) = memo.get(&(func.id, depth)) {
            return cached;
        }
        if !visiting.insert(func.id) {
            return 0;
        }
        let mut n = 0usize;
        for blk in &func.blocks {
            for inst in &blk.instructions {
                if inst.op == Op::ControlBarrier
                    && is_workgroup_control_barrier(spv, &inst.operands)
                {
                    n = n.saturating_add(1);
                } else if inst.op == Op::FunctionCall && inst.operands.len() >= 3 {
                    if let Some(callee) = spv.functions.get(&inst.operands[2]) {
                        n = n.saturating_add(go(spv, callee, depth + 1, memo, visiting));
                    }
                }
            }
        }
        visiting.remove(&func.id);
        memo.insert((func.id, depth), n);
        n
    }
    go(spv, func, depth, &mut HashMap::new(), &mut HashSet::new())
}

pub(super) struct InlineImg2DHeader {
    #[cfg(feature = "workload-hist")]
    pub(super) img_ptr: Value,
    pub(super) base_ptr: Value,
    pub(super) stride_u64: Value,
    pub(super) mw_i32: Value,
    pub(super) mh_i32: Value,
    pub(super) format_i32: Value,
    pub(super) bpp_i32: Value,
    pub(super) aspect_mask_i32: Value,
    pub(super) samples_i32: Value,
    pub(super) sample_stride_u64: Value,
    pub(super) common_ok_i8: Value,
}

// Stack slots and coroutine spills share the same per-shader limit, including inlined calls.
fn reserve_ray_query_storage(used: &mut u32, count: usize) -> Result<(u32, u32), CompileError> {
    const LIMIT: u32 = 1024 * 1024;
    let overflow = || CompileError::OutOfMemory("rayQueryEXT storage exceeds shader limit".into());
    let bytes = count
        .max(1)
        .checked_mul(crate::rt::RAY_QUERY_QUAD_BYTES)
        .and_then(|size| u32::try_from(size).ok())
        .ok_or_else(overflow)?;
    let offset = used.checked_add(15).ok_or_else(overflow)? & !15;
    *used = offset
        .checked_add(bytes)
        .filter(|&end| end <= LIMIT)
        .ok_or_else(overflow)?;
    Ok((offset, bytes))
}

impl<'a> WaveLowerer<'a> {
    #[inline]
    pub(super) fn inst_result_pair(&self, inst: &SpirvInst) -> Result<(u32, u32), CompileError> {
        inst.result_pair().ok_or_else(|| {
            CompileError::Unsupported(format!("{:?} missing result type/id", inst.op))
        })
    }

    pub(super) fn new(
        spv: &'a SpirvModule,
        func: &'a SpirvFunction,
        stage: CompileStage,
        fs_variant: FsVariant,
        fs_static: FsStaticInfo,
        local_size: [u32; 3],
        subgroup_size: u32,
        derivative_group_quads: bool,
        rounding_mode_rtz_16: bool,
        ptr_ty: types::Type,
        mut fb: FunctionBuilder<'a>,
        math: MathHelperRefs,
        outlined_plan: Arc<OutlinedHelperPlan>,
        outlined_func_refs: HashMap<u32, cranelift_codegen::ir::FuncRef>,
        is_outlined_helper: bool,
        has_hw_fma: bool,
        db_layout: Option<&'a DbPipelineLayoutDesc>,
    ) -> Self {
        let blocks_by_label = func.blocks.iter().map(|b| (b.label_id, b)).collect();
        let subgroup_size = if stage == CompileStage::Compute {
            subgroup_size
        } else {
            4
        };
        let total_barriers_in_func =
            if !is_outlined_helper && stage == CompileStage::Compute && spv.has_control_barrier {
                count_barriers_in_func(spv, func, 0)
            } else {
                0
            };
        let has_cross_strip_subgroup_ops = !is_outlined_helper
            && stage == CompileStage::Compute
            && subgroup_size > 4
            && func_has_cross_strip_subgroup_ops(spv, func, 0);
        let has_barrier_coroutine = total_barriers_in_func > 0 || has_cross_strip_subgroup_ops;
        let exec_mask_var = fb.declare_var(types::I32X4);
        let alive_mask_var = fb.declare_var(types::I32X4);
        #[cfg(feature = "hardened")]
        let loop_fuel_var = fb.declare_var(types::I32);
        let fs_live_mask_var = (!is_outlined_helper && stage == CompileStage::Fragment)
            .then(|| fb.declare_var(types::I32X4));
        let fs_killed_mask_var = (!is_outlined_helper && stage == CompileStage::Fragment)
            .then(|| fb.declare_var(types::I32X4));
        let yield_phase_var = (!is_outlined_helper && stage == CompileStage::Compute)
            .then(|| fb.declare_var(types::I32));

        let mut spill_candidates = Vec::new();
        let spill_next_off = 0u32;
        if has_barrier_coroutine {
            spill_candidates.push((exec_mask_var, types::I32X4, SpillPolicy::Always));
            spill_candidates.push((alive_mask_var, types::I32X4, SpillPolicy::Always));
            #[cfg(feature = "hardened")]
            spill_candidates.push((loop_fuel_var, types::I32, SpillPolicy::Always));
        }

        // Lay out all StorageClass::Workgroup (shared / LDS) variables deterministically.
        // Per VK_KHR_workgroup_memory_explicit_layout: aliasing Block-decorated Workgroup globals
        // share the same workgroup storage starting at byte offset 0.
        let mut wg_globals: Vec<(u32, u32, bool)> = spv
            .global_vars
            .values()
            .filter(|gv| gv.storage_class == StorageClass::Workgroup)
            .map(|gv| (gv.id, gv.pointee_ty, spv.workgroup_var_aliases(gv)))
            .collect();
        wg_globals.sort_unstable_by_key(|&(id, ..)| id);
        let mut lds_var_offsets = HashMap::new();
        let mut block_max = 0u32;
        for &(gv_id, pointee_ty, aliases) in &wg_globals {
            if aliases {
                lds_var_offsets.insert(gv_id, 0);
                let sz = spv.type_byte_size(pointee_ty).max(4);
                block_max = block_max.max(sz);
            }
        }
        // The other variables are aligned to their type base alignment, not a
        // blanket 16 bytes: padding beyond base alignment counts against
        // maxComputeSharedMemorySize (VUID-RuntimeSpirv-Workgroup-06530), so
        // blanket padding can push a valid shader past the 64 KiB LDS backing.
        let mut lds_cur = block_max;
        for (gv_id, pointee_ty, _) in wg_globals {
            if lds_var_offsets.contains_key(&gv_id) {
                continue;
            }
            let align = spv.type_alignment(pointee_ty).clamp(1, 16);
            lds_cur = lds_cur
                .saturating_add(align - 1)
                .checked_div(align)
                .unwrap_or(0)
                .saturating_mul(align);
            lds_var_offsets.insert(gv_id, lds_cur);
            let sz = spv.type_byte_size(pointee_ty).max(4);
            lds_cur = lds_cur.saturating_add(sz);
        }
        let workgroup_mem_bytes = lds_cur.saturating_add(15) & !15;

        // 400-byte, 16-byte aligned scratch slot for 4-lane texture/image/grad/gather + non-uniform
        // ABI (bytes 0..320) plus descriptor-buffer 4-lane pointer/mask arrays (bytes 320..400).
        let tex_scratch_slot =
            fb.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 400, 4));
        #[cfg(feature = "hardened")]
        let db_buf_out_slot =
            fb.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 16, 4));
        let dummy = Value::from_u32(0);
        Self {
            spv,
            func,
            stage,
            blocks_by_label,
            local_size,
            subgroup_size,
            derivative_group_quads,
            rounding_mode_rtz_16,
            ptr_ty,
            fb,
            math,
            ctx_ptr: dummy,
            desc_table_ptr: dummy,
            push_const_ptr: dummy,
            push_const_size: dummy,
            strip_byte_off: dummy,
            view_index_v: dummy,
            wg_id: [dummy; 3],
            num_wg: [dummy; 3],
            local_sz: [dummy; 3],
            local_id_v: [dummy; 3],
            global_id_v: [dummy; 3],
            local_idx_v: dummy,
            subgroup_id_v: dummy,
            subgroup_local_id_v: dummy,
            sg_scratch_write_ptr: dummy,
            sg_scratch_read_ptr: dummy,
            workgroup_mem_ptr: dummy,
            workgroup_mem_size_u64: dummy,
            resume_phase: dummy,
            spill_ptr: dummy,
            spill_stride_u64: dummy,
            lds_var_offsets,
            workgroup_mem_bytes,
            has_barrier_coroutine,
            has_cross_strip_subgroup_ops,
            total_barriers_in_func,
            spill_candidates,
            var_def_blks: HashMap::new(),
            var_use_blks: HashMap::new(),
            spill_next_off,
            barriers: Vec::new(),
            yield_phase_var,
            vs_instance_v: dummy,
            vs_base_vertex_v: dummy,
            vs_base_instance_v: dummy,
            vs_draw_index_v: dummy,
            vs_vertex_idx_v: dummy,
            vs_vertex_indices_ptr: dummy,
            vs_in_attrs_ptr: dummy,
            vs_out_pos_ptr: dummy,
            vs_out_attrs_ptr: dummy,
            vs_out_point_size_ptr: dummy,
            vs_out_clip_dist_ptr: dummy,
            vs_out_cull_dist_ptr: dummy,
            vs_out_viewport_index_ptr: dummy,
            vs_out_layer_ptr: dummy,
            vs_clip_dist_count: 0,
            vs_cull_dist_count: 0,
            gs_in_verts_ptr: dummy,
            gs_in_vert_count: dummy,
            gs_in_prim_id_v: dummy,
            gs_invocation_id_v: dummy,
            gs_writes_prim_id: false,
            gs_writes_layer: false,
            gs_writes_viewport_index: false,
            fs_variant,
            fs_static,
            fs_tri_ptr: dummy,
            fs_z_lut_ptr: dummy,
            fs_out_color_ptr: dummy,
            fs_out_depth_ptr: dummy,
            fs_quad_base: dummy,
            fs_tile_px_x: dummy,
            fs_tile_px_y: dummy,
            fs_initial_live_mask_u64: dummy,
            fs_front_facing_v: dummy,
            fs_prim_id_v: dummy,
            fs_layer_v: dummy,
            fs_viewport_index_v: dummy,
            fs_is_point_mask_v: dummy,
            fs_point_min_x_v: dummy,
            fs_point_min_y_v: dummy,
            fs_point_inv_size_v: dummy,
            fs_sample_id_v: dummy,
            fs_sample_pos_x_v: dummy,
            fs_sample_pos_y_v: dummy,
            fs_sample_mask_in_ptr: dummy,
            fs_sample_mask_out_ptr: dummy,
            fs_out_stencil_ref_ptr: dummy,
            fs_centroid_dx_ptr: dummy,
            fs_centroid_dy_ptr: dummy,
            fs_px_quad0_v: dummy,
            fs_py_quad0_v: dummy,
            fs_cx_quad0_v: dummy,
            fs_cy_quad0_v: dummy,
            fs_z_org_v: dummy,
            fs_dz_dx_v: dummy,
            fs_dz_dy_v: dummy,
            fs_b1_quad0_v: dummy,
            fs_b2_quad0_v: dummy,
            fs_is_affine: dummy,
            fs_skip_depth: dummy,
            fs_hoisted_all_linear: false,
            fs_hoisted_varyings: HashMap::new(),
            fs_preeval_varyings: HashMap::new(),
            fs_preeval_done: false,
            fs_strip_varying_cache: HashMap::new(),
            fs_strip_centroid_bary: [None, None],
            fs_ox_v: dummy,
            fs_oy_v: dummy,
            fs_px_v: dummy,
            fs_py_v: dummy,
            fs_b1_v: dummy,
            fs_b2_v: dummy,
            fs_q_v: dummy,
            fs_persp_i_v: dummy,
            fs_persp_j_v: dummy,
            fs_bary_inited: false,
            fs_persp_inited: false,
            fs_frag_z_v: dummy,
            fs_live_mask_var,
            fs_killed_mask_var,
            exec_mask_var,
            alive_mask_var,
            #[cfg(feature = "hardened")]
            loop_fuel_var,
            cf_depth: 0,
            cf_boundary_labels: Vec::new(),
            region_depth: 0,
            region_active: HashSet::new(),
            any_lane_killed_or_returned: false,
            callee_early_returned: false,
            early_exit_events: 0,
            main_early_exit_blk: None,
            fn_early_exit_stack: Vec::new(),
            sincos_cache: HashMap::new(),
            max_varying_scalars: 0,
            uses_discard: false,
            writes_depth: false,
            fs_color_output_mask: 0,
            fs_writes_dual_src: false,
            fs_uncond_color_comp_mask: [0; 9],
            sample_sites: Vec::new(),
            tex_scratch_slot,
            #[cfg(feature = "hardened")]
            db_buf_out_slot,
            wave_tex_ready: HashMap::new(),
            wave_tex_skip_entry: HashSet::new(),
            wave_tex_entry_label: 0,
            wave_tex_saved_pi_slot: None,
            wave_tex_saved_pj_slot: None,
            wave_tex_skip_main_bary: false,
            ssa_vars: HashMap::new(),
            ssa_types: HashMap::new(),
            ssa_plan: Arc::new(FuncSsaPlan::default()),
            func_ssa_plans: HashMap::new(),
            cur_func_has_barriers: has_barrier_coroutine,
            live_cf_stack: Vec::new(),
            next_cf_arm_id: 0,
            live_bar_epoch: 0,
            exact_f16_ssa: HashSet::new(),
            ptrs: HashMap::new(),
            resources: HashMap::new(),
            local_vars: HashMap::new(),
            local_var_tys: HashMap::new(),
            var_types: HashMap::new(),
            local_ptr_bounds: HashMap::new(),
            local_slot_bytes_used: 0,
            dyn_indexed_locals: HashSet::new(),
            outlined_plan,
            outlined_func_refs,
            is_outlined_helper,
            has_hw_fma,
            block_const_cache: HashMap::new(),
            ray_query_vars: HashMap::new(),
            ray_query_storage_bytes: 0,
            rq_scratch_slot: None,
            strip_var_opt: None,
            phi_vars: HashMap::new(),
            phi_ptr_bounds: HashMap::new(),
            call_ret_stack: Vec::new(),
            call_depth: 0,
            emitted_blocks: 0,
            hdr_var_recording: Vec::new(),
            outer_loop_pre_init_vars: None,
            db_layout,
        }
    }

    /// Decide whether a `Function` or `Private` local variable should be backed by a 16-byte-aligned
    /// Cranelift `StackSlot` (`LocalStorage::Slot`) rather than individual SSA `Variable`s, and
    /// allocate its backing storage (without writing initializers for `Slot`; call `init_local_slot`
    /// at the initialization point).
    pub(super) fn declare_local_storage(
        &mut self,
        pointee_ty: u32,
        comp_tys: &[types::Type],
        is_dyn_indexed: bool,
    ) -> LocalStorage {
        let can_slot = !self.has_barrier_coroutine
            && !self.type_contains_non_bda_ptr(pointee_ty)
            && !comp_tys.is_empty()
            && comp_tys
                .iter()
                .all(|&t| t == types::F32X4 || t == types::I32X4)
            && (comp_tys.len() > 16 || (comp_tys.len() > 4 && is_dyn_indexed));
        if can_slot {
            let bytes = comp_tys.len().saturating_mul(16);
            let budget = if self.is_outlined_helper {
                MAX_OUTLINED_LOCAL_STACK_SLOT_BYTES
            } else {
                MAX_LOCAL_STACK_SLOT_BYTES
            };
            if self.local_slot_bytes_used.saturating_add(bytes) <= budget {
                self.local_slot_bytes_used += bytes;
                let slot = self.fb.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    bytes as u32,
                    4,
                ));
                return LocalStorage::Slot {
                    slot,
                    comp_tys: comp_tys.to_vec(),
                };
            }
        }
        let mut vars = Vec::with_capacity(comp_tys.len());
        for &vty in comp_tys {
            let z = self.zero_vec(vty);
            let var = self.new_tracked_var(vty, z);
            vars.push(var);
        }
        LocalStorage::Vars(vars)
    }

    #[inline]
    pub(super) fn slot_load(&mut self, ty: types::Type, slot: StackSlot, offset: i32) -> Value {
        let addr = self.fb.ins().stack_addr(self.ptr_ty, slot, offset);
        self.fb.ins().load(ty, MemFlagsData::trusted(), addr, 0)
    }

    #[inline]
    pub(super) fn slot_store(&mut self, val: Value, slot: StackSlot, offset: i32) {
        let addr = self.fb.ins().stack_addr(self.ptr_ty, slot, offset);
        self.fb.ins().store(MemFlagsData::trusted(), val, addr, 0);
    }

    /// Initialize (or zero-reset) a `LocalStorage::Slot` for a strip or helper invocation.
    pub(super) fn init_local_slot(
        &mut self,
        slot: StackSlot,
        comp_tys: &[types::Type],
        init_opt: Option<u32>,
    ) -> Result<(), CompileError> {
        if let Some(init_id) = init_opt {
            let init_comps = self.eval_val(init_id)?.as_components();
            if init_comps.len() != comp_tys.len() {
                return Err(CompileError::Unsupported(format!(
                    "OpVariable initializer %{init_id} component count mismatch ({} vs {})",
                    init_comps.len(),
                    comp_tys.len()
                )));
            }
            for (i, (&val, &ety)) in init_comps.iter().zip(comp_tys.iter()).enumerate() {
                let vty = self.fb.func.dfg.value_type(val);
                if vty != ety {
                    return Err(CompileError::Unsupported(format!(
                        "OpVariable initializer %{init_id} component {i} type mismatch ({vty} vs {ety})"
                    )));
                }
                self.slot_store(val, slot, (i * 16) as i32);
            }
            return Ok(());
        }
        if comp_tys.len() <= 8 {
            let z = self.zero_vec(types::I32X4);
            for i in 0..comp_tys.len() {
                self.slot_store(z, slot, (i * 16) as i32);
            }
        } else {
            let bytes = (comp_tys.len() * 16) as i64;
            let base = self.fb.ins().stack_addr(self.ptr_ty, slot, 0);
            let z_vec = self.zero_vec(types::I32X4);
            let idx_var = self.fb.declare_var(self.ptr_ty);
            let z_ptr = self.fb.ins().iconst(self.ptr_ty, 0);
            self.fb.def_var(idx_var, z_ptr);
            let loop_blk = self.fb.create_block();
            let done_blk = self.fb.create_block();
            self.fb.ins().jump(loop_blk, &[]);
            self.fb.switch_to_block(loop_blk);
            let cur = self.fb.use_var(idx_var);
            let addr = self.fb.ins().iadd(base, cur);
            self.fb.ins().store(MemFlagsData::trusted(), z_vec, addr, 0);
            let next = self.fb.ins().iadd_imm_u(cur, 16);
            self.fb.def_var(idx_var, next);
            let keep = self
                .fb
                .ins()
                .icmp_imm_u(IntCC::UnsignedLessThan, next, bytes);
            self.fb.ins().brif(keep, loop_blk, &[], done_blk, &[]);
            self.fb.seal_block(loop_blk);
            self.fb.seal_block(done_blk);
            self.fb.switch_to_block(done_blk);
        }
        Ok(())
    }

    /// Initialize (or zero-reset) a non-pointer `LocalStorage::Vars` backing, strictly validating
    /// initializer component count and Cranelift types before writing.
    pub(super) fn init_local_vars(
        &mut self,
        vars: &[Variable],
        comp_tys: &[types::Type],
        init_opt: Option<u32>,
        zero_when_none: bool,
    ) -> Result<(), CompileError> {
        if let Some(init_id) = init_opt {
            let init_comps = self.eval_val(init_id)?.as_components();
            if init_comps.len() != vars.len() || init_comps.len() != comp_tys.len() {
                return Err(CompileError::Unsupported(format!(
                    "OpVariable initializer %{init_id} component count mismatch ({} vs {})",
                    init_comps.len(),
                    vars.len()
                )));
            }
            for (i, ((&var, &val), &ety)) in vars
                .iter()
                .zip(init_comps.iter())
                .zip(comp_tys.iter())
                .enumerate()
            {
                let vty = self.fb.func.dfg.value_type(val);
                if vty != ety {
                    return Err(CompileError::Unsupported(format!(
                        "OpVariable initializer %{init_id} component {i} type mismatch ({vty} vs {ety})"
                    )));
                }
                self.fb.def_var(var, val);
            }
        } else if zero_when_none {
            for (&var, &vty) in vars.iter().zip(comp_tys.iter()) {
                let z = self.zero_vec(vty);
                self.fb.def_var(var, z);
            }
        }
        Ok(())
    }

    #[inline(always)]
    pub(super) fn fast_fma(&mut self, a: Value, b: Value, c: Value) -> Value {
        if self.has_hw_fma {
            self.fb.ins().fma(a, b, c)
        } else {
            let prod = self.fb.ins().fmul(a, b);
            self.fb.ins().fadd(prod, c)
        }
    }

    #[inline(always)]
    pub(super) fn is_uncond_local_lane(&self) -> bool {
        self.cf_depth == 0 && !self.any_lane_killed_or_returned && !self.callee_early_returned
    }

    #[inline(always)]
    pub(super) fn fast_fmin_vec(&mut self, x: Value, y: Value) -> Value {
        let vty = self.fb.func.dfg.value_type(x);
        if vty == types::F32X4 || vty == types::F64X2 {
            // Exact CLIF pattern lowered to a single x64 `vminps`/`vminpd` (lower.isle:1556),
            // and on AArch64 avoids Cranelift's NaN-propagating `fmin` so `min(NaN, y) == y`
            // matches x86_64 and GLSL `FMin`.
            let cmp = self.fb.ins().fcmp(FloatCC::LessThan, x, y);
            let mask = self.fb.ins().bitcast(vty, MemFlagsData::new(), cmp);
            let mn = self.fb.ins().bitselect(mask, x, y);
            if self.spv.uses_float_controls && vty == types::F32X4 {
                let z = self.splat_f32(0.0);
                let xz = self.fb.ins().fcmp(FloatCC::Equal, x, z);
                let yz = self.fb.ins().fcmp(FloatCC::Equal, y, z);
                let bz = self.fb.ins().band(xz, yz);
                let xb = self.fb.ins().bitcast(types::I32X4, MemFlagsData::new(), x);
                let yb = self.fb.ins().bitcast(types::I32X4, MemFlagsData::new(), y);
                let zmin_b = self.fb.ins().bor(xb, yb);
                let zmin = self
                    .fb
                    .ins()
                    .bitcast(types::F32X4, MemFlagsData::new(), zmin_b);
                return self.masked_select(bz, zmin, mn);
            }
            return mn;
        }
        self.fb.ins().fmin(x, y)
    }

    #[inline(always)]
    pub(super) fn fast_fmax_vec(&mut self, x: Value, y: Value) -> Value {
        let vty = self.fb.func.dfg.value_type(x);
        if vty == types::F32X4 || vty == types::F64X2 {
            // Exact CLIF pattern lowered to a single x64 `vmaxps`/`vmaxpd` (lower.isle:1561),
            // and on AArch64 avoids Cranelift's NaN-propagating `fmax` so `max(NaN, y) == y`
            // matches x86_64 and GLSL `FMax`.
            let cmp = self.fb.ins().fcmp(FloatCC::LessThan, y, x);
            let mask = self.fb.ins().bitcast(vty, MemFlagsData::new(), cmp);
            let mx = self.fb.ins().bitselect(mask, x, y);
            if self.spv.uses_float_controls && vty == types::F32X4 {
                let z = self.splat_f32(0.0);
                let xz = self.fb.ins().fcmp(FloatCC::Equal, x, z);
                let yz = self.fb.ins().fcmp(FloatCC::Equal, y, z);
                let bz = self.fb.ins().band(xz, yz);
                let xb = self.fb.ins().bitcast(types::I32X4, MemFlagsData::new(), x);
                let yb = self.fb.ins().bitcast(types::I32X4, MemFlagsData::new(), y);
                let zmax_b = self.fb.ins().band(xb, yb);
                let zmax = self
                    .fb
                    .ins()
                    .bitcast(types::F32X4, MemFlagsData::new(), zmax_b);
                return self.masked_select(bz, zmax, mx);
            }
            return mx;
        }
        self.fb.ins().fmax(x, y)
    }

    /// Exact IEEE-754 branchless 4-lane SIMD `f16` (low 16 bits of `I32X4`) -> `F32X4` conversion.
    /// Zero FFI calls, zero register spills, bit-exact across all 65,536 `u16` values (including
    /// subnormals, `-0.0`, `±Inf`, and `NaN` payloads).
    pub(super) fn emit_f16x4_to_f32x4(&mut self, h_i32x4: Value) -> Value {
        let sign_m = self.splat_i32(0x8000u32 as i32);
        let abs_m = self.splat_i32(0x7FFFu32 as i32);
        let exp_m = self.splat_i32(0x7C00u32 as i32);
        let zero_i = self.splat_i32(0);
        let magic_i = self.splat_i32(0x3880_0000u32 as i32); // 2^-14
        let magic_f = self.splat_f32(f32::from_bits(0x3880_0000));
        let bias_i = self.splat_i32(0x3800_0000u32 as i32); // (127 - 15) << 23
        let inf_i = self.splat_i32(0x7F80_0000u32 as i32);

        let sign_raw = self.fb.ins().band(h_i32x4, sign_m);
        let sign = self.fb.ins().ishl_imm_u(sign_raw, 16);
        let abs_h = self.fb.ins().band(h_i32x4, abs_m);
        let shifted = self.fb.ins().ishl_imm_u(abs_h, 13);
        let exp = self.fb.ins().band(abs_h, exp_m);

        let is_zero_sub = self.fb.ins().icmp(IntCC::Equal, exp, zero_i);
        let is_inf_nan = self.fb.ins().icmp(IntCC::Equal, exp, exp_m);

        let sub_or = self.fb.ins().bor(shifted, magic_i);
        let sub_f_raw = self
            .fb
            .ins()
            .bitcast(types::F32X4, MemFlagsData::new(), sub_or);
        let sub_f = self.fb.ins().fsub(sub_f_raw, magic_f);
        let sub_bits = self
            .fb
            .ins()
            .bitcast(types::I32X4, MemFlagsData::new(), sub_f);

        let norm_bits = self.fb.ins().iadd(shifted, bias_i);
        let inf_nan_bits = self.fb.ins().bor(shifted, inf_i);

        let non_sub = self.fb.ins().bitselect(is_inf_nan, inf_nan_bits, norm_bits);
        let mag_bits = self.fb.ins().bitselect(is_zero_sub, sub_bits, non_sub);
        let final_bits = self.fb.ins().bor(mag_bits, sign);
        self.fb
            .ins()
            .bitcast(types::F32X4, MemFlagsData::new(), final_bits)
    }

    /// Exact IEEE-754 branchless 4-lane SIMD `F32X4` -> `f16` (RTE ties-to-even, in low 16 bits
    /// of `I32X4`). Zero FFI calls, zero register spills; handles subnormals, ties-to-even
    /// transitions (`0x387F_F000 -> 0x0400`, `0x477F_F000 -> 0x7C00`), `-0.0`, `±Inf`, and `NaN`.
    pub(super) fn emit_f32x4_to_f16x4_rte(&mut self, v_f32x4: Value) -> Value {
        self.emit_f32x4_to_f16x4_rte_inner(v_f32x4, false)
    }

    /// Same as [`emit_f32x4_to_f16x4_rte`], except non-zero 10-bit NaN payloads preserve bit 9
    /// (sNaN vs qNaN) so bit-preserving `load(f16) -> broadcast/bitcast -> store(f16)` round-trips
    /// all 65,536 `u16` bit patterns exactly.
    pub(super) fn emit_f32x4_to_f16x4_preserve_nan(&mut self, v_f32x4: Value) -> Value {
        self.emit_f32x4_to_f16x4_rte_inner(v_f32x4, true)
    }

    fn emit_f32x4_to_f16x4_rte_inner(&mut self, v_f32x4: Value, preserve_snan: bool) -> Value {
        let bits = self
            .fb
            .ins()
            .bitcast(types::I32X4, MemFlagsData::new(), v_f32x4);
        let sign_shr = self.fb.ins().ushr_imm_u(bits, 16);
        let sign_m = self.splat_i32(0x8000u32 as i32);
        let sign = self.fb.ins().band(sign_shr, sign_m);
        let abs_m = self.splat_i32(0x7FFF_FFFFu32 as i32);
        let abs_b = self.fb.ins().band(bits, abs_m);

        // Bit 31 of `abs_b` is 0, so signed SIMD compares equal unsigned with zero SSE2 sign-flip!
        let min_norm = self.splat_i32(0x3880_0000u32 as i32);
        let max_norm_ovf = self.splat_i32(0x4780_0000u32 as i32);
        let inf_bits = self.splat_i32(0x7F80_0000u32 as i32);
        let is_sub = self.fb.ins().icmp(IntCC::SignedLessThan, abs_b, min_norm);
        let is_ovf = self
            .fb
            .ins()
            .icmp(IntCC::SignedGreaterThanOrEqual, abs_b, max_norm_ovf);
        let is_nan = self
            .fb
            .ins()
            .icmp(IntCC::SignedGreaterThan, abs_b, inf_bits);

        // Subnormal / underflow: add 0.5f (ULP = 2^-24 = exact f16 subnormal step, hardware RTE!).
        let abs_f = self
            .fb
            .ins()
            .bitcast(types::F32X4, MemFlagsData::new(), abs_b);
        let half_f = self.splat_f32(0.5);
        let half_i = self.splat_i32(0x3F00_0000u32 as i32);
        let sub_sum = self.fb.ins().fadd(abs_f, half_f);
        let sub_sum_i = self
            .fb
            .ins()
            .bitcast(types::I32X4, MemFlagsData::new(), sub_sum);
        let sub_h = self.fb.ins().isub(sub_sum_i, half_i);

        // Normal RTE: round_bias = 0x0FFF + ((abs_b >> 13) & 1).
        let bias_i = self.splat_i32(0x3800_0000u32 as i32);
        let r_base = self.splat_i32(0x0FFFu32 as i32);
        let one_i = self.splat_i32(1);
        let shr13 = self.fb.ins().ushr_imm_u(abs_b, 13);
        let lsb = self.fb.ins().band(shr13, one_i);
        let r_bias = self.fb.ins().iadd(r_base, lsb);
        let rebiased = self.fb.ins().isub(abs_b, bias_i);
        let rounded = self.fb.ins().iadd(rebiased, r_bias);
        let norm_h = self.fb.ins().ushr_imm_u(rounded, 13);

        // Overflow -> Inf (0x7C00), NaN -> preserve 10-bit payload (quieting only when requested
        // or when the high 10 payload bits are zero so NaN never degenerates into Inf).
        let h_inf = self.splat_i32(0x7C00u32 as i32);
        let h_qnan = self.splat_i32(0x7E00u32 as i32);
        let mant_m = self.splat_i32(0x03FFu32 as i32);
        let nan_payload = self.fb.ins().band(shr13, mant_m);
        let nan_h = if preserve_snan {
            let zero_i = self.splat_i32(0);
            let payload_zero = self.fb.ins().icmp(IntCC::Equal, nan_payload, zero_i);
            let nan_preserved = self.fb.ins().bor(h_inf, nan_payload);
            self.fb.ins().bitselect(payload_zero, h_qnan, nan_preserved)
        } else {
            self.fb.ins().bor(h_qnan, nan_payload)
        };

        let ovf_or_norm = self.fb.ins().bitselect(is_ovf, h_inf, norm_h);
        let non_sub = self.fb.ins().bitselect(is_nan, nan_h, ovf_or_norm);
        let mag = self.fb.ins().bitselect(is_sub, sub_h, non_sub);
        self.fb.ins().bor(sign, mag)
    }

    /// Diagnostic knob (`VROOOM_FAST_F16=1`, default `false`): when enabled, non-RTZ
    /// `Op::FConvert(f32 -> f16)` keeps values in FP32 without software FP16 rounding
    /// (FP16 memory stores / `PackHalf2x16` / bitcasts still convert explicitly).
    #[inline]
    pub(super) fn fast_f16_enabled() -> bool {
        crate::jit_arena::fast_f16_enabled()
    }

    /// Exact IEEE-754 branchless 4-lane SIMD `f32 -> f16 (RTE) -> f32` quantization directly
    /// in FP32 space (~16 ops vs ~55 ops for pack+unpack). Bit-exact across all `f32` values
    /// including subnormals, ties-to-even boundaries, overflow to `±Inf`, `-0.0`, and `NaN`.
    pub(super) fn emit_f32x4_quantize_f16_rte(&mut self, v_f32x4: Value) -> Value {
        let bits = self
            .fb
            .ins()
            .bitcast(types::I32X4, MemFlagsData::new(), v_f32x4);
        let sign_m = self.splat_i32(0x8000_0000u32 as i32);
        let abs_m = self.splat_i32(0x7FFF_FFFFu32 as i32);
        let sign = self.fb.ins().band(bits, sign_m);
        let abs_b = self.fb.ins().band(bits, abs_m);

        let min_norm = self.splat_i32(0x3880_0000u32 as i32); // 2^-14
        let max_ovf = self.splat_i32(0x4780_0000u32 as i32); // 65536.0 -> Inf
        let inf_bits = self.splat_i32(0x7F80_0000u32 as i32);
        let is_sub = self.fb.ins().icmp(IntCC::SignedLessThan, abs_b, min_norm);
        let is_nan = self
            .fb
            .ins()
            .icmp(IntCC::SignedGreaterThan, abs_b, inf_bits);

        // Subnormal / underflow: (|x| + 0.5) - 0.5 rounds to exact 2^-24 f16 subnormal grid (RTE).
        let abs_f = self
            .fb
            .ins()
            .bitcast(types::F32X4, MemFlagsData::new(), abs_b);
        let half_f = self.splat_f32(0.5);
        let sub_p = self.fb.ins().fadd(abs_f, half_f);
        let sub_f = self.fb.ins().fsub(sub_p, half_f);
        let sub_b = self
            .fb
            .ins()
            .bitcast(types::I32X4, MemFlagsData::new(), sub_f);

        // Normal RTE directly in FP32: round off low 13 mantissa bits in place.
        let r_base = self.splat_i32(0x0FFFu32 as i32);
        let one_i = self.splat_i32(1);
        let mant_clr = self.splat_i32(!0x1FFFu32 as i32);
        let shr13 = self.fb.ins().ushr_imm_u(abs_b, 13);
        let lsb = self.fb.ins().band(shr13, one_i);
        let r_bias = self.fb.ins().iadd(r_base, lsb);
        let sum = self.fb.ins().iadd(abs_b, r_bias);
        let norm_b = self.fb.ins().band(sum, mant_clr);
        let is_ovf = self
            .fb
            .ins()
            .icmp(IntCC::SignedGreaterThanOrEqual, norm_b, max_ovf);

        let qnan_bit = self.splat_i32(0x0040_0000u32 as i32);
        let qnan_b = self.fb.ins().bor(abs_b, qnan_bit);

        let ovf_or_norm = self.fb.ins().bitselect(is_ovf, inf_bits, norm_b);
        let non_sub = self.fb.ins().bitselect(is_nan, qnan_b, ovf_or_norm);
        let mag = self.fb.ins().bitselect(is_sub, sub_b, non_sub);
        let final_bits = self.fb.ins().bor(sign, mag);
        self.fb
            .ins()
            .bitcast(types::F32X4, MemFlagsData::new(), final_bits)
    }

    /// SPIR-V `OpQuantizeToF16`: quantize FP32 lanes to FP16 precision and range,
    /// flushing values below the smallest normal FP16 (`2^-14`) to signed zero,
    /// overflowing magnitudes beyond FP16 max to signed `±Inf`, and preserving `NaN`.
    pub(super) fn emit_f32x4_op_quantize_to_f16(&mut self, v_f32x4: Value) -> Value {
        let bits = self
            .fb
            .ins()
            .bitcast(types::I32X4, MemFlagsData::new(), v_f32x4);
        let sign_m = self.splat_i32(0x8000_0000u32 as i32);
        let abs_m = self.splat_i32(0x7FFF_FFFFu32 as i32);
        let sign = self.fb.ins().band(bits, sign_m);
        let abs_b = self.fb.ins().band(bits, abs_m);

        let min_norm = self.splat_i32(0x3880_0000u32 as i32); // 2^-14
        let max_ovf = self.splat_i32(0x4780_0000u32 as i32); // 65536.0 -> Inf
        let inf_bits = self.splat_i32(0x7F80_0000u32 as i32);
        let zero_i = self.splat_i32(0);
        let is_sub = self.fb.ins().icmp(IntCC::SignedLessThan, abs_b, min_norm);
        let is_nan = self
            .fb
            .ins()
            .icmp(IntCC::SignedGreaterThan, abs_b, inf_bits);

        let r_base = self.splat_i32(0x0FFFu32 as i32);
        let one_i = self.splat_i32(1);
        let mant_clr = self.splat_i32(!0x1FFFu32 as i32);
        let shr13 = self.fb.ins().ushr_imm_u(abs_b, 13);
        let lsb = self.fb.ins().band(shr13, one_i);
        let r_bias = self.fb.ins().iadd(r_base, lsb);
        let sum = self.fb.ins().iadd(abs_b, r_bias);
        let norm_b = self.fb.ins().band(sum, mant_clr);
        let is_ovf = self
            .fb
            .ins()
            .icmp(IntCC::SignedGreaterThanOrEqual, norm_b, max_ovf);

        let qnan_bit = self.splat_i32(0x0040_0000u32 as i32);
        let qnan_b = self.fb.ins().bor(abs_b, qnan_bit);

        let ovf_or_norm = self.fb.ins().bitselect(is_ovf, inf_bits, norm_b);
        let non_sub = self.fb.ins().bitselect(is_nan, qnan_b, ovf_or_norm);
        let mag = self.fb.ins().bitselect(is_sub, zero_i, non_sub);
        let final_bits = self.fb.ins().bor(sign, mag);
        self.fb
            .ins()
            .bitcast(types::F32X4, MemFlagsData::new(), final_bits)
    }

    pub(super) fn maybe_round_f16(&mut self, val: SimdVal, ty_id: u32) -> SimdVal {
        if !self.spv.uses_float_controls || self.float_scalar_width(ty_id) != Some(16) {
            return val;
        }
        if !self.rounding_mode_rtz_16 {
            return self.map_unary(&val, |s, v| s.emit_f32x4_quantize_f16_rte(v));
        }
        let f2h = self.math.f32_to_f16_rtz;
        self.map_unary(&val, |s, v| {
            let mut res = s.zero_vec(types::F32X4);
            for lane in 0..4u8 {
                let fx = s.fb.ins().extractlane(v, lane);
                let c1 = s.fb.ins().call(f2h, &[fx]);
                let h = s.fb.inst_results(c1)[0];
                let c2 = s.fb.ins().call(s.math.f16_to_f32, &[h]);
                let r = s.fb.inst_results(c2)[0];
                res = s.fb.ins().insertlane(res, r, lane);
            }
            res
        })
    }

    pub(super) fn is_i64_scalar(&self, ty_id: u32) -> bool {
        match self.spv.types.get(&ty_id) {
            Some(SpirvType::Int { width: 64, .. }) => true,
            Some(SpirvType::AccelerationStructureKHR) => true,
            Some(SpirvType::Pointer { storage_class, .. }) => is_first_class_ptr_sc(*storage_class),
            _ => false,
        }
    }

    pub(super) fn clif_scalar_vec_ty(&self, ty_id: u32) -> types::Type {
        match self.spv.types.get(&ty_id) {
            Some(SpirvType::Float { .. }) => types::F32X4,
            Some(SpirvType::Int { width: 64, .. }) | Some(SpirvType::AccelerationStructureKHR) => {
                types::I64
            }
            Some(SpirvType::Pointer { storage_class, .. })
                if is_first_class_ptr_sc(*storage_class) =>
            {
                types::I64
            }
            _ => types::I32X4,
        }
    }

    pub(super) fn ray_query_elem_count(&self, ty_id: u32) -> Option<usize> {
        match self.spv.types.get(&ty_id) {
            Some(SpirvType::RayQueryKHR) => Some(1),
            Some(SpirvType::Array {
                elem_ty,
                len_const_id,
                ..
            }) => {
                let inner = self.ray_query_elem_count(*elem_ty)?;
                let len = self.const_u32(*len_const_id).unwrap_or(1).max(1) as usize;
                Some(inner.saturating_mul(len))
            }
            _ => None,
        }
    }

    pub(super) fn alloc_ray_query_storage(
        &mut self,
        count: usize,
    ) -> Result<RayQueryStorage, CompileError> {
        let (aligned, bytes) = reserve_ray_query_storage(&mut self.ray_query_storage_bytes, count)?;
        if self.has_barrier_coroutine {
            Ok(RayQueryStorage::Spill(aligned))
        } else {
            let slot = self.fb.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                bytes,
                4,
            ));
            Ok(RayQueryStorage::Stack(slot))
        }
    }

    pub(super) fn rq_scratch_addr(&mut self, offset: i32) -> Value {
        let slot = match self.rq_scratch_slot {
            Some(s) => s,
            None => {
                let s = self.fb.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    256,
                    4,
                ));
                self.rq_scratch_slot = Some(s);
                s
            }
        };
        self.fb.ins().stack_addr(self.ptr_ty, slot, offset)
    }

    pub(super) fn emit_rq_base_ptr(&mut self, storage: RayQueryStorage) -> Value {
        match storage {
            RayQueryStorage::Stack(slot) => self.fb.ins().stack_addr(self.ptr_ty, slot, 0),
            RayQueryStorage::Spill(off) => {
                let strip = self
                    .strip_var_opt
                    .map(|sv| self.fb.use_var(sv))
                    .unwrap_or_else(|| self.fb.ins().iconst(types::I32, 0));
                let strip_u64 = self.fb.ins().uextend(types::I64, strip);
                let strip_off = self.fb.ins().imul(strip_u64, self.spill_stride_u64);
                let frame_ptr = self.fb.ins().iadd(self.spill_ptr, strip_off);
                if off == 0 {
                    frame_ptr
                } else {
                    self.fb.ins().iadd_imm_u(frame_ptr, off as i64)
                }
            }
        }
    }

    pub(super) fn emit_active_exec_mask_u32(&mut self) -> Value {
        let active_v = self.fb.use_var(self.exec_mask_var);
        let hb = self.fb.ins().vhigh_bits(types::I8, active_v);
        self.fb.ins().uextend(types::I32, hb)
    }

    pub(super) fn resolve_ray_query_ptr(
        &mut self,
        rq_ptr_id: u32,
    ) -> Result<(RayQueryStorage, usize, Option<Variable>, usize), CompileError> {
        match self.resolve_ptr(rq_ptr_id)? {
            PtrVal::RayQuery {
                storage,
                elem_offset,
                dyn_elem_offset,
                total_elems,
                ..
            } => Ok((storage, elem_offset, dyn_elem_offset, total_elems)),
            _ => Err(CompileError::Unsupported(
                "RayQuery op requires pointer to OpTypeRayQueryKHR".into(),
            )),
        }
    }

    pub(super) fn emit_rq_elem_ptr_const(
        &mut self,
        base_ptr: Value,
        elem_offset: usize,
        total_elems: usize,
    ) -> Value {
        let clamped = elem_offset.min(total_elems.saturating_sub(1));
        let byte_off = (clamped * crate::rt::RAY_QUERY_QUAD_BYTES) as i64;
        if byte_off == 0 {
            base_ptr
        } else {
            self.fb.ins().iadd_imm_u(base_ptr, byte_off)
        }
    }

    pub(super) fn emit_rq_elem_ptr_lane(
        &mut self,
        base_ptr: Value,
        elem_offset: usize,
        dyn_v: Value,
        lane: u8,
        total_elems: usize,
    ) -> Value {
        let dv = self.fb.ins().extractlane(dyn_v, lane);
        let dv64 = self.fb.ins().uextend(types::I64, dv);
        let base_off = elem_offset.min(total_elems) as i64;
        let raw64 = if base_off == 0 {
            dv64
        } else {
            self.fb.ins().iadd_imm_u(dv64, base_off)
        };
        let max64 = self
            .fb
            .ins()
            .iconst(types::I64, total_elems.saturating_sub(1) as i64);
        let idx64 = self.fb.ins().umin(raw64, max64);
        let off64 = self
            .fb
            .ins()
            .imul_imm_u(idx64, crate::rt::RAY_QUERY_QUAD_BYTES as i64);
        self.fb.ins().iadd(base_ptr, off64)
    }

    pub(super) fn emit_ray_query_init(&mut self, ops: &[u32]) -> Result<(), CompileError> {
        if ops.len() < 8 {
            return Err(CompileError::Unsupported(
                "OpRayQueryInitializeKHR requires 8 operands".into(),
            ));
        }
        let (storage, elem_offset, dyn_elem_offset, total_elems) =
            self.resolve_ray_query_ptr(ops[0])?;
        let accel_comps = self.eval_val(ops[1])?.as_components();
        let ray_flags = self.eval_val(ops[2])?.as_scalar()?;
        let cull_mask = self.eval_val(ops[3])?.as_scalar()?;
        let origin = self.eval_val(ops[4])?.as_components();
        let t_min = self.eval_val(ops[5])?.as_scalar()?;
        let dir = self.eval_val(ops[6])?.as_components();
        let t_max = self.eval_val(ops[7])?.as_scalar()?;
        if origin.len() < 3 || dir.len() < 3 {
            return Err(CompileError::Unsupported(
                "OpRayQueryInitializeKHR expects vec3 origin and direction".into(),
            ));
        }

        let args_ptr = self.rq_scratch_addr(0);
        let flags = MemFlagsData::trusted();
        let zero64 = self.fb.ins().iconst(types::I64, 0);
        for lane in 0..4usize {
            let tlas_l = if lane < accel_comps.len() {
                accel_comps[lane]
            } else if !accel_comps.is_empty() {
                accel_comps[0]
            } else {
                zero64
            };
            if self.fb.func.dfg.value_type(tlas_l) != types::I64 {
                return Err(CompileError::Unsupported(
                    "OpRayQueryInitializeKHR acceleration structure must be i64".into(),
                ));
            }
            self.fb
                .ins()
                .store(flags, tlas_l, args_ptr, (lane * 8) as i32);
        }
        self.fb.ins().store(flags, ray_flags, args_ptr, 32);
        self.fb.ins().store(flags, cull_mask, args_ptr, 48);
        self.fb.ins().store(flags, origin[0], args_ptr, 64);
        self.fb.ins().store(flags, origin[1], args_ptr, 80);
        self.fb.ins().store(flags, origin[2], args_ptr, 96);
        self.fb.ins().store(flags, t_min, args_ptr, 112);
        self.fb.ins().store(flags, dir[0], args_ptr, 128);
        self.fb.ins().store(flags, dir[1], args_ptr, 144);
        self.fb.ins().store(flags, dir[2], args_ptr, 160);
        self.fb.ins().store(flags, t_max, args_ptr, 176);

        let exec_mask = self.emit_active_exec_mask_u32();
        let base_ptr = self.emit_rq_base_ptr(storage);
        if let Some(dv) = dyn_elem_offset {
            let dyn_v = self.fb.use_var(dv);
            for lane in 0..4u8 {
                let rq_ptr =
                    self.emit_rq_elem_ptr_lane(base_ptr, elem_offset, dyn_v, lane, total_elems);
                let lbit = self.fb.ins().iconst(types::I32, 1i64 << lane);
                let lmask = self.fb.ins().band(exec_mask, lbit);
                self.fb
                    .ins()
                    .call(self.math.rq_init, &[rq_ptr, args_ptr, lmask]);
            }
        } else {
            let rq_ptr = self.emit_rq_elem_ptr_const(base_ptr, elem_offset, total_elems);
            self.fb
                .ins()
                .call(self.math.rq_init, &[rq_ptr, args_ptr, exec_mask]);
        }
        Ok(())
    }

    pub(super) fn emit_ray_query_proceed(&mut self, inst: &SpirvInst) -> Result<(), CompileError> {
        let (rt, rid) = self.inst_result_pair(inst)?;
        if inst.operands.len() < 3 {
            return Err(CompileError::Unsupported(
                "OpRayQueryProceedKHR requires a ray query pointer operand".into(),
            ));
        }
        let (storage, elem_offset, dyn_elem_offset, total_elems) =
            self.resolve_ray_query_ptr(inst.operands[2])?;
        let exec_mask = self.emit_active_exec_mask_u32();
        let base_ptr = self.emit_rq_base_ptr(storage);
        let out_mask = if let Some(dv) = dyn_elem_offset {
            let dyn_v = self.fb.use_var(dv);
            let mut acc = self.fb.ins().iconst(types::I32, 0);
            for lane in 0..4u8 {
                let rq_ptr =
                    self.emit_rq_elem_ptr_lane(base_ptr, elem_offset, dyn_v, lane, total_elems);
                let lbit = self.fb.ins().iconst(types::I32, 1i64 << lane);
                let lmask = self.fb.ins().band(exec_mask, lbit);
                let call = self.fb.ins().call(self.math.rq_proceed, &[rq_ptr, lmask]);
                let r = self.fb.inst_results(call)[0];
                acc = self.fb.ins().bor(acc, r);
            }
            acc
        } else {
            let rq_ptr = self.emit_rq_elem_ptr_const(base_ptr, elem_offset, total_elems);
            let call = self
                .fb
                .ins()
                .call(self.math.rq_proceed, &[rq_ptr, exec_mask]);
            self.fb.inst_results(call)[0]
        };
        let splat = self.fb.ins().splat(types::I32X4, out_mask);
        let bits = self.const_i32x4([1, 2, 4, 8]);
        let masked = self.fb.ins().band(splat, bits);
        let zero = self.splat_i32(0);
        let bool_v = self.fb.ins().icmp(IntCC::NotEqual, masked, zero);
        self.define_ssa(rid, rt, SimdVal::Scalar(bool_v));
        Ok(())
    }

    pub(super) fn emit_ray_query_simple(
        &mut self,
        rq_ptr_id: u32,
        func: cranelift_codegen::ir::FuncRef,
    ) -> Result<(), CompileError> {
        let (storage, elem_offset, dyn_elem_offset, total_elems) =
            self.resolve_ray_query_ptr(rq_ptr_id)?;
        let exec_mask = self.emit_active_exec_mask_u32();
        let base_ptr = self.emit_rq_base_ptr(storage);
        if let Some(dv) = dyn_elem_offset {
            let dyn_v = self.fb.use_var(dv);
            for lane in 0..4u8 {
                let rq_ptr =
                    self.emit_rq_elem_ptr_lane(base_ptr, elem_offset, dyn_v, lane, total_elems);
                let lbit = self.fb.ins().iconst(types::I32, 1i64 << lane);
                let lmask = self.fb.ins().band(exec_mask, lbit);
                self.fb.ins().call(func, &[rq_ptr, lmask]);
            }
        } else {
            let rq_ptr = self.emit_rq_elem_ptr_const(base_ptr, elem_offset, total_elems);
            self.fb.ins().call(func, &[rq_ptr, exec_mask]);
        }
        Ok(())
    }

    pub(super) fn emit_ray_query_generate(&mut self, ops: &[u32]) -> Result<(), CompileError> {
        if ops.len() < 2 {
            return Err(CompileError::Unsupported(
                "OpRayQueryGenerateIntersectionKHR requires 2 operands".into(),
            ));
        }
        let (storage, elem_offset, dyn_elem_offset, total_elems) =
            self.resolve_ray_query_ptr(ops[0])?;
        let hit_t = self.eval_val(ops[1])?.as_scalar()?;
        let hit_t_ptr = self.rq_scratch_addr(0);
        let flags = MemFlagsData::trusted();
        self.fb.ins().store(flags, hit_t, hit_t_ptr, 0);
        let exec_mask = self.emit_active_exec_mask_u32();
        let base_ptr = self.emit_rq_base_ptr(storage);
        if let Some(dv) = dyn_elem_offset {
            let dyn_v = self.fb.use_var(dv);
            for lane in 0..4u8 {
                let rq_ptr =
                    self.emit_rq_elem_ptr_lane(base_ptr, elem_offset, dyn_v, lane, total_elems);
                let lbit = self.fb.ins().iconst(types::I32, 1i64 << lane);
                let lmask = self.fb.ins().band(exec_mask, lbit);
                self.fb
                    .ins()
                    .call(self.math.rq_generate, &[rq_ptr, hit_t_ptr, lmask]);
            }
        } else {
            let rq_ptr = self.emit_rq_elem_ptr_const(base_ptr, elem_offset, total_elems);
            self.fb
                .ins()
                .call(self.math.rq_generate, &[rq_ptr, hit_t_ptr, exec_mask]);
        }
        Ok(())
    }

    pub(super) fn emit_ray_query_get(
        &mut self,
        inst: &SpirvInst,
        prop: u32,
        has_intersection_op: bool,
    ) -> Result<(), CompileError> {
        let (rt, rid) = self.inst_result_pair(inst)?;
        let min_ops = if has_intersection_op { 4 } else { 3 };
        if inst.operands.len() < min_ops {
            return Err(CompileError::Unsupported(format!(
                "{:?} requires at least {min_ops} operands",
                inst.op
            )));
        }
        let (storage, elem_offset, dyn_elem_offset, total_elems) =
            self.resolve_ray_query_ptr(inst.operands[2])?;
        let comm_v = if has_intersection_op {
            self.eval_val(inst.operands[3])?.as_scalar()?
        } else {
            self.splat_i32(0)
        };
        let comm_ptr = self.rq_scratch_addr(0);
        let out_ptr = self.rq_scratch_addr(16);
        let flags = MemFlagsData::trusted();
        self.fb.ins().store(flags, comm_v, comm_ptr, 0);
        let prop_v = self.fb.ins().iconst(types::I32, prop as i64);
        let comp_tys = self.type_component_types(rt);
        let exec_mask = self.emit_active_exec_mask_u32();
        let base_ptr = self.emit_rq_base_ptr(storage);

        // `rq_scratch_slot` holds 16 B (`comm_ptr`) + 240 B (`out_ptr`, 15 × 16-byte SIMD slots).
        if comp_tys.len() > 15
            || comp_tys
                .iter()
                .any(|&vty| vty != types::F32X4 && vty != types::I32X4)
        {
            return Err(CompileError::Unsupported(format!(
                "OpRayQueryGet* return type has invalid/unsupported component layout ({} components)",
                comp_tys.len()
            )));
        }
        let vals = if let Some(dv) = dyn_elem_offset {
            let dyn_v = self.fb.use_var(dv);
            let mut acc: Vec<Value> = comp_tys.iter().map(|&vty| self.zero_vec(vty)).collect();
            for lane in 0..4u8 {
                let rq_ptr =
                    self.emit_rq_elem_ptr_lane(base_ptr, elem_offset, dyn_v, lane, total_elems);
                let lbit = self.fb.ins().iconst(types::I32, 1i64 << lane);
                let lmask = self.fb.ins().band(exec_mask, lbit);
                self.fb.ins().call(
                    self.math.rq_get,
                    &[rq_ptr, prop_v, comm_ptr, out_ptr, lmask],
                );
                for (i, &vty) in comp_tys.iter().enumerate() {
                    let scalar_ty = if vty == types::F32X4 {
                        types::F32
                    } else {
                        types::I32
                    };
                    let sv = self.fb.ins().load(
                        scalar_ty,
                        flags,
                        out_ptr,
                        (i * 16 + (lane as usize) * 4) as i32,
                    );
                    acc[i] = self.fb.ins().insertlane(acc[i], sv, lane);
                }
            }
            acc
        } else {
            let rq_ptr = self.emit_rq_elem_ptr_const(base_ptr, elem_offset, total_elems);
            self.fb.ins().call(
                self.math.rq_get,
                &[rq_ptr, prop_v, comm_ptr, out_ptr, exec_mask],
            );
            let mut out = Vec::with_capacity(comp_tys.len());
            for (i, &vty) in comp_tys.iter().enumerate() {
                let v = self.fb.ins().load(vty, flags, out_ptr, (i * 16) as i32);
                out.push(v);
            }
            out
        };

        let res = if vals.len() == 1 {
            SimdVal::Scalar(vals[0])
        } else {
            SimdVal::Vector(vals)
        };
        self.define_ssa(rid, rt, res);
        Ok(())
    }

    pub(super) fn type_component_types(&self, ty_id: u32) -> Vec<types::Type> {
        match self.spv.types.get(&ty_id) {
            Some(SpirvType::Vector { elem_ty, count }) => {
                if self.is_i64_scalar(*elem_ty) {
                    vec![types::I64; (*count as usize) * 4]
                } else {
                    vec![self.clif_scalar_vec_ty(*elem_ty); *count as usize]
                }
            }
            Some(SpirvType::Matrix { col_ty, col_count }) => {
                let col_tys = self.type_component_types(*col_ty);
                let mut out = Vec::with_capacity(col_tys.len() * (*col_count as usize));
                for _ in 0..*col_count {
                    out.extend_from_slice(&col_tys);
                }
                out
            }
            Some(SpirvType::Array {
                elem_ty,
                len_const_id,
                ..
            }) => {
                let len = self.const_u32(*len_const_id).unwrap_or(1) as usize;
                let elem_tys = self.type_component_types(*elem_ty);
                let mut out = Vec::with_capacity(elem_tys.len() * len);
                for _ in 0..len {
                    out.extend_from_slice(&elem_tys);
                }
                out
            }
            Some(SpirvType::Struct { member_tys, .. }) => {
                let mut out = Vec::new();
                for &m in member_tys {
                    out.extend(self.type_component_types(m));
                }
                out
            }
            Some(SpirvType::Void) | None => Vec::new(),
            _ => {
                if self.is_i64_scalar(ty_id) {
                    vec![types::I64; 4]
                } else {
                    vec![self.clif_scalar_vec_ty(ty_id)]
                }
            }
        }
    }

    #[inline]
    fn emit_cached_vconst_u32(&mut self, vty: types::Type, lane_bits: u32) -> Value {
        if let Some(blk) = self.fb.current_block() {
            if let Some(&v) = self.block_const_cache.get(&(blk, vty, lane_bits)) {
                return v;
            }
            let b = lane_bits.to_le_bytes();
            let raw = [
                b[0], b[1], b[2], b[3], b[0], b[1], b[2], b[3], b[0], b[1], b[2], b[3], b[0], b[1],
                b[2], b[3],
            ];
            let handle = self
                .fb
                .func
                .dfg
                .constants
                .insert(ConstantData::from(raw.as_slice()));
            let v = self.fb.ins().vconst(vty, handle);
            self.block_const_cache.insert((blk, vty, lane_bits), v);
            return v;
        }
        let b = lane_bits.to_le_bytes();
        let raw = [
            b[0], b[1], b[2], b[3], b[0], b[1], b[2], b[3], b[0], b[1], b[2], b[3], b[0], b[1],
            b[2], b[3],
        ];
        let handle = self
            .fb
            .func
            .dfg
            .constants
            .insert(ConstantData::from(raw.as_slice()));
        self.fb.ins().vconst(vty, handle)
    }

    pub(super) fn zero_vec(&mut self, vty: types::Type) -> Value {
        if vty == types::F32X4 {
            self.emit_cached_vconst_u32(types::F32X4, 0)
        } else if vty == types::I64 {
            self.fb.ins().iconst(types::I64, 0)
        } else if vty == types::F64 {
            self.fb.ins().f64const(0.0)
        } else if vty == types::I32 {
            self.fb.ins().iconst(types::I32, 0)
        } else if vty == types::I8 {
            self.fb.ins().iconst(types::I8, 0)
        } else if vty == types::F32 {
            self.fb.ins().f32const(0.0)
        } else {
            self.emit_cached_vconst_u32(types::I32X4, 0)
        }
    }

    pub(super) fn splat_i32(&mut self, v: i32) -> Value {
        self.emit_cached_vconst_u32(types::I32X4, v as u32)
    }

    pub(super) fn splat_f32(&mut self, v: f32) -> Value {
        self.emit_cached_vconst_u32(types::F32X4, v.to_bits())
    }

    pub(super) fn splat_i64_lanes(&mut self, v: i64) -> [Value; 4] {
        let c = self.fb.ins().iconst(types::I64, v);
        [c, c, c, c]
    }

    pub(super) fn declare_tracked_var(&mut self, vty: types::Type) -> Variable {
        let var = self.fb.declare_var(vty);
        self.var_types.insert(var.as_u32(), vty);
        if let Some(rec) = self.hdr_var_recording.last_mut() {
            rec.push((var, vty));
        }
        if self.has_barrier_coroutine {
            self.spill_candidates.push((var, vty, SpillPolicy::Always));
        }
        var
    }

    pub(super) fn declare_tracked_var_opt(&mut self, vty: types::Type) -> Variable {
        self.declare_tracked_var_opt_hdr(vty, false)
    }

    pub(super) fn new_tracked_var(&mut self, vty: types::Type, init: Value) -> Variable {
        let var = self.declare_tracked_var(vty);
        self.fb.def_var(var, init);
        var
    }

    pub(super) fn new_opt_tracked_var(&mut self, vty: types::Type, init: Value) -> Variable {
        let var = self.declare_tracked_var_opt(vty);
        self.fb.def_var(var, init);
        self.record_var_def(var);
        var
    }

    pub(super) fn new_scoped_tracked_var(
        &mut self,
        vty: types::Type,
        init: Value,
        bar_start: usize,
    ) -> (Variable, Option<usize>) {
        let var = self.fb.declare_var(vty);
        if let Some(rec) = self.hdr_var_recording.last_mut() {
            rec.push((var, vty));
        }
        self.fb.def_var(var, init);
        let idx = if self.has_barrier_coroutine {
            let i = self.spill_candidates.len();
            self.spill_candidates
                .push((var, vty, SpillPolicy::BarrierRange(bar_start, bar_start)));
            Some(i)
        } else {
            None
        };
        (var, idx)
    }

    pub(super) fn close_scoped_vars(&mut self, idxs: &[Option<usize>], bar_start: usize) {
        if !self.has_barrier_coroutine {
            return;
        }
        let bar_end = self.barriers.len();
        for &opt_i in idxs {
            if let Some(i) = opt_i {
                if let Some(entry) = self.spill_candidates.get_mut(i) {
                    entry.2 = SpillPolicy::BarrierRange(bar_start, bar_end);
                }
            }
        }
    }

    #[inline]
    pub(super) fn record_var_def(&mut self, var: Variable) {
        if !self.has_barrier_coroutine {
            return;
        }
        if let Some(blk) = self.fb.current_block() {
            let list = self.var_def_blks.entry(var.as_u32()).or_default();
            if list.last() != Some(&blk) {
                list.push(blk);
            }
        }
    }

    #[inline]
    pub(super) fn record_var_use(&mut self, var: Variable) {
        if !self.has_barrier_coroutine {
            return;
        }
        if let Some(blk) = self.fb.current_block() {
            let list = self.var_use_blks.entry(var.as_u32()).or_default();
            if list.last() != Some(&blk) {
                list.push(blk);
            }
        }
    }

    #[inline]
    pub(super) fn record_ptr_use(&mut self, ptr: &PtrVal) {
        if !self.has_barrier_coroutine {
            return;
        }
        if let Some(blk) = self.fb.current_block() {
            ptr.for_each_tracked_var(|var| {
                let list = self.var_use_blks.entry(var.as_u32()).or_default();
                if list.last() != Some(&blk) {
                    list.push(blk);
                }
            });
        }
    }

    #[inline]
    pub(super) fn maybe_seal(&mut self, blk: Block) {
        // Every block passed to `maybe_seal` has all of its CFG predecessors emitted already,
        // even in barrier-coroutine shaders (only `strip_init_blk`, `normal_entry_blk`,
        // `resume_blk[*]`, and epilogue blocks defer sealing to `seal_all_blocks()`).
        self.fb.seal_block(blk);
    }

    #[inline(always)]
    pub(super) fn push_cf_arm(&mut self) -> u32 {
        self.next_cf_arm_id = self.next_cf_arm_id.wrapping_add(1).max(1);
        let arm = self.next_cf_arm_id;
        self.live_cf_stack.push(arm);
        arm
    }

    #[inline(always)]
    pub(super) fn pop_cf_arm(&mut self) {
        self.live_cf_stack.pop();
    }

    #[inline(always)]
    pub(super) fn is_escaping_loop_def(&self, id: u32) -> bool {
        self.outer_loop_pre_init_vars.is_some() && self.ssa_plan.loop_escaping_ids.contains(&id)
    }

    pub(super) fn get_or_build_ssa_plan(&mut self, func: &SpirvFunction) -> Arc<FuncSsaPlan> {
        if let Some(cached) = self.func_ssa_plans.get(&func.id) {
            return Arc::clone(cached);
        }
        let plan = Arc::new(classify_func_ssa(
            self.spv,
            func,
            self.has_barrier_coroutine,
            self.has_cross_strip_subgroup_ops,
        ));
        self.func_ssa_plans.insert(func.id, Arc::clone(&plan));
        plan
    }

    #[inline(always)]
    pub(super) fn verify_direct_dom(
        &self,
        def_blk: Block,
        arm: u32,
        epoch: u32,
        id: u32,
    ) -> Result<(), CompileError> {
        if self.fb.current_block() == Some(def_blk) {
            return Ok(());
        }
        let dom_ok =
            epoch == self.live_bar_epoch && (arm == 0 || self.live_cf_stack.contains(&arm));
        if !dom_ok {
            debug_assert!(
                false,
                "direct SSA value %{id} from {def_blk:?} (arm={arm}, epoch={epoch}) does not dominate {:?} (stack={:?}, epoch={})",
                self.fb.current_block(),
                self.live_cf_stack,
                self.live_bar_epoch
            );
            return Err(CompileError::Unsupported(format!(
                "SSA value %{id} does not dominate its use in predicated CFG"
            )));
        }
        Ok(())
    }

    #[inline]
    pub(super) fn eval_ptr_byte_offset(
        &mut self,
        const_offset: Option<u32>,
        byte_offset: Option<Variable>,
    ) -> Value {
        if let Some(v) = byte_offset {
            self.record_var_use(v);
            self.fb.use_var(v)
        } else {
            self.splat_i32(const_offset.unwrap_or(0) as i32)
        }
    }

    #[inline]
    pub(super) fn materialize_ptr_byte_offset(
        &mut self,
        const_offset: Option<u32>,
        byte_offset: &mut Option<Variable>,
    ) -> Variable {
        if let Some(v) = *byte_offset {
            v
        } else {
            let init = self.splat_i32(const_offset.unwrap_or(0) as i32);
            let v = self.new_opt_tracked_var(types::I32X4, init);
            *byte_offset = Some(v);
            v
        }
    }

    #[inline]
    pub(super) fn ptr_is_readonly(&self, ptr: &PtrVal) -> bool {
        match ptr {
            PtrVal::Buffer {
                is_readonly_ubo, ..
            } => *is_readonly_ubo,
            PtrVal::PushConstant { .. } => true,
            PtrVal::RawAddr { is_readonly, .. } => *is_readonly,
            _ => false,
        }
    }

    pub(super) fn define_ssa(&mut self, id: u32, ty_id: u32, val: SimdVal) {
        if self.ssa_plan.direct_ok_ids.contains(&id) && !self.ssa_vars.contains_key(&id) {
            if let Some(def_blk) = self.fb.current_block() {
                let arm = self.live_cf_stack.last().copied().unwrap_or(0);
                let epoch = self.live_bar_epoch;
                let binding = match val {
                    SimdVal::Scalar(v) => SsaBinding::DirectScalar {
                        def_blk,
                        arm,
                        epoch,
                        val: v,
                    },
                    SimdVal::Vector(vs) => SsaBinding::DirectVec {
                        def_blk,
                        arm,
                        epoch,
                        vals: vs,
                    },
                };
                self.ssa_vars.insert(id, binding);
                self.ssa_types.insert(id, ty_id);
                return;
            }
        }

        let escaping_loop = self.is_escaping_loop_def(id);
        let comps = val.as_components();
        let vars: Vec<Variable> = match self.ssa_vars.get(&id) {
            Some(SsaBinding::VarScalar(v)) => vec![*v],
            Some(SsaBinding::VarVec(vs)) => vs.clone(),
            _ => {
                let mut declared = Vec::with_capacity(comps.len());
                for &v in &comps {
                    let vty = self.fb.func.dfg.value_type(v);
                    declared.push(self.declare_tracked_var_opt_hdr(vty, escaping_loop));
                }
                let binding = if declared.len() == 1 {
                    SsaBinding::VarScalar(declared[0])
                } else {
                    SsaBinding::VarVec(declared.clone())
                };
                self.ssa_vars.insert(id, binding);
                declared
            }
        };
        if escaping_loop && vars.len() == comps.len() && !comps.is_empty() {
            let em = self.fb.use_var(self.exec_mask_var);
            let old_vals: Vec<Value> = vars
                .iter()
                .map(|&v| {
                    self.record_var_use(v);
                    self.fb.use_var(v)
                })
                .collect();
            let blended = self.masked_select_slice(em, &comps, &old_vals);
            for (&var, &v) in vars.iter().zip(blended.iter()) {
                self.fb.def_var(var, v);
                self.record_var_def(var);
            }
        } else {
            for (&var, &v) in vars.iter().zip(comps.iter()) {
                self.fb.def_var(var, v);
                self.record_var_def(var);
            }
        }
        self.ssa_types.insert(id, ty_id);
    }

    pub(super) fn declare_tracked_var_opt_hdr(
        &mut self,
        vty: types::Type,
        record_for_loop: bool,
    ) -> Variable {
        let var = self.fb.declare_var(vty);
        if record_for_loop {
            if let Some(rec) = self.hdr_var_recording.last_mut() {
                rec.push((var, vty));
            } else if let Some(outer_vars) = self.outer_loop_pre_init_vars.as_mut() {
                outer_vars.push((var, vty));
            }
        }
        if self.has_barrier_coroutine {
            self.spill_candidates.push((var, vty, SpillPolicy::Tracked));
        }
        var
    }

    fn def_hdr_var_i32x4(&mut self, var: Variable, new_v: Value, blend: bool) {
        if blend {
            let em = self.fb.use_var(self.exec_mask_var);
            self.record_var_use(var);
            let old_v = self.fb.use_var(var);
            let blended = self.masked_select(em, new_v, old_v);
            self.fb.def_var(var, blended);
        } else {
            self.fb.def_var(var, new_v);
        }
        self.record_var_def(var);
    }

    fn def_hdr_quad_i64(&mut self, vars: [Variable; 4], new_vals: [Value; 4], blend: bool) {
        if blend {
            let em = self.fb.use_var(self.exec_mask_var);
            let mut old_vals = [new_vals[0]; 4];
            for i in 0..4 {
                self.record_var_use(vars[i]);
                old_vals[i] = self.fb.use_var(vars[i]);
            }
            let blended = self.masked_select_slice(em, &new_vals, &old_vals);
            for i in 0..4 {
                self.fb.def_var(vars[i], blended[i]);
                self.record_var_def(vars[i]);
            }
        } else {
            for i in 0..4 {
                self.fb.def_var(vars[i], new_vals[i]);
                self.record_var_def(vars[i]);
            }
        }
    }

    fn def_hdr_scalar_ptr(&mut self, var: Variable, new_v: Value, blend: bool) {
        if blend {
            let em = self.fb.use_var(self.exec_mask_var);
            let m0 = self.fb.ins().extractlane(em, 0);
            let on = self.fb.ins().icmp_imm_u(IntCC::NotEqual, m0, 0);
            self.record_var_use(var);
            let old_v = self.fb.use_var(var);
            let blended = self.fb.ins().select(on, new_v, old_v);
            self.fb.def_var(var, blended);
        } else {
            self.fb.def_var(var, new_v);
        }
        self.record_var_def(var);
    }

    fn hdr_clone_var_i32x4(&mut self, src: Variable, blend: bool) -> Variable {
        if blend {
            let val = self.fb.use_var(src);
            let dst = self.declare_tracked_var_opt_hdr(types::I32X4, true);
            self.def_hdr_var_i32x4(dst, val, true);
            dst
        } else {
            src
        }
    }

    fn hdr_clone_opt_var_i32x4(&mut self, src: Option<Variable>, blend: bool) -> Option<Variable> {
        src.map(|v| self.hdr_clone_var_i32x4(v, blend))
    }

    fn hdr_clone_scalar_ptr(&mut self, src: Variable, blend: bool) -> Variable {
        if blend {
            let val = self.fb.use_var(src);
            let dst = self.declare_tracked_var_opt_hdr(self.ptr_ty, true);
            self.def_hdr_scalar_ptr(dst, val, true);
            dst
        } else {
            src
        }
    }

    /// Define (or update in-place when re-emitted on a back-edge) any `PtrVal` entry in
    /// `self.ptrs`, reusing existing Cranelift `Variable`s for all dynamic pointer variants so
    /// Cranelift SSA builds valid loop phis, and lane-blending by `exec_mask_var` during
    /// `in_loop_hdr_emit` so exited lanes preserve their last-active pointers.
    pub(super) fn define_ptr(&mut self, res_id: u32, res_ty: u32, ptr: PtrVal) {
        let blend = self.is_escaping_loop_def(res_id);
        let is_bda = matches!(
            self.spv.types.get(&res_ty),
            Some(SpirvType::Pointer {
                storage_class: StorageClass::PhysicalStorageBuffer,
                ..
            })
        );
        let update_opt_var =
            |s: &mut Self, prev: Option<Variable>, cur: Option<Variable>, blend: bool| -> bool {
                match (prev, cur) {
                    (Some(pv), Some(cv)) => {
                        let v = s.fb.use_var(cv);
                        s.def_hdr_var_i32x4(pv, v, blend);
                        true
                    }
                    (None, None) => true,
                    _ => false,
                }
            };
        match ptr {
            PtrVal::RawAddr {
                addrs,
                bounds,
                pointee_ty,
                matrix_stride,
                row_major,
                is_image,
                is_readonly,
            } => {
                let addrs_vals = [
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
                if let Some(PtrVal::RawAddr {
                    addrs: prev_a,
                    bounds: prev_b,
                    is_readonly: prev_ro,
                    is_image: prev_img,
                    ..
                }) = self.ptrs.get(&res_id).cloned()
                {
                    self.def_hdr_quad_i64(prev_a, addrs_vals, blend);
                    if let (Some((pb, pe)), Some((bv, ev))) = (prev_b, bounds_vals) {
                        self.def_hdr_quad_i64(pb, bv, blend);
                        self.def_hdr_quad_i64(pe, ev, blend);
                    }
                    if let Some(PtrVal::RawAddr {
                        is_readonly: ro_slot,
                        is_image: img_slot,
                        ..
                    }) = self.ptrs.get_mut(&res_id)
                    {
                        *ro_slot = prev_ro || is_readonly;
                        *img_slot = prev_img || is_image;
                    }
                    if is_bda {
                        self.define_ssa(res_id, res_ty, SimdVal::Vector(addrs_vals.to_vec()));
                    } else {
                        self.ssa_types.insert(res_id, res_ty);
                    }
                    return;
                }
                let (dst_addrs, dst_bounds) = if blend {
                    let da = [
                        self.declare_tracked_var_opt_hdr(types::I64, true),
                        self.declare_tracked_var_opt_hdr(types::I64, true),
                        self.declare_tracked_var_opt_hdr(types::I64, true),
                        self.declare_tracked_var_opt_hdr(types::I64, true),
                    ];
                    self.def_hdr_quad_i64(da, addrs_vals, true);
                    let db = bounds_vals.map(|(bv, ev)| {
                        let nb = [
                            self.declare_tracked_var_opt_hdr(types::I64, true),
                            self.declare_tracked_var_opt_hdr(types::I64, true),
                            self.declare_tracked_var_opt_hdr(types::I64, true),
                            self.declare_tracked_var_opt_hdr(types::I64, true),
                        ];
                        let ne = [
                            self.declare_tracked_var_opt_hdr(types::I64, true),
                            self.declare_tracked_var_opt_hdr(types::I64, true),
                            self.declare_tracked_var_opt_hdr(types::I64, true),
                            self.declare_tracked_var_opt_hdr(types::I64, true),
                        ];
                        self.def_hdr_quad_i64(nb, bv, true);
                        self.def_hdr_quad_i64(ne, ev, true);
                        (nb, ne)
                    });
                    (da, db)
                } else {
                    (addrs, bounds)
                };
                if is_bda {
                    self.define_ssa(res_id, res_ty, SimdVal::Vector(addrs_vals.to_vec()));
                } else {
                    self.ssa_types.insert(res_id, res_ty);
                }
                self.ptrs.insert(
                    res_id,
                    PtrVal::RawAddr {
                        addrs: dst_addrs,
                        bounds: dst_bounds,
                        pointee_ty,
                        matrix_stride,
                        row_major,
                        is_image,
                        is_readonly,
                    },
                );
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
                if let Some(PtrVal::Buffer {
                    arr_elem: prev_ae,
                    const_offset: prev_co,
                    byte_offset: prev_bo,
                    dyn_binding: prev_db,
                    ..
                }) = self.ptrs.get(&res_id).cloned()
                {
                    let bo_ok = match (prev_bo, byte_offset) {
                        (Some(pbo), cur_bo) => {
                            let bo_v = self.eval_ptr_byte_offset(const_offset, cur_bo);
                            self.def_hdr_var_i32x4(pbo, bo_v, blend);
                            true
                        }
                        (None, None) => prev_co == const_offset,
                        (None, Some(_)) => false,
                    };
                    if prev_ae == arr_elem
                        && bo_ok
                        && update_opt_var(self, prev_db, dyn_binding, blend)
                    {
                        self.ssa_types.insert(res_id, res_ty);
                        return;
                    }
                }
                let bo = self.hdr_clone_opt_var_i32x4(byte_offset, blend);
                let db = self.hdr_clone_opt_var_i32x4(dyn_binding, blend);
                self.ssa_types.insert(res_id, res_ty);
                self.ptrs.insert(
                    res_id,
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
                    },
                );
            }
            PtrVal::Workgroup {
                const_offset,
                byte_offset,
                pointee_ty,
                matrix_stride,
                row_major,
            } => {
                if let Some(PtrVal::Workgroup {
                    const_offset: prev_co,
                    byte_offset: prev_bo,
                    ..
                }) = self.ptrs.get(&res_id).cloned()
                {
                    let bo_ok = match (prev_bo, byte_offset) {
                        (Some(pbo), cur_bo) => {
                            let bo_v = self.eval_ptr_byte_offset(const_offset, cur_bo);
                            self.def_hdr_var_i32x4(pbo, bo_v, blend);
                            true
                        }
                        (None, None) => prev_co == const_offset,
                        (None, Some(_)) => false,
                    };
                    if bo_ok {
                        self.ssa_types.insert(res_id, res_ty);
                        return;
                    }
                }
                let bo = self.hdr_clone_opt_var_i32x4(byte_offset, blend);
                self.ssa_types.insert(res_id, res_ty);
                self.ptrs.insert(
                    res_id,
                    PtrVal::Workgroup {
                        const_offset,
                        byte_offset: bo,
                        pointee_ty,
                        matrix_stride,
                        row_major,
                    },
                );
            }
            PtrVal::PushConstant {
                const_offset,
                byte_offset,
                pointee_ty,
                matrix_stride,
                row_major,
            } => {
                if let Some(PtrVal::PushConstant {
                    const_offset: prev_co,
                    byte_offset: prev_bo,
                    ..
                }) = self.ptrs.get(&res_id).cloned()
                {
                    let bo_ok = match (prev_bo, byte_offset) {
                        (Some(pbo), cur_bo) => {
                            let bo_v = self.eval_ptr_byte_offset(const_offset, cur_bo);
                            self.def_hdr_var_i32x4(pbo, bo_v, blend);
                            true
                        }
                        (None, None) => prev_co == const_offset,
                        (None, Some(_)) => false,
                    };
                    if bo_ok {
                        self.ssa_types.insert(res_id, res_ty);
                        return;
                    }
                }
                let bo = self.hdr_clone_opt_var_i32x4(byte_offset, blend);
                self.ssa_types.insert(res_id, res_ty);
                self.ptrs.insert(
                    res_id,
                    PtrVal::PushConstant {
                        const_offset,
                        byte_offset: bo,
                        pointee_ty,
                        matrix_stride,
                        row_major,
                    },
                );
            }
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
                if let Some(PtrVal::Local {
                    dyn_comp_offset: prev_d,
                    dyn_oob: prev_oob,
                    ..
                }) = self.ptrs.get(&res_id).cloned()
                {
                    if update_opt_var(self, prev_d, dyn_comp_offset, blend)
                        && update_opt_var(self, prev_oob, dyn_oob, blend)
                    {
                        self.ssa_types.insert(res_id, res_ty);
                        return;
                    }
                }
                let d = self.hdr_clone_opt_var_i32x4(dyn_comp_offset, blend);
                let oob = self.hdr_clone_opt_var_i32x4(dyn_oob, blend);
                self.ssa_types.insert(res_id, res_ty);
                self.ptrs.insert(
                    res_id,
                    PtrVal::Local {
                        storage,
                        comp_offset,
                        dyn_comp_offset: d,
                        dyn_oob: oob,
                        dyn_stride,
                        dyn_max_offset,
                        pointee_ty,
                        ptr_bounds,
                    },
                );
            }
            PtrVal::UniformConstant {
                set,
                binding,
                arr_elem,
                dyn_binding,
                pointee_ty,
            } => {
                if let Some(PtrVal::UniformConstant {
                    arr_elem: prev_ae,
                    dyn_binding: prev_db,
                    ..
                }) = self.ptrs.get(&res_id).cloned()
                {
                    if prev_ae == arr_elem && update_opt_var(self, prev_db, dyn_binding, blend) {
                        self.ssa_types.insert(res_id, res_ty);
                        return;
                    }
                }
                let db = self.hdr_clone_opt_var_i32x4(dyn_binding, blend);
                self.ssa_types.insert(res_id, res_ty);
                self.ptrs.insert(
                    res_id,
                    PtrVal::UniformConstant {
                        set,
                        binding,
                        arr_elem,
                        dyn_binding: db,
                        pointee_ty,
                    },
                );
            }
            PtrVal::RayQuery {
                storage,
                elem_offset,
                dyn_elem_offset,
                total_elems,
                pointee_ty,
            } => {
                if let Some(PtrVal::RayQuery {
                    dyn_elem_offset: prev_d,
                    ..
                }) = self.ptrs.get(&res_id).cloned()
                {
                    if update_opt_var(self, prev_d, dyn_elem_offset, blend) {
                        self.ssa_types.insert(res_id, res_ty);
                        return;
                    }
                }
                let de = self.hdr_clone_opt_var_i32x4(dyn_elem_offset, blend);
                self.ssa_types.insert(res_id, res_ty);
                self.ptrs.insert(
                    res_id,
                    PtrVal::RayQuery {
                        storage,
                        elem_offset,
                        dyn_elem_offset: de,
                        total_elems,
                        pointee_ty,
                    },
                );
            }
            PtrVal::Builtin {
                builtin,
                is_output,
                comp,
                dyn_comp,
                arr_len,
                pointee_ty,
            } => {
                if let Some(PtrVal::Builtin {
                    dyn_comp: prev_dc, ..
                }) = self.ptrs.get(&res_id).cloned()
                {
                    if update_opt_var(self, prev_dc, dyn_comp, blend) {
                        self.ssa_types.insert(res_id, res_ty);
                        return;
                    }
                }
                let dc = self.hdr_clone_opt_var_i32x4(dyn_comp, blend);
                self.ssa_types.insert(res_id, res_ty);
                self.ptrs.insert(
                    res_id,
                    PtrVal::Builtin {
                        builtin,
                        is_output,
                        comp,
                        dyn_comp: dc,
                        arr_len,
                        pointee_ty,
                    },
                );
            }
            PtrVal::VsInput {
                scalar_slot,
                dyn_slot,
                pointee_ty,
            } => {
                if let Some(PtrVal::VsInput {
                    dyn_slot: prev_ds, ..
                }) = self.ptrs.get(&res_id).cloned()
                {
                    if update_opt_var(self, prev_ds, dyn_slot, blend) {
                        self.ssa_types.insert(res_id, res_ty);
                        return;
                    }
                }
                let ds = self.hdr_clone_opt_var_i32x4(dyn_slot, blend);
                self.ssa_types.insert(res_id, res_ty);
                self.ptrs.insert(
                    res_id,
                    PtrVal::VsInput {
                        scalar_slot,
                        dyn_slot: ds,
                        pointee_ty,
                    },
                );
            }
            PtrVal::VsOutput {
                scalar_slot,
                dyn_slot,
                pointee_ty,
            } => {
                if let Some(PtrVal::VsOutput {
                    dyn_slot: prev_ds, ..
                }) = self.ptrs.get(&res_id).cloned()
                {
                    if update_opt_var(self, prev_ds, dyn_slot, blend) {
                        self.ssa_types.insert(res_id, res_ty);
                        return;
                    }
                }
                let ds = self.hdr_clone_opt_var_i32x4(dyn_slot, blend);
                self.ssa_types.insert(res_id, res_ty);
                self.ptrs.insert(
                    res_id,
                    PtrVal::VsOutput {
                        scalar_slot,
                        dyn_slot: ds,
                        pointee_ty,
                    },
                );
            }
            PtrVal::GsOutput {
                scalar_slot,
                dyn_slot,
                pointee_ty,
            } => {
                if let Some(PtrVal::GsOutput {
                    dyn_slot: prev_ds, ..
                }) = self.ptrs.get(&res_id).cloned()
                {
                    if update_opt_var(self, prev_ds, dyn_slot, blend) {
                        self.ssa_types.insert(res_id, res_ty);
                        return;
                    }
                }
                let ds = self.hdr_clone_opt_var_i32x4(dyn_slot, blend);
                self.ssa_types.insert(res_id, res_ty);
                self.ptrs.insert(
                    res_id,
                    PtrVal::GsOutput {
                        scalar_slot,
                        dyn_slot: ds,
                        pointee_ty,
                    },
                );
            }
            PtrVal::FsInput {
                scalar_slot,
                dyn_slot,
                flat,
                no_perspective,
                centroid,
                pointee_ty,
            } => {
                if let Some(PtrVal::FsInput {
                    dyn_slot: prev_ds, ..
                }) = self.ptrs.get(&res_id).cloned()
                {
                    if update_opt_var(self, prev_ds, dyn_slot, blend) {
                        self.ssa_types.insert(res_id, res_ty);
                        return;
                    }
                }
                let ds = self.hdr_clone_opt_var_i32x4(dyn_slot, blend);
                self.ssa_types.insert(res_id, res_ty);
                self.ptrs.insert(
                    res_id,
                    PtrVal::FsInput {
                        scalar_slot,
                        dyn_slot: ds,
                        flat,
                        no_perspective,
                        centroid,
                        pointee_ty,
                    },
                );
            }
            PtrVal::FsOutput {
                location,
                comp_offset,
                dyn_loc,
                dyn_comp,
                pointee_ty,
            } => {
                if let Some(PtrVal::FsOutput {
                    dyn_loc: prev_dl,
                    dyn_comp: prev_dc,
                    ..
                }) = self.ptrs.get(&res_id).cloned()
                {
                    if update_opt_var(self, prev_dl, dyn_loc, blend)
                        && update_opt_var(self, prev_dc, dyn_comp, blend)
                    {
                        self.ssa_types.insert(res_id, res_ty);
                        return;
                    }
                }
                let dl = self.hdr_clone_opt_var_i32x4(dyn_loc, blend);
                let dc = self.hdr_clone_opt_var_i32x4(dyn_comp, blend);
                self.ssa_types.insert(res_id, res_ty);
                self.ptrs.insert(
                    res_id,
                    PtrVal::FsOutput {
                        location,
                        comp_offset,
                        dyn_loc: dl,
                        dyn_comp: dc,
                        pointee_ty,
                    },
                );
            }
            PtrVal::GsInputBlock {
                vert_ptr,
                struct_ty,
                base_slot,
            } => {
                if let Some(PtrVal::GsInputBlock {
                    vert_ptr: prev_vp, ..
                }) = self.ptrs.get(&res_id).cloned()
                {
                    let vp_v = self.fb.use_var(vert_ptr);
                    self.def_hdr_scalar_ptr(prev_vp, vp_v, blend);
                    self.ssa_types.insert(res_id, res_ty);
                    return;
                }
                let vp = self.hdr_clone_scalar_ptr(vert_ptr, blend);
                self.ssa_types.insert(res_id, res_ty);
                self.ptrs.insert(
                    res_id,
                    PtrVal::GsInputBlock {
                        vert_ptr: vp,
                        struct_ty,
                        base_slot,
                    },
                );
            }
            PtrVal::GsInputBuiltin {
                vert_ptr,
                builtin,
                comp,
                dyn_comp,
                pointee_ty,
            } => {
                if let Some(PtrVal::GsInputBuiltin {
                    vert_ptr: prev_vp,
                    dyn_comp: prev_dc,
                    ..
                }) = self.ptrs.get(&res_id).cloned()
                {
                    if update_opt_var(self, prev_dc, dyn_comp, blend) {
                        let vp_v = self.fb.use_var(vert_ptr);
                        self.def_hdr_scalar_ptr(prev_vp, vp_v, blend);
                        self.ssa_types.insert(res_id, res_ty);
                        return;
                    }
                }
                let vp = self.hdr_clone_scalar_ptr(vert_ptr, blend);
                let dc = self.hdr_clone_opt_var_i32x4(dyn_comp, blend);
                self.ssa_types.insert(res_id, res_ty);
                self.ptrs.insert(
                    res_id,
                    PtrVal::GsInputBuiltin {
                        vert_ptr: vp,
                        builtin,
                        comp,
                        dyn_comp: dc,
                        pointee_ty,
                    },
                );
            }
            PtrVal::GsInputVarying {
                vert_ptr,
                scalar_slot,
                dyn_slot,
                pointee_ty,
            } => {
                if let Some(PtrVal::GsInputVarying {
                    vert_ptr: prev_vp,
                    dyn_slot: prev_ds,
                    ..
                }) = self.ptrs.get(&res_id).cloned()
                {
                    if update_opt_var(self, prev_ds, dyn_slot, blend) {
                        let vp_v = self.fb.use_var(vert_ptr);
                        self.def_hdr_scalar_ptr(prev_vp, vp_v, blend);
                        self.ssa_types.insert(res_id, res_ty);
                        return;
                    }
                }
                let vp = self.hdr_clone_scalar_ptr(vert_ptr, blend);
                let ds = self.hdr_clone_opt_var_i32x4(dyn_slot, blend);
                self.ssa_types.insert(res_id, res_ty);
                self.ptrs.insert(
                    res_id,
                    PtrVal::GsInputVarying {
                        vert_ptr: vp,
                        scalar_slot,
                        dyn_slot: ds,
                        pointee_ty,
                    },
                );
            }
            other => {
                self.ssa_types.insert(res_id, res_ty);
                self.ptrs.insert(res_id, other);
            }
        }
    }

    /// Define (or update in-place when re-emitted on a back-edge) a `PtrVal::RawAddr` entry in
    /// `self.ptrs`, reusing existing Cranelift `Variable`s and lane-blending by `exec_mask_var`
    /// during `in_loop_hdr_emit` so exited lanes preserve their last-active pointers & bounds.
    pub(super) fn define_raw_addr_ptr(
        &mut self,
        res_id: u32,
        res_ty: u32,
        addrs_vals: [Value; 4],
        bounds_vals: Option<([Value; 4], [Value; 4])>,
        pointee_ty: u32,
        is_image: bool,
        is_readonly: bool,
    ) {
        let blend = self.is_escaping_loop_def(res_id);
        if let Some(PtrVal::RawAddr {
            addrs: prev_a,
            bounds: prev_b,
            is_image: prev_img,
            is_readonly: prev_ro,
            ..
        }) = self.ptrs.get(&res_id).cloned()
        {
            self.def_hdr_quad_i64(prev_a, addrs_vals, blend);
            if let (Some((pb, pe)), Some((bv, ev))) = (prev_b, bounds_vals) {
                self.def_hdr_quad_i64(pb, bv, blend);
                self.def_hdr_quad_i64(pe, ev, blend);
            }
            if let Some(PtrVal::RawAddr {
                is_image: img_slot,
                is_readonly: ro_slot,
                ..
            }) = self.ptrs.get_mut(&res_id)
            {
                *img_slot = prev_img || is_image;
                *ro_slot = prev_ro || is_readonly;
            }
            self.ssa_types.insert(res_id, res_ty);
            return;
        }
        let addrs = [
            self.declare_tracked_var_opt_hdr(types::I64, blend),
            self.declare_tracked_var_opt_hdr(types::I64, blend),
            self.declare_tracked_var_opt_hdr(types::I64, blend),
            self.declare_tracked_var_opt_hdr(types::I64, blend),
        ];
        self.def_hdr_quad_i64(addrs, addrs_vals, blend);
        let bounds = bounds_vals.map(|(bv, ev)| {
            let nb = [
                self.declare_tracked_var_opt_hdr(types::I64, blend),
                self.declare_tracked_var_opt_hdr(types::I64, blend),
                self.declare_tracked_var_opt_hdr(types::I64, blend),
                self.declare_tracked_var_opt_hdr(types::I64, blend),
            ];
            let ne = [
                self.declare_tracked_var_opt_hdr(types::I64, blend),
                self.declare_tracked_var_opt_hdr(types::I64, blend),
                self.declare_tracked_var_opt_hdr(types::I64, blend),
                self.declare_tracked_var_opt_hdr(types::I64, blend),
            ];
            self.def_hdr_quad_i64(nb, bv, blend);
            self.def_hdr_quad_i64(ne, ev, blend);
            (nb, ne)
        });
        self.ptrs.insert(
            res_id,
            PtrVal::RawAddr {
                addrs,
                bounds,
                pointee_ty,
                matrix_stride: 0,
                row_major: false,
                is_image,
                is_readonly,
            },
        );
        self.ssa_types.insert(res_id, res_ty);
    }

    pub(super) fn eval_val(&mut self, id: u32) -> Result<SimdVal, CompileError> {
        // Non-BDA logical pointers must never be materialized as raw host virtual addresses
        // through generic value operations (`OpIAdd`, `OpBitcast`, `OpExpectKHR`, `OpStore`,
        // `OpCompositeConstruct`, etc.); explicit pointer operations go through `resolve_ptr`.
        if let Some(sc) = self.ptr_storage_class(id) {
            if sc != StorageClass::PhysicalStorageBuffer {
                return Err(CompileError::Unsupported(format!(
                    "cannot materialize non-PhysicalStorageBuffer pointer %{id} ({sc:?}) as raw value"
                )));
            }
        }
        if let Some(vars) = self.phi_vars.get(&id).cloned() {
            if vars.len() == 1 {
                return Ok(SimdVal::Scalar(self.fb.use_var(vars[0])));
            }
            return Ok(SimdVal::Vector(
                vars.into_iter().map(|v| self.fb.use_var(v)).collect(),
            ));
        }
        match self.ssa_vars.get(&id).cloned() {
            Some(SsaBinding::DirectScalar {
                def_blk,
                arm,
                epoch,
                val,
            }) => {
                self.verify_direct_dom(def_blk, arm, epoch, id)?;
                return Ok(SimdVal::Scalar(val));
            }
            Some(SsaBinding::DirectVec {
                def_blk,
                arm,
                epoch,
                vals,
            }) => {
                self.verify_direct_dom(def_blk, arm, epoch, id)?;
                return Ok(SimdVal::Vector(vals));
            }
            Some(SsaBinding::VarScalar(v)) => {
                self.record_var_use(v);
                return Ok(SimdVal::Scalar(self.fb.use_var(v)));
            }
            Some(SsaBinding::VarVec(vars)) => {
                if self.has_barrier_coroutine {
                    for &v in &vars {
                        self.record_var_use(v);
                    }
                }
                return Ok(SimdVal::Vector(
                    vars.into_iter().map(|v| self.fb.use_var(v)).collect(),
                ));
            }
            None => {}
        }
        if let Some(c) = self.spv.consts.get(&id).cloned() {
            return self.eval_const(&c);
        }
        if self.ptrs.contains_key(&id) || self.spv.global_vars.contains_key(&id) {
            if self.ptr_storage_class(id) == Some(StorageClass::PhysicalStorageBuffer) {
                if let Ok(ptr) = self.resolve_ptr(id) {
                    if let Ok(addrs) = self.emit_ptr_to_raw_addrs(&ptr) {
                        return Ok(SimdVal::Vector(addrs.to_vec()));
                    }
                }
            }
        }
        Err(CompileError::Unsupported(format!(
            "unresolved SPIR-V value id %{id}"
        )))
    }

    pub(super) fn value_type_id(&self, id: u32) -> Option<u32> {
        if let Some(&ty) = self.ssa_types.get(&id) {
            return Some(ty);
        }
        if let Some(c) = self.spv.consts.get(&id) {
            return c.ty_id(None);
        }
        if let Some(gv) = self.spv.global_vars.get(&id) {
            return Some(gv.ptr_ty);
        }
        None
    }

    /// Returns `true` if `ty_id` is (or transitively contains) a non-BDA first-class pointer
    /// type (`StorageBuffer`/`Workgroup`/`Uniform`), requiring companion `(base, end)` bounds
    /// tracking in `local_ptr_bounds`.
    pub(super) fn type_contains_non_bda_ptr(&self, ty_id: u32) -> bool {
        fn go(spv: &SpirvModule, ty_id: u32, depth: usize, memo: &mut HashMap<u32, bool>) -> bool {
            if depth > 64 {
                return false;
            }
            if let Some(&cached) = memo.get(&ty_id) {
                return cached;
            }
            // Insert `false` eagerly to break any malformed cyclic type graphs.
            memo.insert(ty_id, false);
            let res = match spv.types.get(&ty_id) {
                Some(SpirvType::Pointer { storage_class, .. }) => {
                    *storage_class != StorageClass::PhysicalStorageBuffer
                        && is_first_class_ptr_sc(*storage_class)
                }
                Some(
                    SpirvType::Array { elem_ty, .. } | SpirvType::RuntimeArray { elem_ty, .. },
                ) => go(spv, *elem_ty, depth + 1, memo),
                Some(SpirvType::Struct { member_tys, .. }) => {
                    member_tys.iter().any(|&m| go(spv, m, depth + 1, memo))
                }
                _ => false,
            };
            memo.insert(ty_id, res);
            res
        }
        go(self.spv, ty_id, 0, &mut HashMap::new())
    }

    /// Resolve the SPIR-V `StorageClass` of any pointer ID (SSA, constant, global, or Function local).
    pub(super) fn ptr_storage_class(&self, id: u32) -> Option<StorageClass> {
        if let Some(ty_id) = self.value_type_id(id) {
            if let Some(SpirvType::Pointer { storage_class, .. }) = self.spv.types.get(&ty_id) {
                return Some(*storage_class);
            }
        }
        if self.local_var_tys.contains_key(&id)
            || self.local_vars.contains_key(&id)
            || self.ray_query_vars.contains_key(&id)
        {
            return Some(StorageClass::Function);
        }
        None
    }

    /// Enforce exact SPIR-V `StorageClass` equality between an expected pointer type and a pointer
    /// operand, preventing storage-class re-tagging (`Workgroup`/`Image`/`StorageBuffer` -> BDA).
    pub(super) fn verify_ptr_storage_class(
        &self,
        expected_ptr_ty: u32,
        operand_id: u32,
        op_name: &str,
    ) -> Result<(), CompileError> {
        let Some(SpirvType::Pointer {
            storage_class: expected_sc,
            ..
        }) = self.spv.types.get(&expected_ptr_ty)
        else {
            return Err(CompileError::Unsupported(format!(
                "{op_name} expected pointer type %{expected_ptr_ty}, got non-pointer"
            )));
        };
        let actual_sc = self.ptr_storage_class(operand_id);
        if actual_sc != Some(*expected_sc) {
            return Err(CompileError::Unsupported(format!(
                "{op_name} pointer storage class mismatch: expected {expected_sc:?}, got {actual_sc:?} for %{operand_id}"
            )));
        }
        Ok(())
    }

    pub(super) fn emit_ptr_to_raw_addrs(
        &mut self,
        ptr: &PtrVal,
    ) -> Result<[Value; 4], CompileError> {
        self.emit_ptr_to_raw_addrs_and_bounds(ptr).map(|(a, _)| a)
    }

    pub(super) fn emit_ptr_to_raw_addrs_and_bounds(
        &mut self,
        ptr: &PtrVal,
    ) -> Result<([Value; 4], Option<([Value; 4], [Value; 4])>), CompileError> {
        match ptr {
            PtrVal::RawAddr { addrs, bounds, .. } => {
                let a = [
                    self.fb.use_var(addrs[0]),
                    self.fb.use_var(addrs[1]),
                    self.fb.use_var(addrs[2]),
                    self.fb.use_var(addrs[3]),
                ];
                let b = bounds.map(|(bv, ev)| {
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
                Ok((a, b))
            }
            PtrVal::Buffer {
                is_desc_array: true,
                ..
            } => Err(CompileError::Unsupported(
                "an array of descriptors has no address".into(),
            )),
            PtrVal::Buffer {
                set,
                binding,
                arr_elem,
                dyn_binding,
                const_offset,
                byte_offset,
                ..
            } => {
                let zero64 = self.fb.ins().iconst(types::I64, 0);
                let off_v = self.eval_ptr_byte_offset(*const_offset, *byte_offset);
                let mut out = [zero64; 4];
                let mut bases = [zero64; 4];
                let mut ends = [zero64; 4];
                if let Some(dv) = *dyn_binding {
                    let b_v = self.fb.use_var(dv);
                    for lane in 0..4u8 {
                        let b_lane = self.fb.ins().extractlane(b_v, lane);
                        let (base_ptr, size_u64) =
                            self.load_buffer_base_and_size_for_binding_idx(*set, *binding, b_lane);
                        let not_null = self.fb.ins().icmp_imm_u(IntCC::NotEqual, base_ptr, 0);
                        let off32 = self.fb.ins().extractlane(off_v, lane);
                        let not_sentinel = self.fb.ins().icmp_imm_u(IntCC::NotEqual, off32, -1);
                        let off64 = self.fb.ins().uextend(types::I64, off32);
                        let in_b =
                            self.fb
                                .ins()
                                .icmp(IntCC::UnsignedLessThanOrEqual, off64, size_u64);
                        let addr = self.fb.ins().iadd(base_ptr, off64);
                        let end_ptr = self.fb.ins().iadd(base_ptr, size_u64);
                        let valid0 = self.fb.ins().band(not_null, in_b);
                        let valid = self.fb.ins().band(valid0, not_sentinel);
                        out[lane as usize] = self.fb.ins().select(valid, addr, zero64);
                        bases[lane as usize] = self.fb.ins().select(valid, base_ptr, zero64);
                        ends[lane as usize] = self.fb.ins().select(valid, end_ptr, zero64);
                    }
                } else {
                    let (base_ptr, size_u64) =
                        self.load_buffer_base_and_size_elem(*set, *binding, *arr_elem, None);
                    let not_null = self.fb.ins().icmp_imm_u(IntCC::NotEqual, base_ptr, 0);
                    let end_ptr = self.fb.ins().iadd(base_ptr, size_u64);
                    for lane in 0..4u8 {
                        let off32 = self.fb.ins().extractlane(off_v, lane);
                        let not_sentinel = self.fb.ins().icmp_imm_u(IntCC::NotEqual, off32, -1);
                        let off64 = self.fb.ins().uextend(types::I64, off32);
                        let in_b =
                            self.fb
                                .ins()
                                .icmp(IntCC::UnsignedLessThanOrEqual, off64, size_u64);
                        let valid0 = self.fb.ins().band(not_null, in_b);
                        let valid = self.fb.ins().band(valid0, not_sentinel);
                        let addr = self.fb.ins().iadd(base_ptr, off64);
                        out[lane as usize] = self.fb.ins().select(valid, addr, zero64);
                        bases[lane as usize] = self.fb.ins().select(valid, base_ptr, zero64);
                        ends[lane as usize] = self.fb.ins().select(valid, end_ptr, zero64);
                    }
                }
                Ok((out, Some((bases, ends))))
            }
            PtrVal::Workgroup {
                const_offset,
                byte_offset,
                ..
            } => {
                if self.stage != CompileStage::Compute {
                    return Err(CompileError::Unsupported(
                        "Workgroup storage class is only valid in Compute shaders".into(),
                    ));
                }
                let not_null = self
                    .fb
                    .ins()
                    .icmp_imm_u(IntCC::NotEqual, self.workgroup_mem_ptr, 0);
                let zero64 = self.fb.ins().iconst(types::I64, 0);
                let end_ptr = self
                    .fb
                    .ins()
                    .iadd(self.workgroup_mem_ptr, self.workgroup_mem_size_u64);
                let off_v = self.eval_ptr_byte_offset(*const_offset, *byte_offset);
                let mut out = [zero64; 4];
                let mut bases = [zero64; 4];
                let mut ends = [zero64; 4];
                for lane in 0..4u8 {
                    let off32 = self.fb.ins().extractlane(off_v, lane);
                    let not_sentinel = self.fb.ins().icmp_imm_u(IntCC::NotEqual, off32, -1);
                    let off64 = self.fb.ins().uextend(types::I64, off32);
                    let in_b = self.fb.ins().icmp(
                        IntCC::UnsignedLessThanOrEqual,
                        off64,
                        self.workgroup_mem_size_u64,
                    );
                    let valid0 = self.fb.ins().band(not_null, in_b);
                    let valid = self.fb.ins().band(valid0, not_sentinel);
                    let addr = self.fb.ins().iadd(self.workgroup_mem_ptr, off64);
                    out[lane as usize] = self.fb.ins().select(valid, addr, zero64);
                    bases[lane as usize] =
                        self.fb.ins().select(valid, self.workgroup_mem_ptr, zero64);
                    ends[lane as usize] = self.fb.ins().select(valid, end_ptr, zero64);
                }
                Ok((out, Some((bases, ends))))
            }
            PtrVal::PushConstant {
                const_offset,
                byte_offset,
                ..
            } => {
                let not_null = self
                    .fb
                    .ins()
                    .icmp_imm_u(IntCC::NotEqual, self.push_const_ptr, 0);
                let zero64 = self.fb.ins().iconst(types::I64, 0);
                let sz64 = self.fb.ins().uextend(types::I64, self.push_const_size);
                let end_ptr = self.fb.ins().iadd(self.push_const_ptr, sz64);
                let off_v = self.eval_ptr_byte_offset(*const_offset, *byte_offset);
                let mut out = [zero64; 4];
                let mut bases = [zero64; 4];
                let mut ends = [zero64; 4];
                for lane in 0..4u8 {
                    let off32 = self.fb.ins().extractlane(off_v, lane);
                    let not_sentinel = self.fb.ins().icmp_imm_u(IntCC::NotEqual, off32, -1);
                    let off64 = self.fb.ins().uextend(types::I64, off32);
                    let in_b = self
                        .fb
                        .ins()
                        .icmp(IntCC::UnsignedLessThanOrEqual, off64, sz64);
                    let valid0 = self.fb.ins().band(not_null, in_b);
                    let valid = self.fb.ins().band(valid0, not_sentinel);
                    let addr = self.fb.ins().iadd(self.push_const_ptr, off64);
                    out[lane as usize] = self.fb.ins().select(valid, addr, zero64);
                    bases[lane as usize] = self.fb.ins().select(valid, self.push_const_ptr, zero64);
                    ends[lane as usize] = self.fb.ins().select(valid, end_ptr, zero64);
                }
                Ok((out, Some((bases, ends))))
            }
            _ => Err(CompileError::Unsupported(
                "cannot convert pointer storage class to raw device address".into(),
            )),
        }
    }

    pub(super) fn eval_const(&mut self, c: &SpirvConst) -> Result<SimdVal, CompileError> {
        match c {
            SpirvConst::Bool(b) => Ok(SimdVal::Scalar(self.splat_i32(if *b { -1 } else { 0 }))),
            SpirvConst::Scalar { ty_id, bits } => match self.spv.types.get(ty_id) {
                Some(SpirvType::Float { width: 16 }) => {
                    let f = f16_to_f32_bits(*bits as u16);
                    Ok(SimdVal::Scalar(self.splat_f32(f)))
                }
                Some(SpirvType::Float { width: 64 }) => {
                    let f = f64::from_bits(*bits) as f32;
                    Ok(SimdVal::Scalar(self.splat_f32(f)))
                }
                Some(SpirvType::Float { .. }) => {
                    let f = f32::from_bits(*bits as u32);
                    Ok(SimdVal::Scalar(self.splat_f32(f)))
                }
                Some(SpirvType::Int { width: 64, .. }) => {
                    Ok(SimdVal::Vector(self.splat_i64_lanes(*bits as i64).to_vec()))
                }
                Some(SpirvType::Int {
                    width: 8,
                    signed: true,
                }) => Ok(SimdVal::Scalar(self.splat_i32((*bits as i8) as i32))),
                Some(SpirvType::Int {
                    width: 8,
                    signed: false,
                }) => Ok(SimdVal::Scalar(self.splat_i32((*bits as u8) as i32))),
                Some(SpirvType::Int {
                    width: 16,
                    signed: true,
                }) => Ok(SimdVal::Scalar(self.splat_i32((*bits as i16) as i32))),
                Some(SpirvType::Int {
                    width: 16,
                    signed: false,
                }) => Ok(SimdVal::Scalar(self.splat_i32((*bits as u16) as i32))),
                _ => Ok(SimdVal::Scalar(self.splat_i32(*bits as i32))),
            },
            SpirvConst::Composite {
                ty_id,
                constituents,
            } => {
                let declared_len = match self.spv.types.get(ty_id) {
                    Some(SpirvType::Vector { count, .. }) => Some(*count as usize),
                    Some(SpirvType::Matrix { col_count, .. }) => Some(*col_count as usize),
                    Some(SpirvType::Array { len_const_id, .. }) => {
                        self.const_u32(*len_const_id).map(|n| n as usize)
                    }
                    Some(SpirvType::Struct { member_tys, .. }) => Some(member_tys.len()),
                    _ => None,
                };
                let limit = declared_len.map_or(constituents.len(), |n| constituents.len().min(n));
                let mut out = Vec::with_capacity(limit);
                for (i, &cid) in constituents[..limit].iter().enumerate() {
                    if cid == 0 {
                        // Null/undef constituent (e.g. from OpSpecConstantOp CompositeInsert
                        // into OpConstantNull / OpUndef). Resolve slot type on demand.
                        let slot_ty = match self.spv.types.get(ty_id) {
                            Some(SpirvType::Vector { elem_ty, .. })
                            | Some(SpirvType::Array { elem_ty, .. }) => Some(*elem_ty),
                            Some(SpirvType::Matrix { col_ty, .. }) => Some(*col_ty),
                            Some(SpirvType::Struct { member_tys, .. }) => {
                                member_tys.get(i).copied()
                            }
                            _ => None,
                        };
                        if let Some(slot_ty) = slot_ty {
                            for vty in self.type_component_types(slot_ty) {
                                out.push(self.zero_vec(vty));
                            }
                        } else {
                            out.push(self.zero_vec(types::I32X4));
                        }
                    } else {
                        let v = self.eval_val(cid)?;
                        out.extend(v.as_components());
                    }
                }
                Ok(SimdVal::Vector(out))
            }
            SpirvConst::Null { ty_id } | SpirvConst::Undef { ty_id } => {
                let comp_tys = self.type_component_types(*ty_id);
                if comp_tys.len() <= 1 {
                    let vty = comp_tys.first().copied().unwrap_or(types::I32X4);
                    Ok(SimdVal::Scalar(self.zero_vec(vty)))
                } else {
                    let vals = comp_tys.into_iter().map(|t| self.zero_vec(t)).collect();
                    Ok(SimdVal::Vector(vals))
                }
            }
        }
    }

    /// Returns whether `builtin` with direction `is_output` (`StorageClass::Output` vs `Input`)
    /// is valid in `stage`. Enforces strict stage isolation so a shader cannot access another
    /// stage's context fields.
    pub(super) fn builtin_allowed_for_stage(
        stage: CompileStage,
        builtin: BuiltIn,
        is_output: bool,
    ) -> bool {
        if !is_output
            && matches!(
                builtin,
                BuiltIn::SubgroupSize
                    | BuiltIn::SubgroupMaxSize
                    | BuiltIn::SubgroupLocalInvocationId
                    | BuiltIn::SubgroupEqMask
                    | BuiltIn::SubgroupGeMask
                    | BuiltIn::SubgroupGtMask
                    | BuiltIn::SubgroupLeMask
                    | BuiltIn::SubgroupLtMask
                    | BuiltIn::DeviceIndex
            )
        {
            return true;
        }
        match (stage, is_output) {
            (CompileStage::Compute, false) => matches!(
                builtin,
                BuiltIn::NumWorkgroups
                    | BuiltIn::WorkgroupSize
                    | BuiltIn::WorkgroupId
                    | BuiltIn::LocalInvocationId
                    | BuiltIn::GlobalInvocationId
                    | BuiltIn::LocalInvocationIndex
                    | BuiltIn::SubgroupId
                    | BuiltIn::NumSubgroups
                    | BuiltIn::NumEnqueuedSubgroups
            ),
            (CompileStage::Compute, true) => false,
            (CompileStage::Vertex, false) => matches!(
                builtin,
                BuiltIn::VertexIndex
                    | BuiltIn::VertexId
                    | BuiltIn::InstanceIndex
                    | BuiltIn::InstanceId
                    | BuiltIn::BaseVertex
                    | BuiltIn::BaseInstance
                    | BuiltIn::DrawIndex
                    | BuiltIn::ViewIndex
            ),
            (CompileStage::Vertex, true) => matches!(
                builtin,
                BuiltIn::Position
                    | BuiltIn::PointSize
                    | BuiltIn::ClipDistance
                    | BuiltIn::CullDistance
                    | BuiltIn::Layer
                    | BuiltIn::ViewportIndex
            ),
            (CompileStage::Geometry, false) => matches!(
                builtin,
                // Per-vertex GS inputs (`Position`/`PointSize`/`ClipDistance`/`CullDistance`)
                // are always arrays (`gl_in[]`) and route through `GsInputArray`/`GsInputBuiltin`,
                // never `PtrVal::Builtin`.
                BuiltIn::PrimitiveId | BuiltIn::InvocationId | BuiltIn::ViewIndex
            ),
            (CompileStage::Geometry, true) => matches!(
                builtin,
                BuiltIn::Position
                    | BuiltIn::PointSize
                    | BuiltIn::ClipDistance
                    | BuiltIn::CullDistance
                    | BuiltIn::PrimitiveId
                    | BuiltIn::Layer
                    | BuiltIn::ViewportIndex
            ),
            (CompileStage::Fragment, false) => matches!(
                builtin,
                BuiltIn::FragCoord
                    | BuiltIn::PointCoord
                    | BuiltIn::FrontFacing
                    | BuiltIn::PrimitiveId
                    | BuiltIn::Layer
                    | BuiltIn::ViewportIndex
                    | BuiltIn::SampleId
                    | BuiltIn::SamplePosition
                    | BuiltIn::SampleMask
                    | BuiltIn::HelperInvocation
                    | BuiltIn::ClipDistance
                    | BuiltIn::CullDistance
                    | BuiltIn::ViewIndex
                    | BuiltIn::BaryCoordKHR
                    | BuiltIn::BaryCoordNoPerspKHR
                    | BuiltIn::FragSizeEXT
                    | BuiltIn::FragInvocationCountEXT
                    | BuiltIn::ShadingRateKHR
            ),
            (CompileStage::Fragment, true) => matches!(
                builtin,
                BuiltIn::FragDepth | BuiltIn::FragStencilRefEXT | BuiltIn::SampleMask
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_query_reservations_share_one_budget() {
        let mut used = 0;
        let capacity = 1024 * 1024 / crate::rt::RAY_QUERY_QUAD_BYTES;
        let (_, first) = reserve_ray_query_storage(&mut used, 1).unwrap();
        assert_eq!(
            reserve_ray_query_storage(&mut used, capacity - 1)
                .unwrap()
                .0,
            first
        );
        let full = used;
        assert!(reserve_ray_query_storage(&mut used, 1).is_err());
        assert_eq!(used, full);
    }
}
