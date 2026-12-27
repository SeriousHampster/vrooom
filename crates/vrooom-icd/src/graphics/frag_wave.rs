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

//! Inline 1× and 4× MSAA fragment wave execution (Early-Z, FS, Depth/Stencil, Color ROP).

use super::*;

/// Expand a per-pixel live bitmask (`64` Z-order pixels = `16` 2×2 quads) into a 2×2 quad
/// execution mask where every quad containing at least one live pixel keeps all 4 lanes active
/// (preserving exact `dFdx`/`dFdy` screen-space derivatives across quad neighbors).
#[inline(always)]
pub(super) fn expand_to_quad_exec(live: u64) -> u64 {
    let any0 = live | (live >> 1);
    let any = (any0 | (any0 >> 2)) & 0x1111_1111_1111_1111u64;
    any * 0xFu64
}

/// Convert fragment output alpha `[0, 1]` to a monotonic `n_samples`-bit MSAA coverage mask (Vulkan §27.9).
#[inline(always)]
pub(super) fn alpha_to_coverage_mask(alpha: f32, n_samples: usize) -> u8 {
    let s = n_samples.clamp(1, 4) as u32;
    let full = ((1u32 << s) - 1) as u8;
    if !(alpha > 0.0) {
        0
    } else if alpha >= 1.0 {
        full
    } else {
        let n = (alpha * (s as f32) + 0.5) as u32;
        ((1u32 << n.min(s)) - 1) as u8
    }
}

#[inline(always)]
unsafe fn clear_unwritten_fs_colors(
    fs: &CompiledFragmentShader,
    state: &GraphicsDrawState,
    color_count: usize,
    out_color_ptr: *mut f32,
) {
    let mut active_mask = if color_count > 0 {
        ((1u16 << color_count) - 1) as u8
    } else {
        0
    };
    if state.alpha_to_coverage_enable {
        active_mask |= 1;
    }
    let n_rt = color_count.max(if state.alpha_to_coverage_enable { 1 } else { 0 });
    if n_rt > 0 && (fs.full_color_output_mask & active_mask) != active_mask {
        for rt in 0..n_rt {
            if (fs.full_color_output_mask & (1u8 << (rt as u8))) == 0 {
                core::ptr::write_bytes(out_color_ptr.add(rt * 256), 0, 256);
            }
        }
    }
    if color_count > 0 && blend_uses_src1(&state.color_blends[0]) && !fs.full_dual_src_output {
        core::ptr::write_bytes(out_color_ptr.add(MAX_COLOR_ATTACHMENTS * 256), 0, 256);
    }
}

#[inline(always)]
unsafe fn fill_tile_depth_from_plane(
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    sample_pos_x: f32,
    sample_pos_y: f32,
    mask: u64,
    out_depth_ptr: *mut f32,
) {
    let (z_org, dz_dx, dz_dy) = tri.tile_z_plane(tile_px_x, tile_px_y);
    let mut m = mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let (qx, qy) = Z_ORDER_QUAD_OFFSETS[(quad_base as usize) + (lane >> 2)];
        let cx = ((qx as i32) + ((lane & 1) as i32)) as f32 + sample_pos_x;
        let cy = ((qy as i32) + (((lane >> 1) & 1) as i32)) as f32 + sample_pos_y;
        *out_depth_ptr.add(lane) =
            TriangleSetup::eval_tile_depth_unclamped(z_org, dz_dx, dz_dy, cx, cy)
                .clamp(tri.z_clamp_min, tri.z_clamp_max);
    }
}

#[inline(always)]
unsafe fn clamp_frag_depth_lanes(tri: &TriangleSetup, mask: u64, out_depth_ptr: *mut f32) {
    let mut m = mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let p = out_depth_ptr.add(lane);
        *p = (*p).clamp(tri.z_clamp_min, tri.z_clamp_max);
    }
}

#[inline(always)]
fn is_noop_alpha_over_rt(
    state: &GraphicsDrawState,
    pipe: &GraphicsPipelineState,
    rt: usize,
    surviving_mask: u64,
    rt_soa: &[f32; 256],
) -> bool {
    let blend = &state.color_blends[rt];
    blend.enable
        && !pipe.logic_op_enable
        && !state.alpha_to_one_enable
        && blend.dst_color == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
        && matches!(
            blend.src_color,
            sys::VK_BLEND_FACTOR_SRC_ALPHA | sys::VK_BLEND_FACTOR_ONE
        )
        && is_noop_alpha_over_wave(
            state.color_targets[rt].format,
            blend,
            pipe.logic_op_enable,
            surviving_mask,
            rt_soa,
            state.alpha_to_one_enable,
        )
}

#[inline(always)]
unsafe fn add_msaa4_occlusion_samples(
    counter: *const AtomicU64,
    mask: u64,
    base_lane: usize,
    sample_cov: &[u8; 64],
    valid_sample_mask: u8,
) {
    let mut passed_samples = 0u64;
    let mut m = mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let tlane = base_lane + lane;
        if tlane < 64 {
            passed_samples += (sample_cov[tlane] & valid_sample_mask).count_ones() as u64;
        }
    }
    if passed_samples != 0 {
        (*counter).fetch_add(passed_samples, Ordering::Relaxed);
    }
}

/// Shared invariant per-wave execution parameters passed to `#[inline(always)]`
/// DS and Color ROP helpers so LLVM SROA eliminates all struct overhead while
/// avoiding 20-argument call-site repetition across 1× and 4× MSAA paths.
struct FragWaveEnv<'a> {
    st_idx: usize,
    sub_idx: usize,
    tile_idx: usize,
    cached_color_mask: u8,
    use_depth_cache: bool,
    depth_interior: bool,
    state: &'a GraphicsDrawState,
    pipe: &'a GraphicsPipelineState,
    tri: &'a TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    hiz_reject: bool,
    stencil_face: &'a StencilFaceState,
    color_count: usize,
    fs_color_mask: u8,
    out_color_ptr: *mut f32,
    stats_on: bool,
}

#[inline(always)]
fn select_fs_entry_fn(
    fs: &CompiledFragmentShader,
    state: &GraphicsDrawState,
    tri: &TriangleSetup,
    quad_base: u32,
    w_exec_eff: u64,
    allow_fast_affine: bool,
    allow_fast_persp: bool,
) -> vrooom_jit::FragmentWaveFn {
    if state.wave_width == 64 && quad_base == 0 {
        if allow_fast_affine {
            if let Some(fast_fn) = fs.fast_affine_nodepth_fn.filter(|_| {
                w_exec_eff == u64::MAX
                    && tri.q1 == tri.q0
                    && tri.q2 == tri.q0
                    && tri.q0.abs() >= 1e-20
            }) {
                return fast_fn;
            }
        }
        if allow_fast_persp {
            if let Some(fast_persp_fn) = fs.fast_persp_nodepth_fn {
                return fast_persp_fn;
            }
        }
    }
    fs.entry_fn
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn build_fs_wave_ctx(
    state: &GraphicsDrawState,
    pipe: &GraphicsPipelineState,
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    exec_mask: u64,
    live_mask: u64,
    out_color_ptr: *mut f32,
    out_depth_ptr: *mut f32,
    flags: u32,
    sample_id: u32,
    sample_pos_x: f32,
    sample_pos_y: f32,
    sample_locs_xy: [f32; 8],
    sample_mask_in: *const u32,
    sample_mask_out: *mut u32,
    out_stencil_ref: *mut u32,
    centroid_dx: *const f32,
    centroid_dy: *const f32,
) -> FragmentWaveContext {
    FragmentWaveContext {
        wave_width: state.wave_width,
        quad_base,
        tile_px_x,
        tile_px_y,
        exec_mask,
        live_mask,
        tri: tri as *const _,
        z_lut: Z_QUAD_F32_LUT.0.as_ptr(),
        out_color: out_color_ptr,
        out_depth: out_depth_ptr,
        descriptors: &state.descriptors as *const DescriptorTable,
        push_constants: state.push_constants.as_ptr(),
        push_constants_size: state.push_constants_size,
        flags,
        sample_id,
        sample_pos_x,
        sample_pos_y,
        sample_locs_xy,
        sample_mask_in,
        sample_mask_out,
        out_stencil_ref,
        centroid_dx,
        centroid_dy,
        view_index: if pipe.frag_view_index_from_device_index {
            0
        } else {
            state.view_index
        },
    }
}

impl GraphicsArena {
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn run_ds_wave_1x(
        &self,
        env: &FragWaveEnv<'_>,
        cache: &mut SuperTileCache,
        ds_fn: DsWaveFn,
        mask: u64,
        out_depth_slice: &[f32; 64],
        out_sref_opt: Option<&[u32; 64]>,
        early_z_passed: bool,
        overwrite_all: bool,
        record_hist: bool,
    ) -> DepthTileSummary {
        let state = env.state;
        let depth_att = state.depth_target;
        if env.use_depth_cache {
            #[cfg(feature = "workload-hist")]
            if record_hist {
                let ds_mode = (u8::from(state.depth_test_enable))
                    | ((u8::from(state.stencil_test_enable)) << 1);
                vrooom_jit::hist::record_fb_op(
                    vrooom_jit::hist::FbOpKind::RopDs,
                    vrooom_jit::hist::FbPath::TileCacheFast,
                    depth_att.format,
                    1,
                    ds_mode,
                    false,
                    false,
                    1,
                    mask.count_ones() as u64,
                );
            }
            #[cfg(not(feature = "workload-hist"))]
            let _ = record_hist;
            let (s, dirty) = unsafe {
                let z_tile_ptr = cache.get_depth_tile_ptr_mut(
                    env.sub_idx,
                    env.tile_px_x,
                    env.tile_px_y,
                    env.depth_interior,
                    overwrite_all,
                );
                ds_wave_tile_1x(
                    z_tile_ptr,
                    depth_att.format,
                    env.tile_px_x,
                    env.tile_px_y,
                    depth_att.width,
                    depth_att.height,
                    env.depth_interior,
                    env.quad_base,
                    mask,
                    out_depth_slice,
                    out_sref_opt,
                    early_z_passed,
                    env.hiz_reject,
                    state.depth_test_enable,
                    state.depth_write_enable,
                    state.depth_compare_op,
                    state.stencil_test_enable,
                    env.stencil_face,
                )
            };
            if dirty {
                cache.mark_depth_dirty(env.sub_idx);
                if state.track_stencil_dirty {
                    unsafe {
                        self.stencil_dirty.mark_dirty(env.st_idx, env.sub_idx);
                    }
                }
            }
            s
        } else {
            #[cfg(feature = "workload-hist")]
            if record_hist {
                let ds_mode = (u8::from(state.depth_test_enable))
                    | ((u8::from(state.stencil_test_enable)) << 1);
                vrooom_jit::hist::record_fb_op(
                    vrooom_jit::hist::FbOpKind::RopDs,
                    vrooom_jit::hist::FbPath::DirectFbFast,
                    depth_att.format,
                    1,
                    ds_mode,
                    false,
                    false,
                    1,
                    mask.count_ones() as u64,
                );
            }
            #[cfg(not(feature = "workload-hist"))]
            let _ = record_hist;
            if state.track_stencil_dirty {
                unsafe {
                    self.stencil_dirty.mark_dirty(env.st_idx, env.sub_idx);
                }
            }
            unsafe {
                ds_fn(
                    &depth_att,
                    env.tile_px_x,
                    env.tile_px_y,
                    env.quad_base,
                    mask,
                    out_depth_slice,
                    out_sref_opt,
                    early_z_passed,
                    env.hiz_reject,
                    state.depth_test_enable,
                    state.depth_write_enable,
                    state.depth_compare_op,
                    env.stencil_face,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn run_ds_wave_msaa4(
        &self,
        env: &FragWaveEnv<'_>,
        cache: &mut SuperTileCache,
        mask: u64,
        sample_cov: &mut [u8; 64],
        out_depth_slice: &[f32; 64],
        out_sref_opt: Option<&[u32; 64]>,
        fs_writes_depth: bool,
        early_z_passed: bool,
        overwrite_all: bool,
        record_hist: bool,
    ) -> DepthTileSummary {
        let state = env.state;
        let depth_att = state.depth_target;
        if env.use_depth_cache {
            #[cfg(feature = "workload-hist")]
            if record_hist {
                let ds_mode = (u8::from(state.depth_test_enable))
                    | ((u8::from(state.stencil_test_enable)) << 1);
                vrooom_jit::hist::record_fb_op(
                    vrooom_jit::hist::FbOpKind::RopDs,
                    vrooom_jit::hist::FbPath::Msaa4TileCache,
                    depth_att.format,
                    4,
                    ds_mode,
                    false,
                    false,
                    1,
                    mask.count_ones() as u64,
                );
            }
            #[cfg(not(feature = "workload-hist"))]
            let _ = record_hist;
            let (sum, dirty) = unsafe {
                if depth_att.format == sys::VK_FORMAT_S8_UINT {
                    let (s8_tile, z_packed) = cache.get_depth_tile_msaa_s8_mut(
                        env.sub_idx,
                        env.tile_idx,
                        env.tile_px_x,
                        env.tile_px_y,
                        env.depth_interior,
                    );
                    ds_wave_tile_msaa4_s8(
                        s8_tile,
                        z_packed,
                        env.tile_px_x,
                        env.tile_px_y,
                        depth_att.width,
                        depth_att.height,
                        env.depth_interior,
                        env.quad_base,
                        mask,
                        sample_cov,
                        out_sref_opt,
                        state.stencil_test_enable,
                        env.stencil_face,
                    )
                } else {
                    let (z_tile, z_s8, z_packed) = cache.get_depth_tile_msaa_mut(
                        env.sub_idx,
                        env.tile_idx,
                        env.tile_px_x,
                        env.tile_px_y,
                        env.depth_interior,
                        overwrite_all,
                    );
                    ds_wave_tile_msaa4(
                        z_tile,
                        z_s8,
                        z_packed,
                        depth_att.format,
                        env.tile_px_x,
                        env.tile_px_y,
                        depth_att.width,
                        depth_att.height,
                        env.depth_interior,
                        env.quad_base,
                        mask,
                        sample_cov,
                        out_depth_slice,
                        out_sref_opt,
                        fs_writes_depth,
                        env.tri,
                        &state.sample_locations,
                        early_z_passed,
                        env.hiz_reject,
                        state.depth_test_enable,
                        state.depth_write_enable,
                        state.depth_compare_op,
                        state.stencil_test_enable,
                        env.stencil_face,
                    )
                }
            };
            if dirty {
                cache.mark_depth_dirty(env.sub_idx);
                if state.track_stencil_dirty {
                    unsafe {
                        self.stencil_dirty.mark_dirty(env.st_idx, env.sub_idx);
                    }
                }
            }
            sum
        } else {
            let _ = record_hist;
            if state.track_stencil_dirty {
                unsafe {
                    self.stencil_dirty.mark_dirty(env.st_idx, env.sub_idx);
                }
            }
            unsafe {
                ds_wave_attachment_msaa4_generic(
                    &depth_att,
                    env.tile_px_x,
                    env.tile_px_y,
                    env.quad_base,
                    mask,
                    sample_cov,
                    out_depth_slice,
                    out_sref_opt,
                    fs_writes_depth,
                    env.tri,
                    &state.sample_locations,
                    early_z_passed,
                    env.hiz_reject,
                    state.depth_test_enable,
                    state.depth_write_enable,
                    state.depth_compare_op,
                    state.stencil_test_enable,
                    env.stencil_face,
                )
            }
        }
    }

    #[inline(always)]
    fn run_color_rop_msaa4(
        &self,
        env: &FragWaveEnv<'_>,
        cache: &mut SuperTileCache,
        surviving_mask: u64,
        sample_cov: &[u8; 64],
        allow_overwrite_all: bool,
    ) {
        let state = env.state;
        let pipe = env.pipe;
        let t_rop = if env.stats_on {
            Some(std::time::Instant::now())
        } else {
            None
        };
        for rt in 0..env.color_count {
            if (env.fs_color_mask & (1u8 << (rt as u8))) == 0
                || (state.color_blends[rt].write_mask & 0xF) == 0
            {
                continue;
            }
            let rt_soa: &[f32; 256] =
                unsafe { &*(env.out_color_ptr.add(rt * 256) as *const [f32; 256]) };
            if is_noop_alpha_over_rt(state, pipe, rt, surviving_mask, rt_soa) {
                continue;
            }
            if state.track_subpass_dirty {
                unsafe {
                    self.subpass_dirty.mark_dirty(env.st_idx, env.sub_idx);
                }
            }
            let src1_ptr = if rt == 0 {
                unsafe { env.out_color_ptr.add(MAX_COLOR_ATTACHMENTS * 256) as *const f32 }
            } else {
                core::ptr::null()
            };
            if (env.cached_color_mask & (1u8 << rt)) != 0 {
                let plan = state.color_cache_plans[rt];
                let att = &state.color_targets[rt];
                #[cfg(feature = "workload-hist")]
                {
                    let rmode = crate::rop::classify_rop_mode(
                        att.format,
                        &state.color_blends[rt],
                        pipe.logic_op_enable,
                    );
                    vrooom_jit::hist::record_fb_op(
                        vrooom_jit::hist::FbOpKind::RopColor,
                        vrooom_jit::hist::FbPath::Msaa4TileCache,
                        att.format,
                        4,
                        rmode,
                        false,
                        false,
                        1,
                        surviving_mask.count_ones() as u64,
                    );
                }
                let interior =
                    is_tile_interior(env.tile_px_x, env.tile_px_y, att.width, att.height);
                let overwrite_all = allow_overwrite_all
                    && interior
                    && env.quad_base == 0
                    && surviving_mask == u64::MAX
                    && is_opaque_full_blend(&state.color_blends[rt], pipe.logic_op_enable)
                    && all_sample_cov_full(sample_cov);
                let modified = unsafe {
                    if plan.bpp == 1 {
                        let (c_tile, c_packed) = cache.get_color_tile_msaa_u8_mut(
                            plan.slot as usize,
                            env.sub_idx,
                            env.tile_px_x,
                            env.tile_px_y,
                            interior,
                            overwrite_all,
                        );
                        write_rt_tile_msaa4_u8(
                            c_tile,
                            c_packed,
                            att.format,
                            env.tile_px_x,
                            env.tile_px_y,
                            att.width,
                            att.height,
                            interior,
                            env.quad_base,
                            surviving_mask,
                            sample_cov,
                            rt_soa,
                            src1_ptr,
                            &state.color_blends[rt],
                            state.blend_constants,
                            pipe.logic_op_enable,
                            state.logic_op,
                            state.alpha_to_one_enable,
                        )
                    } else {
                        let (c_tile, c_packed) = cache.get_color_tile_msaa_mut(
                            plan.slot as usize,
                            env.sub_idx,
                            env.tile_idx,
                            env.tile_px_x,
                            env.tile_px_y,
                            interior,
                            overwrite_all,
                        );
                        write_rt_tile_msaa4_u32(
                            c_tile,
                            c_packed,
                            att.format,
                            env.tile_px_x,
                            env.tile_px_y,
                            att.width,
                            att.height,
                            interior,
                            env.quad_base,
                            surviving_mask,
                            sample_cov,
                            rt_soa,
                            src1_ptr,
                            &state.color_blends[rt],
                            state.blend_constants,
                            pipe.logic_op_enable,
                            state.logic_op,
                            state.alpha_to_one_enable,
                        )
                    }
                };
                if modified {
                    cache.mark_color_slot_dirty(plan.slot as usize, env.sub_idx);
                }
            } else if !state.color_targets[rt].ptr.is_null() {
                #[cfg(feature = "workload-hist")]
                {
                    let att = &state.color_targets[rt];
                    let rmode = crate::rop::classify_rop_mode(
                        att.format,
                        &state.color_blends[rt],
                        pipe.logic_op_enable,
                    );
                    vrooom_jit::hist::record_fb_op(
                        vrooom_jit::hist::FbOpKind::RopColor,
                        vrooom_jit::hist::FbPath::Msaa4DirectFb,
                        att.format,
                        4,
                        rmode,
                        false,
                        false,
                        1,
                        surviving_mask.count_ones() as u64,
                    );
                }
                unsafe {
                    write_rt_attachment_msaa4_generic(
                        &state.color_targets[rt],
                        env.tile_px_x,
                        env.tile_px_y,
                        env.quad_base,
                        surviving_mask,
                        sample_cov,
                        rt_soa,
                        src1_ptr,
                        &state.color_blends[rt],
                        state.blend_constants,
                        pipe.logic_op_enable,
                        state.logic_op,
                        state.alpha_to_one_enable,
                    );
                }
            }
        }
        if let Some(t0) = t_rop {
            crate::stats::STATS
                .worker_rop_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
    /// Execute one single-sample (`MSAA = false`) fragment wave inline inside a claimed 64×64
    /// super-tile (Early-Z -> FS -> DS -> Color ROP).
    /// Returns `Some((z_min, z_max, written_count))` if any depth pixels were written.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn execute_fragment_wave_inline(
        &self,
        cache: &mut SuperTileCache,
        st_idx: usize,
        sub_idx: usize,
        cached_color_mask: u8,
        use_depth_cache: bool,
        state: &GraphicsDrawState,
        pipe: &GraphicsPipelineState,
        tri: &TriangleSetup,
        tile_px_x: i32,
        tile_px_y: i32,
        quad_base: u32,
        w_exec: u64,
        w_live: u64,
        hiz_res: HiZResult,
        can_hiz: bool,
        fs_uses_discard: bool,
        color_count: usize,
        fs_color_mask: u8,
        out_color_ptr: *mut f32,
        out_depth_ptr: *mut f32,
        stats_on: bool,
        stat_ez_rej: &mut u64,
        stat_fs_ran: &mut u64,
        stat_ds_surv: &mut u64,
        kill: crate::stats::KillStage,
    ) -> Option<(f32, f32, u32)> {
        let depth_att = state.depth_target;
        let depth_interior = use_depth_cache
            && is_tile_interior(tile_px_x, tile_px_y, depth_att.width, depth_att.height);
        let fs_writes_depth = pipe.fs.as_ref().is_some_and(|fs| fs.writes_depth);
        let fs_early_frag_tests = pipe.fs.as_ref().is_some_and(|fs| fs.early_fragment_tests);
        let fs_uses_sample_mask_in = pipe.fs.as_ref().is_some_and(|fs| fs.uses_sample_mask_in);
        let fs_writes_sample_mask = pipe.fs.as_ref().is_some_and(|fs| fs.writes_sample_mask);
        let fs_writes_stencil_ref = pipe.fs.as_ref().is_some_and(|fs| fs.writes_stencil_ref);
        let fs_has_mem_writes = pipe.fs.as_ref().is_some_and(|fs| fs.has_mem_writes);
        let fs_uses_subgroup_ops = pipe.fs.as_ref().is_some_and(|fs| fs.uses_subgroup_ops);
        let fs_reads_helper_invocation = pipe
            .fs
            .as_ref()
            .is_some_and(|fs| fs.reads_helper_invocation);
        let no_color_writes = (0..color_count).all(|rt| {
            state.color_targets[rt].ptr.is_null() || (state.color_blends[rt].write_mask & 0xF) == 0
        });
        let skip_fs_no_color_output = no_color_writes
            && !fs_uses_discard
            && !fs_writes_depth
            && !fs_writes_stencil_ref
            && !fs_writes_sample_mask
            && !state.alpha_to_coverage_enable
            && !fs_has_mem_writes
            && state.fs_invocations_counter.is_null();

        // Early-Z wave-level pre-rejection (hits quad-linear L1 depth cache when 32bpp).
        let mut pre_live_mask = w_live;
        let mut w_exec_eff = w_exec;
        if state.line_stipple_enable && tri.is_line != 0 {
            pre_live_mask = apply_line_stipple_mask(
                tri,
                tile_px_x,
                tile_px_y,
                quad_base,
                pre_live_mask,
                state.line_stipple_factor,
                state.line_stipple_pattern,
            );
            if pre_live_mask == 0 {
                return None;
            }
        }
        let mut early_depth_bounds_done = false;
        if fs_early_frag_tests && state.depth_bounds.enable {
            pre_live_mask = unsafe {
                self.filter_depth_bounds_1x(
                    cache,
                    use_depth_cache,
                    state,
                    sub_idx,
                    tile_px_x,
                    tile_px_y,
                    depth_interior,
                    quad_base,
                    pre_live_mask,
                )
            };
            if pre_live_mask == 0 {
                return None;
            }
            w_exec_eff = expand_to_quad_exec(pre_live_mask);
            early_depth_bounds_done = true;
        }
        let stencil_face = if tri.is_front_facing != 0 {
            &state.stencil_front
        } else {
            &state.stencil_back
        };
        let env = FragWaveEnv {
            st_idx,
            sub_idx,
            tile_idx: 0,
            cached_color_mask,
            use_depth_cache,
            depth_interior,
            state,
            pipe,
            tri,
            tile_px_x,
            tile_px_y,
            quad_base,
            hiz_reject: hiz_res == HiZResult::TrivialReject,
            stencil_face,
            color_count,
            fs_color_mask,
            out_color_ptr,
            stats_on,
        };
        let stencil_allows_ez =
            !state.stencil_test_enable || stencil_face_allows_early_z_reject(stencil_face);
        let mut early_z_passed = hiz_res == HiZResult::TrivialAccept;
        let mut early_ds_done = false;
        let mut early_depth_write_info: Option<(f32, f32, u32)> = None;

        // Implicit Early Depth Test + Write promotion (Vulkan §26.1): when the fragment shader
        // cannot discard, write depth/sampleMask, perform side-effecting memory writes, or
        // observe omitted quads via subgroup ops, fuse Early-Z + depth-write directly on the
        // L1 quad-linear depth tile in native-width SIMD BEFORE running the fragment shader.
        let can_early_ds_tile = kill != crate::stats::KillStage::AfterHiz
            && use_depth_cache
            && depth_interior
            && quad_base == 0
            && state.depth_test_enable
            && !state.depth_bounds.enable
            && !state.stencil_test_enable
            && state.ds_wave_fn.is_some()
            && hiz_res != HiZResult::TrivialReject
            && !fs_writes_depth
            && !fs_uses_discard
            && !state.alpha_to_coverage_enable
            && !fs_uses_sample_mask_in
            && !fs_writes_sample_mask
            && !fs_writes_stencil_ref
            && !state.sample_locations_custom
            && (!fs_has_mem_writes || fs_early_frag_tests)
            && (!fs_uses_subgroup_ops || fs_early_frag_tests)
            && (!fs_reads_helper_invocation || fs_early_frag_tests)
            && (state.fs_invocations_counter.is_null() || fs_early_frag_tests)
            && matches!(
                depth_att.format,
                sys::VK_FORMAT_D32_SFLOAT
                    | sys::VK_FORMAT_D24_UNORM_S8_UINT
                    | sys::VK_FORMAT_X8_D24_UNORM_PACK32
                    | sys::VK_FORMAT_D16_UNORM
            );

        if can_early_ds_tile {
            if state.depth_compare_op == sys::VK_COMPARE_OP_NEVER {
                if stats_on {
                    *stat_ez_rej += 1;
                }
                return None;
            }
            if !state.depth_write_enable
                && (early_z_passed || state.depth_compare_op == sys::VK_COMPARE_OP_ALWAYS)
            {
                if stats_on {
                    *stat_ds_surv += 1;
                }
                if !state.occlusion_query_counter.is_null() {
                    unsafe {
                        (*state.occlusion_query_counter)
                            .fetch_add(pre_live_mask.count_ones() as u64, Ordering::Relaxed);
                    }
                }
                early_z_passed = true;
                early_ds_done = true;
            } else {
                let t_ds_early = if stats_on {
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                let overwrite_all = pre_live_mask == u64::MAX
                    && state.depth_write_enable
                    && (early_z_passed || state.depth_compare_op == sys::VK_COMPARE_OP_ALWAYS)
                    && depth_att.format != sys::VK_FORMAT_D24_UNORM_S8_UINT;
                let (summary, dirty) = unsafe {
                    let z_tile_ptr = cache.get_depth_tile_ptr_mut(
                        sub_idx,
                        tile_px_x,
                        tile_px_y,
                        true,
                        overwrite_all,
                    );
                    early_ds_tile_1x(
                        z_tile_ptr,
                        depth_att.format,
                        tri,
                        tile_px_x,
                        tile_px_y,
                        pre_live_mask,
                        early_z_passed,
                        state.depth_write_enable,
                        state.depth_compare_op,
                    )
                    .unwrap()
                };
                if dirty {
                    cache.mark_depth_dirty(sub_idx);
                }
                if summary.wrote_any_depth {
                    early_depth_write_info = Some((
                        summary.written_z_min,
                        summary.written_z_max,
                        summary.written_depth_count,
                    ));
                }
                if let Some(t0) = t_ds_early {
                    crate::stats::STATS
                        .worker_ds_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    if summary.surviving_mask != 0 {
                        *stat_ds_surv += 1;
                    }
                }
                pre_live_mask = summary.surviving_mask;
                if pre_live_mask != 0 && !state.occlusion_query_counter.is_null() {
                    unsafe {
                        (*state.occlusion_query_counter)
                            .fetch_add(pre_live_mask.count_ones() as u64, Ordering::Relaxed);
                    }
                }
                if pre_live_mask == 0 {
                    if stats_on {
                        *stat_ez_rej += 1;
                    }
                    return early_depth_write_info;
                }
                w_exec_eff = expand_to_quad_exec(pre_live_mask);
                early_z_passed = true;
                early_ds_done = true;
            }
        }

        if !early_ds_done
            && can_hiz
            && !fs_early_frag_tests
            && stencil_allows_ez
            && !fs_uses_discard
            && !state.sample_locations_custom
            && !state.alpha_to_coverage_enable
            && !fs_uses_sample_mask_in
            && !fs_writes_sample_mask
            && !fs_reads_helper_invocation
            && !fs_uses_subgroup_ops
            && hiz_res == HiZResult::Indeterminate
        {
            if let Some(early_z_fn) = state.early_z_fn {
                let t_ez = if stats_on {
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                pre_live_mask = if use_depth_cache {
                    unsafe {
                        let z_tile_ptr = cache.get_depth_tile_ptr_mut(
                            sub_idx,
                            tile_px_x,
                            tile_px_y,
                            depth_interior,
                            false,
                        );
                        early_z_tile_1x(
                            z_tile_ptr,
                            depth_att.format,
                            state.depth_compare_op,
                            tri,
                            tile_px_x,
                            tile_px_y,
                            depth_att.width,
                            depth_att.height,
                            depth_interior,
                            quad_base,
                            pre_live_mask,
                        )
                    }
                } else {
                    unsafe {
                        early_z_fn(
                            &depth_att,
                            tri,
                            tile_px_x,
                            tile_px_y,
                            quad_base,
                            pre_live_mask,
                        )
                    }
                };
                if let Some(t0) = t_ez {
                    crate::stats::STATS
                        .worker_hiz_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                if pre_live_mask == 0 {
                    if stats_on {
                        *stat_ez_rej += 1;
                    }
                    return None;
                }
                if !fs_has_mem_writes
                    && !fs_uses_subgroup_ops
                    && state.fs_invocations_counter.is_null()
                {
                    w_exec_eff = expand_to_quad_exec(pre_live_mask);
                }
                early_z_passed = true;
            }
        }
        if kill == crate::stats::KillStage::AfterHiz {
            return None;
        }

        // Early-Stencil for cached stencil-only (`VK_FORMAT_S8_UINT`) attachments.
        let mut early_stencil_done = false;
        if use_depth_cache
            && depth_att.format == sys::VK_FORMAT_S8_UINT
            && state.stencil_test_enable
            && state.ds_wave_fn.is_some()
            && !fs_uses_discard
            && !state.alpha_to_coverage_enable
            && !fs_writes_sample_mask
            && !fs_writes_stencil_ref
            && !fs_uses_sample_mask_in
            && !fs_has_mem_writes
            && (!fs_uses_subgroup_ops || fs_early_frag_tests)
            && (!fs_reads_helper_invocation || fs_early_frag_tests)
            && state.fs_invocations_counter.is_null()
        {
            let t_es = if stats_on {
                Some(std::time::Instant::now())
            } else {
                None
            };
            if depth_interior && cache.can_fast_reject_s8_tile(sub_idx, stencil_face) {
                if let Some(t0) = t_es {
                    crate::stats::STATS
                        .worker_ds_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                if stats_on {
                    *stat_ez_rej += 1;
                }
                return None;
            }
            let out_depth_slice: &[f32; 64] = unsafe { &*(out_depth_ptr as *const [f32; 64]) };
            let (summary, dirty) = unsafe {
                let z_tile_ptr = cache.get_depth_tile_ptr_mut(
                    sub_idx,
                    tile_px_x,
                    tile_px_y,
                    depth_interior,
                    false,
                );
                ds_wave_tile_1x(
                    z_tile_ptr,
                    sys::VK_FORMAT_S8_UINT,
                    tile_px_x,
                    tile_px_y,
                    depth_att.width,
                    depth_att.height,
                    depth_interior,
                    quad_base,
                    pre_live_mask,
                    out_depth_slice,
                    None,
                    false,
                    false,
                    false,
                    false,
                    sys::VK_COMPARE_OP_ALWAYS,
                    true,
                    stencil_face,
                )
            };
            if dirty {
                cache.mark_depth_dirty(sub_idx);
                if state.track_stencil_dirty {
                    unsafe {
                        self.stencil_dirty.mark_dirty(st_idx, sub_idx);
                    }
                }
            }
            if let Some(t0) = t_es {
                crate::stats::STATS
                    .worker_ds_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            pre_live_mask = summary.surviving_mask;
            if pre_live_mask == 0 {
                if stats_on {
                    *stat_ez_rej += 1;
                }
                return None;
            }
            w_exec_eff = expand_to_quad_exec(pre_live_mask);
            early_stencil_done = true;
        }

        if !skip_fs_no_color_output {
            if let Some(ref fs) = pipe.fs {
                unsafe {
                    clear_unwritten_fs_colors(fs, state, color_count, out_color_ptr);
                }
            }
        }

        let (sample_pos_x, sample_pos_y) = if state.sample_locations_custom {
            state.sample_locations.offsets_f32[0]
        } else {
            (0.5, 0.5)
        };

        // Vulkan §26.1: `OpExecutionMode EarlyFragmentTests` executes depth/stencil tests,
        // depth/stencil buffer updates, and occlusion queries BEFORE the fragment shader.
        if fs_early_frag_tests && !early_ds_done && !early_stencil_done {
            if let Some(ds_fn) = state.ds_wave_fn {
                let t_ds_early = if stats_on {
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                if format_has_depth(depth_att.format) {
                    unsafe {
                        fill_tile_depth_from_plane(
                            tri,
                            tile_px_x,
                            tile_px_y,
                            quad_base,
                            sample_pos_x,
                            sample_pos_y,
                            pre_live_mask,
                            out_depth_ptr,
                        );
                    }
                }
                let out_depth_slice: &[f32; 64] = unsafe { &*(out_depth_ptr as *const [f32; 64]) };
                let summary = self.run_ds_wave_1x(
                    &env,
                    cache,
                    ds_fn,
                    pre_live_mask,
                    out_depth_slice,
                    None,
                    early_z_passed,
                    false,
                    false,
                );
                if summary.wrote_any_depth {
                    early_depth_write_info = Some((
                        summary.written_z_min,
                        summary.written_z_max,
                        summary.written_depth_count,
                    ));
                }
                if let Some(t0) = t_ds_early {
                    crate::stats::STATS
                        .worker_ds_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    if summary.surviving_mask != 0 {
                        *stat_ds_surv += 1;
                    }
                }
                pre_live_mask = summary.surviving_mask;
                if pre_live_mask != 0 && !state.occlusion_query_counter.is_null() {
                    unsafe {
                        (*state.occlusion_query_counter)
                            .fetch_add(pre_live_mask.count_ones() as u64, Ordering::Relaxed);
                    }
                }
                if pre_live_mask == 0 {
                    return early_depth_write_info;
                }
                w_exec_eff = expand_to_quad_exec(pre_live_mask);
                early_ds_done = true;
            }
        }

        let skip_ds_after_fs = early_stencil_done
            || early_ds_done
            || state.ds_wave_fn.is_none()
            || (early_z_passed
                && !state.depth_write_enable
                && !state.stencil_test_enable
                && hiz_res != HiZResult::TrivialReject
                && state.depth_compare_op != sys::VK_COMPARE_OP_NEVER);
        let fs_flags = if skip_ds_after_fs {
            FS_FLAG_SKIP_DEPTH
        } else {
            0
        };
        let mut sm_in_buf = core::mem::MaybeUninit::<[u32; 64]>::uninit();
        let sm_in_ptr = if fs_uses_sample_mask_in {
            let p = sm_in_buf.as_mut_ptr() as *mut u32;
            let ww = (state.wave_width as usize).min(64);
            for lane in 0..ww {
                unsafe {
                    *p.add(lane) = ((pre_live_mask >> lane) & 1) as u32;
                }
            }
            p as *const u32
        } else {
            core::ptr::null()
        };
        let mut sm_out_buf = core::mem::MaybeUninit::<[u32; 64]>::uninit();
        let sm_out_ptr = if fs_writes_sample_mask {
            sm_out_buf.write([u32::MAX; 64]).as_mut_ptr()
        } else {
            core::ptr::null_mut()
        };
        let mut sref_out_buf = core::mem::MaybeUninit::<[u32; 64]>::uninit();
        let sref_out_ptr = if fs_writes_stencil_ref {
            sref_out_buf.write([0u32; 64]).as_mut_ptr()
        } else {
            core::ptr::null_mut()
        };

        // Execute Cranelift pull-model Fragment Shader.
        let t_fs = if stats_on && !skip_fs_no_color_output && pipe.fs.is_some() {
            *stat_fs_ran += 1;
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut live_mask = if !skip_fs_no_color_output {
            if let Some(ref fs) = pipe.fs {
                if !state.fs_invocations_counter.is_null() {
                    unsafe {
                        (*state.fs_invocations_counter)
                            .fetch_add(pre_live_mask.count_ones() as u64, Ordering::Relaxed);
                    }
                }
                let mut ctx = build_fs_wave_ctx(
                    state,
                    pipe,
                    tri,
                    tile_px_x,
                    tile_px_y,
                    quad_base,
                    w_exec_eff,
                    pre_live_mask,
                    out_color_ptr,
                    out_depth_ptr,
                    fs_flags,
                    0,
                    sample_pos_x,
                    sample_pos_y,
                    [
                        sample_pos_x,
                        sample_pos_y,
                        sample_pos_x,
                        sample_pos_y,
                        sample_pos_x,
                        sample_pos_y,
                        sample_pos_x,
                        sample_pos_y,
                    ],
                    sm_in_ptr,
                    sm_out_ptr,
                    sref_out_ptr,
                    core::ptr::null(),
                    core::ptr::null(),
                );
                let fast_ok = skip_ds_after_fs && !state.sample_locations_custom;
                let entry =
                    select_fs_entry_fn(fs, state, tri, quad_base, w_exec_eff, fast_ok, fast_ok);
                unsafe {
                    entry(&mut ctx);
                }
                ctx.live_mask
            } else {
                if !skip_ds_after_fs && format_has_depth(depth_att.format) {
                    unsafe {
                        fill_tile_depth_from_plane(
                            tri,
                            tile_px_x,
                            tile_px_y,
                            quad_base,
                            sample_pos_x,
                            sample_pos_y,
                            pre_live_mask,
                            out_depth_ptr,
                        );
                    }
                }
                pre_live_mask
            }
        } else {
            if !skip_ds_after_fs && format_has_depth(depth_att.format) {
                unsafe {
                    fill_tile_depth_from_plane(
                        tri,
                        tile_px_x,
                        tile_px_y,
                        quad_base,
                        sample_pos_x,
                        sample_pos_y,
                        pre_live_mask,
                        out_depth_ptr,
                    );
                }
            }
            pre_live_mask
        };
        if let Some(t0) = t_fs {
            crate::stats::STATS
                .worker_fs_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if kill == crate::stats::KillStage::AfterFs {
            return None;
        }

        if state.alpha_to_coverage_enable && pipe.fs.is_some() && live_mask != 0 {
            let mut m = live_mask;
            let mut next = 0u64;
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                let a = unsafe { *out_color_ptr.add(192 + lane) };
                if a >= 0.5 {
                    next |= 1u64 << lane;
                }
            }
            live_mask = next;
        }
        if fs_writes_sample_mask && live_mask != 0 {
            let sm_out = unsafe { sm_out_buf.assume_init_ref() };
            let mut m = live_mask;
            let mut next = 0u64;
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                if (sm_out[lane] & 1) != 0 {
                    next |= 1u64 << lane;
                }
            }
            live_mask = next;
        }
        if live_mask == 0 {
            return early_depth_write_info;
        }
        if state.depth_bounds.enable && !early_ds_done && !early_depth_bounds_done {
            live_mask = unsafe {
                self.filter_depth_bounds_1x(
                    cache,
                    use_depth_cache,
                    state,
                    sub_idx,
                    tile_px_x,
                    tile_px_y,
                    depth_interior,
                    quad_base,
                    live_mask,
                )
            };
            if live_mask == 0 {
                return early_depth_write_info;
            }
        }
        if state.alpha_to_one_enable && pipe.fs.is_some() {
            for rt in 0..color_count {
                if (fs_color_mask & (1u8 << (rt as u8))) == 0 {
                    continue;
                }
                // Vulkan spec §27.6: alpha-to-one does NOT apply to integer color attachments.
                if crate::rop::is_integer_color_format(state.color_targets[rt].format) {
                    continue;
                }
                let a_base = rt * 256 + 192;
                let mut m = live_mask;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    m &= m - 1;
                    unsafe {
                        *out_color_ptr.add(a_base + lane) = 1.0;
                    }
                }
            }
        }

        // Vulkan §26.10: clamp shader-written `gl_FragDepth` to `[min(minDepth, maxDepth), max(minDepth, maxDepth)]`
        // whenever `depthClampEnable` is enabled (required for floating-point `D32_SFLOAT` depth targets).
        if fs_writes_depth && !skip_ds_after_fs && tri.z_clamp_min.is_finite() {
            unsafe {
                clamp_frag_depth_lanes(tri, live_mask, out_depth_ptr);
            }
        }

        // Wave-level Depth/Stencil ROP.
        let t_ds = if stats_on && !skip_ds_after_fs {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut depth_write_info = early_depth_write_info;
        let surviving_mask = if skip_ds_after_fs {
            live_mask
        } else if let Some(ds_fn) = state.ds_wave_fn {
            let out_depth_slice: &[f32; 64] = unsafe { &*(out_depth_ptr as *const [f32; 64]) };
            let out_sref_opt = if fs_writes_stencil_ref {
                Some(unsafe { sref_out_buf.assume_init_ref() })
            } else {
                None
            };
            let overwrite_all = use_depth_cache
                && depth_interior
                && quad_base == 0
                && live_mask == u64::MAX
                && !state.stencil_test_enable
                && state.depth_test_enable
                && state.depth_write_enable
                && (early_z_passed || state.depth_compare_op == sys::VK_COMPARE_OP_ALWAYS)
                && hiz_res != HiZResult::TrivialReject
                && depth_att.format != sys::VK_FORMAT_D24_UNORM_S8_UINT
                && depth_att.format != sys::VK_FORMAT_D32_SFLOAT_S8_UINT;
            let summary = self.run_ds_wave_1x(
                &env,
                cache,
                ds_fn,
                live_mask,
                out_depth_slice,
                out_sref_opt,
                early_z_passed,
                overwrite_all,
                true,
            );
            if summary.wrote_any_depth {
                depth_write_info = Some((
                    summary.written_z_min,
                    summary.written_z_max,
                    summary.written_depth_count,
                ));
            }
            summary.surviving_mask
        } else {
            live_mask
        };
        if let Some(t0) = t_ds {
            crate::stats::STATS
                .worker_ds_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if surviving_mask != 0 {
                *stat_ds_surv += 1;
            }
        }

        if !early_ds_done && surviving_mask != 0 && !state.occlusion_query_counter.is_null() {
            unsafe {
                (*state.occlusion_query_counter)
                    .fetch_add(surviving_mask.count_ones() as u64, Ordering::Relaxed);
            }
        }

        // Wave-level Color ROP writeback across all active MRT attachments.
        if kill != crate::stats::KillStage::AfterDs
            && surviving_mask != 0
            && pipe.fs.is_some()
            && !skip_fs_no_color_output
        {
            let t_rop = if stats_on {
                Some(std::time::Instant::now())
            } else {
                None
            };
            for rt in 0..color_count {
                if (fs_color_mask & (1u8 << (rt as u8))) == 0
                    || (state.color_blends[rt].write_mask & 0xF) == 0
                {
                    continue;
                }
                let base = rt * 256;
                let rt_soa: &[f32; 256] =
                    unsafe { &*(out_color_ptr.add(base) as *const [f32; 256]) };
                if is_noop_alpha_over_rt(state, pipe, rt, surviving_mask, rt_soa) {
                    continue;
                }
                if state.track_subpass_dirty {
                    unsafe {
                        self.subpass_dirty.mark_dirty(st_idx, sub_idx);
                    }
                }
                let src1_ptr = if rt == 0 {
                    unsafe { out_color_ptr.add(MAX_COLOR_ATTACHMENTS * 256) as *const f32 }
                } else {
                    core::ptr::null()
                };
                if (cached_color_mask & (1u8 << rt)) != 0 {
                    if let Some(tile_fn) = state.rt_tile_fns[rt] {
                        let plan = state.color_cache_plans[rt];
                        let att = &state.color_targets[rt];
                        #[cfg(feature = "workload-hist")]
                        {
                            let rmode = crate::rop::classify_rop_mode(
                                att.format,
                                &state.color_blends[rt],
                                pipe.logic_op_enable,
                            );
                            let path = if is_cached_color_32_format(att.format) && rmode != 5 {
                                vrooom_jit::hist::FbPath::TileCacheFast
                            } else {
                                vrooom_jit::hist::FbPath::TileCacheGen
                            };
                            vrooom_jit::hist::record_fb_op(
                                vrooom_jit::hist::FbOpKind::RopColor,
                                path,
                                att.format,
                                1,
                                rmode,
                                false,
                                false,
                                1,
                                surviving_mask.count_ones() as u64,
                            );
                        }
                        let interior =
                            is_tile_interior(tile_px_x, tile_px_y, att.width, att.height);
                        let overwrite_all = interior
                            && quad_base == 0
                            && surviving_mask == u64::MAX
                            && is_opaque_full_blend(&state.color_blends[rt], pipe.logic_op_enable);
                        unsafe {
                            let c_tile_ptr = cache.get_color_tile_ptr_mut(
                                plan.slot as usize,
                                sub_idx,
                                tile_px_x,
                                tile_px_y,
                                interior,
                                overwrite_all,
                            );
                            tile_fn(
                                c_tile_ptr,
                                tile_px_x,
                                tile_px_y,
                                att.width,
                                att.height,
                                interior,
                                quad_base,
                                surviving_mask,
                                rt_soa,
                                src1_ptr,
                                &state.color_blends[rt],
                                state.blend_constants,
                                state.logic_op,
                            );
                        }
                        cache.mark_color_slot_dirty(plan.slot as usize, sub_idx);
                        continue;
                    }
                }
                if let Some(rt_fn) = state.rt_wave_fns[rt] {
                    #[cfg(feature = "workload-hist")]
                    {
                        let att = &state.color_targets[rt];
                        let rmode = crate::rop::classify_rop_mode(
                            att.format,
                            &state.color_blends[rt],
                            pipe.logic_op_enable,
                        );
                        let path = if rmode != 5 {
                            vrooom_jit::hist::FbPath::DirectFbFast
                        } else {
                            vrooom_jit::hist::FbPath::DirectFbGen
                        };
                        vrooom_jit::hist::record_fb_op(
                            vrooom_jit::hist::FbOpKind::RopColor,
                            path,
                            att.format,
                            1,
                            rmode,
                            false,
                            false,
                            1,
                            surviving_mask.count_ones() as u64,
                        );
                    }
                    unsafe {
                        rt_fn(
                            &state.color_targets[rt],
                            tile_px_x,
                            tile_px_y,
                            quad_base,
                            surviving_mask,
                            rt_soa,
                            src1_ptr,
                            &state.color_blends[rt],
                            state.blend_constants,
                            state.logic_op,
                        );
                    }
                }
            }
            if let Some(t0) = t_rop {
                crate::stats::STATS
                    .worker_rop_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }

        depth_write_info
    }

    /// Execute one 4× MSAA fragment wave inline inside a claimed 64×64 super-tile.
    ///
    /// Supports both:
    /// - **Pixel-rate MSAA** (1 FS pass per wave; interior pixels stay single-sample packed in
    ///   `TileMsaa4` color/Z caches and backend ROP/DS handles per-sample edge/Z-intersection AA)
    /// - **Sample-rate shading** (`sampleShadingEnable` with `minSampleShading > 0.25`, or shaders
    ///   using `gl_SampleID` / `gl_SamplePosition` / `sample` interpolation): repeats covered
    ///   quads up to 4× (one pass per covered sample `s = 0..4`).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn execute_fragment_wave_msaa4_inline(
        &self,
        cache: &mut SuperTileCache,
        st_idx: usize,
        sub_idx: usize,
        tile_idx: usize,
        cached_color_mask: u8,
        use_depth_cache: bool,
        state: &GraphicsDrawState,
        pipe: &GraphicsPipelineState,
        tri: &TriangleSetup,
        tile_px_x: i32,
        tile_px_y: i32,
        quad_base: u32,
        w_exec: u64,
        w_live: u64,
        wave_interior_quads: u16,
        sample_cov: &mut [u8; 64],
        hiz_res: HiZResult,
        can_hiz: bool,
        fs_uses_discard: bool,
        color_count: usize,
        fs_color_mask: u8,
        out_color_ptr: *mut f32,
        out_depth_ptr: *mut f32,
        stats_on: bool,
        stat_ez_rej: &mut u64,
        stat_fs_ran: &mut u64,
        stat_ds_surv: &mut u64,
        kill: crate::stats::KillStage,
    ) -> Option<(f32, f32, u32)> {
        let depth_att = state.depth_target;
        let n_samples = state.rasterization_samples.clamp(1, 4) as usize;
        let valid_sample_mask = (1u8 << n_samples) - 1;
        let depth_interior = use_depth_cache
            && is_tile_interior(tile_px_x, tile_px_y, depth_att.width, depth_att.height);
        let base_lane = (quad_base as usize) * 4;
        let ww = (state.wave_width as usize).min(64);
        let fs_writes_depth = pipe.fs.as_ref().is_some_and(|fs| fs.writes_depth);
        let fs_early_frag_tests = pipe.fs.as_ref().is_some_and(|fs| fs.early_fragment_tests);
        let fs_writes_sample_mask = pipe.fs.as_ref().is_some_and(|fs| fs.writes_sample_mask);
        let fs_writes_stencil_ref = pipe.fs.as_ref().is_some_and(|fs| fs.writes_stencil_ref);
        let fs_uses_sample_mask_in = pipe.fs.as_ref().is_some_and(|fs| fs.uses_sample_mask_in);
        let fs_uses_centroid = pipe.fs.as_ref().is_some_and(|fs| fs.uses_centroid_interp);
        let fs_has_mem_writes = pipe.fs.as_ref().is_some_and(|fs| fs.has_mem_writes);
        let fs_uses_subgroup_ops = pipe.fs.as_ref().is_some_and(|fs| fs.uses_subgroup_ops);
        let fs_reads_helper_invocation = pipe
            .fs
            .as_ref()
            .is_some_and(|fs| fs.reads_helper_invocation);
        let no_color_writes = (0..color_count).all(|rt| {
            state.color_targets[rt].ptr.is_null() || (state.color_blends[rt].write_mask & 0xF) == 0
        });
        let skip_fs_no_color_output = no_color_writes
            && !fs_uses_discard
            && !fs_writes_depth
            && !fs_writes_stencil_ref
            && !fs_writes_sample_mask
            && !state.alpha_to_coverage_enable
            && !fs_has_mem_writes
            && state.fs_invocations_counter.is_null();
        let fs_forces_sr = pipe.fs.as_ref().is_some_and(|fs| fs.forces_sample_rate());
        let forced_by_state = state.sample_shading_enable && state.min_sample_shading > 0.25;
        let can_coalesce_subpass_sr = !forced_by_state
            && state.subpass_inputs_use_dirty_mask
            && pipe
                .fs
                .as_ref()
                .is_some_and(|fs| fs.sample_id_only_for_subpass_load)
            && unsafe { self.subpass_dirty.is_tile_clean(st_idx, sub_idx) };
        let per_sample_shading = pipe.fs.is_some()
            && !skip_fs_no_color_output
            && !can_coalesce_subpass_sr
            && (fs_forces_sr || forced_by_state);

        let o = state.sample_locations.offsets_f32;
        let sample_locs_xy = [
            o[0].0, o[0].1, o[1].0, o[1].1, o[2].0, o[2].1, o[3].0, o[3].1,
        ];

        // Early-Z wave-level pre-rejection against L1 `TileMsaa4` depth cache.
        let mut pre_live_mask = w_live;
        let mut w_exec_eff = w_exec;
        if state.line_stipple_enable && tri.is_line != 0 {
            pre_live_mask = apply_line_stipple_mask(
                tri,
                tile_px_x,
                tile_px_y,
                quad_base,
                pre_live_mask,
                state.line_stipple_factor,
                state.line_stipple_pattern,
            );
            if pre_live_mask == 0 {
                return None;
            }
        }
        let mut early_depth_bounds_done = false;
        if fs_early_frag_tests && state.depth_bounds.enable {
            pre_live_mask = unsafe {
                self.filter_depth_bounds_msaa4(
                    cache,
                    use_depth_cache,
                    state,
                    sub_idx,
                    tile_idx,
                    tile_px_x,
                    tile_px_y,
                    depth_interior,
                    quad_base,
                    pre_live_mask,
                    sample_cov,
                )
            };
            if pre_live_mask == 0 {
                return None;
            }
            w_exec_eff = expand_to_quad_exec(pre_live_mask);
            early_depth_bounds_done = true;
        }
        let stencil_face = if tri.is_front_facing != 0 {
            &state.stencil_front
        } else {
            &state.stencil_back
        };
        let env = FragWaveEnv {
            st_idx,
            sub_idx,
            tile_idx,
            cached_color_mask,
            use_depth_cache,
            depth_interior,
            state,
            pipe,
            tri,
            tile_px_x,
            tile_px_y,
            quad_base,
            hiz_reject: hiz_res == HiZResult::TrivialReject,
            stencil_face,
            color_count,
            fs_color_mask,
            out_color_ptr,
            stats_on,
        };
        let stencil_allows_ez =
            !state.stencil_test_enable || stencil_face_allows_early_z_reject(stencil_face);
        let mut early_z_passed = hiz_res == HiZResult::TrivialAccept;
        if can_hiz
            && !fs_early_frag_tests
            && stencil_allows_ez
            && !fs_uses_discard
            && !state.alpha_to_coverage_enable
            && !fs_writes_sample_mask
            && !fs_uses_sample_mask_in
            && !fs_uses_centroid
            && !fs_reads_helper_invocation
            && !fs_uses_subgroup_ops
            && hiz_res == HiZResult::Indeterminate
            && use_depth_cache
        {
            let t_ez = if stats_on {
                Some(std::time::Instant::now())
            } else {
                None
            };
            pre_live_mask = unsafe {
                let (z_tile, _z_s8, z_packed) = cache.get_depth_tile_msaa_mut(
                    sub_idx,
                    tile_idx,
                    tile_px_x,
                    tile_px_y,
                    depth_interior,
                    false,
                );
                early_z_tile_msaa4(
                    z_tile,
                    *z_packed,
                    depth_att.format,
                    state.depth_compare_op,
                    tri,
                    &state.sample_locations,
                    tile_px_x,
                    tile_px_y,
                    depth_att.width,
                    depth_att.height,
                    depth_interior,
                    quad_base,
                    pre_live_mask,
                    sample_cov,
                )
            };
            if let Some(t0) = t_ez {
                crate::stats::STATS
                    .worker_hiz_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            if pre_live_mask == 0 {
                if stats_on {
                    *stat_ez_rej += 1;
                }
                return None;
            }
            early_z_passed = true;
        }
        if kill == crate::stats::KillStage::AfterHiz {
            return None;
        }

        // Early-Stencil for cached 4× MSAA stencil-only (`VK_FORMAT_S8_UINT`) attachments.
        // Rejects untouched fast-cleared background tiles in O(1) without touching tile cache,
        // and runs `ds_wave_tile_msaa4_s8` before FS to shrink live/exec masks on cover passes.
        let mut early_stencil_done = false;
        if use_depth_cache
            && depth_att.format == sys::VK_FORMAT_S8_UINT
            && state.stencil_test_enable
            && state.ds_wave_fn.is_some()
            && !fs_uses_discard
            && !state.alpha_to_coverage_enable
            && !fs_writes_sample_mask
            && !fs_writes_stencil_ref
            && !fs_uses_sample_mask_in
            && !fs_has_mem_writes
            && (!fs_uses_subgroup_ops || fs_early_frag_tests)
            && (!fs_reads_helper_invocation || fs_early_frag_tests)
            && state.fs_invocations_counter.is_null()
        {
            let t_es = if stats_on {
                Some(std::time::Instant::now())
            } else {
                None
            };
            if depth_interior && cache.can_fast_reject_s8_tile(sub_idx, stencil_face) {
                if let Some(t0) = t_es {
                    crate::stats::STATS
                        .worker_ds_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                if stats_on {
                    *stat_ez_rej += 1;
                }
                return None;
            }
            let (summary, dirty) = unsafe {
                let (s8_tile, z_packed) = cache.get_depth_tile_msaa_s8_mut(
                    sub_idx,
                    tile_idx,
                    tile_px_x,
                    tile_px_y,
                    depth_interior,
                );
                ds_wave_tile_msaa4_s8(
                    s8_tile,
                    z_packed,
                    tile_px_x,
                    tile_px_y,
                    depth_att.width,
                    depth_att.height,
                    depth_interior,
                    quad_base,
                    pre_live_mask,
                    sample_cov,
                    None,
                    true,
                    stencil_face,
                )
            };
            if dirty {
                cache.mark_depth_dirty(sub_idx);
                if state.track_stencil_dirty {
                    unsafe {
                        self.stencil_dirty.mark_dirty(st_idx, sub_idx);
                    }
                }
            }
            if let Some(t0) = t_es {
                crate::stats::STATS
                    .worker_ds_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            pre_live_mask = summary.surviving_mask;
            if pre_live_mask == 0 {
                if stats_on {
                    *stat_ez_rej += 1;
                }
                return None;
            }
            w_exec_eff = expand_to_quad_exec(pre_live_mask);
            early_stencil_done = true;
        }

        // Vulkan §26.1: `OpExecutionMode EarlyFragmentTests` runs per-sample MSAA depth/stencil
        // tests, DS buffer updates, and occlusion queries BEFORE the fragment shader.
        let mut early_ds_done = false;
        let mut early_depth_write_info: Option<(f32, f32, u32)> = None;
        if fs_early_frag_tests && !early_stencil_done && state.ds_wave_fn.is_some() {
            let t_ds_early = if stats_on {
                Some(std::time::Instant::now())
            } else {
                None
            };
            let out_depth_slice: &[f32; 64] = unsafe { &*(out_depth_ptr as *const [f32; 64]) };
            let summary = self.run_ds_wave_msaa4(
                &env,
                cache,
                pre_live_mask,
                sample_cov,
                out_depth_slice,
                None,
                false,
                early_z_passed,
                false,
                false,
            );
            if summary.wrote_any_depth {
                early_depth_write_info = Some((
                    summary.written_z_min,
                    summary.written_z_max,
                    summary.written_depth_count,
                ));
            }
            if let Some(t0) = t_ds_early {
                crate::stats::STATS
                    .worker_ds_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                if summary.surviving_mask != 0 {
                    *stat_ds_surv += 1;
                }
            }
            pre_live_mask = summary.surviving_mask;
            if pre_live_mask != 0 && !state.occlusion_query_counter.is_null() {
                unsafe {
                    add_msaa4_occlusion_samples(
                        state.occlusion_query_counter,
                        pre_live_mask,
                        base_lane,
                        sample_cov,
                        valid_sample_mask,
                    );
                }
            }
            if pre_live_mask == 0 {
                return early_depth_write_info;
            }
            w_exec_eff = expand_to_quad_exec(pre_live_mask);
            early_ds_done = true;
        }

        let skip_ds_after_fs = early_stencil_done
            || early_ds_done
            || state.ds_wave_fn.is_none()
            || (early_z_passed
                && !state.depth_write_enable
                && !state.stencil_test_enable
                && hiz_res != HiZResult::TrivialReject
                && state.depth_compare_op != sys::VK_COMPARE_OP_NEVER);
        // When the FS does not write gl_FragDepth, MSAA depth is evaluated directly at each
        // sample position in `ds_wave_tile_msaa4`, so skip redundant FS `out_depth` stores!
        let fs_flags = if skip_ds_after_fs || !fs_writes_depth {
            FS_FLAG_SKIP_DEPTH
        } else {
            0
        };

        // --------------------------------------------------------------------
        // Path A: Sample-Rate Shading (repeat covered quads for s = 0..4)
        // --------------------------------------------------------------------
        if per_sample_shading {
            let fs = pipe.fs.as_ref().unwrap();
            let orig_cov = *sample_cov;
            let mut total_wrote_depth = false;
            let mut total_z_min = f32::INFINITY;
            let mut total_z_max = f32::NEG_INFINITY;
            let mut total_write_cnt = 0u32;

            for s in 0..n_samples {
                let s_bit = 1u8 << s;
                let mut s_live = 0u64;
                let mut s_exec = 0u64;
                let mut pass_cov = [0u8; 64];
                let mut m = pre_live_mask;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let tlane = base_lane + lane;
                    if tlane < 64 && (sample_cov[tlane] & s_bit) != 0 {
                        s_live |= 1u64 << lane;
                        s_exec |= 0xFu64 << (lane & !3);
                        pass_cov[tlane] = s_bit;
                    }
                }
                if s_live == 0 {
                    continue;
                }

                unsafe {
                    clear_unwritten_fs_colors(fs, state, color_count, out_color_ptr);
                }

                let (sx, sy) = o[s];
                let mut sm_in_buf = [0u32; 64];
                let sm_in_ptr = if fs_uses_sample_mask_in {
                    for lane in 0..ww {
                        sm_in_buf[lane] = if ((s_live >> lane) & 1) != 0 {
                            1u32 << s
                        } else {
                            0
                        };
                    }
                    sm_in_buf.as_ptr()
                } else {
                    core::ptr::null()
                };
                let mut sm_out_buf = [u32::MAX; 64];
                let sm_out_ptr = if fs_writes_sample_mask {
                    sm_out_buf.as_mut_ptr()
                } else {
                    core::ptr::null_mut()
                };
                let mut sref_out_buf = [0u32; 64];
                let sref_out_ptr = if fs_writes_stencil_ref {
                    sref_out_buf.as_mut_ptr()
                } else {
                    core::ptr::null_mut()
                };
                let mut c_dx_buf = [0.0f32; 64];
                let mut c_dy_buf = [0.0f32; 64];
                let (c_dx_ptr, c_dy_ptr) = if fs_uses_centroid {
                    for lane in 0..ww {
                        let tlane = base_lane + lane;
                        let cov = if tlane < 64 {
                            orig_cov[tlane] & valid_sample_mask
                        } else {
                            0
                        };
                        let (cx, cy) = state.sample_locations.centroid_offset_f32(cov);
                        c_dx_buf[lane] = cx - sx;
                        c_dy_buf[lane] = cy - sy;
                    }
                    (c_dx_buf.as_ptr(), c_dy_buf.as_ptr())
                } else {
                    (core::ptr::null(), core::ptr::null())
                };

                let t_fs = if stats_on {
                    *stat_fs_ran += 1;
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                if !state.fs_invocations_counter.is_null() {
                    unsafe {
                        (*state.fs_invocations_counter)
                            .fetch_add(s_live.count_ones() as u64, Ordering::Relaxed);
                    }
                }
                let mut ctx = build_fs_wave_ctx(
                    state,
                    pipe,
                    tri,
                    tile_px_x,
                    tile_px_y,
                    quad_base,
                    s_exec,
                    s_live,
                    out_color_ptr,
                    out_depth_ptr,
                    fs_flags,
                    s as u32,
                    sx,
                    sy,
                    sample_locs_xy,
                    sm_in_ptr,
                    sm_out_ptr,
                    sref_out_ptr,
                    c_dx_ptr,
                    c_dy_ptr,
                );
                unsafe {
                    (fs.entry_fn)(&mut ctx);
                }
                if let Some(t0) = t_fs {
                    crate::stats::STATS
                        .worker_fs_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                if kill == crate::stats::KillStage::AfterFs {
                    continue;
                }

                let mut live = ctx.live_mask;
                if live != s_live {
                    let mut killed = s_live & !live;
                    while killed != 0 {
                        let lane = killed.trailing_zeros() as usize;
                        killed &= killed - 1;
                        let tlane = base_lane + lane;
                        if tlane < 64 {
                            pass_cov[tlane] = 0;
                        }
                    }
                }
                if state.alpha_to_coverage_enable && live != 0 {
                    let mut km = live;
                    let mut next = 0u64;
                    while km != 0 {
                        let lane = km.trailing_zeros() as usize;
                        km &= km - 1;
                        let tlane = base_lane + lane;
                        let a = unsafe { *out_color_ptr.add(192 + lane) };
                        if (alpha_to_coverage_mask(a, n_samples) & s_bit) != 0 {
                            next |= 1u64 << lane;
                        } else if tlane < 64 {
                            pass_cov[tlane] = 0;
                        }
                    }
                    live = next;
                }
                if fs_writes_sample_mask && live != 0 {
                    let mut km = live;
                    let mut next = 0u64;
                    while km != 0 {
                        let lane = km.trailing_zeros() as usize;
                        km &= km - 1;
                        let tlane = base_lane + lane;
                        if (sm_out_buf[lane] & (1u32 << s)) != 0 {
                            next |= 1u64 << lane;
                        } else if tlane < 64 {
                            pass_cov[tlane] = 0;
                        }
                    }
                    live = next;
                }
                if live == 0 {
                    continue;
                }
                if state.depth_bounds.enable && !early_ds_done && !early_depth_bounds_done {
                    live = unsafe {
                        self.filter_depth_bounds_msaa4(
                            cache,
                            use_depth_cache,
                            state,
                            sub_idx,
                            tile_idx,
                            tile_px_x,
                            tile_px_y,
                            depth_interior,
                            quad_base,
                            live,
                            &mut pass_cov,
                        )
                    };
                    if live == 0 {
                        continue;
                    }
                }
                if fs_writes_depth && !skip_ds_after_fs && tri.z_clamp_min.is_finite() {
                    unsafe {
                        clamp_frag_depth_lanes(tri, live, out_depth_ptr);
                    }
                }

                let t_ds = if stats_on {
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                let surv = if skip_ds_after_fs {
                    live
                } else {
                    let out_depth_slice: &[f32; 64] =
                        unsafe { &*(out_depth_ptr as *const [f32; 64]) };
                    let out_sref_opt = if fs_writes_stencil_ref {
                        Some(&sref_out_buf)
                    } else {
                        None
                    };
                    let summary = self.run_ds_wave_msaa4(
                        &env,
                        cache,
                        live,
                        &mut pass_cov,
                        out_depth_slice,
                        out_sref_opt,
                        fs_writes_depth,
                        early_z_passed,
                        false,
                        true,
                    );
                    if summary.wrote_any_depth {
                        total_wrote_depth = true;
                        total_z_min = total_z_min.min(summary.written_z_min);
                        total_z_max = total_z_max.max(summary.written_z_max);
                        total_write_cnt += summary.written_depth_count;
                    }
                    summary.surviving_mask
                };
                if let Some(t0) = t_ds {
                    crate::stats::STATS
                        .worker_ds_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    if surv != 0 {
                        *stat_ds_surv += 1;
                    }
                }

                if !early_ds_done && surv != 0 && !state.occlusion_query_counter.is_null() {
                    unsafe {
                        (*state.occlusion_query_counter)
                            .fetch_add(surv.count_ones() as u64, Ordering::Relaxed);
                    }
                }

                if kill != crate::stats::KillStage::AfterDs && surv != 0 {
                    self.run_color_rop_msaa4(&env, cache, surv, &pass_cov, false);
                }
            }

            return if total_wrote_depth {
                Some((total_z_min, total_z_max, total_write_cnt))
            } else {
                early_depth_write_info
            };
        }

        // --------------------------------------------------------------------
        // Path B: Pixel-Rate 4× MSAA (single FS pass per wave; interior stays packed!)
        // --------------------------------------------------------------------
        if !skip_fs_no_color_output {
            if let Some(ref fs) = pipe.fs {
                unsafe {
                    clear_unwritten_fs_colors(fs, state, color_count, out_color_ptr);
                }
            }
        }

        let mut sm_in_buf = [0u32; 64];
        let sm_in_ptr = if fs_uses_sample_mask_in {
            for lane in 0..ww {
                let tlane = base_lane + lane;
                sm_in_buf[lane] = if ((pre_live_mask >> lane) & 1) != 0 && tlane < 64 {
                    (sample_cov[tlane] & valid_sample_mask) as u32
                } else {
                    0
                };
            }
            sm_in_buf.as_ptr()
        } else {
            core::ptr::null()
        };
        let mut sm_out_buf = [u32::MAX; 64];
        let sm_out_ptr = if fs_writes_sample_mask {
            sm_out_buf.as_mut_ptr()
        } else {
            core::ptr::null_mut()
        };
        let mut sref_out_buf = [0u32; 64];
        let sref_out_ptr = if fs_writes_stencil_ref {
            sref_out_buf.as_mut_ptr()
        } else {
            core::ptr::null_mut()
        };
        let mut c_dx_buf = [0.0f32; 64];
        let mut c_dy_buf = [0.0f32; 64];
        let (c_dx_ptr, c_dy_ptr) = if fs_uses_centroid {
            let full_std_interior = !state.sample_locations_custom
                && wave_interior_quads == 0xFFFF
                && pre_live_mask == u64::MAX
                && base_lane == 0
                && ww == 64;
            if full_std_interior {
                (core::ptr::null(), core::ptr::null())
            } else {
                let mut any_nonzero = false;
                for lane in 0..ww {
                    let tlane = base_lane + lane;
                    let cov = if ((pre_live_mask >> lane) & 1) != 0 && tlane < 64 {
                        sample_cov[tlane] & valid_sample_mask
                    } else {
                        0
                    };
                    let (cx, cy) = state.sample_locations.centroid_offset_f32(cov);
                    let dx = cx - 0.5;
                    let dy = cy - 0.5;
                    c_dx_buf[lane] = dx;
                    c_dy_buf[lane] = dy;
                    if dx != 0.0 || dy != 0.0 {
                        any_nonzero = true;
                    }
                }
                if any_nonzero {
                    (c_dx_buf.as_ptr(), c_dy_buf.as_ptr())
                } else {
                    (core::ptr::null(), core::ptr::null())
                }
            }
        } else {
            (core::ptr::null(), core::ptr::null())
        };

        let t_fs = if stats_on && !skip_fs_no_color_output && pipe.fs.is_some() {
            *stat_fs_ran += 1;
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut live_mask = if !skip_fs_no_color_output {
            if let Some(ref fs) = pipe.fs {
                if !state.fs_invocations_counter.is_null() {
                    unsafe {
                        (*state.fs_invocations_counter)
                            .fetch_add(pre_live_mask.count_ones() as u64, Ordering::Relaxed);
                    }
                }
                let mut ctx = build_fs_wave_ctx(
                    state,
                    pipe,
                    tri,
                    tile_px_x,
                    tile_px_y,
                    quad_base,
                    w_exec_eff,
                    pre_live_mask,
                    out_color_ptr,
                    out_depth_ptr,
                    fs_flags,
                    0,
                    0.5,
                    0.5,
                    sample_locs_xy,
                    sm_in_ptr,
                    sm_out_ptr,
                    sref_out_ptr,
                    c_dx_ptr,
                    c_dy_ptr,
                );
                let base_fast_ok = !fs_writes_depth && c_dx_ptr.is_null();
                let entry = select_fs_entry_fn(
                    fs,
                    state,
                    tri,
                    quad_base,
                    w_exec_eff,
                    base_fast_ok,
                    base_fast_ok && fs_flags == FS_FLAG_SKIP_DEPTH,
                );
                unsafe {
                    entry(&mut ctx);
                }
                ctx.live_mask
            } else {
                pre_live_mask
            }
        } else {
            pre_live_mask
        };
        if let Some(t0) = t_fs {
            crate::stats::STATS
                .worker_fs_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if kill == crate::stats::KillStage::AfterFs {
            return None;
        }

        if live_mask != pre_live_mask {
            let mut killed = pre_live_mask & !live_mask;
            while killed != 0 {
                let lane = killed.trailing_zeros() as usize;
                killed &= killed - 1;
                let tlane = base_lane + lane;
                if tlane < 64 {
                    sample_cov[tlane] = 0;
                }
            }
        }
        if state.alpha_to_coverage_enable && pipe.fs.is_some() && live_mask != 0 {
            let mut m = live_mask;
            let mut next = 0u64;
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                let tlane = base_lane + lane;
                if tlane >= 64 {
                    continue;
                }
                let a = unsafe { *out_color_ptr.add(192 + lane) };
                let c =
                    sample_cov[tlane] & alpha_to_coverage_mask(a, n_samples) & valid_sample_mask;
                sample_cov[tlane] = c;
                if c != 0 {
                    next |= 1u64 << lane;
                }
            }
            live_mask = next;
        }
        if fs_writes_sample_mask && live_mask != 0 {
            let mut m = live_mask;
            let mut next = 0u64;
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                let tlane = base_lane + lane;
                if tlane >= 64 {
                    continue;
                }
                let c = sample_cov[tlane] & ((sm_out_buf[lane] as u8) & valid_sample_mask);
                sample_cov[tlane] = c;
                if c != 0 {
                    next |= 1u64 << lane;
                }
            }
            live_mask = next;
        }
        if live_mask == 0 {
            return early_depth_write_info;
        }
        if state.depth_bounds.enable && !early_ds_done && !early_depth_bounds_done {
            live_mask = unsafe {
                self.filter_depth_bounds_msaa4(
                    cache,
                    use_depth_cache,
                    state,
                    sub_idx,
                    tile_idx,
                    tile_px_x,
                    tile_px_y,
                    depth_interior,
                    quad_base,
                    live_mask,
                    sample_cov,
                )
            };
            if live_mask == 0 {
                return early_depth_write_info;
            }
        }
        if fs_writes_depth && !skip_ds_after_fs && tri.z_clamp_min.is_finite() {
            unsafe {
                clamp_frag_depth_lanes(tri, live_mask, out_depth_ptr);
            }
        }

        // Wave-level 4× MSAA Depth/Stencil ROP.
        let t_ds = if stats_on && !skip_ds_after_fs {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut depth_write_info = early_depth_write_info;
        let surviving_mask = if skip_ds_after_fs {
            live_mask
        } else {
            let out_depth_slice: &[f32; 64] = unsafe { &*(out_depth_ptr as *const [f32; 64]) };
            let out_sref_opt = if fs_writes_stencil_ref {
                Some(&sref_out_buf)
            } else {
                None
            };
            let overwrite_all = use_depth_cache
                && depth_interior
                && quad_base == 0
                && live_mask == u64::MAX
                && wave_interior_quads == 0xFFFF
                && !state.alpha_to_coverage_enable
                && !fs_writes_sample_mask
                && (state.sample_mask & 0xF) == 0xF
                && !state.stencil_test_enable
                && state.depth_test_enable
                && state.depth_write_enable
                && (early_z_passed || state.depth_compare_op == sys::VK_COMPARE_OP_ALWAYS)
                && hiz_res != HiZResult::TrivialReject
                && depth_att.format != sys::VK_FORMAT_D24_UNORM_S8_UINT
                && depth_att.format != sys::VK_FORMAT_D32_SFLOAT_S8_UINT
                && all_sample_cov_full(sample_cov);
            let summary = self.run_ds_wave_msaa4(
                &env,
                cache,
                live_mask,
                sample_cov,
                out_depth_slice,
                out_sref_opt,
                fs_writes_depth,
                early_z_passed,
                overwrite_all,
                true,
            );
            if summary.wrote_any_depth {
                depth_write_info = Some((
                    summary.written_z_min,
                    summary.written_z_max,
                    summary.written_depth_count,
                ));
            }
            summary.surviving_mask
        };
        if let Some(t0) = t_ds {
            crate::stats::STATS
                .worker_ds_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if surviving_mask != 0 {
                *stat_ds_surv += 1;
            }
        }

        if !early_ds_done && surviving_mask != 0 && !state.occlusion_query_counter.is_null() {
            unsafe {
                add_msaa4_occlusion_samples(
                    state.occlusion_query_counter,
                    surviving_mask,
                    base_lane,
                    sample_cov,
                    valid_sample_mask,
                );
            }
        }

        // Wave-level 4× MSAA Color ROP writeback across all active MRT attachments.
        if kill != crate::stats::KillStage::AfterDs
            && surviving_mask != 0
            && pipe.fs.is_some()
            && !skip_fs_no_color_output
        {
            self.run_color_rop_msaa4(&env, cache, surviving_mask, sample_cov, true);
        }

        depth_write_info
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn filter_depth_bounds_1x(
        &self,
        cache: &mut SuperTileCache,
        use_depth_cache: bool,
        state: &GraphicsDrawState,
        sub_idx: usize,
        tile_px_x: i32,
        tile_px_y: i32,
        depth_interior: bool,
        quad_base: u32,
        live_mask: u64,
    ) -> u64 {
        let depth_att = state.depth_target;
        if !state.depth_bounds.enable || live_mask == 0 || depth_att.ptr.is_null() {
            return live_mask;
        }
        if use_depth_cache {
            let z_tile_ptr =
                cache.get_depth_tile_ptr_mut(sub_idx, tile_px_x, tile_px_y, depth_interior, false);
            apply_depth_bounds_tile_1x(
                z_tile_ptr,
                depth_att.format,
                tile_px_x,
                tile_px_y,
                depth_att.width,
                depth_att.height,
                depth_interior,
                quad_base,
                live_mask,
                state.depth_bounds,
            )
        } else {
            apply_depth_bounds_attachment_1x(
                &depth_att,
                tile_px_x,
                tile_px_y,
                quad_base,
                live_mask,
                state.depth_bounds,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn filter_depth_bounds_msaa4(
        &self,
        cache: &mut SuperTileCache,
        use_depth_cache: bool,
        state: &GraphicsDrawState,
        sub_idx: usize,
        tile_idx: usize,
        tile_px_x: i32,
        tile_px_y: i32,
        depth_interior: bool,
        quad_base: u32,
        live_mask: u64,
        sample_cov: &mut [u8; 64],
    ) -> u64 {
        let depth_att = state.depth_target;
        if !state.depth_bounds.enable || live_mask == 0 || depth_att.ptr.is_null() {
            return live_mask;
        }
        if use_depth_cache && depth_att.format != sys::VK_FORMAT_S8_UINT {
            let (z_tile, _z_s8, z_packed) = cache.get_depth_tile_msaa_mut(
                sub_idx,
                tile_idx,
                tile_px_x,
                tile_px_y,
                depth_interior,
                false,
            );
            apply_depth_bounds_tile_msaa4(
                z_tile,
                *z_packed,
                depth_att.format,
                tile_px_x,
                tile_px_y,
                depth_att.width,
                depth_att.height,
                depth_interior,
                quad_base,
                live_mask,
                sample_cov,
                state.depth_bounds,
            )
        } else {
            apply_depth_bounds_attachment_msaa4(
                &depth_att,
                tile_px_x,
                tile_px_y,
                quad_base,
                live_mask,
                sample_cov,
                state.depth_bounds,
            )
        }
    }
}
