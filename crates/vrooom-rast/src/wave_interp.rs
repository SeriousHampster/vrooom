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

//! Native-width portable `fearless_simd` wave-level perspective barycentric & smooth varying
//! evaluator for 64-lane (8×8 Z-order) fragment waves.

use fearless_simd::{f32x4, prelude::*};

use crate::{define_simd_dispatch, TriangleSetup, MAX_VARYING_SCALARS, Z_ORDER_QUAD_OFFSETS};

/// Destination descriptor for one smooth fragment varying scalar slot evaluated across a
/// 64-lane Z-order wave (`dst` points to a 64-element `f32` buffer).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct WaveVaryingDst {
    pub dst: *mut f32,
    pub slot: u32,
    pub _pad: u32,
}

const fn build_z_lane_offsets() -> ([f32; 64], [f32; 64]) {
    let mut dx = [0.0f32; 64];
    let mut dy = [0.0f32; 64];
    let mut q = 0usize;
    while q < 16 {
        let (qx, qy) = Z_ORDER_QUAD_OFFSETS[q];
        let base = q * 4;
        dx[base] = qx as f32;
        dy[base] = qy as f32;
        dx[base + 1] = (qx + 1) as f32;
        dy[base + 1] = qy as f32;
        dx[base + 2] = qx as f32;
        dy[base + 2] = (qy + 1) as f32;
        dx[base + 3] = (qx + 1) as f32;
        dy[base + 3] = (qy + 1) as f32;
        q += 1;
    }
    (dx, dy)
}

const Z_LANE_XY: ([f32; 64], [f32; 64]) = build_z_lane_offsets();
const Z_LANE_DX: [f32; 64] = Z_LANE_XY.0;
const Z_LANE_DY: [f32; 64] = Z_LANE_XY.1;

/// Compact 4-wide (single 2×2 quad) perspective evaluator kept out of the 8-wide loop's
/// register allocation so AVX2 keeps all perspective constants in YMM registers with zero spills.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_quad4_persp<S: Simd, const N: usize>(
    simd: S,
    t: &TriangleSetup,
    dx_org: f32,
    dy_org: f32,
    off: usize,
    ptrs: &[*mut f32; N],
    p0: &[f32; N],
    p10: &[f32; N],
    p20: &[f32; N],
) {
    let lx = f32x4::from_slice(simd, &Z_LANE_DX[off..off + 4]);
    let ly = f32x4::from_slice(simd, &Z_LANE_DY[off..off + 4]);
    let dx = f32x4::splat(simd, dx_org) + lx;
    let dy = f32x4::splat(simd, dy_org) + ly;
    let b1 = dy.mul_add(f32x4::splat(simd, t.db1_dy), dx * f32x4::splat(simd, t.db1_dx));
    let b2 = dy.mul_add(f32x4::splat(simd, t.db2_dy), dx * f32x4::splat(simd, t.db2_dx));
    let q = b2.mul_add(
        f32x4::splat(simd, t.q2 - t.q0),
        b1.mul_add(f32x4::splat(simd, t.q1 - t.q0), f32x4::splat(simd, t.q0)),
    );
    let one4 = f32x4::splat(simd, 1.0);
    let tiny = q.abs().simd_lt(f32x4::splat(simd, 1e-20));
    let inv_q = one4 / tiny.select(one4, q);
    let pi = (b1 * f32x4::splat(simd, t.q1)) * inv_q;
    let pj = (b2 * f32x4::splat(simd, t.q2)) * inv_q;
    for k in 0..N {
        let v = pj.mul_add(
            f32x4::splat(simd, p20[k]),
            pi.mul_add(f32x4::splat(simd, p10[k]), f32x4::splat(simd, p0[k])),
        );
        v.store_slice(core::slice::from_raw_parts_mut(ptrs[k].add(off), 4));
    }
}

/// Spill-free native-width perspective evaluator for the hot 3D case (`!affine && !write_bary`).
#[inline(always)]
unsafe fn eval_persp_fixed<S: Simd, const N: usize>(
    simd: S,
    t: &TriangleSetup,
    dx_org: f32,
    dy_org: f32,
    qmask: u16,
    dsts: *const WaveVaryingDst,
) {
    let mut ptrs = [core::ptr::null_mut::<f32>(); N];
    let mut p0 = [0.0f32; N];
    let mut p10 = [0.0f32; N];
    let mut p20 = [0.0f32; N];
    for k in 0..N {
        let d = *dsts.add(k);
        let s = (d.slot as usize).min(MAX_VARYING_SCALARS - 1);
        ptrs[k] = d.dst;
        let v = t.varyings[s];
        p0[k] = v[0];
        p10[k] = v[1];
        p20[k] = v[2];
    }

    let w = S::f32s::LEN;
    let qpv = w >> 2;
    let full = ((1u32 << qpv) - 1) as u16;

    let dx_org_v = S::f32s::splat(simd, dx_org);
    let dy_org_v = S::f32s::splat(simd, dy_org);
    let db1_dx_v = S::f32s::splat(simd, t.db1_dx);
    let db1_dy_v = S::f32s::splat(simd, t.db1_dy);
    let db2_dx_v = S::f32s::splat(simd, t.db2_dx);
    let db2_dy_v = S::f32s::splat(simd, t.db2_dy);
    let dq10_v = S::f32s::splat(simd, t.q1 - t.q0);
    let dq20_v = S::f32s::splat(simd, t.q2 - t.q0);
    let q0_v = S::f32s::splat(simd, t.q0);
    let q1_v = S::f32s::splat(simd, t.q1);
    let q2_v = S::f32s::splat(simd, t.q2);
    let eps_v = S::f32s::splat(simd, 1e-20);
    let one_v = S::f32s::splat(simd, 1.0);

    let mut base = 0usize;
    let mut rem = qmask;
    while rem != 0 {
        let bits = rem & full;
        rem >>= qpv;
        if bits == full {
            let lx = S::f32s::from_slice(simd, &Z_LANE_DX[base..base + w]);
            let ly = S::f32s::from_slice(simd, &Z_LANE_DY[base..base + w]);
            let dx = dx_org_v + lx;
            let dy = dy_org_v + ly;
            let b1 = dy.mul_add(db1_dy_v, dx * db1_dx_v);
            let b2 = dy.mul_add(db2_dy_v, dx * db2_dx_v);
            let q = b2.mul_add(dq20_v, b1.mul_add(dq10_v, q0_v));
            let tiny = q.abs().simd_lt(eps_v);
            let inv_q = one_v / tiny.select(one_v, q);
            let pi = (b1 * q1_v) * inv_q;
            let pj = (b2 * q2_v) * inv_q;
            for k in 0..N {
                let v = pj.mul_add(
                    S::f32s::splat(simd, p20[k]),
                    pi.mul_add(S::f32s::splat(simd, p10[k]), S::f32s::splat(simd, p0[k])),
                );
                v.store_slice(core::slice::from_raw_parts_mut(ptrs[k].add(base), w));
            }
        } else if bits != 0 {
            let mut qb = bits;
            while qb != 0 {
                let q_rel = qb.trailing_zeros() as usize;
                qb &= qb - 1;
                eval_quad4_persp::<S, N>(
                    simd,
                    t,
                    dx_org,
                    dy_org,
                    base + q_rel * 4,
                    &ptrs,
                    &p0,
                    &p10,
                    &p20,
                );
            }
        }
        base += w;
    }
}

/// General fallback handling affine triangles, explicit `(out_pi, out_pj)` output, and
/// arbitrary varying counts `num_slots` without bloating the hot AVX2 L1i footprint.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_general_slots<S: Simd>(
    simd: S,
    t: &TriangleSetup,
    dx_org: f32,
    dy_org: f32,
    qmask: u16,
    is_affine: bool,
    out_pi: *mut f32,
    out_pj: *mut f32,
    dsts: *const WaveVaryingDst,
    num_slots: usize,
) {
    let write_bary = !out_pi.is_null() && !out_pj.is_null();
    let w = S::f32s::LEN;
    let qpv = w >> 2;
    let full = ((1u32 << qpv) - 1) as u16;

    let dx_org_v = S::f32s::splat(simd, dx_org);
    let dy_org_v = S::f32s::splat(simd, dy_org);
    let db1_dx_v = S::f32s::splat(simd, t.db1_dx);
    let db1_dy_v = S::f32s::splat(simd, t.db1_dy);
    let db2_dx_v = S::f32s::splat(simd, t.db2_dx);
    let db2_dy_v = S::f32s::splat(simd, t.db2_dy);
    let q0_v = S::f32s::splat(simd, t.q0);
    let q1_v = S::f32s::splat(simd, t.q1);
    let q2_v = S::f32s::splat(simd, t.q2);
    let dq10_v = S::f32s::splat(simd, t.q1 - t.q0);
    let dq20_v = S::f32s::splat(simd, t.q2 - t.q0);
    let eps_v = S::f32s::splat(simd, 1e-20);
    let one_v = S::f32s::splat(simd, 1.0);

    let mut base = 0usize;
    let mut rem = qmask;
    while rem != 0 {
        let bits = rem & full;
        rem >>= qpv;
        if bits == full {
            let lx = S::f32s::from_slice(simd, &Z_LANE_DX[base..base + w]);
            let ly = S::f32s::from_slice(simd, &Z_LANE_DY[base..base + w]);
            let dx = dx_org_v + lx;
            let dy = dy_org_v + ly;
            let b1 = dy.mul_add(db1_dy_v, dx * db1_dx_v);
            let b2 = dy.mul_add(db2_dy_v, dx * db2_dx_v);
            let (pi, pj) = if is_affine {
                (b1, b2)
            } else {
                let q = b2.mul_add(dq20_v, b1.mul_add(dq10_v, q0_v));
                let tiny = q.abs().simd_lt(eps_v);
                let inv_q = one_v / tiny.select(one_v, q);
                ((b1 * q1_v) * inv_q, (b2 * q2_v) * inv_q)
            };
            if write_bary {
                pi.store_slice(core::slice::from_raw_parts_mut(out_pi.add(base), w));
                pj.store_slice(core::slice::from_raw_parts_mut(out_pj.add(base), w));
            }
            for k in 0..num_slots {
                let d = *dsts.add(k);
                let s = (d.slot as usize).min(MAX_VARYING_SCALARS - 1);
                let sv = t.varyings[s];
                let v = pj.mul_add(
                    S::f32s::splat(simd, sv[2]),
                    pi.mul_add(S::f32s::splat(simd, sv[1]), S::f32s::splat(simd, sv[0])),
                );
                v.store_slice(core::slice::from_raw_parts_mut(d.dst.add(base), w));
            }
        } else if bits != 0 {
            let mut qb = bits;
            while qb != 0 {
                let q_rel = qb.trailing_zeros() as usize;
                qb &= qb - 1;
                let off = base + q_rel * 4;
                let lx = f32x4::from_slice(simd, &Z_LANE_DX[off..off + 4]);
                let ly = f32x4::from_slice(simd, &Z_LANE_DY[off..off + 4]);
                let dx = f32x4::splat(simd, dx_org) + lx;
                let dy = f32x4::splat(simd, dy_org) + ly;
                let b1 = dy.mul_add(
                    f32x4::splat(simd, t.db1_dy),
                    dx * f32x4::splat(simd, t.db1_dx),
                );
                let b2 = dy.mul_add(
                    f32x4::splat(simd, t.db2_dy),
                    dx * f32x4::splat(simd, t.db2_dx),
                );
                let (pi, pj) = if is_affine {
                    (b1, b2)
                } else {
                    let q = b2.mul_add(
                        f32x4::splat(simd, t.q2 - t.q0),
                        b1.mul_add(f32x4::splat(simd, t.q1 - t.q0), f32x4::splat(simd, t.q0)),
                    );
                    let one4 = f32x4::splat(simd, 1.0);
                    let tiny = q.abs().simd_lt(f32x4::splat(simd, 1e-20));
                    let inv_q = one4 / tiny.select(one4, q);
                    ((b1 * f32x4::splat(simd, t.q1)) * inv_q, (b2 * f32x4::splat(simd, t.q2)) * inv_q)
                };
                if write_bary {
                    pi.store_slice(core::slice::from_raw_parts_mut(out_pi.add(off), 4));
                    pj.store_slice(core::slice::from_raw_parts_mut(out_pj.add(off), 4));
                }
                for k in 0..num_slots {
                    let d = *dsts.add(k);
                    let s = (d.slot as usize).min(MAX_VARYING_SCALARS - 1);
                    let sv = t.varyings[s];
                    let v = pj.mul_add(
                        f32x4::splat(simd, sv[2]),
                        pi.mul_add(f32x4::splat(simd, sv[1]), f32x4::splat(simd, sv[0])),
                    );
                    v.store_slice(core::slice::from_raw_parts_mut(d.dst.add(off), 4));
                }
            }
        }
        base += w;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_wave_persp_varyings_simd<S: Simd>(
    simd: S,
    tri: *const TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    active_qmask: u32,
    out_pi: *mut f32,
    out_pj: *mut f32,
    dsts: *const WaveVaryingDst,
    num_slots: u32,
) {
    let qmask = (active_qmask & 0xFFFF) as u16;
    if qmask == 0 || tri.is_null() {
        return;
    }
    let t = &*tri;
    let dx_org = ((tile_px_x as f32) + 0.5) - t.x0;
    let dy_org = ((tile_px_y as f32) + 0.5) - t.y0;
    let is_affine = t.q1 == t.q0 && t.q2 == t.q0 && t.q0.abs() >= 1e-20;
    let write_bary = !out_pi.is_null() && !out_pj.is_null();
    let n = num_slots as usize;

    if !is_affine && !write_bary {
        match n {
            2 => {
                eval_persp_fixed::<S, 2>(simd, t, dx_org, dy_org, qmask, dsts);
                return;
            }
            4 => {
                eval_persp_fixed::<S, 4>(simd, t, dx_org, dy_org, qmask, dsts);
                return;
            }
            6 => {
                eval_persp_fixed::<S, 6>(simd, t, dx_org, dy_org, qmask, dsts);
                return;
            }
            8 => {
                eval_persp_fixed::<S, 8>(simd, t, dx_org, dy_org, qmask, dsts);
                return;
            }
            _ => {}
        }
    }
    eval_general_slots(
        simd, t, dx_org, dy_org, qmask, is_affine, out_pi, out_pj, dsts, n,
    );
}

define_simd_dispatch! {
    unsafe fn eval_wave_persp_varyings_dispatch(
        tri: *const TriangleSetup,
        tile_px_x: i32,
        tile_px_y: i32,
        active_qmask: u32,
        out_pi: *mut f32,
        out_pj: *mut f32,
        dsts: *const WaveVaryingDst,
        num_slots: u32,
    ) => eval_wave_persp_varyings_simd
}

/// Evaluate perspective-correct (or affine when `q0 == q1 == q2 && |q0| >= 1e-20`)
/// barycentrics and `num_slots` smooth varyings across all active 2×2 quads (`active_qmask`)
/// of a 64-lane Z-order fragment wave (`quad_base == 0`, pixel center `(0.5, 0.5)`).
pub unsafe extern "C" fn eval_wave_persp_varyings(
    tri: *const TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    active_qmask: u32,
    out_pi: *mut f32,
    out_pj: *mut f32,
    dsts: *const WaveVaryingDst,
    num_slots: u32,
) {
    eval_wave_persp_varyings_dispatch(
        tri,
        tile_px_x,
        tile_px_y,
        active_qmask,
        out_pi,
        out_pj,
        dsts,
        num_slots,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_eval(
        t: &TriangleSetup,
        tile_px_x: i32,
        tile_px_y: i32,
        lane: usize,
        slot: usize,
    ) -> (f32, f32, f32) {
        let px = (tile_px_x as f32) + 0.5 + Z_LANE_DX[lane];
        let py = (tile_px_y as f32) + 0.5 + Z_LANE_DY[lane];
        let dx = px - t.x0;
        let dy = py - t.y0;
        let b1 = dx * t.db1_dx + dy * t.db1_dy;
        let b2 = dx * t.db2_dx + dy * t.db2_dy;
        let is_affine = t.q1 == t.q0 && t.q2 == t.q0 && t.q0.abs() >= 1e-20;
        let (pi, pj) = if is_affine {
            (b1, b2)
        } else {
            let q = t.q0 + b1 * (t.q1 - t.q0) + b2 * (t.q2 - t.q0);
            let safe_q = if q.abs() < 1e-20 { 1.0 } else { q };
            let inv_q = 1.0 / safe_q;
            ((b1 * t.q1) * inv_q, (b2 * t.q2) * inv_q)
        };
        let sv = t.varyings[slot];
        (pi, pj, sv[0] + pi * sv[1] + pj * sv[2])
    }

    #[test]
    fn wave_persp_varyings_matches_scalar_all_masks_and_counts() {
        let mut t = TriangleSetup::default();
        t.x0 = 13.0;
        t.y0 = 7.0;
        t.q0 = 0.85;
        t.q1 = 0.42;
        t.q2 = 1.17;
        t.db1_dx = 0.013;
        t.db1_dy = -0.004;
        t.db2_dx = 0.005;
        t.db2_dy = 0.019;
        for s in 0..12usize {
            t.varyings[s] = [
                (s as f32) * 0.25 - 1.0,
                0.7 - (s as f32) * 0.09,
                -0.3 + (s as f32) * 0.11,
            ];
        }

        for &affine in &[false, true] {
            if affine {
                t.q1 = t.q0;
                t.q2 = t.q0;
            } else {
                t.q1 = 0.42;
                t.q2 = 1.17;
            }
            for &qmask in &[0xFFFFu32, 0x0001, 0x8000, 0x5555, 0xAAAA, 0x1234, 0x0003] {
                for &n in &[0usize, 1, 2, 4, 6, 8, 10] {
                    for &write_bary in &[false, true] {
                        let mut out_pi = [-999.0f32; 64];
                        let mut out_pj = [-999.0f32; 64];
                        let mut bufs = vec![[-999.0f32; 64]; n];
                        let dsts: Vec<WaveVaryingDst> = (0..n)
                            .map(|k| WaveVaryingDst {
                                dst: bufs[k].as_mut_ptr(),
                                slot: k as u32,
                                _pad: 0,
                            })
                            .collect();
                        unsafe {
                            eval_wave_persp_varyings(
                                &t,
                                24,
                                40,
                                qmask,
                                if write_bary {
                                    out_pi.as_mut_ptr()
                                } else {
                                    core::ptr::null_mut()
                                },
                                if write_bary {
                                    out_pj.as_mut_ptr()
                                } else {
                                    core::ptr::null_mut()
                                },
                                dsts.as_ptr(),
                                n as u32,
                            );
                        }
                        for q in 0..16usize {
                            let active = ((qmask >> q) & 1) != 0;
                            for l in 0..4usize {
                                let lane = q * 4 + l;
                                if !active {
                                    assert_eq!(out_pi[lane], -999.0);
                                    assert_eq!(out_pj[lane], -999.0);
                                    for k in 0..n {
                                        assert_eq!(bufs[k][lane], -999.0);
                                    }
                                } else {
                                    let (epi, epj, _) = scalar_eval(&t, 24, 40, lane, 0);
                                    if write_bary {
                                        assert!((out_pi[lane] - epi).abs() < 1e-6);
                                        assert!((out_pj[lane] - epj).abs() < 1e-6);
                                    }
                                    for k in 0..n {
                                        let (_, _, ev) = scalar_eval(&t, 24, 40, lane, k);
                                        assert!(
                                            (bufs[k][lane] - ev).abs() < 1e-5,
                                            "affine={affine} wb={write_bary} qmask={qmask:#x} n={n} k={k} lane={lane}: got {} exp {}",
                                            bufs[k][lane],
                                            ev
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
