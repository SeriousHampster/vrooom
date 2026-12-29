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

//! Quad derivatives, SIMD transcendentals, lane math helpers, GLSL.std.450 (`emit_ext_inst`),
//! and primary SPIR-V instruction dispatch (`emit_inst`).
//!
//! ## Sections
//! - `emit_quad_deriv` / `try_const_uniform_f32`: 2×2 quad finite differences and uniform constant extraction.
//! - `emit_simd_sin_cos` / `emit_simd_exp2` / `emit_simd_log2` / `emit_simd_pow`: Inline 4-lane SIMD transcendentals.
//! - `emit_lane_*` / `emit_det3` / `emit_cof4` / `emit_safe_idiv` / `emit_shift`: Scalar lane fallbacks, matrix helpers, integer width normalization.
//! - `map_unary` / `map_binary`: Component-wise vector/scalar lifting helpers.
//! - `emit_ext_inst`: GLSL.std.450 extended instruction lowering.
//! - `emit_inst`: Primary SPIR-V ALU, conversion, composite, bitfield, and control-flow dispatch.

use super::*;

impl<'a> WaveLowerer<'a> {
    pub(super) fn emit_quad_deriv(&mut self, v: Value, is_y: bool) -> Value {
        let (hi_bytes, lo_bytes): ([u8; 16], [u8; 16]) = if !is_y {
            // dFdx: [l1-l0, l1-l0, l3-l2, l3-l2]
            (
                [4, 5, 6, 7, 4, 5, 6, 7, 12, 13, 14, 15, 12, 13, 14, 15],
                [0, 1, 2, 3, 0, 1, 2, 3, 8, 9, 10, 11, 8, 9, 10, 11],
            )
        } else {
            // dFdy: [l2-l0, l3-l1, l2-l0, l3-l1]
            (
                [8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15],
                [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7],
            )
        };
        let hi_imm = self
            .fb
            .func
            .dfg
            .immediates
            .push(ConstantData::from(hi_bytes.as_slice()));
        let lo_imm = self
            .fb
            .func
            .dfg
            .immediates
            .push(ConstantData::from(lo_bytes.as_slice()));
        let le = MemFlagsData::new().with_endianness(cranelift_codegen::ir::Endianness::Little);
        let raw = self.fb.ins().bitcast(types::I8X16, le, v);
        let hi_b = self.fb.ins().shuffle(raw, raw, hi_imm);
        let lo_b = self.fb.ins().shuffle(raw, raw, lo_imm);
        let hi = self.fb.ins().bitcast(types::F32X4, le, hi_b);
        let lo = self.fb.ins().bitcast(types::F32X4, le, lo_b);
        self.fb.ins().fsub(hi, lo)
    }

    /// Try to extract a compile-time uniform `f32` scalar constant from a SPIR-V ID
    /// (works for both `OpConstant` scalar and uniform `OpConstantComposite` vectors).
    pub(super) fn try_const_uniform_f32(&self, id: u32) -> Option<f32> {
        match self.spv.consts.get(&id)? {
            SpirvConst::Scalar { ty_id, bits } => match self.spv.types.get(ty_id) {
                Some(SpirvType::Float { width: 32 }) => Some(f32::from_bits(*bits as u32)),
                Some(SpirvType::Float { width: 16 }) => Some(f16_to_f32_bits(*bits as u16)),
                _ => None,
            },
            SpirvConst::Composite { constituents, .. } => {
                let first = self.try_const_uniform_f32(*constituents.first()?)?;
                for &cid in &constituents[1..] {
                    if self.try_const_uniform_f32(cid)? != first {
                        return None;
                    }
                }
                Some(first)
            }
            _ => None,
        }
    }

    /// Inline 4-lane SIMD `sin(x)` or `cos(x)` in Cranelift IR (zero FFI calls, < 1e-7 accuracy).
    /// Uses Cody-Waite 2-part range reduction to `[-pi/4, pi/4]` + Cephes minimax polynomials.
    pub(super) fn emit_simd_sin_cos(&mut self, x: Value, is_cos: bool) -> Value {
        let cur_blk = self.fb.current_block();
        if let Some(blk) = cur_blk {
            if let Some(&(s_cached, c_cached)) = self.sincos_cache.get(&(blk, x)) {
                return if is_cos { c_cached } else { s_cached };
            }
        }
        let inv_pi_2 = self.splat_f32(core::f32::consts::FRAC_2_PI);
        let scaled = self.fb.ins().fmul(x, inv_pi_2);
        // IEEE round-to-nearest magic bias (1.5 * 2^23 = 0x4B40_0000): replaces `vroundps` +
        // saturating `fcvt_to_sint_sat` (~11 insns) with `vaddps` + `vsubps` (low 2 bits exact).
        let magic = self.splat_f32(12_582_912.0);
        let rounded = self.fb.ins().fadd(scaled, magic);
        let k_f = self.fb.ins().fsub(rounded, magic);
        let k_i = self
            .fb
            .ins()
            .bitcast(types::I32X4, MemFlagsData::new(), rounded);

        // Cody-Waite split of -pi/2 so FMA preserves accuracy across large angles.
        let neg_pi2_hi = self.splat_f32(-f32::from_bits(0x3FC9_0FDA));
        let neg_pi2_lo = self.splat_f32(-f32::from_bits(0x33A2_2168));
        let r0 = self.fast_fma(k_f, neg_pi2_hi, x);
        let r = self.fast_fma(k_f, neg_pi2_lo, r0);
        let r2 = self.fb.ins().fmul(r, r);

        // sin(r) ≈ r + r^3 * (-1/6 + r^2 * (1/120 + r^2 * (-1/5040)))
        let s3 = self.splat_f32(-1.9515295891e-4);
        let s2 = self.splat_f32(8.3321608736e-3);
        let s1 = self.splat_f32(-1.6666654611e-1);
        let sp = self.fast_fma(r2, s3, s2);
        let sp = self.fast_fma(r2, sp, s1);
        let r3 = self.fb.ins().fmul(r, r2);
        let s_val = self.fast_fma(r3, sp, r);

        // cos(r) ≈ 1 + r^2 * (-0.5 + r^2 * (1/24 + r^2 * (-1/720 + r^2 * 1/40320)))
        let c4 = self.splat_f32(2.4433157118e-5);
        let c3 = self.splat_f32(-1.3887316255e-3);
        let c2 = self.splat_f32(4.1666645683e-2);
        let c1 = self.splat_f32(-0.5);
        let one = self.splat_f32(1.0);
        let cp = self.fast_fma(r2, c4, c3);
        let cp = self.fast_fma(r2, cp, c2);
        let cp = self.fast_fma(r2, cp, c1);
        let c_val = self.fast_fma(r2, cp, one);

        let one_i = self.splat_i32(1);
        let two_i = self.splat_i32(2);
        let zero_i = self.splat_i32(0);
        let sh30 = self.fb.ins().iconst(types::I32, 30);
        let k_odd = self.fb.ins().band(k_i, one_i);
        let use_cos = self.fb.ins().icmp(IntCC::NotEqual, k_odd, zero_i);

        let sin_mag = self.masked_select(use_cos, c_val, s_val);
        let sin_q_sign = self.fb.ins().band(k_i, two_i);
        let sin_sign = self.fb.ins().ishl(sin_q_sign, sh30);
        let sin_mag_i = self
            .fb
            .ins()
            .bitcast(types::I32X4, MemFlagsData::new(), sin_mag);
        let sin_res_i = self.fb.ins().bxor(sin_mag_i, sin_sign);
        let sin_res = self
            .fb
            .ins()
            .bitcast(types::F32X4, MemFlagsData::new(), sin_res_i);

        let q_cos = self.fb.ins().iadd(k_i, one_i);
        let cos_mag = self.masked_select(use_cos, s_val, c_val);
        let cos_q_sign = self.fb.ins().band(q_cos, two_i);
        let cos_sign = self.fb.ins().ishl(cos_q_sign, sh30);
        let cos_mag_i = self
            .fb
            .ins()
            .bitcast(types::I32X4, MemFlagsData::new(), cos_mag);
        let cos_res_i = self.fb.ins().bxor(cos_mag_i, cos_sign);
        let cos_res = self
            .fb
            .ins()
            .bitcast(types::F32X4, MemFlagsData::new(), cos_res_i);

        if let Some(blk) = cur_blk {
            self.sincos_cache.insert((blk, x), (sin_res, cos_res));
        }
        if is_cos {
            cos_res
        } else {
            sin_res
        }
    }

    /// Inline 4-lane SIMD `exp2(x)` in Cranelift IR (zero FFI calls, < 2e-7 relative error).
    /// Pure 4-lane SIMD `tanh(x)` with zero FFI callouts:
    /// - `|x| < 0.35`: odd degree-9 Taylor polynomial (`<= 3 ULP`, exact `+-0.0` preservation)
    /// - `0.35 <= |x| < 9.011`: `(1 - exp(-2|x|)) / (1 + exp(-2|x|))` via `emit_simd_exp2` (`<= 4 ULP`)
    /// - `|x| >= 9.011` (including `+-inf`): `copysign(1.0, x)`
    /// - `NaN`: preserved bit-for-bit.
    pub(super) fn emit_simd_tanh(&mut self, x: Value) -> Value {
        let abs_x = self.fb.ins().fabs(x);
        let one = self.splat_f32(1.0);

        // Small-angle polynomial: |x| + |x|^3 * (-1/3 + |x|^2 * (2/15 + |x|^2 * (-17/315 + |x|^2 * (62/2835))))
        let x2 = self.fb.ins().fmul(abs_x, abs_x);
        let c9 = self.splat_f32(62.0 / 2835.0);
        let c7 = self.splat_f32(-17.0 / 315.0);
        let c5 = self.splat_f32(2.0 / 15.0);
        let c3 = self.splat_f32(-1.0 / 3.0);
        let p = self.fast_fma(x2, c9, c7);
        let p = self.fast_fma(x2, p, c5);
        let p = self.fast_fma(x2, p, c3);
        let x3 = self.fb.ins().fmul(abs_x, x2);
        let small_mag = self.fast_fma(x3, p, abs_x);

        // Exponential rational path for |x| in [0.35, 9.011):
        let neg_two_log2e = self.splat_f32(-2.0 * core::f32::consts::LOG2_E);
        let exp_arg = self.fb.ins().fmul(abs_x, neg_two_log2e);
        let t = self.emit_simd_exp2(exp_arg);
        let num = self.fb.ins().fsub(one, t);
        let den = self.fb.ins().fadd(one, t);
        let exp_mag = self.fb.ins().fdiv(num, den);

        // Saturate |x| >= 9.011 (including +-inf) to 1.0, then select small vs mid/hi.
        let sat_lim = self.splat_f32(9.011);
        let is_sat = self
            .fb
            .ins()
            .fcmp(FloatCC::GreaterThanOrEqual, abs_x, sat_lim);
        let mid_hi_mag = self.masked_select(is_sat, one, exp_mag);

        let small_lim = self.splat_f32(0.35);
        let is_small = self.fb.ins().fcmp(FloatCC::LessThan, abs_x, small_lim);
        let mag = self.masked_select(is_small, small_mag, mid_hi_mag);

        // Restore sign bit of x once (preserves -0.0 and +-1.0) and preserve NaN.
        let sign_mask = self.splat_i32(0x8000_0000u32 as i32);
        let xi = self.fb.ins().bitcast(types::I32X4, MemFlagsData::new(), x);
        let sign = self.fb.ins().band(xi, sign_mask);
        let mag_i = self
            .fb
            .ins()
            .bitcast(types::I32X4, MemFlagsData::new(), mag);
        let signed_i = self.fb.ins().bor(mag_i, sign);
        let res = self
            .fb
            .ins()
            .bitcast(types::F32X4, MemFlagsData::new(), signed_i);

        let is_nan = self.fb.ins().fcmp(FloatCC::Unordered, x, x);
        self.masked_select(is_nan, x, res)
    }

    pub(super) fn emit_simd_exp2(&mut self, x: Value) -> Value {
        let min_x = self.splat_f32(-126.0);
        // Largest finite f32 strictly below 128.0 (`0x1.fffffep6`), so `floor(xc) <= 127.0`
        // keeps the biased IEEE exponent in `[1, 254]` while preserving precision near `128.0`.
        let max_x = self.splat_f32(f32::from_bits(0x42FF_FFFF));
        let hi_lim = self.splat_f32(128.0);
        let xc = self.fast_fmax_vec(x, min_x);
        let xc = self.fast_fmin_vec(xc, max_x);

        let n_f = self.fb.ins().floor(xc);
        let f = self.fb.ins().fsub(xc, n_f);

        // Degree-5 minimax polynomial for 2^f on [0, 1] with exact p(0) = 1.0 so exp2(0.0) == 1.0
        // and pow(1.0, y) == 1.0 bit-exact (max rel err 1.41e-7 / <= 2 ULP).
        let c5 = self.splat_f32(1.867_188_0e-3);
        let c4 = self.splat_f32(9.016_907e-3);
        let c3 = self.splat_f32(5.580_000_2e-2);
        let c2 = self.splat_f32(2.401_644_3e-1);
        let c1 = self.splat_f32(6.931_513e-1);
        let c0 = self.splat_f32(1.0);
        let p = self.fast_fma(f, c5, c4);
        let p = self.fast_fma(f, p, c3);
        let p = self.fast_fma(f, p, c2);
        let p = self.fast_fma(f, p, c1);
        let p = self.fast_fma(f, p, c0);

        // `n_f` is an exact integer in [-126, 127], so adding (1.5 * 2^23 + 127) places the
        // biased IEEE-754 exponent directly in bits 0..8 (exact, 2 insns instead of ~13).
        let magic_exp = self.splat_f32(12_583_039.0);
        let biased_f = self.fb.ins().fadd(n_f, magic_exp);
        let exp_biased = self
            .fb
            .ins()
            .bitcast(types::I32X4, MemFlagsData::new(), biased_f);
        let sh23 = self.fb.ins().iconst(types::I32, 23);
        let scale_i = self.fb.ins().ishl(exp_biased, sh23);
        let scale_f = self
            .fb
            .ins()
            .bitcast(types::F32X4, MemFlagsData::new(), scale_i);
        let mut res = self.fb.ins().fmul(p, scale_f);

        let under = self.fb.ins().fcmp(FloatCC::LessThan, x, min_x);
        let zero = self.splat_f32(0.0);
        res = self.masked_select(under, zero, res);
        let over = self.fb.ins().fcmp(FloatCC::GreaterThanOrEqual, x, hi_lim);
        let inf = self.splat_f32(f32::INFINITY);
        self.masked_select(over, inf, res)
    }

    /// Inline 4-lane SIMD `log2(x)` in Cranelift IR (zero FFI calls, < 1e-7 accuracy for x > 0).
    pub(super) fn emit_simd_log2(&mut self, x: Value) -> Value {
        let bits = self.fb.ins().bitcast(types::I32X4, MemFlagsData::new(), x);
        let sh23 = self.fb.ins().iconst(types::I32, 23);
        let exp_raw = self.fb.ins().ushr(bits, sh23);
        let bias = self.splat_i32(127);
        let exp_i = self.fb.ins().isub(exp_raw, bias);
        let exp_f = self.fb.ins().fcvt_from_sint(types::F32X4, exp_i);

        let mant_mask = self.splat_i32(0x007F_FFFF);
        let exp_one = self.splat_i32(0x3F80_0000);
        let m_bits = self.fb.ins().band(bits, mant_mask);
        let m_bits = self.fb.ins().bor(m_bits, exp_one);
        let m0 = self
            .fb
            .ins()
            .bitcast(types::F32X4, MemFlagsData::new(), m_bits);

        // Center mantissa into [sqrt(0.5), sqrt(2)] so |z| <= 0.1716.
        let sqrt2 = self.splat_f32(core::f32::consts::SQRT_2);
        let half = self.splat_f32(0.5);
        let one = self.splat_f32(1.0);
        let gt_sq2 = self.fb.ins().fcmp(FloatCC::GreaterThan, m0, sqrt2);
        let m_half = self.fb.ins().fmul(m0, half);
        let e_plus1 = self.fb.ins().fadd(exp_f, one);
        let m = self.masked_select(gt_sq2, m_half, m0);
        let e = self.masked_select(gt_sq2, e_plus1, exp_f);

        // Division-free degree-8 Chebyshev minimax polynomial for `log2(1 + u)` on
        // `u = m - 1 in [sqrt(0.5)-1, sqrt(2)-1]` (max error 5.9e-8 / 1.98 ULP, 0 vdivps).
        let u = self.fb.ins().fsub(m, one);
        let c8 = self.splat_f32(0.12310968339443207);
        let c7 = self.splat_f32(-0.2058618813753128);
        let c6 = self.splat_f32(0.21607822179794312);
        let c5 = self.splat_f32(-0.2391698807477951);
        let c4 = self.splat_f32(0.2879032492637634);
        let c3 = self.splat_f32(-0.3606932759284973);
        let c2 = self.splat_f32(0.4809107482433319);
        let c1 = self.splat_f32(-0.721347451210022);
        let c0 = self.splat_f32(1.4426950216293335);
        let p = self.fast_fma(u, c8, c7);
        let p = self.fast_fma(u, p, c6);
        let p = self.fast_fma(u, p, c5);
        let p = self.fast_fma(u, p, c4);
        let p = self.fast_fma(u, p, c3);
        let p = self.fast_fma(u, p, c2);
        let p = self.fast_fma(u, p, c1);
        let p = self.fast_fma(u, p, c0);
        let res = self.fast_fma(u, p, e);
        let inf = self.splat_f32(f32::INFINITY);
        let is_inf = self.fb.ins().fcmp(FloatCC::Equal, x, inf);
        self.masked_select(is_inf, inf, res)
    }

    /// Inline 4-lane SIMD `pow(x, y)` using binary exponentiation for small constant integer
    /// exponents or inline `exp2(y * log2(x))` otherwise (zero FFI calls).
    pub(super) fn emit_simd_pow(&mut self, x: Value, y: Value, const_exp: Option<f32>) -> Value {
        if let Some(ce) = const_exp {
            if ce == 0.0 {
                return self.splat_f32(1.0);
            }
            if ce == 0.5 {
                return self.fb.ins().sqrt(x);
            }
            if ce > 0.0 && ce <= 64.0 && ce.fract() == 0.0 {
                let mut n = ce as u32;
                let mut base = x;
                let mut acc: Option<Value> = None;
                while n > 0 {
                    if (n & 1) != 0 {
                        acc = Some(match acc {
                            None => base,
                            Some(a) => self.fb.ins().fmul(a, base),
                        });
                    }
                    n >>= 1;
                    if n > 0 {
                        base = self.fb.ins().fmul(base, base);
                    }
                }
                if let Some(a) = acc {
                    return a;
                }
            }
        }
        let zero = self.splat_f32(0.0);
        let one = self.splat_f32(1.0);
        // Clamp only below `f32::MIN_POSITIVE` (`2^-126`) so all positive normal floats
        // pass through to `log2` unmodified while `x <= 0` avoids invalid exponents.
        let tiny = self.splat_f32(f32::MIN_POSITIVE);
        let x_safe = self.fast_fmax_vec(x, tiny);
        let lx = self.emit_simd_log2(x_safe);
        let prod = self.fb.ins().fmul(y, lx);
        let mut res = self.emit_simd_exp2(prod);
        let x_le0 = self.fb.ins().fcmp(FloatCC::LessThanOrEqual, x, zero);
        res = self.masked_select(x_le0, zero, res);
        let y_eq0 = self.fb.ins().fcmp(FloatCC::Equal, y, zero);
        self.masked_select(y_eq0, one, res)
    }

    pub(super) fn emit_lane_unary_f32(&mut self, helper_name: &'static str, x: Value) -> Value {
        let fref = self.math.unary[helper_name];
        let mut res = self.zero_vec(types::F32X4);
        for lane in 0..4u8 {
            let sx = self.fb.ins().extractlane(x, lane);
            let call = self.fb.ins().call(fref, &[sx]);
            let r = self.fb.inst_results(call)[0];
            res = self.fb.ins().insertlane(res, r, lane);
        }
        res
    }

    pub(super) fn emit_lane_binary_f32(
        &mut self,
        helper_name: &'static str,
        x: Value,
        y: Value,
    ) -> Value {
        let fref = self.math.binary[helper_name];
        let mut res = self.zero_vec(types::F32X4);
        for lane in 0..4u8 {
            let sx = self.fb.ins().extractlane(x, lane);
            let sy = self.fb.ins().extractlane(y, lane);
            let call = self.fb.ins().call(fref, &[sx, sy]);
            let r = self.fb.inst_results(call)[0];
            res = self.fb.ins().insertlane(res, r, lane);
        }
        res
    }

    pub(super) fn emit_lane_unary_i32(
        &mut self,
        x: Value,
        mut op: impl FnMut(&mut FunctionBuilder<'a>, Value) -> Value,
    ) -> Value {
        let mut res = self.zero_vec(types::I32X4);
        for lane in 0..4u8 {
            let sx = self.fb.ins().extractlane(x, lane);
            let r = op(&mut self.fb, sx);
            res = self.fb.ins().insertlane(res, r, lane);
        }
        res
    }

    pub(super) fn emit_lane_f32_to_i32(&mut self, fref: FuncRef, x: Value) -> Value {
        let mut res = self.zero_vec(types::I32X4);
        for lane in 0..4u8 {
            let sx = self.fb.ins().extractlane(x, lane);
            let call = self.fb.ins().call(fref, &[sx]);
            let r = self.fb.inst_results(call)[0];
            res = self.fb.ins().insertlane(res, r, lane);
        }
        res
    }

    pub(super) fn emit_lane_ldexp(&mut self, x: Value, exp: Value) -> Value {
        let fref = self.math.ldexp;
        let mut res = self.zero_vec(types::F32X4);
        for lane in 0..4u8 {
            let sx = self.fb.ins().extractlane(x, lane);
            let se = self.fb.ins().extractlane(exp, lane);
            let call = self.fb.ins().call(fref, &[sx, se]);
            let r = self.fb.inst_results(call)[0];
            res = self.fb.ins().insertlane(res, r, lane);
        }
        res
    }

    pub(super) fn emit_det3(&mut self, a: [Value; 9]) -> Value {
        // Column-major 3x3: a[c * 3 + r]
        let t0 = self.fb.ins().fmul(a[4], a[8]);
        let t1 = self.fb.ins().fmul(a[7], a[5]);
        let c0 = self.fb.ins().fsub(t0, t1);
        let p0 = self.fb.ins().fmul(a[0], c0);

        let t2 = self.fb.ins().fmul(a[1], a[8]);
        let t3 = self.fb.ins().fmul(a[7], a[2]);
        let c1 = self.fb.ins().fsub(t2, t3);
        let p1 = self.fb.ins().fmul(a[3], c1);

        let t4 = self.fb.ins().fmul(a[1], a[5]);
        let t5 = self.fb.ins().fmul(a[4], a[2]);
        let c2 = self.fb.ins().fsub(t4, t5);
        let p2 = self.fb.ins().fmul(a[6], c2);

        let d01 = self.fb.ins().fsub(p0, p1);
        self.fb.ins().fadd(d01, p2)
    }

    pub(super) fn emit_cof4(&mut self, m: &[Value], skip_c: usize, skip_r: usize) -> Value {
        let mut sub = [m[0]; 9];
        let mut si = 0usize;
        for c in 0..4 {
            if c == skip_c {
                continue;
            }
            for r in 0..4 {
                if r == skip_r {
                    continue;
                }
                sub[si] = m[c * 4 + r];
                si += 1;
            }
        }
        let d = self.emit_det3(sub);
        if ((skip_c + skip_r) & 1) != 0 {
            self.fb.ins().fneg(d)
        } else {
            d
        }
    }

    pub(super) fn emit_lane_binary_i32(
        &mut self,
        x: Value,
        y: Value,
        mut op: impl FnMut(&mut FunctionBuilder<'a>, Value, Value) -> Value,
    ) -> Value {
        let mut res = self.zero_vec(types::I32X4);
        for lane in 0..4u8 {
            let sx = self.fb.ins().extractlane(x, lane);
            let sy = self.fb.ins().extractlane(y, lane);
            let r = op(&mut self.fb, sx, sy);
            res = self.fb.ins().insertlane(res, r, lane);
        }
        res
    }

    pub(super) fn emit_safe_idiv(
        &mut self,
        x: Value,
        y: Value,
        signed: bool,
        is_rem: bool,
    ) -> Value {
        if self.fb.func.dfg.value_type(x) == types::I64 {
            let is_zero = self.fb.ins().icmp_imm_u(IntCC::Equal, y, 0);
            let bad = if signed {
                let is_min = self.fb.ins().icmp_imm_u(IntCC::Equal, x, i64::MIN);
                let is_neg1 = self.fb.ins().icmp_imm_u(IntCC::Equal, y, -1);
                let is_ovf = self.fb.ins().band(is_min, is_neg1);
                self.fb.ins().bor(is_zero, is_ovf)
            } else {
                is_zero
            };
            let one = self.fb.ins().iconst(types::I64, 1);
            let safe_y = self.fb.ins().select(bad, one, y);
            return match (signed, is_rem) {
                (true, false) => self.fb.ins().sdiv(x, safe_y),
                (false, false) => self.fb.ins().udiv(x, safe_y),
                (true, true) => self.fb.ins().srem(x, safe_y),
                (false, true) => self.fb.ins().urem(x, safe_y),
            };
        }
        self.emit_lane_binary_i32(x, y, |fb, sx, sy| {
            let is_zero = fb.ins().icmp_imm_u(IntCC::Equal, sy, 0);
            let bad = if signed {
                let is_min = fb.ins().icmp_imm_u(IntCC::Equal, sx, i32::MIN as i64);
                let is_neg1 = fb.ins().icmp_imm_u(IntCC::Equal, sy, -1);
                let is_ovf = fb.ins().band(is_min, is_neg1);
                fb.ins().bor(is_zero, is_ovf)
            } else {
                is_zero
            };
            let one = fb.ins().iconst(types::I32, 1);
            let safe_y = fb.ins().select(bad, one, sy);
            match (signed, is_rem) {
                (true, false) => fb.ins().sdiv(sx, safe_y),
                (false, false) => fb.ins().udiv(sx, safe_y),
                (true, true) => fb.ins().srem(sx, safe_y),
                (false, true) => fb.ins().urem(sx, safe_y),
            }
        })
    }

    pub(super) fn int_scalar_info(&self, ty_id: u32) -> Option<(u32, bool)> {
        match self.spv.types.get(&ty_id) {
            Some(SpirvType::Int { width, signed }) => Some((*width, *signed)),
            Some(SpirvType::Vector { elem_ty, .. }) => self.int_scalar_info(*elem_ty),
            _ => None,
        }
    }

    pub(super) fn float_scalar_width(&self, ty_id: u32) -> Option<u32> {
        match self.spv.types.get(&ty_id) {
            Some(SpirvType::Float { width }) => Some(*width),
            Some(SpirvType::Vector { elem_ty, .. }) => self.float_scalar_width(*elem_ty),
            Some(SpirvType::Matrix { col_ty, .. }) => self.float_scalar_width(*col_ty),
            _ => None,
        }
    }

    pub(super) fn normalize_small_int_vec(&mut self, v: Value, width: u32, signed: bool) -> Value {
        if width == 8 {
            if signed {
                let sh = self.fb.ins().ishl_imm_u(v, 24);
                self.fb.ins().sshr_imm_u(sh, 24)
            } else {
                let m = self.splat_i32(0xFF);
                self.fb.ins().band(v, m)
            }
        } else if width == 16 {
            if signed {
                let sh = self.fb.ins().ishl_imm_u(v, 16);
                self.fb.ins().sshr_imm_u(sh, 16)
            } else {
                let m = self.splat_i32(0xFFFF);
                self.fb.ins().band(v, m)
            }
        } else {
            v
        }
    }

    pub(super) fn normalize_int_result(&mut self, val: SimdVal, ty_id: u32) -> SimdVal {
        if let Some((w, signed)) = self.int_scalar_info(ty_id) {
            if w == 8 || w == 16 {
                return self.map_unary(&val, |s, v| s.normalize_small_int_vec(v, w, signed));
            }
        }
        val
    }

    /// Operand of an op whose opcode, not the operand type, fixes how 8/16-bit values are read.
    fn eval_int_operand(
        &mut self,
        id: u32,
        res_ty: u32,
        signed: bool,
    ) -> Result<SimdVal, CompileError> {
        let val = self.eval_val(id)?;
        let Some((w, _)) = self.int_scalar_info(res_ty) else {
            return Ok(val);
        };
        if w != 8 && w != 16 {
            return Ok(val);
        }
        Ok(self.map_unary(&val, |s, v| s.normalize_small_int_vec(v, w, signed)))
    }

    pub(super) fn emit_shift(&mut self, inst: &SpirvInst, kind: u8) -> Result<(), CompileError> {
        // kind: 0 = shl, 1 = ushr, 2 = sshr
        let (rt, rid) = self.inst_result_pair(inst)?;
        let a_comps = self.eval_val(inst.operands[2])?.as_components();
        let b_comps = self.eval_val(inst.operands[3])?.as_components();
        let is_a64 = !a_comps.is_empty() && self.fb.func.dfg.value_type(a_comps[0]) == types::I64;
        let is_b64 = !b_comps.is_empty() && self.fb.func.dfg.value_type(b_comps[0]) == types::I64;
        let a_w = self.int_scalar_info(rt).map(|(w, _)| w).unwrap_or(32);
        let out = if is_a64 {
            let n_logical = a_comps.len() / 4;
            let mut res = Vec::with_capacity(a_comps.len());
            if b_comps.is_empty() || a_comps.len() < n_logical * 4 {
                return Err(CompileError::Unsupported(
                    "64-bit shift operand component count mismatch".into(),
                ));
            }
            for c in 0..n_logical {
                for lane in 0..4u8 {
                    let sx = a_comps[c * 4 + lane as usize];
                    let sy = if is_b64 {
                        let bc = (c * 4 + lane as usize).min(b_comps.len() - 1);
                        b_comps[bc]
                    } else {
                        let bv = b_comps[c.min(b_comps.len() - 1)];
                        self.fb.ins().extractlane(bv, lane)
                    };
                    let r = match kind {
                        0 => self.fb.ins().ishl(sx, sy),
                        1 => self.fb.ins().ushr(sx, sy),
                        _ => self.fb.ins().sshr(sx, sy),
                    };
                    res.push(r);
                }
            }
            SimdVal::Vector(res)
        } else {
            let mut res = Vec::with_capacity(a_comps.len());
            for (c, &av_raw) in a_comps.iter().enumerate() {
                // Narrow 8/16-bit ints are stored in I32X4: logical right shift must zero-extend
                // from `a_w` bits (masking sign-extension of i8/i16), while arithmetic right shift
                // must sign-extend from `a_w` bits (even for unsigned u8/u16).
                let av = if a_w == 8 || a_w == 16 {
                    match kind {
                        1 => self.normalize_small_int_vec(av_raw, a_w, false),
                        2 => self.normalize_small_int_vec(av_raw, a_w, true),
                        _ => av_raw,
                    }
                } else {
                    av_raw
                };
                let r = if let Some(shift_c) = self.const_u32_component(inst.operands[3], c) {
                    let sh = (shift_c & 31) as i64;
                    if sh == 0 {
                        av
                    } else {
                        match kind {
                            0 => self.fb.ins().ishl_imm_u(av, sh),
                            1 => self.fb.ins().ushr_imm_u(av, sh),
                            _ => self.fb.ins().sshr_imm_u(av, sh),
                        }
                    }
                } else {
                    let bv = if is_b64 {
                        let base = (c * 4).min(b_comps.len().saturating_sub(4));
                        let mut v = self.splat_i32(0);
                        for lane in 0..4u8 {
                            let s = self
                                .fb
                                .ins()
                                .ireduce(types::I32, b_comps[base + lane as usize]);
                            v = self.fb.ins().insertlane(v, s, lane);
                        }
                        v
                    } else {
                        b_comps[c.min(b_comps.len() - 1)]
                    };
                    match kind {
                        0 => self.emit_lane_binary_i32(av, bv, |fb, sx, sy| fb.ins().ishl(sx, sy)),
                        1 => self.emit_lane_binary_i32(av, bv, |fb, sx, sy| fb.ins().ushr(sx, sy)),
                        _ => self.emit_lane_binary_i32(av, bv, |fb, sx, sy| fb.ins().sshr(sx, sy)),
                    }
                };
                res.push(r);
            }
            let raw = if res.len() == 1 {
                SimdVal::Scalar(res[0])
            } else {
                SimdVal::Vector(res)
            };
            self.normalize_int_result(raw, rt)
        };
        self.define_ssa(rid, rt, out);
        Ok(())
    }

    pub(super) fn map_unary(
        &mut self,
        a: &SimdVal,
        mut f: impl FnMut(&mut Self, Value) -> Value,
    ) -> SimdVal {
        match a {
            SimdVal::Scalar(v) => SimdVal::Scalar(f(self, *v)),
            SimdVal::Vector(vs) => SimdVal::Vector(vs.iter().map(|&v| f(self, v)).collect()),
        }
    }

    pub(super) fn map_binary(
        &mut self,
        a: &SimdVal,
        b: &SimdVal,
        mut f: impl FnMut(&mut Self, Value, Value) -> Value,
    ) -> SimdVal {
        match (a, b) {
            (SimdVal::Scalar(x), SimdVal::Scalar(y)) => SimdVal::Scalar(f(self, *x, *y)),
            (SimdVal::Vector(xs), SimdVal::Vector(ys)) => SimdVal::Vector(
                xs.iter()
                    .zip(ys.iter())
                    .map(|(&x, &y)| f(self, x, y))
                    .collect(),
            ),
            (SimdVal::Vector(xs), SimdVal::Scalar(y)) => {
                SimdVal::Vector(xs.iter().map(|&x| f(self, x, *y)).collect())
            }
            (SimdVal::Scalar(x), SimdVal::Vector(ys)) => {
                SimdVal::Vector(ys.iter().map(|&y| f(self, *x, y)).collect())
            }
        }
    }

    pub(super) fn emit_ext_inst(&mut self, inst: &SpirvInst) -> Result<(), CompileError> {
        let (res_ty, res_id) = self.inst_result_pair(inst)?;
        let set_id = inst.operands[2];
        if self.spv.non_semantic_ext_ids.contains(&set_id) {
            if !matches!(self.spv.types.get(&res_ty), Some(SpirvType::Void)) {
                let comp_tys = self.type_component_types(res_ty);
                let z = if comp_tys.len() <= 1 {
                    SimdVal::Scalar(
                        self.zero_vec(comp_tys.first().copied().unwrap_or(types::I32X4)),
                    )
                } else {
                    SimdVal::Vector(comp_tys.into_iter().map(|t| self.zero_vec(t)).collect())
                };
                self.define_ssa(res_id, res_ty, z);
            }
            return Ok(());
        }
        if Some(set_id) != self.spv.glsl_std_450_id {
            return Err(CompileError::Unsupported(
                "non-GLSL.std.450 OpExtInst".into(),
            ));
        }
        let glsl_op = GlslStd450Op::from_u32(inst.operands[3]).ok_or_else(|| {
            CompileError::Unsupported(format!("unknown GLSL.std.450 op {}", inst.operands[3]))
        })?;
        let args = &inst.operands[4..];
        let min_args = match glsl_op {
            GlslStd450Op::FClamp
            | GlslStd450Op::NClamp
            | GlslStd450Op::SClamp
            | GlslStd450Op::UClamp
            | GlslStd450Op::SmoothStep
            | GlslStd450Op::Fma
            | GlslStd450Op::FMix
            | GlslStd450Op::IMix
            | GlslStd450Op::FaceForward
            | GlslStd450Op::Refract => 3,
            GlslStd450Op::FMin
            | GlslStd450Op::NMin
            | GlslStd450Op::FMax
            | GlslStd450Op::NMax
            | GlslStd450Op::SMin
            | GlslStd450Op::SMax
            | GlslStd450Op::UMin
            | GlslStd450Op::UMax
            | GlslStd450Op::Step
            | GlslStd450Op::Pow
            | GlslStd450Op::Atan2
            | GlslStd450Op::Distance
            | GlslStd450Op::Cross
            | GlslStd450Op::Reflect
            | GlslStd450Op::Modf
            | GlslStd450Op::Frexp
            | GlslStd450Op::Ldexp
            | GlslStd450Op::InterpolateAtSample
            | GlslStd450Op::InterpolateAtOffset => 2,
            _ => 1,
        };
        if args.len() < min_args {
            return Err(CompileError::Unsupported(format!(
                "GLSL.std.450 op {glsl_op:?} requires {min_args} operands, got {}",
                args.len()
            )));
        }

        let out = match glsl_op {
            GlslStd450Op::FAbs => {
                let a = self.eval_val(args[0])?;
                self.map_unary(&a, |s, v| s.fb.ins().fabs(v))
            }
            GlslStd450Op::SAbs => {
                let a = self.eval_int_operand(args[0], res_ty, true)?;
                let r = self.map_unary(&a, |s, v| s.fb.ins().iabs(v));
                self.normalize_int_result(r, res_ty)
            }
            GlslStd450Op::Sqrt => {
                let a = self.eval_val(args[0])?;
                self.map_unary(&a, |s, v| s.fb.ins().sqrt(v))
            }
            GlslStd450Op::InverseSqrt => {
                let a = self.eval_val(args[0])?;
                self.map_unary(&a, |s, v| {
                    let one = s.splat_f32(1.0);
                    let r = s.fb.ins().sqrt(v);
                    s.fb.ins().fdiv(one, r)
                })
            }
            GlslStd450Op::Floor => {
                let a = self.eval_val(args[0])?;
                self.map_unary(&a, |s, v| s.fb.ins().floor(v))
            }
            GlslStd450Op::Ceil => {
                let a = self.eval_val(args[0])?;
                self.map_unary(&a, |s, v| s.fb.ins().ceil(v))
            }
            GlslStd450Op::Trunc => {
                let a = self.eval_val(args[0])?;
                self.map_unary(&a, |s, v| s.fb.ins().trunc(v))
            }
            GlslStd450Op::Round => {
                let a = self.eval_val(args[0])?;
                self.map_unary(&a, |s, v| s.fb.ins().nearest(v))
            }
            GlslStd450Op::RoundEven => {
                let a = self.eval_val(args[0])?;
                self.map_unary(&a, |s, v| s.fb.ins().nearest(v))
            }
            GlslStd450Op::FSign => {
                let a = self.eval_val(args[0])?;
                self.map_unary(&a, |s, v| {
                    let z = s.splat_f32(0.0);
                    let p1 = s.splat_f32(1.0);
                    let m1 = s.splat_f32(-1.0);
                    let gt = s.fb.ins().fcmp(FloatCC::GreaterThan, v, z);
                    let lt = s.fb.ins().fcmp(FloatCC::LessThan, v, z);
                    let r1 = s.masked_select(gt, p1, z);
                    s.masked_select(lt, m1, r1)
                })
            }
            GlslStd450Op::SSign => {
                let a = self.eval_int_operand(args[0], res_ty, true)?;
                let r = self.map_unary(&a, |s, v| {
                    if s.fb.func.dfg.value_type(v) == types::I64 {
                        let z = s.fb.ins().iconst(types::I64, 0);
                        let p1 = s.fb.ins().iconst(types::I64, 1);
                        let m1 = s.fb.ins().iconst(types::I64, -1);
                        let gt = s.fb.ins().icmp(IntCC::SignedGreaterThan, v, z);
                        let lt = s.fb.ins().icmp(IntCC::SignedLessThan, v, z);
                        let r1 = s.fb.ins().select(gt, p1, z);
                        s.fb.ins().select(lt, m1, r1)
                    } else {
                        let z = s.splat_i32(0);
                        let p1 = s.splat_i32(1);
                        let m1 = s.splat_i32(-1);
                        let gt = s.fb.ins().icmp(IntCC::SignedGreaterThan, v, z);
                        let lt = s.fb.ins().icmp(IntCC::SignedLessThan, v, z);
                        let r1 = s.masked_select(gt, p1, z);
                        s.masked_select(lt, m1, r1)
                    }
                });
                self.normalize_int_result(r, res_ty)
            }
            GlslStd450Op::Radians => {
                let a = self.eval_val(args[0])?;
                let c = if self.float_scalar_width(res_ty) == Some(16) {
                    // Nearest IEEE-754 binary16 value to pi / 180 (0x2478 = 0.0174560546875).
                    0.0174560546875_f32
                } else {
                    core::f32::consts::PI / 180.0
                };
                let r = self.map_unary(&a, |s, v| {
                    let k = s.splat_f32(c);
                    s.fb.ins().fmul(v, k)
                });
                self.maybe_round_f16(r, res_ty)
            }
            GlslStd450Op::Degrees => {
                let a = self.eval_val(args[0])?;
                let c = if self.float_scalar_width(res_ty) == Some(16) {
                    // Nearest IEEE-754 binary16 value to 180 / pi (0x5329 = 57.28125).
                    57.28125_f32
                } else {
                    180.0 / core::f32::consts::PI
                };
                let r = self.map_unary(&a, |s, v| {
                    let k = s.splat_f32(c);
                    s.fb.ins().fmul(v, k)
                });
                self.maybe_round_f16(r, res_ty)
            }
            GlslStd450Op::Fract => {
                let a = self.eval_val(args[0])?;
                let r = self.map_unary(&a, |s, v| {
                    let fl = s.fb.ins().floor(v);
                    s.fb.ins().fsub(v, fl)
                });
                self.maybe_round_f16(r, res_ty)
            }
            GlslStd450Op::FMin => {
                let (a, b) = (self.eval_val(args[0])?, self.eval_val(args[1])?);
                self.map_binary(&a, &b, |s, x, y| s.fast_fmin_vec(x, y))
            }
            GlslStd450Op::NMin => {
                let (a, b) = (self.eval_val(args[0])?, self.eval_val(args[1])?);
                self.map_binary(&a, &b, |s, x, y| {
                    let x_nan = s.fb.ins().fcmp(FloatCC::NotEqual, x, x);
                    let y_nan = s.fb.ins().fcmp(FloatCC::NotEqual, y, y);
                    let mn = s.fb.ins().fmin(x, y);
                    let t = s.masked_select(y_nan, x, mn);
                    s.masked_select(x_nan, y, t)
                })
            }
            GlslStd450Op::FMax => {
                let (a, b) = (self.eval_val(args[0])?, self.eval_val(args[1])?);
                self.map_binary(&a, &b, |s, x, y| s.fast_fmax_vec(x, y))
            }
            GlslStd450Op::NMax => {
                let (a, b) = (self.eval_val(args[0])?, self.eval_val(args[1])?);
                self.map_binary(&a, &b, |s, x, y| {
                    let x_nan = s.fb.ins().fcmp(FloatCC::NotEqual, x, x);
                    let y_nan = s.fb.ins().fcmp(FloatCC::NotEqual, y, y);
                    let mx = s.fb.ins().fmax(x, y);
                    let t = s.masked_select(y_nan, x, mx);
                    s.masked_select(x_nan, y, t)
                })
            }
            GlslStd450Op::SMin => {
                let a = self.eval_int_operand(args[0], res_ty, true)?;
                let b = self.eval_int_operand(args[1], res_ty, true)?;
                let r = self.map_binary(&a, &b, |s, x, y| s.fb.ins().smin(x, y));
                self.normalize_int_result(r, res_ty)
            }
            GlslStd450Op::SMax => {
                let a = self.eval_int_operand(args[0], res_ty, true)?;
                let b = self.eval_int_operand(args[1], res_ty, true)?;
                let r = self.map_binary(&a, &b, |s, x, y| s.fb.ins().smax(x, y));
                self.normalize_int_result(r, res_ty)
            }
            GlslStd450Op::UMin => {
                let a = self.eval_int_operand(args[0], res_ty, false)?;
                let b = self.eval_int_operand(args[1], res_ty, false)?;
                let r = self.map_binary(&a, &b, |s, x, y| s.fb.ins().umin(x, y));
                self.normalize_int_result(r, res_ty)
            }
            GlslStd450Op::UMax => {
                let a = self.eval_int_operand(args[0], res_ty, false)?;
                let b = self.eval_int_operand(args[1], res_ty, false)?;
                let r = self.map_binary(&a, &b, |s, x, y| s.fb.ins().umax(x, y));
                self.normalize_int_result(r, res_ty)
            }
            GlslStd450Op::FClamp => {
                let (x, lo, hi) = (
                    self.eval_val(args[0])?,
                    self.eval_val(args[1])?,
                    self.eval_val(args[2])?,
                );
                let t = self.map_binary(&x, &lo, |s, a, b| s.fast_fmax_vec(a, b));
                self.map_binary(&t, &hi, |s, a, b| s.fast_fmin_vec(a, b))
            }
            GlslStd450Op::NClamp => {
                let (x, lo, hi) = (
                    self.eval_val(args[0])?,
                    self.eval_val(args[1])?,
                    self.eval_val(args[2])?,
                );
                let t = self.map_binary(&x, &lo, |s, a, b| {
                    let a_nan = s.fb.ins().fcmp(FloatCC::NotEqual, a, a);
                    let b_nan = s.fb.ins().fcmp(FloatCC::NotEqual, b, b);
                    let mx = s.fb.ins().fmax(a, b);
                    let r = s.masked_select(b_nan, a, mx);
                    s.masked_select(a_nan, b, r)
                });
                self.map_binary(&t, &hi, |s, a, b| {
                    let a_nan = s.fb.ins().fcmp(FloatCC::NotEqual, a, a);
                    let b_nan = s.fb.ins().fcmp(FloatCC::NotEqual, b, b);
                    let mn = s.fb.ins().fmin(a, b);
                    let r = s.masked_select(b_nan, a, mn);
                    s.masked_select(a_nan, b, r)
                })
            }
            GlslStd450Op::SClamp => {
                let (x, lo, hi) = (
                    self.eval_int_operand(args[0], res_ty, true)?,
                    self.eval_int_operand(args[1], res_ty, true)?,
                    self.eval_int_operand(args[2], res_ty, true)?,
                );
                let t = self.map_binary(&x, &lo, |s, a, b| s.fb.ins().smax(a, b));
                let r = self.map_binary(&t, &hi, |s, a, b| s.fb.ins().smin(a, b));
                self.normalize_int_result(r, res_ty)
            }
            GlslStd450Op::UClamp => {
                let (x, lo, hi) = (
                    self.eval_int_operand(args[0], res_ty, false)?,
                    self.eval_int_operand(args[1], res_ty, false)?,
                    self.eval_int_operand(args[2], res_ty, false)?,
                );
                let t = self.map_binary(&x, &lo, |s, a, b| s.fb.ins().umax(a, b));
                let r = self.map_binary(&t, &hi, |s, a, b| s.fb.ins().umin(a, b));
                self.normalize_int_result(r, res_ty)
            }
            GlslStd450Op::Step => {
                let (edge, x) = (self.eval_val(args[0])?, self.eval_val(args[1])?);
                self.map_binary(&edge, &x, |s, e, xv| {
                    let lt = s.fb.ins().fcmp(FloatCC::LessThan, xv, e);
                    let z = s.splat_f32(0.0);
                    let o = s.splat_f32(1.0);
                    s.masked_select(lt, z, o)
                })
            }
            GlslStd450Op::SmoothStep => {
                let (e0, e1, x) = (
                    self.eval_val(args[0])?.as_components(),
                    self.eval_val(args[1])?.as_components(),
                    self.eval_val(args[2])?.as_components(),
                );
                let n = x.len();
                let mut vs = Vec::with_capacity(n);
                for i in 0..n {
                    let lo = e0[i.min(e0.len() - 1)];
                    let hi = e1[i.min(e1.len() - 1)];
                    let xv = x[i];
                    let num = self.fb.ins().fsub(xv, lo);
                    let den = self.fb.ins().fsub(hi, lo);
                    let raw = self.fb.ins().fdiv(num, den);
                    let z = self.splat_f32(0.0);
                    let one = self.splat_f32(1.0);
                    let t0 = self.fb.ins().fmax(raw, z);
                    let t = self.fb.ins().fmin(t0, one);
                    let two = self.splat_f32(2.0);
                    let three = self.splat_f32(3.0);
                    let two_t = self.fb.ins().fmul(two, t);
                    let k = self.fb.ins().fsub(three, two_t);
                    let t2 = self.fb.ins().fmul(t, t);
                    vs.push(self.fb.ins().fmul(t2, k));
                }
                let r = if vs.len() == 1 {
                    SimdVal::Scalar(vs[0])
                } else {
                    SimdVal::Vector(vs)
                };
                self.maybe_round_f16(r, res_ty)
            }
            GlslStd450Op::Fma => {
                let (a, b, c) = (
                    self.eval_val(args[0])?.as_components(),
                    self.eval_val(args[1])?.as_components(),
                    self.eval_val(args[2])?.as_components(),
                );
                let vs: Vec<Value> = a
                    .iter()
                    .zip(b.iter())
                    .zip(c.iter())
                    .map(|((&x, &y), &z)| self.fb.ins().fma(x, y, z))
                    .collect();
                let r = if vs.len() == 1 {
                    SimdVal::Scalar(vs[0])
                } else {
                    SimdVal::Vector(vs)
                };
                self.maybe_round_f16(r, res_ty)
            }
            GlslStd450Op::FMix => {
                let (x, y, a) = (
                    self.eval_val(args[0])?,
                    self.eval_val(args[1])?,
                    self.eval_val(args[2])?,
                );
                let diff = self.map_binary(&y, &x, |s, yy, xx| s.fb.ins().fsub(yy, xx));
                let scaled = self.map_binary(&diff, &a, |s, d, aa| s.fb.ins().fmul(d, aa));
                let r = self.map_binary(&x, &scaled, |s, xx, sc| s.fb.ins().fadd(xx, sc));
                self.maybe_round_f16(r, res_ty)
            }
            GlslStd450Op::IMix => {
                let (x, y, a) = (
                    self.eval_val(args[0])?.as_components(),
                    self.eval_val(args[1])?.as_components(),
                    self.eval_val(args[2])?.as_components(),
                );
                let vs: Vec<Value> = (0..x.len())
                    .map(|i| {
                        let mask = a[i.min(a.len() - 1)];
                        self.masked_select(mask, y[i], x[i])
                    })
                    .collect();
                if vs.len() == 1 {
                    SimdVal::Scalar(vs[0])
                } else {
                    SimdVal::Vector(vs)
                }
            }
            GlslStd450Op::Sin => {
                let a = self.eval_val(args[0])?;
                self.map_unary(&a, |s, v| s.emit_simd_sin_cos(v, false))
            }
            GlslStd450Op::Cos => {
                let a = self.eval_val(args[0])?;
                self.map_unary(&a, |s, v| s.emit_simd_sin_cos(v, true))
            }
            GlslStd450Op::Tan => {
                let a = self.eval_val(args[0])?;
                self.map_unary(&a, |s, v| s.emit_lane_unary_f32("vrooom_tan_f32", v))
            }
            GlslStd450Op::Asin => {
                let a = self.eval_val(args[0])?;
                self.map_unary(&a, |s, v| s.emit_lane_unary_f32("vrooom_asin_f32", v))
            }
            GlslStd450Op::Acos => {
                let a = self.eval_val(args[0])?;
                self.map_unary(&a, |s, v| s.emit_lane_unary_f32("vrooom_acos_f32", v))
            }
            GlslStd450Op::Atan => {
                let a = self.eval_val(args[0])?;
                self.map_unary(&a, |s, v| s.emit_lane_unary_f32("vrooom_atan_f32", v))
            }
            GlslStd450Op::Sinh => {
                let a = self.eval_val(args[0])?;
                self.map_unary(&a, |s, v| s.emit_lane_unary_f32("vrooom_sinh_f32", v))
            }
            GlslStd450Op::Cosh => {
                let a = self.eval_val(args[0])?;
                self.map_unary(&a, |s, v| s.emit_lane_unary_f32("vrooom_cosh_f32", v))
            }
            GlslStd450Op::Tanh => {
                let a = self.eval_val(args[0])?;
                if self.spv.uses_float_controls {
                    self.map_unary(&a, |s, v| s.emit_lane_unary_f32("vrooom_tanh_f32", v))
                } else {
                    self.map_unary(&a, |s, v| s.emit_simd_tanh(v))
                }
            }
            GlslStd450Op::Asinh => {
                let a = self.eval_val(args[0])?;
                self.map_unary(&a, |s, v| s.emit_lane_unary_f32("vrooom_asinh_f32", v))
            }
            GlslStd450Op::Acosh => {
                let a = self.eval_val(args[0])?;
                self.map_unary(&a, |s, v| s.emit_lane_unary_f32("vrooom_acosh_f32", v))
            }
            GlslStd450Op::Atanh => {
                let a = self.eval_val(args[0])?;
                self.map_unary(&a, |s, v| s.emit_lane_unary_f32("vrooom_atanh_f32", v))
            }
            GlslStd450Op::Exp => {
                let a = self.eval_val(args[0])?;
                if self.spv.uses_float_controls {
                    self.map_unary(&a, |s, v| s.emit_lane_unary_f32("vrooom_exp_f32", v))
                } else {
                    self.map_unary(&a, |s, v| {
                        let log2_e = s.splat_f32(core::f32::consts::LOG2_E);
                        let scaled = s.fb.ins().fmul(v, log2_e);
                        s.emit_simd_exp2(scaled)
                    })
                }
            }
            GlslStd450Op::Exp2 => {
                let a = self.eval_val(args[0])?;
                if self.spv.uses_float_controls {
                    self.map_unary(&a, |s, v| s.emit_lane_unary_f32("vrooom_exp2_f32", v))
                } else {
                    self.map_unary(&a, |s, v| s.emit_simd_exp2(v))
                }
            }
            GlslStd450Op::Log => {
                let a = self.eval_val(args[0])?;
                if self.spv.uses_float_controls {
                    self.map_unary(&a, |s, v| s.emit_lane_unary_f32("vrooom_log_f32", v))
                } else {
                    self.map_unary(&a, |s, v| {
                        let l2 = s.emit_simd_log2(v);
                        let ln2 = s.splat_f32(core::f32::consts::LN_2);
                        s.fb.ins().fmul(l2, ln2)
                    })
                }
            }
            GlslStd450Op::Log2 => {
                let a = self.eval_val(args[0])?;
                if self.spv.uses_float_controls {
                    self.map_unary(&a, |s, v| s.emit_lane_unary_f32("vrooom_log2_f32", v))
                } else {
                    self.map_unary(&a, |s, v| s.emit_simd_log2(v))
                }
            }
            GlslStd450Op::Pow => {
                if self.spv.uses_float_controls {
                    let (a, b) = (self.eval_val(args[0])?, self.eval_val(args[1])?);
                    self.map_binary(&a, &b, |s, x, y| {
                        s.emit_lane_binary_f32("vrooom_pow_f32", x, y)
                    })
                } else {
                    let const_exp = self.try_const_uniform_f32(args[1]);
                    let (a, b) = (self.eval_val(args[0])?, self.eval_val(args[1])?);
                    self.map_binary(&a, &b, |s, x, y| s.emit_simd_pow(x, y, const_exp))
                }
            }
            GlslStd450Op::Atan2 => {
                let (a, b) = (self.eval_val(args[0])?, self.eval_val(args[1])?);
                self.map_binary(&a, &b, |s, y, x| {
                    s.emit_lane_binary_f32("vrooom_atan2_f32", y, x)
                })
            }
            GlslStd450Op::Length => {
                let a = self.eval_val(args[0])?.as_components();
                if a.is_empty() {
                    return Err(CompileError::Unsupported(
                        "GLSL Length requires >=1 component".into(),
                    ));
                }
                let mut sum = self.fb.ins().fmul(a[0], a[0]);
                for &v in &a[1..] {
                    sum = self.fast_fma(v, v, sum);
                }
                SimdVal::Scalar(self.fb.ins().sqrt(sum))
            }
            GlslStd450Op::Distance => {
                let a = self.eval_val(args[0])?.as_components();
                let b = self.eval_val(args[1])?.as_components();
                if a.is_empty() || a.len() != b.len() {
                    return Err(CompileError::Unsupported(
                        "GLSL Distance component mismatch".into(),
                    ));
                }
                let d0 = self.fb.ins().fsub(a[0], b[0]);
                let mut sum = self.fb.ins().fmul(d0, d0);
                for i in 1..a.len() {
                    let di = self.fb.ins().fsub(a[i], b[i]);
                    sum = self.fast_fma(di, di, sum);
                }
                SimdVal::Scalar(self.fb.ins().sqrt(sum))
            }
            GlslStd450Op::Cross => {
                let a = self.eval_val(args[0])?.as_components();
                let b = self.eval_val(args[1])?.as_components();
                if a.len() < 3 || b.len() < 3 {
                    return Err(CompileError::Unsupported(
                        "GLSL Cross requires vec3 operands".into(),
                    ));
                }
                let cx0 = self.fb.ins().fmul(a[1], b[2]);
                let cx1 = self.fb.ins().fmul(a[2], b[1]);
                let cx = self.fb.ins().fsub(cx0, cx1);
                let cy0 = self.fb.ins().fmul(a[2], b[0]);
                let cy1 = self.fb.ins().fmul(a[0], b[2]);
                let cy = self.fb.ins().fsub(cy0, cy1);
                let cz0 = self.fb.ins().fmul(a[0], b[1]);
                let cz1 = self.fb.ins().fmul(a[1], b[0]);
                let cz = self.fb.ins().fsub(cz0, cz1);
                SimdVal::Vector(vec![cx, cy, cz])
            }
            GlslStd450Op::Normalize => {
                let a = self.eval_val(args[0])?.as_components();
                if a.is_empty() {
                    return Err(CompileError::Unsupported(
                        "GLSL Normalize requires >=1 component".into(),
                    ));
                }
                let mut sum = self.fb.ins().fmul(a[0], a[0]);
                for &v in &a[1..] {
                    sum = self.fast_fma(v, v, sum);
                }
                let len = self.fb.ins().sqrt(sum);
                let one = self.splat_f32(1.0);
                let inv_len = self.fb.ins().fdiv(one, len);
                let out: Vec<Value> = a.iter().map(|&v| self.fb.ins().fmul(v, inv_len)).collect();
                if out.len() == 1 {
                    SimdVal::Scalar(out[0])
                } else {
                    SimdVal::Vector(out)
                }
            }
            GlslStd450Op::FaceForward => {
                let n = self.eval_val(args[0])?.as_components();
                let iv = self.eval_val(args[1])?.as_components();
                let nref = self.eval_val(args[2])?.as_components();
                if n.is_empty() || iv.len() != n.len() || nref.len() != n.len() {
                    return Err(CompileError::Unsupported(
                        "GLSL FaceForward requires non-empty equal-length operands".into(),
                    ));
                }
                let mut dot = self.fb.ins().fmul(nref[0], iv[0]);
                for k in 1..nref.len() {
                    dot = self.fast_fma(nref[k], iv[k], dot);
                }
                let zero = self.splat_f32(0.0);
                let lt = self.fb.ins().fcmp(FloatCC::LessThan, dot, zero);
                let out: Vec<Value> = n
                    .iter()
                    .map(|&v| {
                        let neg = self.fb.ins().fneg(v);
                        self.masked_select(lt, v, neg)
                    })
                    .collect();
                if out.len() == 1 {
                    SimdVal::Scalar(out[0])
                } else {
                    SimdVal::Vector(out)
                }
            }
            GlslStd450Op::Reflect => {
                let iv = self.eval_val(args[0])?.as_components();
                let n = self.eval_val(args[1])?.as_components();
                if iv.is_empty() || iv.len() != n.len() {
                    return Err(CompileError::Unsupported(
                        "GLSL Reflect requires non-empty equal-length operands".into(),
                    ));
                }
                let mut dot = self.fb.ins().fmul(n[0], iv[0]);
                for k in 1..n.len() {
                    dot = self.fast_fma(n[k], iv[k], dot);
                }
                let two = self.splat_f32(2.0);
                let two_dot = self.fb.ins().fmul(two, dot);
                let out: Vec<Value> = iv
                    .iter()
                    .zip(n.iter())
                    .map(|(&i_c, &n_c)| {
                        let sub = self.fb.ins().fmul(two_dot, n_c);
                        self.fb.ins().fsub(i_c, sub)
                    })
                    .collect();
                if out.len() == 1 {
                    SimdVal::Scalar(out[0])
                } else {
                    SimdVal::Vector(out)
                }
            }
            GlslStd450Op::Refract => {
                let iv = self.eval_val(args[0])?.as_components();
                let n = self.eval_val(args[1])?.as_components();
                if iv.is_empty() || iv.len() != n.len() {
                    return Err(CompileError::Unsupported(
                        "GLSL Refract requires non-empty equal-length operands".into(),
                    ));
                }
                let eta = self.eval_val(args[2])?.as_scalar()?;
                let mut dot = self.fb.ins().fmul(n[0], iv[0]);
                for k in 1..n.len() {
                    dot = self.fast_fma(n[k], iv[k], dot);
                }
                let one = self.splat_f32(1.0);
                let zero = self.splat_f32(0.0);
                let dot2 = self.fb.ins().fmul(dot, dot);
                let one_minus_d2 = self.fb.ins().fsub(one, dot2);
                let eta2 = self.fb.ins().fmul(eta, eta);
                let prod = self.fb.ins().fmul(eta2, one_minus_d2);
                let k = self.fb.ins().fsub(one, prod);
                let tir = self.fb.ins().fcmp(FloatCC::LessThan, k, zero);
                let safe_k = self.fb.ins().fmax(k, zero);
                let sqrt_k = self.fb.ins().sqrt(safe_k);
                let eta_dot = self.fb.ins().fmul(eta, dot);
                let n_scale = self.fb.ins().fadd(eta_dot, sqrt_k);
                let out: Vec<Value> = iv
                    .iter()
                    .zip(n.iter())
                    .map(|(&i_c, &n_c)| {
                        let t1 = self.fb.ins().fmul(eta, i_c);
                        let t2 = self.fb.ins().fmul(n_scale, n_c);
                        let r = self.fb.ins().fsub(t1, t2);
                        self.masked_select(tir, zero, r)
                    })
                    .collect();
                if out.len() == 1 {
                    SimdVal::Scalar(out[0])
                } else {
                    SimdVal::Vector(out)
                }
            }
            GlslStd450Op::Determinant => {
                let m = self.eval_val(args[0])?.as_components();
                let det = match m.len() {
                    4 => {
                        let p0 = self.fb.ins().fmul(m[0], m[3]);
                        let p1 = self.fb.ins().fmul(m[2], m[1]);
                        self.fb.ins().fsub(p0, p1)
                    }
                    9 => self.emit_det3([m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8]]),
                    16 => {
                        let c0 = self.emit_cof4(&m, 0, 0);
                        let c1 = self.emit_cof4(&m, 0, 1);
                        let c2 = self.emit_cof4(&m, 0, 2);
                        let c3 = self.emit_cof4(&m, 0, 3);
                        let mut d = self.fb.ins().fmul(m[0], c0);
                        d = self.fast_fma(m[1], c1, d);
                        d = self.fast_fma(m[2], c2, d);
                        self.fast_fma(m[3], c3, d)
                    }
                    n => {
                        return Err(CompileError::Unsupported(format!(
                            "Determinant on non-square matrix len {n}"
                        )));
                    }
                };
                SimdVal::Scalar(det)
            }
            GlslStd450Op::MatrixInverse => {
                let m = self.eval_val(args[0])?.as_components();
                let one = self.splat_f32(1.0);
                let out = match m.len() {
                    4 => {
                        let p0 = self.fb.ins().fmul(m[0], m[3]);
                        let p1 = self.fb.ins().fmul(m[2], m[1]);
                        let det = self.fb.ins().fsub(p0, p1);
                        let inv_det = self.fb.ins().fdiv(one, det);
                        let nm1 = self.fb.ins().fneg(m[1]);
                        let nm2 = self.fb.ins().fneg(m[2]);
                        vec![
                            self.fb.ins().fmul(m[3], inv_det),
                            self.fb.ins().fmul(nm1, inv_det),
                            self.fb.ins().fmul(nm2, inv_det),
                            self.fb.ins().fmul(m[0], inv_det),
                        ]
                    }
                    9 => {
                        let det =
                            self.emit_det3([m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8]]);
                        let inv_det = self.fb.ins().fdiv(one, det);
                        let mut inv = Vec::with_capacity(9);
                        for c in 0..3 {
                            for r in 0..3 {
                                // inv(c, r) = cof(r, c) / det
                                let cols = [0usize, 1, 2];
                                let rows = [0usize, 1, 2];
                                let mut cs = [0usize; 2];
                                let mut rs = [0usize; 2];
                                let mut ci = 0;
                                for &cc in &cols {
                                    if cc != r {
                                        cs[ci] = cc;
                                        ci += 1;
                                    }
                                }
                                let mut ri = 0;
                                for &rr in &rows {
                                    if rr != c {
                                        rs[ri] = rr;
                                        ri += 1;
                                    }
                                }
                                let p0 = self
                                    .fb
                                    .ins()
                                    .fmul(m[cs[0] * 3 + rs[0]], m[cs[1] * 3 + rs[1]]);
                                let p1 = self
                                    .fb
                                    .ins()
                                    .fmul(m[cs[1] * 3 + rs[0]], m[cs[0] * 3 + rs[1]]);
                                let minor = self.fb.ins().fsub(p0, p1);
                                let cof = if ((c + r) & 1) != 0 {
                                    self.fb.ins().fneg(minor)
                                } else {
                                    minor
                                };
                                inv.push(self.fb.ins().fmul(cof, inv_det));
                            }
                        }
                        inv
                    }
                    16 => {
                        let mut cofs = [m[0]; 16];
                        for c in 0..4 {
                            for r in 0..4 {
                                cofs[c * 4 + r] = self.emit_cof4(&m, c, r);
                            }
                        }
                        let mut det = self.fb.ins().fmul(m[0], cofs[0]);
                        det = self.fast_fma(m[1], cofs[1], det);
                        det = self.fast_fma(m[2], cofs[2], det);
                        det = self.fast_fma(m[3], cofs[3], det);
                        let inv_det = self.fb.ins().fdiv(one, det);
                        let mut inv = Vec::with_capacity(16);
                        for c in 0..4 {
                            for r in 0..4 {
                                // adjugate(c, r) = cof(r, c)
                                inv.push(self.fb.ins().fmul(cofs[r * 4 + c], inv_det));
                            }
                        }
                        inv
                    }
                    n => {
                        return Err(CompileError::Unsupported(format!(
                            "MatrixInverse on non-square matrix len {n}"
                        )));
                    }
                };
                SimdVal::Vector(out)
            }
            GlslStd450Op::Modf => {
                let x = self.eval_val(args[0])?.as_components();
                let mut whole = Vec::with_capacity(x.len());
                let mut frac = Vec::with_capacity(x.len());
                let sign_mask = self.splat_i32(i32::MIN);
                let mag_mask = self.splat_i32(0x7FFF_FFFF);
                let inf_v = self.splat_f32(f32::INFINITY);
                let zero_v = self.splat_f32(0.0);
                for &xv in &x {
                    let w = self.fb.ins().trunc(xv);
                    let diff = self.fb.ins().fsub(xv, w);
                    let ax = self.fb.ins().fabs(xv);
                    let is_inf = self.fb.ins().fcmp(FloatCC::Equal, ax, inf_v);
                    let raw_f = self.masked_select(is_inf, zero_v, diff);
                    let xb = self.fb.ins().bitcast(types::I32X4, MemFlagsData::new(), xv);
                    let fb_i = self
                        .fb
                        .ins()
                        .bitcast(types::I32X4, MemFlagsData::new(), raw_f);
                    let f_mag = self.fb.ins().band(fb_i, mag_mask);
                    let x_sgn = self.fb.ins().band(xb, sign_mask);
                    let f_bits = self.fb.ins().bor(f_mag, x_sgn);
                    let f = self
                        .fb
                        .ins()
                        .bitcast(types::F32X4, MemFlagsData::new(), f_bits);
                    whole.push(w);
                    frac.push(f);
                }
                let ptr = self.resolve_ptr(args[1])?;
                self.emit_store_to_ptr(ptr, &whole)?;
                if frac.len() == 1 {
                    SimdVal::Scalar(frac[0])
                } else {
                    SimdVal::Vector(frac)
                }
            }
            GlslStd450Op::ModfStruct => {
                let x = self.eval_val(args[0])?.as_components();
                let mut out = Vec::with_capacity(x.len() * 2);
                let mut whole = Vec::with_capacity(x.len());
                let sign_mask = self.splat_i32(i32::MIN);
                let mag_mask = self.splat_i32(0x7FFF_FFFF);
                let inf_v = self.splat_f32(f32::INFINITY);
                let zero_v = self.splat_f32(0.0);
                for &xv in &x {
                    let w = self.fb.ins().trunc(xv);
                    let diff = self.fb.ins().fsub(xv, w);
                    let ax = self.fb.ins().fabs(xv);
                    let is_inf = self.fb.ins().fcmp(FloatCC::Equal, ax, inf_v);
                    let raw_f = self.masked_select(is_inf, zero_v, diff);
                    let xb = self.fb.ins().bitcast(types::I32X4, MemFlagsData::new(), xv);
                    let fb_i = self
                        .fb
                        .ins()
                        .bitcast(types::I32X4, MemFlagsData::new(), raw_f);
                    let f_mag = self.fb.ins().band(fb_i, mag_mask);
                    let x_sgn = self.fb.ins().band(xb, sign_mask);
                    let f_bits = self.fb.ins().bor(f_mag, x_sgn);
                    let f = self
                        .fb
                        .ins()
                        .bitcast(types::F32X4, MemFlagsData::new(), f_bits);
                    out.push(f);
                    whole.push(w);
                }
                out.extend_from_slice(&whole);
                SimdVal::Vector(out)
            }
            GlslStd450Op::Frexp => {
                let x = self.eval_val(args[0])?.as_components();
                let exp_fref = self.math.frexp_exp;
                let mut sigs = Vec::with_capacity(x.len());
                let mut exps = Vec::with_capacity(x.len());
                for &xv in &x {
                    sigs.push(self.emit_lane_unary_f32("vrooom_frexp_sig_f32", xv));
                    exps.push(self.emit_lane_f32_to_i32(exp_fref, xv));
                }
                let ptr = self.resolve_ptr(args[1])?;
                self.emit_store_to_ptr(ptr, &exps)?;
                if sigs.len() == 1 {
                    SimdVal::Scalar(sigs[0])
                } else {
                    SimdVal::Vector(sigs)
                }
            }
            GlslStd450Op::FrexpStruct => {
                let x = self.eval_val(args[0])?.as_components();
                let exp_fref = self.math.frexp_exp;
                let mut out = Vec::with_capacity(x.len() * 2);
                let mut exps = Vec::with_capacity(x.len());
                for &xv in &x {
                    out.push(self.emit_lane_unary_f32("vrooom_frexp_sig_f32", xv));
                    exps.push(self.emit_lane_f32_to_i32(exp_fref, xv));
                }
                out.extend_from_slice(&exps);
                SimdVal::Vector(out)
            }
            GlslStd450Op::Ldexp => {
                let x = self.eval_val(args[0])?;
                let exp_raw = self.eval_val(args[1])?.as_components();
                let exp = if !exp_raw.is_empty()
                    && self.fb.func.dfg.value_type(exp_raw[0]) == types::I64
                {
                    let lo64 = self.fb.ins().iconst(types::I64, -512);
                    let hi64 = self.fb.ins().iconst(types::I64, 512);
                    let mut packed = Vec::with_capacity(exp_raw.len() / 4);
                    for chunk in exp_raw.as_chunks::<4>().0 {
                        let mut v = self.zero_vec(types::I32X4);
                        for (lane, &e64) in chunk.iter().enumerate() {
                            let c0 = self.fb.ins().smax(e64, lo64);
                            let c1 = self.fb.ins().smin(c0, hi64);
                            let e32 = self.fb.ins().ireduce(types::I32, c1);
                            v = self.fb.ins().insertlane(v, e32, lane as u8);
                        }
                        packed.push(v);
                    }
                    if packed.len() == 1 {
                        SimdVal::Scalar(packed[0])
                    } else {
                        SimdVal::Vector(packed)
                    }
                } else if exp_raw.len() == 1 {
                    SimdVal::Scalar(exp_raw[0])
                } else {
                    SimdVal::Vector(exp_raw)
                };
                self.map_binary(&x, &exp, |s, xv, ev| s.emit_lane_ldexp(xv, ev))
            }
            GlslStd450Op::PackUnorm2x16 => {
                let v = self.eval_val(args[0])?.as_components();
                if v.len() < 2 {
                    return Err(CompileError::Unsupported(
                        "GLSL PackUnorm2x16 requires vec2 operand".into(),
                    ));
                }
                let z = self.splat_f32(0.0);
                let one = self.splat_f32(1.0);
                let scale = self.splat_f32(65535.0);
                let mut packed = self.splat_i32(0);
                for i in 0..2usize {
                    let c0 = self.fb.ins().fmax(v[i], z);
                    let c1 = self.fb.ins().fmin(c0, one);
                    let sc = self.fb.ins().fmul(c1, scale);
                    let rd = self.fb.ins().nearest(sc);
                    let iv = self.fb.ins().fcvt_to_uint_sat(types::I32X4, rd);
                    let m16 = self.splat_i32(0xFFFF);
                    let masked = self.fb.ins().band(iv, m16);
                    let shifted = if i == 0 {
                        masked
                    } else {
                        self.fb.ins().ishl_imm_u(masked, 16)
                    };
                    packed = self.fb.ins().bor(packed, shifted);
                }
                SimdVal::Scalar(packed)
            }
            GlslStd450Op::PackSnorm2x16 => {
                let v = self.eval_val(args[0])?.as_components();
                if v.len() < 2 {
                    return Err(CompileError::Unsupported(
                        "GLSL PackSnorm2x16 requires vec2 operand".into(),
                    ));
                }
                let m1 = self.splat_f32(-1.0);
                let p1 = self.splat_f32(1.0);
                let scale = self.splat_f32(32767.0);
                let mut packed = self.splat_i32(0);
                for i in 0..2usize {
                    let c0 = self.fb.ins().fmax(v[i], m1);
                    let c1 = self.fb.ins().fmin(c0, p1);
                    let sc = self.fb.ins().fmul(c1, scale);
                    let rd = self.fb.ins().nearest(sc);
                    let iv = self.fb.ins().fcvt_to_sint_sat(types::I32X4, rd);
                    let m16 = self.splat_i32(0xFFFF);
                    let masked = self.fb.ins().band(iv, m16);
                    let shifted = if i == 0 {
                        masked
                    } else {
                        self.fb.ins().ishl_imm_u(masked, 16)
                    };
                    packed = self.fb.ins().bor(packed, shifted);
                }
                SimdVal::Scalar(packed)
            }
            GlslStd450Op::PackUnorm4x8 => {
                let v = self.eval_val(args[0])?.as_components();
                if v.len() < 4 {
                    return Err(CompileError::Unsupported(
                        "GLSL PackUnorm4x8 requires vec4 operand".into(),
                    ));
                }
                let z = self.splat_f32(0.0);
                let one = self.splat_f32(1.0);
                let scale = self.splat_f32(255.0);
                let m8 = self.splat_i32(0xFF);
                let mut packed = self.splat_i32(0);
                for i in 0..4usize {
                    let c0 = self.fb.ins().fmax(v[i], z);
                    let c1 = self.fb.ins().fmin(c0, one);
                    let sc = self.fb.ins().fmul(c1, scale);
                    let rd = self.fb.ins().nearest(sc);
                    let iv = self.fb.ins().fcvt_to_uint_sat(types::I32X4, rd);
                    let masked = self.fb.ins().band(iv, m8);
                    let shifted = if i == 0 {
                        masked
                    } else {
                        self.fb.ins().ishl_imm_u(masked, (i * 8) as i64)
                    };
                    packed = self.fb.ins().bor(packed, shifted);
                }
                SimdVal::Scalar(packed)
            }
            GlslStd450Op::PackSnorm4x8 => {
                let v = self.eval_val(args[0])?.as_components();
                if v.len() < 4 {
                    return Err(CompileError::Unsupported(
                        "GLSL PackSnorm4x8 requires vec4 operand".into(),
                    ));
                }
                let m1 = self.splat_f32(-1.0);
                let p1 = self.splat_f32(1.0);
                let scale = self.splat_f32(127.0);
                let m8 = self.splat_i32(0xFF);
                let mut packed = self.splat_i32(0);
                for i in 0..4usize {
                    let c0 = self.fb.ins().fmax(v[i], m1);
                    let c1 = self.fb.ins().fmin(c0, p1);
                    let sc = self.fb.ins().fmul(c1, scale);
                    let rd = self.fb.ins().nearest(sc);
                    let iv = self.fb.ins().fcvt_to_sint_sat(types::I32X4, rd);
                    let masked = self.fb.ins().band(iv, m8);
                    let shifted = if i == 0 {
                        masked
                    } else {
                        self.fb.ins().ishl_imm_u(masked, (i * 8) as i64)
                    };
                    packed = self.fb.ins().bor(packed, shifted);
                }
                SimdVal::Scalar(packed)
            }
            GlslStd450Op::PackHalf2x16 => {
                let v = self.eval_val(args[0])?.as_components();
                if v.len() < 2 {
                    return Err(CompileError::Unsupported(
                        "GLSL PackHalf2x16 requires vec2 operand".into(),
                    ));
                }
                let h0 = self.emit_f32x4_to_f16x4_rte(v[0]);
                let h1 = self.emit_f32x4_to_f16x4_rte(v[1]);
                let m16 = self.splat_i32(0xFFFF);
                let lo = self.fb.ins().band(h0, m16);
                let hi = self.fb.ins().ishl_imm_u(h1, 16);
                SimdVal::Scalar(self.fb.ins().bor(lo, hi))
            }
            GlslStd450Op::UnpackUnorm2x16 => {
                let p = self.eval_val(args[0])?.as_scalar()?;
                let m16 = self.splat_i32(0xFFFF);
                let inv = self.splat_f32(1.0 / 65535.0);
                let lo_i = self.fb.ins().band(p, m16);
                let hi_i = self.fb.ins().ushr_imm_u(p, 16);
                let lo_f = self.fb.ins().fcvt_from_uint(types::F32X4, lo_i);
                let hi_f = self.fb.ins().fcvt_from_uint(types::F32X4, hi_i);
                SimdVal::Vector(vec![
                    self.fb.ins().fmul(lo_f, inv),
                    self.fb.ins().fmul(hi_f, inv),
                ])
            }
            GlslStd450Op::UnpackSnorm2x16 => {
                let p = self.eval_val(args[0])?.as_scalar()?;
                let inv = self.splat_f32(1.0 / 32767.0);
                let m1 = self.splat_f32(-1.0);
                let p1 = self.splat_f32(1.0);
                let lo_sh = self.fb.ins().ishl_imm_u(p, 16);
                let lo_i = self.fb.ins().sshr_imm_u(lo_sh, 16);
                let hi_i = self.fb.ins().sshr_imm_u(p, 16);
                let mut out = Vec::with_capacity(2);
                for iv in [lo_i, hi_i] {
                    let fv = self.fb.ins().fcvt_from_sint(types::F32X4, iv);
                    let sc = self.fb.ins().fmul(fv, inv);
                    let c0 = self.fb.ins().fmax(sc, m1);
                    out.push(self.fb.ins().fmin(c0, p1));
                }
                SimdVal::Vector(out)
            }
            GlslStd450Op::UnpackUnorm4x8 => {
                let p = self.eval_val(args[0])?.as_scalar()?;
                let m8 = self.splat_i32(0xFF);
                let inv = self.splat_f32(1.0 / 255.0);
                let mut out = Vec::with_capacity(4);
                for i in 0..4usize {
                    let sh = if i == 0 {
                        p
                    } else {
                        self.fb.ins().ushr_imm_u(p, (i * 8) as i64)
                    };
                    let bi = self.fb.ins().band(sh, m8);
                    let bf = self.fb.ins().fcvt_from_uint(types::F32X4, bi);
                    out.push(self.fb.ins().fmul(bf, inv));
                }
                SimdVal::Vector(out)
            }
            GlslStd450Op::UnpackSnorm4x8 => {
                let p = self.eval_val(args[0])?.as_scalar()?;
                let inv = self.splat_f32(1.0 / 127.0);
                let m1 = self.splat_f32(-1.0);
                let p1 = self.splat_f32(1.0);
                let mut out = Vec::with_capacity(4);
                for i in 0..4usize {
                    let lsh = 24 - (i * 8);
                    let sh = if lsh == 0 {
                        p
                    } else {
                        self.fb.ins().ishl_imm_u(p, lsh as i64)
                    };
                    let bi = self.fb.ins().sshr_imm_u(sh, 24);
                    let bf = self.fb.ins().fcvt_from_sint(types::F32X4, bi);
                    let sc = self.fb.ins().fmul(bf, inv);
                    let c0 = self.fb.ins().fmax(sc, m1);
                    out.push(self.fb.ins().fmin(c0, p1));
                }
                SimdVal::Vector(out)
            }
            GlslStd450Op::UnpackHalf2x16 => {
                let p = self.eval_val(args[0])?.as_scalar()?;
                let m16 = self.splat_i32(0xFFFF);
                let lo_i = self.fb.ins().band(p, m16);
                let hi_i = self.fb.ins().ushr_imm_u(p, 16);
                let lo_f = self.emit_f16x4_to_f32x4(lo_i);
                let hi_f = self.emit_f16x4_to_f32x4(hi_i);
                SimdVal::Vector(vec![lo_f, hi_f])
            }
            GlslStd450Op::FindILsb => {
                let a = self.eval_val(args[0])?;
                self.map_unary(&a, |s, v| {
                    s.emit_lane_unary_i32(v, |fb, sx| {
                        let is_z = fb.ins().icmp_imm_u(IntCC::Equal, sx, 0);
                        let tz = fb.ins().ctz(sx);
                        let m1 = fb.ins().iconst(types::I32, -1);
                        fb.ins().select(is_z, m1, tz)
                    })
                })
            }
            GlslStd450Op::FindUMsb => {
                let a = self.eval_val(args[0])?;
                self.map_unary(&a, |s, v| {
                    s.emit_lane_unary_i32(v, |fb, sx| {
                        let is_z = fb.ins().icmp_imm_u(IntCC::Equal, sx, 0);
                        let lz = fb.ins().clz(sx);
                        let c31 = fb.ins().iconst(types::I32, 31);
                        let msb = fb.ins().isub(c31, lz);
                        let m1 = fb.ins().iconst(types::I32, -1);
                        fb.ins().select(is_z, m1, msb)
                    })
                })
            }
            GlslStd450Op::FindSMsb => {
                let a = self.eval_val(args[0])?;
                self.map_unary(&a, |s, v| {
                    s.emit_lane_unary_i32(v, |fb, sx| {
                        let is_neg = fb.ins().icmp_imm_u(IntCC::SignedLessThan, sx, 0);
                        let not_x = fb.ins().bnot(sx);
                        let eff = fb.ins().select(is_neg, not_x, sx);
                        let is_z = fb.ins().icmp_imm_u(IntCC::Equal, eff, 0);
                        let lz = fb.ins().clz(eff);
                        let c31 = fb.ins().iconst(types::I32, 31);
                        let msb = fb.ins().isub(c31, lz);
                        let m1 = fb.ins().iconst(types::I32, -1);
                        fb.ins().select(is_z, m1, msb)
                    })
                })
            }
            interp_op @ (GlslStd450Op::InterpolateAtCentroid
            | GlslStd450Op::InterpolateAtSample
            | GlslStd450Op::InterpolateAtOffset) => {
                let ptr = self.resolve_ptr(args[0])?;
                let (scalar_slot, dyn_slot, flat, no_perspective) = match ptr {
                    PtrVal::FsInput {
                        scalar_slot,
                        dyn_slot,
                        flat,
                        no_perspective,
                        ..
                    } => (scalar_slot, dyn_slot, flat, no_perspective),
                    _ => {
                        return Err(CompileError::Unsupported(format!(
                            "{interp_op:?} operand is not a fragment Input varying"
                        )));
                    }
                };
                let (dx_v, dy_v) = match interp_op {
                    GlslStd450Op::InterpolateAtCentroid => self.emit_fs_load_centroid_delta(),
                    GlslStd450Op::InterpolateAtOffset => {
                        let off_comps = self.eval_val(args[1])?.as_components();
                        if off_comps.len() != 2
                            || off_comps
                                .iter()
                                .any(|&v| self.fb.func.dfg.value_type(v) != types::F32X4)
                        {
                            return Err(CompileError::Unsupported(format!(
                                "InterpolateAtOffset offset operand must be a 2-component float vector (got {} component(s))",
                                off_comps.len()
                            )));
                        }
                        let lo = self.splat_f32(-0.5);
                        let hi = self.splat_f32(0.5);
                        let ox0 = self.fb.ins().fmax(off_comps[0], lo);
                        let ox = self.fb.ins().fmin(ox0, hi);
                        let oy0 = self.fb.ins().fmax(off_comps[1], lo);
                        let oy = self.fb.ins().fmin(oy0, hi);
                        // Vulkan offset is relative to pixel center (0.5, 0.5); convert to delta from (sample_pos_x, sample_pos_y).
                        let half = self.splat_f32(0.5);
                        let tx = self.fb.ins().fadd(half, ox);
                        let ty = self.fb.ins().fadd(half, oy);
                        (
                            self.fb.ins().fsub(tx, self.fs_sample_pos_x_v),
                            self.fb.ins().fsub(ty, self.fs_sample_pos_y_v),
                        )
                    }
                    GlslStd450Op::InterpolateAtSample => {
                        let s_v = self.eval_val(args[1])?.as_scalar()?;
                        let z_i = self.fb.ins().iconst(types::I32, 0);
                        let max_i = self.fb.ins().iconst(types::I32, 3);
                        let locs_base = self.fb.ins().iadd_imm_u(
                            self.ctx_ptr,
                            offset_of!(FragmentWaveContext, sample_locs_xy) as i64,
                        );
                        let ro_flags = MemFlagsData::trusted().with_readonly();
                        let mut sx_v = self.splat_f32(0.5);
                        let mut sy_v = self.splat_f32(0.5);
                        for lane in 0..4u8 {
                            let si = self.fb.ins().extractlane(s_v, lane);
                            let sc0 = self.fb.ins().smax(si, z_i);
                            let sc = self.fb.ins().smin(sc0, max_i);
                            let sc64 = self.fb.ins().uextend(types::I64, sc);
                            let off = self.fb.ins().ishl_imm_u(sc64, 3); // * 8 bytes (2 f32s)
                            let p = self.fb.ins().iadd(locs_base, off);
                            let sx = self.fb.ins().load(types::F32, ro_flags, p, 0);
                            let sy = self.fb.ins().load(types::F32, ro_flags, p, 4);
                            sx_v = self.fb.ins().insertlane(sx_v, sx, lane);
                            sy_v = self.fb.ins().insertlane(sy_v, sy, lane);
                        }
                        (
                            self.fb.ins().fsub(sx_v, self.fs_sample_pos_x_v),
                            self.fb.ins().fsub(sy_v, self.fs_sample_pos_y_v),
                        )
                    }
                    _ => unreachable!(),
                };
                let (w1, w2) = self.emit_fs_bary_at_delta(no_perspective, dx_v, dy_v);
                let mut leaves = Vec::new();
                collect_stage_io_leaf_slots(self.spv, res_ty, scalar_slot, &mut leaves);
                let mut vs = Vec::with_capacity(leaves.len().max(1));
                for (slot, vty) in leaves {
                    let raw_f = if let Some(ds_var) = dyn_slot {
                        let dyn_v = self.fb.use_var(ds_var);
                        self.emit_fs_pull_varying_dyn_with_bary(slot, dyn_v, flat, w1, w2)
                    } else {
                        let cslot = slot.min(MAX_VARYING_SCALARS - 1);
                        self.emit_fs_pull_varying_with_bary(cslot, flat, w1, w2)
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
            other => {
                return Err(CompileError::Unsupported(format!(
                    "unsupported GLSL.std.450 op {other:?}"
                )));
            }
        };
        self.define_ssa(res_id, res_ty, out);
        Ok(())
    }

    pub(super) fn emit_inst(&mut self, inst: &SpirvInst) -> Result<(), CompileError> {
        let ops = &inst.operands;
        match inst.op {
            Op::Nop | Op::Line | Op::NoLine => Ok(()),
            Op::FunctionCall => self.emit_function_call(inst),
            Op::BitReverse => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let a_comps = self.eval_val(ops[2])?.as_components();
                let (w, _) = self.int_scalar_info(rt).unwrap_or((32, false));
                let is_64 =
                    !a_comps.is_empty() && self.fb.func.dfg.value_type(a_comps[0]) == types::I64;
                let out = if is_64 {
                    let res: Vec<Value> = a_comps
                        .into_iter()
                        .map(|sx| self.fb.ins().bitrev(sx))
                        .collect();
                    SimdVal::Vector(res)
                } else {
                    let shift = (32u32.saturating_sub(w)) as i64;
                    let res: Vec<Value> = a_comps
                        .into_iter()
                        .map(|x| {
                            self.emit_lane_unary_i32(x, |fb, sx| {
                                let rev = fb.ins().bitrev(sx);
                                if shift > 0 {
                                    fb.ins().ushr_imm_u(rev, shift)
                                } else {
                                    rev
                                }
                            })
                        })
                        .collect();
                    let raw = if res.len() == 1 {
                        SimdVal::Scalar(res[0])
                    } else {
                        SimdVal::Vector(res)
                    };
                    self.normalize_int_result(raw, rt)
                };
                self.define_ssa(rid, rt, out);
                Ok(())
            }
            Op::BitCount => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let a_comps = self.eval_val(ops[2])?.as_components();
                let src_w = self
                    .value_type_id(ops[2])
                    .and_then(|t| self.int_scalar_info(t))
                    .map(|(w, _)| w)
                    .unwrap_or(32);
                let (dst_w, _) = self.int_scalar_info(rt).unwrap_or((32, false));
                let is_a64 =
                    !a_comps.is_empty() && self.fb.func.dfg.value_type(a_comps[0]) == types::I64;
                let out = if is_a64 {
                    let counts64: Vec<Value> = a_comps
                        .into_iter()
                        .map(|sx| self.fb.ins().popcnt(sx))
                        .collect();
                    if dst_w == 64 {
                        SimdVal::Vector(counts64)
                    } else {
                        let n_logical = counts64.len() / 4;
                        let mut res = Vec::with_capacity(n_logical);
                        for c in 0..n_logical {
                            let mut v = self.splat_i32(0);
                            for lane in 0..4u8 {
                                let s = self
                                    .fb
                                    .ins()
                                    .ireduce(types::I32, counts64[c * 4 + lane as usize]);
                                v = self.fb.ins().insertlane(v, s, lane);
                            }
                            res.push(v);
                        }
                        let raw = if res.len() == 1 {
                            SimdVal::Scalar(res[0])
                        } else {
                            SimdVal::Vector(res)
                        };
                        self.normalize_int_result(raw, rt)
                    }
                } else {
                    let res: Vec<Value> = a_comps
                        .into_iter()
                        .map(|x| {
                            let masked = if src_w == 8 || src_w == 16 {
                                self.normalize_small_int_vec(x, src_w, false)
                            } else {
                                x
                            };
                            self.emit_lane_unary_i32(masked, |fb, sx| fb.ins().popcnt(sx))
                        })
                        .collect();
                    if dst_w == 64 {
                        let mut out64 = Vec::with_capacity(res.len() * 4);
                        for &v in &res {
                            for lane in 0..4u8 {
                                let s = self.fb.ins().extractlane(v, lane);
                                out64.push(self.fb.ins().uextend(types::I64, s));
                            }
                        }
                        SimdVal::Vector(out64)
                    } else {
                        let raw = if res.len() == 1 {
                            SimdVal::Scalar(res[0])
                        } else {
                            SimdVal::Vector(res)
                        };
                        self.normalize_int_result(raw, rt)
                    }
                };
                self.define_ssa(rid, rt, out);
                Ok(())
            }
            Op::BitFieldInsert => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let base = self.eval_val(ops[2])?.as_components();
                let insert = self.eval_val(ops[3])?.as_components();
                let offset = self.eval_val(ops[4])?.as_components();
                let count = self.eval_val(ops[5])?.as_components();
                let (bw, _) = self.int_scalar_info(rt).unwrap_or((32, false));
                let is_b64 = !base.is_empty() && self.fb.func.dfg.value_type(base[0]) == types::I64;
                let is_o64 =
                    !offset.is_empty() && self.fb.func.dfg.value_type(offset[0]) == types::I64;
                let is_c64 =
                    !count.is_empty() && self.fb.func.dfg.value_type(count[0]) == types::I64;
                let (ow, osigned) = self
                    .value_type_id(ops[4])
                    .and_then(|t| self.int_scalar_info(t))
                    .unwrap_or((if is_o64 { 64 } else { 32 }, true));
                let (cw, csigned) = self
                    .value_type_id(ops[5])
                    .and_then(|t| self.int_scalar_info(t))
                    .unwrap_or((if is_c64 { 64 } else { 32 }, true));
                let n_logical = if is_b64 { base.len() / 4 } else { base.len() };
                let o_logical = if is_o64 {
                    offset.len() / 4
                } else {
                    offset.len()
                };
                let c_logical = if is_c64 { count.len() / 4 } else { count.len() };
                if n_logical == 0 || insert.len() < base.len() || o_logical == 0 || c_logical == 0 {
                    return Err(CompileError::Unsupported(
                        "OpBitFieldInsert operand component count mismatch".into(),
                    ));
                }
                let mut out_i32 = Vec::with_capacity(if is_b64 { 0 } else { n_logical });
                let mut out_i64 = Vec::with_capacity(if is_b64 { base.len() } else { 0 });

                for c in 0..n_logical {
                    let mut res_v = if is_b64 {
                        Value::from_u32(0)
                    } else {
                        self.zero_vec(types::I32X4)
                    };
                    let oc = c.min(o_logical.saturating_sub(1));
                    let cc = c.min(c_logical.saturating_sub(1));
                    for lane in 0..4u8 {
                        let b64 = if is_b64 {
                            base[c * 4 + lane as usize]
                        } else {
                            let sb = self.fb.ins().extractlane(base[c], lane);
                            self.fb.ins().uextend(types::I64, sb)
                        };
                        let i64v = if is_b64 {
                            insert[c * 4 + lane as usize]
                        } else {
                            let si = self.fb.ins().extractlane(insert[c], lane);
                            self.fb.ins().uextend(types::I64, si)
                        };
                        let o64_raw = if is_o64 {
                            offset[oc * 4 + lane as usize]
                        } else {
                            let ov = if ow == 8 || ow == 16 {
                                self.normalize_small_int_vec(offset[oc], ow, osigned)
                            } else {
                                offset[oc]
                            };
                            let so = self.fb.ins().extractlane(ov, lane);
                            if osigned {
                                self.fb.ins().sextend(types::I64, so)
                            } else {
                                self.fb.ins().uextend(types::I64, so)
                            }
                        };
                        let c64_raw = if is_c64 {
                            count[cc * 4 + lane as usize]
                        } else {
                            let cv = if cw == 8 || cw == 16 {
                                self.normalize_small_int_vec(count[cc], cw, csigned)
                            } else {
                                count[cc]
                            };
                            let sc = self.fb.ins().extractlane(cv, lane);
                            if csigned {
                                self.fb.ins().sextend(types::I64, sc)
                            } else {
                                self.fb.ins().uextend(types::I64, sc)
                            }
                        };
                        let zero64 = self.fb.ins().iconst(types::I64, 0);
                        let all_ones = self.fb.ins().iconst(types::I64, -1);
                        let bw64 = self.fb.ins().iconst(types::I64, bw as i64);
                        let c64_const = self.fb.ins().iconst(types::I64, 64);
                        let is_noop = {
                            let c_le_0 =
                                self.fb
                                    .ins()
                                    .icmp(IntCC::SignedLessThanOrEqual, c64_raw, zero64);
                            let o_ge_w = self.fb.ins().icmp(
                                IntCC::UnsignedGreaterThanOrEqual,
                                o64_raw,
                                bw64,
                            );
                            self.fb.ins().bor(c_le_0, o_ge_w)
                        };
                        let o_safe = self.fb.ins().band_imm_u(o64_raw, 63);
                        let c_pos = self.fb.ins().smax(c64_raw, zero64);
                        let c_safe = self.fb.ins().smin(c_pos, bw64);
                        let sh_m = self.fb.ins().isub(c64_const, c_safe);
                        let m_un = self.fb.ins().ushr(all_ones, sh_m);
                        let mask = self.fb.ins().ishl(m_un, o_safe);
                        let not_m = self.fb.ins().bnot(mask);
                        let kept = self.fb.ins().band(b64, not_m);
                        let ins_sh = self.fb.ins().ishl(i64v, o_safe);
                        let ins_m = self.fb.ins().band(ins_sh, mask);
                        let comb = self.fb.ins().bor(kept, ins_m);
                        let final64 = self.fb.ins().select(is_noop, b64, comb);
                        if is_b64 {
                            out_i64.push(final64);
                        } else {
                            let r32 = self.fb.ins().ireduce(types::I32, final64);
                            res_v = self.fb.ins().insertlane(res_v, r32, lane);
                        }
                    }
                    if !is_b64 {
                        out_i32.push(res_v);
                    }
                }
                let val = if is_b64 {
                    SimdVal::Vector(out_i64)
                } else {
                    let raw = if out_i32.len() == 1 {
                        SimdVal::Scalar(out_i32[0])
                    } else {
                        SimdVal::Vector(out_i32)
                    };
                    self.normalize_int_result(raw, rt)
                };
                self.define_ssa(rid, rt, val);
                Ok(())
            }
            Op::BitFieldUExtract | Op::BitFieldSExtract => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let is_signed = inst.op == Op::BitFieldSExtract;
                let base = self.eval_val(ops[2])?.as_components();
                let (bw, _) = self.int_scalar_info(rt).unwrap_or((32, is_signed));
                let is_b64 = !base.is_empty() && self.fb.func.dfg.value_type(base[0]) == types::I64;

                // Pure 4-lane SIMD fast path for compile-time constant `offset` & `count` on
                // 32-bit integers (1-2 SIMD shift/mask ops instead of ~65 64-bit scalar ops).
                if !is_b64 && bw == 32 && !base.is_empty() {
                    let (ow, osigned) = self
                        .value_type_id(ops[3])
                        .and_then(|t| self.int_scalar_info(t))
                        .unwrap_or((32, true));
                    let (cw, csigned) = self
                        .value_type_id(ops[4])
                        .and_then(|t| self.int_scalar_info(t))
                        .unwrap_or((32, true));
                    // Do not truncate 64-bit Offset/Count constants via `const_u32`.
                    if ow <= 32 && cw <= 32 {
                        if let (Some(o_raw), Some(c_raw)) =
                            (self.const_u32(ops[3]), self.const_u32(ops[4]))
                        {
                            let o_i64 = if osigned {
                                match ow {
                                    8 => (o_raw as i8) as i64,
                                    16 => (o_raw as i16) as i64,
                                    _ => (o_raw as i32) as i64,
                                }
                            } else {
                                match ow {
                                    8 => (o_raw & 0xFF) as i64,
                                    16 => (o_raw & 0xFFFF) as i64,
                                    _ => o_raw as i64,
                                }
                            };
                            let c_i64 = if csigned {
                                match cw {
                                    8 => (c_raw as i8) as i64,
                                    16 => (c_raw as i16) as i64,
                                    _ => (c_raw as i32) as i64,
                                }
                            } else {
                                match cw {
                                    8 => (c_raw & 0xFF) as i64,
                                    16 => (c_raw & 0xFFFF) as i64,
                                    _ => c_raw as i64,
                                }
                            };
                            if c_i64 <= 0 || !(0..32).contains(&o_i64) {
                                let z = self.splat_i32(0);
                                let out = if base.len() == 1 {
                                    SimdVal::Scalar(z)
                                } else {
                                    SimdVal::Vector(vec![z; base.len()])
                                };
                                self.define_ssa(rid, rt, out);
                                return Ok(());
                            }
                            if o_i64 + c_i64 <= 32 {
                                let o = o_i64 as u32;
                                let cnt = c_i64 as u32;
                                let mut out_vecs = Vec::with_capacity(base.len());
                                for &bv in &base {
                                    let res = if is_signed {
                                        let shl = 32 - (o + cnt);
                                        let shr = 32 - cnt;
                                        let s = if shl == 0 {
                                            bv
                                        } else {
                                            self.fb.ins().ishl_imm_u(bv, shl as i64)
                                        };
                                        if shr == 0 {
                                            s
                                        } else {
                                            self.fb.ins().sshr_imm_u(s, shr as i64)
                                        }
                                    } else {
                                        let s = if o == 0 {
                                            bv
                                        } else {
                                            self.fb.ins().ushr_imm_u(bv, o as i64)
                                        };
                                        if o + cnt == 32 {
                                            s
                                        } else {
                                            let m = self.splat_i32(((1u64 << cnt) - 1) as i32);
                                            self.fb.ins().band(s, m)
                                        }
                                    };
                                    out_vecs.push(res);
                                }
                                let val = if out_vecs.len() == 1 {
                                    SimdVal::Scalar(out_vecs[0])
                                } else {
                                    SimdVal::Vector(out_vecs)
                                };
                                self.define_ssa(rid, rt, val);
                                return Ok(());
                            }
                        }
                    }
                }

                let offset = self.eval_val(ops[3])?.as_components();
                let count = self.eval_val(ops[4])?.as_components();
                let is_o64 =
                    !offset.is_empty() && self.fb.func.dfg.value_type(offset[0]) == types::I64;
                let is_c64 =
                    !count.is_empty() && self.fb.func.dfg.value_type(count[0]) == types::I64;
                let (ow, osigned) = self
                    .value_type_id(ops[3])
                    .and_then(|t| self.int_scalar_info(t))
                    .unwrap_or((if is_o64 { 64 } else { 32 }, true));
                let (cw, csigned) = self
                    .value_type_id(ops[4])
                    .and_then(|t| self.int_scalar_info(t))
                    .unwrap_or((if is_c64 { 64 } else { 32 }, true));
                let n_logical = if is_b64 { base.len() / 4 } else { base.len() };
                let o_logical = if is_o64 {
                    offset.len() / 4
                } else {
                    offset.len()
                };
                let c_logical = if is_c64 { count.len() / 4 } else { count.len() };
                if n_logical == 0 || o_logical == 0 || c_logical == 0 {
                    return Err(CompileError::Unsupported(
                        "OpBitFieldExtract operand component count mismatch".into(),
                    ));
                }
                let mut out_i32 = Vec::with_capacity(if is_b64 { 0 } else { n_logical });
                let mut out_i64 = Vec::with_capacity(if is_b64 { base.len() } else { 0 });

                for c in 0..n_logical {
                    let mut res_v = if is_b64 {
                        Value::from_u32(0)
                    } else {
                        self.zero_vec(types::I32X4)
                    };
                    let oc = c.min(o_logical.saturating_sub(1));
                    let cc = c.min(c_logical.saturating_sub(1));
                    let base_v = if !is_b64 && (bw == 8 || bw == 16) {
                        self.normalize_small_int_vec(base[c], bw, false)
                    } else if !is_b64 {
                        base[c]
                    } else {
                        Value::from_u32(0)
                    };
                    for lane in 0..4u8 {
                        let b64 = if is_b64 {
                            base[c * 4 + lane as usize]
                        } else {
                            let sb = self.fb.ins().extractlane(base_v, lane);
                            self.fb.ins().uextend(types::I64, sb)
                        };
                        let o64_raw = if is_o64 {
                            offset[oc * 4 + lane as usize]
                        } else {
                            let ov = if ow == 8 || ow == 16 {
                                self.normalize_small_int_vec(offset[oc], ow, osigned)
                            } else {
                                offset[oc]
                            };
                            let so = self.fb.ins().extractlane(ov, lane);
                            if osigned {
                                self.fb.ins().sextend(types::I64, so)
                            } else {
                                self.fb.ins().uextend(types::I64, so)
                            }
                        };
                        let c64_raw = if is_c64 {
                            count[cc * 4 + lane as usize]
                        } else {
                            let cv = if cw == 8 || cw == 16 {
                                self.normalize_small_int_vec(count[cc], cw, csigned)
                            } else {
                                count[cc]
                            };
                            let sc = self.fb.ins().extractlane(cv, lane);
                            if csigned {
                                self.fb.ins().sextend(types::I64, sc)
                            } else {
                                self.fb.ins().uextend(types::I64, sc)
                            }
                        };
                        let zero64 = self.fb.ins().iconst(types::I64, 0);
                        let all_ones = self.fb.ins().iconst(types::I64, -1);
                        let bw64 = self.fb.ins().iconst(types::I64, bw as i64);
                        let c64_const = self.fb.ins().iconst(types::I64, 64);
                        let is_zero = {
                            let c_le_0 =
                                self.fb
                                    .ins()
                                    .icmp(IntCC::SignedLessThanOrEqual, c64_raw, zero64);
                            let o_ge_w = self.fb.ins().icmp(
                                IntCC::UnsignedGreaterThanOrEqual,
                                o64_raw,
                                bw64,
                            );
                            self.fb.ins().bor(c_le_0, o_ge_w)
                        };
                        let o_safe = self.fb.ins().band_imm_u(o64_raw, 63);
                        let c_pos = self.fb.ins().smax(c64_raw, zero64);
                        let c_safe = self.fb.ins().smin(c_pos, bw64);
                        let sh_m = self.fb.ins().isub(c64_const, c_safe);
                        let mask = self.fb.ins().ushr(all_ones, sh_m);
                        let shifted = self.fb.ins().ushr(b64, o_safe);
                        let u_ext = self.fb.ins().band(shifted, mask);
                        let extracted = if is_signed {
                            let up = self.fb.ins().ishl(u_ext, sh_m);
                            self.fb.ins().sshr(up, sh_m)
                        } else {
                            u_ext
                        };
                        let final64 = self.fb.ins().select(is_zero, zero64, extracted);
                        if is_b64 {
                            out_i64.push(final64);
                        } else {
                            let r32 = self.fb.ins().ireduce(types::I32, final64);
                            res_v = self.fb.ins().insertlane(res_v, r32, lane);
                        }
                    }
                    if !is_b64 {
                        out_i32.push(res_v);
                    }
                }
                let val = if is_b64 {
                    SimdVal::Vector(out_i64)
                } else {
                    let raw = if out_i32.len() == 1 {
                        SimdVal::Scalar(out_i32[0])
                    } else {
                        SimdVal::Vector(out_i32)
                    };
                    self.normalize_int_result(raw, rt)
                };
                self.define_ssa(rid, rt, val);
                Ok(())
            }
            Op::UMulExtended | Op::SMulExtended => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let is_signed = inst.op == Op::SMulExtended;
                let a = self.eval_val(ops[2])?.as_components();
                let b = self.eval_val(ops[3])?.as_components();
                if a.is_empty() || a.len() != b.len() {
                    return Err(CompileError::Unsupported(
                        "OpUMulExtended/OpSMulExtended requires non-empty equal-length operands"
                            .into(),
                    ));
                }
                let (int_w, _) = self
                    .value_type_id(ops[2])
                    .and_then(|t| self.int_scalar_info(t))
                    .unwrap_or((32, is_signed));
                let mut lo_v = Vec::with_capacity(a.len());
                let mut hi_v = Vec::with_capacity(a.len());
                if int_w == 64 || (!a.is_empty() && self.fb.func.dfg.value_type(a[0]) == types::I64)
                {
                    for i in 0..a.len() {
                        let lo64 = self.fb.ins().imul(a[i], b[i]);
                        let hi64 = if is_signed {
                            self.fb.ins().smulhi(a[i], b[i])
                        } else {
                            self.fb.ins().umulhi(a[i], b[i])
                        };
                        lo_v.push(lo64);
                        hi_v.push(hi64);
                    }
                } else if int_w == 8 || int_w == 16 {
                    let mask_bits = if int_w == 8 { 0xFFi64 } else { 0xFFFFi64 };
                    for i in 0..a.len() {
                        let na = self.normalize_small_int_vec(a[i], int_w, is_signed);
                        let nb = self.normalize_small_int_vec(b[i], int_w, is_signed);
                        let mut lo = self.zero_vec(types::I32X4);
                        let mut hi = self.zero_vec(types::I32X4);
                        for lane in 0..4u8 {
                            let sa = self.fb.ins().extractlane(na, lane);
                            let sb = self.fb.ins().extractlane(nb, lane);
                            let prod = self.fb.ins().imul(sa, sb);
                            let lo_raw = self.fb.ins().band_imm_u(prod, mask_bits);
                            let hi_raw = if is_signed {
                                self.fb.ins().sshr_imm_u(prod, int_w as i64)
                            } else {
                                self.fb.ins().ushr_imm_u(prod, int_w as i64)
                            };
                            let hi_m = self.fb.ins().band_imm_u(hi_raw, mask_bits);
                            lo = self.fb.ins().insertlane(lo, lo_raw, lane);
                            hi = self.fb.ins().insertlane(hi, hi_m, lane);
                        }
                        if is_signed {
                            lo = self.normalize_small_int_vec(lo, int_w, true);
                            hi = self.normalize_small_int_vec(hi, int_w, true);
                        }
                        lo_v.push(lo);
                        hi_v.push(hi);
                    }
                } else {
                    for i in 0..a.len() {
                        let mut lo = self.zero_vec(types::I32X4);
                        let mut hi = self.zero_vec(types::I32X4);
                        for lane in 0..4u8 {
                            let sa = self.fb.ins().extractlane(a[i], lane);
                            let sb = self.fb.ins().extractlane(b[i], lane);
                            let (a64, b64) = if is_signed {
                                (
                                    self.fb.ins().sextend(types::I64, sa),
                                    self.fb.ins().sextend(types::I64, sb),
                                )
                            } else {
                                (
                                    self.fb.ins().uextend(types::I64, sa),
                                    self.fb.ins().uextend(types::I64, sb),
                                )
                            };
                            let prod = self.fb.ins().imul(a64, b64);
                            let lo32 = self.fb.ins().ireduce(types::I32, prod);
                            let hi64 = self.fb.ins().ushr_imm_u(prod, 32);
                            let hi32 = self.fb.ins().ireduce(types::I32, hi64);
                            lo = self.fb.ins().insertlane(lo, lo32, lane);
                            hi = self.fb.ins().insertlane(hi, hi32, lane);
                        }
                        lo_v.push(lo);
                        hi_v.push(hi);
                    }
                }
                lo_v.extend_from_slice(&hi_v);
                self.define_ssa(rid, rt, SimdVal::Vector(lo_v));
                Ok(())
            }
            Op::IAddCarry | Op::ISubBorrow => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let is_sub = inst.op == Op::ISubBorrow;
                let a = self.eval_val(ops[2])?.as_components();
                let b = self.eval_val(ops[3])?.as_components();
                if a.is_empty() || a.len() != b.len() {
                    return Err(CompileError::Unsupported(
                        "OpIAddCarry/OpISubBorrow requires non-empty equal-length operands".into(),
                    ));
                }
                let (int_w, is_signed) = self
                    .value_type_id(ops[2])
                    .and_then(|t| self.int_scalar_info(t))
                    .unwrap_or((32, false));
                let mut res_v = Vec::with_capacity(a.len());
                let mut cb_v = Vec::with_capacity(a.len());
                if int_w == 64 || self.fb.func.dfg.value_type(a[0]) == types::I64 {
                    for i in 0..a.len() {
                        let (r, flag) = if is_sub {
                            let diff = self.fb.ins().isub(a[i], b[i]);
                            let lt = self.fb.ins().icmp(IntCC::UnsignedLessThan, a[i], b[i]);
                            (diff, lt)
                        } else {
                            // The sum wrapped iff it is below either operand.
                            let sum = self.fb.ins().iadd(a[i], b[i]);
                            let lt = self.fb.ins().icmp(IntCC::UnsignedLessThan, sum, a[i]);
                            (sum, lt)
                        };
                        res_v.push(r);
                        cb_v.push(self.fb.ins().uextend(types::I64, flag));
                    }
                } else {
                    for i in 0..a.len() {
                        // Carry and borrow are unsigned, whatever the operand type.
                        let na = self.normalize_small_int_vec(a[i], int_w, false);
                        let nb = self.normalize_small_int_vec(b[i], int_w, false);
                        let mut r = self.zero_vec(types::I32X4);
                        let mut cb = self.zero_vec(types::I32X4);
                        for lane in 0..4u8 {
                            let sa = self.fb.ins().extractlane(na, lane);
                            let sb = self.fb.ins().extractlane(nb, lane);
                            if is_sub {
                                let diff = self.fb.ins().isub(sa, sb);
                                let lt = self.fb.ins().icmp(IntCC::UnsignedLessThan, sa, sb);
                                let one = self.fb.ins().iconst(types::I32, 1);
                                let zero = self.fb.ins().iconst(types::I32, 0);
                                let brw = self.fb.ins().select(lt, one, zero);
                                r = self.fb.ins().insertlane(r, diff, lane);
                                cb = self.fb.ins().insertlane(cb, brw, lane);
                            } else {
                                let a64 = self.fb.ins().uextend(types::I64, sa);
                                let b64 = self.fb.ins().uextend(types::I64, sb);
                                let sum64 = self.fb.ins().iadd(a64, b64);
                                let s32 = self.fb.ins().ireduce(types::I32, sum64);
                                let c64 = self.fb.ins().ushr_imm_u(sum64, int_w as i64);
                                let c32 = self.fb.ins().ireduce(types::I32, c64);
                                r = self.fb.ins().insertlane(r, s32, lane);
                                cb = self.fb.ins().insertlane(cb, c32, lane);
                            }
                        }
                        res_v.push(self.normalize_small_int_vec(r, int_w, is_signed));
                        cb_v.push(cb);
                    }
                }
                res_v.extend_from_slice(&cb_v);
                self.define_ssa(rid, rt, SimdVal::Vector(res_v));
                Ok(())
            }
            Op::AccessChain | Op::InBoundsAccessChain => self.emit_access_chain(inst),
            Op::PtrAccessChain | Op::InBoundsPtrAccessChain => self.emit_ptr_access_chain(inst),
            Op::ConvertUToPtr => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                // SPIR-V §3.32.11: OpConvertUToPtr is only valid for PhysicalStorageBuffer.
                let pointee_ty = match self.spv.types.get(&rt) {
                    Some(SpirvType::Pointer {
                        storage_class: StorageClass::PhysicalStorageBuffer,
                        pointee_ty,
                    }) => *pointee_ty,
                    _ => {
                        return Err(CompileError::Unsupported(format!(
                            "OpConvertUToPtr is only permitted for PhysicalStorageBuffer pointers (got %{rt})"
                        )));
                    }
                };
                let comps = self.eval_val(ops[2])?.as_components();
                if comps.is_empty() {
                    return Err(CompileError::Unsupported(
                        "OpConvertUToPtr requires non-empty integer operand".into(),
                    ));
                }
                let addrs =
                    if comps.len() >= 4 && self.fb.func.dfg.value_type(comps[0]) == types::I64 {
                        [comps[0], comps[1], comps[2], comps[3]]
                    } else if self.fb.func.dfg.value_type(comps[0]) == types::I32X4 {
                        let mut out = [Value::from_u32(0); 4];
                        for lane in 0..4u8 {
                            let s = self.fb.ins().extractlane(comps[0], lane);
                            out[lane as usize] = self.fb.ins().uextend(types::I64, s);
                        }
                        out
                    } else {
                        return Err(CompileError::Unsupported(
                            "OpConvertUToPtr requires 32- or 64-bit integer operand".into(),
                        ));
                    };
                self.define_raw_addr_ptr(rid, rt, addrs, None, pointee_ty, false, false);
                self.define_ssa(rid, rt, SimdVal::Vector(addrs.to_vec()));
                Ok(())
            }
            Op::ConvertPtrToU => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                #[cfg(feature = "hardened")]
                {
                    if self.ptr_storage_class(ops[2]) != Some(StorageClass::PhysicalStorageBuffer) {
                        return Err(CompileError::Unsupported(
                            "hardened: OpConvertPtrToU only permitted on PhysicalStorageBuffer"
                                .into(),
                        ));
                    }
                }
                let addrs = if let Ok(ptr) = self.resolve_ptr(ops[2]) {
                    self.emit_ptr_to_raw_addrs(&ptr)?.to_vec()
                } else {
                    self.eval_val(ops[2])?.as_components()
                };
                if addrs.len() < 4
                    || !addrs
                        .iter()
                        .take(4)
                        .all(|&a| self.fb.func.dfg.value_type(a) == types::I64)
                {
                    return Err(CompileError::Unsupported(
                        "OpConvertPtrToU requires 64-bit pointer operand".into(),
                    ));
                }
                let out = if self.is_i64_scalar(rt) {
                    SimdVal::Vector(addrs)
                } else {
                    let mut v = self.splat_i32(0);
                    for lane in 0..4u8 {
                        let s = self.fb.ins().ireduce(types::I32, addrs[lane as usize]);
                        v = self.fb.ins().insertlane(v, s, lane);
                    }
                    SimdVal::Scalar(v)
                };
                self.define_ssa(rid, rt, out);
                Ok(())
            }
            Op::ConvertUToAccelerationStructureKHR => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let comps = self.eval_val(ops[2])?.as_components();
                if comps.is_empty() {
                    return Err(CompileError::Unsupported(
                        "OpConvertUToAccelerationStructureKHR requires non-empty integer operand"
                            .into(),
                    ));
                }
                let ptrs = if comps.len() >= 4
                    && self.fb.func.dfg.value_type(comps[0]) == types::I64
                {
                    vec![comps[0], comps[1], comps[2], comps[3]]
                } else if comps.len() >= 2
                    && self.fb.func.dfg.value_type(comps[0]) == types::I32X4
                    && self.fb.func.dfg.value_type(comps[1]) == types::I32X4
                {
                    // uvec2(lo, hi) -> u64 per lane
                    let mut out = Vec::with_capacity(4);
                    for lane in 0..4u8 {
                        let lo = self.fb.ins().extractlane(comps[0], lane);
                        let hi = self.fb.ins().extractlane(comps[1], lane);
                        let lo64 = self.fb.ins().uextend(types::I64, lo);
                        let hi64 = self.fb.ins().uextend(types::I64, hi);
                        let hi_sh = self.fb.ins().ishl_imm_u(hi64, 32);
                        out.push(self.fb.ins().bor(lo64, hi_sh));
                    }
                    out
                } else if self.fb.func.dfg.value_type(comps[0]) == types::I32X4 {
                    let mut out = Vec::with_capacity(4);
                    for lane in 0..4u8 {
                        let lo = self.fb.ins().extractlane(comps[0], lane);
                        out.push(self.fb.ins().uextend(types::I64, lo));
                    }
                    out
                } else {
                    return Err(CompileError::Unsupported(
                        "OpConvertUToAccelerationStructureKHR requires u64 or uvec2 operand".into(),
                    ));
                };
                #[cfg(feature = "hardened")]
                let ptrs: Vec<Value> = ptrs
                    .into_iter()
                    .map(|p| {
                        let call = self.fb.ins().call(self.math.hardened_check_as, &[p]);
                        self.fb.inst_results(call)[0]
                    })
                    .collect();
                self.define_ssa(rid, rt, SimdVal::Vector(ptrs));
                Ok(())
            }
            Op::RayQueryInitializeKHR => self.emit_ray_query_init(ops),
            Op::RayQueryProceedKHR => self.emit_ray_query_proceed(inst),
            Op::RayQueryTerminateKHR => {
                let &rq = ops.first().ok_or_else(|| {
                    CompileError::Unsupported("OpRayQueryTerminateKHR requires 1 operand".into())
                })?;
                self.emit_ray_query_simple(rq, self.math.rq_terminate)
            }
            Op::RayQueryConfirmIntersectionKHR => {
                let &rq = ops.first().ok_or_else(|| {
                    CompileError::Unsupported(
                        "OpRayQueryConfirmIntersectionKHR requires 1 operand".into(),
                    )
                })?;
                self.emit_ray_query_simple(rq, self.math.rq_confirm)
            }
            Op::RayQueryGenerateIntersectionKHR => self.emit_ray_query_generate(ops),
            Op::RayQueryGetRayTMinKHR => {
                self.emit_ray_query_get(inst, crate::rt::RQ_PROP_RAY_T_MIN, false)
            }
            Op::RayQueryGetRayFlagsKHR => {
                self.emit_ray_query_get(inst, crate::rt::RQ_PROP_RAY_FLAGS, false)
            }
            Op::RayQueryGetWorldRayOriginKHR => {
                self.emit_ray_query_get(inst, crate::rt::RQ_PROP_WORLD_RAY_ORIGIN, false)
            }
            Op::RayQueryGetWorldRayDirectionKHR => {
                self.emit_ray_query_get(inst, crate::rt::RQ_PROP_WORLD_RAY_DIRECTION, false)
            }
            Op::RayQueryGetIntersectionTypeKHR => {
                self.emit_ray_query_get(inst, crate::rt::RQ_PROP_INTERSECTION_TYPE, true)
            }
            Op::RayQueryGetIntersectionTKHR => {
                self.emit_ray_query_get(inst, crate::rt::RQ_PROP_INTERSECTION_T, true)
            }
            Op::RayQueryGetIntersectionInstanceCustomIndexKHR => {
                self.emit_ray_query_get(inst, crate::rt::RQ_PROP_INSTANCE_CUSTOM_INDEX, true)
            }
            Op::RayQueryGetIntersectionInstanceIdKHR => {
                self.emit_ray_query_get(inst, crate::rt::RQ_PROP_INSTANCE_ID, true)
            }
            Op::RayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR => {
                self.emit_ray_query_get(inst, crate::rt::RQ_PROP_INSTANCE_SBT_OFFSET, true)
            }
            Op::RayQueryGetIntersectionGeometryIndexKHR => {
                self.emit_ray_query_get(inst, crate::rt::RQ_PROP_GEOMETRY_INDEX, true)
            }
            Op::RayQueryGetIntersectionPrimitiveIndexKHR => {
                self.emit_ray_query_get(inst, crate::rt::RQ_PROP_PRIMITIVE_INDEX, true)
            }
            Op::RayQueryGetIntersectionBarycentricsKHR => {
                self.emit_ray_query_get(inst, crate::rt::RQ_PROP_BARYCENTRICS, true)
            }
            Op::RayQueryGetIntersectionFrontFaceKHR => {
                self.emit_ray_query_get(inst, crate::rt::RQ_PROP_FRONT_FACE, true)
            }
            Op::RayQueryGetIntersectionCandidateAABBOpaqueKHR => {
                self.emit_ray_query_get(inst, crate::rt::RQ_PROP_CANDIDATE_AABB_OPAQUE, false)
            }
            Op::RayQueryGetIntersectionObjectRayOriginKHR => {
                self.emit_ray_query_get(inst, crate::rt::RQ_PROP_OBJECT_RAY_ORIGIN, true)
            }
            Op::RayQueryGetIntersectionObjectRayDirectionKHR => {
                self.emit_ray_query_get(inst, crate::rt::RQ_PROP_OBJECT_RAY_DIRECTION, true)
            }
            Op::RayQueryGetIntersectionObjectToWorldKHR => {
                self.emit_ray_query_get(inst, crate::rt::RQ_PROP_OBJECT_TO_WORLD, true)
            }
            Op::RayQueryGetIntersectionWorldToObjectKHR => {
                self.emit_ray_query_get(inst, crate::rt::RQ_PROP_WORLD_TO_OBJECT, true)
            }
            Op::RayQueryGetIntersectionTriangleVertexPositionsKHR => {
                self.emit_ray_query_get(inst, crate::rt::RQ_PROP_TRIANGLE_VERTICES, true)
            }
            Op::Load => self.emit_load(inst),
            Op::Store => self.emit_store(inst),
            Op::ExtInst => self.emit_ext_inst(inst),

            // Screen-space 2×2 quad derivatives (exact single-quad lane diffs!)
            Op::DPdx | Op::DPdxCoarse | Op::DPdxFine => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let a = self.eval_val(ops[2])?;
                let r = self.map_unary(&a, |s, v| s.emit_quad_deriv(v, false));
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::DPdy | Op::DPdyCoarse | Op::DPdyFine => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let a = self.eval_val(ops[2])?;
                let r = self.map_unary(&a, |s, v| s.emit_quad_deriv(v, true));
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::Fwidth | Op::FwidthCoarse | Op::FwidthFine => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let a = self.eval_val(ops[2])?;
                let r = self.map_unary(&a, |s, v| {
                    let dx = s.emit_quad_deriv(v, false);
                    let dy = s.emit_quad_deriv(v, true);
                    let adx = s.fb.ins().fabs(dx);
                    let ady = s.fb.ins().fabs(dy);
                    s.fb.ins().fadd(adx, ady)
                });
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::DemoteToHelperInvocation => {
                self.uses_discard = true;
                let em = self.fb.use_var(self.exec_mask_var);
                let not_em = self.fb.ins().bnot(em);
                if let Some(flv) = self.fs_live_mask_var {
                    let live = self.fb.use_var(flv);
                    let new_live = self.fb.ins().band(live, not_em);
                    self.fb.def_var(flv, new_live);
                }
                Ok(())
            }
            Op::IsHelperInvocationEXT => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let live = self
                    .fs_live_mask_var
                    .map(|flv| self.fb.use_var(flv))
                    .unwrap_or_else(|| self.splat_i32(-1));
                let is_helper = self.fb.ins().bnot(live);
                self.define_ssa(rid, rt, SimdVal::Scalar(is_helper));
                Ok(())
            }

            // Float arithmetic
            Op::FAdd => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let (a, b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                let r = self.map_binary(&a, &b, |s, x, y| s.fb.ins().fadd(x, y));
                let r = self.maybe_round_f16(r, rt);
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::FSub => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let (a, b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                let r = self.map_binary(&a, &b, |s, x, y| s.fb.ins().fsub(x, y));
                let r = self.maybe_round_f16(r, rt);
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::FMul | Op::VectorTimesScalar | Op::MatrixTimesScalar => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let (a, b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                let r = self.map_binary(&a, &b, |s, x, y| s.fb.ins().fmul(x, y));
                let r = self.maybe_round_f16(r, rt);
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::OuterProduct => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let col = self.eval_val(ops[2])?.as_components();
                let row = self.eval_val(ops[3])?.as_components();
                let mut out = Vec::with_capacity(col.len() * row.len());
                for &rv in &row {
                    for &cv in &col {
                        out.push(self.fb.ins().fmul(cv, rv));
                    }
                }
                let r = self.maybe_round_f16(SimdVal::Vector(out), rt);
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::MatrixTimesVector => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let m = self.eval_val(ops[2])?.as_components();
                let v = self.eval_val(ops[3])?.as_components();
                let cols = v.len();
                let rows = m.len() / cols.max(1);
                if cols == 0 || rows == 0 || cols.saturating_mul(rows) > m.len() {
                    return Err(CompileError::Unsupported(
                        "OpMatrixTimesVector dimension mismatch".into(),
                    ));
                }
                let mut out = Vec::with_capacity(rows);
                for r in 0..rows {
                    let mut acc = self.fb.ins().fmul(m[r], v[0]);
                    for c in 1..cols {
                        acc = self.fast_fma(m[c * rows + r], v[c], acc);
                    }
                    out.push(acc);
                }
                let r = self.maybe_round_f16(SimdVal::Vector(out), rt);
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::VectorTimesMatrix => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let v = self.eval_val(ops[2])?.as_components();
                let m = self.eval_val(ops[3])?.as_components();
                let rows = v.len();
                let cols = m.len() / rows.max(1);
                if rows == 0 || cols == 0 || cols.saturating_mul(rows) > m.len() {
                    return Err(CompileError::Unsupported(
                        "OpVectorTimesMatrix dimension mismatch".into(),
                    ));
                }
                let mut out = Vec::with_capacity(cols);
                for c in 0..cols {
                    let mut acc = self.fb.ins().fmul(v[0], m[c * rows]);
                    for r in 1..rows {
                        acc = self.fast_fma(v[r], m[c * rows + r], acc);
                    }
                    out.push(acc);
                }
                let r = self.maybe_round_f16(SimdVal::Vector(out), rt);
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::MatrixTimesMatrix => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let a = self.eval_val(ops[2])?.as_components();
                let b = self.eval_val(ops[3])?.as_components();
                let (rows_a, cols_b) = match self.spv.types.get(&rt) {
                    Some(SpirvType::Matrix { col_ty, col_count }) => (
                        self.type_component_types(*col_ty).len(),
                        *col_count as usize,
                    ),
                    _ => (4, 4),
                };
                let k_dim = a.len() / rows_a.max(1);
                if rows_a == 0
                    || cols_b == 0
                    || k_dim == 0
                    || k_dim.saturating_mul(rows_a) > a.len()
                    || cols_b.saturating_mul(k_dim) > b.len()
                {
                    return Err(CompileError::Unsupported(
                        "OpMatrixTimesMatrix dimension mismatch".into(),
                    ));
                }
                let mut out = Vec::with_capacity(rows_a * cols_b);
                for cb in 0..cols_b {
                    for ra in 0..rows_a {
                        let mut acc = self.fb.ins().fmul(a[ra], b[cb * k_dim]);
                        for k in 1..k_dim {
                            acc = self.fast_fma(a[k * rows_a + ra], b[cb * k_dim + k], acc);
                        }
                        out.push(acc);
                    }
                }
                let r = self.maybe_round_f16(SimdVal::Vector(out), rt);
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::Transpose => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let m = self.eval_val(ops[2])?.as_components();
                let (out_rows, out_cols) = match self.spv.types.get(&rt) {
                    Some(SpirvType::Matrix { col_ty, col_count }) => (
                        self.type_component_types(*col_ty).len(),
                        *col_count as usize,
                    ),
                    _ => (4, 4),
                };
                // Input has `in_rows = out_cols`, `in_cols = out_rows`.
                let in_rows = out_cols;
                if out_rows.saturating_mul(out_cols) > m.len() {
                    return Err(CompileError::Unsupported(
                        "OpTranspose dimension mismatch".into(),
                    ));
                }
                let mut out = Vec::with_capacity(out_rows * out_cols);
                for c in 0..out_cols {
                    for r in 0..out_rows {
                        out.push(m[r * in_rows + c]);
                    }
                }
                self.define_ssa(rid, rt, SimdVal::Vector(out));
                Ok(())
            }
            Op::FDiv => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let const_div = self.try_const_uniform_f32(ops[3]);
                let (a, b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                let bs = b.as_components();
                let is_f32x4 = bs
                    .first()
                    .is_some_and(|&v| self.fb.func.dfg.value_type(v) == types::F32X4);
                let r = if !self.spv.uses_float_controls
                    && is_f32x4
                    && const_div.is_some_and(|c| c != 0.0 && c.is_finite() && (1.0 / c).is_finite())
                {
                    let inv = self.splat_f32(1.0 / const_div.unwrap());
                    self.map_unary(&a, |s, x| s.fb.ins().fmul(x, inv))
                } else if !self.spv.uses_float_controls
                    && is_f32x4
                    && bs.len() >= 2
                    && bs[1..].iter().all(|&v| v == bs[0])
                {
                    let one = self.splat_f32(1.0);
                    let inv = self.fb.ins().fdiv(one, bs[0]);
                    self.map_unary(&a, |s, x| s.fb.ins().fmul(x, inv))
                } else {
                    self.map_binary(&a, &b, |s, x, y| s.fb.ins().fdiv(x, y))
                };
                let r = self.maybe_round_f16(r, rt);
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::FRem => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let (a, b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                let r = self.map_binary(&a, &b, |s, x, y| {
                    let q = s.fb.ins().fdiv(x, y);
                    let t = s.fb.ins().trunc(q);
                    let p = s.fb.ins().fmul(y, t);
                    s.fb.ins().fsub(x, p)
                });
                let r = self.maybe_round_f16(r, rt);
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::FMod => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let (a, b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                let r = self.map_binary(&a, &b, |s, x, y| {
                    let q = s.fb.ins().fdiv(x, y);
                    let fl = s.fb.ins().floor(q);
                    let p = s.fb.ins().fmul(y, fl);
                    s.fb.ins().fsub(x, p)
                });
                let r = self.maybe_round_f16(r, rt);
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::FNegate => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let a = self.eval_val(ops[2])?;
                let r = self.map_unary(&a, |s, x| s.fb.ins().fneg(x));
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::Dot => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let a = self.eval_val(ops[2])?.as_components();
                let b = self.eval_val(ops[3])?.as_components();
                if a.is_empty() || a.len() != b.len() {
                    return Err(CompileError::Unsupported(
                        "OpDot requires non-empty equal-length vector operands".into(),
                    ));
                }
                let mut acc = self.fb.ins().fmul(a[0], b[0]);
                for (&x, &y) in a[1..].iter().zip(b[1..].iter()) {
                    acc = self.fast_fma(x, y, acc);
                }
                let r = self.maybe_round_f16(SimdVal::Scalar(acc), rt);
                self.define_ssa(rid, rt, r);
                Ok(())
            }

            // Integer arithmetic & bitwise
            Op::IAdd => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let (a, b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                let r = self.map_binary(&a, &b, |s, x, y| {
                    // Place `iadd_pairwise` (4x8-bit packed dot product tree) on the left of `iadd`
                    // so Cranelift ISLE folds into AArch64 `sdot`/`usdot` and x86-64 `vpdpbusd`.
                    let y_is_dot = matches!(
                        s.fb.func.dfg.value_def(y),
                        cranelift_codegen::ir::ValueDef::Result(di, 0)
                            if s.fb.func.dfg.insts[di].opcode()
                                == cranelift_codegen::ir::Opcode::IaddPairwise
                    );
                    if y_is_dot {
                        s.fb.ins().iadd(y, x)
                    } else {
                        s.fb.ins().iadd(x, y)
                    }
                });
                let r = self.normalize_int_result(r, rt);
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::ISub => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let (a, b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                let r = self.map_binary(&a, &b, |s, x, y| s.fb.ins().isub(x, y));
                let r = self.normalize_int_result(r, rt);
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::IMul => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let (a, b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                let r = self.map_binary(&a, &b, |s, x, y| s.fb.ins().imul(x, y));
                let r = self.normalize_int_result(r, rt);
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::SNegate => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let a = self.eval_val(ops[2])?;
                let r = self.map_unary(&a, |s, x| s.fb.ins().ineg(x));
                let r = self.normalize_int_result(r, rt);
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::SDiv => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let (mut a, mut b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                if let Some((w, _)) = self.int_scalar_info(rt) {
                    if w == 8 || w == 16 {
                        a = self.map_unary(&a, |s, v| s.normalize_small_int_vec(v, w, true));
                        b = self.map_unary(&b, |s, v| s.normalize_small_int_vec(v, w, true));
                    }
                }
                let r = self.map_binary(&a, &b, |s, x, y| s.emit_safe_idiv(x, y, true, false));
                let r = self.normalize_int_result(r, rt);
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::UDiv => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let (mut a, mut b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                let int_w = self.int_scalar_info(rt).map(|(w, _)| w).unwrap_or(32);
                if int_w == 8 || int_w == 16 {
                    a = self.map_unary(&a, |s, v| s.normalize_small_int_vec(v, int_w, false));
                    b = self.map_unary(&b, |s, v| s.normalize_small_int_vec(v, int_w, false));
                }
                let a_comps = a.as_components();
                let b_comps = b.as_components();
                let r = if !a_comps.is_empty()
                    && self.fb.func.dfg.value_type(a_comps[0]) == types::I32X4
                {
                    let mut out = Vec::with_capacity(a_comps.len());
                    for (c, (&x, &y)) in a_comps.iter().zip(b_comps.iter()).enumerate() {
                        let d_opt = self.const_u32_component(ops[3], c).map(|v| match int_w {
                            8 => v & 0xFF,
                            16 => v & 0xFFFF,
                            _ => v,
                        });
                        let v = if let Some(d) = d_opt.filter(|&d| d > 0 && d.is_power_of_two()) {
                            let k = d.trailing_zeros() as i64;
                            if k == 0 {
                                x
                            } else {
                                self.fb.ins().ushr_imm_u(x, k)
                            }
                        } else {
                            self.emit_safe_idiv(x, y, false, false)
                        };
                        out.push(v);
                    }
                    if out.len() == 1 {
                        SimdVal::Scalar(out[0])
                    } else {
                        SimdVal::Vector(out)
                    }
                } else {
                    let av = if a_comps.len() == 1 {
                        SimdVal::Scalar(a_comps[0])
                    } else {
                        SimdVal::Vector(a_comps)
                    };
                    let bv = if b_comps.len() == 1 {
                        SimdVal::Scalar(b_comps[0])
                    } else {
                        SimdVal::Vector(b_comps)
                    };
                    self.map_binary(&av, &bv, |s, x, y| s.emit_safe_idiv(x, y, false, false))
                };
                let r = self.normalize_int_result(r, rt);
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::SRem => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let (mut a, mut b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                if let Some((w, _)) = self.int_scalar_info(rt) {
                    if w == 8 || w == 16 {
                        a = self.map_unary(&a, |s, v| s.normalize_small_int_vec(v, w, true));
                        b = self.map_unary(&b, |s, v| s.normalize_small_int_vec(v, w, true));
                    }
                }
                let r = self.map_binary(&a, &b, |s, x, y| s.emit_safe_idiv(x, y, true, true));
                let r = self.normalize_int_result(r, rt);
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::SMod => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let (mut a, mut b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                if let Some((w, _)) = self.int_scalar_info(rt) {
                    if w == 8 || w == 16 {
                        a = self.map_unary(&a, |s, v| s.normalize_small_int_vec(v, w, true));
                        b = self.map_unary(&b, |s, v| s.normalize_small_int_vec(v, w, true));
                    }
                }
                let r = self.map_binary(&a, &b, |s, x, y| {
                    let rem = s.emit_safe_idiv(x, y, true, true);
                    if s.fb.func.dfg.value_type(rem) == types::I64 {
                        let nz = s.fb.ins().icmp_imm_u(IntCC::NotEqual, rem, 0);
                        let xor = s.fb.ins().bxor(rem, y);
                        let diff_sign = s.fb.ins().icmp_imm_u(IntCC::SignedLessThan, xor, 0);
                        let need_adj = s.fb.ins().band(nz, diff_sign);
                        let adj = s.fb.ins().iadd(rem, y);
                        s.fb.ins().select(need_adj, adj, rem)
                    } else {
                        let zero = s.splat_i32(0);
                        let nz = s.fb.ins().icmp(IntCC::NotEqual, rem, zero);
                        let xor = s.fb.ins().bxor(rem, y);
                        let diff_sign = s.fb.ins().icmp(IntCC::SignedLessThan, xor, zero);
                        let need_adj = s.fb.ins().band(nz, diff_sign);
                        let adj = s.fb.ins().iadd(rem, y);
                        s.masked_select(need_adj, adj, rem)
                    }
                });
                let r = self.normalize_int_result(r, rt);
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::UMod => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let (mut a, mut b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                let int_w = self.int_scalar_info(rt).map(|(w, _)| w).unwrap_or(32);
                if int_w == 8 || int_w == 16 {
                    a = self.map_unary(&a, |s, v| s.normalize_small_int_vec(v, int_w, false));
                    b = self.map_unary(&b, |s, v| s.normalize_small_int_vec(v, int_w, false));
                }
                let a_comps = a.as_components();
                let b_comps = b.as_components();
                let r = if !a_comps.is_empty()
                    && self.fb.func.dfg.value_type(a_comps[0]) == types::I32X4
                {
                    let mut out = Vec::with_capacity(a_comps.len());
                    for (c, (&x, &y)) in a_comps.iter().zip(b_comps.iter()).enumerate() {
                        let d_opt = self.const_u32_component(ops[3], c).map(|v| match int_w {
                            8 => v & 0xFF,
                            16 => v & 0xFFFF,
                            _ => v,
                        });
                        let v = if let Some(d) = d_opt.filter(|&d| d > 0 && d.is_power_of_two()) {
                            if d == 1 {
                                self.splat_i32(0)
                            } else {
                                let m = self.splat_i32((d - 1) as i32);
                                self.fb.ins().band(x, m)
                            }
                        } else {
                            self.emit_safe_idiv(x, y, false, true)
                        };
                        out.push(v);
                    }
                    if out.len() == 1 {
                        SimdVal::Scalar(out[0])
                    } else {
                        SimdVal::Vector(out)
                    }
                } else {
                    let av = if a_comps.len() == 1 {
                        SimdVal::Scalar(a_comps[0])
                    } else {
                        SimdVal::Vector(a_comps)
                    };
                    let bv = if b_comps.len() == 1 {
                        SimdVal::Scalar(b_comps[0])
                    } else {
                        SimdVal::Vector(b_comps)
                    };
                    self.map_binary(&av, &bv, |s, x, y| s.emit_safe_idiv(x, y, false, true))
                };
                let r = self.normalize_int_result(r, rt);
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::BitwiseAnd | Op::LogicalAnd => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let (a, b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                let r = self.map_binary(&a, &b, |s, x, y| s.fb.ins().band(x, y));
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::BitwiseOr | Op::LogicalOr => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let (a, b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                let r = self.map_binary(&a, &b, |s, x, y| s.fb.ins().bor(x, y));
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::BitwiseXor => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let (a, b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                let r = self.map_binary(&a, &b, |s, x, y| s.fb.ins().bxor(x, y));
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::Not | Op::LogicalNot => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let a = self.eval_val(ops[2])?;
                let r = self.map_unary(&a, |s, x| s.fb.ins().bnot(x));
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::ShiftLeftLogical => self.emit_shift(inst, 0),
            Op::ShiftRightLogical => self.emit_shift(inst, 1),
            Op::ShiftRightArithmetic => self.emit_shift(inst, 2),

            Op::IEqual | Op::LogicalEqual => self.emit_icmp(inst, IntCC::Equal),
            Op::INotEqual | Op::LogicalNotEqual => self.emit_icmp(inst, IntCC::NotEqual),
            Op::UGreaterThan => self.emit_icmp(inst, IntCC::UnsignedGreaterThan),
            Op::UGreaterThanEqual => self.emit_icmp(inst, IntCC::UnsignedGreaterThanOrEqual),
            Op::ULessThan => self.emit_icmp(inst, IntCC::UnsignedLessThan),
            Op::ULessThanEqual => self.emit_icmp(inst, IntCC::UnsignedLessThanOrEqual),
            Op::SGreaterThan => self.emit_icmp(inst, IntCC::SignedGreaterThan),
            Op::SGreaterThanEqual => self.emit_icmp(inst, IntCC::SignedGreaterThanOrEqual),
            Op::SLessThan => self.emit_icmp(inst, IntCC::SignedLessThan),
            Op::SLessThanEqual => self.emit_icmp(inst, IntCC::SignedLessThanOrEqual),

            Op::All => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let comps = self.eval_val(ops[2])?.as_components();
                if comps.is_empty() {
                    return Err(CompileError::Unsupported(
                        "OpAll requires non-empty boolean vector operand".into(),
                    ));
                }
                let mut acc = comps[0];
                for &c in &comps[1..] {
                    acc = self.fb.ins().band(acc, c);
                }
                self.define_ssa(rid, rt, SimdVal::Scalar(acc));
                Ok(())
            }
            Op::Any => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let comps = self.eval_val(ops[2])?.as_components();
                if comps.is_empty() {
                    return Err(CompileError::Unsupported(
                        "OpAny requires non-empty boolean vector operand".into(),
                    ));
                }
                let mut acc = comps[0];
                for &c in &comps[1..] {
                    acc = self.fb.ins().bor(acc, c);
                }
                self.define_ssa(rid, rt, SimdVal::Scalar(acc));
                Ok(())
            }
            Op::IsNan => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let a = self.eval_val(ops[2])?;
                let r = self.map_unary(&a, |s, x| s.fb.ins().fcmp(FloatCC::NotEqual, x, x));
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::IsInf => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let a = self.eval_val(ops[2])?;
                let r = self.map_unary(&a, |s, x| {
                    let bits = s.fb.ins().bitcast(types::I32X4, MemFlagsData::new(), x);
                    let mask = s.splat_i32(0x7FFF_FFFF);
                    let abs_b = s.fb.ins().band(bits, mask);
                    let inf_b = s.splat_i32(0x7F80_0000);
                    s.fb.ins().icmp(IntCC::Equal, abs_b, inf_b)
                });
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::QuantizeToF16 => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let a = self.eval_val(ops[2])?;
                let r = self.map_unary(&a, |s, x| s.emit_f32x4_op_quantize_to_f16(x));
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::Ordered => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let (a, b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                let r = self.map_binary(&a, &b, |s, x, y| {
                    let xn = s.fb.ins().fcmp(FloatCC::NotEqual, x, x);
                    let yn = s.fb.ins().fcmp(FloatCC::NotEqual, y, y);
                    let any_n = s.fb.ins().bor(xn, yn);
                    s.fb.ins().bnot(any_n)
                });
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::Unordered => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let (a, b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                let r = self.map_binary(&a, &b, |s, x, y| {
                    let xn = s.fb.ins().fcmp(FloatCC::NotEqual, x, x);
                    let yn = s.fb.ins().fcmp(FloatCC::NotEqual, y, y);
                    s.fb.ins().bor(xn, yn)
                });
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::FOrdEqual => self.emit_fcmp(inst, FloatCC::Equal),
            Op::FOrdNotEqual => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let (a, b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                let r = self.map_binary(&a, &b, |s, x, y| {
                    let ne = s.fb.ins().fcmp(FloatCC::NotEqual, x, y);
                    let xn = s.fb.ins().fcmp(FloatCC::NotEqual, x, x);
                    let yn = s.fb.ins().fcmp(FloatCC::NotEqual, y, y);
                    let any_n = s.fb.ins().bor(xn, yn);
                    let ord = s.fb.ins().bnot(any_n);
                    s.fb.ins().band(ne, ord)
                });
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::FOrdLessThan => self.emit_fcmp(inst, FloatCC::LessThan),
            Op::FOrdLessThanEqual => self.emit_fcmp(inst, FloatCC::LessThanOrEqual),
            Op::FOrdGreaterThan => self.emit_fcmp(inst, FloatCC::GreaterThan),
            Op::FOrdGreaterThanEqual => self.emit_fcmp(inst, FloatCC::GreaterThanOrEqual),
            Op::FUnordEqual => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let (a, b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                let r = self.map_binary(&a, &b, |s, x, y| {
                    let eq = s.fb.ins().fcmp(FloatCC::Equal, x, y);
                    let xn = s.fb.ins().fcmp(FloatCC::NotEqual, x, x);
                    let yn = s.fb.ins().fcmp(FloatCC::NotEqual, y, y);
                    let any_n = s.fb.ins().bor(xn, yn);
                    s.fb.ins().bor(eq, any_n)
                });
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::FUnordNotEqual => self.emit_fcmp(inst, FloatCC::NotEqual),
            Op::FUnordLessThan => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let (a, b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                let r = self.map_binary(&a, &b, |s, x, y| {
                    let ge = s.fb.ins().fcmp(FloatCC::GreaterThanOrEqual, x, y);
                    s.fb.ins().bnot(ge)
                });
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::FUnordLessThanEqual => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let (a, b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                let r = self.map_binary(&a, &b, |s, x, y| {
                    let gt = s.fb.ins().fcmp(FloatCC::GreaterThan, x, y);
                    s.fb.ins().bnot(gt)
                });
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::FUnordGreaterThan => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let (a, b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                let r = self.map_binary(&a, &b, |s, x, y| {
                    let le = s.fb.ins().fcmp(FloatCC::LessThanOrEqual, x, y);
                    s.fb.ins().bnot(le)
                });
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::FUnordGreaterThanEqual => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let (a, b) = (self.eval_val(ops[2])?, self.eval_val(ops[3])?);
                let r = self.map_binary(&a, &b, |s, x, y| {
                    let lt = s.fb.ins().fcmp(FloatCC::LessThan, x, y);
                    s.fb.ins().bnot(lt)
                });
                self.define_ssa(rid, rt, r);
                Ok(())
            }

            Op::Select => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let cond = self.eval_val(ops[2])?.as_components();
                if let Some(SpirvType::Pointer {
                    storage_class,
                    pointee_ty,
                }) = self.spv.types.get(&rt).cloned()
                {
                    self.verify_ptr_storage_class(rt, ops[3], "OpSelect")?;
                    self.verify_ptr_storage_class(rt, ops[4], "OpSelect")?;
                    if is_first_class_ptr_sc(storage_class) {
                        if let (Ok(pt), Ok(pf)) =
                            (self.resolve_ptr(ops[3]), self.resolve_ptr(ops[4]))
                        {
                            if let (Ok((at, bt)), Ok((af, bf))) = (
                                self.emit_ptr_to_raw_addrs_and_bounds(&pt),
                                self.emit_ptr_to_raw_addrs_and_bounds(&pf),
                            ) {
                                let c = cond[0];
                                let blended_addrs = self.masked_select_slice(c, &at, &af);
                                // Only keep static bounds when BOTH arms are bounded; for
                                // non-PhysicalStorageBuffer pointers fail closed if either arm
                                // lacks bounds so provenance can never be stripped to unbounded.
                                let bounds_vals = if let (
                                    Some((bt_lo, bt_hi)),
                                    Some((bf_lo, bf_hi)),
                                ) = (bt, bf)
                                {
                                    let blo = self.masked_select_slice(c, &bt_lo, &bf_lo);
                                    let bhi = self.masked_select_slice(c, &bt_hi, &bf_hi);
                                    Some((
                                        [blo[0], blo[1], blo[2], blo[3]],
                                        [bhi[0], bhi[1], bhi[2], bhi[3]],
                                    ))
                                } else if storage_class != StorageClass::PhysicalStorageBuffer {
                                    return Err(CompileError::Unsupported(format!(
                                        "OpSelect on logical pointer %{rt} ({storage_class:?}) requires bounded provenance on both arms"
                                    )));
                                } else {
                                    None
                                };
                                let either_image =
                                    matches!(pt, PtrVal::RawAddr { is_image: true, .. })
                                        || matches!(pf, PtrVal::RawAddr { is_image: true, .. });
                                let either_ro =
                                    self.ptr_is_readonly(&pt) || self.ptr_is_readonly(&pf);
                                self.define_raw_addr_ptr(
                                    rid,
                                    rt,
                                    [
                                        blended_addrs[0],
                                        blended_addrs[1],
                                        blended_addrs[2],
                                        blended_addrs[3],
                                    ],
                                    bounds_vals,
                                    pointee_ty,
                                    either_image,
                                    either_ro,
                                );
                                if storage_class == StorageClass::PhysicalStorageBuffer {
                                    self.define_ssa(rid, rt, SimdVal::Vector(blended_addrs));
                                }
                                return Ok(());
                            }
                        }
                    }
                    return Err(CompileError::Unsupported(format!(
                        "OpSelect on unsupported pointer type %{rt} ({storage_class:?})"
                    )));
                }
                let t = self.eval_val(ops[3])?.as_components();
                let f = self.eval_val(ops[4])?.as_components();
                if cond.is_empty() || t.len() != f.len() {
                    return Err(CompileError::Unsupported(
                        "OpSelect operand component count mismatch".into(),
                    ));
                }
                let mut vs = Vec::with_capacity(t.len());
                let mut pos = 0usize;
                let mut ci = 0usize;
                while pos < t.len() {
                    let c = cond.get(ci).copied().unwrap_or(cond[0]);
                    if self.fb.func.dfg.value_type(t[pos]) == types::I64 && pos + 4 <= t.len() {
                        let blended =
                            self.masked_select_slice(c, &t[pos..pos + 4], &f[pos..pos + 4]);
                        vs.extend(blended);
                        pos += 4;
                    } else {
                        vs.push(self.masked_select(c, t[pos], f[pos]));
                        pos += 1;
                    }
                    ci += 1;
                }
                let r = if vs.len() == 1 {
                    SimdVal::Scalar(vs[0])
                } else {
                    SimdVal::Vector(vs)
                };
                self.define_ssa(rid, rt, r);
                Ok(())
            }

            Op::UConvert | Op::SConvert => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let signed = inst.op == Op::SConvert;
                let src_comps = self.eval_val(ops[2])?.as_components();
                let src_is_64 = !src_comps.is_empty()
                    && self.fb.func.dfg.value_type(src_comps[0]) == types::I64;
                let src_w = self
                    .value_type_id(ops[2])
                    .and_then(|t| self.int_scalar_info(t))
                    .map(|(w, _)| w)
                    .unwrap_or(if src_is_64 { 64 } else { 32 });
                let (dst_w, dst_signed) = self.int_scalar_info(rt).unwrap_or((32, signed));
                let dst_is_64 = dst_w == 64;

                let out = match (src_is_64, dst_is_64) {
                    (true, true) => SimdVal::Vector(src_comps),
                    (false, true) => {
                        let mut res = Vec::with_capacity(src_comps.len() * 4);
                        for &sv_raw in &src_comps {
                            // Narrow 8/16-bit sources must be zero-extended (OpUConvert) or
                            // sign-extended (OpSConvert) from `src_w` before widening to I64.
                            let sv = if src_w == 8 || src_w == 16 {
                                self.normalize_small_int_vec(sv_raw, src_w, signed)
                            } else {
                                sv_raw
                            };
                            for lane in 0..4u8 {
                                let s = self.fb.ins().extractlane(sv, lane);
                                let ext = if signed {
                                    self.fb.ins().sextend(types::I64, s)
                                } else {
                                    self.fb.ins().uextend(types::I64, s)
                                };
                                res.push(ext);
                            }
                        }
                        SimdVal::Vector(res)
                    }
                    (true, false) => {
                        let n_logical = src_comps.len() / 4;
                        let mut res = Vec::with_capacity(n_logical);
                        for c in 0..n_logical {
                            let mut v = self.splat_i32(0);
                            for lane in 0..4u8 {
                                let s = self
                                    .fb
                                    .ins()
                                    .ireduce(types::I32, src_comps[c * 4 + lane as usize]);
                                v = self.fb.ins().insertlane(v, s, lane);
                            }
                            let v = self.normalize_small_int_vec(v, dst_w, dst_signed);
                            res.push(v);
                        }
                        if res.len() == 1 {
                            SimdVal::Scalar(res[0])
                        } else {
                            SimdVal::Vector(res)
                        }
                    }
                    (false, false) => {
                        let res: Vec<Value> = src_comps
                            .into_iter()
                            .map(|v| {
                                let widened = if (src_w == 8 || src_w == 16) && dst_w > src_w {
                                    self.normalize_small_int_vec(v, src_w, signed)
                                } else {
                                    v
                                };
                                self.normalize_small_int_vec(widened, dst_w, dst_signed)
                            })
                            .collect();
                        if res.len() == 1 {
                            SimdVal::Scalar(res[0])
                        } else {
                            SimdVal::Vector(res)
                        }
                    }
                };
                self.define_ssa(rid, rt, out);
                Ok(())
            }
            Op::FConvert => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let src_id = ops[2];
                let a = self.eval_val(src_id)?;
                let dst_w = self.float_scalar_width(rt).unwrap_or(32);
                let src_w = self
                    .value_type_id(src_id)
                    .and_then(|t| self.float_scalar_width(t))
                    .unwrap_or(32);
                let use_rtz = self.rounding_mode_rtz_16
                    || self
                        .spv
                        .decorations
                        .get(&rid)
                        .and_then(|d| d.fp_rounding_mode)
                        == Some(1);
                let src_already_exact_f16 = self.exact_f16_ssa.contains(&src_id)
                    || (src_w == 16 && self.spv.consts.contains_key(&src_id));
                let out = if dst_w == 16 {
                    if src_already_exact_f16 || (!use_rtz && Self::fast_f16_enabled()) {
                        a
                    } else if !use_rtz {
                        self.map_unary(&a, |s, v| s.emit_f32x4_quantize_f16_rte(v))
                    } else {
                        self.map_unary(&a, |s, v| {
                            let f2h = s.math.f32_to_f16_rtz;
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
                } else {
                    a
                };
                if dst_w == 16 || src_already_exact_f16 {
                    self.exact_f16_ssa.insert(rid);
                }
                self.define_ssa(rid, rt, out);
                Ok(())
            }

            Op::ConvertSToF | Op::ConvertUToF => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let signed = inst.op == Op::ConvertSToF;
                let a = self.eval_val(ops[2])?.as_components();
                let src_w = self
                    .value_type_id(ops[2])
                    .and_then(|t| self.int_scalar_info(t))
                    .map(|(w, _)| w)
                    .unwrap_or(32);
                let is_64 = !a.is_empty() && self.fb.func.dfg.value_type(a[0]) == types::I64;
                let r = if is_64 {
                    let n = a.len() / 4;
                    let mut vs = Vec::with_capacity(n);
                    for c in 0..n {
                        let mut v = self.zero_vec(types::F32X4);
                        for lane in 0..4u8 {
                            let s = a[c * 4 + lane as usize];
                            let f = if signed {
                                self.fb.ins().fcvt_from_sint(types::F32, s)
                            } else {
                                self.fb.ins().fcvt_from_uint(types::F32, s)
                            };
                            v = self.fb.ins().insertlane(v, f, lane);
                        }
                        vs.push(v);
                    }
                    if vs.len() == 1 {
                        SimdVal::Scalar(vs[0])
                    } else {
                        SimdVal::Vector(vs)
                    }
                } else {
                    let av = if a.len() == 1 {
                        SimdVal::Scalar(a[0])
                    } else {
                        SimdVal::Vector(a)
                    };
                    self.map_unary(&av, |s, x| {
                        let norm = if src_w == 8 || src_w == 16 {
                            s.normalize_small_int_vec(x, src_w, signed)
                        } else {
                            x
                        };
                        if signed {
                            s.fb.ins().fcvt_from_sint(types::F32X4, norm)
                        } else {
                            s.fb.ins().fcvt_from_uint(types::F32X4, norm)
                        }
                    })
                };
                let r = self.maybe_round_f16(r, rt);
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::ConvertFToS | Op::ConvertFToU => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let signed = inst.op == Op::ConvertFToS;
                let a = self.eval_val(ops[2])?.as_components();
                let (dst_w, dst_signed) = self.int_scalar_info(rt).unwrap_or((32, signed));
                let r = if dst_w == 64 {
                    let mut vs = Vec::with_capacity(a.len() * 4);
                    for &fv in &a {
                        for lane in 0..4u8 {
                            let f = self.fb.ins().extractlane(fv, lane);
                            let i = if signed {
                                self.fb.ins().fcvt_to_sint_sat(types::I64, f)
                            } else {
                                self.fb.ins().fcvt_to_uint_sat(types::I64, f)
                            };
                            vs.push(i);
                        }
                    }
                    SimdVal::Vector(vs)
                } else {
                    let mut vs = Vec::with_capacity(a.len());
                    for &fv in &a {
                        let iv = if signed {
                            self.fb.ins().fcvt_to_sint_sat(types::I32X4, fv)
                        } else {
                            self.fb.ins().fcvt_to_uint_sat(types::I32X4, fv)
                        };
                        vs.push(self.normalize_small_int_vec(iv, dst_w, dst_signed));
                    }
                    if vs.len() == 1 {
                        SimdVal::Scalar(vs[0])
                    } else {
                        SimdVal::Vector(vs)
                    }
                };
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::Bitcast => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let src_ty_id = self.value_type_id(ops[2]).unwrap_or(0);
                let src_sc = self.ptr_storage_class(ops[2]);
                if let Some(SpirvType::Pointer {
                    storage_class: dst_sc,
                    pointee_ty: dst_pt,
                }) = self.spv.types.get(&rt).cloned()
                {
                    if dst_sc != StorageClass::PhysicalStorageBuffer || src_sc.is_some() {
                        // Pointer-to-pointer cast within the same storage class: preserve pointer
                        // provenance, bounds, `is_image`, `is_readonly` and the matrix layout, and
                        // forbid re-typing locals containing non-BDA logical pointers.
                        // Only an integer cast to `PhysicalStorageBuffer` falls through.
                        self.verify_ptr_storage_class(rt, ops[2], "OpBitcast")?;
                        let p = self.resolve_ptr(ops[2])?;
                        if let PtrVal::Local {
                            pointee_ty: src_pt,
                            ptr_bounds,
                            ..
                        } = &p
                        {
                            if (ptr_bounds.is_some()
                                || self.type_contains_non_bda_ptr(*src_pt)
                                || self.type_contains_non_bda_ptr(dst_pt))
                                && *src_pt != dst_pt
                            {
                                return Err(CompileError::Unsupported(format!(
                                    "OpBitcast cannot re-type local variable containing non-PhysicalStorageBuffer pointers (%{src_pt} -> %{dst_pt})"
                                )));
                            }
                        }
                        // An array of descriptors is not memory that can be read as another type.
                        if matches!(&p, PtrVal::Buffer { is_desc_array: true, pointee_ty, .. }
                            if *pointee_ty != dst_pt)
                        {
                            return Err(CompileError::Unsupported(
                                "OpBitcast cannot re-type an array of descriptors".into(),
                            ));
                        }
                        let cloned = self.clone_ptr_fresh(p).with_pointee_ty(dst_pt);
                        self.define_ptr(rid, rt, cloned);
                        return Ok(());
                    }
                } else if src_sc.is_some_and(|sc| sc != StorageClass::PhysicalStorageBuffer) {
                    return Err(CompileError::Unsupported(
                        "OpBitcast cannot convert non-PhysicalStorageBuffer pointer to non-pointer"
                            .into(),
                    ));
                }
                let src = self.eval_val(ops[2])?.as_components();
                let dst_tys = self.type_component_types(rt);
                let bitcast_layout = |ty: u32| -> Option<(u32, usize)> {
                    match self.spv.types.get(&ty) {
                        Some(SpirvType::Int {
                            width: 8 | 16 | 32 | 64,
                            ..
                        }) => Some((ty, 1)),
                        Some(SpirvType::Float { width: 16 | 32 }) => Some((ty, 1)),
                        Some(SpirvType::Pointer {
                            storage_class: StorageClass::PhysicalStorageBuffer,
                            ..
                        }) => Some((ty, 1)),
                        Some(SpirvType::Vector { elem_ty, count })
                            if *count >= 2 && *count <= 16 =>
                        {
                            match self.spv.types.get(elem_ty) {
                                Some(SpirvType::Int {
                                    width: 8 | 16 | 32 | 64,
                                    ..
                                }) => Some((*elem_ty, *count as usize)),
                                Some(SpirvType::Float { width: 16 | 32 }) => {
                                    Some((*elem_ty, *count as usize))
                                }
                                _ => None,
                            }
                        }
                        _ => None,
                    }
                };
                let Some((src_elem_ty, src_cnt)) = bitcast_layout(src_ty_id) else {
                    return Err(CompileError::Unsupported(format!(
                        "OpBitcast unsupported source type %{src_ty_id}"
                    )));
                };
                let Some((dst_elem_ty, dst_cnt)) = bitcast_layout(rt) else {
                    return Err(CompileError::Unsupported(format!(
                        "OpBitcast unsupported result type %{rt}"
                    )));
                };
                let (src_kind, src_ebytes) = self.mem_elem_kind(src_elem_ty);
                let (dst_kind, dst_ebytes) = self.mem_elem_kind(dst_elem_ty);
                let src_total_bytes = src_cnt.checked_mul(src_ebytes as usize);
                let dst_total_bytes = dst_cnt.checked_mul(dst_ebytes as usize);
                if src_total_bytes.is_none() || src_total_bytes != dst_total_bytes {
                    return Err(CompileError::Unsupported(format!(
                        "OpBitcast total bit-width mismatch ({src_cnt}*{}B vs {dst_cnt}*{}B)",
                        src_ebytes, dst_ebytes
                    )));
                }
                let expected_src_len = if src_kind == MemElemKind::I64 {
                    src_cnt * 4
                } else {
                    src_cnt
                };
                if src.len() != expected_src_len {
                    return Err(CompileError::Unsupported(format!(
                        "OpBitcast operand component count mismatch ({} vs {expected_src_len})",
                        src.len()
                    )));
                }
                let needs_repack = src_ebytes != dst_ebytes
                    || src_cnt != dst_cnt
                    || src_kind == MemElemKind::F16
                    || dst_kind == MemElemKind::F16;
                let src_is_64 =
                    !src.is_empty() && self.fb.func.dfg.value_type(src[0]) == types::I64;
                let dst_is_64 = !dst_tys.is_empty() && dst_tys[0] == types::I64;
                let r = if !src_is_64 && dst_is_64 && src.len() == 2 && src_ebytes == 4 {
                    // uvec2 -> u64 / PhysicalStorageBuffer ptr
                    let lo_v = if self.fb.func.dfg.value_type(src[0]) == types::F32X4 {
                        self.fb
                            .ins()
                            .bitcast(types::I32X4, MemFlagsData::new(), src[0])
                    } else {
                        src[0]
                    };
                    let hi_v = if self.fb.func.dfg.value_type(src[1]) == types::F32X4 {
                        self.fb
                            .ins()
                            .bitcast(types::I32X4, MemFlagsData::new(), src[1])
                    } else {
                        src[1]
                    };
                    let mut out = Vec::with_capacity(4);
                    for lane in 0..4u8 {
                        let lo32 = self.fb.ins().extractlane(lo_v, lane);
                        let hi32 = self.fb.ins().extractlane(hi_v, lane);
                        let lo64 = self.fb.ins().uextend(types::I64, lo32);
                        let hi64 = self.fb.ins().uextend(types::I64, hi32);
                        let hi_sh = self.fb.ins().ishl_imm_u(hi64, 32);
                        out.push(self.fb.ins().bor(lo64, hi_sh));
                    }
                    SimdVal::Vector(out)
                } else if src_is_64 && !dst_is_64 && dst_tys.len() == 2 && dst_ebytes == 4 {
                    // u64 / ptr -> uvec2
                    let mut lo_v = self.splat_i32(0);
                    let mut hi_v = self.splat_i32(0);
                    for lane in 0..4u8 {
                        let lo32 = self.fb.ins().ireduce(types::I32, src[lane as usize]);
                        let hi64 = self.fb.ins().ushr_imm_u(src[lane as usize], 32);
                        let hi32 = self.fb.ins().ireduce(types::I32, hi64);
                        lo_v = self.fb.ins().insertlane(lo_v, lo32, lane);
                        hi_v = self.fb.ins().insertlane(hi_v, hi32, lane);
                    }
                    let lo_out = if dst_tys[0] == types::F32X4 {
                        self.fb
                            .ins()
                            .bitcast(types::F32X4, MemFlagsData::new(), lo_v)
                    } else {
                        lo_v
                    };
                    let hi_out = if dst_tys[1] == types::F32X4 {
                        self.fb
                            .ins()
                            .bitcast(types::F32X4, MemFlagsData::new(), hi_v)
                    } else {
                        hi_v
                    };
                    SimdVal::Vector(vec![lo_out, hi_out])
                } else if needs_repack {
                    if src_cnt.saturating_mul(src_ebytes as usize) > 64
                        || dst_cnt.saturating_mul(dst_ebytes as usize) > 64
                    {
                        return Err(CompileError::Unsupported(
                            "OpBitcast repack operand exceeds 64-byte scratch limit".into(),
                        ));
                    }
                    // Pure 4-lane SIMD fast paths for common 8/16/f16 <-> 32-bit bitcasts
                    // (eliminates per-lane stack-scratch store-to-load forwarding stalls).
                    if src_cnt == 2
                        && src_ebytes == 2
                        && dst_cnt == 1
                        && dst_ebytes == 4
                        && dst_kind != MemElemKind::F16
                        && src.len() >= 2
                    {
                        // u16vec2 / i16vec2 / f16vec2 -> u32 / i32 / f32 (`pack32`)
                        let (s0, s1) = if src_kind == MemElemKind::F16 {
                            (
                                self.emit_f32x4_to_f16x4_preserve_nan(src[0]),
                                self.emit_f32x4_to_f16x4_preserve_nan(src[1]),
                            )
                        } else {
                            (src[0], src[1])
                        };
                        let m16 = self.splat_i32(0xFFFF);
                        let lo = self.fb.ins().band(s0, m16);
                        let hi = self.fb.ins().ishl_imm_u(s1, 16);
                        let packed = self.fb.ins().bor(lo, hi);
                        let out = if dst_kind == MemElemKind::F32 {
                            self.fb
                                .ins()
                                .bitcast(types::F32X4, MemFlagsData::new(), packed)
                        } else {
                            packed
                        };
                        SimdVal::Scalar(out)
                    } else if src_cnt == 4
                        && src_ebytes == 1
                        && dst_cnt == 1
                        && dst_ebytes == 4
                        && dst_kind != MemElemKind::F16
                        && src.len() >= 4
                    {
                        // u8vec4 / i8vec4 -> u32 / i32 / f32 (`pack32`)
                        let m8 = self.splat_i32(0xFF);
                        let b0 = self.fb.ins().band(src[0], m8);
                        let b1_m = self.fb.ins().band(src[1], m8);
                        let b1 = self.fb.ins().ishl_imm_u(b1_m, 8);
                        let b2_m = self.fb.ins().band(src[2], m8);
                        let b2 = self.fb.ins().ishl_imm_u(b2_m, 16);
                        let b3 = self.fb.ins().ishl_imm_u(src[3], 24);
                        let p01 = self.fb.ins().bor(b0, b1);
                        let p23 = self.fb.ins().bor(b2, b3);
                        let packed = self.fb.ins().bor(p01, p23);
                        let out = if dst_kind == MemElemKind::F32 {
                            self.fb
                                .ins()
                                .bitcast(types::F32X4, MemFlagsData::new(), packed)
                        } else {
                            packed
                        };
                        SimdVal::Scalar(out)
                    } else if src_cnt == 1
                        && src_ebytes == 4
                        && src_kind != MemElemKind::F16
                        && dst_cnt == 2
                        && dst_ebytes == 2
                        && !src.is_empty()
                    {
                        // u32 / i32 / f32 -> u16vec2 / i16vec2 / f16vec2 (`unpack16`)
                        let v = if self.fb.func.dfg.value_type(src[0]) == types::F32X4 {
                            self.fb
                                .ins()
                                .bitcast(types::I32X4, MemFlagsData::new(), src[0])
                        } else {
                            src[0]
                        };
                        match dst_kind {
                            MemElemKind::I16 => {
                                let lo_sh = self.fb.ins().ishl_imm_u(v, 16);
                                let lo = self.fb.ins().sshr_imm_u(lo_sh, 16);
                                let hi = self.fb.ins().sshr_imm_u(v, 16);
                                SimdVal::Vector(vec![lo, hi])
                            }
                            MemElemKind::U16 => {
                                let m16 = self.splat_i32(0xFFFF);
                                let lo = self.fb.ins().band(v, m16);
                                let hi = self.fb.ins().ushr_imm_u(v, 16);
                                SimdVal::Vector(vec![lo, hi])
                            }
                            MemElemKind::F16 => {
                                let m16 = self.splat_i32(0xFFFF);
                                let lo_u = self.fb.ins().band(v, m16);
                                let hi_u = self.fb.ins().ushr_imm_u(v, 16);
                                SimdVal::Vector(vec![
                                    self.emit_f16x4_to_f32x4(lo_u),
                                    self.emit_f16x4_to_f32x4(hi_u),
                                ])
                            }
                            _ => unreachable!(),
                        }
                    } else if src_cnt == 1
                        && src_ebytes == 4
                        && src_kind != MemElemKind::F16
                        && dst_cnt == 4
                        && dst_ebytes == 1
                        && !src.is_empty()
                    {
                        // u32 / i32 / f32 -> u8vec4 / i8vec4 (`unpack8`)
                        let v = if self.fb.func.dfg.value_type(src[0]) == types::F32X4 {
                            self.fb
                                .ins()
                                .bitcast(types::I32X4, MemFlagsData::new(), src[0])
                        } else {
                            src[0]
                        };
                        let mut out = Vec::with_capacity(4);
                        if dst_kind == MemElemKind::I8 {
                            for i in 0..4u32 {
                                let lsh = (24 - i * 8) as i64;
                                let sh = if lsh == 0 {
                                    v
                                } else {
                                    self.fb.ins().ishl_imm_u(v, lsh)
                                };
                                out.push(self.fb.ins().sshr_imm_u(sh, 24));
                            }
                        } else {
                            let m8 = self.splat_i32(0xFF);
                            for i in 0..4u32 {
                                let sh = if i == 0 {
                                    v
                                } else {
                                    self.fb.ins().ushr_imm_u(v, (i * 8) as i64)
                                };
                                out.push(if i == 3 {
                                    sh
                                } else {
                                    self.fb.ins().band(sh, m8)
                                });
                            }
                        }
                        SimdVal::Vector(out)
                    } else if src_cnt == dst_cnt
                        && src_ebytes == 2
                        && dst_ebytes == 2
                        && (src_kind == MemElemKind::F16 || dst_kind == MemElemKind::F16)
                        && src.len() >= src_cnt
                    {
                        // f16 <-> u16/i16 (scalar or vector)
                        let m16 = self.splat_i32(0xFFFF);
                        let mut out = Vec::with_capacity(dst_cnt);
                        for i in 0..dst_cnt {
                            let sv = src.get(i).copied().unwrap_or_else(|| self.splat_i32(0));
                            let dv = if src_kind == MemElemKind::F16 && dst_kind == MemElemKind::F16
                            {
                                sv
                            } else if src_kind == MemElemKind::F16 {
                                let h = self.emit_f32x4_to_f16x4_preserve_nan(sv);
                                if dst_kind == MemElemKind::I16 {
                                    self.normalize_small_int_vec(h, 16, true)
                                } else {
                                    self.fb.ins().band(h, m16)
                                }
                            } else {
                                let hu = self.fb.ins().band(sv, m16);
                                self.emit_f16x4_to_f32x4(hu)
                            };
                            out.push(dv);
                        }
                        if out.len() == 1 {
                            SimdVal::Scalar(out[0])
                        } else {
                            SimdVal::Vector(out)
                        }
                    } else {
                        // General packed/narrow/f16 bitcast via per-lane scratch memory roundtrip!
                        let base_ptr =
                            self.fb
                                .ins()
                                .stack_addr(self.ptr_ty, self.tex_scratch_slot, 0);
                        let dst_is_f32 = matches!(dst_kind, MemElemKind::F16 | MemElemKind::F32);
                        let dst_is_i64 = dst_kind == MemElemKind::I64;
                        let mut out_vecs: Vec<Value> = if dst_is_i64 {
                            vec![self.fb.ins().iconst(types::I64, 0); dst_cnt * 4]
                        } else {
                            let vty = if dst_is_f32 {
                                types::F32X4
                            } else {
                                types::I32X4
                            };
                            (0..dst_cnt).map(|_| self.zero_vec(vty)).collect()
                        };
                        for lane in 0..4u8 {
                            for c in 0..src_cnt {
                                let off = (c as i64) * (src_ebytes as i64);
                                let addr = if off == 0 {
                                    base_ptr
                                } else {
                                    self.fb.ins().iadd_imm_u(base_ptr, off)
                                };
                                let sv = if src_kind == MemElemKind::I64 {
                                    src[c * 4 + lane as usize]
                                } else {
                                    self.fb.ins().extractlane(src[c], lane)
                                };
                                self.emit_mem_store_at(addr, src_kind, sv);
                            }
                            for c in 0..dst_cnt {
                                let off = (c as i64) * (dst_ebytes as i64);
                                let addr = if off == 0 {
                                    base_ptr
                                } else {
                                    self.fb.ins().iadd_imm_u(base_ptr, off)
                                };
                                let dv = self.emit_mem_load_at(addr, dst_kind);
                                if dst_is_i64 {
                                    out_vecs[c * 4 + lane as usize] = dv;
                                } else {
                                    out_vecs[c] = self.fb.ins().insertlane(out_vecs[c], dv, lane);
                                }
                            }
                        }
                        if out_vecs.len() == 1 {
                            SimdVal::Scalar(out_vecs[0])
                        } else {
                            SimdVal::Vector(out_vecs)
                        }
                    }
                } else if src_is_64 && dst_is_64 {
                    SimdVal::Vector(src)
                } else {
                    let dst_ty = self.clif_scalar_vec_ty(dst_elem_ty);
                    let av = if src.len() == 1 {
                        SimdVal::Scalar(src[0])
                    } else {
                        SimdVal::Vector(src)
                    };
                    self.map_unary(&av, |s, x| {
                        if s.fb.func.dfg.value_type(x) == dst_ty {
                            x
                        } else {
                            s.fb.ins().bitcast(dst_ty, MemFlagsData::new(), x)
                        }
                    })
                };
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::CopyObject | Op::CopyLogical => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                if let Some(SpirvType::Pointer { .. }) = self.spv.types.get(&rt).cloned() {
                    self.verify_ptr_storage_class(rt, ops[2], "OpCopyObject")?;
                    let p = self.resolve_ptr(ops[2])?;
                    let cloned = self.clone_ptr_fresh(p);
                    self.define_ptr(rid, rt, cloned);
                    return Ok(());
                }
                if let Ok(res) = self.resolve_resource(ops[2]) {
                    self.resources.insert(rid, res);
                    self.ssa_types.insert(rid, rt);
                    return Ok(());
                }
                let a = self.eval_val(ops[2])?;
                self.define_ssa(rid, rt, a);
                Ok(())
            }
            Op::ReadClockKHR => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                // Cranelift never merges or moves a call, so every SPIR-V read stays a distinct
                // read at its own program point. The validator limits the scope operand to
                // Subgroup or Device, and one host clock serves both.
                let call = self.fb.ins().call(self.math.read_clock, &[]);
                let now = self.fb.inst_results(call)[0];
                let comps = if self.clif_scalar_vec_ty(rt) == types::I64 {
                    vec![now; 4]
                } else {
                    // `uvec2` result: x holds the low word and y the high word.
                    let lo = self.fb.ins().ireduce(types::I32, now);
                    let hi = self.fb.ins().ushr_imm_u(now, 32);
                    let hi = self.fb.ins().ireduce(types::I32, hi);
                    vec![
                        self.fb.ins().splat(types::I32X4, lo),
                        self.fb.ins().splat(types::I32X4, hi),
                    ]
                };
                // A loop runs this again for the lanes still inside, so only active lanes may
                // take the new value: a lane that left keeps its own last read. `define_ssa`
                // blends whenever inside a loop and listed in `loop_escaping_ids` (populated by
                // `declare_loop_clock_reads`); outside a loop it is a plain SSA definition.
                self.define_ssa(rid, rt, SimdVal::Vector(comps));
                Ok(())
            }
            Op::AssumeTrueKHR => Ok(()),
            Op::ExpectKHR => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let a = self.eval_val(ops[2])?;
                self.define_ssa(rid, rt, a);
                Ok(())
            }
            Op::PtrEqual | Op::PtrNotEqual => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let pa = self.resolve_ptr(ops[2])?;
                let pb = self.resolve_ptr(ops[3])?;
                #[cfg(feature = "hardened")]
                {
                    // Prevent cross-allocation host-VA probing via OpPtrEqual / OpPtrNotEqual
                    // while still supporting valid VariablePointers (RawAddr vs Buffer/Workgroup/dyn_binding).
                    let is_eq = inst.op == Op::PtrEqual;
                    if let (PtrVal::Local { storage: sa, .. }, PtrVal::Local { storage: sb, .. }) =
                        (&pa, &pb)
                    {
                        if !sa.same_allocation(sb) {
                            let sv = self.splat_i32(if is_eq { 0 } else { -1 });
                            self.define_ssa(rid, rt, SimdVal::Scalar(sv));
                            return Ok(());
                        }
                    } else if matches!(&pa, PtrVal::Local { .. })
                        || matches!(&pb, PtrVal::Local { .. })
                    {
                        let sv = self.splat_i32(if is_eq { 0 } else { -1 });
                        self.define_ssa(rid, rt, SimdVal::Scalar(sv));
                        return Ok(());
                    } else {
                        let (a, ba_opt) = self.emit_ptr_to_raw_addrs_and_bounds(&pa)?;
                        let (b, bb_opt) = self.emit_ptr_to_raw_addrs_and_bounds(&pb)?;
                        let ia = matches!(&pa, PtrVal::RawAddr { is_image: true, .. });
                        let ib = matches!(&pb, PtrVal::RawAddr { is_image: true, .. });
                        if ia != ib || ba_opt.is_some() != bb_opt.is_some() {
                            let sv = self.splat_i32(if is_eq { 0 } else { -1 });
                            self.define_ssa(rid, rt, SimdVal::Scalar(sv));
                            return Ok(());
                        }
                        let neg1 = self.fb.ins().iconst(types::I32, -1);
                        let zero = self.fb.ins().iconst(types::I32, 0);
                        let mut v = self.splat_i32(0);
                        for lane in 0..4u8 {
                            let li = lane as usize;
                            let eq_addr = self.fb.ins().icmp(IntCC::Equal, a[li], b[li]);
                            let eq_all =
                                if let (Some((ba, ea)), Some((bb, eb))) = (&ba_opt, &bb_opt) {
                                    let same_b = self.fb.ins().icmp(IntCC::Equal, ba[li], bb[li]);
                                    let same_e = self.fb.ins().icmp(IntCC::Equal, ea[li], eb[li]);
                                    let same_alloc = self.fb.ins().band(same_b, same_e);
                                    self.fb.ins().band(same_alloc, eq_addr)
                                } else {
                                    eq_addr
                                };
                            let m = if is_eq {
                                self.fb.ins().select(eq_all, neg1, zero)
                            } else {
                                self.fb.ins().select(eq_all, zero, neg1)
                            };
                            v = self.fb.ins().insertlane(v, m, lane);
                        }
                        self.define_ssa(rid, rt, SimdVal::Scalar(v));
                        return Ok(());
                    }
                }
                let a = self.emit_ptr_to_raw_addrs(&pa)?;
                let b = self.emit_ptr_to_raw_addrs(&pb)?;
                let cc = if inst.op == Op::PtrEqual {
                    IntCC::Equal
                } else {
                    IntCC::NotEqual
                };
                let neg1 = self.fb.ins().iconst(types::I32, -1);
                let zero = self.fb.ins().iconst(types::I32, 0);
                let mut v = self.splat_i32(0);
                for lane in 0..4u8 {
                    let cmp = self.fb.ins().icmp(cc, a[lane as usize], b[lane as usize]);
                    let m = self.fb.ins().select(cmp, neg1, zero);
                    v = self.fb.ins().insertlane(v, m, lane);
                }
                self.define_ssa(rid, rt, SimdVal::Scalar(v));
                Ok(())
            }
            Op::PtrDiff => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let pa = self.resolve_ptr(ops[2])?;
                let pb = self.resolve_ptr(ops[3])?;
                #[cfg(feature = "hardened")]
                let (a, b, hardened_bounds) = {
                    // Prevent cross-allocation host ASLR pointer leaks via OpPtrDiff while
                    // preserving valid VariablePointers (per-lane matching allocation bounds).
                    let ia = matches!(&pa, PtrVal::RawAddr { is_image: true, .. });
                    let ib = matches!(&pb, PtrVal::RawAddr { is_image: true, .. });
                    let (a, ba_opt) = self.emit_ptr_to_raw_addrs_and_bounds(&pa)?;
                    let (b, bb_opt) = self.emit_ptr_to_raw_addrs_and_bounds(&pb)?;
                    if ia || ib || ba_opt.is_some() != bb_opt.is_some() {
                        return Err(CompileError::Unsupported(
                            "hardened: OpPtrDiff requires pointers within the same allocation or PhysicalStorageBuffer"
                                .into(),
                        ));
                    }
                    let hb = match (ba_opt, bb_opt) {
                        (Some((ba, ea)), Some((bb, eb))) => Some((ba, ea, bb, eb)),
                        _ => None,
                    };
                    (a, b, hb)
                };
                #[cfg(not(feature = "hardened"))]
                let (a, b) = (
                    self.emit_ptr_to_raw_addrs(&pa)?,
                    self.emit_ptr_to_raw_addrs(&pb)?,
                );
                let ptr_ty = self.value_type_id(ops[2]).unwrap_or(0);
                let dec_stride = self
                    .spv
                    .decorations
                    .get(&ptr_ty)
                    .and_then(|d| d.array_stride)
                    .unwrap_or(0);
                let pointee_ty = match self.spv.types.get(&ptr_ty) {
                    Some(SpirvType::Pointer { pointee_ty, .. }) => *pointee_ty,
                    _ => match &pa {
                        PtrVal::RawAddr { pointee_ty, .. }
                        | PtrVal::Buffer { pointee_ty, .. }
                        | PtrVal::Workgroup { pointee_ty, .. }
                        | PtrVal::PushConstant { pointee_ty, .. } => *pointee_ty,
                        _ => 0,
                    },
                };
                let stride = if dec_stride != 0 {
                    dec_stride
                } else {
                    self.spv.type_byte_size(pointee_ty).max(1)
                } as i64;
                let stride_v = self.fb.ins().iconst(types::I64, stride);
                #[cfg(feature = "hardened")]
                let zero64 = self.fb.ins().iconst(types::I64, 0);
                let mut diffs = [Value::from_u32(0); 4];
                for lane in 0..4 {
                    let d = self.fb.ins().isub(a[lane], b[lane]);
                    let q = if stride == 1 {
                        d
                    } else {
                        self.fb.ins().sdiv(d, stride_v)
                    };
                    #[cfg(feature = "hardened")]
                    {
                        diffs[lane] =
                            if let Some((ref ba, ref ea, ref bb, ref eb)) = hardened_bounds {
                                let same_b = self.fb.ins().icmp(IntCC::Equal, ba[lane], bb[lane]);
                                let same_e = self.fb.ins().icmp(IntCC::Equal, ea[lane], eb[lane]);
                                let same_alloc = self.fb.ins().band(same_b, same_e);
                                self.fb.ins().select(same_alloc, q, zero64)
                            } else {
                                q
                            };
                    }
                    #[cfg(not(feature = "hardened"))]
                    {
                        diffs[lane] = q;
                    }
                }
                let (res_w, res_signed) = self.int_scalar_info(rt).unwrap_or((32, true));
                let out = if res_w == 64 {
                    SimdVal::Vector(diffs.to_vec())
                } else {
                    let mut v = self.splat_i32(0);
                    for lane in 0..4u8 {
                        let s = self.fb.ins().ireduce(types::I32, diffs[lane as usize]);
                        v = self.fb.ins().insertlane(v, s, lane);
                    }
                    SimdVal::Scalar(self.normalize_small_int_vec(v, res_w, res_signed))
                };
                self.define_ssa(rid, rt, out);
                Ok(())
            }
            Op::SDot | Op::UDot | Op::SUDot | Op::SDotAccSat | Op::UDotAccSat | Op::SUDotAccSat => {
                self.emit_integer_dot_product(inst)
            }
            Op::CopyMemory => {
                let dst_ptr = self.resolve_ptr(ops[0])?;
                let src_ptr = self.resolve_ptr(ops[1])?;
                let pointee_ty = Self::ptr_pointee_ty(&src_ptr);
                let dst_pointee_ty = Self::ptr_pointee_ty(&dst_ptr);
                if pointee_ty == 0 || dst_pointee_ty == 0 || pointee_ty != dst_pointee_ty {
                    return Err(CompileError::Unsupported(format!(
                        "OpCopyMemory requires matching valid pointee types (dst=%{dst_pointee_ty}, src=%{pointee_ty})"
                    )));
                }
                if self.type_contains_non_bda_ptr(pointee_ty)
                    || self.type_contains_non_bda_ptr(dst_pointee_ty)
                {
                    return Err(CompileError::Unsupported(
                        "OpCopyMemory is not permitted on types containing non-PhysicalStorageBuffer pointers".into(),
                    ));
                }
                if ops.len() > 2 {
                    self.fb.ins().fence();
                }
                let val = self.load_from_ptr(src_ptr, pointee_ty)?;
                let comps = val.as_components();
                self.emit_store_to_ptr(dst_ptr, &comps)?;
                if ops.len() > 2 {
                    self.fb.ins().fence();
                }
                Ok(())
            }

            Op::CopyMemorySized => self.emit_copy_memory_sized(inst),

            Op::CompositeConstruct => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let mut comps = Vec::new();
                for &cid in &ops[2..] {
                    comps.extend(self.eval_val(cid)?.as_components());
                }
                if !ops[2..].is_empty()
                    && ops[2..].iter().all(|cid| self.exact_f16_ssa.contains(cid))
                {
                    self.exact_f16_ssa.insert(rid);
                }
                self.define_ssa(rid, rt, SimdVal::Vector(comps));
                Ok(())
            }
            Op::CompositeExtract => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                if self.exact_f16_ssa.contains(&ops[2]) {
                    self.exact_f16_ssa.insert(rid);
                }
                let base = self.eval_val(ops[2])?.as_components();
                let mut cur_ty = self.value_type_id(ops[2]).unwrap_or(0);
                let mut offset = 0usize;
                for &raw_idx in &ops[3..] {
                    let idx = raw_idx as usize;
                    match self.spv.types.get(&cur_ty).cloned() {
                        Some(SpirvType::Matrix { col_ty, .. }) => {
                            let col_len = self.type_component_types(col_ty).len();
                            offset += idx * col_len;
                            cur_ty = col_ty;
                        }
                        Some(SpirvType::Array { elem_ty, .. }) => {
                            let elem_len = self.type_component_types(elem_ty).len();
                            offset += idx * elem_len;
                            cur_ty = elem_ty;
                        }
                        Some(SpirvType::Struct { member_tys, .. }) => {
                            if idx >= member_tys.len() {
                                return Err(CompileError::Unsupported(
                                    "OpCompositeExtract struct member index out of bounds".into(),
                                ));
                            }
                            for &m in &member_tys[..idx] {
                                offset += self.type_component_types(m).len();
                            }
                            cur_ty = member_tys[idx];
                        }
                        Some(SpirvType::Vector { elem_ty, .. }) => {
                            let step = if self.is_i64_scalar(elem_ty) { 4 } else { 1 };
                            offset += idx * step;
                            cur_ty = elem_ty;
                        }
                        _ => {
                            offset += idx;
                        }
                    }
                }
                let out_len = self.type_component_types(rt).len().max(1);
                if offset.saturating_add(out_len) > base.len() {
                    return Err(CompileError::Unsupported(
                        "OpCompositeExtract index out of bounds".into(),
                    ));
                }
                let val = if out_len == 1 {
                    SimdVal::Scalar(base[offset])
                } else {
                    SimdVal::Vector(base[offset..offset + out_len].to_vec())
                };
                self.define_ssa(rid, rt, val);
                Ok(())
            }
            Op::CompositeInsert => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let obj = self.eval_val(ops[2])?.as_components();
                let mut base = self.eval_val(ops[3])?.as_components();
                let mut cur_ty = self.value_type_id(ops[3]).unwrap_or(rt);
                let mut offset = 0usize;
                for &raw_idx in &ops[4..] {
                    let idx = raw_idx as usize;
                    match self.spv.types.get(&cur_ty).cloned() {
                        Some(SpirvType::Matrix { col_ty, .. }) => {
                            let col_len = self.type_component_types(col_ty).len();
                            offset += idx * col_len;
                            cur_ty = col_ty;
                        }
                        Some(SpirvType::Array { elem_ty, .. }) => {
                            let elem_len = self.type_component_types(elem_ty).len();
                            offset += idx * elem_len;
                            cur_ty = elem_ty;
                        }
                        Some(SpirvType::Struct { member_tys, .. }) => {
                            for &m in &member_tys[..idx.min(member_tys.len())] {
                                offset += self.type_component_types(m).len();
                            }
                            if idx < member_tys.len() {
                                cur_ty = member_tys[idx];
                            }
                        }
                        Some(SpirvType::Vector { elem_ty, .. }) => {
                            let step = if self.is_i64_scalar(elem_ty) { 4 } else { 1 };
                            offset += idx * step;
                            cur_ty = elem_ty;
                        }
                        _ => {
                            offset += idx * obj.len();
                        }
                    }
                }
                for (i, &v) in obj.iter().enumerate() {
                    if offset + i < base.len() {
                        base[offset + i] = v;
                    }
                }
                self.define_ssa(rid, rt, SimdVal::Vector(base));
                Ok(())
            }
            Op::VectorShuffle => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let v1 = self.eval_val(ops[2])?.as_components();
                let v2 = self.eval_val(ops[3])?.as_components();
                let step = if !v1.is_empty() && self.fb.func.dfg.value_type(v1[0]) == types::I64 {
                    4usize
                } else {
                    1usize
                };
                let n1 = v1.len() / step;
                let n2 = v2.len() / step;
                let elem_vty = v1
                    .first()
                    .or_else(|| v2.first())
                    .map(|&v| self.fb.func.dfg.value_type(v))
                    .unwrap_or(types::I32X4);
                let mut out = Vec::with_capacity((ops.len() - 4) * step);
                for &c in &ops[4..] {
                    if c == u32::MAX {
                        for _ in 0..step {
                            out.push(self.zero_vec(elem_vty));
                        }
                        continue;
                    }
                    let idx = c as usize;
                    if idx < n1 {
                        out.extend_from_slice(&v1[idx * step..(idx + 1) * step]);
                    } else if idx - n1 < n2 {
                        let j = idx - n1;
                        out.extend_from_slice(&v2[j * step..(j + 1) * step]);
                    } else {
                        for _ in 0..step {
                            out.push(self.zero_vec(elem_vty));
                        }
                    }
                }
                if self.exact_f16_ssa.contains(&ops[2]) && self.exact_f16_ssa.contains(&ops[3]) {
                    self.exact_f16_ssa.insert(rid);
                }
                self.define_ssa(rid, rt, SimdVal::Vector(out));
                Ok(())
            }
            Op::VectorExtractDynamic => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let vec_comps = self.eval_val(ops[2])?.as_components();
                let idx_v = self.eval_index_i32x4(ops[3])?;
                let step = if !vec_comps.is_empty()
                    && self.fb.func.dfg.value_type(vec_comps[0]) == types::I64
                {
                    4usize
                } else {
                    1usize
                };
                let n = vec_comps.len() / step;
                if n == 0 || vec_comps.len() < step {
                    return Err(CompileError::Unsupported(
                        "OpVectorExtractDynamic requires non-empty vector operand".into(),
                    ));
                }
                let mut acc = vec_comps[0..step].to_vec();
                for k in 1..n {
                    let kv = self.splat_i32(k as i32);
                    let eq = self.fb.ins().icmp(IntCC::Equal, idx_v, kv);
                    acc = self.masked_select_slice(eq, &vec_comps[k * step..(k + 1) * step], &acc);
                }
                let r = if acc.len() == 1 {
                    SimdVal::Scalar(acc[0])
                } else {
                    SimdVal::Vector(acc)
                };
                self.define_ssa(rid, rt, r);
                Ok(())
            }
            Op::VectorInsertDynamic => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let vec_comps = self.eval_val(ops[2])?.as_components();
                let ins_comps = self.eval_val(ops[3])?.as_components();
                let idx_v = self.eval_index_i32x4(ops[4])?;
                let step = ins_comps.len().max(1);
                if vec_comps.len() < step
                    || vec_comps.len() % step != 0
                    || ins_comps.is_empty()
                    || self.fb.func.dfg.value_type(vec_comps[0])
                        != self.fb.func.dfg.value_type(ins_comps[0])
                {
                    return Err(CompileError::Unsupported(
                        "OpVectorInsertDynamic operand type/width mismatch".into(),
                    ));
                }
                let n = vec_comps.len() / step;
                let mut out = Vec::with_capacity(vec_comps.len());
                for k in 0..n {
                    let kv = self.splat_i32(k as i32);
                    let eq = self.fb.ins().icmp(IntCC::Equal, idx_v, kv);
                    let blended = self.masked_select_slice(
                        eq,
                        &ins_comps,
                        &vec_comps[k * step..(k + 1) * step],
                    );
                    out.extend(blended);
                }
                self.define_ssa(rid, rt, SimdVal::Vector(out));
                Ok(())
            }

            // Geometry Shader primitive emission
            Op::EmitVertex | Op::EmitStreamVertex => {
                if self.stage != CompileStage::Geometry {
                    return Err(CompileError::Unsupported(format!(
                        "{:?} is only valid in Geometry shaders",
                        inst.op
                    )));
                }
                let stream_v = if inst.op == Op::EmitStreamVertex && !ops.is_empty() {
                    let sv = self.eval_val(ops[0])?.as_scalar()?;
                    if self.fb.func.dfg.value_type(sv) != types::I32X4 {
                        return Err(CompileError::Unsupported(
                            "OpEmitStreamVertex stream operand must be 32-bit int".into(),
                        ));
                    }
                    self.fb.ins().extractlane(sv, 0)
                } else {
                    self.fb.ins().iconst(types::I32, 0)
                };
                let fref = self.math.gs_emit_vertex;
                self.emit_gs_lane0_guarded(|this| {
                    this.fb.ins().call(fref, &[this.ctx_ptr, stream_v]);
                });
                Ok(())
            }
            Op::EndPrimitive | Op::EndStreamPrimitive => {
                if self.stage != CompileStage::Geometry {
                    return Err(CompileError::Unsupported(format!(
                        "{:?} is only valid in Geometry shaders",
                        inst.op
                    )));
                }
                let stream_v = if inst.op == Op::EndStreamPrimitive && !ops.is_empty() {
                    let sv = self.eval_val(ops[0])?.as_scalar()?;
                    if self.fb.func.dfg.value_type(sv) != types::I32X4 {
                        return Err(CompileError::Unsupported(
                            "OpEndStreamPrimitive stream operand must be 32-bit int".into(),
                        ));
                    }
                    self.fb.ins().extractlane(sv, 0)
                } else {
                    self.fb.ins().iconst(types::I32, 0)
                };
                let fref = self.math.gs_end_primitive;
                self.emit_gs_lane0_guarded(|this| {
                    this.fb.ins().call(fref, &[this.ctx_ptr, stream_v]);
                });
                Ok(())
            }

            Op::MemoryBarrier => {
                self.fb.ins().fence();
                if self.has_cross_strip_subgroup_ops && is_subgroup_memory_barrier(self.spv, ops) {
                    self.emit_subgroup_yield();
                    self.fb.ins().fence();
                }
                Ok(())
            }
            Op::ControlBarrier => {
                self.fb.ins().fence();
                if self.has_barrier_coroutine && is_workgroup_control_barrier(self.spv, ops) {
                    let phase_id = (self.barriers.len() + 1) as u32;
                    let save_blk = self.fb.create_block();
                    let resume_blk = self.fb.create_block();
                    self.fb.ins().jump(save_blk, &[]);
                    self.barriers.push((phase_id, save_blk, resume_blk));
                    self.live_bar_epoch = self.live_bar_epoch.saturating_add(1);
                    self.fb.switch_to_block(resume_blk);
                    self.fb.ins().fence();
                } else if self.has_cross_strip_subgroup_ops
                    && is_subgroup_control_barrier(self.spv, ops)
                {
                    self.emit_subgroup_yield();
                    self.fb.ins().fence();
                }
                Ok(())
            }

            // Subgroup Operations (subgroupSize = 4, 1 SIMD4 strip = 1 subgroup = 1 quad)
            Op::GroupNonUniformElect
            | Op::GroupNonUniformAll
            | Op::GroupNonUniformAny
            | Op::GroupNonUniformAllEqual
            | Op::GroupNonUniformBroadcast
            | Op::GroupNonUniformBroadcastFirst
            | Op::GroupNonUniformBallot
            | Op::GroupNonUniformInverseBallot
            | Op::GroupNonUniformBallotBitExtract
            | Op::GroupNonUniformBallotBitCount
            | Op::GroupNonUniformBallotFindLSB
            | Op::GroupNonUniformBallotFindMSB
            | Op::GroupNonUniformShuffle
            | Op::GroupNonUniformShuffleXor
            | Op::GroupNonUniformShuffleUp
            | Op::GroupNonUniformShuffleDown
            | Op::GroupNonUniformQuadBroadcast
            | Op::GroupNonUniformQuadSwap
            | Op::GroupNonUniformRotateKHR
            | Op::GroupNonUniformQuadAllKHR
            | Op::GroupNonUniformQuadAnyKHR
            | Op::GroupNonUniformIAdd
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
            | Op::GroupNonUniformLogicalXor => self.emit_subgroup_op(inst),

            // Descriptor / Texture / Storage Image / Buffer Length / Atomics
            Op::SampledImage => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let img = self.resolve_resource(ops[2])?;
                let samp = self.resolve_resource(ops[3])?;
                let (img_set, img_binding, img_arr_elem, img_dyn_binding, image_ty) = match img {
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
                            "OpSampledImage image operand is not an image".into(),
                        ))
                    }
                };
                let (samp_set, samp_binding, samp_arr_elem, samp_dyn_binding, samp_is_combined) =
                    match samp {
                        ResourceVal::Sampler {
                            set,
                            binding,
                            arr_elem,
                            dyn_binding,
                        } => (set, binding, arr_elem, dyn_binding, false),
                        ResourceVal::SampledImage {
                            samp_set,
                            samp_binding,
                            samp_arr_elem,
                            samp_dyn_binding,
                            samp_is_combined,
                            ..
                        } => (
                            samp_set,
                            samp_binding,
                            samp_arr_elem,
                            samp_dyn_binding,
                            samp_is_combined,
                        ),
                        _ => {
                            return Err(CompileError::Unsupported(
                                "OpSampledImage sampler operand is not a sampler".into(),
                            ))
                        }
                    };
                self.resources.insert(
                    rid,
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
                    },
                );
                self.ssa_types.insert(rid, rt);
                Ok(())
            }
            Op::Image => {
                let (rt, rid) = self.inst_result_pair(inst)?;
                let r = self.resolve_resource(ops[2])?;
                let img_res = match r {
                    ResourceVal::SampledImage {
                        img_set,
                        img_binding,
                        img_arr_elem,
                        img_dyn_binding,
                        image_ty,
                        ..
                    } => ResourceVal::Image {
                        set: img_set,
                        binding: img_binding,
                        arr_elem: img_arr_elem,
                        dyn_binding: img_dyn_binding,
                        image_ty,
                    },
                    ResourceVal::Image { .. } => r,
                    _ => {
                        return Err(CompileError::Unsupported(
                            "OpImage operand is not an image/sampled image".into(),
                        ))
                    }
                };
                self.resources.insert(rid, img_res);
                self.ssa_types.insert(rid, rt);
                Ok(())
            }
            Op::ImageTexelPointer => self.emit_image_texel_pointer(inst),
            Op::ImageSampleImplicitLod => self.emit_image_sample(inst, false, false, false),
            Op::ImageSampleExplicitLod => self.emit_image_sample(inst, true, false, false),
            Op::ImageSampleDrefImplicitLod => self.emit_image_sample(inst, false, true, false),
            Op::ImageSampleDrefExplicitLod => self.emit_image_sample(inst, true, true, false),
            Op::ImageSampleProjImplicitLod => self.emit_image_sample(inst, false, false, true),
            Op::ImageSampleProjExplicitLod => self.emit_image_sample(inst, true, false, true),
            Op::ImageSampleProjDrefImplicitLod => self.emit_image_sample(inst, false, true, true),
            Op::ImageSampleProjDrefExplicitLod => self.emit_image_sample(inst, true, true, true),
            Op::ImageGather => self.emit_image_gather(inst, false),
            Op::ImageDrefGather => self.emit_image_gather(inst, true),
            Op::ImageQueryLod => self.emit_image_query_lod(inst),
            Op::ImageFetch | Op::ImageRead => self.emit_image_fetch_or_read(inst),
            Op::ImageWrite => self.emit_image_write(inst),
            Op::ImageQuerySize => self.emit_image_query_size(inst, false, false),
            Op::ImageQuerySizeLod => self.emit_image_query_size(inst, true, false),
            Op::ImageQueryLevels => self.emit_image_query_size(inst, false, true),
            Op::ImageQuerySamples => self.emit_image_query_samples(inst),
            Op::ArrayLength => self.emit_array_length(inst),

            // Atomics
            Op::AtomicLoad => self.emit_atomic(inst, ATOMIC_OP_LOAD, true),
            Op::AtomicStore => self.emit_atomic(inst, ATOMIC_OP_STORE, false),
            Op::AtomicExchange => self.emit_atomic(inst, ATOMIC_OP_EXCHANGE, true),
            Op::AtomicCompareExchange | Op::AtomicCompareExchangeWeak => {
                self.emit_atomic(inst, ATOMIC_OP_COMPARE_EXCHANGE, true)
            }
            Op::AtomicIAdd | Op::AtomicIIncrement => self.emit_atomic(inst, ATOMIC_OP_IADD, true),
            Op::AtomicFAddEXT => self.emit_atomic(inst, ATOMIC_OP_FADD, true),
            Op::AtomicISub | Op::AtomicIDecrement => self.emit_atomic(inst, ATOMIC_OP_ISUB, true),
            Op::AtomicSMin => self.emit_atomic(inst, ATOMIC_OP_SMIN, true),
            Op::AtomicUMin => self.emit_atomic(inst, ATOMIC_OP_UMIN, true),
            Op::AtomicSMax => self.emit_atomic(inst, ATOMIC_OP_SMAX, true),
            Op::AtomicUMax => self.emit_atomic(inst, ATOMIC_OP_UMAX, true),
            Op::AtomicAnd => self.emit_atomic(inst, ATOMIC_OP_AND, true),
            Op::AtomicOr => self.emit_atomic(inst, ATOMIC_OP_OR, true),
            Op::AtomicXor => self.emit_atomic(inst, ATOMIC_OP_XOR, true),

            other => Err(CompileError::Unsupported(format!(
                "unsupported SPIR-V opcode {other:?}"
            ))),
        }
    }
}
