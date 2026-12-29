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

//! Software clipping, pull-model `TriangleSetup` (`P0/P10/P20`), fixed-size
//! `TriangleSetupPool`, 8×8 tile binning, and Z-order 2×2 quad rasterization.
//!
//! ## Module Map
//! - [`edges`]: Half-space edge equations, conservative super-tile culling, and portable
//!   `fearless_simd` 8×8 tile evaluators (1×, subpixel, and spill-free 4× MSAA).
//! - [`setup`]: `ClipVertex`, `TriangleSetup`, portable `fearless_simd` `pretransform_wave_soa`,
//!   and fixed-size `TriangleSetupPool`.
//! - [`clip`]: Sutherland–Hodgman clip-space triangle clipper and point/line quad expanders.
//! - [`wave_interp`]: Portable `fearless_simd` perspective varying pre-evaluation across 2×2 quads.

pub const TILE_SIZE: i32 = 8;
pub const TILE_SHIFT: u32 = 3;
pub const QUADS_PER_TILE: usize = 16;

/// Maximum user varying `vec4` locations supported between VS and FS (32 × 4 = 128 scalars).
pub const MAX_VARYING_LOCATIONS: usize = 32;
pub const MAX_USER_VARYING_SCALARS: usize = MAX_VARYING_LOCATIONS * 4;
pub const MAX_CLIP_DISTANCES: usize = 8;
pub const MAX_CULL_DISTANCES: usize = 8;
/// Varying scalar base slots reserved for perspective-correct fragment reads of
/// `gl_ClipDistance[0..8]` and `gl_CullDistance[0..8]`.
pub const CLIP_DIST_VARYING_BASE: usize = MAX_USER_VARYING_SCALARS;
pub const CULL_DIST_VARYING_BASE: usize = CLIP_DIST_VARYING_BASE + MAX_CLIP_DISTANCES;
pub const MAX_VARYING_SCALARS: usize =
    MAX_USER_VARYING_SCALARS + MAX_CLIP_DISTANCES + MAX_CULL_DISTANCES;

/// 2D Morton (Z-order) offsets `(px, py)` for the 16 2×2 quads inside an 8×8 tile.
/// Each entry gives the top-left pixel offset `(0|2|4|6, 0|2|4|6)` of the quad.
pub const Z_ORDER_QUAD_OFFSETS: [(u8, u8); QUADS_PER_TILE] = [
    (0, 0),
    (2, 0),
    (0, 2),
    (2, 2),
    (4, 0),
    (6, 0),
    (4, 2),
    (6, 2),
    (0, 4),
    (2, 4),
    (0, 6),
    (2, 6),
    (4, 4),
    (6, 4),
    (4, 6),
    (6, 6),
];

/// Integer pixel-space rectangle `[min_x, max_x) × [min_y, max_y)`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct PixelRect {
    pub min_x: i32,
    pub min_y: i32,
    pub max_x: i32,
    pub max_y: i32,
}

impl PixelRect {
    pub fn intersect(self, other: Self) -> Self {
        let min_x = self.min_x.max(other.min_x);
        let min_y = self.min_y.max(other.min_y);
        let max_x = self.max_x.min(other.max_x);
        let max_y = self.max_y.min(other.max_y);
        if min_x >= max_x || min_y >= max_y {
            Self::default()
        } else {
            Self {
                min_x,
                min_y,
                max_x,
                max_y,
            }
        }
    }

    pub fn is_empty(self) -> bool {
        self.min_x >= self.max_x || self.min_y >= self.max_y
    }

    #[inline]
    pub fn contains_pixel(self, x: i32, y: i32) -> bool {
        x >= self.min_x && x < self.max_x && y >= self.min_y && y < self.max_y
    }

    /// Inclusive-exclusive 8×8 tile range `(tx0, ty0, tx1, ty1)` overlapping this pixel rectangle.
    pub fn tile_bounds(self) -> (i32, i32, i32, i32) {
        if self.is_empty() {
            return (0, 0, 0, 0);
        }
        let tx0 = self.min_x >> TILE_SHIFT;
        let ty0 = self.min_y >> TILE_SHIFT;
        let tx1 = (self.max_x + TILE_SIZE - 1) >> TILE_SHIFT;
        let ty1 = (self.max_y + TILE_SIZE - 1) >> TILE_SHIFT;
        (tx0, ty0, tx1, ty1)
    }
}

/// Vulkan viewport parameters.
#[derive(Copy, Clone, Debug)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
    /// `VK_EXT_depth_clip_control`: when true, clip-space Z is `[-w, w]` and NDC Z `[-1, 1]`
    /// maps to `[min_depth, max_depth]` via `min_depth + (ndc_z * 0.5 + 0.5) * (max_depth - min_depth)`.
    pub negative_one_to_one: bool,
}

impl Viewport {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
            negative_one_to_one: false,
        }
    }

    /// Returns `(z_bias, z_scale)` such that `z_window = z_bias + ndc_z * z_scale`.
    #[inline(always)]
    pub fn ndc_z_bias_scale(&self) -> (f32, f32) {
        let d_span = self.max_depth - self.min_depth;
        if self.negative_one_to_one {
            (self.min_depth + 0.5 * d_span, 0.5 * d_span)
        } else {
            (self.min_depth, d_span)
        }
    }

    pub fn pixel_rect(&self) -> PixelRect {
        let x0 = self.x.min(self.x + self.width).floor() as i32;
        let y0 = self.y.min(self.y + self.height).floor() as i32;
        let x1 = self.x.max(self.x + self.width).ceil() as i32;
        let y1 = self.y.max(self.y + self.height).ceil() as i32;
        PixelRect {
            min_x: x0.max(0),
            min_y: y0.max(0),
            max_x: x1.max(0),
            max_y: y1.max(0),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CullMode {
    None,
    Front,
    Back,
    FrontAndBack,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FrontFace {
    CounterClockwise,
    Clockwise,
}

/// 24.8 fixed-point screen vertex for watertight top-left rasterization with 8-bit subpixel
/// precision (`subPixelPrecisionBits = 8`, required by Android & `VK_EXT_sample_locations`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Fixed24_8(pub i32);

/// Backwards-compatible alias for `Fixed24_8`.
pub type Fixed28_4 = Fixed24_8;

impl Fixed24_8 {
    pub const SUBPIXEL_BITS: i32 = 8;
    pub const SUBPIXEL_SCALE: i32 = 1 << Self::SUBPIXEL_BITS;
    pub const HALF_PIXEL: i32 = 1 << (Self::SUBPIXEL_BITS - 1);

    #[inline(always)]
    pub fn from_f32(v: f32) -> Self {
        // Map any NaN (including sNaN on AArch64) to finite lower bound consistently.
        let clamped = if v.is_nan() {
            -8_000_000.0
        } else {
            v.clamp(-8_000_000.0, 8_000_000.0)
        };
        let scaled = clamped * (Self::SUBPIXEL_SCALE as f32);
        // Vulkan §27.3 permits round-to-nearest-even (matches HW GPUs, Lavapipe `lrintf`,
        // AVX2 `vcvtps2dq`, and ARMv8 `fcvtns` bit-for-bit).
        Self(scaled.round_ties_even() as i32)
    }

    #[inline]
    pub fn to_f32(self) -> f32 {
        (self.0 as f32) * (1.0 / (Self::SUBPIXEL_SCALE as f32))
    }
}

/// Programmable 8-bit subpixel sample locations for 1× or 4× MSAA (`VK_EXT_sample_locations`).
///
/// Sample coordinates lie in `[0, 255]` Q8 fixed-point (`offsets_q8`), corresponding to
/// `[0.0, 255.0 / 256.0]` in pixel-local space (`offsets_f32`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SampleLocations {
    /// Active sample count (`1` or `4`).
    pub count: u8,
    /// Per-sample `(x, y)` subpixel offsets in `[0, 255]` (Q8).
    pub offsets_q8: [(i32, i32); 4],
    /// Exact `f32` offsets `(q8_x / 256.0, q8_y / 256.0)`.
    pub offsets_f32: [(f32, f32); 4],
}

impl Default for SampleLocations {
    #[inline]
    fn default() -> Self {
        Self::SINGLE_CENTER
    }
}

impl SampleLocations {
    /// Standard 1× pixel-center sample location `(0.5, 0.5)` = Q8 `(128, 128)`.
    pub const SINGLE_CENTER: Self = Self {
        count: 1,
        offsets_q8: [(128, 128); 4],
        offsets_f32: [(0.5, 0.5); 4],
    };

    /// Vulkan §27.4 standard 4× MSAA sample locations:
    /// `s0 = (0.375, 0.125)`, `s1 = (0.875, 0.375)`, `s2 = (0.125, 0.625)`, `s3 = (0.625, 0.875)`.
    pub const STANDARD_4X: Self = Self {
        count: 4,
        offsets_q8: [(96, 32), (224, 96), (32, 160), (160, 224)],
        offsets_f32: [
            (0.375, 0.125),
            (0.875, 0.375),
            (0.125, 0.625),
            (0.625, 0.875),
        ],
    };

    /// Build `SampleLocations` from Vulkan float coordinates, quantized to 8-bit subpixel grid.
    pub fn from_f32(count: u8, coords: &[(f32, f32)]) -> Self {
        let n = if count >= 4 { 4usize } else { 1usize };
        let mut out = if n == 4 {
            Self::STANDARD_4X
        } else {
            Self::SINGLE_CENTER
        };
        let copy_n = coords.len().min(n);
        for i in 0..copy_n {
            let (fx, fy) = coords[i];
            let qx = if fx.is_finite() {
                (fx * 256.0).round() as i32
            } else {
                128
            }
            .clamp(0, 255);
            let qy = if fy.is_finite() {
                (fy * 256.0).round() as i32
            } else {
                128
            }
            .clamp(0, 255);
            out.offsets_q8[i] = (qx, qy);
            out.offsets_f32[i] = (qx as f32 * (1.0 / 256.0), qy as f32 * (1.0 / 256.0));
        }
        if n == 1 {
            out.offsets_q8 = [out.offsets_q8[0]; 4];
            out.offsets_f32 = [out.offsets_f32[0]; 4];
        }
        out
    }

    /// Returns a valid Vulkan §27.5.1 centroid offset `(dx, dy)` relative to pixel origin `(0, 0)`
    /// for a pixel with 4-bit coverage mask `cov_mask`:
    /// - average of all 4 sample positions when all 4 samples are covered (`cov_mask == 0xF`;
    ///   equals `(0.5, 0.5)` for `STANDARD_4X` and stays inside the triangle for skewed custom locations),
    /// - `(0.5, 0.5)` when uncovered (`0`),
    /// - the first covered sample's `(sx, sy)` when partially covered (guaranteed inside primitive!).
    #[inline(always)]
    pub fn centroid_offset_f32(&self, cov_mask: u8) -> (f32, f32) {
        let m = cov_mask & 0xF;
        if m == 0 {
            (0.5, 0.5)
        } else if m == 0xF {
            let x = 0.25
                * (self.offsets_f32[0].0
                    + self.offsets_f32[1].0
                    + self.offsets_f32[2].0
                    + self.offsets_f32[3].0);
            let y = 0.25
                * (self.offsets_f32[0].1
                    + self.offsets_f32[1].1
                    + self.offsets_f32[2].1
                    + self.offsets_f32[3].1);
            (x, y)
        } else {
            self.offsets_f32[m.trailing_zeros() as usize]
        }
    }
}

mod clip;
mod edges;
mod setup;
mod wave_interp;

#[cfg(test)]
mod tests;

pub use clip::{
    clip_and_expand_line_vulkan, clip_and_expand_line_vulkan_mode,
    clip_and_expand_line_vulkan_with_interp, clip_polygon_outline_vulkan, clip_triangle_vulkan,
    clip_triangle_vulkan_full, clip_triangle_vulkan_guard_band, clip_triangle_vulkan_opts,
    clip_triangle_vulkan_with_interp, clipped_polygon_depth_bias, clipped_polygon_edge_count,
    expand_clipped_line_vulkan, expand_clipped_point_vulkan, expand_outline_edge_vulkan,
    expand_outline_point_vulkan, expand_point_vulkan, triangle_is_front_facing, ExpandedQuadVerts,
    MAX_CLIP_POLY_VERTS,
};
pub use edges::{
    evaluate_quad_coverage, evaluate_quad_coverage_clamped, evaluate_supertile_64x64,
    evaluate_supertile_64x64_conservative, evaluate_supertile_64x64_generic,
    evaluate_supertile_conservative, evaluate_supertile_generic, evaluate_tile_8x8,
    evaluate_tile_8x8_msaa4, evaluate_tile_8x8_subpixel, EdgeEquation, SuperTileCover,
    TileEvalMsaa4,
};
pub use setup::{
    clip_outcode, clip_outcode_opts, compute_depth_bias_offset, precheck_triangle,
    precheck_triangle_from_wave, precheck_triangle_pretransformed, pretransform_wave_soa,
    ClipVertex, PrecheckedTri, PretransformedWave, RasterOptions, TriangleSetup, TriangleSetupPool,
};
pub use wave_interp::{eval_wave_persp_varyings, WaveVaryingDst};

/// Cached runtime SIMD level detected once per process via `fearless_simd::Level::new()`.
#[inline(always)]
pub fn simd_level() -> fearless_simd::Level {
    fearless_simd::Level::new()
}

/// Generate a direct `#[target_feature]` dispatcher around a portable `#[inline(always)]`
/// `fearless_simd` kernel `impl_fn<S: Simd>(simd: S, args...) -> Ret`.
#[macro_export]
#[doc(hidden)]
macro_rules! define_simd_dispatch {
    (
        $(#[$meta:meta])*
        $vis:vis unsafe fn $name:ident (
            $($arg:ident : $arg_ty:ty),* $(,)?
        ) $(-> $ret:ty)? => $impl_fn:ident
    ) => {
        $(#[$meta])*
        #[inline]
        $vis unsafe fn $name($($arg : $arg_ty),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(
                    enable = "adx,aes,avx512bitalg,avx512bw,avx512cd,avx512dq,avx512f,avx512ifma,avx512vbmi,avx512vbmi2,avx512vl,avx512vnni,avx512vpopcntdq,bmi1,bmi2,cmpxchg16b,fma,fxsr,gfni,lzcnt,movbe,pclmulqdq,popcnt,rdrand,rdseed,sha,vaes,vpclmulqdq,xsave,xsavec,xsaveopt,xsaves"
                )]
                unsafe fn run_avx512($($arg : $arg_ty),*) $(-> $ret)? {
                    $impl_fn(fearless_simd::x86::Avx512::assume_supported(), $($arg),*)
                }
                #[target_feature(
                    enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave"
                )]
                unsafe fn run_avx2($($arg : $arg_ty),*) $(-> $ret)? {
                    $impl_fn(fearless_simd::x86::Avx2::assume_supported(), $($arg),*)
                }
                #[target_feature(enable = "fxsr,sse4.2,cmpxchg16b,popcnt")]
                unsafe fn run_sse42($($arg : $arg_ty),*) $(-> $ret)? {
                    $impl_fn(fearless_simd::x86::Sse4_2::assume_supported(), $($arg),*)
                }
                #[target_feature(enable = "fxsr,sse,sse2")]
                unsafe fn run_sse2($($arg : $arg_ty),*) $(-> $ret)? {
                    $impl_fn(fearless_simd::x86::Sse2::assume_supported(), $($arg),*)
                }
                match $crate::simd_level() {
                    fearless_simd::Level::Avx2(_) => run_avx2($($arg),*),
                    fearless_simd::Level::Avx512(_) => run_avx512($($arg),*),
                    fearless_simd::Level::Sse4_2(_) => run_sse42($($arg),*),
                    _ => run_sse2($($arg),*),
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                #[target_feature(enable = "neon")]
                unsafe fn run_neon($($arg : $arg_ty),*) $(-> $ret)? {
                    $impl_fn(fearless_simd::aarch64::Neon::assume_supported(), $($arg),*)
                }
                run_neon($($arg),*)
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            {
                fearless_simd::dispatch!($crate::simd_level(), simd => {
                    $impl_fn(simd, $($arg),*)
                })
            }
        }
    };
}
