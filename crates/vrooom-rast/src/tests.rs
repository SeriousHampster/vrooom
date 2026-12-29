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

//! Unit tests for `vrooom-rast`: Morton tile layout, clipping, triangle setup,
//! SOA vertex pretransform, and bit-exact portable SIMD 1×/4× MSAA edge evaluation.

use crate::edges::{
    apply_clip_rows, evaluate_tile_8x8_i64_scalar, evaluate_tile_8x8_msaa4_i64_scalar,
    rows_to_zorder_masks,
};
use crate::*;

#[allow(clippy::module_inception)]
mod tests {
    use super::*;

    #[test]
    fn z_order_covers_entire_8x8_tile_once() {
        let mut seen = [[false; 8]; 8];
        for &(qx, qy) in &Z_ORDER_QUAD_OFFSETS {
            for dy in 0..2u8 {
                for dx in 0..2u8 {
                    let x = (qx + dx) as usize;
                    let y = (qy + dy) as usize;
                    assert!(!seen[y][x], "duplicate pixel ({x},{y})");
                    seen[y][x] = true;
                }
            }
        }
        assert!(seen.iter().flatten().all(|&b| b));
    }

    #[test]
    fn quad_coverage_inside_triangle() {
        let v0 = (Fixed28_4::from_f32(0.0), Fixed28_4::from_f32(0.0));
        let v1 = (Fixed28_4::from_f32(0.0), Fixed28_4::from_f32(16.0));
        let v2 = (Fixed28_4::from_f32(16.0), Fixed28_4::from_f32(0.0));
        let edges = [
            EdgeEquation::from_points(v0.0, v0.1, v1.0, v1.1),
            EdgeEquation::from_points(v1.0, v1.1, v2.0, v2.1),
            EdgeEquation::from_points(v2.0, v2.1, v0.0, v0.1),
        ];
        assert_eq!(evaluate_quad_coverage(&edges, 2, 2), 0b1111);
        assert_eq!(evaluate_quad_coverage(&edges, 12, 12), 0b0000);
    }

    #[test]
    fn triangle_setup_perspective_barycentrics_exact() {
        let mut v0 = ClipVertex {
            pos: [0.0, -0.5, 0.5, 1.0],
            ..Default::default()
        };
        let mut v1 = ClipVertex {
            pos: [-0.5, 0.5, 0.5, 1.0],
            ..Default::default()
        };
        let mut v2 = ClipVertex {
            pos: [0.5, 0.5, 0.5, 1.0],
            ..Default::default()
        };
        // Red, Green, Blue at corners
        v0.varyings[0] = 1.0;
        v1.varyings[1] = 1.0;
        v2.varyings[2] = 1.0;

        let vp = Viewport::new(64, 64);
        let scissor = vp.pixel_rect();
        let pool = TriangleSetupPool::<64>::new_boxed();
        let slot = pool.alloc().unwrap();
        // SAFETY: the slot is exclusively owned by this test until free.
        let setup = unsafe { pool.get_mut(slot) };
        assert!(setup.build(
            &v0,
            &v1,
            &v2,
            &vp,
            scissor,
            CullMode::None,
            FrontFace::CounterClockwise,
            3
        ));

        // Centroid at (32.0, 37.333...) should have ~1/3 R, G, B.
        let cx = 32.0f32;
        let cy = (16.0 + 48.0 + 48.0) / 3.0;
        let dx = cx - setup.x0;
        let dy = cy - setup.y0;
        let b1 = dx * setup.db1_dx + dy * setup.db1_dy;
        let b2 = dx * setup.db2_dx + dy * setup.db2_dy;
        let q = setup.q0 + b1 * (setup.q1 - setup.q0) + b2 * (setup.q2 - setup.q0);
        let ii = (b1 * setup.q1) / q;
        let jj = (b2 * setup.q2) / q;
        let r = setup.varyings[0][0] + ii * setup.varyings[0][1] + jj * setup.varyings[0][2];
        let g = setup.varyings[1][0] + ii * setup.varyings[1][1] + jj * setup.varyings[1][2];
        let b = setup.varyings[2][0] + ii * setup.varyings[2][1] + jj * setup.varyings[2][2];
        assert!((r - 1.0 / 3.0).abs() < 1e-3);
        assert!((g - 1.0 / 3.0).abs() < 1e-3);
        assert!((b - 1.0 / 3.0).abs() < 1e-3);
        assert_eq!([setup.q0, setup.q1, setup.q2], [1.0; 3]);
        pool.free(slot);
    }

    #[test]
    fn clip_triangle_near_plane() {
        // Triangle partially behind z < 0 plane produces a clipped quad (4 verts -> 2 tris).
        let v0 = ClipVertex {
            pos: [0.0, 0.0, -0.5, 1.0],
            ..Default::default()
        };
        let v1 = ClipVertex {
            pos: [-0.5, 0.5, 0.5, 1.0],
            ..Default::default()
        };
        let v2 = ClipVertex {
            pos: [0.5, 0.5, 0.5, 1.0],
            ..Default::default()
        };
        let mut poly = [ClipVertex::default(); 12];
        let n = clip_triangle_vulkan(&v0, &v1, &v2, 0, &mut poly);
        assert_eq!(n, 4);
        for v in &poly[..n] {
            assert!(v.pos[2] >= -1e-5);
        }
    }

    #[test]
    fn clip_triangle_preserves_layer_and_viewport_index() {
        let mut v0 = ClipVertex {
            pos: [0.0, 0.0, -0.5, 1.0],
            ..Default::default()
        };
        let mut v1 = ClipVertex {
            pos: [-0.5, 0.5, 0.5, 1.0],
            ..Default::default()
        };
        let mut v2 = ClipVertex {
            pos: [0.5, 0.5, 0.5, 1.0],
            ..Default::default()
        };
        for v in [&mut v0, &mut v1, &mut v2] {
            v.layer = 3;
            v.viewport_index = 2;
        }
        let mut poly = [ClipVertex::default(); 12];
        let n = clip_triangle_vulkan(&v0, &v1, &v2, 0, &mut poly);
        assert_eq!(n, 4);
        for v in &poly[..n] {
            assert_eq!(v.layer, 3);
            assert_eq!(v.viewport_index, 2);
        }
    }

    #[test]
    fn clip_and_cull_distances_clip_and_discard() {
        let mut v0 = ClipVertex {
            pos: [-0.5, -0.5, 0.5, 1.0],
            ..Default::default()
        };
        let mut v1 = ClipVertex {
            pos: [0.5, -0.5, 0.5, 1.0],
            ..Default::default()
        };
        let mut v2 = ClipVertex {
            pos: [0.5, 0.5, 0.5, 1.0],
            ..Default::default()
        };
        v0.clip_dist[0] = -0.5;
        v1.clip_dist[0] = 0.5;
        v2.clip_dist[0] = 0.5;
        v0.varyings[0] = 0.0;
        v1.varyings[0] = 1.0;
        v2.varyings[0] = 1.0;

        let mut poly = [ClipVertex::default(); 16];
        let n = clip_triangle_vulkan_opts(&v0, &v1, &v2, 1, false, 1, 0, &mut poly);
        assert_eq!(n, 4);
        for v in &poly[..n] {
            assert!(v.clip_dist[0] >= -1e-5);
            assert!(v.varyings[0] >= 0.49);
        }

        // CullDistance < 0 on all 3 vertices culls the entire primitive.
        v0.cull_dist[0] = -0.1;
        v1.cull_dist[0] = -0.2;
        v2.cull_dist[0] = -0.3;
        let n_culled = clip_triangle_vulkan_opts(&v0, &v1, &v2, 1, false, 0, 1, &mut poly);
        assert_eq!(n_culled, 0);

        // If at least one vertex has cull_dist >= 0, primitive survives.
        v1.cull_dist[0] = 0.1;
        let n_kept = clip_triangle_vulkan_opts(&v0, &v1, &v2, 1, false, 0, 1, &mut poly);
        assert_eq!(n_kept, 3);
    }

    #[test]
    fn depth_clamp_preserves_beyond_far_plane() {
        let v0 = ClipVertex {
            pos: [0.0, -0.5, 2.0, 1.0],
            ..Default::default()
        };
        let v1 = ClipVertex {
            pos: [-0.5, 0.5, 2.0, 1.0],
            ..Default::default()
        };
        let v2 = ClipVertex {
            pos: [0.5, 0.5, 2.0, 1.0],
            ..Default::default()
        };
        let mut poly = [ClipVertex::default(); 16];
        assert_eq!(
            clip_triangle_vulkan_opts(&v0, &v1, &v2, 0, false, 0, 0, &mut poly),
            0
        );
        assert_eq!(
            clip_triangle_vulkan_opts(&v0, &v1, &v2, 0, true, 0, 0, &mut poly),
            3
        );
    }

    #[test]
    fn point_sprite_expansion_and_point_coord() {
        let v = ClipVertex {
            pos: [0.0, 0.0, 0.5, 1.0],
            point_size: 5.0,
            ..Default::default()
        };
        let vp = Viewport::new(64, 64);
        let quad = expand_point_vulkan(&v, &vp, false, 0, 0).expect("point should expand");
        assert!(quad.is_point);
        assert!((quad.point_inv_size - 0.2).abs() < 1e-5);
        // Center of viewport is (32.0, 32.0) -> point_min is (29.5, 29.5), so (32.0 - 29.5) * 0.2 == 0.5
        let u = (32.0 - quad.point_min_x) * quad.point_inv_size;
        let w = (32.0 - quad.point_min_y) * quad.point_inv_size;
        assert!((u - 0.5).abs() < 1e-4);
        assert!((w - 0.5).abs() < 1e-4);
    }

    #[test]
    fn line_clipping_and_wide_line_expansion() {
        let v0 = ClipVertex {
            pos: [-0.5, 0.0, -0.5, 1.0],
            ..Default::default()
        };
        let v1 = ClipVertex {
            pos: [0.5, 0.0, 0.5, 1.0],
            ..Default::default()
        };
        let vp = Viewport::new(64, 64);
        let quad = clip_and_expand_line_vulkan(&v0, &v1, 0, &vp, 3.0, false, 0, 0)
            .expect("partially visible line should expand");
        assert!(!quad.is_point);
        // Clipped segment spans x in [32..48], y centered at 32 with width 3 -> y in [30.5..33.5]
        let min_y = quad
            .corners
            .iter()
            .map(|c| c[1])
            .fold(f32::INFINITY, f32::min);
        let max_y = quad
            .corners
            .iter()
            .map(|c| c[1])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!((min_y - 30.5).abs() < 1e-3 && (max_y - 33.5).abs() < 1e-3);
    }

    #[test]
    fn line_parallelogram_x_and_y_major() {
        let vp = Viewport::new(64, 64);
        // X-major diagonal: dx=32, dy=16 -> expands strictly in Y by +/- 1.5 (width 3.0)
        let x0 = ClipVertex {
            pos: [-0.5, -0.25, 0.5, 1.0],
            ..Default::default()
        };
        let x1 = ClipVertex {
            pos: [0.5, 0.25, 0.5, 1.0],
            ..Default::default()
        };
        let qx = clip_and_expand_line_vulkan(&x0, &x1, 0, &vp, 3.0, false, 0, 0).unwrap();
        assert!((qx.corners[0][0] - 16.0).abs() < 1e-3);
        assert!((qx.corners[3][0] - 16.0).abs() < 1e-3);
        assert!(((qx.corners[3][1] - qx.corners[0][1]) - 3.0).abs() < 1e-3);

        // Y-major diagonal: dx=16, dy=32 -> expands strictly in X by +/- 1.5 (width 3.0)
        let y0 = ClipVertex {
            pos: [-0.25, -0.5, 0.5, 1.0],
            ..Default::default()
        };
        let y1 = ClipVertex {
            pos: [0.25, 0.5, 0.5, 1.0],
            ..Default::default()
        };
        let qy = clip_and_expand_line_vulkan(&y0, &y1, 0, &vp, 3.0, false, 0, 0).unwrap();
        assert!((qy.corners[0][1] - 16.0).abs() < 1e-3);
        assert!((qy.corners[3][1] - 16.0).abs() < 1e-3);
        assert!(((qy.corners[3][0] - qy.corners[0][0]) - 3.0).abs() < 1e-3);
    }

    #[test]
    fn depth_bias_constant_slope_and_clamp() {
        let v0 = ClipVertex {
            pos: [-0.5, -0.5, 0.5, 1.0],
            ..Default::default()
        };
        let v1 = ClipVertex {
            pos: [-0.5, 0.5, 0.5, 1.0],
            ..Default::default()
        };
        let v2 = ClipVertex {
            pos: [0.5, 0.5, 0.5, 1.0],
            ..Default::default()
        };
        let vp = Viewport::new(64, 64);
        let scissor = vp.pixel_rect();
        let mut s_plain = TriangleSetup::default();
        assert!(s_plain.build_with_opts(
            &v0,
            &v1,
            &v2,
            &vp,
            scissor,
            CullMode::None,
            FrontFace::CounterClockwise,
            0,
            &RasterOptions::default(),
        ));
        let mut s_biased = TriangleSetup::default();
        let opts = RasterOptions {
            depth_bias_enable: true,
            depth_bias_constant: 100.0,
            depth_bias_slope: 0.0,
            depth_bias_clamp: 0.001,
            depth_res_r: 1.0 / 65536.0,
            ..Default::default()
        };
        assert!(s_biased.build_with_opts(
            &v0,
            &v1,
            &v2,
            &vp,
            scissor,
            CullMode::None,
            FrontFace::CounterClockwise,
            0,
            &opts,
        ));
        let z_plain = s_plain.eval_depth_at(24.5, 36.5);
        let z_biased = s_biased.eval_depth_at(24.5, 36.5);
        // 100 / 65536 = 0.001525 clamped to 0.001
        assert!(((z_biased - z_plain) - 0.001).abs() < 1e-5);
    }

    #[test]
    fn nan_vertex_rejected_and_copy_compact_preserves_active_varyings() {
        let vp = Viewport::new(64, 64);
        let scissor = vp.pixel_rect();
        // NaN clip coordinates must be rejected cleanly (outcode != 0 and precheck None).
        let nan_p = [f32::NAN, 0.0, 0.5, 1.0];
        assert_ne!(clip_outcode(nan_p, false), 0);
        assert!(precheck_triangle(
            nan_p,
            [-0.5, 0.5, 0.5, 1.0],
            [0.5, 0.5, 0.5, 1.0],
            &vp,
            scissor,
            CullMode::None,
            FrontFace::CounterClockwise,
        )
        .is_none());

        // Verify copy_compact_from copies all active varyings and leaves refcount untouched.
        let mut src = TriangleSetup::default();
        let mut v0 = ClipVertex {
            pos: [-0.5, -0.5, 0.25, 1.0],
            ..Default::default()
        };
        let mut v1 = ClipVertex {
            pos: [-0.5, 0.5, 0.5, 1.0],
            ..Default::default()
        };
        let mut v2 = ClipVertex {
            pos: [0.5, 0.5, 0.75, 1.0],
            ..Default::default()
        };
        for i in 0..8 {
            v0.varyings[i] = i as f32 + 0.1;
            v1.varyings[i] = i as f32 + 10.2;
            v2.varyings[i] = i as f32 + 20.3;
        }
        assert!(src.build_with_opts(
            &v0,
            &v1,
            &v2,
            &vp,
            scissor,
            CullMode::None,
            FrontFace::CounterClockwise,
            8,
            &RasterOptions::default(),
        ));
        src.refcount
            .store(99, core::sync::atomic::Ordering::Relaxed);

        let mut dst = TriangleSetup::default();
        dst.refcount.store(7, core::sync::atomic::Ordering::Relaxed);
        dst.copy_compact_from(&src);
        assert_eq!(dst.refcount.load(core::sync::atomic::Ordering::Relaxed), 7);
        assert_eq!(dst.active_varying_count, 8);
        assert_eq!(dst.bbox, src.bbox);
        assert_eq!(dst.varyings[..8], src.varyings[..8]);
    }

    #[test]
    fn simd_evaluate_tile_8x8_bit_exact_vs_i64_scalar() {
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u32 = || -> u32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u32
        };
        let next_coord =
            |rng: &mut dyn FnMut() -> u32| -> f32 { ((rng() % 512) as f32) * 0.0625 - 8.0 };
        for iter in 0..2000usize {
            let x0 = next_coord(&mut next_u32);
            let y0 = next_coord(&mut next_u32);
            let x1 = next_coord(&mut next_u32);
            let y1 = next_coord(&mut next_u32);
            let x2 = next_coord(&mut next_u32);
            let y2 = next_coord(&mut next_u32);
            let f0 = (Fixed28_4::from_f32(x0), Fixed28_4::from_f32(y0));
            let f1 = (Fixed28_4::from_f32(x1), Fixed28_4::from_f32(y1));
            let f2 = (Fixed28_4::from_f32(x2), Fixed28_4::from_f32(y2));
            let edges = [
                EdgeEquation::from_points(f0.0, f0.1, f1.0, f1.1),
                EdgeEquation::from_points(f1.0, f1.1, f2.0, f2.1),
                EdgeEquation::from_points(f2.0, f2.1, f0.0, f0.1),
            ];
            let clip = if (iter & 1) == 0 {
                PixelRect {
                    min_x: 0,
                    min_y: 0,
                    max_x: 16,
                    max_y: 16,
                }
            } else {
                let cx0 = (next_u32() % 9) as i32;
                let cy0 = (next_u32() % 9) as i32;
                let cx1 = cx0 + 1 + (next_u32() % 8) as i32;
                let cy1 = cy0 + 1 + (next_u32() % 8) as i32;
                PixelRect {
                    min_x: cx0,
                    min_y: cy0,
                    max_x: cx1,
                    max_y: cy1,
                }
            };
            let tile_x = 0;
            let tile_y = 0;
            let simd_res = evaluate_tile_8x8(&edges, clip, tile_x, tile_y);
            let e0 = edges[0].eval_pixel_center(tile_x, tile_y);
            let dx0 = edges[0].a << Fixed28_4::SUBPIXEL_BITS;
            let dy0 = edges[0].b << Fixed28_4::SUBPIXEL_BITS;
            let e1 = edges[1].eval_pixel_center(tile_x, tile_y);
            let dx1 = edges[1].a << Fixed28_4::SUBPIXEL_BITS;
            let dy1 = edges[1].b << Fixed28_4::SUBPIXEL_BITS;
            let e2 = edges[2].eval_pixel_center(tile_x, tile_y);
            let dx2 = edges[2].a << Fixed28_4::SUBPIXEL_BITS;
            let dy2 = edges[2].b << Fixed28_4::SUBPIXEL_BITS;
            let fully = tile_x >= clip.min_x
                && tile_x + 8 <= clip.max_x
                && tile_y >= clip.min_y
                && tile_y + 8 <= clip.max_y;
            let ref_res = evaluate_tile_8x8_i64_scalar(
                e0, dx0, dy0, e1, dx1, dy1, e2, dx2, dy2, clip, tile_x, tile_y, fully,
            );
            assert_eq!(
                simd_res, ref_res,
                "SIMD mismatch at iter={iter}, clip={clip:?}"
            );
            {
                let mut rows = fearless_simd::dispatch!(fearless_simd::Level::baseline(), simd => {
                    crate::edges::eval_rows_8x8_simd(
                        simd,
                        e0 as i32, dx0 as i32, dy0 as i32,
                        e1 as i32, dx1 as i32, dy1 as i32,
                        e2 as i32, dx2 as i32, dy2 as i32,
                    )
                });
                if !fully {
                    apply_clip_rows(&mut rows, clip, tile_x, tile_y);
                }
                assert_eq!(
                    rows_to_zorder_masks(rows),
                    ref_res,
                    "Baseline SIMD mismatch at iter={iter}"
                );
            }
        }
    }

    #[test]
    fn msaa4_8bit_subpixel_and_custom_locations_simd_bit_exact() {
        // 1. Verify 8-bit subpixel precision distinguishes 1/256th pixel shifts.
        let a = Fixed24_8::from_f32(1.0 + 3.0 / 256.0);
        let b = Fixed24_8::from_f32(1.0 + 4.0 / 256.0);
        assert_eq!(b.0 - a.0, 1);
        assert_eq!(Fixed24_8::SUBPIXEL_BITS, 8);

        // 2. Verify custom 8-bit sample location quantization & centroid selection.
        let custom = SampleLocations::from_f32(
            4,
            &[
                (0.0, 0.0),
                (255.0 / 256.0, 0.25),
                (0.5, 0.75),
                (0.125, 0.875),
            ],
        );
        assert_eq!(
            custom.offsets_q8,
            [(0, 0), (255, 64), (128, 192), (32, 224)]
        );
        assert_eq!(
            SampleLocations::STANDARD_4X.centroid_offset_f32(0xF),
            (0.5, 0.5)
        );
        assert_eq!(
            custom.centroid_offset_f32(0xF),
            (
                0.25 * (0.0 + 255.0 / 256.0 + 0.5 + 0.125),
                0.25 * (0.0 + 0.25 + 0.75 + 0.875)
            )
        );
        assert_eq!(custom.centroid_offset_f32(0b0100), (0.5, 0.75));
        assert_eq!(custom.centroid_offset_f32(0b1010), (255.0 / 256.0, 0.25));

        // 3. Fuzz 2,000 random triangles (standard 4× + custom 8-bit sample locations + clipped tiles)
        //    verifying SIMD `evaluate_tile_8x8_msaa4` is bit-exact against `evaluate_tile_8x8_msaa4_i64_scalar`.
        let mut seed: u64 = 0xD1B5_4A32_D192_ED03;
        let mut next_u32 = || -> u32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u32
        };
        let next_coord =
            |rng: &mut dyn FnMut() -> u32| -> f32 { ((rng() % 8192) as f32) * (1.0 / 256.0) - 8.0 };
        for iter in 0..2000usize {
            let f0 = (
                Fixed24_8::from_f32(next_coord(&mut next_u32)),
                Fixed24_8::from_f32(next_coord(&mut next_u32)),
            );
            let f1 = (
                Fixed24_8::from_f32(next_coord(&mut next_u32)),
                Fixed24_8::from_f32(next_coord(&mut next_u32)),
            );
            let f2 = (
                Fixed24_8::from_f32(next_coord(&mut next_u32)),
                Fixed24_8::from_f32(next_coord(&mut next_u32)),
            );
            let edges = [
                EdgeEquation::from_points(f0.0, f0.1, f1.0, f1.1),
                EdgeEquation::from_points(f1.0, f1.1, f2.0, f2.1),
                EdgeEquation::from_points(f2.0, f2.1, f0.0, f0.1),
            ];
            let samples = if (iter & 1) == 0 {
                SampleLocations::STANDARD_4X
            } else {
                let mut coords = [(0.0f32, 0.0f32); 4];
                for c in &mut coords {
                    c.0 = (next_u32() % 256) as f32 / 256.0;
                    c.1 = (next_u32() % 256) as f32 / 256.0;
                }
                SampleLocations::from_f32(4, &coords)
            };
            let clip = if (iter % 3) != 0 {
                PixelRect {
                    min_x: 0,
                    min_y: 0,
                    max_x: 16,
                    max_y: 16,
                }
            } else {
                let cx0 = (next_u32() % 9) as i32;
                let cy0 = (next_u32() % 9) as i32;
                let cx1 = cx0 + 1 + (next_u32() % 8) as i32;
                let cy1 = cy0 + 1 + (next_u32() % 8) as i32;
                PixelRect {
                    min_x: cx0,
                    min_y: cy0,
                    max_x: cx1,
                    max_y: cy1,
                }
            };
            let tile_x = 0;
            let tile_y = 0;
            let got = evaluate_tile_8x8_msaa4(&edges, clip, tile_x, tile_y, &samples);

            let mut e_orig = [0i64; 3];
            let mut dx = [0i64; 3];
            let mut dy = [0i64; 3];
            let mut s_off = [[0i64; 4]; 3];
            for k in 0..3 {
                e_orig[k] = edges[k].eval_pixel_origin(tile_x, tile_y);
                dx[k] = edges[k].a << Fixed24_8::SUBPIXEL_BITS;
                dy[k] = edges[k].b << Fixed24_8::SUBPIXEL_BITS;
                for s in 0..4 {
                    let (sx, sy) = samples.offsets_q8[s];
                    s_off[k][s] = edges[k].a * (sx as i64) + edges[k].b * (sy as i64);
                }
            }
            let fully = tile_x >= clip.min_x
                && tile_x + 8 <= clip.max_x
                && tile_y >= clip.min_y
                && tile_y + 8 <= clip.max_y;
            let expected = evaluate_tile_8x8_msaa4_i64_scalar(
                e_orig, dx, dy, s_off, clip, tile_x, tile_y, fully,
            );
            assert_eq!(got, expected, "MSAA4 SIMD mismatch at iter={iter}");

            // Check supertile consistency: if Reject, tile (0,0) must be empty; if Full, must be Full.
            let st_clip = if (iter % 3) != 0 {
                PixelRect {
                    min_x: 0,
                    min_y: 0,
                    max_x: 64,
                    max_y: 64,
                }
            } else {
                clip
            };
            let st_cov = evaluate_supertile_64x64_generic::<true>(&edges, st_clip, 0, 0, &samples);
            match st_cov {
                SuperTileCover::Reject => {
                    assert_eq!(got.live_mask, 0, "False Reject at iter={iter}")
                }
                SuperTileCover::Full => {
                    assert_eq!(got, TileEvalMsaa4::FULL, "False Full at iter={iter}")
                }
                SuperTileCover::Partial => {}
            }
        }
    }

    #[test]
    fn pretransform_wave_matches_precheck_bit_for_bit() {
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let next_u32 = |s: &mut u64| -> u32 {
            *s ^= *s << 13;
            *s ^= *s >> 7;
            *s ^= *s << 17;
            *s as u32
        };
        let next_f32 = |s: &mut u64, lo: f32, hi: f32| -> f32 {
            let t = (next_u32(s) as f32) * (1.0 / (u32::MAX as f32));
            lo + t * (hi - lo)
        };

        let culls = [
            CullMode::None,
            CullMode::Front,
            CullMode::Back,
            CullMode::FrontAndBack,
        ];
        let faces = [FrontFace::CounterClockwise, FrontFace::Clockwise];

        for case in 0..40usize {
            let depth_clamp = (case & 1) != 0;
            let neg1_to_1 = (case & 2) != 0;
            let lanes = if case < 8 { 64 } else { 3 + (case % 61) };
            let vp = Viewport {
                x: if (case & 4) != 0 { -17.25 } else { 0.0 },
                y: if (case & 8) != 0 { 13.5 } else { 0.0 },
                width: 900.0,
                height: if (case & 16) != 0 { -600.0 } else { 600.0 },
                min_depth: 0.0,
                max_depth: 1.0,
                negative_one_to_one: neg1_to_1,
            };
            let clip_rect = PixelRect {
                min_x: 10,
                min_y: 20,
                max_x: 880,
                max_y: 580,
            };

            let mut out_pos = [0.0f32; 256];
            for l in 0..lanes {
                let kind = next_u32(&mut seed) % 12;
                let (x, y, z, w) = match kind {
                    0 => (
                        next_f32(&mut seed, -2.0, 2.0),
                        next_f32(&mut seed, -2.0, 2.0),
                        next_f32(&mut seed, -1.5, 1.5),
                        0.0,
                    ),
                    1 => (
                        next_f32(&mut seed, -2.0, 2.0),
                        next_f32(&mut seed, -2.0, 2.0),
                        next_f32(&mut seed, -1.5, 1.5),
                        -1.0,
                    ),
                    2 => (f32::NAN, 0.0, 0.5, 1.0),
                    3 => (f32::INFINITY, 0.0, 0.5, 1.0),
                    4 => (
                        next_f32(&mut seed, -1.4, 1.4),
                        next_f32(&mut seed, -1.4, 1.4),
                        next_f32(&mut seed, -0.5, 1.4),
                        next_f32(&mut seed, 0.5, 2.0),
                    ),
                    _ => {
                        let w = next_f32(&mut seed, 0.25, 4.0);
                        let x = next_f32(&mut seed, -0.99, 0.99) * w;
                        let y = next_f32(&mut seed, -0.99, 0.99) * w;
                        let z = next_f32(&mut seed, if neg1_to_1 { -0.99 } else { 0.01 }, 0.99) * w;
                        (x, y, z, w)
                    }
                };
                out_pos[l] = x;
                out_pos[64 + l] = y;
                out_pos[128 + l] = z;
                out_pos[192 + l] = w;
            }
            // Poison inactive tail lanes with NaN to ensure inactive lanes never corrupt active ones.
            for l in lanes..64 {
                out_pos[l] = f32::NAN;
                out_pos[64 + l] = f32::NAN;
                out_pos[128 + l] = f32::NAN;
                out_pos[192 + l] = 0.0;
            }

            let mut pw = PretransformedWave::default();
            pretransform_wave_soa(&out_pos, lanes, &vp, depth_clamp, neg1_to_1, &mut pw);

            for l in 0..lanes {
                let p = [
                    out_pos[l],
                    out_pos[64 + l],
                    out_pos[128 + l],
                    out_pos[192 + l],
                ];
                let expected_oc = clip_outcode_opts(p, depth_clamp, neg1_to_1);
                assert_eq!(
                    pw.oc[l], expected_oc,
                    "outcode mismatch case={case} lane={l}"
                );
            }

            for t in 0..lanes.saturating_sub(2) {
                let (l0, l1, l2) = (t, t + 1, t + 2);
                if (pw.oc[l0] | pw.oc[l1] | pw.oc[l2]) != 0 {
                    continue;
                }
                let p0 = [
                    out_pos[l0],
                    out_pos[64 + l0],
                    out_pos[128 + l0],
                    out_pos[192 + l0],
                ];
                let p1 = [
                    out_pos[l1],
                    out_pos[64 + l1],
                    out_pos[128 + l1],
                    out_pos[192 + l1],
                ];
                let p2 = [
                    out_pos[l2],
                    out_pos[64 + l2],
                    out_pos[128 + l2],
                    out_pos[192 + l2],
                ];
                for &cull in &culls {
                    for &face in &faces {
                        let ref_pre = precheck_triangle(p0, p1, p2, &vp, clip_rect, cull, face);
                        let got_pre =
                            precheck_triangle_from_wave(&pw, l0, l1, l2, clip_rect, cull, face);
                        match (ref_pre, got_pre) {
                            (None, None) => {}
                            (Some(a), Some(b)) => {
                                assert_eq!(a.fx0, b.fx0);
                                assert_eq!(a.fy0, b.fy0);
                                assert_eq!(a.fx1, b.fx1);
                                assert_eq!(a.fy1, b.fy1);
                                assert_eq!(a.fx2, b.fx2);
                                assert_eq!(a.fy2, b.fy2);
                                assert_eq!(a.x0.to_bits(), b.x0.to_bits());
                                assert_eq!(a.y0.to_bits(), b.y0.to_bits());
                                assert_eq!(a.z0.to_bits(), b.z0.to_bits());
                                assert_eq!(a.x1.to_bits(), b.x1.to_bits());
                                assert_eq!(a.y1.to_bits(), b.y1.to_bits());
                                assert_eq!(a.z1.to_bits(), b.z1.to_bits());
                                assert_eq!(a.x2.to_bits(), b.x2.to_bits());
                                assert_eq!(a.y2.to_bits(), b.y2.to_bits());
                                assert_eq!(a.z2.to_bits(), b.z2.to_bits());
                                assert_eq!(a.q0.to_bits(), b.q0.to_bits());
                                assert_eq!(a.q1.to_bits(), b.q1.to_bits());
                                assert_eq!(a.q2.to_bits(), b.q2.to_bits());
                                assert_eq!(a.det.to_bits(), b.det.to_bits());
                                assert_eq!(a.bbox, b.bbox);
                                assert_eq!(a.is_front, b.is_front);
                                assert_eq!(a.swapped_12, b.swapped_12);
                            }
                            _ => panic!("PrecheckedTri Some/None mismatch case={case} t={t} cull={cull:?} face={face:?}"),
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn extreme_coords_i128_edge_and_det_no_overflow() {
        let vp = Viewport {
            x: 0.0,
            y: 0.0,
            width: 32000.0,
            height: 32000.0,
            min_depth: 0.0,
            max_depth: 1.0,
            negative_one_to_one: false,
        };
        let clip_rect = PixelRect {
            min_x: 0,
            min_y: 0,
            max_x: 32000,
            max_y: 32000,
        };
        let mut v0 = ClipVertex::default();
        let mut v1 = ClipVertex::default();
        let mut v2 = ClipVertex::default();
        v0.pos = [-1.0, -1.0, 0.5, 1.0];
        v1.pos = [1.0, -1.0, 0.5, 1.0];
        v2.pos = [-1.0, 1.0, 0.5, 1.0];
        let mut setup = TriangleSetup::default();
        assert!(setup.build(
            &v0,
            &v1,
            &v2,
            &vp,
            clip_rect,
            CullMode::None,
            FrontFace::CounterClockwise,
            0,
        ));
        assert!(setup.db1_dx.is_finite() && setup.db2_dy.is_finite());
        assert_eq!(setup.is_line, 0);
    }

    #[test]
    fn clip_triangle_flat_nopersp_and_many_clip_planes() {
        let mut v0 = ClipVertex::default();
        let mut v1 = ClipVertex::default();
        let mut v2 = ClipVertex::default();
        v0.pos = [0.0, 0.0, 0.5, 1.0];
        v1.pos = [6.0, 0.0, 1.5, 3.0];
        v2.pos = [0.0, 0.5, 0.5, 1.0];
        v0.varyings[0] = 0.0;
        v1.varyings[0] = 10.0;
        v2.varyings[0] = 0.0;
        v0.varyings[1] = 42.0;
        v1.varyings[1] = 99.0;
        v2.varyings[1] = 77.0;
        v0.varyings[2] = 0.0;
        v1.varyings[2] = 10.0;
        v2.varyings[2] = 0.0;
        for k in 0..8 {
            v0.clip_dist[k] = 0.5;
            v1.clip_dist[k] = 0.5;
            v2.clip_dist[k] = 0.5;
        }
        v0.clip_dist[0] = -0.1;
        v1.clip_dist[0] = 0.4;
        v2.clip_dist[0] = 0.4;

        let mut poly = [ClipVertex::default(); MAX_CLIP_POLY_VERTS];
        let n = clip_triangle_vulkan_with_interp(
            &v0,
            &v1,
            &v2,
            3,
            false,
            false,
            8,
            0,
            1u128 << 1,
            1u128 << 2,
            &mut poly,
        );
        assert!(
            (4..=MAX_CLIP_POLY_VERTS).contains(&n),
            "got {n} clipped vertices"
        );
        for i in 0..n {
            assert_eq!(
                poly[i].varyings[1], 42.0,
                "flat varying corrupted at vertex {i}"
            );
        }
        let clipped_v = poly[..n]
            .iter()
            .find(|v| (v.pos[0] - v.pos[3]).abs() < 1e-4 && v.pos[1].abs() < 1e-4)
            .expect("expected clipped edge vertex on +X plane");
        assert!(
            (clipped_v.varyings[0] - 2.5).abs() < 1e-3,
            "smooth={}",
            clipped_v.varyings[0]
        );
        assert!(
            (clipped_v.varyings[2] - 5.0).abs() < 1e-3,
            "nopersp={}",
            clipped_v.varyings[2]
        );
    }

    #[test]
    fn portable_pretransform_wave_soa_matches_scalar_bit_exact() {
        let vp = Viewport {
            x: 10.0,
            y: 20.0,
            width: 1280.0,
            height: 720.0,
            min_depth: 0.0,
            max_depth: 1.0,
            negative_one_to_one: false,
        };
        let mut pos = [0.0f32; 256];
        for i in 0..64usize {
            let t = (i as f32) * 0.031 - 0.9;
            pos[i] = t * 1.1;
            pos[64 + i] = -t * 0.85;
            pos[128 + i] = (i as f32) * 0.015;
            pos[192 + i] = 1.0 + (i as f32) * 0.05;
        }
        // Inject clipped, w <= 0, subnormal positive w, NaN, and Inf vertices
        pos[192 + 5] = 0.0;
        pos[192 + 6] = -1.0;
        pos[7] = f32::NAN;
        pos[64 + 8] = f32::INFINITY;
        pos[9] = 2.5; // outside +X
        pos[128 + 10] = -0.1; // outside z < 0
        pos[11] = 0.0;
        pos[64 + 11] = 0.0;
        pos[128 + 11] = 0.0;
        pos[192 + 11] = 1e-40_f32; // subnormal positive w (1/w = +inf)

        for depth_clamp in [false, true] {
            for neg1 in [false, true] {
                let mut wave = PretransformedWave::default();
                pretransform_wave_soa(&pos, 64, &vp, depth_clamp, neg1, &mut wave);
                assert_ne!(wave.oc[11], 0, "subnormal w must set clip outcode");
                let half_w = 0.5 * vp.width;
                let half_h = 0.5 * vp.height;
                let cx = vp.x + half_w;
                let cy = vp.y + half_h;
                let (z_bias, z_scale) = vp.ndc_z_bias_scale();
                for i in 0..64usize {
                    let p = [pos[i], pos[64 + i], pos[128 + i], pos[192 + i]];
                    let oc = clip_outcode_opts(p, depth_clamp, neg1);
                    assert_eq!(
                        wave.oc[i], oc,
                        "oc mismatch at i={i} dc={depth_clamp} n1={neg1}"
                    );
                    if oc == 0 {
                        let q = 1.0 / p[3];
                        let fx = Fixed24_8::from_f32(cx + p[0] * q * half_w);
                        let fy = Fixed24_8::from_f32(cy + p[1] * q * half_h);
                        let z = z_bias + p[2] * q * z_scale;
                        assert_eq!(wave.fx[i], fx, "fx mismatch at i={i}");
                        assert_eq!(wave.fy[i], fy, "fy mismatch at i={i}");
                        assert_eq!(wave.z[i].to_bits(), z.to_bits(), "z mismatch at i={i}");
                        assert_eq!(wave.q[i].to_bits(), q.to_bits(), "q mismatch at i={i}");
                    }
                }
            }
        }
        // Also verify precheck_triangle_pretransformed rejects non-finite q directly.
        assert!(
            precheck_triangle_pretransformed(
                Fixed24_8::from_f32(100.0),
                Fixed24_8::from_f32(100.0),
                0.5,
                f32::INFINITY,
                Fixed24_8::from_f32(200.0),
                Fixed24_8::from_f32(100.0),
                0.5,
                1.0,
                Fixed24_8::from_f32(150.0),
                Fixed24_8::from_f32(200.0),
                0.5,
                1.0,
                vp.pixel_rect(),
                CullMode::None,
                FrontFace::CounterClockwise,
            )
            .is_none(),
            "infinite q must be rejected by precheck_triangle_pretransformed"
        );
    }

    #[test]
    fn build_and_precheck_snap_shared_edges_identically() {
        fn vert(p: [f32; 2], w: f32) -> ClipVertex {
            let mut v = ClipVertex {
                pos: [p[0], p[1], 0.25 * w, w],
                ..Default::default()
            };
            v.varyings[0] = p[0];
            v
        }
        fn state(s: &TriangleSetup) -> ([u32; 15], [(i64, i64, i64, i64); 3], PixelRect, u32) {
            let [p0, p10, p20] = s.varyings[0];
            (
                [
                    s.x0, s.y0, s.z0, s.dz10, s.dz20, s.q0, s.q1, s.q2, s.db1_dx, s.db1_dy,
                    s.db2_dx, s.db2_dy, p0, p10, p20,
                ]
                .map(f32::to_bits),
                s.edges.map(|e| (e.a, e.b, e.c, e.bias)),
                s.bbox,
                s.is_front_facing,
            )
        }
        fn covers(s: &TriangleSetup, x: i32, y: i32) -> bool {
            s.bbox.contains_pixel(x, y) && s.edges.iter().all(|e| e.eval_pixel_center(x, y) >= 0)
        }

        let vp = Viewport::new(800, 600);
        let flipped = Viewport {
            y: 600.0,
            height: -600.0,
            ..vp
        };
        let shifted = Viewport { x: 16.0, ..vp };
        // Inclusive sample ranges (x0, y0, x1, y1); all run along the shared edge.
        let column = (774, 61, 774, 299);
        let row = (84, 341, 399, 341);
        let row_flipped = (84, 258, 399, 258);
        let shifted_column = (790, 61, 790, 299);
        // (name, viewport, w, shared edge, left apex, right apex, sample range)
        let cases = [
            (
                "gap",
                vp,
                251.0,
                [[235.0, 0.0], [235.0, -200.0]],
                [-235.0, 0.0],
                [753.0, 0.0],
                column,
            ),
            (
                "double",
                vp,
                251.0,
                [[235.0, 0.0], [235.0, -200.0]],
                [-753.0, 0.0],
                [250.0, 0.0],
                column,
            ),
            (
                "inside",
                vp,
                251.0,
                [[235.0, 0.0], [235.0, -200.0]],
                [-235.0, 0.0],
                [250.0, 0.0],
                column,
            ),
            (
                "outside",
                vp,
                251.0,
                [[235.0, 0.0], [235.0, -200.0]],
                [-753.0, 0.0],
                [753.0, 0.0],
                column,
            ),
            (
                "y axis",
                vp,
                253.0,
                [[0.0, 35.0], [-200.0, 35.0]],
                [0.0, -240.0],
                [0.0, 759.0],
                row,
            ),
            (
                "flipped",
                flipped,
                253.0,
                [[0.0, 35.0], [-200.0, 35.0]],
                [0.0, -240.0],
                [0.0, 759.0],
                row_flipped,
            ),
            (
                "shifted",
                shifted,
                251.0,
                [[235.0, 0.0], [235.0, -200.0]],
                [-235.0, 0.0],
                [753.0, 0.0],
                shifted_column,
            ),
        ];

        for (name, vp, w, [a, b], left, right, (x0, y0, x1, y1)) in cases {
            let clip = vp.pixel_rect();
            for swap in [false, true] {
                // [left, right] x [build_with_opts, precheck + fill]
                let setups = [[a, b, left], [b, a, right]].map(|mut p| {
                    if swap {
                        p.swap(1, 2);
                    }
                    let v = p.map(|p| vert(p, w));
                    let opts = RasterOptions::default();
                    let (cull, face) = (CullMode::None, FrontFace::CounterClockwise);

                    let mut built = TriangleSetup::default();
                    assert!(built
                        .build_with_opts(&v[0], &v[1], &v[2], &vp, clip, cull, face, 1, &opts,));
                    let pre =
                        precheck_triangle(v[0].pos, v[1].pos, v[2].pos, &vp, clip, cull, face)
                            .expect("visible triangle");
                    let mut filled = TriangleSetup::default();
                    filled.fill_from_prechecked(
                        &pre,
                        &v[0].varyings[..1],
                        &v[1].varyings[..1],
                        &v[2].varyings[..1],
                        &vp,
                        &opts,
                    );
                    assert_eq!(state(&built), state(&filled), "{name} swap={swap}");
                    [built, filled]
                });

                // Geometry shards mix the two paths across an edge: every pairing must cover once.
                for l in &setups[0] {
                    for r in &setups[1] {
                        for y in y0..=y1 {
                            for x in x0..=x1 {
                                let n = u8::from(covers(l, x, y)) + u8::from(covers(r, x, y));
                                assert_eq!(n, 1, "{name} swap={swap} pixel=({x},{y})");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn line_clip_preserves_flat_bits_and_noperspective() {
        let vp = Viewport::new(100, 100);
        let flat_nan_bits: u32 = 0xFFFF_FFFF; // -1i32 / u32::MAX (IEEE-754 qNaN payload)
        let flat_nan_payload: u32 = 0x7FC0_1234;
        let flat_mask: u128 = (1 << 0) | (1 << 1) | (1 << 2);
        let nopersp_mask: u128 = 1 << 3;

        // 1. Unclipped line: flat integer/NaN bit patterns must survive untouched on both endpoints.
        let mut u0 = ClipVertex {
            pos: [-0.5, 0.0, 0.5, 1.0],
            ..Default::default()
        };
        u0.varyings[0] = 42.0;
        u0.varyings[1] = f32::from_bits(flat_nan_bits);
        u0.varyings[2] = f32::from_bits(flat_nan_payload);
        u0.varyings[3] = 2.0;
        u0.varyings[4] = 10.0;
        let mut u1 = ClipVertex {
            pos: [0.5, 0.0, 0.5, 1.0],
            ..Default::default()
        };
        u1.varyings[0] = 99.0;
        u1.varyings[1] = f32::from_bits(0xDEAD_BEEF);
        u1.varyings[2] = f32::from_bits(0x0000_0007);
        u1.varyings[3] = 6.0;
        u1.varyings[4] = 20.0;

        let (uq, _) = clip_and_expand_line_vulkan_with_interp(
            &u0,
            &u1,
            5,
            &vp,
            1.0,
            false,
            0,
            0,
            0,
            0.0,
            flat_mask,
            nopersp_mask,
        )
        .expect("unclipped line visible");
        for ep in &uq.endpoint_varyings {
            assert_eq!(ep[0].to_bits(), 42.0f32.to_bits());
            assert_eq!(ep[1].to_bits(), flat_nan_bits);
            assert_eq!(ep[2].to_bits(), flat_nan_payload);
        }
        assert_eq!(uq.endpoint_varyings[0][3], 2.0);
        assert_eq!(uq.endpoint_varyings[1][3], 6.0);

        // 2. Clipped line with w0 != w1: left endpoint outside x = -w (v0: x=-3, w=1; v1: x=3, w=3).
        // Clip plane x + w = 0 => d0 = -2, d1 = 6 => t0 = 2/8 = 0.25.
        // Clipped pos w = 1 + 0.25*(3-1) = 1.5, so s_nopersp = (0.25 * 3.0) / 1.5 = 0.5.
        let mut c0 = ClipVertex {
            pos: [-3.0, 0.0, 0.5, 1.0],
            ..Default::default()
        };
        c0.varyings[0] = 42.0;
        c0.varyings[1] = f32::from_bits(flat_nan_bits);
        c0.varyings[2] = f32::from_bits(flat_nan_payload);
        c0.varyings[3] = 0.0;
        c0.varyings[4] = 0.0;
        let mut c1 = ClipVertex {
            pos: [3.0, 0.0, 1.5, 3.0],
            ..Default::default()
        };
        c1.varyings[0] = 99.0;
        c1.varyings[1] = f32::from_bits(0x1234_5678);
        c1.varyings[2] = f32::from_bits(0x8765_4321);
        c1.varyings[3] = 8.0;
        c1.varyings[4] = 8.0;

        let (cq, _) = clip_and_expand_line_vulkan_with_interp(
            &c0,
            &c1,
            5,
            &vp,
            1.0,
            false,
            0,
            0,
            0,
            0.0,
            flat_mask,
            nopersp_mask,
        )
        .expect("clipped line visible");
        for ep in &cq.endpoint_varyings {
            assert_eq!(ep[0].to_bits(), 42.0f32.to_bits());
            assert_eq!(ep[1].to_bits(), flat_nan_bits);
            assert_eq!(ep[2].to_bits(), flat_nan_payload);
        }
        // NoPerspective varying uses s_nopersp = 0.5 -> 4.0 (not clip-space t = 0.25 -> 2.0).
        assert!(
            (cq.endpoint_varyings[0][3] - 4.0).abs() < 1e-5,
            "got {}",
            cq.endpoint_varyings[0][3]
        );
        // Smooth varying uses clip-space t = 0.25 -> 2.0.
        assert!(
            (cq.endpoint_varyings[0][4] - 2.0).abs() < 1e-5,
            "got {}",
            cq.endpoint_varyings[0][4]
        );
    }

    #[test]
    fn box_depth_bounds_covers_d16_unorm_quantization_margin() {
        let vp = Viewport {
            x: 0.0,
            y: 0.0,
            width: 64.0,
            height: 64.0,
            min_depth: 0.0,
            max_depth: 1.0,
            negative_one_to_one: false,
        };
        let scissor = PixelRect {
            min_x: 0,
            min_y: 0,
            max_x: 64,
            max_y: 64,
        };
        let z = 0.500004f32;
        let v0 = ClipVertex {
            pos: [-1.0, -1.0, z, 1.0],
            ..Default::default()
        };
        let v1 = ClipVertex {
            pos: [1.0, -1.0, z, 1.0],
            ..Default::default()
        };
        let v2 = ClipVertex {
            pos: [0.0, 1.0, z, 1.0],
            ..Default::default()
        };
        let pool = TriangleSetupPool::<64>::new_boxed();
        let slot = pool.alloc().unwrap();
        let tri = unsafe { pool.get_mut(slot) };
        assert!(tri.build(
            &v0,
            &v1,
            &v2,
            &vp,
            scissor,
            CullMode::None,
            FrontFace::CounterClockwise,
            0,
        ));
        let d16_clear = 32768.0f32 / 65535.0; // 0.50000763 (quantized D16 value of 0.500004)
        let (lo, hi) = tri.box_depth_bounds(0, 0, 32, 32, 1.0 / 65_535.0);
        assert!(
            lo <= d16_clear && d16_clear <= hi,
            "D16 box_depth_bounds ({lo}, {hi}) must bracket quantized clear {d16_clear}"
        );
        let (lo_ms, hi_ms) = tri.box_depth_bounds_msaa(0, 0, 32, 32, 1.0 / 65_535.0);
        assert!(
            lo_ms <= d16_clear && d16_clear <= hi_ms,
            "D16 box_depth_bounds_msaa ({lo_ms}, {hi_ms}) must bracket quantized clear {d16_clear}"
        );
        pool.free(slot);
    }

    #[test]
    fn small_box_depth_bounds_match_per_corner_evaluation() {
        fn next(seed: &mut u32) -> u32 {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 17;
            *seed ^= *seed << 5;
            *seed
        }
        // The bounds as computed from four independent `eval_depth_at` calls.
        fn reference(tri: &TriangleSetup, [x0, y0, x1, y1]: [f32; 4], res: f32) -> (f32, f32) {
            let z = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)].map(|(x, y)| tri.eval_depth_at(x, y));
            if z.iter().any(|z| !z.is_finite()) {
                return (f32::NEG_INFINITY, f32::INFINITY);
            }
            let lo = z[0].min(z[1]).min(z[2]).min(z[3]);
            let hi = z[0].max(z[1]).max(z[2]).max(z[3]);
            let margin = 1.5 * res.max(1.0 / 16_777_215.0) + lo.abs().max(hi.abs()) * 1e-6;
            (lo - margin, hi + margin)
        }
        let bits = |(lo, hi): (f32, f32)| (lo.to_bits(), hi.to_bits());

        let origins = [
            0,
            5,
            8,
            4093,
            8191,
            -1,
            -8,
            -13,
            8_388_600,
            -8_388_608,
            i32::MAX - 40,
        ];
        let specials = [
            f32::NAN,
            f32::from_bits(0x7f80_0001), // signaling NaN
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            -0.0,
            1e-42,
        ];
        let mut seed = 0x9E37_79B9u32;
        let mut tri = TriangleSetup::default();
        for case in 0..60_000usize {
            let mut f = |scale: f32| (next(&mut seed) as i32 as f32 / i32::MAX as f32) * scale;
            tri.x0 = f(8192.0);
            tri.y0 = f(8192.0);
            (tri.z0, tri.dz10, tri.dz20) = (f(1.0), f(1.0), f(1.0));
            (tri.db1_dx, tri.db1_dy) = (f(1.0), f(1.0));
            (tri.db2_dx, tri.db2_dy) = (f(1.0), f(1.0));
            (tri.z_clamp_min, tri.z_clamp_max) = if case % 3 == 0 {
                (f32::NEG_INFINITY, f32::INFINITY)
            } else {
                (0.0, 1.0)
            };
            if case % 7 == 0 {
                let v = specials[next(&mut seed) as usize % specials.len()];
                match next(&mut seed) % 4 {
                    0 => tri.z0 = v,
                    1 => tri.dz20 = v,
                    2 => tri.db1_dx = v,
                    _ => tri.db2_dy = v,
                }
            }
            let mut pick = |n: usize| next(&mut seed) as usize % n;
            let min_x = origins[pick(origins.len())] + pick(9) as i32;
            let min_y = origins[pick(origins.len())] + pick(9) as i32;
            // Empty boxes, boxes inside one 8x8 tile and boxes across tiles.
            let max_x = min_x + pick(12) as i32;
            let max_y = min_y + pick(12) as i32;
            let res = [0.0, 1.0 / 65_535.0][pick(2)];

            let centers = [
                min_x as f32 + 0.5,
                min_y as f32 + 0.5,
                (max_x - 1).max(min_x) as f32 + 0.5,
                (max_y - 1).max(min_y) as f32 + 0.5,
            ];
            assert_eq!(
                bits(tri.box_depth_bounds(min_x, min_y, max_x, max_y, res)),
                bits(reference(&tri, centers, res)),
                "case {case}: [{min_x}, {max_x}) x [{min_y}, {max_y})"
            );
            let edges = [min_x as f32, min_y as f32, max_x as f32, max_y as f32];
            assert_eq!(
                bits(tri.box_depth_bounds_msaa(min_x, min_y, max_x, max_y, res)),
                bits(reference(&tri, edges, res)),
                "msaa case {case}: [{min_x}, {max_x}) x [{min_y}, {max_y})"
            );
        }
    }

    #[test]
    fn tile_origin_matches_floor() {
        let check = |v: f32| {
            assert_eq!(
                crate::setup::tile_origin_px(v),
                (v.floor() as i32) & !7,
                "{v}"
            );
        };
        for i in -40_000i32..=40_000 {
            let v = i as f32 / 16.0;
            for v in [v, v.next_up(), v.next_down()] {
                check(v);
            }
        }
        for v in [8_388_608.0f32, 8_388_607.5, 4_194_303.8, 1e-42, 0.0] {
            check(v);
            check(-v);
        }
    }

    #[test]
    fn high_slot_u128_flat_and_nopersp_masks_preserved_in_clip() {
        let vp = Viewport::new(100, 100);
        let flat_slot = 80usize; // location 20, component 0 (> 64!)
        let nopersp_slot = 81usize;
        let smooth_slot = 82usize;
        let flat_mask: u128 = 1u128 << flat_slot;
        let nopersp_mask: u128 = 1u128 << nopersp_slot;

        let mut v0 = ClipVertex {
            pos: [0.0, 0.0, 0.5, 1.0],
            ..Default::default()
        };
        let mut v1 = ClipVertex {
            pos: [2.0, 0.0, 0.5, 1.0],
            ..Default::default()
        };
        let mut v2 = ClipVertex {
            pos: [0.0, 1.0, 0.5, 1.0],
            ..Default::default()
        };
        v0.varyings[flat_slot] = f32::from_bits(0x7FC0_ABCD);
        v1.varyings[flat_slot] = 999.0;
        v2.varyings[flat_slot] = 888.0;
        v0.varyings[nopersp_slot] = 1.0;
        v1.varyings[nopersp_slot] = 5.0;
        v2.varyings[nopersp_slot] = 1.0;
        v0.varyings[smooth_slot] = 0.0;
        v1.varyings[smooth_slot] = 4.0;
        v2.varyings[smooth_slot] = 0.0;

        let mut poly = [ClipVertex::default(); MAX_CLIP_POLY_VERTS];
        let n = clip_triangle_vulkan_with_interp(
            &v0,
            &v1,
            &v2,
            84,
            false,
            false,
            0,
            0,
            flat_mask,
            nopersp_mask,
            &mut poly,
        );
        assert!(n >= 4);
        for i in 0..n {
            assert_eq!(
                poly[i].varyings[flat_slot].to_bits(),
                0x7FC0_ABCD,
                "high-slot flat varying bit pattern lost at vertex {i}"
            );
        }

        // Line clipping with high-slot flat & nopersp masks and w0=1, w1=3 (t=0.25, s_nopersp=0.5).
        let mut l0 = ClipVertex {
            pos: [0.0, 0.0, 0.5, 1.0],
            ..Default::default()
        };
        let mut l1 = ClipVertex {
            pos: [6.0, 0.0, 1.5, 3.0],
            ..Default::default()
        };
        l0.varyings[flat_slot] = f32::from_bits(0xFFFF_FFFF);
        l1.varyings[flat_slot] = 0.0;
        l0.varyings[nopersp_slot] = 2.0;
        l1.varyings[nopersp_slot] = 6.0;
        l0.varyings[smooth_slot] = 0.0;
        l1.varyings[smooth_slot] = 8.0;
        let (q, _) = clip_and_expand_line_vulkan_with_interp(
            &l0,
            &l1,
            84,
            &vp,
            1.0,
            false,
            0,
            0,
            0,
            0.0,
            flat_mask,
            nopersp_mask,
        )
        .expect("clipped line visible");
        for ep in &q.endpoint_varyings {
            assert_eq!(ep[flat_slot].to_bits(), 0xFFFF_FFFF);
        }
        assert!((q.endpoint_varyings[1][nopersp_slot] - 4.0).abs() < 1e-4);
        assert!((q.endpoint_varyings[1][smooth_slot] - 2.0).abs() < 1e-4);
    }

    /// Outline clip of the triangle `(x0, 0, z0)`, `(x0 + 1.5, -0.75)`, `(x0 + 1.5, 0.75)`.
    fn outline(x0: f32, z0: f32, clip0: f32, depth_clamp: bool) -> Vec<ClipVertex> {
        let mut v =
            [[x0, 0.0, z0], [x0 + 1.5, -0.75, 0.5], [x0 + 1.5, 0.75, 0.5]].map(|p| ClipVertex {
                pos: [p[0], p[1], p[2], 1.0],
                clip_dist: [1.0; 8],
                ..Default::default()
            });
        v[0].clip_dist[0] = clip0;
        v[0].varyings[0] = f32::from_bits(0xFFFF_FFFF);
        let mut poly = [ClipVertex::default(); MAX_CLIP_POLY_VERTS];
        let vp = Viewport::new(64, 64);
        let n = clip_polygon_outline_vulkan(
            &v[0],
            &v[1],
            &v[2],
            1,
            &vp,
            depth_clamp,
            1,
            0,
            1,
            0,
            &mut poly,
        );
        poly[..n].to_vec()
    }

    #[test]
    fn outline_clip_ignores_xy_and_keeps_user_clip_and_flat_bits() {
        // Left XY crossing stays unsplit (3 verts), user ClipDistance splits (4 verts), inside stays 3.
        for (x0, clip0, verts) in [(-1.75, 1.0, 3), (-0.75, -1.0, 4), (-0.75, 1.0, 3)] {
            let poly = outline(x0, 0.5, clip0, false);
            assert_eq!(poly.len(), verts, "x0={x0} clip0={clip0}");
            for v in &poly {
                assert_eq!(v.varyings[0].to_bits(), 0xFFFF_FFFF);
            }
        }
        let left = outline(-1.75, 0.5, 1.0, false);
        assert_eq!(left.iter().filter(|v| v.pos[0] == -1.0).count(), 0);
    }

    #[test]
    fn outline_clip_adds_z_boundary_only_without_depth_clamp() {
        for z0 in [-0.5, 1.5] {
            assert_eq!(outline(-0.75, z0, 1.0, false).len(), 4, "z0={z0}");
            assert_eq!(outline(-0.75, z0, 1.0, true).len(), 3, "z0={z0}");
        }
    }

    #[test]
    fn outline_clip_merges_on_plane_duplicates() {
        // (0, -0.75) lies on the user ClipDistance == 0 plane, (-0.75, 0) is outside it.
        let mut v = [[0.0, -0.75], [-0.75, 0.0], [0.5, 0.0]].map(|p| ClipVertex {
            pos: [p[0], p[1], 0.5, 1.0],
            ..Default::default()
        });
        v[0].clip_dist[0] = 0.0;
        v[1].clip_dist[0] = -1.0;
        v[2].clip_dist[0] = 1.0;
        let mut poly = [ClipVertex::default(); MAX_CLIP_POLY_VERTS];
        let vp = Viewport::new(64, 64);
        let mut clip = |a: &ClipVertex, b: &ClipVertex, c: &ClipVertex| {
            clip_polygon_outline_vulkan(a, b, c, 0, &vp, false, 1, 0, 0, 0, &mut poly)
        };
        assert_eq!(clip(&v[0], &v[1], &v[2]), 3);
        // Coincident vertices of a triangle that needs no clipping are not touched.
        assert_eq!(clip(&v[2], &v[2], &v[0]), 3);
        // An edge on the plane with the third vertex outside leaves one segment.
        let mut top = v[0];
        top.pos[1] = 0.75;
        assert_eq!(clip(&v[0], &v[1], &top), 2);
    }

    #[test]
    fn clipped_expanders_keep_vertices_off_plane_by_rounding() {
        let vp = Viewport::new(64, 64);
        let mut a = ClipVertex {
            pos: [-1.0000001, -0.5, -1e-8, 1.0],
            point_size: 4.0,
            ..Default::default()
        };
        a.clip_dist[0] = -1e-8;
        let mut b = a;
        b.pos[1] = 0.5;
        assert!(expand_point_vulkan(&a, &vp, false, 1, 0).is_none());
        assert!(expand_clipped_point_vulkan(&a, &vp, false).is_some());
        assert!(expand_clipped_line_vulkan(&a, &b, &vp, 1.0, 0, 0.0).is_some());
    }

    /// A NaN `ClipDistance` makes the clipper emit NaN vertices on the edges it crosses. They
    /// must yield no quad: a NaN end snaps to a far corner in `Fixed24_8`, which leaves a wedge
    /// from the finite end of a line.
    #[test]
    fn clipped_expanders_reject_nan_vertices() {
        let vp = Viewport::new(64, 64);
        let pos = [
            [0.5, 0.5, 0.5, 1.0],
            [0.5, -0.5, 0.5, 1.0],
            [-0.5, 0.0, 0.5, 1.0],
        ];
        let poly = outline_of(&clip_tri(pos, [1.0, 1.0, f32::NAN]), &vp);
        let finite = |v: &ClipVertex| v.pos.iter().all(|c| c.is_finite());
        assert_eq!(poly.len(), 4);
        assert_eq!(poly.iter().filter(|v| finite(v)).count(), 2);
        for (i, a) in poly.iter().enumerate() {
            let point = expand_clipped_point_vulkan(a, &vp, false);
            assert_eq!(point.is_some(), finite(a), "point {i}");
            let b = &poly[(i + 1) % poly.len()];
            for mode in 0..3 {
                let line = expand_clipped_line_vulkan(a, b, &vp, 2.0, mode, 0.0);
                assert_eq!(
                    line.is_some(),
                    finite(a) && finite(b),
                    "edge {i} mode {mode}"
                );
            }
        }
        // Only `z` is NaN, as `depthClamp` can leave it: the rest of the vertex is usable.
        let mut bad = poly[0];
        bad.pos[2] = f32::NAN;
        assert!(expand_clipped_point_vulkan(&bad, &vp, true).is_none());
        for (a, b) in [(&bad, &poly[1]), (&poly[1], &bad)] {
            assert!(expand_clipped_line_vulkan(a, b, &vp, 2.0, 0, 0.0).is_none());
        }
    }

    /// Triangle from clip-space positions and one user clip distance per vertex.
    fn clip_tri(pos: [[f32; 4]; 3], clip: [f32; 3]) -> [ClipVertex; 3] {
        let mut v = pos.map(|pos| ClipVertex {
            pos,
            ..Default::default()
        });
        for (v, d) in v.iter_mut().zip(clip) {
            v.clip_dist[0] = d;
        }
        v
    }

    fn outline_of(v: &[ClipVertex; 3], vp: &Viewport) -> Vec<ClipVertex> {
        let mut poly = [ClipVertex::default(); MAX_CLIP_POLY_VERTS];
        let n =
            clip_polygon_outline_vulkan(&v[0], &v[1], &v[2], 0, vp, false, 1, 0, 0, 0, &mut poly);
        poly[..n].to_vec()
    }

    fn front(v: &[ClipVertex; 3], vp: &Viewport, face: FrontFace) -> bool {
        triangle_is_front_facing(v[0].pos, v[1].pos, v[2].pos, vp, face)
    }

    #[test]
    fn unclipped_facing_matches_clipped_polygon_area() {
        // Inside, cut by a frustum plane, by the user plane, w != 1, one vertex behind the eye.
        let cases = [
            (
                [
                    [-0.5, -0.5, 0.5, 1.0],
                    [0.5, -0.5, 0.5, 1.0],
                    [0.0, 0.5, 0.5, 1.0],
                ],
                [1.0; 3],
            ),
            (
                [
                    [-1.75, 0.0, 0.5, 1.0],
                    [-0.25, -0.75, 0.5, 1.0],
                    [-0.25, 0.75, 0.5, 1.0],
                ],
                [1.0; 3],
            ),
            (
                [
                    [-0.75, 0.0, 0.5, 1.0],
                    [0.75, -0.75, 0.5, 1.0],
                    [0.75, 0.75, 0.5, 1.0],
                ],
                [-1.0, 1.0, 1.0],
            ),
            (
                [
                    [-1.3, -0.2, 0.6, 2.0],
                    [0.9, -2.1, 1.0, 3.0],
                    [0.2, 0.4, 0.2, 0.5],
                ],
                [1.0; 3],
            ),
            (
                [
                    [-0.5, -0.5, 0.5, 1.0],
                    [0.5, -0.5, 0.5, 1.0],
                    [0.0, 0.5, 0.1, -0.5],
                ],
                [1.0; 3],
            ),
        ];
        let mut flipped = Viewport::new(64, 64);
        flipped.y = 64.0;
        flipped.height = -64.0;
        for (case, (pos, clip)) in cases.into_iter().enumerate() {
            for vp in [Viewport::new(64, 64), flipped] {
                for order in [[0, 1, 2], [0, 2, 1]] {
                    let v = clip_tri(order.map(|i| pos[i]), order.map(|i| clip[i]));
                    let poly = outline_of(&v, &vp);
                    assert!(poly.len() >= 3, "case {case}");
                    let xy = |v: &ClipVertex| {
                        (
                            vp.x + (v.pos[0] / v.pos[3] * 0.5 + 0.5) * vp.width,
                            vp.y + (v.pos[1] / v.pos[3] * 0.5 + 0.5) * vp.height,
                        )
                    };
                    let (x0, y0) = xy(&poly[0]);
                    let area: f32 = poly[1..]
                        .windows(2)
                        .map(|w| {
                            let ((xa, ya), (xb, yb)) = (xy(&w[0]), xy(&w[1]));
                            (xa - x0) * (yb - y0) - (ya - y0) * (xb - x0)
                        })
                        .sum();
                    assert!(area.abs() > 1.0, "case {case}: area {area}");
                    assert_eq!(front(&v, &vp, FrontFace::CounterClockwise), area < 0.0);
                    assert_eq!(front(&v, &vp, FrontFace::Clockwise), area > 0.0);
                }
            }
        }
    }

    #[test]
    fn segment_and_point_face_like_their_unclipped_triangle() {
        let vp = Viewport::new(64, 64);
        // In this order the corners wind counter-clockwise on screen.
        let pos = [
            [0.0, -0.75, 0.5, 1.0],
            [0.0, 0.75, 0.5, 1.0],
            [0.75, 0.0, 0.5, 1.0],
        ];
        // An edge on the user plane, a corner on it, and a sliver below one sub-pixel step.
        for (clip, verts) in [
            ([0.0, 0.0, -1.0], 2),
            ([0.0, -1.0, -1.0], 1),
            ([1e-6, 1e-6, -1.0], 2),
        ] {
            for (order, ccw) in [([0, 1, 2], true), ([1, 0, 2], false)] {
                let v = clip_tri(order.map(|i| pos[i]), order.map(|i| clip[i]));
                assert_eq!(outline_of(&v, &vp).len(), verts, "clip {clip:?}");
                assert_eq!(front(&v, &vp, FrontFace::CounterClockwise), ccw);
                assert_eq!(front(&v, &vp, FrontFace::Clockwise), !ccw);
            }
        }
        // A zero-area triangle is back-facing under either front face.
        let flat = clip_tri(
            [
                [0.0, 0.0, 0.5, 1.0],
                [2.0, 0.0, 0.5, 1.0],
                [0.5, 0.0, 0.5, 1.0],
            ],
            [1.0; 3],
        );
        assert!(!front(&flat, &vp, FrontFace::CounterClockwise));
        assert!(!front(&flat, &vp, FrontFace::Clockwise));
    }

    #[test]
    fn clipped_polygon_edge_counts() {
        for (poly_n, edges) in [(0, 0), (1, 0), (2, 1), (3, 3), (4, 4), (17, 17)] {
            assert_eq!(clipped_polygon_edge_count(poly_n), edges, "poly_n={poly_n}");
        }
    }

    #[test]
    fn clipped_polygon_depth_bias_reads_only_the_polygon() {
        let vp = Viewport::new(64, 64);
        let opts = RasterOptions {
            depth_bias_enable: true,
            depth_bias_slope: 1.0,
            ..Default::default()
        };
        let bias = |poly: &[ClipVertex]| clipped_polygon_depth_bias(poly, &vp, &opts);
        // Vertex at screen (x, y) with depth z.
        let at = |x: f32, y: f32, z: f32| ClipVertex {
            pos: [x / 32.0 - 1.0, y / 32.0 - 1.0, z, 1.0],
            ..Default::default()
        };

        // Fewer than 3 vertices: no offset, whatever an earlier triangle left behind them.
        let mut buf = [at(60.0, 2.0, 0.9); 4];
        buf[0] = at(8.0, 8.0, 0.25);
        buf[1] = at(8.0, 40.0, 0.75);
        for poly_n in 0..3 {
            assert_eq!(bias(&buf[..poly_n]), 0.0, "poly_n={poly_n}");
        }

        // The largest fan triangle ends at the last vertex. It lies on z = 0.25 + x / 64,
        // the second vertex does not.
        let [a, b, c, d] = [
            at(0.0, 0.0, 0.25),
            at(4.0, 0.0, 0.75),
            at(8.0, 4.0, 0.375),
            at(0.0, 32.0, 0.25),
        ];
        assert_eq!(bias(&[a, b, c, d]), 1.0 / 64.0);
        // The other winding flips the area sign, not the slope.
        assert_eq!(bias(&[a, d, c, b]), 1.0 / 64.0);
        let off = RasterOptions::default();
        assert_eq!(clipped_polygon_depth_bias(&[a, b, c, d], &vp, &off), 0.0);

        // Polygons without area: collinear, and repeating non-adjacent vertices.
        assert_eq!(bias(&[a, at(4.0, 4.0, 0.5), at(8.0, 8.0, 0.9)]), 0.0);
        assert_eq!(bias(&[a, d, a, d]), 0.0);

        // Constant depth bias MUST still apply when clipping leaves a single point (len == 1),
        // a 2-vertex segment (len == 2), or a degenerate/collinear polygon (both fixed-point
        // depth_res_r and D32_SFLOAT depth_res_r == 0.0, respecting depth_bias_clamp).
        let const_opts = RasterOptions {
            depth_bias_enable: true,
            depth_bias_constant: 2.0,
            depth_bias_slope: 1.0,
            depth_res_r: 1.0 / 65535.0,
            ..Default::default()
        };
        assert_eq!(clipped_polygon_depth_bias(&[], &vp, &const_opts), 0.0);
        let expected_const = 2.0 / 65535.0;
        assert_eq!(
            clipped_polygon_depth_bias(&[buf[0]], &vp, &const_opts),
            expected_const
        );
        assert_eq!(
            clipped_polygon_depth_bias(&buf[..2], &vp, &const_opts),
            expected_const
        );
        assert_eq!(
            clipped_polygon_depth_bias(
                &[a, at(4.0, 4.0, 0.5), at(8.0, 8.0, 0.9)],
                &vp,
                &const_opts
            ),
            expected_const
        );
        // D32_SFLOAT (`depth_res_r == 0.0`) computes `r` from vertex depth `z`, and respects clamp.
        let float_opts = RasterOptions {
            depth_bias_enable: true,
            depth_bias_constant: 4.0,
            depth_bias_clamp: 1e-6,
            depth_res_r: 0.0,
            ..Default::default()
        };
        let b_pt = clipped_polygon_depth_bias(&[at(8.0, 8.0, 0.5)], &vp, &float_opts);
        assert!(b_pt > 0.0 && b_pt <= 1e-6, "got {b_pt}");
    }

    #[test]
    fn clipped_line_rejects_nan_and_overflow_endpoints() {
        let vp = Viewport::new(64, 64);
        let mk = |pos: [f32; 4]| ClipVertex {
            pos,
            ..Default::default()
        };
        // Non-positive or NaN clip.w must be rejected cleanly.
        assert!(expand_clipped_line_vulkan(
            &mk([0.0, 0.0, 0.5, f32::NAN]),
            &mk([0.5, 0.0, 0.5, 1.0]),
            &vp,
            1.0,
            0,
            0.0,
        )
        .is_none());
        assert!(expand_clipped_line_vulkan(
            &mk([0.0, 0.0, 0.5, 0.0]),
            &mk([0.5, 0.0, 0.5, 1.0]),
            &vp,
            1.0,
            0,
            0.0,
        )
        .is_none());
        // Huge finite screen deltas whose dx*dx + dy*dy overflows f32 to +inf must return None.
        assert!(expand_clipped_line_vulkan(
            &mk([-1.0e20, 0.0, 0.5, 1.0]),
            &mk([1.0e20, 0.0, 0.5, 1.0]),
            &vp,
            1.0,
            1,
            0.0,
        )
        .is_none());
        // Valid finite segment still produces a quad.
        assert!(expand_clipped_line_vulkan(
            &mk([-0.5, 0.0, 0.5, 1.0]),
            &mk([0.5, 0.0, 0.5, 1.0]),
            &vp,
            1.0,
            1,
            0.0,
        )
        .is_some());
    }

    #[test]
    fn outline_point_and_edge_skip_synthetic_xy_border() {
        let vp = Viewport::new(64, 64);
        let mk = |pos: [f32; 4]| ClipVertex {
            pos,
            point_size: 1.0,
            ..Default::default()
        };
        // Oversized triangle covering the entire viewport: stays unsplit by XY planes, and all 3
        // original vertices fail the XY point clip test -> zero points emitted.
        let oversized = [
            mk([-2.0, -2.0, 0.5, 1.0]),
            mk([-2.0, 6.0, 0.5, 1.0]),
            mk([6.0, -2.0, 0.5, 1.0]),
        ];
        let mut poly = [ClipVertex::default(); MAX_CLIP_POLY_VERTS];
        let n = clip_polygon_outline_vulkan(
            &oversized[0],
            &oversized[1],
            &oversized[2],
            0,
            &vp,
            false,
            0,
            0,
            0,
            0,
            &mut poly,
        );
        assert_eq!(n, 3);
        for pv in &poly[..n] {
            assert!(expand_outline_point_vulkan(pv, &vp).is_none());
        }

        // Near-plane Z clip creates vertices inside XY -> expand_outline_point_vulkan emits them
        // with unclamped `cz` so polygon depth bias runs before depth clamp.
        let near = [
            mk([-0.75, 0.0, -0.5, 1.0]),
            mk([0.75, -0.75, 0.5, 1.0]),
            mk([0.75, 0.75, 0.5, 1.0]),
        ];
        let n_near = clip_polygon_outline_vulkan(
            &near[0], &near[1], &near[2], 0, &vp, false, 0, 0, 0, 0, &mut poly,
        );
        assert_eq!(n_near, 4);
        assert_eq!(
            poly[..n_near]
                .iter()
                .filter(|pv| expand_outline_point_vulkan(pv, &vp).is_some())
                .count(),
            4
        );

        // Diagonal edge crossing x = -1 clips cleanly to x = -1 without synthesizing a border edge.
        let e0 = mk([-1.75, 0.0, 0.5, 1.0]);
        let e1 = mk([-0.25, -0.75, 0.5, 1.0]);
        let (q, _) = expand_outline_edge_vulkan(&e0, &e1, 0, &vp, 2.0, 0, 0.0, 0, 0)
            .expect("crossing edge must survive XY clip");
        assert!(q
            .corners
            .iter()
            .all(|c| c[0].is_finite() && c[1].is_finite()));
        // Edge wholly outside x < -1 is rejected.
        assert!(expand_outline_edge_vulkan(
            &mk([-2.0, -2.0, 0.5, 1.0]),
            &mk([-2.0, 6.0, 0.5, 1.0]),
            0,
            &vp,
            2.0,
            0,
            0.0,
            0,
            0,
        )
        .is_none());
    }
}
