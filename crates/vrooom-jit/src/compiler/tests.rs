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

//! Unit and end-to-end JIT shader compilation & execution tests.

use super::*;
    use crate::runtime::Z_QUAD_F32_LUT;
    use crate::DescriptorTable;
    use std::process::Command;
    use vrooom_rast::{ClipVertex, CullMode, FrontFace, Viewport};

    fn compile_glsl(ext: &str, src: &str) -> Vec<u32> {
        let unique = format!(
            "/tmp/vrooom_jit_test_{}_{}.{ext}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let spv_path = format!("{unique}.spv");
        std::fs::write(&unique, src).unwrap();
        let status = Command::new("glslangValidator")
            .args(["--target-env", "vulkan1.3", &unique, "-o", &spv_path])
            .status()
            .expect("glslangValidator must be installed");
        assert!(status.success(), "glslangValidator failed");
        let bytes = std::fs::read(&spv_path).unwrap();
        let _ = std::fs::remove_file(&unique);
        let _ = std::fs::remove_file(&spv_path);
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn jit_compute_divergent_if_else_and_loop_across_w4_w16_w64() {
        let spv = compile_glsl(
            "comp",
            r#"
            #version 450
            layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
            layout(set = 0, binding = 0) readonly buffer InA { float a[]; };
            layout(set = 0, binding = 1) readonly buffer InB { float b[]; };
            layout(set = 0, binding = 2) writeonly buffer OutC { float c[]; };
            layout(push_constant) uniform PC { float scale; uint count; } pc;
            void main() {
                uint idx = gl_GlobalInvocationID.x;
                if (idx >= pc.count) return;
                float acc = a[idx] * pc.scale;
                if ((idx & 1u) == 0u) {
                    acc = acc + b[idx];
                } else {
                    acc = acc - b[idx];
                }
                for (uint k = 0u; k < (idx & 3u); ++k) {
                    acc = fma(acc, 1.01, 0.5);
                }
                c[idx] = sqrt(abs(acc));
            }
            "#,
        );

        let compiled = compile_compute_shader(&spv, "main").expect("JIT compile failed");
        assert_eq!(compiled.local_size, [64, 1, 1]);

        let count: usize = 53;
        let mut a: Vec<f32> = (0..64).map(|i| (i as f32) * 1.25 + 1.0).collect();
        let mut b: Vec<f32> = (0..64).map(|i| (i as f32) * 0.5 + 0.25).collect();

        #[repr(C)]
        struct Pc {
            scale: f32,
            count: u32,
        }
        let pc = Pc {
            scale: 2.0,
            count: count as u32,
        };

        for wave_w in [4u32, 16u32, 64u32] {
            let mut c = vec![-999.0f32; 64];
            let mut desc = DescriptorTable::default();
            desc.buffers[0][0] = DescriptorBufferBinding {
                ptr: a.as_mut_ptr() as *mut u8,
                size: (a.len() * 4) as u64,
            };
            desc.buffers[0][1] = DescriptorBufferBinding {
                ptr: b.as_mut_ptr() as *mut u8,
                size: (b.len() * 4) as u64,
            };
            desc.buffers[0][2] = DescriptorBufferBinding {
                ptr: c.as_mut_ptr() as *mut u8,
                size: (c.len() * 4) as u64,
            };

            let mut base = 0u32;
            while base < 64 {
                let lanes = (64 - base).min(wave_w);
                let mask = if lanes == 64 { u64::MAX } else { (1u64 << lanes) - 1 };
                let mut ctx = ComputeWaveContext {
                    wave_width: wave_w,
                    local_linear_base: base,
                    exec_mask: mask,
                    workgroup_id: [0, 0, 0],
                    _pad0: 0,
                    num_workgroups: [1, 1, 1],
                    _pad1: 0,
                    local_size: [64, 1, 1],
                    _pad2: 0,
                    descriptors: &desc,
                    push_constants: (&pc as *const Pc) as *const u8,
                    push_constants_size: core::mem::size_of::<Pc>() as u32,
                    resume_phase: 0,
                    workgroup_mem: core::ptr::null_mut(),
                    workgroup_mem_size: 0,
                    spill_stride: 0,
                    spill_ptr: core::ptr::null_mut(),
            sg_scratch_write: core::ptr::null_mut(),
            sg_scratch_read: core::ptr::null(),
                };
                unsafe { (compiled.entry_fn)(&mut ctx) };
                base += wave_w;
            }

            for i in 0..64 {
                if i < count {
                    let mut acc = a[i] * pc.scale;
                    if (i & 1) == 0 {
                        acc += b[i];
                    } else {
                        acc -= b[i];
                    }
                    for _ in 0..(i & 3) {
                        acc = acc.mul_add(1.01, 0.5);
                    }
                    let expected = acc.abs().sqrt();
                    assert!((c[i] - expected).abs() < 1e-4);
                } else {
                    assert_eq!(c[i], -999.0);
                }
            }
        }
    }

    #[test]
    fn jit_vertex_and_pull_model_fragment_rgb_triangle() {
        let vs_spv = compile_glsl(
            "vert",
            r#"
            #version 450
            layout(location = 0) in vec2 inPos;
            layout(location = 1) in vec3 inColor;
            layout(location = 0) out vec3 fragColor;
            void main() {
                gl_Position = vec4(inPos, 0.5, 1.0);
                fragColor = inColor;
            }
            "#,
        );
        let fs_spv = compile_glsl(
            "frag",
            r#"
            #version 450
            layout(location = 0) in vec3 fragColor;
            layout(location = 0) out vec4 outColor;
            void main() {
                outColor = vec4(fragColor, 1.0);
            }
            "#,
        );

        let vs = compile_vertex_shader(&vs_spv, "main").expect("VS JIT compile failed");
        let fs = compile_fragment_shader(&fs_spv, "main").expect("FS JIT compile failed");
        assert!(vs.output_varying_scalars >= 3);
        assert!(fs.input_varying_scalars >= 3);

        // Execute VS on 3 vertices in a W=4 wave!
        let v_idx = [0i32; 64];
        let mut in_attrs = vec![0.0f32; MAX_VARYING_SCALARS * 64];
        let mut out_pos = vec![0.0f32; 4 * 64];
        let mut out_attrs = vec![0.0f32; MAX_VARYING_SCALARS * 64];
        let positions = [(0.0f32, -0.5f32), (-0.5, 0.5), (0.5, 0.5)];
        let colors = [(1.0f32, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)];
        for lane in 0..3 {
            in_attrs[0 * 64 + lane] = positions[lane].0;
            in_attrs[1 * 64 + lane] = positions[lane].1;
            in_attrs[4 * 64 + lane] = colors[lane].0;
            in_attrs[5 * 64 + lane] = colors[lane].1;
            in_attrs[6 * 64 + lane] = colors[lane].2;
        }
        let desc = DescriptorTable::default();
        let mut vs_ctx = VertexWaveContext {
            wave_width: 4,
            instance_index: 0,
            exec_mask: 0b0111,
            vertex_indices: v_idx.as_ptr(),
            in_attrs: in_attrs.as_ptr(),
            out_pos: out_pos.as_mut_ptr(),
            out_attrs: out_attrs.as_mut_ptr(),
            descriptors: &desc,
            push_constants: core::ptr::null(),
            push_constants_size: 0,
            base_vertex: 0,
            base_instance: 0,
            draw_index: 0,
            out_point_size: core::ptr::null_mut(),
            out_clip_dist: core::ptr::null_mut(),
            out_cull_dist: core::ptr::null_mut(),
            out_viewport_index: core::ptr::null_mut(),
            view_index: 0,
        };
        unsafe { (vs.entry_fn)(&mut vs_ctx) };

        let mut verts = [ClipVertex::default(); 3];
        for i in 0..3 {
            verts[i].pos = [
                out_pos[0 * 64 + i],
                out_pos[1 * 64 + i],
                out_pos[2 * 64 + i],
                out_pos[3 * 64 + i],
            ];
            for c in 0..3 {
                verts[i].varyings[c] = out_attrs[c * 64 + i];
            }
        }
        assert_eq!(verts[0].pos, [0.0, -0.5, 0.5, 1.0]);
        assert_eq!(verts[1].varyings[1], 1.0);

        // Build TriangleSetup and run pull-model FS on an 8×8 interior tile (32, 32) at W=64!
        let vp = Viewport::new(64, 64);
        let mut setup = TriangleSetup::default();
        assert!(setup.build(
            &verts[0],
            &verts[1],
            &verts[2],
            &vp,
            vp.pixel_rect(),
            CullMode::None,
            FrontFace::CounterClockwise,
            3,
        ));
        let mut out_color = vec![0.0f32; 4 * 64];
        let mut out_depth = vec![0.0f32; 64];
        let mut fs_ctx = FragmentWaveContext {
            wave_width: 64,
            quad_base: 0,
            tile_px_x: 32,
            tile_px_y: 32,
            exec_mask: u64::MAX,
            live_mask: u64::MAX,
            tri: &setup,
            z_lut: Z_QUAD_F32_LUT.0.as_ptr(),
            out_color: out_color.as_mut_ptr(),
            out_depth: out_depth.as_mut_ptr(),
            descriptors: &desc,
            push_constants: core::ptr::null(),
            push_constants_size: 0,
            flags: 0,
            ..Default::default()
        };
        unsafe { (fs.entry_fn)(&mut fs_ctx) };

        // Lane 0 is pixel (32.5, 32.5), well inside the triangle: R+G+B == 1.0, A == 1.0, Z == 0.5!
        let r = out_color[0 * 64];
        let g = out_color[1 * 64];
        let b = out_color[2 * 64];
        let a = out_color[3 * 64];
        assert!((r + g + b - 1.0).abs() < 1e-4, "RGB sum != 1: ({r},{g},{b})");
        assert!((a - 1.0).abs() < 1e-5);
        assert!((out_depth[0] - 0.5).abs() < 1e-5);

        // Verify specialized FullAffineNoDepth entrypoint matches general entrypoint on all 64 lanes!
        assert_eq!(fs.full_color_output_mask, 0b1);
        let fast_fn = fs.fast_affine_nodepth_fn.expect("expected fast_affine_nodepth_fn");
        let mut fast_color = vec![-99.0f32; 4 * 64];
        let mut fast_depth = vec![-7.0f32; 64];
        let mut fast_ctx = FragmentWaveContext {
            wave_width: 64,
            quad_base: 0,
            tile_px_x: 32,
            tile_px_y: 32,
            exec_mask: u64::MAX,
            live_mask: u64::MAX,
            tri: &setup,
            z_lut: Z_QUAD_F32_LUT.0.as_ptr(),
            out_color: fast_color.as_mut_ptr(),
            out_depth: fast_depth.as_mut_ptr(),
            descriptors: &desc,
            push_constants: core::ptr::null(),
            push_constants_size: 0,
            flags: FS_FLAG_SKIP_DEPTH,
            ..Default::default()
        };
        unsafe { fast_fn(&mut fast_ctx) };
        for i in 0..(4 * 64) {
            assert!(
                (fast_color[i] - out_color[i]).abs() < 1e-5,
                "fast vs general color mismatch at {i}: {} vs {}",
                fast_color[i],
                out_color[i]
            );
        }
        // fast_affine_nodepth_fn must not touch out_depth!
        assert!(fast_depth.iter().all(|&d| d == -7.0));
    }

    #[test]
    fn jit_vkcube_shaders_ubo_mat4_mat3_lighting() {
        let vs_spv = compile_glsl(
            "vert",
            r#"
            #version 420 core
            layout(std140, set = 0, binding = 0) uniform block {
                uniform mat4 modelviewMatrix;
                uniform mat4 modelviewprojectionMatrix;
                uniform mat3 normalMatrix;
            };
            layout(location = 0) in vec4 in_position;
            layout(location = 1) in vec4 in_color;
            layout(location = 2) in vec3 in_normal;
            vec4 lightSource = vec4(2.0, 2.0, 20.0, 0.0);
            layout(location = 0) out vec4 vVaryingColor;
            void main() {
                gl_Position = modelviewprojectionMatrix * in_position;
                vec3 vEyeNormal = normalMatrix * in_normal;
                vec4 vPosition4 = modelviewMatrix * in_position;
                vec3 vPosition3 = vPosition4.xyz / vPosition4.w;
                vec3 vLightDir = normalize(lightSource.xyz - vPosition3);
                float diff = max(0.0, dot(vEyeNormal, vLightDir));
                vVaryingColor = vec4(diff * in_color.rgb, 1.0);
            }
            "#,
        );
        let fs_spv = compile_glsl(
            "frag",
            r#"
            #version 420 core
            layout(location = 0) in vec4 vVaryingColor;
            layout(location = 0) out vec4 f_color;
            void main() {
                f_color = vVaryingColor;
            }
            "#,
        );

        let vs = compile_vertex_shader(&vs_spv, "main").expect("vkcube VS JIT failed");
        let _fs = compile_fragment_shader(&fs_spv, "main").expect("vkcube FS JIT failed");

        // Build std140 UBO matching krh/vkcube's `struct ubo` layout:
        // [0..16]  modelviewMatrix (translate z = -8)
        // [16..32] modelviewprojectionMatrix (scale 0.5, translate z = +0.5)
        // [32..44] normalMatrix (3 vec4s with MatrixStride = 16, identity)
        #[repr(C)]
        struct CubeUbo {
            mv: [f32; 16],
            mvp: [f32; 16],
            normal: [f32; 12],
        }
        let mut ubo = CubeUbo {
            mv: [
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, -8.0, 1.0,
            ],
            mvp: [
                0.5, 0.0, 0.0, 0.0,
                0.0, 0.5, 0.0, 0.0,
                0.0, 0.0, 0.5, 0.0,
                0.0, 0.0, 0.5, 1.0,
            ],
            normal: [
                1.0, 0.0, 0.0, 999.0, // padding word must be ignored by MatrixStride=16!
                0.0, 1.0, 0.0, 999.0,
                0.0, 0.0, 1.0, 999.0,
            ],
        };

        let mut desc = DescriptorTable::default();
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: (&mut ubo as *mut CubeUbo) as *mut u8,
            size: core::mem::size_of::<CubeUbo>() as u64,
        };

        let v_idx = [0i32; 64];
        let mut in_attrs = vec![0.0f32; MAX_VARYING_SCALARS * 64];
        let mut out_pos = vec![0.0f32; 4 * 64];
        let mut out_attrs = vec![0.0f32; MAX_VARYING_SCALARS * 64];

        // Lane 0: pos = (1, 0, 1, 1), color = (0.5, 0.8, 1.0, 1.0), normal = (0, 0, 1)
        in_attrs[0 * 64] = 1.0;
        in_attrs[1 * 64] = 0.0;
        in_attrs[2 * 64] = 1.0;
        in_attrs[3 * 64] = 1.0;
        in_attrs[4 * 64] = 0.5;
        in_attrs[5 * 64] = 0.8;
        in_attrs[6 * 64] = 1.0;
        in_attrs[7 * 64] = 1.0;
        in_attrs[8 * 64] = 0.0;
        in_attrs[9 * 64] = 0.0;
        in_attrs[10 * 64] = 1.0;

        let mut ctx = VertexWaveContext {
            wave_width: 4,
            instance_index: 0,
            exec_mask: 0b0001,
            vertex_indices: v_idx.as_ptr(),
            in_attrs: in_attrs.as_ptr(),
            out_pos: out_pos.as_mut_ptr(),
            out_attrs: out_attrs.as_mut_ptr(),
            descriptors: &desc,
            push_constants: core::ptr::null(),
            push_constants_size: 0,
            base_vertex: 0,
            base_instance: 0,
            draw_index: 0,
            out_point_size: core::ptr::null_mut(),
            out_clip_dist: core::ptr::null_mut(),
            out_cull_dist: core::ptr::null_mut(),
            out_viewport_index: core::ptr::null_mut(),
            view_index: 0,
        };
        unsafe { (vs.entry_fn)(&mut ctx) };

        // Expected gl_Position = mvp * (1, 0, 1, 1) = (0.5, 0.0, 1.0, 1.0)
        assert!((out_pos[0 * 64] - 0.5).abs() < 1e-5);
        assert!((out_pos[1 * 64] - 0.0).abs() < 1e-5);
        assert!((out_pos[2 * 64] - 1.0).abs() < 1e-5);
        assert!((out_pos[3 * 64] - 1.0).abs() < 1e-5);

        // Expected vPosition3 = (1, 0, -7), lightDir = normalize((2,2,20)-(1,0,-7)) = normalize(1,2,27)
        let len = (1.0f32 * 1.0 + 2.0 * 2.0 + 27.0 * 27.0).sqrt();
        let diff = 27.0 / len;
        assert!((out_attrs[0 * 64] - 0.5 * diff).abs() < 1e-4);
        assert!((out_attrs[1 * 64] - 0.8 * diff).abs() < 1e-4);
        assert!((out_attrs[2 * 64] - 1.0 * diff).abs() < 1e-4);
        assert!((out_attrs[3 * 64] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn jit_textured_shader_hot_swaps_descriptors_without_recompile() {
        let fs_spv = compile_glsl(
            "frag",
            r#"
            #version 450
            layout(set = 0, binding = 0) uniform sampler2D uCombined;
            layout(set = 0, binding = 1) uniform texture2D uSepImg;
            layout(set = 0, binding = 2) uniform sampler uSepSamp;
            layout(location = 0) in vec2 vUv;
            layout(location = 0) out vec4 outColor;
            void main() {
                vec4 a = texture(uCombined, vUv);
                vec4 b = texture(sampler2D(uSepImg, uSepSamp), vUv);
                outColor = 0.5 * (a + b);
            }
            "#,
        );
        let fs = compile_fragment_shader(&fs_spv, "main").expect("textured FS JIT failed");
        assert_eq!(fs.sample_sites.len(), 2);

        // Full-screen triangle covering (0..8, 0..8) with UV = (0.5, 0.5) constant across the quad.
        let mut v0 = ClipVertex {
            pos: [-1.0, -1.0, 0.5, 1.0],
            ..Default::default()
        };
        let mut v1 = ClipVertex {
            pos: [3.0, -1.0, 0.5, 1.0],
            ..Default::default()
        };
        let mut v2 = ClipVertex {
            pos: [-1.0, 3.0, 0.5, 1.0],
            ..Default::default()
        };
        for v in [&mut v0, &mut v1, &mut v2] {
            v.varyings[0] = 0.5;
            v.varyings[1] = 0.5;
        }
        let vp = Viewport::new(8, 8);
        let mut setup = TriangleSetup::default();
        assert!(setup.build(
            &v0,
            &v1,
            &v2,
            &vp,
            vp.pixel_rect(),
            CullMode::None,
            FrontFace::CounterClockwise,
            2,
        ));

        let cache = SamplerHelperCache::new();

        // 2×2 RGBA8 texture: [Red, Green; Blue, White]
        let mut tex_rgba8: [u8; 16] = [
            255, 0, 0, 255, 0, 255, 0, 255, // row 0
            0, 0, 255, 255, 255, 255, 255, 255, // row 1
        ];
        // 2×2 BGRA8 texture: [Blue(0,0,255), Green(0,255,0); Red(255,0,0), White]
        let mut tex_bgra8: [u8; 16] = [
            255, 0, 0, 255, 0, 255, 0, 255, // B=255,G=0,R=0 -> RGB(0,0,1); RGB(0,1,0)
            0, 0, 255, 255, 255, 255, 255, 255, // RGB(1,0,0); RGB(1,1,1)
        ];

        let mut img_rgba = crate::runtime::DescriptorImageBinding {
            ptr: tex_rgba8.as_mut_ptr(),
            size: 16,
            width: 2,
            height: 2,
            format: 37, // VK_FORMAT_R8G8B8A8_UNORM
            bpp: 4,
            ..Default::default()
        };
        img_rgba.mip_strides[0] = 8;

        let mut img_bgra = crate::runtime::DescriptorImageBinding {
            ptr: tex_bgra8.as_mut_ptr(),
            size: 16,
            width: 2,
            height: 2,
            format: 44, // VK_FORMAT_B8G8R8A8_UNORM
            bpp: 4,
            ..Default::default()
        };
        img_bgra.mip_strides[0] = 8;

        let samp_nearest = crate::runtime::DescriptorSamplerBinding {
            mag_filter: 0,
            min_filter: 0,
            address_u: 0, // REPEAT
            address_v: 0,
            ..Default::default()
        };
        let samp_linear = crate::runtime::DescriptorSamplerBinding {
            mag_filter: 1,
            min_filter: 1,
            address_u: 2, // CLAMP_TO_EDGE
            address_v: 2,
            ..Default::default()
        };

        // Pass 1: Bind RGBA8 + NEAREST to both sites -> single shared JIT helper compiled!
        let mut desc = Box::new(DescriptorTable::default());
        desc.images[0][0] = img_rgba;
        desc.samplers[0][0] = samp_nearest;
        desc.images[0][1] = img_rgba;
        desc.samplers[0][2] = samp_nearest;
        fs.resolve_sampler_sites(&mut desc, &cache);
        assert_eq!(cache.total_compilations(), 1);
        assert_eq!(cache.live_entry_count(), 1);

        let mut out_color = vec![0.0f32; 4 * 64];
        let mut out_depth = vec![0.0f32; 64];
        let mut fs_ctx = FragmentWaveContext {
            wave_width: 4,
            quad_base: 0,
            tile_px_x: 0,
            tile_px_y: 0,
            exec_mask: 0xF,
            live_mask: 0xF,
            tri: &setup,
            z_lut: Z_QUAD_F32_LUT.0.as_ptr(),
            out_color: out_color.as_mut_ptr(),
            out_depth: out_depth.as_mut_ptr(),
            descriptors: &*desc,
            push_constants: core::ptr::null(),
            push_constants_size: 0,
            flags: 0,
            ..Default::default()
        };
        unsafe { (fs.entry_fn)(&mut fs_ctx) };
        // At UV=(0.5,0.5) on 2×2 NEAREST: floor(1.0)=1 -> texel (1,1) = White (1,1,1,1)!
        assert!((out_color[0 * 64] - 1.0).abs() < 1e-4);
        assert!((out_color[1 * 64] - 1.0).abs() < 1e-4);
        assert!((out_color[2 * 64] - 1.0).abs() < 1e-4);

        // Pass 2: Hot-swap descriptor binding to BGRA8 + LINEAR on the SAME compiled shader!
        desc.images[0][0] = img_bgra;
        desc.samplers[0][0] = samp_linear;
        desc.images[0][1] = img_bgra;
        desc.samplers[0][2] = samp_linear;
        fs.resolve_sampler_sites(&mut desc, &cache);
        assert_eq!(cache.total_compilations(), 2);
        assert_eq!(cache.live_entry_count(), 2);

        fs_ctx.descriptors = &*desc;
        unsafe { (fs.entry_fn)(&mut fs_ctx) };
        // At UV=(0.5,0.5) on 2×2 LINEAR: exact average of 4 texels = (0.5, 0.5, 0.5, 1.0)!
        assert!((out_color[0 * 64] - 0.5).abs() < 1e-3, "got {}", out_color[0 * 64]);
        assert!((out_color[1 * 64] - 0.5).abs() < 1e-3);
        assert!((out_color[2 * 64] - 0.5).abs() < 1e-3);
        assert!((out_color[3 * 64] - 1.0).abs() < 1e-3);

        // Drop shader -> refcounted sampler cache entries drop to 0 automatically!
        drop(fs);
        assert_eq!(cache.live_entry_count(), 0);
    }

    #[test]
    fn jit_storage_image_array_length_and_ssbo_atomics() {
        let spv = compile_glsl(
            "comp",
            r#"
            #version 450
            layout(local_size_x = 16, local_size_y = 1, local_size_z = 1) in;
            layout(set = 0, binding = 0, rgba8) readonly uniform image2D uSrc;
            layout(set = 0, binding = 1, rgba8) writeonly uniform image2D uDst;
            layout(set = 0, binding = 2) buffer Stats {
                uint sum;
                uint max_val;
                uint cas_winner;
                uint arr_len;
                uint elems[];
            } stats;
            void main() {
                uint id = gl_GlobalInvocationID.x;
                ivec2 sz = imageSize(uSrc);
                int x = int(id) % sz.x;
                int y = int(id) / sz.x;
                vec4 px = imageLoad(uSrc, ivec2(x, y));
                imageStore(uDst, ivec2(x, y), vec4(px.b, px.g, px.r, 1.0));
                atomicAdd(stats.sum, id + 1u);
                atomicMax(stats.max_val, id * 3u);
                atomicCompSwap(stats.cas_winner, 0u, id + 100u);
                if (id == 0u) {
                    stats.arr_len = uint(stats.elems.length());
                }
                if (id < uint(stats.elems.length())) {
                    stats.elems[id] = id * 2u;
                }
            }
            "#,
        );
        let cs = compile_compute_shader(&spv, "main").expect("storage/atomic CS JIT failed");

        let mut src_img = vec![0u8; 4 * 4 * 4];
        for i in 0..16 {
            src_img[i * 4] = (i * 10) as u8; // R
            src_img[i * 4 + 1] = 128; // G
            src_img[i * 4 + 2] = 255; // B
            src_img[i * 4 + 3] = 255; // A
        }
        let mut dst_img = vec![0u8; 4 * 4 * 4];
        // Stats header (4 u32s) + 12 runtime array elements = 16 u32s = 64 bytes
        let mut ssbo = vec![0u32; 16];

        let mut desc = Box::new(DescriptorTable::default());
        desc.images[0][0] = crate::runtime::DescriptorImageBinding {
            ptr: src_img.as_mut_ptr(),
            size: src_img.len() as u64,
            width: 4,
            height: 4,
            format: 37,
            bpp: 4,
            ..Default::default()
        };
        desc.images[0][0].mip_strides[0] = 16;
        desc.images[0][1] = crate::runtime::DescriptorImageBinding {
            ptr: dst_img.as_mut_ptr(),
            size: dst_img.len() as u64,
            width: 4,
            height: 4,
            format: 37,
            bpp: 4,
            ..Default::default()
        };
        desc.images[0][1].mip_strides[0] = 16;
        desc.buffers[0][2] = DescriptorBufferBinding {
            ptr: ssbo.as_mut_ptr() as *mut u8,
            size: (ssbo.len() * 4) as u64,
        };

        let mut ctx = ComputeWaveContext {
            wave_width: 16,
            local_linear_base: 0,
            exec_mask: 0xFFFF,
            workgroup_id: [0, 0, 0],
            _pad0: 0,
            num_workgroups: [1, 1, 1],
            _pad1: 0,
            local_size: [16, 1, 1],
            _pad2: 0,
            descriptors: &*desc,
            push_constants: core::ptr::null(),
            push_constants_size: 0,
            resume_phase: 0,
            workgroup_mem: core::ptr::null_mut(),
            workgroup_mem_size: 0,
            spill_stride: 0,
            spill_ptr: core::ptr::null_mut(),
            sg_scratch_write: core::ptr::null_mut(),
            sg_scratch_read: core::ptr::null(),
        };
        unsafe { (cs.entry_fn)(&mut ctx) };

        // Check swapped R/B in destination storage image
        for i in 0..16 {
            assert_eq!(dst_img[i * 4], 255);
            assert_eq!(dst_img[i * 4 + 1], 128);
            assert_eq!(dst_img[i * 4 + 2], (i * 10) as u8);
            assert_eq!(dst_img[i * 4 + 3], 255);
        }
        // Check atomics & OpArrayLength
        assert_eq!(ssbo[0], (1..=16u32).sum::<u32>()); // 136
        assert_eq!(ssbo[1], 15 * 3); // 45
        assert!((100..116).contains(&ssbo[2])); // exactly one winner
        assert_eq!(ssbo[3], 12); // OpArrayLength == 12!
        for i in 0..12 {
            assert_eq!(ssbo[4 + i], (i * 2) as u32);
        }
    }

    #[test]
    fn jit_workgroup_lds_barrier_in_loop_and_subgroups_across_waves() {
        let spv = compile_glsl(
            "comp",
            r#"#version 460
            #extension GL_KHR_shader_subgroup_basic : require
            #extension GL_KHR_shader_subgroup_vote : require
            #extension GL_KHR_shader_subgroup_arithmetic : require
            #extension GL_KHR_shader_subgroup_ballot : require
            #extension GL_KHR_shader_subgroup_shuffle : require
            #extension GL_KHR_shader_subgroup_shuffle_relative : require
            #extension GL_KHR_shader_subgroup_clustered : require
            #extension GL_KHR_shader_subgroup_quad : require
            layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

            struct SharedPair { uint a; uint b; };
            shared uint s_red[64];
            shared uint s_atomic_sum;
            shared SharedPair s_pair;

            layout(std430, set = 0, binding = 0) buffer OutBuf {
                uint red_result;
                uint atomic_sum;
                uint pair_a;
                uint pair_b;
                uint sg_size;
                uint sg_num;
                uint sg_add0;
                uint sg_incl3;
                uint sg_excl3;
                uint sg_ballot_even;
                uint sg_cluster2;
                uint sg_quad_h;
                uint sg_shuffle_xor;
                uint sg_bcast_first_odd;
            } dst;

            void main() {
                uint lid = gl_LocalInvocationID.x;
                if (lid == 0u) {
                    s_atomic_sum = 0u;
                    s_pair.a = 11u;
                    s_pair.b = 22u;
                }
                s_red[lid] = lid + 1u;
                barrier();

                atomicAdd(s_atomic_sum, lid + 1u);

                // Parallel tree reduction with barrier() INSIDE a for loop!
                for (uint stride = 32u; stride > 0u; stride >>= 1u) {
                    if (lid < stride) {
                        s_red[lid] += s_red[lid + stride];
                    }
                    barrier();
                }

                // Subgroup checks on subgroup 0 (lanes 0..3)
                uint sg_sum = subgroupAdd(lid + 10u);        // 10+11+12+13 = 46
                uint sg_inc = subgroupInclusiveAdd(lid + 1u); // lane 3: 1+2+3+4 = 10
                uint sg_exc = subgroupExclusiveAdd(lid + 1u); // lane 3: 1+2+3 = 6
                uint sg_c2  = subgroupClusteredAdd(lid + 1u, 2u); // lane 2..3: 3+4 = 7
                uint sg_qh  = subgroupQuadSwapHorizontal(lid); // lane 0 -> 1
                uint sg_sx  = subgroupShuffleXor(lid + 100u, 3u); // lane 1 -> lane 2 = 102

                uvec4 bal = uvec4(0u);
                if ((lid & 1u) == 0u) {
                    bal = subgroupBallot(true); // active even lanes 0 and 2 -> mask 0b0101 = 5
                }
                uint odd_first = 0u;
                if ((lid & 1u) == 1u) {
                    odd_first = subgroupBroadcastFirst(lid + 50u); // active odd lanes 1,3 -> first is lane 1 = 51
                }

                if (lid == 0u) {
                    dst.red_result = s_red[0];
                    dst.atomic_sum = s_atomic_sum;
                    dst.pair_a = s_pair.a;
                    dst.pair_b = s_pair.b;
                    dst.sg_size = gl_SubgroupSize;
                    dst.sg_num = gl_NumSubgroups;
                    dst.sg_add0 = sg_sum;
                    dst.sg_ballot_even = bal.x;
                    dst.sg_quad_h = sg_qh;
                }
                if (lid == 1u) {
                    dst.sg_shuffle_xor = sg_sx;
                    dst.sg_bcast_first_odd = odd_first;
                }
                if (lid == 3u) {
                    dst.sg_incl3 = sg_inc;
                    dst.sg_excl3 = sg_exc;
                    dst.sg_cluster2 = sg_c2;
                }
            }
            "#,
        );
        let cs = compile_compute_shader(&spv, "main").expect("workgroup/subgroup CS JIT failed");
        assert!(cs.has_control_barrier);
        assert!(cs.workgroup_mem_bytes >= 64 * 4 + 12);
        assert!(cs.spill_frame_bytes > 0);

        for &wave_width in &[4u32, 16, 64] {
            let mut out = vec![0u32; 16];
            let mut lds = vec![0u8; 65536];
            let mut spill = vec![0u8; 16 * cs.spill_frame_bytes];
            let mut desc = Box::new(DescriptorTable::default());
            desc.buffers[0][0] = DescriptorBufferBinding {
                ptr: out.as_mut_ptr() as *mut u8,
                size: (out.len() * 4) as u64,
            };

            let mut phase = 0u32;
            loop {
                let mut next_phase = 0u32;
                let mut base = 0u32;
                while base < 64 {
                    let lanes = (64 - base).min(wave_width);
                    let exec_mask = if lanes == 64 {
                        u64::MAX
                    } else {
                        (1u64 << lanes) - 1
                    };
                    let strip_base = (base / 4) as usize;
                    let mut ctx = ComputeWaveContext {
                        wave_width,
                        local_linear_base: base,
                        exec_mask,
                        workgroup_id: [0, 0, 0],
                        _pad0: 0,
                        num_workgroups: [1, 1, 1],
                        _pad1: 0,
                        local_size: [64, 1, 1],
                        _pad2: 0,
                        descriptors: &*desc,
                        push_constants: core::ptr::null(),
                        push_constants_size: 0,
                        resume_phase: phase,
                        workgroup_mem: lds.as_mut_ptr(),
                        workgroup_mem_size: lds.len() as u32,
                        spill_stride: cs.spill_frame_bytes as u32,
                        spill_ptr: unsafe {
                            spill.as_mut_ptr().add(strip_base * cs.spill_frame_bytes)
                        },
                        sg_scratch_write: core::ptr::null_mut(),
            sg_scratch_read: core::ptr::null(),
                    };
                    let yielded = unsafe { (cs.entry_fn)(&mut ctx) };
                    if yielded != 0 {
                        next_phase = yielded;
                    }
                    base += wave_width;
                }
                if next_phase == 0 {
                    break;
                }
                phase = next_phase;
            }

            assert_eq!(out[0], 2080, "W={wave_width} tree reduction sum 1..64");
            assert_eq!(out[1], 2080, "W={wave_width} workgroup atomicAdd");
            assert_eq!(out[2], 11, "W={wave_width} shared struct a");
            assert_eq!(out[3], 22, "W={wave_width} shared struct b");
            assert_eq!(out[4], 4, "W={wave_width} gl_SubgroupSize");
            assert_eq!(out[5], 16, "W={wave_width} gl_NumSubgroups");
            assert_eq!(out[6], 46, "W={wave_width} subgroupAdd");
            assert_eq!(out[7], 10, "W={wave_width} subgroupInclusiveAdd");
            assert_eq!(out[8], 6, "W={wave_width} subgroupExclusiveAdd");
            assert_eq!(out[9], 5, "W={wave_width} divergent subgroupBallot");
            assert_eq!(out[10], 7, "W={wave_width} subgroupClusteredAdd");
            assert_eq!(out[11], 1, "W={wave_width} subgroupQuadSwapHorizontal");
            assert_eq!(out[12], 102, "W={wave_width} subgroupShuffleXor");
            assert_eq!(out[13], 51, "W={wave_width} divergent subgroupBroadcastFirst");
        }
    }

    #[test]
    fn jit_spec_constants_helper_inlining_switch_and_bitfield_math() {
        let spv = compile_glsl(
            "comp",
            r#"#version 460
            layout(constant_id = 0) const uint K_MUL = 2u;
            layout(local_size_x_id = 1) in;
            const uint K_ADD = K_MUL * 5u + 3u;
            layout(std430, set = 0, binding = 0) writeonly buffer Out {
                uint u[16];
                float f[8];
            } dst;

            uint calc(uint x, inout uint sum) {
                if ((x & 1u) == 0u) {
                    sum += 10u;
                    return x * K_MUL;
                }
                sum += 1u;
                return x + K_ADD;
            }

            void main() {
                uint id = gl_LocalInvocationID.x;
                uint s = 0u;
                uint r = calc(id, s);
                uint sw = 0u;
                switch (id & 3u) {
                    case 0u: sw = 11u; break;
                    case 1u: sw += 5u;
                    case 2u: sw += 7u; break;
                    default: sw = 99u; break;
                }
                if (id < 4u) {
                    dst.u[id] = r;
                    dst.u[4u + id] = s;
                    dst.u[8u + id] = sw;
                }
                if (id == 0u) {
                    dst.u[12] = gl_WorkGroupSize.x;
                    dst.u[13] = bitfieldInsert(0xFF00u, 0xAu, 4, 4);
                    dst.u[14] = uint(findMSB(0x80u));
                    dst.u[15] = packHalf2x16(vec2(1.5, -2.0));
                    vec2 uh = unpackHalf2x16(dst.u[15]);
                    dst.f[0] = uh.x;
                    dst.f[1] = uh.y;
                    mat2 m = mat2(3.0, 1.0, 2.0, 4.0);
                    dst.f[2] = determinant(m);
                    mat2 mi = m * inverse(m);
                    dst.f[3] = mi[0][0] + mi[1][1];
                }
            }
            "#,
        );
        let mut spec = HashMap::new();
        spec.insert(0u32, 4u64); // K_MUL = 4 => K_ADD = 23
        spec.insert(1u32, 8u64); // local_size_x = 8
        let cs = compile_compute_shader_with_spec(&spv, "main", &spec)
            .expect("M3f JIT compile failed");
        assert_eq!(cs.local_size, [8, 1, 1]);

        let mut raw = vec![0u32; 24];
        let mut desc = Box::new(DescriptorTable::default());
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: raw.as_mut_ptr() as *mut u8,
            size: (raw.len() * 4) as u64,
        };
        let mut ctx = ComputeWaveContext {
            wave_width: 16,
            local_linear_base: 0,
            exec_mask: 0xFF,
            workgroup_id: [0, 0, 0],
            _pad0: 0,
            num_workgroups: [1, 1, 1],
            _pad1: 0,
            local_size: cs.local_size,
            _pad2: 0,
            descriptors: &*desc,
            push_constants: core::ptr::null(),
            push_constants_size: 0,
            resume_phase: 0,
            workgroup_mem: core::ptr::null_mut(),
            workgroup_mem_size: 0,
            spill_stride: 0,
            spill_ptr: core::ptr::null_mut(),
            sg_scratch_write: core::ptr::null_mut(),
            sg_scratch_read: core::ptr::null(),
        };
        unsafe { (cs.entry_fn)(&mut ctx) };

        assert_eq!(raw[0], 0);   // lane 0: 0 * 4
        assert_eq!(raw[1], 24);  // lane 1: 1 + 23
        assert_eq!(raw[2], 8);   // lane 2: 2 * 4
        assert_eq!(raw[3], 26);  // lane 3: 3 + 23
        assert_eq!(&raw[4..8], &[10, 1, 10, 1]);
        assert_eq!(&raw[8..12], &[11, 12, 7, 99]); // fallthrough 1->2 = 5+7 = 12!
        assert_eq!(raw[12], 8);
        assert_eq!(raw[13], 0xFFA0);
        assert_eq!(raw[14], 7);
        let f0 = f32::from_bits(raw[16]);
        let f1 = f32::from_bits(raw[17]);
        let f2 = f32::from_bits(raw[18]);
        let f3 = f32::from_bits(raw[19]);
        assert!((f0 - 1.5).abs() < 1e-4);
        assert!((f1 - (-2.0)).abs() < 1e-4);
        assert!((f2 - 10.0).abs() < 1e-4);
        assert!((f3 - 2.0).abs() < 1e-4);
    }

    #[test]
    fn jit_simd_transcendentals_and_mixed_struct_local_dynamic_index() {
        let spv = compile_glsl(
            "comp",
            r#"#version 450
            layout(local_size_x = 8) in;
            layout(std430, set = 0, binding = 0) writeonly buffer Out {
                float vals[64];
            } dst;

            struct Mixed {
                float f;
                int tag;
            };

            void main() {
                uint id = gl_LocalInvocationID.x;
                float x = (float(id) - 3.5) * 1.1;
                float p = 0.25 + float(id) * 0.45;
                dst.vals[id * 8u + 0u] = sin(x);
                dst.vals[id * 8u + 1u] = cos(x);
                dst.vals[id * 8u + 2u] = exp2(x);
                dst.vals[id * 8u + 3u] = log2(p);
                dst.vals[id * 8u + 4u] = pow(p, 16.0);
                dst.vals[id * 8u + 5u] = pow(p, 2.35);

                // Regression for Shadertoy ffByzK: dynamically indexed local array of mixed-type structs.
                Mixed arr[4];
                for (int i = 0; i < 4; ++i) {
                    arr[i].f = float(i) * 1.5 + 0.25;
                    arr[i].tag = i * 10 + 3;
                }
                int idx = int(id & 3u);
                dst.vals[id * 8u + 6u] = arr[idx].f;
                dst.vals[id * 8u + 7u] = float(arr[idx].tag);
            }
            "#,
        );
        let cs = compile_compute_shader(&spv, "main").expect("compile transcendentals/struct test");
        let mut raw = vec![0.0f32; 64];
        let mut desc = Box::new(DescriptorTable::default());
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: raw.as_mut_ptr() as *mut u8,
            size: (raw.len() * 4) as u64,
        };
        let mut ctx = ComputeWaveContext {
            wave_width: 16,
            local_linear_base: 0,
            exec_mask: 0xFF,
            workgroup_id: [0, 0, 0],
            _pad0: 0,
            num_workgroups: [1, 1, 1],
            _pad1: 0,
            local_size: cs.local_size,
            _pad2: 0,
            descriptors: &*desc,
            push_constants: core::ptr::null(),
            push_constants_size: 0,
            resume_phase: 0,
            workgroup_mem: core::ptr::null_mut(),
            workgroup_mem_size: 0,
            spill_stride: 0,
            spill_ptr: core::ptr::null_mut(),
            sg_scratch_write: core::ptr::null_mut(),
            sg_scratch_read: core::ptr::null(),
        };
        unsafe { (cs.entry_fn)(&mut ctx) };

        for id in 0..8usize {
            let x = (id as f32 - 3.5) * 1.1;
            let p = 0.25 + (id as f32) * 0.45;
            let base = id * 8;
            assert!((raw[base + 0] - x.sin()).abs() < 1e-5, "sin mismatch lane {id}");
            assert!((raw[base + 1] - x.cos()).abs() < 1e-5, "cos mismatch lane {id}");
            let e_ref = x.exp2();
            assert!((raw[base + 2] - e_ref).abs() <= e_ref.abs() * 1e-5 + 1e-6, "exp2 mismatch lane {id}");
            assert!((raw[base + 3] - p.log2()).abs() < 1e-5, "log2 mismatch lane {id}");
            let p16_ref = p.powf(16.0);
            assert!((raw[base + 4] - p16_ref).abs() <= p16_ref.abs() * 1e-4 + 1e-5, "pow16 mismatch lane {id}");
            let py_ref = p.powf(2.35);
            assert!((raw[base + 5] - py_ref).abs() <= py_ref.abs() * 1e-4 + 1e-5, "pow mismatch lane {id}");
            let idx = (id & 3) as f32;
            assert!((raw[base + 6] - (idx * 1.5 + 0.25)).abs() < 1e-5, "struct f mismatch lane {id}");
            assert!((raw[base + 7] - (idx * 10.0 + 3.0)).abs() < 1e-5, "struct tag mismatch lane {id}");
        }
    }

    #[test]
    fn jit_unrolls_nested_5x5_loop_and_folds_alu_loop() {
        let conv_spv = compile_glsl(
            "frag",
            r#"
            #version 450
            layout(set = 0, binding = 0) uniform sampler2D uTex;
            layout(location = 0) in vec2 vUv;
            layout(location = 1) in vec4 vCol;
            layout(location = 0) out vec4 outColor;
            void main() {
                const vec2 d = vec2(1.0 / 512.0, 1.0 / 512.0);
                vec3 acc = vec3(0.0);
                for (int j = -2; j <= 2; ++j) {
                    for (int i = -2; i <= 2; ++i) {
                        acc += texture(uTex, vUv + vec2(float(i), float(j)) * d).rgb;
                    }
                }
                vec3 avg = acc * (1.0 / 25.0);
                outColor = vec4(clamp(avg * vCol.rgb, 0.0, 1.0), 1.0);
            }
            "#,
        );
        let mut spv = SpirvModule::from_words(&conv_spv).unwrap();
        let fid = spv.entry_points[0].func_id;
        unroll_small_const_loops(&mut spv, fid);
        let func = &spv.functions[&fid];
        assert_eq!(func.blocks.len(), 1, "expected 1 block after 5x5 unroll, got {:#?}", func.blocks);
        let plan = plan_wave_tex_batches(&spv, func);
        assert_eq!(plan.samples.len(), 25, "expected 25 wave-batched texture samples");

        let alu_spv = compile_glsl(
            "frag",
            r#"
            #version 450
            layout(location = 0) in vec2 vUv;
            layout(location = 0) out vec4 outColor;
            void main() {
                float acc = 0.0;
                for (int i = 0; i < 4; ++i) {
                    acc += pow(max(vUv.x, 0.0001), 16.0 + 4.0 * float(i));
                }
                outColor = vec4(acc);
            }
            "#,
        );
        let mut aspv = SpirvModule::from_words(&alu_spv).unwrap();
        let afid = aspv.entry_points[0].func_id;
        unroll_small_const_loops(&mut aspv, afid);
        let afunc = &aspv.functions[&afid];
        assert_eq!(afunc.blocks.len(), 1, "expected 1 block after alu unroll");
        let pow_exps: Vec<Option<f32>> = afunc.blocks[0]
            .instructions
            .iter()
            .filter(|inst| inst.op == Op::ExtInst && inst.operands.get(3) == Some(&(GlslStd450Op::Pow as u32)))
            .map(|inst| spirv_const_f32(&aspv, inst.operands[5]))
            .collect();
        assert_eq!(pow_exps, vec![Some(16.0), Some(20.0), Some(24.0), Some(28.0)]);
    }

    #[test]
    fn jit_dependent_multilevel_wave_texture_sample() {
        // Regression test for WebGL Aquarium normalMap -> reflect -> textureCube dependent
        // multi-level wave-texture prepass compilation & execution.
        let spv_words = compile_glsl(
            "frag",
            r#"
            #version 450
            layout(set = 0, binding = 0) uniform sampler2D uNormalMap;
            layout(set = 0, binding = 1) uniform samplerCube uSkybox;
            layout(location = 0) in vec2 vUv;
            layout(location = 1) in vec3 vView;
            layout(location = 0) out vec4 outColor;
            void main() {
                vec3 n = normalize(texture(uNormalMap, vUv).xyz * 2.0 - 1.0);
                vec3 r = reflect(-normalize(vView), n);
                vec4 env = texture(uSkybox, r);
                outColor = vec4(env.rgb, 1.0);
            }
            "#,
        );
        let spv = SpirvModule::from_words(&spv_words).unwrap();
        let fid = spv.entry_points[0].func_id;
        let plan = plan_wave_tex_batches(&spv, &spv.functions[&fid]);
        assert_eq!(plan.samples.len(), 2, "expected 2 wave-batched samples");
        assert_eq!(plan.levels_samples.len(), 2, "expected 2 dependent sample levels");
        let fs = compile_fragment_shader(&spv_words, "main").expect("dependent FS must compile");
        assert!(fs.fast_affine_nodepth_fn.is_some());
    }

    #[test]
    fn jit_inlines_helper_and_folds_spec_const_dead_discard() {
        // Mirrors vkQuake's world.frag pattern: helper function calling multiple texture() taps
        // guarded by specialization constants including short-circuited `use_alpha_test && a < 0.666`.
        let spv_words = compile_glsl(
            "frag",
            r#"
            #version 450
            layout(set = 0, binding = 0) uniform sampler2D uDiffuse;
            layout(set = 1, binding = 0) uniform sampler2D uLightmap;
            layout(set = 2, binding = 0) uniform sampler2D uFullbright;
            layout(location = 0) in vec4 vUv;
            layout(location = 0) out vec4 outColor;
            layout(constant_id = 0) const bool use_fullbright = false;
            layout(constant_id = 1) const bool use_alpha_test = false;
            layout(constant_id = 2) const bool scaled_lm = false;

            vec4 WorldColor() {
                vec4 diff = texture(uDiffuse, vUv.xy);
                if (use_alpha_test && diff.a < 0.666)
                    discard;
                float mult = scaled_lm ? 8.0 : 2.0;
                vec3 light = texture(uLightmap, vUv.zw).rgb * mult;
                vec4 col = vec4(diff.rgb * light, diff.a);
                if (use_fullbright) {
                    col.rgb += texture(uFullbright, vUv.xy).rgb;
                }
                return col;
            }
            void main() {
                outColor = WorldColor();
            }
            "#,
        );

        // Default spec constants (all false): dead discard & fullbright fold away, helper inlines
        // into 1 block, both diffuse & lightmap are wave-batched, Early-Z & fast variant enabled!
        let mut spv = SpirvModule::from_words(&spv_words).unwrap();
        let fid = spv.entry_points[0].func_id;
        let mut fids: Vec<u32> = spv.functions.keys().copied().collect();
        fids.sort_unstable();
        for f in fids {
            simplify_const_cfg(&mut spv, f);
        }
        inline_single_exit_helpers(&mut spv, fid);
        simplify_const_cfg(&mut spv, fid);
        assert_eq!(spv.functions[&fid].blocks.len(), 1, "expected single block after spec-const fold + inline");
        let plan = plan_wave_tex_batches(&spv, &spv.functions[&fid]);
        assert_eq!(plan.samples.len(), 2, "expected diffuse + lightmap wave-batched");

        let fs_opaque = compile_fragment_shader(&spv_words, "main").unwrap();
        assert!(!fs_opaque.uses_discard, "dead spec-const discard must be pruned");
        assert!(!fs_opaque.has_mem_writes);
        assert!(fs_opaque.fast_affine_nodepth_fn.is_some());
        assert_eq!(fs_opaque.sample_sites.len(), 2);

        // Spec override: use_fullbright=true -> all 3 textures wave-batched, still opaque!
        let mut spec_fb = HashMap::new();
        spec_fb.insert(0u32, 1u64);
        let fs_fb = compile_fragment_shader_with_spec(&spv_words, "main", &spec_fb).unwrap();
        assert!(!fs_fb.uses_discard);
        assert!(fs_fb.fast_affine_nodepth_fn.is_some());
        assert_eq!(fs_fb.sample_sites.len(), 3);

        // Spec override: use_alpha_test=true -> discard MUST remain active!
        let mut spec_at = HashMap::new();
        spec_at.insert(1u32, 1u64);
        let fs_at = compile_fragment_shader_with_spec(&spv_words, "main", &spec_at).unwrap();
        assert!(fs_at.uses_discard, "live spec-const discard must be preserved");
        assert!(fs_at.fast_affine_nodepth_fn.is_none());
    }

    #[test]
    fn jit_geometry_point_to_quad_invocations_and_adjacency() {
        // 1. Instanced GS (points -> triangle_strip, invocations = 2, EmitVertex/EndPrimitive,
        //    gl_PrimitiveIDIn, gl_InvocationID, gl_PrimitiveID, gl_Layer).
        let gs_spv = compile_glsl(
            "geom",
            r#"
            #version 450
            layout(points, invocations = 2) in;
            layout(triangle_strip, max_vertices = 4) out;
            layout(location = 0) in vec4 vInColor[];
            layout(location = 0) out vec4 vOutColor;
            void main() {
                vec4 c = gl_in[0].gl_Position;
                float s = (gl_InvocationID == 0) ? 0.25 : 0.5;
                int pid = gl_PrimitiveIDIn * 10 + gl_InvocationID;
                vec2 offs[4] = vec2[4](vec2(-s, -s), vec2(s, -s), vec2(-s, s), vec2(s, s));
                for (int i = 0; i < 4; ++i) {
                    gl_Position = vec4(c.xy + offs[i], c.z, 1.0);
                    gl_Layer = gl_InvocationID;
                    gl_PrimitiveID = pid;
                    vOutColor = vInColor[0] + vec4(float(gl_InvocationID), 0.0, 0.0, 0.0);
                    EmitVertex();
                }
                EndPrimitive();
            }
            "#,
        );
        let gs = compile_geometry_shader(&gs_spv, "main").expect("GS must compile");
        assert_eq!(gs.input_topology, GeomInputTopology::Points);
        assert_eq!(gs.output_topology, GeomOutputTopology::TriangleStrip);
        assert_eq!(gs.max_vertices, 4);
        assert_eq!(gs.invocations, 2);
        assert!(gs.writes_layer);
        assert!(gs.writes_prim_id);

        let mut in_v = GsInVertex::default();
        in_v.pos = [0.25, -0.5, 0.2, 1.0];
        in_v.attrs[0] = 0.2;
        in_v.attrs[1] = 0.4;
        in_v.attrs[2] = 0.6;
        in_v.attrs[3] = 1.0;

        let mut out_buf = vec![crate::runtime::GsOutVertex::default(); 16];
        for inv in 0..2u32 {
            let mut ctx = GeometryWaveContext::default();
            ctx.in_verts = &in_v;
            ctx.in_vert_count = 1;
            ctx.in_prim_id = 3;
            ctx.invocation_id = inv;
            ctx.max_vertices = gs.max_vertices;
            ctx.out_varying_count = 4;
            ctx.out_buf = out_buf.as_mut_ptr();
            ctx.out_cap = out_buf.len() as u32;
            unsafe { (gs.entry_fn)(&mut ctx) };
            assert_eq!(ctx.emitted_verts, 4);
            assert_eq!(ctx.out_len, 5, "4 vertices + 1 EndPrimitive marker");
            assert_eq!(out_buf[4].is_end_prim, 1);
            let s = if inv == 0 { 0.25 } else { 0.5 };
            assert!((out_buf[0].pos[0] - (0.25 - s)).abs() < 1e-5);
            assert!((out_buf[3].pos[1] - (-0.5 + s)).abs() < 1e-5);
            assert_eq!(out_buf[0].layer, inv);
            assert_eq!(out_buf[0].prim_id, 30 + inv);
            assert!((out_buf[0].attrs[0] - (0.2 + inv as f32)).abs() < 1e-5);
        }

        // 2. Triangles with adjacency (`gl_in[0..6]` dynamic indexing).
        let adj_spv = compile_glsl(
            "geom",
            r#"
            #version 450
            layout(triangles_adjacency) in;
            layout(points, max_vertices = 6) out;
            void main() {
                for (int i = 0; i < 6; ++i) {
                    gl_Position = gl_in[i].gl_Position;
                    EmitVertex();
                }
                EndPrimitive();
            }
            "#,
        );
        let adj_gs = compile_geometry_shader(&adj_spv, "main").expect("adj GS must compile");
        assert_eq!(adj_gs.input_topology, GeomInputTopology::TrianglesAdjacency);
        assert_eq!(adj_gs.output_topology, GeomOutputTopology::Points);
        let mut adj_in = [GsInVertex::default(); 6];
        for i in 0..6 {
            adj_in[i].pos = [i as f32, -(i as f32), 0.0, 1.0];
        }
        let mut ctx = GeometryWaveContext::default();
        ctx.in_verts = adj_in.as_ptr();
        ctx.in_vert_count = 6;
        ctx.max_vertices = adj_gs.max_vertices;
        ctx.out_buf = out_buf.as_mut_ptr();
        ctx.out_cap = out_buf.len() as u32;
        unsafe { (adj_gs.entry_fn)(&mut ctx) };
        assert_eq!(ctx.emitted_verts, 6);
        for i in 0..6 {
            assert_eq!(out_buf[i].pos[0], i as f32);
            assert_eq!(out_buf[i].pos[1], -(i as f32));
        }
    }

    #[test]
    fn jit_vector_extract_and_insert_dynamic() {
        let comp_spv = compile_glsl(
            "comp",
            r#"
            #version 450
            layout(local_size_x = 4) in;
            layout(set = 0, binding = 0) buffer OutBuf { float out_vals[8]; };
            void main() {
                uint i = gl_GlobalInvocationID.x;
                vec4 v = vec4(10.0, 20.0, 30.0, 40.0);
                out_vals[i] = v[i];
                v[i] = 99.0 + float(i);
                out_vals[4u + i] = v[i];
            }
            "#,
        );
        let cs = compile_compute_shader(&comp_spv, "main").expect("dyn vec CS must compile");
        let mut out_vals = [0.0f32; 8];
        let mut desc = DescriptorTable::default();
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: out_vals.as_mut_ptr() as *mut u8,
            size: (out_vals.len() * 4) as u64,
        };
        let mut ctx = ComputeWaveContext {
            wave_width: 4,
            local_linear_base: 0,
            exec_mask: 0xF,
            workgroup_id: [0, 0, 0],
            _pad0: 0,
            num_workgroups: [1, 1, 1],
            _pad1: 0,
            local_size: [4, 1, 1],
            _pad2: 0,
            descriptors: &desc,
            push_constants: core::ptr::null(),
            push_constants_size: 0,
            resume_phase: 0,
            workgroup_mem: core::ptr::null_mut(),
            workgroup_mem_size: 0,
            spill_stride: 0,
            spill_ptr: core::ptr::null_mut(),
            sg_scratch_write: core::ptr::null_mut(),
            sg_scratch_read: core::ptr::null(),
        };
        unsafe { (cs.entry_fn)(&mut ctx) };
        assert_eq!(out_vals, [10.0, 20.0, 30.0, 40.0, 99.0, 100.0, 101.0, 102.0]);
    }

    #[test]
    fn jit_simd_f16_pack_unpack_exact_and_early_return_short_circuit() {
        // 1. Exhaustive bit-exact test of inline SIMD f16<->f32 across all 65,536 u16 values
        //    plus tricky RTE rounding boundaries (subnormals, ties-to-even, 65504, 65520, -0.0, NaN).
        let spv_f16 = compile_glsl(
            "comp",
            r#"
            #version 450
            layout(local_size_x = 64) in;
            layout(set = 0, binding = 0) buffer InU32 { uint in_u32[]; };
            layout(set = 0, binding = 1) buffer OutF32 { float out_f32[]; };
            layout(set = 0, binding = 2) buffer InF32 { float in_f32[]; };
            layout(set = 0, binding = 3) buffer OutPack { uint out_pack[]; };
            void main() {
                uint i = gl_GlobalInvocationID.x;
                vec2 u = unpackHalf2x16(in_u32[i]);
                out_f32[i * 2u] = u.x;
                out_f32[i * 2u + 1u] = u.y;
                out_pack[i] = packHalf2x16(vec2(in_f32[i * 2u], in_f32[i * 2u + 1u]));
            }
            "#,
        );
        let cs_f16 = compile_compute_shader(&spv_f16, "main").expect("f16 CS must compile");

        let n_pairs = 32768usize; // covers all 65,536 u16 values!
        let mut in_u32 = vec![0u32; n_pairs];
        let mut out_f32 = vec![0.0f32; n_pairs * 2];
        let mut in_f32 = vec![0.0f32; n_pairs * 2];
        let mut out_pack = vec![0u32; n_pairs];
        for i in 0..n_pairs {
            let lo = (i * 2) as u16;
            let hi = (i * 2 + 1) as u16;
            in_u32[i] = (lo as u32) | ((hi as u32) << 16);
            in_f32[i * 2] = crate::f16_to_f32_bits(lo);
            in_f32[i * 2 + 1] = crate::f16_to_f32_bits(hi);
        }
        // Overwrite first 16 f32 entries with tricky RTE edge cases!
        let edge_f32: [f32; 16] = [
            0.0,
            -0.0,
            f32::from_bits(0x3380_0000), // 2^-24 (min subnormal -> 0x0001)
            f32::from_bits(0x3300_0000), // 2^-25 (tie -> even 0x0000)
            f32::from_bits(0x33C0_0000), // 3*2^-25 (tie -> even 0x0002)
            f32::from_bits(0x387F_E000), // max subnormal (0x03FF)
            f32::from_bits(0x387F_F000), // halfway 0x03FF..0x0400 -> 0x0400
            f32::from_bits(0x3880_0000), // min normal (0x0400)
            65504.0,                     // max finite f16 (0x7BFF)
            65519.996,                   // < 65520 -> 0x7BFF
            65520.0,                     // halfway -> +Inf (0x7C00)
            -65520.0,                    // halfway -> -Inf (0xFC00)
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7FC0_2000), // qNaN with payload
            1.0004883,                   // 1 + 2^-11 (tie -> even 0x3C00)
        ];
        for (k, &v) in edge_f32.iter().enumerate() {
            in_f32[k] = v;
        }
        let mut desc = DescriptorTable::default();
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: in_u32.as_mut_ptr() as *mut u8,
            size: (in_u32.len() * 4) as u64,
        };
        desc.buffers[0][1] = DescriptorBufferBinding {
            ptr: out_f32.as_mut_ptr() as *mut u8,
            size: (out_f32.len() * 4) as u64,
        };
        desc.buffers[0][2] = DescriptorBufferBinding {
            ptr: in_f32.as_mut_ptr() as *mut u8,
            size: (in_f32.len() * 4) as u64,
        };
        desc.buffers[0][3] = DescriptorBufferBinding {
            ptr: out_pack.as_mut_ptr() as *mut u8,
            size: (out_pack.len() * 4) as u64,
        };
        for wg in 0..(n_pairs as u32 / 64) {
            let mut ctx = ComputeWaveContext {
                wave_width: 64,
                local_linear_base: 0,
                exec_mask: u64::MAX,
                workgroup_id: [wg, 0, 0],
                _pad0: 0,
                num_workgroups: [n_pairs as u32 / 64, 1, 1],
                _pad1: 0,
                local_size: [64, 1, 1],
                _pad2: 0,
                descriptors: &desc,
                push_constants: core::ptr::null(),
                push_constants_size: 0,
                resume_phase: 0,
                workgroup_mem: core::ptr::null_mut(),
                workgroup_mem_size: 0,
                spill_stride: 0,
                spill_ptr: core::ptr::null_mut(),
            sg_scratch_write: core::ptr::null_mut(),
            sg_scratch_read: core::ptr::null(),
            };
            unsafe { (cs_f16.entry_fn)(&mut ctx) };
        }
        for h in 0..=65535u32 {
            let expected = crate::f16_to_f32_bits(h as u16);
            let got = out_f32[h as usize];
            if expected.is_nan() {
                assert!(got.is_nan(), "f16->f32 NaN mismatch for 0x{h:04x}");
            } else {
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "f16->f32 bit mismatch for 0x{h:04x}"
                );
            }
        }
        for i in 0..n_pairs {
            let exp_lo = crate::f32_to_f16_bits(in_f32[i * 2]);
            let exp_hi = crate::f32_to_f16_bits(in_f32[i * 2 + 1]);
            let got_lo = (out_pack[i] & 0xFFFF) as u16;
            let got_hi = (out_pack[i] >> 16) as u16;
            assert_eq!(
                got_lo, exp_lo,
                "f32->f16 lo mismatch at pair {i} (v={:08x})",
                in_f32[i * 2].to_bits()
            );
            assert_eq!(
                got_hi, exp_hi,
                "f32->f16 hi mismatch at pair {i} (v={:08x})",
                in_f32[i * 2 + 1].to_bits()
            );
        }

        // 2. Verify uniform AND divergent early returns (both in main() and helper function).
        let spv_ret = compile_glsl(
            "comp",
            r#"
            #version 450
            layout(local_size_x = 8) in;
            layout(set = 0, binding = 0) buffer Data { uint vals[8]; uint post_count; };
            bool check_skip(uint x) {
                if (x < 4u) return true;
                if (x == 5u) return true;
                return false;
            }
            void main() {
                uint i = gl_GlobalInvocationID.x;
                if (check_skip(i)) {
                    vals[i] = 100u + i;
                    return;
                }
                atomicAdd(post_count, 1u);
                vals[i] = 200u + i;
            }
            "#,
        );
        let cs_ret = compile_compute_shader(&spv_ret, "main").expect("early-ret CS must compile");
        let mut data = [0u32; 9];
        let mut desc2 = DescriptorTable::default();
        desc2.buffers[0][0] = DescriptorBufferBinding {
            ptr: data.as_mut_ptr() as *mut u8,
            size: (data.len() * 4) as u64,
        };
        let mut ctx2 = ComputeWaveContext {
            wave_width: 8,
            local_linear_base: 0,
            exec_mask: 0xFF,
            workgroup_id: [0, 0, 0],
            _pad0: 0,
            num_workgroups: [1, 1, 1],
            _pad1: 0,
            local_size: [8, 1, 1],
            _pad2: 0,
            descriptors: &desc2,
            push_constants: core::ptr::null(),
            push_constants_size: 0,
            resume_phase: 0,
            workgroup_mem: core::ptr::null_mut(),
            workgroup_mem_size: 0,
            spill_stride: 0,
            spill_ptr: core::ptr::null_mut(),
            sg_scratch_write: core::ptr::null_mut(),
            sg_scratch_read: core::ptr::null(),
        };
        unsafe { (cs_ret.entry_fn)(&mut ctx2) };
        assert_eq!(
            &data[..8],
            &[100, 101, 102, 103, 204, 105, 206, 207],
            "uniform strip 0..4 and divergent strip 4..8 early return mismatch"
        );
        assert_eq!(data[8], 3, "post_count must count only surviving lanes 4, 6, 7");

        // 3. Verify fused 16-op `emit_f32x4_quantize_f16_rte` (`Op::FConvert f32 -> f16 -> f32`)
        // is bit-exact against `f16_to_f32_bits(f32_to_f16_bits(x))` across subnormals, ties,
        // overflow-to-Inf, -0.0, Inf, and NaN.
        let spv_q16 = compile_glsl(
            "comp",
            r#"
            #version 450
            #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
            layout(local_size_x = 64) in;
            layout(set = 0, binding = 0) readonly buffer InF32 { uint in_bits[]; };
            layout(set = 0, binding = 1) writeonly buffer OutF32 { uint out_bits[]; };
            void main() {
                uint i = gl_GlobalInvocationID.x;
                float x = uintBitsToFloat(in_bits[i]);
                float16_t h = float16_t(x);
                out_bits[i] = floatBitsToUint(float(h));
            }
            "#,
        );
        let cs_q16 = compile_compute_shader(&spv_q16, "main").expect("fconvert q16 CS must compile");
        let n_q = 64 * 16;
        let mut q_in = vec![0u32; n_q];
        let mut q_out = vec![0u32; n_q];
        let special_bits: &[u32] = &[
            0x0000_0000, 0x8000_0000, // +0, -0
            0x3300_0000, 0x3380_0000, 0x3380_0001, // subnormal underflow / tie / round-up
            0x387F_EFFF, 0x387F_F000, 0x387F_F001, // subnormal -> smallest normal boundary
            0x3880_0000, 0x3880_1000, 0x3880_3000, // smallest normal & ties
            0x3C00_0000, 0x3F80_0000, 0xBF80_0000, // normals
            0x477F_EFFF, 0x477F_F000, 0x477F_F001, // max finite f16 -> Inf boundary (65520.0!)
            0x4780_0000, 0xC77F_F000, 0x7F80_0000, 0xFF80_0000, // Inf
            0x7FC0_0000, 0x7F80_0001, 0xFFFF_FFFF, // NaNs
        ];
        for (idx, &b) in special_bits.iter().enumerate() {
            q_in[idx] = b;
        }
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        for idx in special_bits.len()..n_q {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            q_in[idx] = (rng >> 32) as u32;
        }
        let mut desc3 = DescriptorTable::default();
        desc3.buffers[0][0] = DescriptorBufferBinding {
            ptr: q_in.as_ptr() as *mut u8,
            size: (q_in.len() * 4) as u64,
        };
        desc3.buffers[0][1] = DescriptorBufferBinding {
            ptr: q_out.as_mut_ptr() as *mut u8,
            size: (q_out.len() * 4) as u64,
        };
        for wg in 0..(n_q as u32 / 64) {
            let mut ctx3 = ComputeWaveContext {
                wave_width: 64,
                local_linear_base: 0,
                exec_mask: u64::MAX,
                workgroup_id: [wg, 0, 0],
                _pad0: 0,
                num_workgroups: [n_q as u32 / 64, 1, 1],
                _pad1: 0,
                local_size: [64, 1, 1],
                _pad2: 0,
                descriptors: &desc3,
                push_constants: core::ptr::null(),
                push_constants_size: 0,
                resume_phase: 0,
                workgroup_mem: core::ptr::null_mut(),
                workgroup_mem_size: 0,
                spill_stride: 0,
                spill_ptr: core::ptr::null_mut(),
            sg_scratch_write: core::ptr::null_mut(),
            sg_scratch_read: core::ptr::null(),
            };
            unsafe { (cs_q16.entry_fn)(&mut ctx3) };
        }
        for i in 0..n_q {
            let x = f32::from_bits(q_in[i]);
            let exp = crate::f16_to_f32_bits(crate::f32_to_f16_bits(x));
            let got = f32::from_bits(q_out[i]);
            if exp.is_nan() {
                assert!(got.is_nan(), "quantize_f16 NaN mismatch at {i} (in=0x{:08x})", q_in[i]);
            } else {
                assert_eq!(
                    q_out[i],
                    exp.to_bits(),
                    "quantize_f16 mismatch at {i} (in=0x{:08x}): got 0x{:08x}, exp 0x{:08x}",
                    q_in[i],
                    q_out[i],
                    exp.to_bits()
                );
            }
        }
    }

    #[test]
    fn jit_ray_query_end_to_end_and_barrier() {
        use crate::rt::{
            build_blas, build_tlas, calc_build_sizes, finalize_as_aabb_flag, BlasGeomInput,
            TlasGeomInput, VkAsInstanceRaw, GEOM_FLAG_OPAQUE,
        };

        // Build a BLAS with:
        // - geom 0 (opaque): CCW triangle at z = 0 covering (0,0)-(1,0)-(0,1)
        // - geom 1 (non-opaque): triangle at z = 1 covering (0,0)-(1,0)-(0,1)
        let verts: [[f32; 3]; 6] = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        let geoms = [
            BlasGeomInput::Triangles {
                geometry_index: 0,
                geometry_flags: GEOM_FLAG_OPAQUE,
                vertex_format: 106, // R32G32B32_SFLOAT
                vertex_data: verts.as_ptr() as u64,
                vertex_stride: 12,
                max_vertex: 5,
                index_type: 1000165000, // NONE
                index_data: 0,
                transform_data: 0,
                primitive_count: 1,
                primitive_offset: 0,
                first_vertex: 0,
                transform_offset: 0,
            },
            BlasGeomInput::Triangles {
                geometry_index: 1,
                geometry_flags: 0, // non-opaque
                vertex_format: 106,
                vertex_data: verts.as_ptr() as u64,
                vertex_stride: 12,
                max_vertex: 5,
                index_type: 1000165000,
                index_data: 0,
                transform_data: 0,
                primitive_count: 1,
                primitive_offset: 0,
                first_vertex: 3,
                transform_offset: 0,
            },
        ];
        let (blas_sz, _, _) = calc_build_sizes(false, 2);
        let mut blas_buf = vec![0u8; blas_sz as usize + 64];
        let blas_off = (64 - (blas_buf.as_ptr() as usize % 64)) % 64;
        let blas_ptr = unsafe { blas_buf.as_mut_ptr().add(blas_off) };
        crate::runtime::register_as_range(blas_ptr as u64, blas_sz);
        unsafe {
            build_blas(blas_ptr, blas_sz, 0, &geoms);
            finalize_as_aabb_flag(blas_ptr);
        }

        let inst = VkAsInstanceRaw {
            transform: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            custom_index_and_mask: (0xFF << 24) | 0x42,
            sbt_offset_and_flags: 0,
            acceleration_structure_reference: blas_ptr as u64,
        };
        let tlas_in = [TlasGeomInput {
            data: &inst as *const VkAsInstanceRaw as u64,
            array_of_pointers: false,
            primitive_count: 1,
            primitive_offset: 0,
        }];
        let (tlas_sz, _, _) = calc_build_sizes(true, 1);
        let mut tlas_buf = vec![0u8; tlas_sz as usize + 64];
        let tlas_off = (64 - (tlas_buf.as_ptr() as usize % 64)) % 64;
        let tlas_ptr = unsafe { tlas_buf.as_mut_ptr().add(tlas_off) };
        crate::runtime::register_as_range(tlas_ptr as u64, tlas_sz);
        crate::runtime::register_device_memory_range(tlas_ptr as u64, tlas_sz);
        unsafe {
            build_tlas(tlas_ptr, tlas_sz, 0, &tlas_in);
            finalize_as_aabb_flag(tlas_ptr);
        }

        // Shader exercises:
        // - rayQueryEXT + barrier() (coroutine spill path!)
        // - dynamic rayQueryEXT array indexing
        // - non-opaque candidate confirmation on lane 1 only, opaque hit on lane 0, miss on lane 2,
        //   and front-face / barycentrics / custom_index / mat4x3 object-to-world getters.
        let spv = compile_glsl(
            "comp",
            r#"
            #version 460
            #extension GL_EXT_ray_query : require
            layout(local_size_x = 4) in;
            layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
            layout(set = 0, binding = 1) buffer OutBuf {
                uint hit_type[4];
                float hit_t[4];
                uint custom_idx[4];
                float bary_u[4];
                float mat_m00[4];
                uint front_face[4];
            };
            shared uint s_flag[4];

            void main() {
                uint id = gl_LocalInvocationID.x;
                rayQueryEXT rqs[2];
                uint qi = id & 1u;

                vec3 orig = (id == 2u) ? vec3(5.0, 5.0, 2.0) : vec3(0.25, 0.25, 2.0);
                vec3 dir = vec3(0.0, 0.0, -1.0);
                uint flags = (id == 0u) ? gl_RayFlagsOpaqueEXT : gl_RayFlagsNoneEXT;

                rayQueryInitializeEXT(rqs[qi], tlas, flags, 0xFFu, orig, 0.01, dir, 10.0);
                s_flag[id] = id;
                barrier(); // Forces coroutine spill of `rqs[2]` across barrier!

                while (rayQueryProceedEXT(rqs[qi])) {
                    if (rayQueryGetIntersectionTypeEXT(rqs[qi], false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
                        // Lane 1 confirms non-opaque z=1 (t=1.0); Lane 3 rejects z=1 so it falls through to opaque z=0 (t=2.0).
                        if (s_flag[id] == 1u) {
                            rayQueryConfirmIntersectionEXT(rqs[qi]);
                        }
                    }
                }

                uint ct = rayQueryGetIntersectionTypeEXT(rqs[qi], true);
                hit_type[id] = ct;
                hit_t[id] = rayQueryGetIntersectionTEXT(rqs[qi], true);
                if (ct == gl_RayQueryCommittedIntersectionTriangleEXT) {
                    custom_idx[id] = uint(rayQueryGetIntersectionInstanceCustomIndexEXT(rqs[qi], true));
                    vec2 b = rayQueryGetIntersectionBarycentricsEXT(rqs[qi], true);
                    bary_u[id] = b.x;
                    mat4x3 o2w = rayQueryGetIntersectionObjectToWorldEXT(rqs[qi], true);
                    mat_m00[id] = o2w[0][0];
                    front_face[id] = rayQueryGetIntersectionFrontFaceEXT(rqs[qi], true) ? 1u : 0u;
                } else {
                    custom_idx[id] = 0u;
                    bary_u[id] = -1.0;
                    mat_m00[id] = 0.0;
                    front_face[id] = 0u;
                }
            }
            "#,
        );
        let cs = compile_compute_shader(&spv, "main").expect("ray_query CS must compile");
        assert!(cs.has_control_barrier);
        assert!(cs.spill_frame_bytes >= 2 * crate::rt::RAY_QUERY_QUAD_BYTES);

        #[repr(C)]
        #[derive(Default, Debug)]
        struct Out {
            hit_type: [u32; 4],
            hit_t: [f32; 4],
            custom_idx: [u32; 4],
            bary_u: [f32; 4],
            mat_m00: [f32; 4],
            front_face: [u32; 4],
        }
        let mut out = Out::default();
        let mut desc = DescriptorTable::default();
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: tlas_ptr,
            size: tlas_sz,
        };
        desc.buffers[0][1] = DescriptorBufferBinding {
            ptr: &mut out as *mut Out as *mut u8,
            size: core::mem::size_of::<Out>() as u64,
        };
        let mut lds = vec![0u8; (cs.workgroup_mem_bytes as usize).max(64)];
        let mut spill = vec![0u8; cs.spill_frame_bytes];
        let mut phase = 0u32;
        loop {
            let mut ctx = ComputeWaveContext {
                wave_width: 4,
                local_linear_base: 0,
                exec_mask: 0xF,
                workgroup_id: [0, 0, 0],
                _pad0: 0,
                num_workgroups: [1, 1, 1],
                _pad1: 0,
                local_size: [4, 1, 1],
                _pad2: 0,
                descriptors: &desc,
                push_constants: core::ptr::null(),
                push_constants_size: 0,
                resume_phase: phase,
                workgroup_mem: lds.as_mut_ptr(),
                workgroup_mem_size: lds.len() as u32,
                spill_stride: cs.spill_frame_bytes as u32,
                spill_ptr: spill.as_mut_ptr(),
                sg_scratch_write: core::ptr::null_mut(),
            sg_scratch_read: core::ptr::null(),
            };
            let yielded = unsafe { (cs.entry_fn)(&mut ctx) };
            if yielded == 0 {
                break;
            }
            phase = yielded;
        }
        crate::runtime::unregister_as_range(blas_ptr as u64);
        crate::runtime::unregister_as_range(tlas_ptr as u64);
        crate::runtime::unregister_device_memory_range(tlas_ptr as u64, tlas_sz);
        // Lane 0: ForceOpaque hits z=1 at t=1.0!
        assert_eq!(out.hit_type[0], 1, "lane 0 should commit triangle hit: {out:?}");
        assert!((out.hit_t[0] - 1.0).abs() < 1e-4, "lane 0 t={}", out.hit_t[0]);
        assert_eq!(out.custom_idx[0], 0x42);
        assert!((out.bary_u[0] - 0.25).abs() < 1e-4);
        assert!((out.mat_m00[0] - 1.0).abs() < 1e-4);
        assert_eq!(out.front_face[0], 1);

        // Lane 1: non-opaque confirmed at z=1 (t=1.0)!
        assert_eq!(out.hit_type[1], 1);
        assert!((out.hit_t[1] - 1.0).abs() < 1e-4, "lane 1 t={}", out.hit_t[1]);
        assert_eq!(out.custom_idx[1], 0x42);

        // Lane 2: miss (committed type = 0, committed t = tMax = 10.0)!
        assert_eq!(out.hit_type[2], 0);
        assert!((out.hit_t[2] - 10.0).abs() < 1e-4, "lane 2 t={}", out.hit_t[2]);

        // Lane 3: rejected non-opaque z=1, committed opaque z=0 (t=2.0)!
        assert_eq!(out.hit_type[3], 1);
        assert!((out.hit_t[3] - 2.0).abs() < 1e-4, "lane 3 t={}", out.hit_t[3]);
        assert_eq!(out.custom_idx[3], 0x42);
    }

    #[test]
    fn jit_int_min_div_phi_swap_and_subgroup_barrier() {
        let glsl = r#"#version 450
#extension GL_KHR_shader_subgroup_basic : require
layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) buffer OutBuf {
    int div_res[4];
    int rem_res[4];
    int swap_a[4];
    int swap_b[4];
};
void main() {
    uint i = gl_LocalInvocationID.x;
    int a = (i == 0u) ? (-2147483647 - 1) : int(i * 10u);
    int b = (i == 0u) ? -1 : ((i == 1u) ? 0 : 3);
    // Must not trap with SIGFPE on INT_MIN / -1 or div-by-zero!
    div_res[i] = a / b;
    rem_res[i] = a % b;
    // Subgroup barrier MUST NOT trigger a workgroup coroutine yield.
    subgroupBarrier();
    // Cyclic OpPhi swap across loop backedge (a, b = b, a).
    int x = int(i) + 1;
    int y = int(i) + 100;
    for (int k = 0; k < 3; k++) {
        int tmp = x;
        x = y;
        y = tmp;
    }
    swap_a[i] = x;
    swap_b[i] = y;
}
"#;
        let spv = compile_glsl("comp", glsl);
        let cs = compile_compute_shader(&spv, "main").expect("compile edge-case compute shader");
        assert!(
            !cs.has_control_barrier,
            "subgroupBarrier() must NOT mark shader as workgroup coroutine barrier"
        );
        #[repr(C)]
        #[derive(Default)]
        struct Out {
            div_res: [i32; 4],
            rem_res: [i32; 4],
            swap_a: [i32; 4],
            swap_b: [i32; 4],
        }
        let mut out = Out::default();
        let mut desc = DescriptorTable::default();
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: (&mut out as *mut Out) as *mut u8,
            size: core::mem::size_of::<Out>() as u64,
        };
        let mut ctx = ComputeWaveContext {
            wave_width: 4,
            local_linear_base: 0,
            exec_mask: 0xF,
            workgroup_id: [0, 0, 0],
            _pad0: 0,
            num_workgroups: [1, 1, 1],
            _pad1: 0,
            local_size: [4, 1, 1],
            _pad2: 0,
            descriptors: &desc,
            push_constants: core::ptr::null(),
            push_constants_size: 0,
            resume_phase: 0,
            workgroup_mem: core::ptr::null_mut(),
            workgroup_mem_size: 0,
            spill_stride: 0,
            spill_ptr: core::ptr::null_mut(),
            sg_scratch_write: core::ptr::null_mut(),
            sg_scratch_read: core::ptr::null(),
        };
        let yielded = unsafe { (cs.entry_fn)(&mut ctx) };
        assert_eq!(yielded, 0);
        // Lane 0: INT_MIN / -1 wraps to INT_MIN, INT_MIN % -1 == 0 (no SIGFPE).
        assert_eq!(out.div_res[0], i32::MIN);
        assert_eq!(out.rem_res[0], 0);
        // Lanes 2 & 3: normal division/remainder.
        assert_eq!(out.div_res[2], 20 / 3);
        assert_eq!(out.rem_res[2], 20 % 3);
        assert_eq!(out.div_res[3], 30 / 3);
        assert_eq!(out.rem_res[3], 30 % 3);
        // 3 swaps (odd count) must exchange initial x and y on every lane!
        for i in 0..4 {
            assert_eq!(out.swap_a[i], (i as i32) + 100);
            assert_eq!(out.swap_b[i], (i as i32) + 1);
        }
    }

    #[test]
    fn jit_ssbo_and_ubo_row_major_matrix_column_and_scalar_access() {
        // Exercises RowMajor matrix column vector loads/stores (m[c]) and scalar
        // component loads/stores (m[c][r]) in both std430 SSBO (MatrixStride=16
        // for mat3x2 / mat2x3 -> 3 columns * 4B = 12B, row stride 16B) and
        // std140 UBO (uniform read-only fast path).
        let glsl = r#"
#version 450
layout(local_size_x = 1) in;

layout(std140, set = 0, binding = 0) uniform UboBlock {
    layout(row_major) mat2x3 u_mat;
};

layout(std430, set = 0, binding = 1) buffer SsboBlock {
    layout(row_major) mat2 s_mat;
    vec4 out_col_loads;
    vec4 out_elem_loads;
};

void main() {
    // Column vector loads from RowMajor std140 UBO (2 cols of vec3, MatrixStride=16)
    vec3 uc0 = u_mat[0];
    vec3 uc1 = u_mat[1];
    // Scalar component loads from RowMajor std430 SSBO (2 cols of vec2, MatrixStride=8)
    float s00 = s_mat[0][0];
    float s01 = s_mat[0][1];
    float s10 = s_mat[1][0];
    float s11 = s_mat[1][1];
    vec2 sc0 = s_mat[0];
    vec2 sc1 = s_mat[1];
    out_col_loads = vec4(uc0.x + uc0.y + uc0.z, uc1.x + uc1.y + uc1.z, sc0.y, sc1.x);
    out_elem_loads = vec4(s00, s01, s10, s11);

    // Column vector stores into RowMajor std430 SSBO:
    // col 0 = (-2, -9), col 1 = (5, 8) -> row 0 = (-2, 5), row 1 = (-9, 8)
    s_mat[0] = vec2(-2.0, -9.0);
    s_mat[1] = vec2(5.0, 8.0);
    // Scalar component overwrite of s_mat[1][0] (row 0, col 1 -> float index 1)
    s_mat[1][0] = 42.0;
}
"#;
        let spv = compile_glsl("comp", glsl);
        let cs = compile_compute_shader(&spv, "main").expect("compile row_major shader");

        // UBO: row_major mat2x3 in std140 -> 3 rows, each padded to 16 bytes (MatrixStride=16).
        // Row 0: [1.0, 10.0, pad, pad]  (col0.x=1, col1.x=10)
        // Row 1: [2.0, 20.0, pad, pad]  (col0.y=2, col1.y=20)
        // Row 2: [4.0, 40.0, pad, pad]  (col0.z=4, col1.z=40)
        #[repr(C, align(16))]
        struct UboData {
            rows: [[f32; 4]; 3],
        }
        let ubo = UboData {
            rows: [
                [1.0, 10.0, 999.0, 999.0],
                [2.0, 20.0, 999.0, 999.0],
                [4.0, 40.0, 999.0, 999.0],
            ],
        };

        // SSBO: row_major mat2 in std430 -> MatrixStride=8 (2 rows of 2 floats):
        // Row 0: [0.0, 2.0]  (s_mat[0][0]=0, s_mat[1][0]=2)
        // Row 1: [8.0, 3.0]  (s_mat[0][1]=8, s_mat[1][1]=3)
        // Followed by vec4 out_col_loads (offset 16), vec4 out_elem_loads (offset 32).
        #[repr(C, align(16))]
        struct SsboData {
            s_mat_rows: [[f32; 2]; 2],
            out_col_loads: [f32; 4],
            out_elem_loads: [f32; 4],
        }
        let mut ssbo = SsboData {
            s_mat_rows: [[0.0, 2.0], [8.0, 3.0]],
            out_col_loads: [0.0; 4],
            out_elem_loads: [0.0; 4],
        };

        let mut desc = DescriptorTable::default();
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: (&ubo as *const UboData) as *mut u8,
            size: core::mem::size_of::<UboData>() as u64,
        };
        desc.buffers[0][1] = DescriptorBufferBinding {
            ptr: (&mut ssbo as *mut SsboData) as *mut u8,
            size: core::mem::size_of::<SsboData>() as u64,
        };

        let mut ctx = ComputeWaveContext {
            wave_width: 4,
            local_linear_base: 0,
            exec_mask: 0x1,
            workgroup_id: [0, 0, 0],
            _pad0: 0,
            num_workgroups: [1, 1, 1],
            _pad1: 0,
            local_size: [1, 1, 1],
            _pad2: 0,
            descriptors: &desc,
            push_constants: core::ptr::null(),
            push_constants_size: 0,
            resume_phase: 0,
            workgroup_mem: core::ptr::null_mut(),
            workgroup_mem_size: 0,
            spill_stride: 0,
            spill_ptr: core::ptr::null_mut(),
            sg_scratch_write: core::ptr::null_mut(),
            sg_scratch_read: core::ptr::null(),
        };
        let yielded = unsafe { (cs.entry_fn)(&mut ctx) };
        assert_eq!(yielded, 0);

        assert_eq!(ssbo.out_col_loads, [7.0, 70.0, 8.0, 2.0]);
        assert_eq!(ssbo.out_elem_loads, [0.0, 8.0, 2.0, 3.0]);
        assert_eq!(ssbo.s_mat_rows, [[-2.0, 42.0], [-9.0, 8.0]]);
    }

    fn spv_inst(op: Op, ops: &[u32]) -> Vec<u32> {
        let wc = (ops.len() + 1) as u32;
        let mut v = vec![(wc << 16) | (op as u16 as u32)];
        v.extend_from_slice(ops);
        v
    }

    #[test]
    fn rejects_oversized_image_texel_ptr_and_image_read_result() {
        // S2 regression: OpImageTexelPointer with OpTypePointer Image (OpTypeArray u32 1024)
        let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 50, 0];
        w.extend(spv_inst(Op::Capability, &[1])); // Shader
        w.extend(spv_inst(Op::MemoryModel, &[0, 1])); // Logical GLSL450
        w.extend(spv_inst(Op::EntryPoint, &[5, 10, 0x6E69616D, 0])); // GLCompute %10 "main"
        w.extend(spv_inst(Op::ExecutionMode, &[10, 17, 1, 1, 1])); // LocalSize 1,1,1
        w.extend(spv_inst(Op::Decorate, &[20, 34, 0])); // DescriptorSet 0
        w.extend(spv_inst(Op::Decorate, &[20, 33, 0])); // Binding 0
        w.extend(spv_inst(Op::TypeVoid, &[1]));
        w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        w.extend(spv_inst(Op::TypeInt, &[3, 32, 0]));
        w.extend(spv_inst(Op::TypeVector, &[4, 3, 2]));
        w.extend(spv_inst(Op::Constant, &[3, 5, 1024]));
        w.extend(spv_inst(Op::TypeArray, &[6, 3, 5])); // u32[1024]
        w.extend(spv_inst(Op::TypePointer, &[7, StorageClass::Image as u32, 6]));
        // OpTypeImage %15 %3 Dim=1(2D) Depth=0 Arrayed=0 MS=0 Sampled=2 Format=R32ui(33)
        w.extend(spv_inst(Op::TypeImage, &[15, 3, 1, 0, 0, 0, 2, 33]));
        w.extend(spv_inst(
            Op::TypePointer,
            &[16, StorageClass::UniformConstant as u32, 15],
        ));
        w.extend(spv_inst(
            Op::Variable,
            &[16, 20, StorageClass::UniformConstant as u32],
        ));
        w.extend(spv_inst(Op::ConstantNull, &[4, 21]));
        w.extend(spv_inst(Op::Constant, &[3, 22, 0]));
        w.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
        w.extend(spv_inst(Op::Label, &[11]));
        w.extend(spv_inst(Op::ImageTexelPointer, &[7, 23, 20, 21, 22]));
        w.extend(spv_inst(Op::Return, &[]));
        w.extend(spv_inst(Op::FunctionEnd, &[]));
        assert!(
            compile_compute_shader(&w, "main").is_err(),
            "OpImageTexelPointer with array pointee must be rejected"
        );

        // S3 regression: OpImageRead into OpTypeArray<f32, 64> would read past 320B tex_scratch_slot
        let mut w2 = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 50, 0];
        w2.extend(spv_inst(Op::Capability, &[1]));
        w2.extend(spv_inst(Op::MemoryModel, &[0, 1]));
        w2.extend(spv_inst(Op::EntryPoint, &[5, 10, 0x6E69616D, 0]));
        w2.extend(spv_inst(Op::ExecutionMode, &[10, 17, 1, 1, 1]));
        w2.extend(spv_inst(Op::Decorate, &[20, 34, 0]));
        w2.extend(spv_inst(Op::Decorate, &[20, 33, 0]));
        w2.extend(spv_inst(Op::TypeVoid, &[1]));
        w2.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        w2.extend(spv_inst(Op::TypeFloat, &[3, 32]));
        w2.extend(spv_inst(Op::TypeInt, &[4, 32, 0]));
        w2.extend(spv_inst(Op::TypeVector, &[5, 4, 2]));
        w2.extend(spv_inst(Op::Constant, &[4, 6, 64]));
        w2.extend(spv_inst(Op::TypeArray, &[7, 3, 6])); // f32[64] -> 64 components!
        w2.extend(spv_inst(Op::TypeImage, &[15, 3, 1, 0, 0, 0, 2, 1]));
        w2.extend(spv_inst(
            Op::TypePointer,
            &[16, StorageClass::UniformConstant as u32, 15],
        ));
        w2.extend(spv_inst(
            Op::Variable,
            &[16, 20, StorageClass::UniformConstant as u32],
        ));
        w2.extend(spv_inst(Op::ConstantNull, &[5, 21]));
        w2.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
        w2.extend(spv_inst(Op::Label, &[11]));
        w2.extend(spv_inst(Op::Load, &[15, 22, 20]));
        w2.extend(spv_inst(Op::ImageRead, &[7, 23, 22, 21]));
        w2.extend(spv_inst(Op::CompositeExtract, &[3, 24, 23, 63]));
        w2.extend(spv_inst(Op::ImageWrite, &[22, 21, 24]));
        w2.extend(spv_inst(Op::Return, &[]));
        w2.extend(spv_inst(Op::FunctionEnd, &[]));
        assert!(
            compile_compute_shader(&w2, "main").is_err(),
            "OpImageRead with >4 component result type must be rejected"
        );
    }

    #[cfg(feature = "hardened")]
    #[test]
    fn hardened_32bit_bda_atomic_guards_unregistered_address() {
        // S1 regression: 32-bit OpAtomicIAdd on an unregistered PhysicalStorageBuffer address
        // must safely no-op via `hardened_check_bda` instead of dereferencing arbitrary memory.
        let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 50, 0];
        w.extend(spv_inst(Op::Capability, &[1])); // Shader
        w.extend(spv_inst(Op::Capability, &[5348])); // PhysicalStorageBufferAddresses
        w.extend(spv_inst(Op::MemoryModel, &[5348, 1])); // PhysicalStorageBuffer64 GLSL450
        w.extend(spv_inst(Op::EntryPoint, &[5, 10, 0x6E69616D, 0]));
        w.extend(spv_inst(Op::ExecutionMode, &[10, 17, 1, 1, 1]));
        w.extend(spv_inst(Op::TypeVoid, &[1]));
        w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        w.extend(spv_inst(Op::TypeInt, &[3, 32, 0]));
        w.extend(spv_inst(Op::TypeInt, &[4, 64, 0]));
        w.extend(spv_inst(
            Op::TypePointer,
            &[5, StorageClass::PhysicalStorageBuffer as u32, 3],
        ));
        // Unmapped non-null address 0x0000_0000_0000_1000 (would SIGSEGV if not guarded!)
        w.extend(spv_inst(Op::Constant, &[4, 6, 0x1000, 0]));
        w.extend(spv_inst(Op::Constant, &[3, 7, 1])); // scope = Device (1)
        w.extend(spv_inst(Op::Constant, &[3, 8, 0])); // semantics = None (0)
        w.extend(spv_inst(Op::Constant, &[3, 9, 42])); // value = 42
        w.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
        w.extend(spv_inst(Op::Label, &[11]));
        w.extend(spv_inst(Op::ConvertUToPtr, &[5, 12, 6]));
        w.extend(spv_inst(Op::AtomicIAdd, &[3, 13, 12, 7, 8, 9]));
        w.extend(spv_inst(Op::Return, &[]));
        w.extend(spv_inst(Op::FunctionEnd, &[]));

        let cs = compile_compute_shader(&w, "main").expect("compile hardened BDA 32-bit atomic");
        let desc = DescriptorTable::default();
        let mut ctx = ComputeWaveContext {
            wave_width: 4,
            local_linear_base: 0,
            exec_mask: 0x1,
            workgroup_id: [0, 0, 0],
            _pad0: 0,
            num_workgroups: [1, 1, 1],
            _pad1: 0,
            local_size: [1, 1, 1],
            _pad2: 0,
            descriptors: &desc,
            push_constants: core::ptr::null(),
            push_constants_size: 0,
            resume_phase: 0,
            workgroup_mem: core::ptr::null_mut(),
            workgroup_mem_size: 0,
            spill_stride: 0,
            spill_ptr: core::ptr::null_mut(),
            sg_scratch_write: core::ptr::null_mut(),
            sg_scratch_read: core::ptr::null(),
        };
        let yielded = unsafe { (cs.entry_fn)(&mut ctx) };
        assert_eq!(yielded, 0);
    }

    #[test]
    fn malformed_ext_inst_and_oob_struct_access_chain_return_err_not_panic() {
        // 1. Truncated GLSL.std.450 FClamp (needs 3 args, only 1 provided) -> Err, no panic.
        let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 30, 0];
        w.extend(spv_inst(Op::Capability, &[1])); // Shader
        w.extend(spv_inst(
            Op::ExtInstImport,
            &[20, 0x4C53_4C47, 0x6474_732E, 0x3035_342E, 0],
        )); // "GLSL.std.450"
        w.extend(spv_inst(Op::MemoryModel, &[0, 1]));
        w.extend(spv_inst(Op::EntryPoint, &[5, 10, 0x6E69_616D, 0]));
        w.extend(spv_inst(Op::ExecutionMode, &[10, 17, 1, 1, 1]));
        w.extend(spv_inst(Op::TypeVoid, &[1]));
        w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        w.extend(spv_inst(Op::TypeFloat, &[3, 32]));
        w.extend(spv_inst(Op::Constant, &[3, 4, 0x3F80_0000]));
        w.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
        w.extend(spv_inst(Op::Label, &[11]));
        // GlslStd450Op::FClamp = 43, only 1 arg (%4) instead of 3.
        w.extend(spv_inst(Op::ExtInst, &[3, 12, 20, 43, 4]));
        w.extend(spv_inst(Op::Return, &[]));
        w.extend(spv_inst(Op::FunctionEnd, &[]));
        assert!(compile_compute_shader(&w, "main").is_err());

        // 2. OpAccessChain struct member index out of bounds -> Err, no panic.
        let mut w2 = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 30, 0];
        w2.extend(spv_inst(Op::Capability, &[1]));
        w2.extend(spv_inst(Op::MemoryModel, &[0, 1]));
        w2.extend(spv_inst(Op::EntryPoint, &[5, 10, 0x6E69_616D, 0]));
        w2.extend(spv_inst(Op::ExecutionMode, &[10, 17, 1, 1, 1]));
        w2.extend(spv_inst(Op::TypeVoid, &[1]));
        w2.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        w2.extend(spv_inst(Op::TypeInt, &[3, 32, 0]));
        w2.extend(spv_inst(Op::TypeStruct, &[4, 3])); // 1 member only
        w2.extend(spv_inst(Op::TypePointer, &[5, 7, 4])); // Function ptr to struct
        w2.extend(spv_inst(Op::TypePointer, &[6, 7, 3])); // Function ptr to u32
        w2.extend(spv_inst(Op::Constant, &[3, 7, 99])); // member index 99 (OOB)
        w2.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
        w2.extend(spv_inst(Op::Label, &[11]));
        w2.extend(spv_inst(Op::Variable, &[5, 12, 7]));
        w2.extend(spv_inst(Op::AccessChain, &[6, 13, 12, 7]));
        w2.extend(spv_inst(Op::Return, &[]));
        w2.extend(spv_inst(Op::FunctionEnd, &[]));
        assert!(compile_compute_shader(&w2, "main").is_err());
    }

    #[test]
    fn perf1_jit_fs_depth_matches_tile_z_plane_bit_exact() {
        // Verify JIT FS `out_depth` is 100% bit-exact (0 ULP) against `TriangleSetup::tile_z_plane`
        // + `eval_tile_depth_unclamped` (used by Early-DS), guaranteeing multi-pass `EQUAL` invariance.
        let fs_spv = compile_glsl(
            "frag",
            r#"
            #version 450
            layout(location = 0) out vec4 outColor;
            void main() {
                outColor = vec4(1.0);
            }
            "#,
        );
        let fs = compile_fragment_shader(&fs_spv, "main").expect("compile FS");
        let vp = Viewport::new(1024, 768);
        let mut seed: u64 = 0xCAFE_BABE_1234_5678;
        let mut next_f = || -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed & 0x00FF_FFFF) as f32) / (0x0100_0000 as f32)
        };
        let desc = DescriptorTable::default();
        let mut checked = 0usize;
        for _ in 0..40 {
            let mut verts = [ClipVertex::default(); 3];
            for v in &mut verts {
                let x = next_f() * 2.0 - 1.0;
                let y = next_f() * 2.0 - 1.0;
                let z = next_f();
                let w = 0.5 + next_f() * 5.0;
                v.pos = [x * w, y * w, z * w, w];
            }
            let mut setup = TriangleSetup::default();
            if !setup.build(
                &verts[0],
                &verts[1],
                &verts[2],
                &vp,
                vp.pixel_rect(),
                CullMode::None,
                FrontFace::CounterClockwise,
                0,
            ) {
                continue;
            }
            checked += 1;
            let tx = (setup.bbox.min_x / 8) * 8;
            let ty = (setup.bbox.min_y / 8) * 8;
            let mut out_color = [0.0f32; 4 * 64];
            let mut out_depth = [0.0f32; 64];
            let mut ctx = FragmentWaveContext {
                wave_width: 64,
                quad_base: 0,
                tile_px_x: tx,
                tile_px_y: ty,
                exec_mask: u64::MAX,
                live_mask: u64::MAX,
                tri: &setup,
                z_lut: Z_QUAD_F32_LUT.0.as_ptr(),
                out_color: out_color.as_mut_ptr(),
                out_depth: out_depth.as_mut_ptr(),
                descriptors: &desc,
                push_constants: core::ptr::null(),
                push_constants_size: 0,
                flags: 0,
                ..Default::default()
            };
            unsafe { (fs.entry_fn)(&mut ctx) };
            let (z_org, dz_dx, dz_dy) = setup.tile_z_plane(tx, ty);
            for lane in 0..64usize {
                let q = lane >> 2;
                let cx = Z_QUAD_F32_LUT.0[q * 2] + ((lane & 1) as f32) + 0.5;
                let cy = Z_QUAD_F32_LUT.0[q * 2 + 1] + (((lane >> 1) & 1) as f32) + 0.5;
                let exp = TriangleSetup::eval_tile_depth_unclamped(z_org, dz_dx, dz_dy, cx, cy);
                assert_eq!(
                    out_depth[lane].to_bits(),
                    exp.to_bits(),
                    "JIT FS depth != tile_z_plane at tx={tx} ty={ty} lane={lane}: got={} exp={}",
                    out_depth[lane],
                    exp
                );
            }
        }
        assert!(checked >= 15);
    }

    #[test]
    fn perf3_perf4_new_jit1_struct_input_tex_helper_invoc_and_loc32_fs() {
        // 1. PERF-3: Input struct block with `vec3 a; float u; float v;` loaded whole or via
        //    AccessChain and used in texture() must read (u, v), not (a.y, a.z).
        let fs_struct_spv = compile_glsl(
            "frag",
            r#"
            #version 450
            layout(set = 0, binding = 0) uniform sampler2D tex;
            struct VSOut {
                vec3 a;
                float u;
                float v;
            };
            layout(location = 0) in VSOut v_in;
            layout(location = 0) out vec4 outColor;
            void main() {
                VSOut copy = v_in;
                outColor = texture(tex, vec2(copy.u, copy.v));
            }
            "#,
        );
        let fs_struct = compile_fragment_shader(&fs_struct_spv, "main").expect("compile struct FS");
        // Build a 2x2 RGBA8 texture: (0,0)=Red, (1,0)=Green, (0,1)=Blue, (1,1)=White.
        let mut tex_px: [u8; 16] = [
            255, 0, 0, 255, 0, 255, 0, 255,
            0, 0, 255, 255, 255, 255, 255, 255,
        ];
        let mut desc = DescriptorTable::default();
        let mut img = DescriptorImageBinding {
            ptr: tex_px.as_mut_ptr(),
            size: tex_px.len() as u64,
            width: 2,
            height: 2,
            depth: 1,
            bpp: 4,
            format: 37, // VK_FORMAT_R8G8B8A8_UNORM
            view_type: 1, // 2D
            ..Default::default()
        };
        img.mip_strides[0] = 8;
        desc.images[0][0] = img;
        let samp = DescriptorSamplerBinding {
            mag_filter: 0, // NEAREST
            min_filter: 0,
            mipmap_mode: 0,
            address_u: 2, // CLAMP_TO_EDGE
            address_v: 2,
            ..Default::default()
        };
        desc.samplers[0][0] = samp;

        let vp = Viewport::new(64, 64);
        let mut verts = [ClipVertex::default(); 3];
        let coords = [(-1.0f32, -1.0f32), (3.0, -1.0), (-1.0, 3.0)];
        for (i, &(x, y)) in coords.iter().enumerate() {
            verts[i].pos = [x, y, 0.5, 1.0];
            // a = (0.1, 0.1, 0.1) at slots 0..3 -> would sample Red (0,0) if miscompiled!
            verts[i].varyings[0] = 0.1;
            verts[i].varyings[1] = 0.1;
            verts[i].varyings[2] = 0.1;
            // u = 0.75 (loc 1 -> slot 4), v = 0.75 (loc 2 -> slot 8) -> samples White (1,1)!
            verts[i].varyings[4] = 0.75;
            verts[i].varyings[8] = 0.75;
        }
        let mut setup = TriangleSetup::default();
        assert!(setup.build(
            &verts[0],
            &verts[1],
            &verts[2],
            &vp,
            vp.pixel_rect(),
            CullMode::None,
            FrontFace::CounterClockwise,
            12,
        ));
        let mut out_color = [0.0f32; 4 * 64];
        let mut out_depth = [0.0f32; 64];
        let mut ctx = FragmentWaveContext {
            wave_width: 64,
            quad_base: 0,
            tile_px_x: 0,
            tile_px_y: 0,
            exec_mask: u64::MAX,
            live_mask: u64::MAX,
            tri: &setup,
            z_lut: Z_QUAD_F32_LUT.0.as_ptr(),
            out_color: out_color.as_mut_ptr(),
            out_depth: out_depth.as_mut_ptr(),
            descriptors: &desc,
            push_constants: core::ptr::null(),
            push_constants_size: 0,
            flags: 0,
            ..Default::default()
        };
        let fn_ptr = fs_struct.fast_persp_nodepth_fn.unwrap_or(fs_struct.entry_fn);
        unsafe { fn_ptr(&mut ctx) };
        assert!(
            (out_color[0] - 1.0).abs() < 1e-2
                && (out_color[64] - 1.0).abs() < 1e-2
                && (out_color[128] - 1.0).abs() < 1e-2,
            "struct input texture() sampled wrong texel: rgba=({}, {}, {}, {})",
            out_color[0],
            out_color[64],
            out_color[128],
            out_color[192]
        );

        // 2. PERF-4: FS reading gl_HelperInvocation sets reads_helper_invocation == true.
        let fs_helper_spv = compile_glsl(
            "frag",
            r#"
            #version 450
            layout(location = 0) out vec4 outColor;
            void main() {
                outColor = gl_HelperInvocation ? vec4(1.0, 0.0, 0.0, 1.0) : vec4(0.0, 1.0, 0.0, 1.0);
            }
            "#,
        );
        let fs_helper = compile_fragment_shader(&fs_helper_spv, "main").expect("compile helper FS");
        assert!(fs_helper.reads_helper_invocation);
        assert!(!fs_struct.reads_helper_invocation);

        // 3. NEW-JIT-1: FS with input Location >= 36 (slot >= MAX_VARYING_SCALARS = 144) must
        //    compile cleanly without Cranelift ICE (disabling FastPerspNoDepth).
        let fs_loc40_spv = compile_glsl(
            "frag",
            r#"
            #version 450
            layout(location = 40) in vec4 hi;
            layout(location = 0) out vec4 outColor;
            void main() {
                outColor = hi;
            }
            "#,
        );
        let fs_loc40 = compile_fragment_shader(&fs_loc40_spv, "main")
            .expect("FS with Location >= 36 must compile cleanly");
        assert!(fs_loc40.fast_persp_nodepth_fn.is_none());
    }

    #[test]
    fn rejects_storage_class_retagging_and_exponential_diamond_cfg() {
        // S1/S2 regression: OpSelect re-tagging a Workgroup pointer as PhysicalStorageBuffer must fail.
        let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 30, 0];
        w.extend(spv_inst(Op::Capability, &[1])); // Shader
        w.extend(spv_inst(Op::MemoryModel, &[2, 1])); // PhysicalStorageBuffer64, GLSL450
        w.extend(spv_inst(Op::EntryPoint, &[5, 10, 0x6E69_616D, 0]));
        w.extend(spv_inst(Op::ExecutionMode, &[10, 17, 1, 1, 1]));
        w.extend(spv_inst(Op::TypeVoid, &[1]));
        w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        w.extend(spv_inst(Op::TypeInt, &[3, 32, 0]));
        w.extend(spv_inst(Op::TypeBool, &[4]));
        w.extend(spv_inst(
            Op::TypePointer,
            &[5, StorageClass::Workgroup as u32, 3],
        ));
        w.extend(spv_inst(
            Op::TypePointer,
            &[6, StorageClass::PhysicalStorageBuffer as u32, 3],
        ));
        w.extend(spv_inst(Op::Constant, &[3, 7, 0]));
        w.extend(spv_inst(Op::Variable, &[5, 8, StorageClass::Workgroup as u32]));
        w.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
        w.extend(spv_inst(Op::Label, &[11]));
        w.extend(spv_inst(Op::Load, &[3, 12, 8]));
        w.extend(spv_inst(Op::IEqual, &[4, 13, 12, 7]));
        // Attempt to re-tag Workgroup ptr %8 as PhysicalStorageBuffer (%6) via runtime OpSelect!
        w.extend(spv_inst(Op::Select, &[6, 14, 13, 8, 8]));
        w.extend(spv_inst(Op::Store, &[14, 7]));
        w.extend(spv_inst(Op::Return, &[]));
        w.extend(spv_inst(Op::FunctionEnd, &[]));
        assert!(
            compile_compute_shader(&w, "main").is_err(),
            "OpSelect storage-class re-tagging must be rejected"
        );

        // S9 regression: 20-level diamond CFG (2^20 = 1M paths when SelectionMerge targets exit)
        // with runtime branch condition must hit MAX_EMITTED_BLOCKS quickly and return Err.
        let mut w_cfg = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 200, 0];
        w_cfg.extend(spv_inst(Op::Capability, &[1]));
        w_cfg.extend(spv_inst(Op::MemoryModel, &[0, 1]));
        w_cfg.extend(spv_inst(Op::EntryPoint, &[5, 10, 0x6E69_616D, 0]));
        w_cfg.extend(spv_inst(Op::ExecutionMode, &[10, 17, 1, 1, 1]));
        w_cfg.extend(spv_inst(Op::TypeVoid, &[1]));
        w_cfg.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        w_cfg.extend(spv_inst(Op::TypeBool, &[3]));
        w_cfg.extend(spv_inst(Op::TypeInt, &[4, 32, 0]));
        w_cfg.extend(spv_inst(
            Op::TypePointer,
            &[5, StorageClass::Workgroup as u32, 4],
        ));
        w_cfg.extend(spv_inst(Op::Constant, &[4, 6, 0]));
        w_cfg.extend(spv_inst(Op::Variable, &[5, 7, StorageClass::Workgroup as u32]));
        w_cfg.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
        let levels = 20u32;
        w_cfg.extend(spv_inst(Op::Label, &[19]));
        w_cfg.extend(spv_inst(Op::Load, &[4, 8, 7]));
        w_cfg.extend(spv_inst(Op::IEqual, &[3, 9, 8, 6]));
        w_cfg.extend(spv_inst(Op::Branch, &[20]));
        for lv in 0..levels {
            let lbl = 20 + lv * 3;
            let t_lbl = lbl + 1;
            let f_lbl = lbl + 2;
            let next_lbl = lbl + 3;
            w_cfg.extend(spv_inst(Op::Label, &[lbl]));
            // Note: SelectionMerge targets the final exit block instead of next_lbl so both arms
            // re-emit the entire downstream diamond (exponential blowup without block budget!).
            w_cfg.extend(spv_inst(Op::SelectionMerge, &[20 + levels * 3, 0]));
            w_cfg.extend(spv_inst(Op::BranchConditional, &[9, t_lbl, f_lbl]));
            w_cfg.extend(spv_inst(Op::Label, &[t_lbl]));
            w_cfg.extend(spv_inst(Op::Branch, &[next_lbl]));
            w_cfg.extend(spv_inst(Op::Label, &[f_lbl]));
            w_cfg.extend(spv_inst(Op::Branch, &[next_lbl]));
        }
        w_cfg.extend(spv_inst(Op::Label, &[20 + levels * 3]));
        w_cfg.extend(spv_inst(Op::Return, &[]));
        w_cfg.extend(spv_inst(Op::FunctionEnd, &[]));
        assert!(
            compile_compute_shader(&w_cfg, "main").is_err(),
            "exponential diamond CFG must hit block emission budget cleanly"
        );
    }

    #[test]
    fn simd_integer_dot_bitcast_shift_div_accuracy() {
        // Construct self-contained SPIR-V 1.6 directly so this test does not depend on
        // `glslangValidator` >= 15.3 (`GL_EXT_integer_dot_product`) and directly exercises
        // raw `OpSDot`/`OpUDot`/`OpSUDot` (packed 4x8 + unpacked i8vec4/u8vec4/i16vec2),
        // `OpBitcast` (pack32/unpack8/unpack16), constant shifts, pow2 `OpUDiv`/`OpUMod`,
        // and OOB branchless SSBO loads.
        let mut spv = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 160, 0];
        spv.extend(spv_inst(Op::Capability, &[1])); // Shader
        spv.extend(spv_inst(Op::Capability, &[22])); // Int16
        spv.extend(spv_inst(Op::Capability, &[39])); // Int8
        spv.extend(spv_inst(Op::Capability, &[6016])); // DotProductInputAll
        spv.extend(spv_inst(Op::Capability, &[6017])); // DotProductInput4x8Bit
        spv.extend(spv_inst(Op::Capability, &[6018])); // DotProductInput4x8BitPacked
        spv.extend(spv_inst(Op::Capability, &[6019])); // DotProduct
        spv.extend(spv_inst(Op::MemoryModel, &[0, 1])); // Logical GLSL450
        spv.extend(spv_inst(Op::EntryPoint, &[5, 10, 0x6E69_616D, 0, 30, 31, 32, 40]));
        spv.extend(spv_inst(Op::ExecutionMode, &[10, 17, 8, 1, 1])); // LocalSize 8,1,1
        spv.extend(spv_inst(Op::Decorate, &[20, 2])); // Block
        spv.extend(spv_inst(Op::Decorate, &[21, 6, 4])); // ArrayStride 4
        spv.extend(spv_inst(Op::MemberDecorate, &[20, 0, 35, 0])); // Offset 0
        spv.extend(spv_inst(Op::Decorate, &[30, 34, 0])); // set 0, binding 0 (InA)
        spv.extend(spv_inst(Op::Decorate, &[30, 33, 0]));
        spv.extend(spv_inst(Op::Decorate, &[31, 34, 0])); // set 0, binding 1 (InB)
        spv.extend(spv_inst(Op::Decorate, &[31, 33, 1]));
        spv.extend(spv_inst(Op::Decorate, &[32, 34, 0])); // set 0, binding 2 (Out)
        spv.extend(spv_inst(Op::Decorate, &[32, 33, 2]));
        spv.extend(spv_inst(Op::Decorate, &[40, 11, 28])); // BuiltIn GlobalInvocationId
        // Types
        spv.extend(spv_inst(Op::TypeVoid, &[1]));
        spv.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        spv.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
        spv.extend(spv_inst(Op::TypeInt, &[4, 32, 1])); // i32
        spv.extend(spv_inst(Op::TypeVector, &[5, 3, 3])); // uvec3
        spv.extend(spv_inst(Op::TypePointer, &[6, StorageClass::Input as u32, 5]));
        spv.extend(spv_inst(Op::TypePointer, &[7, StorageClass::Input as u32, 3]));
        spv.extend(spv_inst(Op::TypeInt, &[8, 8, 1])); // i8
        spv.extend(spv_inst(Op::TypeInt, &[9, 8, 0])); // u8
        spv.extend(spv_inst(Op::TypeInt, &[11, 16, 1])); // i16
        spv.extend(spv_inst(Op::TypeInt, &[12, 16, 0])); // u16
        spv.extend(spv_inst(Op::TypeVector, &[13, 8, 4])); // i8vec4
        spv.extend(spv_inst(Op::TypeVector, &[14, 9, 4])); // u8vec4
        spv.extend(spv_inst(Op::TypeVector, &[15, 11, 2])); // i16vec2
        spv.extend(spv_inst(Op::TypeVector, &[16, 12, 2])); // u16vec2
        spv.extend(spv_inst(Op::TypeRuntimeArray, &[21, 3]));
        spv.extend(spv_inst(Op::TypeStruct, &[20, 21]));
        spv.extend(spv_inst(Op::TypePointer, &[22, StorageClass::StorageBuffer as u32, 20]));
        spv.extend(spv_inst(Op::TypePointer, &[23, StorageClass::StorageBuffer as u32, 3]));
        // Constants (u32 %3)
        for (id, val) in [
            (50u32, 0u32), (51, 1), (52, 2), (53, 3), (54, 4), (55, 5), (56, 6), (57, 7),
            (58, 8), (59, 9), (60, 10), (61, 11), (62, 12), (63, 16), (64, 32), (65, 100),
            (66, 1000),
        ] {
            spv.extend(spv_inst(Op::Constant, &[3, id, val]));
        }
        // Variables
        spv.extend(spv_inst(Op::Variable, &[22, 30, StorageClass::StorageBuffer as u32]));
        spv.extend(spv_inst(Op::Variable, &[22, 31, StorageClass::StorageBuffer as u32]));
        spv.extend(spv_inst(Op::Variable, &[22, 32, StorageClass::StorageBuffer as u32]));
        spv.extend(spv_inst(Op::Variable, &[6, 40, StorageClass::Input as u32]));
        // Function main()
        spv.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
        spv.extend(spv_inst(Op::Label, &[70]));
        spv.extend(spv_inst(Op::AccessChain, &[7, 71, 40, 50]));
        spv.extend(spv_inst(Op::Load, &[3, 72, 71])); // tid
        spv.extend(spv_inst(Op::AccessChain, &[23, 73, 30, 50, 72]));
        spv.extend(spv_inst(Op::Load, &[3, 74, 73])); // va
        spv.extend(spv_inst(Op::AccessChain, &[23, 75, 31, 50, 72]));
        spv.extend(spv_inst(Op::Load, &[3, 76, 75])); // vb
        // Packed 4x8-bit signed, unsigned, and mixed dot products (+ accumulator add)
        spv.extend(spv_inst(Op::SDot, &[4, 80, 74, 76, 0])); // PackedVectorFormat4x8Bit = 0
        spv.extend(spv_inst(Op::UDot, &[3, 81, 74, 76, 0]));
        spv.extend(spv_inst(Op::SUDot, &[4, 82, 74, 76, 0])); // s * u
        spv.extend(spv_inst(Op::SUDot, &[4, 83, 76, 74, 0])); // u * s (swapped operands)
        spv.extend(spv_inst(Op::IMul, &[3, 84, 72, 65])); // tid * 100
        spv.extend(spv_inst(Op::Bitcast, &[4, 85, 84]));
        spv.extend(spv_inst(Op::IAdd, &[4, 86, 85, 80]));
        spv.extend(spv_inst(Op::IAdd, &[4, 87, 86, 82])); // acc = tid*100 + sdot + sudot
        // Unpacked vector dot products (i8vec4, u8vec4, i16vec2)
        spv.extend(spv_inst(Op::Bitcast, &[13, 88, 74])); // a8
        spv.extend(spv_inst(Op::Bitcast, &[13, 89, 76])); // b8
        spv.extend(spv_inst(Op::SDot, &[4, 90, 88, 89])); // v_sdot8
        spv.extend(spv_inst(Op::Bitcast, &[14, 91, 74])); // ua8
        spv.extend(spv_inst(Op::Bitcast, &[14, 92, 76])); // ub8
        spv.extend(spv_inst(Op::UDot, &[3, 93, 91, 92])); // v_udot8
        spv.extend(spv_inst(Op::Bitcast, &[15, 94, 74])); // a16
        spv.extend(spv_inst(Op::Bitcast, &[15, 95, 76])); // b16
        spv.extend(spv_inst(Op::SDot, &[4, 96, 94, 95])); // v_sdot16
        // Bitcast roundtrips (pack32/unpack16/unpack8), constant shifts, pow2 udiv/umod, OOB load
        spv.extend(spv_inst(Op::Bitcast, &[16, 97, 74])); // u16vec2(va)
        spv.extend(spv_inst(Op::Bitcast, &[3, 98, 97])); // rp16
        spv.extend(spv_inst(Op::Bitcast, &[3, 99, 88])); // rp8
        spv.extend(spv_inst(Op::BitwiseXor, &[3, 100, 98, 99])); // rp16 ^ rp8
        spv.extend(spv_inst(Op::ShiftRightLogical, &[3, 101, 74, 54])); // va >> 4u
        spv.extend(spv_inst(Op::ShiftLeftLogical, &[3, 102, 76, 53])); // vb << 3u
        spv.extend(spv_inst(Op::BitwiseXor, &[3, 103, 101, 102])); // sh
        spv.extend(spv_inst(Op::UDiv, &[3, 104, 74, 64])); // va / 32u
        spv.extend(spv_inst(Op::ShiftLeftLogical, &[3, 105, 104, 58])); // (va / 32u) << 8u
        spv.extend(spv_inst(Op::UMod, &[3, 106, 76, 63])); // vb % 16u
        spv.extend(spv_inst(Op::BitwiseOr, &[3, 107, 105, 106])); // qm
        spv.extend(spv_inst(Op::IAdd, &[3, 108, 72, 66])); // tid + 1000u
        spv.extend(spv_inst(Op::AccessChain, &[23, 109, 30, 50, 108]));
        spv.extend(spv_inst(Op::Load, &[3, 110, 109])); // oob
        // Cast signed outputs to u32 and store 12 elements at out_buf[tid * 12 + 0..11]
        spv.extend(spv_inst(Op::Bitcast, &[3, 111, 80]));
        spv.extend(spv_inst(Op::Bitcast, &[3, 112, 82]));
        spv.extend(spv_inst(Op::Bitcast, &[3, 113, 83]));
        spv.extend(spv_inst(Op::Bitcast, &[3, 114, 87]));
        spv.extend(spv_inst(Op::Bitcast, &[3, 115, 90]));
        spv.extend(spv_inst(Op::Bitcast, &[3, 116, 96]));
        spv.extend(spv_inst(Op::IMul, &[3, 120, 72, 62])); // base = tid * 12
        let vals = [111u32, 81, 112, 113, 114, 115, 93, 116, 100, 103, 107, 110];
        let mut next_id = 121u32;
        for (slot, &val_id) in vals.iter().enumerate() {
            let idx_id = if slot == 0 {
                120
            } else {
                let id = next_id;
                next_id += 1;
                spv.extend(spv_inst(Op::IAdd, &[3, id, 120, 50 + slot as u32]));
                id
            };
            let ptr_id = next_id;
            next_id += 1;
            spv.extend(spv_inst(Op::AccessChain, &[23, ptr_id, 32, 50, idx_id]));
            spv.extend(spv_inst(Op::Store, &[ptr_id, val_id]));
        }
        spv.extend(spv_inst(Op::Return, &[]));
        spv.extend(spv_inst(Op::FunctionEnd, &[]));
        let cs = compile_compute_shader(&spv, "main").expect("compile must succeed");
        let in_a: [u32; 8] = [
            0x8080_8080, // -128 * 4
            0x7F7F_7F7F, // +127 * 4
            0xFFFF_FFFF, // -1 / 255 * 4
            0x0102_0304,
            0x807F_FF01,
            0xDEAD_BEEF,
            0x0000_0000,
            0x1234_5678,
        ];
        let in_b: [u32; 8] = [
            0x8080_8080,
            0x8080_8080,
            0xFFFF_FFFF,
            0xFEDC_BA98,
            0x01FF_7F80,
            0xCAFE_BABE,
            0xFFFF_FFFF,
            0x9ABC_DEF0,
        ];
        let mut out = [0i32; 8 * 12];
        let mut desc = Box::new(DescriptorTable::default());
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: in_a.as_ptr() as *mut u8,
            size: core::mem::size_of_val(&in_a) as u64,
        };
        desc.buffers[0][1] = DescriptorBufferBinding {
            ptr: in_b.as_ptr() as *mut u8,
            size: core::mem::size_of_val(&in_b) as u64,
        };
        desc.buffers[0][2] = DescriptorBufferBinding {
            ptr: out.as_mut_ptr() as *mut u8,
            size: core::mem::size_of_val(&out) as u64,
        };
        let mut ctx = ComputeWaveContext {
            wave_width: 16,
            local_linear_base: 0,
            exec_mask: 0xFF,
            workgroup_id: [0, 0, 0],
            _pad0: 0,
            num_workgroups: [1, 1, 1],
            _pad1: 0,
            local_size: cs.local_size,
            _pad2: 0,
            descriptors: &*desc,
            push_constants: core::ptr::null(),
            push_constants_size: 0,
            resume_phase: 0,
            workgroup_mem: core::ptr::null_mut(),
            workgroup_mem_size: 0,
            spill_stride: 0,
            spill_ptr: core::ptr::null_mut(),
            sg_scratch_write: core::ptr::null_mut(),
            sg_scratch_read: core::ptr::null(),
        };
        unsafe { (cs.entry_fn)(&mut ctx) };

        for tid in 0..8usize {
            let a = in_a[tid];
            let b = in_b[tid];
            let ab = a.to_le_bytes();
            let bb = b.to_le_bytes();
            let exp_sdot: i32 = (0..4).map(|i| (ab[i] as i8 as i32) * (bb[i] as i8 as i32)).sum();
            let exp_udot: u32 = (0..4).map(|i| (ab[i] as u32) * (bb[i] as u32)).sum();
            let exp_sudot: i32 = (0..4).map(|i| (ab[i] as i8 as i32) * (bb[i] as i32)).sum();
            let exp_usdot: i32 = (0..4).map(|i| (ab[i] as i32) * (bb[i] as i8 as i32)).sum();
            let exp_acc = (tid as i32) * 100 + exp_sdot + exp_sudot;
            let a16 = [a as u16 as i16 as i32, (a >> 16) as u16 as i16 as i32];
            let b16 = [b as u16 as i16 as i32, (b >> 16) as u16 as i16 as i32];
            let exp_sdot16 = a16[0].wrapping_mul(b16[0]).wrapping_add(a16[1].wrapping_mul(b16[1]));
            let exp_sh = (a >> 4) ^ (b << 3);
            let exp_qm = ((a / 32) << 8) | (b % 16);

            let base = tid * 12;
            assert_eq!(out[base + 0], exp_sdot, "sdot tid={tid}");
            assert_eq!(out[base + 1], exp_udot as i32, "udot tid={tid}");
            assert_eq!(out[base + 2], exp_sudot, "sudot tid={tid}");
            assert_eq!(out[base + 3], exp_usdot, "usdot tid={tid}");
            assert_eq!(out[base + 4], exp_acc, "acc tid={tid}");
            assert_eq!(out[base + 5], exp_sdot, "v_sdot8 tid={tid}");
            assert_eq!(out[base + 6], exp_udot as i32, "v_udot8 tid={tid}");
            assert_eq!(out[base + 7], exp_sdot16, "v_sdot16 tid={tid}");
            assert_eq!(out[base + 8], 0, "pack32 roundtrip xor tid={tid}");
            assert_eq!(out[base + 9], exp_sh as i32, "const shift tid={tid}");
            assert_eq!(out[base + 10], exp_qm as i32, "pow2 udiv/umod tid={tid}");
            assert_eq!(out[base + 11], 0, "oob branchless load tid={tid}");
        }
    }

    #[test]
    fn simd_load_fast_paths_and_partial_oob_accuracy() {
        let spv = compile_glsl(
            "comp",
            r#"
            #version 450
            #extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
            #extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
            #extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
            #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
            #extension GL_EXT_shader_16bit_storage : require
            #extension GL_EXT_shader_8bit_storage : require
            layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;
            layout(set = 0, binding = 0) readonly buffer B32 { int32_t d32[]; };
            layout(set = 0, binding = 1) readonly buffer B16 { uint16_t d16[]; };
            layout(set = 0, binding = 2) readonly buffer BF16 { f16vec2 df16[]; };
            layout(set = 0, binding = 3) readonly buffer B8 { int8_t d8[]; };
            layout(set = 0, binding = 4) readonly buffer BNull { int32_t dnull[]; };
            layout(set = 0, binding = 5) writeonly buffer Out { int32_t out_buf[]; };
            void main() {
                uint tid = gl_GlobalInvocationID.x;
                // 1. Contiguous I32 in-bounds (0..3) and partial OOB tail (size = 12 -> lane 3 OOB)
                int32_t v32_fast = d32[tid];
                int32_t v32_tail = d32[tid + 1u]; // lanes 0,1,2 in-bounds (4,8,12); lane 3 at 16 OOB
                // 2. Stride-4 U16 in-bounds (offsets 0,4,8,12) and boundary (offsets 2,6,10,14 on 16B buf)
                uint32_t v16_lo = uint32_t(d16[tid * 2u]);
                uint32_t v16_hi = uint32_t(d16[tid * 2u + 1u]); // o0+16 == 18 > 16 -> exact fallback
                // 3. Uniform f16vec2 in-bounds (index 0) and half-OOB (6B buf, index 1 -> .x ok, .y OOB)
                vec2 f2_ok = vec2(df16[0]);
                vec2 f2_half = vec2(df16[1]);
                // 4. Contiguous I8 in-bounds (0..3) and partial OOB tail (size = 6 -> lanes 2,3 OOB)
                int32_t v8_fast = int32_t(d8[tid]);
                int32_t v8_tail = int32_t(d8[tid + 4u]);
                // 5. Null/unbound buffer must safely yield 0
                int32_t v_null = dnull[tid];

                uint base = tid * 11u;
                out_buf[base + 0u] = v32_fast;
                out_buf[base + 1u] = v32_tail;
                out_buf[base + 2u] = int32_t(v16_lo);
                out_buf[base + 3u] = int32_t(v16_hi);
                out_buf[base + 4u] = floatBitsToInt(f2_ok.x);
                out_buf[base + 5u] = floatBitsToInt(f2_ok.y);
                out_buf[base + 6u] = floatBitsToInt(f2_half.x);
                out_buf[base + 7u] = floatBitsToInt(f2_half.y);
                out_buf[base + 8u] = v8_fast;
                out_buf[base + 9u] = v8_tail;
                out_buf[base + 10u] = v_null;
            }
            "#,
        );
        let cs = compile_compute_shader(&spv, "main").expect("compile must succeed");
        let b32: [i32; 4] = [10, 20, 30, 40];
        let b16: [u16; 8] = [0x1111, 0x2222, 0x3333, 0x4444, 0x5555, 0x6666, 0x7777, 0x8888];
        // f16: 1.0=0x3C00, -2.5=0xC100, 3.0=0x4200 (6 bytes total -> index 1 has .x=3.0, .y OOB!)
        let bf16: [u16; 3] = [0x3C00, 0xC100, 0x4200];
        let b8: [i8; 6] = [-128, -1, 42, 127, -5, 9];
        let mut out = [0i32; 4 * 11];
        let mut desc = Box::new(DescriptorTable::default());
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: b32.as_ptr() as *mut u8,
            size: core::mem::size_of_val(&b32) as u64,
        };
        desc.buffers[0][1] = DescriptorBufferBinding {
            ptr: b16.as_ptr() as *mut u8,
            size: core::mem::size_of_val(&b16) as u64,
        };
        desc.buffers[0][2] = DescriptorBufferBinding {
            ptr: bf16.as_ptr() as *mut u8,
            size: core::mem::size_of_val(&bf16) as u64,
        };
        desc.buffers[0][3] = DescriptorBufferBinding {
            ptr: b8.as_ptr() as *mut u8,
            size: core::mem::size_of_val(&b8) as u64,
        };
        // Binding 4 intentionally left null with bogus non-zero size to test null-size folding!
        desc.buffers[0][4] = DescriptorBufferBinding {
            ptr: core::ptr::null_mut(),
            size: 1024,
        };
        desc.buffers[0][5] = DescriptorBufferBinding {
            ptr: out.as_mut_ptr() as *mut u8,
            size: core::mem::size_of_val(&out) as u64,
        };
        let mut ctx = ComputeWaveContext {
            wave_width: 4,
            local_linear_base: 0,
            exec_mask: 0xF,
            workgroup_id: [0, 0, 0],
            _pad0: 0,
            num_workgroups: [1, 1, 1],
            _pad1: 0,
            local_size: cs.local_size,
            _pad2: 0,
            descriptors: &*desc,
            push_constants: core::ptr::null(),
            push_constants_size: 0,
            resume_phase: 0,
            workgroup_mem: core::ptr::null_mut(),
            workgroup_mem_size: 0,
            spill_stride: 0,
            spill_ptr: core::ptr::null_mut(),
            sg_scratch_write: core::ptr::null_mut(),
            sg_scratch_read: core::ptr::null(),
        };
        unsafe { (cs.entry_fn)(&mut ctx) };

        for tid in 0..4usize {
            let base = tid * 11;
            assert_eq!(out[base + 0], b32[tid], "v32_fast tid={tid}");
            assert_eq!(
                out[base + 1],
                if tid < 3 { b32[tid + 1] } else { 0 },
                "v32_tail tid={tid}"
            );
            assert_eq!(out[base + 2], b16[tid * 2] as i32, "v16_lo tid={tid}");
            assert_eq!(out[base + 3], b16[tid * 2 + 1] as i32, "v16_hi tid={tid}");
            assert_eq!(f32::from_bits(out[base + 4] as u32), 1.0, "f2_ok.x tid={tid}");
            assert_eq!(f32::from_bits(out[base + 5] as u32), -2.5, "f2_ok.y tid={tid}");
            assert_eq!(f32::from_bits(out[base + 6] as u32), 3.0, "f2_half.x tid={tid}");
            assert_eq!(f32::from_bits(out[base + 7] as u32), 0.0, "f2_half.y tid={tid}");
            assert_eq!(out[base + 8], b8[tid] as i32, "v8_fast tid={tid}");
            assert_eq!(
                out[base + 9],
                if tid < 2 { b8[tid + 4] as i32 } else { 0 },
                "v8_tail tid={tid}"
            );
            assert_eq!(out[base + 10], 0, "v_null tid={tid}");
        }
    }

    #[test]
    fn simd_dot_accsat_overflow_and_f16_snan_preserve() {
        let spv = compile_glsl(
            "comp",
            r#"
            #version 450
            #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
            #extension GL_EXT_shader_16bit_storage : require
            #extension GL_KHR_shader_subgroup_ballot : require
            #extension GL_EXT_shader_subgroup_extended_types_float16 : require
            layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;
            layout(set = 0, binding = 0) readonly buffer InH { float16_t h_in[]; };
            layout(set = 0, binding = 1) writeonly buffer OutH { float16_t h_out[]; };
            void main() {
                uint tid = gl_GlobalInvocationID.x;
                // Exercise f16 sNaN preservation across load -> subgroupBroadcast -> store
                float16_t hv = subgroupBroadcast(h_in[tid], tid);
                h_out[tid] = hv;
            }
            "#,
        );
        let cs = compile_compute_shader(&spv, "main").expect("compile must succeed");
        // Include signaling NaNs (bit 9 == 0: 0x7DAB, 0xFCEE, 0x7C01) and quiet NaN (0x7E55)
        let h_in: [u16; 4] = [0x7DAB, 0xFCEE, 0x7C01, 0x7E55];
        let mut h_out = [0u16; 4];
        let mut desc = Box::new(DescriptorTable::default());
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: h_in.as_ptr() as *mut u8,
            size: core::mem::size_of_val(&h_in) as u64,
        };
        desc.buffers[0][1] = DescriptorBufferBinding {
            ptr: h_out.as_mut_ptr() as *mut u8,
            size: core::mem::size_of_val(&h_out) as u64,
        };
        let mut ctx = ComputeWaveContext {
            wave_width: 4,
            local_linear_base: 0,
            exec_mask: 0xF,
            workgroup_id: [0, 0, 0],
            _pad0: 0,
            num_workgroups: [1, 1, 1],
            _pad1: 0,
            local_size: cs.local_size,
            _pad2: 0,
            descriptors: &*desc,
            push_constants: core::ptr::null(),
            push_constants_size: 0,
            resume_phase: 0,
            workgroup_mem: core::ptr::null_mut(),
            workgroup_mem_size: 0,
            spill_stride: 0,
            spill_ptr: core::ptr::null_mut(),
            sg_scratch_write: core::ptr::null_mut(),
            sg_scratch_read: core::ptr::null(),
        };
        unsafe { (cs.entry_fn)(&mut ctx) };
        assert_eq!(h_out, h_in, "f16 sNaN payloads must round-trip bit-exact");

        // Directly test raw SPIR-V OpSDotAccSat, OpUDotAccSat, OpSUDotAccSat saturation!
        let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 128, 0];
        w.extend(spv_inst(Op::Capability, &[1])); // Shader
        w.extend(spv_inst(Op::Capability, &[6018])); // DotProductInput4x8BitPacked
        w.extend(spv_inst(Op::Capability, &[6019])); // DotProduct
        w.extend(spv_inst(Op::MemoryModel, &[0, 1]));
        w.extend(spv_inst(Op::EntryPoint, &[5, 10, 0x6E69_616D, 0, 30, 31, 32, 33, 40]));
        w.extend(spv_inst(Op::ExecutionMode, &[10, 17, 4, 1, 1]));
        w.extend(spv_inst(Op::Decorate, &[20, 2])); // Block
        w.extend(spv_inst(Op::Decorate, &[21, 6, 4])); // ArrayStride 4
        w.extend(spv_inst(Op::MemberDecorate, &[20, 0, 35, 0])); // Offset 0
        w.extend(spv_inst(Op::Decorate, &[30, 34, 0])); // DescriptorSet 0
        w.extend(spv_inst(Op::Decorate, &[30, 33, 0])); // Binding 0
        w.extend(spv_inst(Op::Decorate, &[31, 34, 0]));
        w.extend(spv_inst(Op::Decorate, &[31, 33, 1]));
        w.extend(spv_inst(Op::Decorate, &[32, 34, 0]));
        w.extend(spv_inst(Op::Decorate, &[32, 33, 2]));
        w.extend(spv_inst(Op::Decorate, &[33, 34, 0]));
        w.extend(spv_inst(Op::Decorate, &[33, 33, 3]));
        w.extend(spv_inst(Op::Decorate, &[40, 11, 28])); // BuiltIn GlobalInvocationId
        w.extend(spv_inst(Op::TypeVoid, &[1]));
        w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        w.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
        w.extend(spv_inst(Op::TypeInt, &[4, 32, 1])); // i32
        w.extend(spv_inst(Op::TypeVector, &[5, 3, 3])); // uvec3
        w.extend(spv_inst(Op::TypePointer, &[6, StorageClass::Input as u32, 5]));
        w.extend(spv_inst(Op::TypePointer, &[7, StorageClass::Input as u32, 3]));
        w.extend(spv_inst(Op::TypeRuntimeArray, &[21, 3]));
        w.extend(spv_inst(Op::TypeStruct, &[20, 21]));
        w.extend(spv_inst(Op::TypePointer, &[22, StorageClass::StorageBuffer as u32, 20]));
        w.extend(spv_inst(Op::TypePointer, &[23, StorageClass::StorageBuffer as u32, 3]));
        w.extend(spv_inst(Op::Constant, &[3, 50, 0]));
        w.extend(spv_inst(Op::Constant, &[3, 51, 3]));
        w.extend(spv_inst(Op::Constant, &[3, 52, 1]));
        w.extend(spv_inst(Op::Constant, &[3, 53, 2]));
        w.extend(spv_inst(Op::Variable, &[22, 30, StorageClass::StorageBuffer as u32]));
        w.extend(spv_inst(Op::Variable, &[22, 31, StorageClass::StorageBuffer as u32]));
        w.extend(spv_inst(Op::Variable, &[22, 32, StorageClass::StorageBuffer as u32]));
        w.extend(spv_inst(Op::Variable, &[22, 33, StorageClass::StorageBuffer as u32]));
        w.extend(spv_inst(Op::Variable, &[6, 40, StorageClass::Input as u32]));
        w.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
        w.extend(spv_inst(Op::Label, &[60]));
        w.extend(spv_inst(Op::AccessChain, &[7, 61, 40, 50]));
        w.extend(spv_inst(Op::Load, &[3, 62, 61])); // tid
        w.extend(spv_inst(Op::AccessChain, &[23, 63, 30, 50, 62]));
        w.extend(spv_inst(Op::Load, &[3, 64, 63])); // a
        w.extend(spv_inst(Op::AccessChain, &[23, 65, 31, 50, 62]));
        w.extend(spv_inst(Op::Load, &[3, 66, 65])); // b
        w.extend(spv_inst(Op::AccessChain, &[23, 67, 32, 50, 62]));
        w.extend(spv_inst(Op::Load, &[3, 68, 67])); // acc
        w.extend(spv_inst(Op::Bitcast, &[4, 69, 68])); // acc as i32
        w.extend(spv_inst(Op::SDotAccSat, &[4, 70, 64, 66, 69, 0])); // PackedVectorFormat4x8Bit=0
        w.extend(spv_inst(Op::UDotAccSat, &[3, 71, 64, 66, 68, 0]));
        w.extend(spv_inst(Op::SUDotAccSat, &[4, 72, 64, 66, 69, 0]));
        w.extend(spv_inst(Op::Bitcast, &[3, 73, 70]));
        w.extend(spv_inst(Op::Bitcast, &[3, 74, 72]));
        w.extend(spv_inst(Op::IMul, &[3, 75, 62, 51])); // tid * 3
        w.extend(spv_inst(Op::IAdd, &[3, 76, 75, 52])); // tid * 3 + 1
        w.extend(spv_inst(Op::IAdd, &[3, 77, 75, 53])); // tid * 3 + 2
        w.extend(spv_inst(Op::AccessChain, &[23, 78, 33, 50, 75]));
        w.extend(spv_inst(Op::Store, &[78, 73]));
        w.extend(spv_inst(Op::AccessChain, &[23, 79, 33, 50, 76]));
        w.extend(spv_inst(Op::Store, &[79, 71]));
        w.extend(spv_inst(Op::AccessChain, &[23, 80, 33, 50, 77]));
        w.extend(spv_inst(Op::Store, &[80, 74]));
        w.extend(spv_inst(Op::Return, &[]));
        w.extend(spv_inst(Op::FunctionEnd, &[]));

        let cs_sat = compile_compute_shader(&w, "main").expect("DotAccSat SPV must compile");
        let sat_a: [u32; 4] = [0x7F7F_7F7F, 0x8080_8080, 0xFFFF_FFFF, 0x8080_8080];
        let sat_b: [u32; 4] = [0x7F7F_7F7F, 0x7F7F_7F7F, 0xFFFF_FFFF, 0xFFFF_FFFF];
        let sat_acc: [u32; 4] = [
            (i32::MAX - 10) as u32, // SDot +64516 -> clamp i32::MAX
            (i32::MIN + 10) as u32, // SDot -65024 -> clamp i32::MIN
            u32::MAX - 10,          // UDot +260100 -> clamp u32::MAX
            (i32::MIN + 100) as u32, // SUDot -130560 -> clamp i32::MIN
        ];
        let mut sat_out = [0u32; 12];
        let mut desc2 = Box::new(DescriptorTable::default());
        desc2.buffers[0][0] = DescriptorBufferBinding {
            ptr: sat_a.as_ptr() as *mut u8,
            size: core::mem::size_of_val(&sat_a) as u64,
        };
        desc2.buffers[0][1] = DescriptorBufferBinding {
            ptr: sat_b.as_ptr() as *mut u8,
            size: core::mem::size_of_val(&sat_b) as u64,
        };
        desc2.buffers[0][2] = DescriptorBufferBinding {
            ptr: sat_acc.as_ptr() as *mut u8,
            size: core::mem::size_of_val(&sat_acc) as u64,
        };
        desc2.buffers[0][3] = DescriptorBufferBinding {
            ptr: sat_out.as_mut_ptr() as *mut u8,
            size: core::mem::size_of_val(&sat_out) as u64,
        };
        let mut ctx2 = ComputeWaveContext {
            wave_width: 4,
            local_linear_base: 0,
            exec_mask: 0xF,
            workgroup_id: [0, 0, 0],
            _pad0: 0,
            num_workgroups: [1, 1, 1],
            _pad1: 0,
            local_size: cs_sat.local_size,
            _pad2: 0,
            descriptors: &*desc2,
            push_constants: core::ptr::null(),
            push_constants_size: 0,
            resume_phase: 0,
            workgroup_mem: core::ptr::null_mut(),
            workgroup_mem_size: 0,
            spill_stride: 0,
            spill_ptr: core::ptr::null_mut(),
            sg_scratch_write: core::ptr::null_mut(),
            sg_scratch_read: core::ptr::null(),
        };
        unsafe { (cs_sat.entry_fn)(&mut ctx2) };
        for i in 0..4usize {
            let ab = sat_a[i].to_le_bytes();
            let bb = sat_b[i].to_le_bytes();
            let sdot: i64 = (0..4).map(|k| (ab[k] as i8 as i64) * (bb[k] as i8 as i64)).sum();
            let udot: u64 = (0..4).map(|k| (ab[k] as u64) * (bb[k] as u64)).sum();
            let sudot: i64 = (0..4).map(|k| (ab[k] as i8 as i64) * (bb[k] as i64)).sum();
            let exp_s = (sat_acc[i] as i32 as i64 + sdot).clamp(i32::MIN as i64, i32::MAX as i64) as i32 as u32;
            let exp_u = (sat_acc[i] as u64 + udot).min(u32::MAX as u64) as u32;
            let exp_su = (sat_acc[i] as i32 as i64 + sudot).clamp(i32::MIN as i64, i32::MAX as i64) as i32 as u32;
            assert_eq!(sat_out[i * 3 + 0], exp_s, "SDotAccSat lane {i}");
            assert_eq!(sat_out[i * 3 + 1], exp_u, "UDotAccSat lane {i}");
            assert_eq!(sat_out[i * 3 + 2], exp_su, "SUDotAccSat lane {i}");
        }
    }

    #[test]
    fn variable_subgroup_sizes_4_8_16_32_64_and_divergent_cf() {
        use crate::runtime::{SubgroupScratch, SG_PHASE_BIT};

        let glsl = r#"
            #version 450
            #extension GL_KHR_shader_subgroup_basic : require
            #extension GL_KHR_shader_subgroup_vote : require
            #extension GL_KHR_shader_subgroup_arithmetic : require
            #extension GL_KHR_shader_subgroup_ballot : require
            #extension GL_KHR_shader_subgroup_shuffle : require
            #extension GL_KHR_shader_subgroup_shuffle_relative : require
            #extension GL_KHR_shader_subgroup_clustered : require
            #extension GL_KHR_shader_subgroup_quad : require
            layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
            layout(set = 0, binding = 0) buffer OutBuf { uint out_data[]; };
            shared uint sg_sums[32];

            void main() {
                uint tid = gl_LocalInvocationIndex;
                uint sg_sz = gl_SubgroupSize;
                uint sg_id = gl_SubgroupID;
                uint lid   = gl_SubgroupInvocationID;
                uint n_sg  = gl_NumSubgroups;

                // 1. Reductions, scans, clustered reduce, broadcast, shuffle, ballot, vote
                uint sum_v  = subgroupAdd(lid + 1u);
                uint inc_v  = subgroupInclusiveAdd(1u);
                uint exc_v  = subgroupExclusiveAdd(lid);
                uint bcast  = subgroupBroadcast(tid + 100u, sg_sz - 1u);
                uint shuf_x = subgroupShuffleXor(lid, sg_sz - 1u);
                uint shuf_u = subgroupShuffleUp(lid + 10u, 1u);
                uint shuf_d = subgroupShuffleDown(lid + 10u, 1u);
                uvec4 bal   = subgroupBallot((lid & 1u) == 0u);
                uint bcnt   = subgroupBallotBitCount(bal);
                uint binc   = subgroupBallotInclusiveBitCount(bal);
                uint bexc   = subgroupBallotExclusiveBitCount(bal);
                uint flsb   = subgroupBallotFindLSB(bal);
                uint fmsb   = subgroupBallotFindMSB(bal);
                uint invb   = subgroupInverseBallot(bal) ? 1u : 0u;
                uint all_ok = subgroupAll(lid < sg_sz) ? 1u : 0u;
                uint any_ok = subgroupAny(lid == sg_sz - 1u) ? 1u : 0u;
                uint aeq_ok = subgroupAllEqual(sg_id) ? 1u : 0u;
                uint aeq_no = subgroupAllEqual(lid) ? 1u : 0u;
                uint elec   = subgroupElect() ? 1u : 0u;
                uint qswap  = subgroupQuadSwapHorizontal(lid);
                uint c4     = subgroupClusteredAdd(1u, 4u);
                uint c8     = (sg_sz >= 8u) ? subgroupClusteredAdd(1u, 8u) : c4;

                // 2. Divergent if/else crossing SIMD4 strip boundary (lanes 0..3 vs 4..G-1)
                uint div_if = 0u;
                if (lid < 4u) {
                    div_if = subgroupAdd(10u);
                } else {
                    div_if = subgroupAdd(3u);
                }

                // 3. Divergent loop crossing SIMD4 strip boundary (lanes 0..3 run 5 iters, 4..G-1 run 2 iters)
                uint div_loop = 0u;
                uint iters = (lid < 4u) ? 5u : 2u;
                for (uint i = 0u; i < iters; i++) {
                    div_loop += subgroupAdd(1u);
                }

                // 4. Mix subgroup ops + workgroup barrier via LDS
                if (subgroupElect()) {
                    sg_sums[sg_id] = sum_v;
                }
                barrier();
                uint wg_total = 0u;
                for (uint s = 0u; s < n_sg; s++) {
                    wg_total += sg_sums[s];
                }
                uint post_bar_bcast = subgroupBroadcastFirst(wg_total + sg_id);

                // 5. Subgroup mask builtins (lo + hi words for G=64)
                uint eq_ok = ((gl_SubgroupEqMask.x | gl_SubgroupEqMask.y) != 0u) ? 1u : 0u;
                uint gt_cnt = bitCount(gl_SubgroupGtMask.x) + bitCount(gl_SubgroupGtMask.y);
                uint lt_cnt = bitCount(gl_SubgroupLtMask.x) + bitCount(gl_SubgroupLtMask.y);

                uint base = tid * 28u;
                out_data[base + 0u]  = sg_sz;
                out_data[base + 1u]  = sg_id;
                out_data[base + 2u]  = lid;
                out_data[base + 3u]  = n_sg;
                out_data[base + 4u]  = sum_v;
                out_data[base + 5u]  = inc_v;
                out_data[base + 6u]  = exc_v;
                out_data[base + 7u]  = bcast;
                out_data[base + 8u]  = shuf_x;
                out_data[base + 9u]  = shuf_u;
                out_data[base + 10u] = shuf_d;
                out_data[base + 11u] = bcnt;
                out_data[base + 12u] = binc;
                out_data[base + 13u] = bexc;
                out_data[base + 14u] = flsb;
                out_data[base + 15u] = fmsb;
                out_data[base + 16u] = invb;
                out_data[base + 17u] = all_ok | (any_ok << 1) | (aeq_ok << 2) | (aeq_no << 3) | (elec << 4);
                out_data[base + 18u] = qswap;
                out_data[base + 19u] = c4;
                out_data[base + 20u] = c8;
                out_data[base + 21u] = div_if;
                out_data[base + 22u] = div_loop;
                out_data[base + 23u] = post_bar_bcast;
                out_data[base + 24u] = eq_ok;
                out_data[base + 25u] = gt_cnt;
                out_data[base + 26u] = lt_cnt;
                out_data[base + 27u] = bal.x ^ bal.y;
            }
        "#;
        let spv = compile_glsl("comp", glsl);

        for &sg_size in &[4u32, 8, 16, 32, 64] {
            let cs = compile_compute_shader_with_subgroup_size(
                &spv,
                "main",
                &HashMap::new(),
                &[],
                sg_size,
            )
            .unwrap_or_else(|e| panic!("compile subgroup_size={sg_size} failed: {e:?}"));
            assert_eq!(cs.subgroup_size, sg_size);
            assert_eq!(cs.has_cross_strip_subgroup_ops, sg_size > 4);
            assert!(cs.has_control_barrier);

            let wg_inv = 64u32;
            let mut out = vec![0u32; (wg_inv * 28) as usize];
            let mut desc = Box::new(DescriptorTable::default());
            desc.buffers[0][0] = DescriptorBufferBinding {
                ptr: out.as_mut_ptr() as *mut u8,
                size: (out.len() * 4) as u64,
            };
            let mut lds = vec![0u8; 4096];
            let mut spill = vec![0u8; 16 * cs.spill_frame_bytes.max(16)];
            let mut sg_scratch = [
                SubgroupScratch::new_zeroed_box(),
                SubgroupScratch::new_zeroed_box(),
            ];
            let sg_ptrs = [
                sg_scratch[0].as_mut() as *mut SubgroupScratch,
                sg_scratch[1].as_mut() as *mut SubgroupScratch,
            ];

            // Run the exact same per-subgroup + workgroup barrier stepper as compute_rt.rs!
            let num_sgs = (wg_inv / sg_size) as usize;
            let mut sg_phases = [0u32; 16];
            loop {
                let mut any_wg = 0u32;
                for sg in 0..num_sgs {
                    let sg_base = (sg as u32) * sg_size;
                    let exec_mask = if sg_size == 64 { u64::MAX } else { (1u64 << sg_size) - 1 };
                    let mut sg_buf = 0usize;
                    loop {
                        let mut ctx = ComputeWaveContext {
                            wave_width: sg_size,
                            local_linear_base: sg_base,
                            exec_mask,
                            workgroup_id: [0, 0, 0],
                            _pad0: 0,
                            num_workgroups: [1, 1, 1],
                            _pad1: 0,
                            local_size: cs.local_size,
                            _pad2: 0,
                            descriptors: &*desc,
                            push_constants: core::ptr::null(),
                            push_constants_size: 0,
                            resume_phase: sg_phases[sg],
                            workgroup_mem: lds.as_mut_ptr(),
                            workgroup_mem_size: lds.len() as u32,
                            spill_stride: cs.spill_frame_bytes as u32,
                            spill_ptr: unsafe {
                                spill.as_mut_ptr().add(((sg_base / 4) as usize) * cs.spill_frame_bytes)
                            },
                            sg_scratch_write: sg_ptrs[sg_buf],
                            sg_scratch_read: sg_ptrs[sg_buf ^ 1] as *const SubgroupScratch,
                        };
                        let yielded = unsafe { (cs.entry_fn)(&mut ctx) };
                        sg_phases[sg] = yielded;
                        if (yielded & SG_PHASE_BIT) != 0 {
                            sg_buf ^= 1;
                            continue;
                        }
                        if yielded != 0 {
                            any_wg = yielded;
                        }
                        break;
                    }
                }
                if any_wg == 0 {
                    break;
                }
            }

            let exp_sum = sg_size * (sg_size + 1) / 2;
            let exp_wg_total = exp_sum * (wg_inv / sg_size);
            for tid in 0..wg_inv {
                let b = (tid * 28) as usize;
                let sg_id = tid / sg_size;
                let lid = tid % sg_size;
                assert_eq!(out[b + 0], sg_size, "G={sg_size} tid={tid} sg_sz");
                assert_eq!(out[b + 1], sg_id, "G={sg_size} tid={tid} sg_id");
                assert_eq!(out[b + 2], lid, "G={sg_size} tid={tid} lid");
                assert_eq!(out[b + 3], wg_inv / sg_size, "G={sg_size} tid={tid} n_sg");
                assert_eq!(out[b + 4], exp_sum, "G={sg_size} tid={tid} subgroupAdd");
                assert_eq!(out[b + 5], lid + 1, "G={sg_size} tid={tid} inclusiveAdd");
                assert_eq!(out[b + 6], lid * lid.saturating_sub(1) / 2, "G={sg_size} tid={tid} exclusiveAdd");
                assert_eq!(out[b + 7], sg_id * sg_size + (sg_size - 1) + 100, "G={sg_size} tid={tid} broadcast");
                assert_eq!(out[b + 8], lid ^ (sg_size - 1), "G={sg_size} tid={tid} shuffleXor");
                if lid > 0 {
                    assert_eq!(out[b + 9], lid - 1 + 10, "G={sg_size} tid={tid} shuffleUp");
                }
                if lid + 1 < sg_size {
                    assert_eq!(out[b + 10], lid + 1 + 10, "G={sg_size} tid={tid} shuffleDown");
                }
                assert_eq!(out[b + 11], sg_size / 2, "G={sg_size} tid={tid} ballotBitCount");
                assert_eq!(out[b + 12], (lid / 2) + 1, "G={sg_size} tid={tid} ballotIncCount");
                assert_eq!(out[b + 13], (lid + 1) / 2, "G={sg_size} tid={tid} ballotExcCount");
                assert_eq!(out[b + 14], 0, "G={sg_size} tid={tid} findLSB");
                assert_eq!(out[b + 15], sg_size - 2, "G={sg_size} tid={tid} findMSB");
                assert_eq!(out[b + 16], u32::from((lid & 1) == 0), "G={sg_size} tid={tid} inverseBallot");
                let exp_flags = 1 | (1 << 1) | (1 << 2) | (u32::from(lid == 0) << 4);
                assert_eq!(out[b + 17], exp_flags, "G={sg_size} tid={tid} vote/elect flags");
                assert_eq!(out[b + 18], lid ^ 1, "G={sg_size} tid={tid} quadSwapH");
                assert_eq!(out[b + 19], 4, "G={sg_size} tid={tid} clustered4");
                assert_eq!(out[b + 20], if sg_size >= 8 { 8 } else { 4 }, "G={sg_size} tid={tid} clustered8");
                let exp_div_if = if lid < 4 { 40 } else { (sg_size - 4) * 3 };
                assert_eq!(out[b + 21], exp_div_if, "G={sg_size} tid={tid} divergent if/else");
                let exp_div_loop = if lid < 4 {
                    2 * sg_size + 3 * 4
                } else {
                    2 * sg_size
                };
                assert_eq!(out[b + 22], exp_div_loop, "G={sg_size} tid={tid} divergent loop");
                assert_eq!(out[b + 23], exp_wg_total + sg_id, "G={sg_size} tid={tid} post-barrier bcastFirst");
                assert_eq!(out[b + 24], 1, "G={sg_size} tid={tid} eqMask");
                assert_eq!(out[b + 25], sg_size - 1 - lid, "G={sg_size} tid={tid} gtMask count");
                assert_eq!(out[b + 26], lid, "G={sg_size} tid={tid} ltMask count");
            }
        }
    }

    #[test]
    fn subgroup_16_spirv_opt_divergent_loop_and_temp_array() {
        // Regression test: an inlined helper with early `return` inside an `if`
        // lowers under `spirv-opt -O` to an `OpSwitch %uint_0` whose inner
        // `OpSelectionMerge` branches straight to the enclosing switch merge block
        // (bypassing its own merge block). `region_has_subgroup_sync` must respect
        // enclosing structured CF boundaries so it never escapes into a later
        // `subgroupAdd` and inserts spurious subgroup yields inside divergent loops.
        let glsl = r#"
        #version 450
        #extension GL_KHR_shader_subgroup_basic : require
        #extension GL_KHR_shader_subgroup_arithmetic : require
        layout(local_size_x_id = 0, local_size_y = 1, local_size_z = 1) in;
        layout(constant_id = 0) const uint BLOCK_SIZE = 32;
        layout(constant_id = 1) const uint NUM_ROWS = 1;
        layout(constant_id = 2) const uint NUM_COLS = 1;
        layout(constant_id = 3) const bool ALT_PATH = false;
        layout(set = 0, binding = 0) writeonly buffer Out { float out_buf[]; };
        layout(push_constant) uniform PC { uint nblocks; uint stride_d; } p;

        float temp[NUM_COLS][NUM_ROWS];

        float helper_val(uint nrow, uint j, uint i) {
            if (ALT_PATH) {
                return -999.0;
            }
            return float(nrow + 1) * float(j + 1) + float(i * 10);
        }

        void reduce_result(inout float t[NUM_COLS][NUM_ROWS], uint first_row, uint num_rows, uint tid) {
            for (uint j = 0; j < NUM_COLS; ++j) {
                for (uint n = 0; n < num_rows; ++n) {
                    t[j][n] = subgroupAdd(t[j][n]);
                }
            }
            if (tid < num_rows) {
                float val = 0.0;
                for (uint jj = 0; jj < NUM_COLS; ++jj) {
                    for (uint nn = 0; nn < NUM_ROWS; ++nn) {
                        if (jj * NUM_ROWS + nn == tid) val = t[jj][nn];
                    }
                }
                out_buf[first_row + tid] = val;
            }
        }

        void compute_outputs(uint first_row, uint num_rows) {
            uint tid = gl_LocalInvocationID.x;
            for (uint j = 0; j < NUM_COLS; ++j)
                for (uint n = 0; n < NUM_ROWS; ++n)
                    temp[j][n] = 0.0;
            for (uint nrow = 0; nrow < num_rows; ++nrow) {
                for (uint jcol = 0; jcol < NUM_COLS; ++jcol) {
                    for (uint i = tid / 8; i < p.nblocks; i += gl_WorkGroupSize.x / 8) {
                        for (uint j = tid % 8; j < 4; j += 8) {
                            temp[jcol][nrow] += helper_val(nrow, j, i);
                        }
                    }
                }
            }
            reduce_result(temp, first_row, num_rows, tid);
        }

        void main() {
            uint first_row = NUM_ROWS * gl_WorkGroupID.x;
            if (first_row + NUM_ROWS <= p.stride_d) {
                compute_outputs(first_row, NUM_ROWS);
            } else {
                if (first_row >= p.stride_d) return;
                compute_outputs(first_row, p.stride_d - first_row);
            }
        }
        "#;
        let raw_spv = compile_glsl("comp", glsl);
        let mut variants: Vec<(&str, Vec<u32>)> = vec![("raw", raw_spv.clone())];
        if Command::new("spirv-opt").arg("--version").output().is_ok() {
            let tmp_in = format!("/tmp/vrooom_sg_opt_in_{}.spv", std::process::id());
            let tmp_out = format!("/tmp/vrooom_sg_opt_out_{}.spv", std::process::id());
            let bytes_in: Vec<u8> = raw_spv.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(&tmp_in, &bytes_in).unwrap();
            let st = Command::new("spirv-opt")
                .args(["-O", &tmp_in, "-o", &tmp_out])
                .status()
                .expect("spirv-opt failed");
            assert!(st.success());
            let opt_bytes = std::fs::read(&tmp_out).unwrap();
            let _ = std::fs::remove_file(&tmp_in);
            let _ = std::fs::remove_file(&tmp_out);
            let opt_spv: Vec<u32> = opt_bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            variants.push(("opt", opt_spv));
        }

        let mut specs = HashMap::new();
        specs.insert(0u32, 16u64);
        specs.insert(1u32, 4u64);
        specs.insert(2u32, 1u64);

        for (label, spv) in &variants {
            let cs = compile_compute_shader_with_subgroup_size(spv, "main", &specs, &[], 16)
                .unwrap_or_else(|e| panic!("{label} compile failed: {e:?}"));
            for &nblocks in &[1u32, 4u32] {
                let mut out = vec![-999.0f32; 4];
                let mut desc = Box::new(DescriptorTable::default());
                desc.buffers[0][0] = DescriptorBufferBinding {
                    ptr: out.as_mut_ptr() as *mut u8,
                    size: (out.len() * 4) as u64,
                };
                let pc: [u32; 2] = [nblocks, 16];
                let mut lds = vec![0u8; 4096];
                let mut spill = vec![0u8; 4 * cs.spill_frame_bytes.max(16)];
                let mut sg_scratch = [
                    SubgroupScratch::new_zeroed_box(),
                    SubgroupScratch::new_zeroed_box(),
                ];
                let sg_ptrs = [
                    sg_scratch[0].as_mut() as *mut SubgroupScratch,
                    sg_scratch[1].as_mut() as *mut SubgroupScratch,
                ];
                let mut phase = 0u32;
                let mut sg_buf = 0usize;
                loop {
                    let mut ctx = ComputeWaveContext {
                        wave_width: 16,
                        local_linear_base: 0,
                        exec_mask: 0xFFFF,
                        workgroup_id: [0, 0, 0],
                        _pad0: 0,
                        num_workgroups: [4, 1, 1],
                        _pad1: 0,
                        local_size: cs.local_size,
                        _pad2: 0,
                        descriptors: &*desc,
                        push_constants: pc.as_ptr() as *const u8,
                        push_constants_size: 8,
                        resume_phase: phase,
                        workgroup_mem: lds.as_mut_ptr(),
                        workgroup_mem_size: lds.len() as u32,
                        spill_stride: cs.spill_frame_bytes as u32,
                        spill_ptr: spill.as_mut_ptr(),
                        sg_scratch_write: sg_ptrs[sg_buf],
                        sg_scratch_read: sg_ptrs[sg_buf ^ 1] as *const SubgroupScratch,
                    };
                    let yielded = unsafe { (cs.entry_fn)(&mut ctx) };
                    phase = yielded;
                    if (yielded & SG_PHASE_BIT) != 0 {
                        sg_buf ^= 1;
                        continue;
                    }
                    assert_eq!(yielded, 0);
                    break;
                }
                let mut expected = [0.0f32; 4];
                for tid in 0..16u32 {
                    for nrow in 0..4u32 {
                        let mut i = tid / 8;
                        while i < nblocks {
                            let j = tid % 8;
                            if j < 4 {
                                expected[nrow as usize] +=
                                    ((nrow + 1) * (j + 1)) as f32 + (i * 10) as f32;
                            }
                            i += 2;
                        }
                    }
                }
                assert_eq!(out, expected, "MISMATCH for {label} nblocks={nblocks}");
            }
        }
    }

    #[test]
    fn new_jit_1_helper_param_dynamic_fs_input() {
        // Regression test (NEW-JIT-1): dynamic OpAccessChain on a StorageClass::Input
        // OpFunctionParameter inside an inlined helper must set `uses_dynamic_fs_input`
        // so `FastPerspNoDepth` does not leave barycentrics as dummy I64 and ICE Cranelift.
        let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 32, 0];
        w.extend(spv_inst(Op::Capability, &[1])); // Shader
        w.extend(spv_inst(Op::MemoryModel, &[0, 1])); // Logical GLSL450
        w.extend(spv_inst(Op::EntryPoint, &[4, 10, 0x6e69_616d, 0, 12, 13, 14]));
        w.extend(spv_inst(Op::ExecutionMode, &[10, 7])); // OriginUpperLeft
        w.extend(spv_inst(Op::Decorate, &[12, 30, 0])); // Location 0
        w.extend(spv_inst(Op::Decorate, &[13, 30, 4])); // Location 4
        w.extend(spv_inst(Op::Decorate, &[13, 14])); // Flat
        w.extend(spv_inst(Op::Decorate, &[14, 30, 0])); // Location 0
        w.extend(spv_inst(Op::TypeVoid, &[1]));
        w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        w.extend(spv_inst(Op::TypeFloat, &[3, 32]));
        w.extend(spv_inst(Op::TypeInt, &[4, 32, 1]));
        w.extend(spv_inst(Op::Constant, &[4, 5, 4]));
        w.extend(spv_inst(Op::TypeArray, &[6, 3, 5])); // float[4]
        w.extend(spv_inst(Op::TypePointer, &[7, 1, 6])); // Input *float[4]
        w.extend(spv_inst(Op::TypePointer, &[8, 1, 3])); // Input *float
        w.extend(spv_inst(Op::TypePointer, &[9, 1, 4])); // Input *int
        w.extend(spv_inst(Op::TypeVector, &[15, 3, 4])); // vec4
        w.extend(spv_inst(Op::TypePointer, &[16, 3, 15])); // Output *vec4
        w.extend(spv_inst(Op::TypeFunction, &[17, 3, 7, 4])); // float(Input *float[4], int)
        w.extend(spv_inst(Op::Variable, &[7, 12, 1])); // in float[4]
        w.extend(spv_inst(Op::Variable, &[9, 13, 1])); // flat in int
        w.extend(spv_inst(Op::Variable, &[16, 14, 3])); // out vec4
        // Helper %20(Input *float[4] %21, int %22) -> float
        w.extend(spv_inst(Op::Function, &[3, 20, 0, 17]));
        w.extend(spv_inst(Op::FunctionParameter, &[7, 21]));
        w.extend(spv_inst(Op::FunctionParameter, &[4, 22]));
        w.extend(spv_inst(Op::Label, &[23]));
        w.extend(spv_inst(Op::AccessChain, &[8, 24, 21, 22]));
        w.extend(spv_inst(Op::Load, &[3, 25, 24]));
        w.extend(spv_inst(Op::ReturnValue, &[25]));
        w.extend(spv_inst(Op::FunctionEnd, &[]));
        // Entry %10()
        w.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
        w.extend(spv_inst(Op::Label, &[26]));
        w.extend(spv_inst(Op::Load, &[4, 27, 13]));
        w.extend(spv_inst(Op::FunctionCall, &[3, 28, 20, 12, 27]));
        w.extend(spv_inst(Op::CompositeConstruct, &[15, 29, 28, 28, 28, 28]));
        w.extend(spv_inst(Op::Store, &[14, 29]));
        w.extend(spv_inst(Op::Return, &[]));
        w.extend(spv_inst(Op::FunctionEnd, &[]));

        let spv2 = SpirvModule::from_words(&w).expect("parse raw FS");
        let info2 = prepass::analyze_fragment_shader(&spv2, 10);
        assert!(
            info2.uses_dynamic_fs_input,
            "helper Input pointer param dynamic AccessChain must set uses_dynamic_fs_input"
        );
        let _fs2 = compile_fragment_shader(&w, "main").expect("compile raw helper-param FS");
    }

    #[test]
    fn v4_pointer_provenance_and_bounds_hardening() {
        // Helper to build a minimal compute SPIR-V with Workgroup u32 %12, StorageBuffer u32 %13,
        // bool true %14, Null Workgroup ptr %15, and custom body instructions.
        let build_cs = |extra_types: &[Vec<u32>], body: &[Vec<u32>]| -> Vec<u32> {
            let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 64, 0];
            w.extend(spv_inst(Op::Capability, &[1])); // Shader
            w.extend(spv_inst(Op::Capability, &[11])); // Int64
            w.extend(spv_inst(Op::Capability, &[4441])); // VariablePointersStorageBuffer
            w.extend(spv_inst(Op::Capability, &[4442])); // VariablePointers
            w.extend(spv_inst(Op::MemoryModel, &[0, 1])); // Logical GLSL450
            w.extend(spv_inst(Op::EntryPoint, &[5, 10, 0x6e69_616d, 0]));
            w.extend(spv_inst(Op::ExecutionMode, &[10, 17, 4, 1, 1]));
            w.extend(spv_inst(Op::Decorate, &[13, 34, 0])); // DescriptorSet 0
            w.extend(spv_inst(Op::Decorate, &[13, 33, 0])); // Binding 0
            w.extend(spv_inst(Op::Decorate, &[18, 2])); // Block
            w.extend(spv_inst(Op::MemberDecorate, &[18, 0, 35, 0])); // Offset 0
            w.extend(spv_inst(Op::TypeVoid, &[1]));
            w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
            w.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
            w.extend(spv_inst(Op::TypeInt, &[4, 64, 0])); // u64
            w.extend(spv_inst(Op::TypeBool, &[5])); // bool
            w.extend(spv_inst(Op::TypeFloat, &[6, 32])); // f32
            w.extend(spv_inst(Op::TypePointer, &[7, 4, 3])); // Workgroup *u32
            w.extend(spv_inst(Op::TypeStruct, &[18, 3])); // struct { u32 }
            w.extend(spv_inst(Op::TypePointer, &[19, 12, 18])); // StorageBuffer *struct
            w.extend(spv_inst(Op::TypePointer, &[20, 12, 3])); // StorageBuffer *u32
            w.extend(spv_inst(Op::TypePointer, &[21, 12, 6])); // StorageBuffer *f32
            w.extend(spv_inst(Op::TypePointer, &[22, 5349, 3])); // PhysicalStorageBuffer *u32
            w.extend(spv_inst(Op::TypePointer, &[23, 7, 7])); // Function *(Workgroup *u32)
            for et in extra_types {
                w.extend(et);
            }
            w.extend(spv_inst(Op::Constant, &[3, 8, 0])); // u32 0
            w.extend(spv_inst(Op::ConstantTrue, &[5, 14]));
            w.extend(spv_inst(Op::ConstantNull, &[7, 15])); // null Workgroup *u32
            w.extend(spv_inst(Op::Variable, &[7, 12, 4])); // Workgroup u32
            w.extend(spv_inst(Op::Variable, &[19, 13, 12])); // StorageBuffer struct
            w.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
            w.extend(spv_inst(Op::Label, &[11]));
            for b in body {
                w.extend(b);
            }
            w.extend(spv_inst(Op::Return, &[]));
            w.extend(spv_inst(Op::FunctionEnd, &[]));
            w
        };

        // 1. Spec-legal OpSelect(cond, %wg_ptr, %null_wg) compiles and preserves bounds.
        let w_sel = build_cs(
            &[],
            &[
                spv_inst(Op::Select, &[7, 30, 14, 12, 15]),
                spv_inst(Op::Load, &[3, 31, 30]),
            ],
        );
        compile_compute_shader(&w_sel, "main").expect("OpSelect(wg, null_wg) must compile");

        // 2. OpBitcast(StorageBuffer *u32 -> StorageBuffer *f32) compiles cleanly.
        let w_bc_ok = build_cs(
            &[],
            &[
                spv_inst(Op::AccessChain, &[20, 30, 13, 8]),
                spv_inst(Op::Bitcast, &[21, 31, 30]),
                spv_inst(Op::Load, &[6, 32, 31]),
            ],
        );
        compile_compute_shader(&w_bc_ok, "main").expect("same-SC ptr OpBitcast must compile");

        // 3. OpBitcast(Workgroup *u32 -> u64) must be rejected (no ASLR leak).
        let w_bc_u64 = build_cs(&[], &[spv_inst(Op::Bitcast, &[4, 30, 12])]);
        assert!(
            compile_compute_shader(&w_bc_u64, "main").is_err(),
            "OpBitcast(Workgroup ptr -> u64) must be rejected"
        );

        // 4. OpBitcast(Workgroup *u32 -> PhysicalStorageBuffer *u32) must be rejected.
        let w_bc_bda = build_cs(&[], &[spv_inst(Op::Bitcast, &[22, 30, 12])]);
        assert!(
            compile_compute_shader(&w_bc_bda, "main").is_err(),
            "OpBitcast(Workgroup ptr -> BDA ptr) must be rejected"
        );

        // 5a. Spec-legal SPV_KHR_variable_pointers: OpStore + OpLoad of Workgroup pointer through
        // matching-type Function variable (initialized null) compiles and preserves bounds.
        let w_st_ok = build_cs(
            &[],
            &[
                spv_inst(Op::Variable, &[23, 30, 7, 15]), // Function *(Workgroup *u32) = null
                spv_inst(Op::Store, &[30, 12]),
                spv_inst(Op::Load, &[7, 31, 30]),
                spv_inst(Op::Load, &[3, 32, 31]),
            ],
        );
        compile_compute_shader(&w_st_ok, "main")
            .expect("SPV_KHR_variable_pointers Function-var pointer Store/Load must compile");

        // 5b. OpStore of Workgroup pointer into Function *u64 (ASLR leak / bounds strip) must be rejected.
        let w_st_u64 = build_cs(
            &[spv_inst(Op::TypePointer, &[24, 7, 4])], // Function *u64
            &[
                spv_inst(Op::Variable, &[24, 30, 7]),
                spv_inst(Op::Store, &[30, 12]),
            ],
        );
        assert!(
            compile_compute_shader(&w_st_u64, "main").is_err(),
            "OpStore of Workgroup pointer into Function *u64 must be rejected"
        );

        // 5c. OpLoad of Workgroup pointer from Function *u64 must be rejected.
        let w_ld_u64 = build_cs(
            &[spv_inst(Op::TypePointer, &[24, 7, 4])], // Function *u64
            &[
                spv_inst(Op::Variable, &[24, 30, 7]),
                spv_inst(Op::Load, &[7, 31, 30]),
            ],
        );
        assert!(
            compile_compute_shader(&w_ld_u64, "main").is_err(),
            "OpLoad of Workgroup pointer from Function *u64 must be rejected"
        );

        // 6. eval_val materialization via OpIAdd on Workgroup pointer must be rejected.
        let w_eval = build_cs(&[], &[spv_inst(Op::IAdd, &[4, 30, 12, 12])]);
        assert!(
            compile_compute_shader(&w_eval, "main").is_err(),
            "OpIAdd on Workgroup pointer must be rejected"
        );

        // 7. OpAccessChain with non-pointer result type (%u64) must be rejected.
        let w_ac = build_cs(&[], &[spv_inst(Op::AccessChain, &[4, 30, 13, 8])]);
        assert!(
            compile_compute_shader(&w_ac, "main").is_err(),
            "OpAccessChain with non-pointer result type must be rejected"
        );
    }

    #[test]
    fn s9_memoized_call_dag_barriers() {
        // Regression test (S9): a 14-level call DAG where each function calls the next
        // level 4 times (4^14 = 268M static call paths) must analyze in linear time without
        // hanging inside `count_barriers_in_func` or `func_has_cross_strip_subgroup_ops`.
        const LEVELS: u32 = 14;
        let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 200, 0];
        w.extend(spv_inst(Op::Capability, &[1])); // Shader
        w.extend(spv_inst(Op::MemoryModel, &[0, 1])); // Logical GLSL450
        w.extend(spv_inst(Op::EntryPoint, &[5, 10, 0x6e69_616d, 0]));
        w.extend(spv_inst(Op::ExecutionMode, &[10, 17, 4, 1, 1]));
        w.extend(spv_inst(Op::TypeVoid, &[1]));
        w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        w.extend(spv_inst(Op::TypeInt, &[3, 32, 0]));
        w.extend(spv_inst(Op::Constant, &[3, 4, 2])); // Scope::Workgroup
        w.extend(spv_inst(Op::Constant, &[3, 5, 0x108])); // AcquireRelease | WorkgroupMemory

        // Helper functions %20 .. %(20 + LEVELS)
        let mut next_id = 60u32;
        for lv in 0..=LEVELS {
            let fid = 20 + lv;
            let lbl = next_id;
            next_id += 1;
            w.extend(spv_inst(Op::Function, &[1, fid, 0, 2]));
            w.extend(spv_inst(Op::Label, &[lbl]));
            if lv == LEVELS {
                w.extend(spv_inst(Op::ControlBarrier, &[4, 4, 5]));
            } else {
                for _ in 0..4 {
                    let call_res = next_id;
                    next_id += 1;
                    w.extend(spv_inst(Op::FunctionCall, &[1, call_res, fid + 1]));
                }
            }
            w.extend(spv_inst(Op::Return, &[]));
            w.extend(spv_inst(Op::FunctionEnd, &[]));
        }
        // Entry %10 calls %20
        w.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
        w.extend(spv_inst(Op::Label, &[next_id]));
        w.extend(spv_inst(Op::FunctionCall, &[1, next_id + 1, 20]));
        w.extend(spv_inst(Op::Return, &[]));
        w.extend(spv_inst(Op::FunctionEnd, &[]));

        let spv = SpirvModule::from_words(&w).expect("parse call DAG");
        let entry = &spv.functions[&10];
        let t0 = std::time::Instant::now();
        let n_bar = super::lower_core::count_barriers_in_func(&spv, entry, 0);
        let has_sg = super::lower_core::func_has_cross_strip_subgroup_ops(&spv, entry, 0);
        assert!(
            t0.elapsed().as_millis() < 500,
            "call-DAG barrier analysis must be memoized (took {:?})",
            t0.elapsed()
        );
        assert!(n_bar > 0);
        assert!(!has_sg);
    }

    #[test]
    fn simd_tanh_and_const_bitfield_extract_accuracy() {
        // Test 1: Pure SIMD GlslStd450Op::Tanh accuracy & IEEE edge cases.
        let glsl_tanh = r#"
        #version 450
        layout(local_size_x = 4) in;
        layout(set = 0, binding = 0) readonly buffer In { float inp[]; };
        layout(set = 0, binding = 1) writeonly buffer Out { float outp[]; };
        void main() {
            uint i = gl_GlobalInvocationID.x;
            outp[i] = tanh(inp[i]);
        }
        "#;
        let spv_tanh = compile_glsl("comp", glsl_tanh);
        let cs_tanh = compile_compute_shader(&spv_tanh, "main").expect("compile tanh shader");

        let inputs: [f32; 32] = [
            0.0,
            -0.0,
            1e-6,
            -1e-6,
            0.05,
            -0.05,
            0.124,
            -0.124,
            0.125,
            -0.125,
            0.126,
            -0.126,
            0.5,
            -0.5,
            1.0,
            -1.0,
            2.5,
            -2.5,
            5.0,
            -5.0,
            8.9,
            -8.9,
            9.011,
            -9.011,
            15.0,
            -15.0,
            100.0,
            -100.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -f32::NAN,
        ];
        let mut outputs = [0.0f32; 32];
        let mut desc = Box::new(DescriptorTable::default());
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: inputs.as_ptr() as *mut u8,
            size: core::mem::size_of_val(&inputs) as u64,
        };
        desc.buffers[0][1] = DescriptorBufferBinding {
            ptr: outputs.as_mut_ptr() as *mut u8,
            size: core::mem::size_of_val(&outputs) as u64,
        };
        for wg in 0..8u32 {
            let mut ctx = ComputeWaveContext {
                wave_width: 4,
                local_linear_base: 0,
                exec_mask: 0xF,
                workgroup_id: [wg, 0, 0],
                _pad0: 0,
                num_workgroups: [8, 1, 1],
                _pad1: 0,
                local_size: [4, 1, 1],
                _pad2: 0,
                descriptors: &*desc,
                push_constants: core::ptr::null(),
                push_constants_size: 0,
                resume_phase: 0,
                workgroup_mem: core::ptr::null_mut(),
                workgroup_mem_size: 0,
                spill_stride: 0,
                spill_ptr: core::ptr::null_mut(),
                sg_scratch_write: core::ptr::null_mut(),
                sg_scratch_read: core::ptr::null(),
            };
            unsafe { (cs_tanh.entry_fn)(&mut ctx) };
        }
        for (&x, &got) in inputs.iter().zip(outputs.iter()) {
            let exp = x.tanh();
            if x.is_nan() {
                assert!(got.is_nan(), "tanh(NaN) must be NaN, got {got}");
            } else if x == 0.0 {
                assert_eq!(
                    got.to_bits(),
                    exp.to_bits(),
                    "tanh({x}) must preserve sign of zero"
                );
            } else {
                let ulp = got.to_bits().abs_diff(exp.to_bits());
                assert!(
                    ulp <= 8,
                    "tanh({x}): got={got} ({:#x}) exp={exp} ({:#x}) ulp={ulp}",
                    got.to_bits(),
                    exp.to_bits()
                );
            }
        }

        // Test 2: Pure SIMD constant OpBitFieldUExtract & OpBitFieldSExtract.
        let glsl_bf = r#"
        #version 450
        layout(local_size_x = 4) in;
        layout(set = 0, binding = 0) readonly buffer In { uint u_in[]; };
        layout(set = 0, binding = 1) writeonly buffer Out { int outp[]; };
        void main() {
            uint i = gl_GlobalInvocationID.x;
            uint u = u_in[i];
            int s = int(u);
            uint b = i * 8;
            outp[b + 0] = int(bitfieldExtract(u, 0, 4));
            outp[b + 1] = int(bitfieldExtract(u, 4, 4));
            outp[b + 2] = int(bitfieldExtract(u, 24, 8));
            outp[b + 3] = int(bitfieldExtract(u, 0, 32));
            outp[b + 4] = bitfieldExtract(s, 0, 4);
            outp[b + 5] = bitfieldExtract(s, 4, 4);
            outp[b + 6] = bitfieldExtract(s, 24, 8);
            outp[b + 7] = bitfieldExtract(s, 8, 12);
        }
        "#;
        let spv_bf = compile_glsl("comp", glsl_bf);
        let cs_bf = compile_compute_shader(&spv_bf, "main").expect("compile bitfield shader");
        let u_in: [u32; 4] = [0x89AB_CDEF, 0x0123_4567, 0xFFFF_FFF0, 0x7F80_00F8];
        let mut bf_out = [0i32; 32];
        let mut desc2 = Box::new(DescriptorTable::default());
        desc2.buffers[0][0] = DescriptorBufferBinding {
            ptr: u_in.as_ptr() as *mut u8,
            size: core::mem::size_of_val(&u_in) as u64,
        };
        desc2.buffers[0][1] = DescriptorBufferBinding {
            ptr: bf_out.as_mut_ptr() as *mut u8,
            size: core::mem::size_of_val(&bf_out) as u64,
        };
        let mut ctx2 = ComputeWaveContext {
            wave_width: 4,
            local_linear_base: 0,
            exec_mask: 0xF,
            workgroup_id: [0, 0, 0],
            _pad0: 0,
            num_workgroups: [1, 1, 1],
            _pad1: 0,
            local_size: [4, 1, 1],
            _pad2: 0,
            descriptors: &*desc2,
            push_constants: core::ptr::null(),
            push_constants_size: 0,
            resume_phase: 0,
            workgroup_mem: core::ptr::null_mut(),
            workgroup_mem_size: 0,
            spill_stride: 0,
            spill_ptr: core::ptr::null_mut(),
            sg_scratch_write: core::ptr::null_mut(),
            sg_scratch_read: core::ptr::null(),
        };
        unsafe { (cs_bf.entry_fn)(&mut ctx2) };
        for (i, &u) in u_in.iter().enumerate() {
            let s = u as i32;
            let b = i * 8;
            assert_eq!(bf_out[b + 0], (u & 0xF) as i32);
            assert_eq!(bf_out[b + 1], ((u >> 4) & 0xF) as i32);
            assert_eq!(bf_out[b + 2], (u >> 24) as i32);
            assert_eq!(bf_out[b + 3], s);
            assert_eq!(bf_out[b + 4], (s << 28) >> 28);
            assert_eq!(bf_out[b + 5], (s << 24) >> 28);
            assert_eq!(bf_out[b + 6], s >> 24);
            assert_eq!(bf_out[b + 7], (s << 12) >> 20);
        }
    }
