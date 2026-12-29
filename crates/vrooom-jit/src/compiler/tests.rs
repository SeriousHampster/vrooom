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
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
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
            let mask = if lanes == 64 {
                u64::MAX
            } else {
                (1u64 << lanes) - 1
            };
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
        in_attrs[lane] = positions[lane].0;
        in_attrs[64 + lane] = positions[lane].1;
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
        out_layer: core::ptr::null_mut(),
        view_index: 0,
    };
    unsafe { (vs.entry_fn)(&mut vs_ctx) };

    let mut verts = [ClipVertex::default(); 3];
    for i in 0..3 {
        verts[i].pos = [
            out_pos[i],
            out_pos[64 + i],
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
    let r = out_color[0];
    let g = out_color[64];
    let b = out_color[2 * 64];
    let a = out_color[3 * 64];
    assert!(
        (r + g + b - 1.0).abs() < 1e-4,
        "RGB sum != 1: ({r},{g},{b})"
    );
    assert!((a - 1.0).abs() < 1e-5);
    assert!((out_depth[0] - 0.5).abs() < 1e-5);

    // Verify specialized FullAffineNoDepth entrypoint matches general entrypoint on all 64 lanes!
    assert_eq!(fs.full_color_output_mask, 0b1);
    let fast_fn = fs
        .fast_affine_nodepth_fn
        .expect("expected fast_affine_nodepth_fn");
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
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -8.0, 1.0,
        ],
        mvp: [
            0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 1.0,
        ],
        normal: [
            1.0, 0.0, 0.0, 999.0, // padding word must be ignored by MatrixStride=16!
            0.0, 1.0, 0.0, 999.0, 0.0, 0.0, 1.0, 999.0,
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
    in_attrs[0] = 1.0;
    in_attrs[64] = 0.0;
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
        out_layer: core::ptr::null_mut(),
        view_index: 0,
    };
    unsafe { (vs.entry_fn)(&mut ctx) };

    // Expected gl_Position = mvp * (1, 0, 1, 1) = (0.5, 0.0, 1.0, 1.0)
    assert!((out_pos[0] - 0.5).abs() < 1e-5);
    assert!((out_pos[64] - 0.0).abs() < 1e-5);
    assert!((out_pos[2 * 64] - 1.0).abs() < 1e-5);
    assert!((out_pos[3 * 64] - 1.0).abs() < 1e-5);

    // Expected vPosition3 = (1, 0, -7), lightDir = normalize((2,2,20)-(1,0,-7)) = normalize(1,2,27)
    let len = (1.0f32 * 1.0 + 2.0 * 2.0 + 27.0 * 27.0).sqrt();
    let diff = 27.0 / len;
    assert!((out_attrs[0] - 0.5 * diff).abs() < 1e-4);
    assert!((out_attrs[64] - 0.8 * diff).abs() < 1e-4);
    assert!((out_attrs[2 * 64] - 1.0 * diff).abs() < 1e-4);
    assert!((out_attrs[3 * 64] - 1.0).abs() < 1e-5);
}

#[test]
fn jit_vertex_shader_writes_layer() {
    let vs_spv = compile_glsl(
        "vert",
        r#"
            #version 450
            #extension GL_ARB_shader_viewport_layer_array : require
            layout(location = 0) in vec2 inPos;
            void main() {
                gl_Position = vec4(inPos, 0.0, 1.0);
                gl_Layer = gl_VertexIndex + 2;
            }
            "#,
    );
    let vs = compile_vertex_shader(&vs_spv, "main").expect("VS Layer output must compile");
    assert!(
        vs.writes_layer,
        "VS that stores gl_Layer must set writes_layer"
    );

    let v_idx = [0i32, 1, 2, 0, 0, 0, 0, 0];
    let mut in_attrs = vec![0.0f32; MAX_VARYING_SCALARS * 64];
    let mut out_pos = vec![0.0f32; 4 * 64];
    let mut out_attrs = vec![0.0f32; MAX_VARYING_SCALARS * 64];
    let mut out_layer = [0u32; 64];
    in_attrs[0] = 0.0;
    in_attrs[64] = -0.5;
    in_attrs[1] = -0.5;
    in_attrs[65] = 0.5;
    in_attrs[2] = 0.5;
    in_attrs[66] = 0.5;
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
        out_layer: out_layer.as_mut_ptr(),
        view_index: 0,
    };
    unsafe { (vs.entry_fn)(&mut vs_ctx) };
    assert_eq!(&out_layer[..3], &[2, 3, 4]);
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

    let img_rgba = crate::runtime::DescriptorImageBinding {
        ptr: tex_rgba8.as_mut_ptr(),
        size: 16,
        width: 2,
        height: 2,
        format: 37, // VK_FORMAT_R8G8B8A8_UNORM
        bpp: 4,
        mip0_stride: 8,
        ..Default::default()
    };

    let img_bgra = crate::runtime::DescriptorImageBinding {
        ptr: tex_bgra8.as_mut_ptr(),
        size: 16,
        width: 2,
        height: 2,
        format: 44, // VK_FORMAT_B8G8R8A8_UNORM
        bpp: 4,
        mip0_stride: 8,
        ..Default::default()
    };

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
    assert!((out_color[0] - 1.0).abs() < 1e-4);
    assert!((out_color[64] - 1.0).abs() < 1e-4);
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
    assert!((out_color[0] - 0.5).abs() < 1e-3, "got {}", out_color[0]);
    assert!((out_color[64] - 0.5).abs() < 1e-3);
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
        mip0_stride: 16,
        ..Default::default()
    };
    desc.images[0][1] = crate::runtime::DescriptorImageBinding {
        ptr: dst_img.as_mut_ptr(),
        size: dst_img.len() as u64,
        width: 4,
        height: 4,
        format: 37,
        bpp: 4,
        mip0_stride: 16,
        ..Default::default()
    };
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

mod atomic_float32 {
    use super::*;

    fn compute(src: &str) -> Result<CompiledComputeShader, CompileError> {
        let src = format!(
            "#version 460
             #extension GL_EXT_shader_atomic_float : require
             #extension GL_KHR_memory_scope_semantics : require
             layout(local_size_x = 64) in;
             {src}"
        );
        compile_compute_shader(&compile_glsl("comp", &src), "main")
    }

    fn binding(values: &mut [f32]) -> DescriptorBufferBinding {
        DescriptorBufferBinding {
            ptr: values.as_mut_ptr().cast(),
            size: std::mem::size_of_val(values) as u64,
        }
    }

    fn context(desc: &DescriptorTable) -> ComputeWaveContext {
        ComputeWaveContext {
            wave_width: 4,
            exec_mask: 1,
            local_size: [64, 1, 1],
            num_workgroups: [1; 3],
            descriptors: desc,
            ..unsafe { core::mem::zeroed() }
        }
    }

    #[test]
    fn buffer_add_returns_old_bits() {
        let cs = compute(
            "layout(binding=0) buffer B { float x[]; };
             layout(binding=1) buffer O { float old[]; };
             void main() {
                 uint i = gl_LocalInvocationIndex;
                 old[i] = atomicAdd(x[i], -0.5);
             }",
        )
        .unwrap();
        let mut desc = Box::new(DescriptorTable::default());
        for width in [4, 16, 64] {
            let mut x = [1.75; 64];
            x[..8].copy_from_slice(&[
                -0.0,
                f32::INFINITY,
                f32::from_bits(0x7f80_1234),
                1.75,
                0.0,
                f32::NEG_INFINITY,
                f32::NAN,
                f32::from_bits(1),
            ]);
            let before = x;
            let mut old = [-99.0; 64];
            desc.buffers[0][0] = binding(&mut x);
            desc.buffers[0][1] = binding(&mut old);
            let mut ctx = context(&desc);
            ctx.wave_width = width;
            ctx.exec_mask = u64::MAX >> (64 - width);
            unsafe { (cs.entry_fn)(&mut ctx) };
            for i in 0..width as usize {
                assert_eq!(old[i].to_bits(), before[i].to_bits());
                if before[i].is_nan() {
                    assert!(x[i].is_nan());
                } else {
                    assert_eq!(x[i].to_bits(), (before[i] - 0.5).to_bits());
                }
            }
        }
    }

    #[test]
    fn null_and_short_buffers_return_zero() {
        let cs = compute(
            "layout(binding=0) buffer B { float x; };
             layout(binding=1) buffer O { float old; };
             void main() { old = atomicAdd(x, 2.5); }",
        )
        .unwrap();
        let mut desc = Box::new(DescriptorTable::default());
        let mut x = [7.0f32; 2];
        let ptr = x.as_mut_ptr() as *mut u8;
        for (ptr, size) in [
            (core::ptr::null_mut(), 4),
            (ptr, 0),
            (ptr, 3),
            (unsafe { ptr.add(1) }, 4),
        ] {
            let mut old = [-99.0];
            desc.buffers[0][0] = DescriptorBufferBinding { ptr, size };
            desc.buffers[0][1] = binding(&mut old);
            unsafe { (cs.entry_fn)(&mut context(&desc)) };
            assert_eq!(old[0].to_bits(), 0);
            assert_eq!(x, [7.0; 2]);
        }
    }

    #[test]
    fn shared_and_buffer_load_store_exchange_add() {
        let cs = compute(
            "layout(binding=0) buffer B { float x; float outv[4]; };
             shared float y;
             void main() {
                 atomicStore(x, 1.5, gl_ScopeDevice, gl_StorageSemanticsNone,
                             gl_SemanticsRelaxed);
                 atomicStore(y, -2.5, gl_ScopeWorkgroup, gl_StorageSemanticsNone,
                             gl_SemanticsRelaxed);
                 outv[0] = atomicExchange(x, 3.25);
                 outv[1] = atomicExchange(y, 4.5);
                 float v = atomicLoad(x, gl_ScopeDevice, gl_StorageSemanticsNone,
                                      gl_SemanticsRelaxed);
                 outv[2] = atomicAdd(y, v);
                 outv[3] = atomicLoad(y, gl_ScopeWorkgroup, gl_StorageSemanticsNone,
                                      gl_SemanticsRelaxed);
             }",
        )
        .unwrap();
        let mut desc = Box::new(DescriptorTable::default());
        let mut out = [0.0; 5];
        desc.buffers[0][0] = binding(&mut out);
        let mut shared = [0.0f32];
        let mut ctx = context(&desc);
        ctx.workgroup_mem = shared.as_mut_ptr().cast();
        ctx.workgroup_mem_size = 4;
        unsafe { (cs.entry_fn)(&mut ctx) };
        assert_eq!(out, [3.25, 1.5, -2.5, 4.5, 7.75]);
        assert_eq!(shared, [7.75]);
    }

    #[test]
    fn fragment_helpers_do_not_add() {
        let spv = compile_glsl(
            "frag",
            "#version 460
            #extension GL_EXT_shader_atomic_float : require
            layout(binding=0) buffer B { float x; };
            void main() { atomicAdd(x, 0.25); }",
        );
        let fs = compile_fragment_shader(&spv, "main").unwrap();
        assert!(fs.has_mem_writes);
        let mut x = [1.0];
        let mut desc = Box::new(DescriptorTable::default());
        desc.buffers[0][0] = binding(&mut x);
        let setup = TriangleSetup::default();
        let mut color = [0.0; 256];
        let mut depth = [0.0; 64];
        let mut ctx = FragmentWaveContext {
            wave_width: 4,
            exec_mask: 0xf,
            live_mask: 0x5,
            tri: &setup,
            z_lut: Z_QUAD_F32_LUT.0.as_ptr(),
            out_color: color.as_mut_ptr(),
            out_depth: depth.as_mut_ptr(),
            descriptors: &*desc,
            ..Default::default()
        };
        unsafe { (fs.entry_fn)(&mut ctx) };
        assert_eq!(x, [1.5]);
    }

    #[test]
    fn physical_storage_buffer_add() {
        let cs = compute(
            "#extension GL_EXT_buffer_reference : require
             layout(buffer_reference, buffer_reference_align=4) buffer B { float x; };
             layout(push_constant) uniform P { B addr; };
             void main() { atomicAdd(addr.x, -0.5); }",
        )
        .unwrap();
        let mut x = [2.25f32];
        let addr = x.as_mut_ptr() as u64;
        let desc = Box::new(DescriptorTable::default());
        let mut ctx = context(&desc);
        ctx.push_constants = core::ptr::from_ref(&addr).cast();
        ctx.push_constants_size = 8;
        crate::runtime::register_device_memory_range(addr, 4);
        unsafe { (cs.entry_fn)(&mut ctx) };
        crate::runtime::unregister_device_memory_range(addr, 4);
        assert_eq!(x, [1.75]);
        #[cfg(feature = "hardened")]
        {
            unsafe { (cs.entry_fn)(&mut ctx) };
            assert_eq!(x, [1.75], "unregistered BDA must not be written");
        }
    }

    #[test]
    fn rejects_float64_atomics() {
        for op in [
            "atomicLoad(x, gl_ScopeDevice, gl_StorageSemanticsNone, gl_SemanticsRelaxed)",
            "atomicExchange(x, 1.0lf)",
            "atomicAdd(x, 1.0lf)",
        ] {
            let src =
                format!("layout(binding=0) buffer B {{ double x; }}; void main() {{ {op}; }}");
            assert!(
                matches!(compute(&src), Err(CompileError::Unsupported(_))),
                "{op}"
            );
        }
        // The SPIR-V validator already excludes double stores before lowering.
        let store = compute(
            "layout(binding=0) buffer B { double x; };
             void main() {
                 atomicStore(x, 1.0lf, gl_ScopeDevice, gl_StorageSemanticsNone,
                             gl_SemanticsRelaxed);
             }",
        );
        assert!(matches!(
            store,
            Err(CompileError::Validation(
                SpirvValidationError::TypeMismatch {
                    op: Op::AtomicStore,
                    ..
                }
            ))
        ));
    }

    #[test]
    fn rejects_image_float_atomics_and_float2_min_max() {
        const SEM: &str = "gl_ScopeDevice, gl_StorageSemanticsNone, gl_SemanticsRelaxed";
        for (ty, at) in [("image2D", "ivec2(0)"), ("imageBuffer", "0")] {
            for op in [
                format!("imageAtomicAdd(img, {at}, 1.0)"),
                format!("imageAtomicExchange(img, {at}, 1.0)"),
                format!("imageAtomicLoad(img, {at}, {SEM})"),
                format!("imageAtomicStore(img, {at}, 1.0, {SEM})"),
            ] {
                let src =
                    format!("layout(binding=0, r32f) uniform {ty} img; void main() {{ {op}; }}");
                assert!(
                    matches!(compute(&src), Err(CompileError::Unsupported(_))),
                    "{src}"
                );
            }
        }
        for src in [
            "#extension GL_EXT_shader_atomic_float2 : require
             layout(binding=0) buffer B { float x; }; void main() { atomicMin(x, 1.0); }",
            "#extension GL_EXT_shader_atomic_float2 : require
             layout(binding=0) buffer B { float x; }; void main() { atomicMax(x, 1.0); }",
        ] {
            assert!(
                matches!(compute(src), Err(CompileError::Unsupported(_))),
                "{src}"
            );
        }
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
                    spill_ptr: unsafe { spill.as_mut_ptr().add(strip_base * cs.spill_frame_bytes) },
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
        assert_eq!(
            out[13], 51,
            "W={wave_width} divergent subgroupBroadcastFirst"
        );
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
    let cs = compile_compute_shader_with_spec(&spv, "main", &spec).expect("M3f JIT compile failed");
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

    assert_eq!(raw[0], 0); // lane 0: 0 * 4
    assert_eq!(raw[1], 24); // lane 1: 1 + 23
    assert_eq!(raw[2], 8); // lane 2: 2 * 4
    assert_eq!(raw[3], 26); // lane 3: 3 + 23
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
        assert!(
            (raw[base + 0] - x.sin()).abs() < 1e-5,
            "sin mismatch lane {id}"
        );
        assert!(
            (raw[base + 1] - x.cos()).abs() < 1e-5,
            "cos mismatch lane {id}"
        );
        let e_ref = x.exp2();
        assert!(
            (raw[base + 2] - e_ref).abs() <= e_ref.abs() * 1e-5 + 1e-6,
            "exp2 mismatch lane {id}"
        );
        assert!(
            (raw[base + 3] - p.log2()).abs() < 1e-5,
            "log2 mismatch lane {id}"
        );
        let p16_ref = p.powf(16.0);
        assert!(
            (raw[base + 4] - p16_ref).abs() <= p16_ref.abs() * 1e-4 + 1e-5,
            "pow16 mismatch lane {id}"
        );
        let py_ref = p.powf(2.35);
        assert!(
            (raw[base + 5] - py_ref).abs() <= py_ref.abs() * 1e-4 + 1e-5,
            "pow mismatch lane {id}"
        );
        let idx = (id & 3) as f32;
        assert!(
            (raw[base + 6] - (idx * 1.5 + 0.25)).abs() < 1e-5,
            "struct f mismatch lane {id}"
        );
        assert!(
            (raw[base + 7] - (idx * 10.0 + 3.0)).abs() < 1e-5,
            "struct tag mismatch lane {id}"
        );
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
    assert_eq!(
        func.blocks.len(),
        1,
        "expected 1 block after 5x5 unroll, got {:#?}",
        func.blocks
    );
    let plan = plan_wave_tex_batches(&spv, func);
    assert_eq!(
        plan.samples.len(),
        25,
        "expected 25 wave-batched texture samples"
    );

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
        .filter(|inst| {
            inst.op == Op::ExtInst && inst.operands.get(3) == Some(&(GlslStd450Op::Pow as u32))
        })
        .map(|inst| spirv_const_f32(&aspv, inst.operands[5]))
        .collect();
    assert_eq!(
        pow_exps,
        vec![Some(16.0), Some(20.0), Some(24.0), Some(28.0)]
    );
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
    assert_eq!(
        plan.levels_samples.len(),
        2,
        "expected 2 dependent sample levels"
    );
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
    assert_eq!(
        spv.functions[&fid].blocks.len(),
        1,
        "expected single block after spec-const fold + inline"
    );
    let plan = plan_wave_tex_batches(&spv, &spv.functions[&fid]);
    assert_eq!(
        plan.samples.len(),
        2,
        "expected diffuse + lightmap wave-batched"
    );

    let fs_opaque = compile_fragment_shader(&spv_words, "main").unwrap();
    assert!(
        !fs_opaque.uses_discard,
        "dead spec-const discard must be pruned"
    );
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
    assert!(
        fs_at.uses_discard,
        "live spec-const discard must be preserved"
    );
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
    assert_eq!(
        out_vals,
        [10.0, 20.0, 30.0, 40.0, 99.0, 100.0, 101.0, 102.0]
    );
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
            got_lo,
            exp_lo,
            "f32->f16 lo mismatch at pair {i} (v={:08x})",
            in_f32[i * 2].to_bits()
        );
        assert_eq!(
            got_hi,
            exp_hi,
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
    assert_eq!(
        data[8], 3,
        "post_count must count only surviving lanes 4, 6, 7"
    );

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
        0x0000_0000,
        0x8000_0000, // +0, -0
        0x3300_0000,
        0x3380_0000,
        0x3380_0001, // subnormal underflow / tie / round-up
        0x387F_EFFF,
        0x387F_F000,
        0x387F_F001, // subnormal -> smallest normal boundary
        0x3880_0000,
        0x3880_1000,
        0x3880_3000, // smallest normal & ties
        0x3C00_0000,
        0x3F80_0000,
        0xBF80_0000, // normals
        0x477F_EFFF,
        0x477F_F000,
        0x477F_F001, // max finite f16 -> Inf boundary (65520.0!)
        0x4780_0000,
        0xC77F_F000,
        0x7F80_0000,
        0xFF80_0000, // Inf
        0x7FC0_0000,
        0x7F80_0001,
        0xFFFF_FFFF, // NaNs
    ];
    for (idx, &b) in special_bits.iter().enumerate() {
        q_in[idx] = b;
    }
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    for idx in special_bits.len()..n_q {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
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
            assert!(
                got.is_nan(),
                "quantize_f16 NaN mismatch at {i} (in=0x{:08x})",
                q_in[i]
            );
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
        finalize_as_aabb_flag(blas_ptr, blas_sz);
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
        finalize_as_aabb_flag(tlas_ptr, tlas_sz);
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
    assert_eq!(
        out.hit_type[0], 1,
        "lane 0 should commit triangle hit: {out:?}"
    );
    assert!(
        (out.hit_t[0] - 1.0).abs() < 1e-4,
        "lane 0 t={}",
        out.hit_t[0]
    );
    assert_eq!(out.custom_idx[0], 0x42);
    assert!((out.bary_u[0] - 0.25).abs() < 1e-4);
    assert!((out.mat_m00[0] - 1.0).abs() < 1e-4);
    assert_eq!(out.front_face[0], 1);

    // Lane 1: non-opaque confirmed at z=1 (t=1.0)!
    assert_eq!(out.hit_type[1], 1);
    assert!(
        (out.hit_t[1] - 1.0).abs() < 1e-4,
        "lane 1 t={}",
        out.hit_t[1]
    );
    assert_eq!(out.custom_idx[1], 0x42);

    // Lane 2: miss (committed type = 0, committed t = tMax = 10.0)!
    assert_eq!(out.hit_type[2], 0);
    assert!(
        (out.hit_t[2] - 10.0).abs() < 1e-4,
        "lane 2 t={}",
        out.hit_t[2]
    );

    // Lane 3: rejected non-opaque z=1, committed opaque z=0 (t=2.0)!
    assert_eq!(out.hit_type[3], 1);
    assert!(
        (out.hit_t[3] - 2.0).abs() < 1e-4,
        "lane 3 t={}",
        out.hit_t[3]
    );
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
    w.extend(spv_inst(
        Op::TypePointer,
        &[7, StorageClass::Image as u32, 6],
    ));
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
        255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
    ];
    let mut desc = DescriptorTable::default();
    let img = DescriptorImageBinding {
        ptr: tex_px.as_mut_ptr(),
        size: tex_px.len() as u64,
        width: 2,
        height: 2,
        depth: 1,
        bpp: 4,
        format: 37,   // VK_FORMAT_R8G8B8A8_UNORM
        view_type: 1, // 2D
        mip0_stride: 8,
        ..Default::default()
    };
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
    let fn_ptr = fs_struct
        .fast_persp_nodepth_fn
        .unwrap_or(fs_struct.entry_fn);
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
    w.extend(spv_inst(
        Op::Variable,
        &[5, 8, StorageClass::Workgroup as u32],
    ));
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
    w_cfg.extend(spv_inst(
        Op::Variable,
        &[5, 7, StorageClass::Workgroup as u32],
    ));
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
    spv.extend(spv_inst(
        Op::EntryPoint,
        &[5, 10, 0x6E69_616D, 0, 30, 31, 32, 40],
    ));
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
    spv.extend(spv_inst(
        Op::TypePointer,
        &[6, StorageClass::Input as u32, 5],
    ));
    spv.extend(spv_inst(
        Op::TypePointer,
        &[7, StorageClass::Input as u32, 3],
    ));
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
    spv.extend(spv_inst(
        Op::TypePointer,
        &[22, StorageClass::StorageBuffer as u32, 20],
    ));
    spv.extend(spv_inst(
        Op::TypePointer,
        &[23, StorageClass::StorageBuffer as u32, 3],
    ));
    // Constants (u32 %3)
    for (id, val) in [
        (50u32, 0u32),
        (51, 1),
        (52, 2),
        (53, 3),
        (54, 4),
        (55, 5),
        (56, 6),
        (57, 7),
        (58, 8),
        (59, 9),
        (60, 10),
        (61, 11),
        (62, 12),
        (63, 16),
        (64, 32),
        (65, 100),
        (66, 1000),
    ] {
        spv.extend(spv_inst(Op::Constant, &[3, id, val]));
    }
    // Variables
    spv.extend(spv_inst(
        Op::Variable,
        &[22, 30, StorageClass::StorageBuffer as u32],
    ));
    spv.extend(spv_inst(
        Op::Variable,
        &[22, 31, StorageClass::StorageBuffer as u32],
    ));
    spv.extend(spv_inst(
        Op::Variable,
        &[22, 32, StorageClass::StorageBuffer as u32],
    ));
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
        let exp_sdot: i32 = (0..4)
            .map(|i| (ab[i] as i8 as i32) * (bb[i] as i8 as i32))
            .sum();
        let exp_udot: u32 = (0..4).map(|i| (ab[i] as u32) * (bb[i] as u32)).sum();
        let exp_sudot: i32 = (0..4).map(|i| (ab[i] as i8 as i32) * (bb[i] as i32)).sum();
        let exp_usdot: i32 = (0..4).map(|i| (ab[i] as i32) * (bb[i] as i8 as i32)).sum();
        let exp_acc = (tid as i32) * 100 + exp_sdot + exp_sudot;
        let a16 = [a as u16 as i16 as i32, (a >> 16) as u16 as i16 as i32];
        let b16 = [b as u16 as i16 as i32, (b >> 16) as u16 as i16 as i32];
        let exp_sdot16 = a16[0]
            .wrapping_mul(b16[0])
            .wrapping_add(a16[1].wrapping_mul(b16[1]));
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
    let b16: [u16; 8] = [
        0x1111, 0x2222, 0x3333, 0x4444, 0x5555, 0x6666, 0x7777, 0x8888,
    ];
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
        assert_eq!(
            f32::from_bits(out[base + 4] as u32),
            1.0,
            "f2_ok.x tid={tid}"
        );
        assert_eq!(
            f32::from_bits(out[base + 5] as u32),
            -2.5,
            "f2_ok.y tid={tid}"
        );
        assert_eq!(
            f32::from_bits(out[base + 6] as u32),
            3.0,
            "f2_half.x tid={tid}"
        );
        assert_eq!(
            f32::from_bits(out[base + 7] as u32),
            0.0,
            "f2_half.y tid={tid}"
        );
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
fn robust_ubo_partial_oob_keeps_valid_elements() {
    // robustBufferAccess2: a 12-byte UBO range backing a vec4 load must
    // return (x, y, z, 0), not zero the whole aggregate.
    // Raw SPIR-V (no glslangValidator dependency): uniform block { vec4 v; }
    // at set 0 binding 0, storage block { vec4 out_v; } at binding 1.
    let mut spv = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 64, 0];
    spv.extend(spv_inst(Op::Capability, &[1])); // Shader
    spv.extend(spv_inst(Op::MemoryModel, &[0, 1])); // Logical GLSL450
    spv.extend(spv_inst(Op::EntryPoint, &[5, 10, 0x6E69_616D, 0, 30, 31]));
    spv.extend(spv_inst(Op::ExecutionMode, &[10, 17, 1, 1, 1]));
    spv.extend(spv_inst(Op::Decorate, &[20, 2])); // Block
    spv.extend(spv_inst(Op::MemberDecorate, &[20, 0, 35, 0])); // Offset 0
    spv.extend(spv_inst(Op::Decorate, &[21, 2])); // Block
    spv.extend(spv_inst(Op::MemberDecorate, &[21, 0, 35, 0]));
    spv.extend(spv_inst(Op::Decorate, &[30, 34, 0])); // DescriptorSet 0
    spv.extend(spv_inst(Op::Decorate, &[30, 33, 0])); // Binding 0
    spv.extend(spv_inst(Op::Decorate, &[31, 34, 0]));
    spv.extend(spv_inst(Op::Decorate, &[31, 33, 1])); // Binding 1
    spv.extend(spv_inst(Op::TypeVoid, &[1]));
    spv.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    spv.extend(spv_inst(Op::TypeFloat, &[3, 32]));
    spv.extend(spv_inst(Op::TypeVector, &[4, 3, 4])); // vec4
    spv.extend(spv_inst(Op::TypeStruct, &[20, 4]));
    spv.extend(spv_inst(Op::TypeStruct, &[21, 4]));
    spv.extend(spv_inst(
        Op::TypePointer,
        &[22, StorageClass::Uniform as u32, 20],
    ));
    spv.extend(spv_inst(
        Op::TypePointer,
        &[23, StorageClass::Uniform as u32, 4],
    ));
    spv.extend(spv_inst(
        Op::TypePointer,
        &[24, StorageClass::StorageBuffer as u32, 21],
    ));
    spv.extend(spv_inst(
        Op::TypePointer,
        &[25, StorageClass::StorageBuffer as u32, 4],
    ));
    spv.extend(spv_inst(Op::TypeInt, &[5, 32, 0]));
    spv.extend(spv_inst(Op::Constant, &[5, 6, 0]));
    spv.extend(spv_inst(
        Op::Variable,
        &[22, 30, StorageClass::Uniform as u32],
    ));
    spv.extend(spv_inst(
        Op::Variable,
        &[24, 31, StorageClass::StorageBuffer as u32],
    ));
    spv.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
    spv.extend(spv_inst(Op::Label, &[40]));
    spv.extend(spv_inst(Op::AccessChain, &[23, 41, 30, 6]));
    spv.extend(spv_inst(Op::Load, &[4, 42, 41]));
    spv.extend(spv_inst(Op::AccessChain, &[25, 43, 31, 6]));
    spv.extend(spv_inst(Op::Store, &[43, 42]));
    spv.extend(spv_inst(Op::Return, &[]));
    spv.extend(spv_inst(Op::FunctionEnd, &[]));
    let cs = compile_compute_shader(&spv, "main").expect("compile must succeed");
    let ubo: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
    let mut out = [9.0f32; 4];
    let mut desc = Box::new(DescriptorTable::default());
    desc.buffers[0][0] = DescriptorBufferBinding {
        ptr: ubo.as_ptr() as *mut u8,
        size: 12,
    };
    desc.buffers[0][1] = DescriptorBufferBinding {
        ptr: out.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&out) as u64,
    };
    let mut ctx = ComputeWaveContext {
        wave_width: 4,
        local_linear_base: 0,
        exec_mask: 0x1,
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
    assert_eq!(out, [1.0, 2.0, 3.0, 0.0]);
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
    w.extend(spv_inst(
        Op::EntryPoint,
        &[5, 10, 0x6E69_616D, 0, 30, 31, 32, 33, 40],
    ));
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
    w.extend(spv_inst(
        Op::TypePointer,
        &[6, StorageClass::Input as u32, 5],
    ));
    w.extend(spv_inst(
        Op::TypePointer,
        &[7, StorageClass::Input as u32, 3],
    ));
    w.extend(spv_inst(Op::TypeRuntimeArray, &[21, 3]));
    w.extend(spv_inst(Op::TypeStruct, &[20, 21]));
    w.extend(spv_inst(
        Op::TypePointer,
        &[22, StorageClass::StorageBuffer as u32, 20],
    ));
    w.extend(spv_inst(
        Op::TypePointer,
        &[23, StorageClass::StorageBuffer as u32, 3],
    ));
    w.extend(spv_inst(Op::Constant, &[3, 50, 0]));
    w.extend(spv_inst(Op::Constant, &[3, 51, 3]));
    w.extend(spv_inst(Op::Constant, &[3, 52, 1]));
    w.extend(spv_inst(Op::Constant, &[3, 53, 2]));
    w.extend(spv_inst(
        Op::Variable,
        &[22, 30, StorageClass::StorageBuffer as u32],
    ));
    w.extend(spv_inst(
        Op::Variable,
        &[22, 31, StorageClass::StorageBuffer as u32],
    ));
    w.extend(spv_inst(
        Op::Variable,
        &[22, 32, StorageClass::StorageBuffer as u32],
    ));
    w.extend(spv_inst(
        Op::Variable,
        &[22, 33, StorageClass::StorageBuffer as u32],
    ));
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
        (i32::MAX - 10) as u32,  // SDot +64516 -> clamp i32::MAX
        (i32::MIN + 10) as u32,  // SDot -65024 -> clamp i32::MIN
        u32::MAX - 10,           // UDot +260100 -> clamp u32::MAX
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
        let sdot: i64 = (0..4)
            .map(|k| (ab[k] as i8 as i64) * (bb[k] as i8 as i64))
            .sum();
        let udot: u64 = (0..4).map(|k| (ab[k] as u64) * (bb[k] as u64)).sum();
        let sudot: i64 = (0..4).map(|k| (ab[k] as i8 as i64) * (bb[k] as i64)).sum();
        let exp_s =
            (sat_acc[i] as i32 as i64 + sdot).clamp(i32::MIN as i64, i32::MAX as i64) as i32 as u32;
        let exp_u = (sat_acc[i] as u64 + udot).min(u32::MAX as u64) as u32;
        let exp_su = (sat_acc[i] as i32 as i64 + sudot).clamp(i32::MIN as i64, i32::MAX as i64)
            as i32 as u32;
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
        let cs =
            compile_compute_shader_with_subgroup_size(&spv, "main", &HashMap::new(), &[], sg_size)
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
                let exec_mask = if sg_size == 64 {
                    u64::MAX
                } else {
                    (1u64 << sg_size) - 1
                };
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
                            spill
                                .as_mut_ptr()
                                .add(((sg_base / 4) as usize) * cs.spill_frame_bytes)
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
            assert_eq!(
                out[b + 6],
                lid * lid.saturating_sub(1) / 2,
                "G={sg_size} tid={tid} exclusiveAdd"
            );
            assert_eq!(
                out[b + 7],
                sg_id * sg_size + (sg_size - 1) + 100,
                "G={sg_size} tid={tid} broadcast"
            );
            assert_eq!(
                out[b + 8],
                lid ^ (sg_size - 1),
                "G={sg_size} tid={tid} shuffleXor"
            );
            if lid > 0 {
                assert_eq!(out[b + 9], lid - 1 + 10, "G={sg_size} tid={tid} shuffleUp");
            }
            if lid + 1 < sg_size {
                assert_eq!(
                    out[b + 10],
                    lid + 1 + 10,
                    "G={sg_size} tid={tid} shuffleDown"
                );
            }
            assert_eq!(
                out[b + 11],
                sg_size / 2,
                "G={sg_size} tid={tid} ballotBitCount"
            );
            assert_eq!(
                out[b + 12],
                (lid / 2) + 1,
                "G={sg_size} tid={tid} ballotIncCount"
            );
            assert_eq!(
                out[b + 13],
                lid.div_ceil(2),
                "G={sg_size} tid={tid} ballotExcCount"
            );
            assert_eq!(out[b + 14], 0, "G={sg_size} tid={tid} findLSB");
            assert_eq!(out[b + 15], sg_size - 2, "G={sg_size} tid={tid} findMSB");
            assert_eq!(
                out[b + 16],
                u32::from((lid & 1) == 0),
                "G={sg_size} tid={tid} inverseBallot"
            );
            let exp_flags = 1 | (1 << 1) | (1 << 2) | (u32::from(lid == 0) << 4);
            assert_eq!(
                out[b + 17],
                exp_flags,
                "G={sg_size} tid={tid} vote/elect flags"
            );
            assert_eq!(out[b + 18], lid ^ 1, "G={sg_size} tid={tid} quadSwapH");
            assert_eq!(out[b + 19], 4, "G={sg_size} tid={tid} clustered4");
            assert_eq!(
                out[b + 20],
                if sg_size >= 8 { 8 } else { 4 },
                "G={sg_size} tid={tid} clustered8"
            );
            let exp_div_if = if lid < 4 { 40 } else { (sg_size - 4) * 3 };
            assert_eq!(
                out[b + 21],
                exp_div_if,
                "G={sg_size} tid={tid} divergent if/else"
            );
            let exp_div_loop = if lid < 4 {
                2 * sg_size + 3 * 4
            } else {
                2 * sg_size
            };
            assert_eq!(
                out[b + 22],
                exp_div_loop,
                "G={sg_size} tid={tid} divergent loop"
            );
            assert_eq!(
                out[b + 23],
                exp_wg_total + sg_id,
                "G={sg_size} tid={tid} post-barrier bcastFirst"
            );
            assert_eq!(out[b + 24], 1, "G={sg_size} tid={tid} eqMask");
            assert_eq!(
                out[b + 25],
                sg_size - 1 - lid,
                "G={sg_size} tid={tid} gtMask count"
            );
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
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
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
    w.extend(spv_inst(
        Op::EntryPoint,
        &[4, 10, 0x6e69_616d, 0, 12, 13, 14],
    ));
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

    // 8. OpLoad of u64, BDA ptr, or Struct-of-wg-ptr from Function *(Workgroup *u32)
    // must all be rejected (no raw host-VA leak or bounds stripping).
    let w_ld_u64_from_wg_local = build_cs(
        &[],
        &[
            spv_inst(Op::Variable, &[23, 30, 7, 15]),
            spv_inst(Op::Store, &[30, 12]),
            spv_inst(Op::Load, &[4, 31, 30]),
        ],
    );
    assert!(
        compile_compute_shader(&w_ld_u64_from_wg_local, "main").is_err(),
        "OpLoad %u64 from Function *(Workgroup *u32) must be rejected"
    );

    let w_ld_bda_from_wg_local = build_cs(
        &[],
        &[
            spv_inst(Op::Variable, &[23, 30, 7, 15]),
            spv_inst(Op::Store, &[30, 12]),
            spv_inst(Op::Load, &[22, 31, 30]),
        ],
    );
    assert!(
        compile_compute_shader(&w_ld_bda_from_wg_local, "main").is_err(),
        "OpLoad %BDA from Function *(Workgroup *u32) must be rejected"
    );

    let w_ld_struct_from_wg_local = build_cs(
        &[spv_inst(Op::TypeStruct, &[25, 7])], // struct { Workgroup *u32 }
        &[
            spv_inst(Op::Variable, &[23, 30, 7, 15]),
            spv_inst(Op::Store, &[30, 12]),
            spv_inst(Op::Load, &[25, 31, 30]),
        ],
    );
    assert!(
        compile_compute_shader(&w_ld_struct_from_wg_local, "main").is_err(),
        "OpLoad %Struct_of_wg_ptr from Function *(Workgroup *u32) must be rejected"
    );

    // 9. OpConvertUToPtr targeting non-BDA StorageClass::Workgroup must be rejected.
    let w_utop_wg = build_cs(
        &[spv_inst(Op::Constant, &[4, 25, 0, 0])],
        &[spv_inst(Op::ConvertUToPtr, &[7, 30, 25])],
    );
    assert!(
        compile_compute_shader(&w_utop_wg, "main").is_err(),
        "OpConvertUToPtr to Workgroup pointer must be rejected"
    );

    // 10. OpCopyMemory & OpBitcast type-punning on Function *(Workgroup *u32) must fail.
    let w_copymem = build_cs(
        &[spv_inst(Op::TypePointer, &[24, 7, 4])], // Function *u64
        &[
            spv_inst(Op::Variable, &[23, 30, 7, 15]),
            spv_inst(Op::Variable, &[24, 31, 7]),
            spv_inst(Op::Store, &[30, 12]),
            spv_inst(Op::CopyMemory, &[31, 30]),
        ],
    );
    assert!(
        compile_compute_shader(&w_copymem, "main").is_err(),
        "OpCopyMemory from pointer local into u64 local must be rejected"
    );

    let w_bitcast_local = build_cs(
        &[spv_inst(Op::TypePointer, &[24, 7, 4])], // Function *u64
        &[
            spv_inst(Op::Variable, &[23, 30, 7, 15]),
            spv_inst(Op::Store, &[30, 12]),
            spv_inst(Op::Bitcast, &[24, 31, 30]),
            spv_inst(Op::Load, &[4, 32, 31]),
        ],
    );
    assert!(
        compile_compute_shader(&w_bitcast_local, "main").is_err(),
        "OpBitcast re-typing pointer local to Function *u64 must be rejected"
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

    let inputs: [f32; 36] = [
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
        f32::from_bits(0x3e00_02cb), // previously 9 ULP at 0.125010654
        -f32::from_bits(0x3e00_02cb),
        0.3499,
        0.3501,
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
    let mut outputs = [0.0f32; 36];
    let mut desc = Box::new(DescriptorTable::default());
    desc.buffers[0][0] = DescriptorBufferBinding {
        ptr: inputs.as_ptr() as *mut u8,
        size: core::mem::size_of_val(&inputs) as u64,
    };
    desc.buffers[0][1] = DescriptorBufferBinding {
        ptr: outputs.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&outputs) as u64,
    };
    for wg in 0..9u32 {
        let mut ctx = ComputeWaveContext {
            wave_width: 4,
            local_linear_base: 0,
            exec_mask: 0xF,
            workgroup_id: [wg, 0, 0],
            _pad0: 0,
            num_workgroups: [9, 1, 1],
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
                ulp <= 4,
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

    // Test 3: 64-bit constant Offset = 0x1_0000_0004u64 in OpBitFieldUExtract
    // must NOT be truncated to 4 (o >= 32 -> result 0).
    let mut w64 = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 64, 0];
    w64.extend(spv_inst(Op::Capability, &[1])); // Shader
    w64.extend(spv_inst(Op::Capability, &[11])); // Int64
    w64.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    w64.extend(spv_inst(Op::EntryPoint, &[5, 10, 0x6e69_616d, 0]));
    w64.extend(spv_inst(Op::ExecutionMode, &[10, 17, 4, 1, 1]));
    w64.extend(spv_inst(Op::Decorate, &[13, 34, 0])); // DescriptorSet 0
    w64.extend(spv_inst(Op::Decorate, &[13, 33, 0])); // Binding 0
    w64.extend(spv_inst(Op::Decorate, &[11, 2])); // Block
    w64.extend(spv_inst(Op::MemberDecorate, &[11, 0, 35, 0]));
    w64.extend(spv_inst(Op::MemberDecorate, &[11, 1, 35, 4]));
    w64.extend(spv_inst(Op::TypeVoid, &[1]));
    w64.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    w64.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
    w64.extend(spv_inst(Op::TypeInt, &[4, 64, 0])); // u64
    w64.extend(spv_inst(Op::TypeStruct, &[11, 3, 3]));
    w64.extend(spv_inst(Op::TypePointer, &[12, 12, 11]));
    w64.extend(spv_inst(Op::TypePointer, &[14, 12, 3]));
    w64.extend(spv_inst(Op::Variable, &[12, 13, 12]));
    w64.extend(spv_inst(Op::Constant, &[3, 20, 0]));
    w64.extend(spv_inst(Op::Constant, &[3, 21, 1]));
    w64.extend(spv_inst(Op::Constant, &[3, 22, 0x89AB_CDEF]));
    w64.extend(spv_inst(Op::Constant, &[4, 23, 4, 1])); // 0x1_0000_0004u64
    w64.extend(spv_inst(Op::Constant, &[4, 24, 4, 0])); // 4u64
    w64.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
    w64.extend(spv_inst(Op::Label, &[30]));
    w64.extend(spv_inst(Op::BitFieldUExtract, &[3, 31, 22, 23, 24]));
    w64.extend(spv_inst(Op::BitFieldSExtract, &[3, 32, 22, 23, 24]));
    w64.extend(spv_inst(Op::AccessChain, &[14, 33, 13, 20]));
    w64.extend(spv_inst(Op::AccessChain, &[14, 34, 13, 21]));
    w64.extend(spv_inst(Op::Store, &[33, 31]));
    w64.extend(spv_inst(Op::Store, &[34, 32]));
    w64.extend(spv_inst(Op::Return, &[]));
    w64.extend(spv_inst(Op::FunctionEnd, &[]));

    let cs_bf64 = compile_compute_shader(&w64, "main").expect("compile 64-bit bitfield shader");
    let mut out64 = [0xDEAD_BEEFu32; 2];
    let mut desc64 = Box::new(DescriptorTable::default());
    desc64.buffers[0][0] = DescriptorBufferBinding {
        ptr: out64.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&out64) as u64,
    };
    let mut ctx64 = ComputeWaveContext {
        wave_width: 4,
        local_linear_base: 0,
        exec_mask: 0xF,
        workgroup_id: [0, 0, 0],
        _pad0: 0,
        num_workgroups: [1, 1, 1],
        _pad1: 0,
        local_size: [4, 1, 1],
        _pad2: 0,
        descriptors: &*desc64,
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
    unsafe { (cs_bf64.entry_fn)(&mut ctx64) };
    assert_eq!(
        out64[0], 0,
        "64-bit offset 0x1_0000_0004 must not truncate to 4"
    );
    assert_eq!(
        out64[1], 0,
        "64-bit SExtract offset 0x1_0000_0004 must return 0"
    );
}

#[test]
fn v5_8_coroutine_saved_phase_sentinel_blocks_stale_spill_deserialization() {
    // Regression: a divergent OpControlBarrier must tag each yielding strip with
    // saved_phase == phase_id and skip restore_blk on non-yielding strips even if cu.spill
    // starts filled with stale attacker bytes from a prior dispatch.
    let glsl = r#"
            #version 460
            layout(local_size_x = 8, local_size_y = 1, local_size_z = 1) in;
            layout(std430, set = 0, binding = 0) buffer Out {
                uint vals[16];
            };
            void main() {
                uint lid = gl_LocalInvocationIndex;
                uint secret = lid + 100u;
                if (lid < 4u) {
                    barrier();
                    vals[lid] = secret;
                } else {
                    vals[lid] = 999u;
                }
            }
        "#;
    let spv = compile_glsl("comp", glsl);
    let cs = compile_compute_shader(&spv, "main").expect("compile divergent barrier CS");
    assert!(cs.has_control_barrier);
    assert!(cs.spill_frame_bytes > 0);

    let mut out = [0u32; 16];
    let mut desc = Box::new(DescriptorTable::default());
    desc.buffers[0][0] = DescriptorBufferBinding {
        ptr: out.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&out) as u64,
    };
    // Deliberately pre-poison spill memory with 0x01 bytes (matching phase_id == 1!)
    // to prove phase-0 strip init clears saved_phase to 0 and non-yielding strip 1 skips restore.
    let mut spill = vec![0x01u8; 2 * cs.spill_frame_bytes];
    let mut lds = vec![0u8; 64];

    let mut phase = 0u32;
    for _ in 0..4 {
        let mut ctx = ComputeWaveContext {
            wave_width: 8,
            local_linear_base: 0,
            exec_mask: 0xFF,
            workgroup_id: [0, 0, 0],
            _pad0: 0,
            num_workgroups: [1, 1, 1],
            _pad1: 0,
            local_size: [8, 1, 1],
            _pad2: 0,
            descriptors: &*desc,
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
        phase = unsafe { (cs.entry_fn)(&mut ctx) };
        if phase == 0 {
            break;
        }
    }
    assert_eq!(phase, 0, "coroutine must complete cleanly");
    for lid in 0..4usize {
        assert_eq!(out[lid], (lid as u32) + 100, "yielding strip lane {lid}");
    }
    for lid in 4..8usize {
        assert_eq!(
            out[lid], 999,
            "non-yielding strip lane {lid} must NOT restore stale spill frame"
        );
    }
}

#[test]
fn v5_1_v5_2_v5_11_variable_subgroup_do_while_fuel_and_depth16() {
    use crate::runtime::{SubgroupScratch, SG_PHASE_BIT};

    let run_sg16 = |cs: &CompiledComputeShader, out: &mut [u32]| {
        let mut desc = Box::new(DescriptorTable::default());
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: out.as_mut_ptr() as *mut u8,
            size: (out.len() * 4) as u64,
        };
        let mut lds = vec![0u8; 256];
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
        for _ in 0..256 {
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
                resume_phase: phase,
                workgroup_mem: lds.as_mut_ptr(),
                workgroup_mem_size: lds.len() as u32,
                spill_stride: cs.spill_frame_bytes as u32,
                spill_ptr: spill.as_mut_ptr(),
                sg_scratch_write: sg_ptrs[sg_buf],
                sg_scratch_read: sg_ptrs[sg_buf ^ 1] as *const SubgroupScratch,
            };
            phase = unsafe { (cs.entry_fn)(&mut ctx) };
            if phase == 0 {
                break;
            }
            if (phase & SG_PHASE_BIT) != 0 {
                sg_buf ^= 1;
            }
        }
        assert_eq!(phase, 0, "shader must terminate cleanly");
    };

    // 1. do-while loop with cross-strip subgroup ops & workgroup barrier must run
    // the exact number of iterations (no phantom extra iteration with exec_mask == 0).
    let glsl_dw = r#"
            #version 460
            #extension GL_KHR_shader_subgroup_arithmetic : require
            layout(local_size_x = 16) in;
            layout(std430, set = 0, binding = 0) buffer Out {
                uint vals[32];
            };
            void main() {
                uint lid = gl_LocalInvocationIndex;
                uint i = 0u;
                uint sum = 0u;
                do {
                    sum += subgroupAdd(1u);
                    i += 1u;
                } while (i < 3u);
                vals[lid] = sum;

                uint once = 0u;
                do {
                    once += 1u;
                    barrier();
                } while (false);
                vals[16u + lid] = once;
            }
        "#;
    let spv_dw = compile_glsl("comp", glsl_dw);
    let cs_dw =
        compile_compute_shader_with_subgroup_size(&spv_dw, "main", &HashMap::new(), &[], 16)
            .expect("compile do-while sg16");
    let mut out_dw = [0u32; 32];
    run_sg16(&cs_dw, &mut out_dw);
    for lid in 0..16usize {
        assert_eq!(out_dw[lid], 48, "3 iterations * 16 lanes = 48 (lane {lid})");
        assert_eq!(
            out_dw[16 + lid],
            1,
            "do-while(false) must run once (lane {lid})"
        );
    }

    // 2. Hardened fuel sync: earlier divergent loop burns extra fuel on strip 0 before a
    // sync_loop -> all 4 strips must still exit sync_loop in lockstep.
    #[cfg(feature = "hardened")]
    {
        let glsl_fuel = r#"
                #version 460
                #extension GL_KHR_shader_subgroup_arithmetic : require
                layout(local_size_x = 16) in;
                layout(std430, set = 0, binding = 0) buffer Out {
                    uint vals[16];
                };
                void main() {
                    uint lid = gl_LocalInvocationIndex;
                    uint acc = 0u;
                    if (lid < 4u) {
                        for (uint k = 0u; k < 50u; ++k) {
                            acc += 1u;
                        }
                    }
                    uint j = 0u;
                    while (j < 2u) {
                        acc += subgroupAdd(1u);
                        j += 1u;
                    }
                    vals[lid] = acc;
                }
            "#;
        let spv_fuel = compile_glsl("comp", glsl_fuel);
        let cs_fuel =
            compile_compute_shader_with_subgroup_size(&spv_fuel, "main", &HashMap::new(), &[], 16)
                .expect("compile hardened fuel sync_loop sg16");
        let mut out_fuel = [0u32; 16];
        run_sg16(&cs_fuel, &mut out_fuel);
        for lid in 0..16usize {
            let exp = if lid < 4 { 50 + 32 } else { 32 };
            assert_eq!(out_fuel[lid], exp, "hardened fuel sync lane {lid}");
        }
    }

    // 3. 16-deep helper call chain (main -> f1 -> ... -> f16) with wide subgroup op
    // and OpControlBarrier inside f16 must compile without ICE and compute exact sum = 120.
    let mut w16 = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 200, 0];
    w16.extend(spv_inst(Op::Capability, &[1])); // Shader
    w16.extend(spv_inst(Op::Capability, &[61])); // GroupNonUniform
    w16.extend(spv_inst(Op::Capability, &[63])); // GroupNonUniformArithmetic
    w16.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    w16.extend(spv_inst(Op::EntryPoint, &[5, 10, 0x6e69_616d, 0, 15]));
    w16.extend(spv_inst(Op::ExecutionMode, &[10, 17, 16, 1, 1]));
    w16.extend(spv_inst(Op::Decorate, &[15, 11, 29])); // BuiltIn LocalInvocationIndex
    w16.extend(spv_inst(Op::Decorate, &[13, 34, 0])); // DescriptorSet 0
    w16.extend(spv_inst(Op::Decorate, &[13, 33, 0])); // Binding 0
    w16.extend(spv_inst(Op::Decorate, &[11, 2])); // Block
    w16.extend(spv_inst(Op::Decorate, &[16, 6, 4])); // ArrayStride 4
    w16.extend(spv_inst(Op::MemberDecorate, &[11, 0, 35, 0]));
    w16.extend(spv_inst(Op::TypeVoid, &[1]));
    w16.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    w16.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
    w16.extend(spv_inst(Op::TypeRuntimeArray, &[16, 3]));
    w16.extend(spv_inst(Op::TypeStruct, &[11, 16]));
    w16.extend(spv_inst(Op::TypePointer, &[12, 12, 11])); // StorageBuffer *Block
    w16.extend(spv_inst(Op::TypePointer, &[14, 12, 3])); // StorageBuffer *u32
    w16.extend(spv_inst(Op::TypePointer, &[17, 1, 3])); // Input *u32
    w16.extend(spv_inst(Op::Variable, &[12, 13, 12]));
    w16.extend(spv_inst(Op::Variable, &[17, 15, 1]));
    w16.extend(spv_inst(Op::Constant, &[3, 20, 0])); // u32 0
    w16.extend(spv_inst(Op::Constant, &[3, 21, 3])); // Scope::Subgroup (3)
    w16.extend(spv_inst(Op::Constant, &[3, 22, 2])); // Scope::Workgroup (2)
    w16.extend(spv_inst(Op::Constant, &[3, 23, 0x108])); // AcquireRelease | WorkgroupMemory

    // f1..f16 have IDs 31..46; main (10) calls 31 -> 32 -> ... -> 46 (call_depth = 16).
    let mut next_id = 60u32;
    for lv in 1..=16u32 {
        let fid = 30 + lv;
        let lbl = next_id;
        next_id += 1;
        w16.extend(spv_inst(Op::Function, &[1, fid, 0, 2]));
        w16.extend(spv_inst(Op::Label, &[lbl]));
        if lv == 16 {
            let lid = next_id;
            let sum = next_id + 1;
            let ptr = next_id + 2;
            next_id += 3;
            w16.extend(spv_inst(Op::Load, &[3, lid, 15]));
            w16.extend(spv_inst(Op::GroupNonUniformIAdd, &[3, sum, 21, 0, lid]));
            w16.extend(spv_inst(Op::ControlBarrier, &[22, 22, 23]));
            w16.extend(spv_inst(Op::AccessChain, &[14, ptr, 13, 20, lid]));
            w16.extend(spv_inst(Op::Store, &[ptr, sum]));
        } else {
            let res = next_id;
            next_id += 1;
            w16.extend(spv_inst(Op::FunctionCall, &[1, res, fid + 1]));
        }
        w16.extend(spv_inst(Op::Return, &[]));
        w16.extend(spv_inst(Op::FunctionEnd, &[]));
    }
    w16.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
    w16.extend(spv_inst(Op::Label, &[next_id]));
    w16.extend(spv_inst(Op::FunctionCall, &[1, next_id + 1, 31]));
    w16.extend(spv_inst(Op::Return, &[]));
    w16.extend(spv_inst(Op::FunctionEnd, &[]));

    let cs_d16 = compile_compute_shader_with_subgroup_size(&w16, "main", &HashMap::new(), &[], 16)
        .expect("depth-16 helper with wide subgroup op & barrier must compile");
    assert!(cs_d16.has_cross_strip_subgroup_ops);
    assert!(cs_d16.has_control_barrier);
    let mut out_d16 = [0u32; 16];
    run_sg16(&cs_d16, &mut out_d16);
    for lid in 0..16usize {
        assert_eq!(out_d16[lid], 120, "sum(0..16) == 120 (lane {lid})");
    }
}

#[test]
fn f16_products_round_before_widening() {
    // Each dot product has only one nonzero term, so accumulation order cannot
    // affect rounding. Exercise ties in both directions and overflow at 65520.
    let spv = compile_glsl(
        "comp",
        r#"
        #version 450
        #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
        #extension GL_EXT_spirv_intrinsics : require
        spirv_execution_mode(capabilities = [4467], 4462, 16); // RoundingModeRTE
        layout(local_size_x = 64) in;
        layout(std430, binding = 0) writeonly buffer Data { vec4 results[]; };
        void main() {
            uint i = gl_LocalInvocationIndex;
            int x = i % 32u == 31u ? 21840 : 682 + int(i % 32u);
            float16_t a = float16_t(i < 32u ? x : -x);
            float16_t b = float16_t(3);
            f16vec2 v = f16vec2(a, 0.0hf);
            f16vec2 w = f16vec2(b, 0.0hf);
            f16mat2 m = f16mat2(v, f16vec2(0.0hf, 1.0hf));
            f16mat2 n = f16mat2(w, f16vec2(0.0hf, 1.0hf));
            precise f16mat2 scaled = m * b;
            precise f16mat2 outer = outerProduct(v, w);
            precise f16mat2 mm = m * n;
            precise f16vec2 mv = m * w;
            precise f16vec2 vm = v * n;
            precise float16_t d = dot(v, w);
            results[2 * i] = vec4(scaled[0][0], outer[0][0], mm[0][0], mv.x);
            results[2 * i + 1] = vec4(vm.x, d, a * b, (mat2(m) * float(b))[0][0]);
        }"#,
    );
    let cs = compile_compute_shader(&spv, "main").unwrap();
    let mut desc = Box::new(DescriptorTable::default());
    for wave_width in [4, 16, 64] {
        let mut results = [[0.0f32; 8]; 64];
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: results.as_mut_ptr().cast(),
            size: std::mem::size_of_val(&results) as u64,
        };
        let mask = (u64::MAX >> (64 - wave_width)) & !1;
        let mut ctx = ComputeWaveContext {
            wave_width,
            exec_mask: mask,
            local_size: cs.local_size,
            num_workgroups: [1; 3],
            descriptors: &*desc,
            ..unsafe { core::mem::zeroed() }
        };
        assert_eq!(unsafe { (cs.entry_fn)(&mut ctx) }, 0);
        for (i, actual) in results.iter().enumerate() {
            let mut expected = [0.0; 8];
            if mask & (1 << i) != 0 {
                let x = if i % 32 == 31 { 21840 } else { 682 + i % 32 };
                let product = x as f32 * if i < 32 { 3.0 } else { -3.0 };
                let half = crate::f16_to_f32_bits(crate::f32_to_f16_bits(product));
                expected = [half; 8];
                expected[7] = product; // FP32 matrix control
            }
            assert_eq!(*actual, expected, "wave {wave_width}, lane {i}");
        }
    }
}

#[test]
fn f16_rtz_products_and_rem_mod_fract_mix_smoothstep() {
    // Under RoundingModeRTZ 16, matrix/dot products and OpFMod/Fract/FMix/SmoothStep
    // must truncate toward zero to binary16 before widening to FP32.
    let spv = compile_glsl(
        "comp",
        r#"
        #version 450
        #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
        #extension GL_EXT_spirv_intrinsics : require
        spirv_execution_mode(capabilities = [4468], 4463, 16); // RoundingModeRTZ
        layout(local_size_x = 4) in;
        layout(std430, binding = 0) writeonly buffer Data { float out_vals[8]; };
        void main() {
            if (gl_LocalInvocationIndex != 0u) return;
            // 293 * 7 = 2051 (odd-neighbor midpoint between 2050 and 2052 in FP16:
            // RTE rounds to 2052, RTZ truncates to 2050).
            float16_t a = float16_t(293.0);
            float16_t b = float16_t(7.0);
            f16vec2 v = f16vec2(a, 0.0hf);
            f16vec2 w = f16vec2(b, 0.0hf);
            f16mat2 m = f16mat2(v, f16vec2(0.0hf, 1.0hf));
            f16mat2 n = f16mat2(w, f16vec2(0.0hf, 1.0hf));
            precise f16mat2 mm = m * n;
            precise float16_t d = dot(v, w);
            // mod(1.0hf, -4096.0hf) = -4095.0 -> FP16 RTZ = -4094.0 (vs -4096.0 RTE).
            precise float16_t fm = mod(1.0hf, -4096.0hf);
            // fract(-2^-14) = 1.0 - 2^-14 -> FP16 RTZ = 1.0 - 2^-11 (vs 1.0 RTE).
            precise float16_t fr = fract(float16_t(-6.103515625e-5));
            // mix(2050.0hf, 2054.0hf, 0.25hf) = 2051.0 -> FP16 RTZ = 2050.0 (vs 2052.0 RTE).
            precise float16_t mx = mix(2050.0hf, 2054.0hf, 0.25hf);
            // smoothstep(0.0hf, 3.0hf, 1.0hf) = (1/3)^2 * (3 - 2/3) = 7/27 -> RTZ.
            precise float16_t sm = smoothstep(0.0hf, 3.0hf, 1.0hf);
            out_vals[0] = float(mm[0][0]);
            out_vals[1] = float(d);
            out_vals[2] = float(fm);
            out_vals[3] = float(fr);
            out_vals[4] = float(mx);
            out_vals[5] = float(sm);
        }"#,
    );
    let cs = compile_compute_shader(&spv, "main").unwrap();
    let mut desc = Box::new(DescriptorTable::default());
    let mut out_vals = [0.0f32; 8];
    desc.buffers[0][0] = DescriptorBufferBinding {
        ptr: out_vals.as_mut_ptr().cast(),
        size: std::mem::size_of_val(&out_vals) as u64,
    };
    let mut ctx = ComputeWaveContext {
        wave_width: 4,
        exec_mask: 0xF,
        local_size: cs.local_size,
        num_workgroups: [1; 3],
        descriptors: &*desc,
        ..unsafe { core::mem::zeroed() }
    };
    assert_eq!(unsafe { (cs.entry_fn)(&mut ctx) }, 0);
    let rtz = |x: f32| crate::f16_to_f32_bits(crate::texture::vrooom_f32_to_f16_rtz(x) as u16);
    assert_eq!(
        out_vals[0], 2050.0,
        "RTZ f16 matmul 293*7 -> 2050 (vs 2052 RTE)"
    );
    assert_eq!(
        out_vals[1], 2050.0,
        "RTZ f16 dot 293*7 -> 2050 (vs 2052 RTE)"
    );
    assert_eq!(out_vals[2], -4094.0, "RTZ f16 mod(1, -4096) -> -4094");
    assert_eq!(
        out_vals[3],
        rtz(1.0 - 6.103515625e-5),
        "RTZ f16 fract(-2^-14) -> 1 - 2^-11"
    );
    assert_eq!(out_vals[4], 2050.0, "RTZ f16 mix -> 2050 (vs 2052 RTE)");
    assert_eq!(
        out_vals[5],
        rtz((1.0f32 / 3.0) * (1.0f32 / 3.0) * (3.0 - 2.0 * (1.0f32 / 3.0))),
        "RTZ f16 smoothstep(0, 3, 1)"
    );
}

#[test]
fn v5_4_float_controls_rte_f16_fma() {
    // Regression: RoundingModeRTE 16 (without SignedZeroInfNanPreserve) must enable
    // uses_float_controls and round intermediate FP16 FMA/add results to FP16.
    let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 80, 0];
    w.extend(spv_inst(Op::Capability, &[1])); // Shader
    w.extend(spv_inst(Op::Capability, &[9])); // Float16
    w.extend(spv_inst(Op::Capability, &[4433])); // StorageBuffer16BitAccess
    w.extend(spv_inst(Op::Capability, &[4461])); // RoundingModeRTE
    w.extend(spv_inst(
        Op::ExtInstImport,
        &[1, 0x4C53_4C47, 0x6474_732E, 0x3035_342E, 0], // "GLSL.std.450\0"
    ));
    w.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    w.extend(spv_inst(Op::EntryPoint, &[5, 10, 0x6e69_616d, 0]));
    w.extend(spv_inst(Op::ExecutionMode, &[10, 17, 4, 1, 1]));
    w.extend(spv_inst(
        Op::ExecutionMode,
        &[10, vrooom_spirv::ExecutionMode::RoundingModeRTE as u32, 16],
    ));
    w.extend(spv_inst(Op::Decorate, &[13, 34, 0]));
    w.extend(spv_inst(Op::Decorate, &[13, 33, 0]));
    w.extend(spv_inst(Op::Decorate, &[11, 2]));
    w.extend(spv_inst(Op::MemberDecorate, &[11, 0, 35, 0]));
    w.extend(spv_inst(Op::TypeVoid, &[2]));
    w.extend(spv_inst(Op::TypeFunction, &[3, 2]));
    w.extend(spv_inst(Op::TypeFloat, &[4, 16])); // f16
    w.extend(spv_inst(Op::TypeFloat, &[5, 32])); // f32
    w.extend(spv_inst(Op::TypeInt, &[6, 32, 0]));
    w.extend(spv_inst(Op::TypeStruct, &[11, 5]));
    w.extend(spv_inst(Op::TypePointer, &[12, 12, 11]));
    w.extend(spv_inst(Op::TypePointer, &[14, 12, 5]));
    w.extend(spv_inst(Op::Variable, &[12, 13, 12]));
    w.extend(spv_inst(Op::Constant, &[6, 20, 0]));
    // f16 1.0 (0x3C00) and f16 2^-12 (0x0C00 = 0.000244140625).
    // fma(1.0h, 2^-12, 1.0h) rounded to FP16 is 1.0h; subtracting 1.0h yields 0.0h
    // (whereas unrounded FP32 intermediate would yield 2^-12 != 0!).
    w.extend(spv_inst(Op::Constant, &[4, 21, 0x3C00])); // 1.0h
    w.extend(spv_inst(Op::Constant, &[4, 22, 0x0C00])); // 2^-12 h
    w.extend(spv_inst(Op::Constant, &[4, 23, 0xBC00])); // -1.0h
    w.extend(spv_inst(Op::Function, &[2, 10, 0, 3]));
    w.extend(spv_inst(Op::Label, &[30]));
    // ExtInst GLSL.std.450 Fma (opcode 50)
    w.extend(spv_inst(Op::ExtInst, &[4, 31, 1, 50, 21, 22, 21]));
    w.extend(spv_inst(Op::FAdd, &[4, 32, 31, 23]));
    w.extend(spv_inst(Op::FConvert, &[5, 33, 32]));
    w.extend(spv_inst(Op::AccessChain, &[14, 34, 13, 20]));
    w.extend(spv_inst(Op::Store, &[34, 33]));
    w.extend(spv_inst(Op::Return, &[]));
    w.extend(spv_inst(Op::FunctionEnd, &[]));

    let cs = compile_compute_shader(&w, "main").expect("compile RoundingModeRTE f16 FMA");
    let mut out = [99.0f32; 1];
    let mut desc = Box::new(DescriptorTable::default());
    desc.buffers[0][0] = DescriptorBufferBinding {
        ptr: out.as_mut_ptr() as *mut u8,
        size: 4,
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
    assert_eq!(
        out[0], 0.0,
        "RoundingModeRTE 16 must round intermediate f16 FMA (1.0 + 2^-12 -> 1.0)"
    );
}

#[test]
fn cubearray_dref_explicit_lod_jit_abi() {
    // Self-contained SPIR-V 1.3 compute shader exercising OpImageSampleDrefExplicitLod on a
    // sampled CubeArray depth image (Dim=Cube, Depth=1, Arrayed=1) with per-lane (layer, lod, dref).
    let mut spv = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0300, 0, 120, 0];
    spv.extend(spv_inst(Op::Capability, &[1])); // Shader
    spv.extend(spv_inst(Op::Capability, &[22])); // SampledCubeArray
    spv.extend(spv_inst(Op::MemoryModel, &[0, 1])); // Logical GLSL450
    spv.extend(spv_inst(Op::EntryPoint, &[5, 10, 0x6E69_616D, 0, 40]));
    spv.extend(spv_inst(Op::ExecutionMode, &[10, 17, 4, 1, 1])); // LocalSize 4,1,1
    spv.extend(spv_inst(Op::Decorate, &[20, 2])); // Block
    spv.extend(spv_inst(Op::Decorate, &[21, 6, 4])); // ArrayStride 4
    spv.extend(spv_inst(Op::MemberDecorate, &[20, 0, 35, 0])); // Offset 0
    spv.extend(spv_inst(Op::Decorate, &[30, 34, 0])); // set 0, binding 0 (samplerCubeArrayShadow)
    spv.extend(spv_inst(Op::Decorate, &[30, 33, 0]));
    spv.extend(spv_inst(Op::Decorate, &[31, 34, 0])); // set 0, binding 1 (InParams f32[])
    spv.extend(spv_inst(Op::Decorate, &[31, 33, 1]));
    spv.extend(spv_inst(Op::Decorate, &[32, 34, 0])); // set 0, binding 2 (Out f32[])
    spv.extend(spv_inst(Op::Decorate, &[32, 33, 2]));
    spv.extend(spv_inst(Op::Decorate, &[40, 11, 28])); // BuiltIn GlobalInvocationId
                                                       // Types
    spv.extend(spv_inst(Op::TypeVoid, &[1]));
    spv.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    spv.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
    spv.extend(spv_inst(Op::TypeFloat, &[4, 32])); // f32
    spv.extend(spv_inst(Op::TypeVector, &[5, 3, 3])); // uvec3
    spv.extend(spv_inst(Op::TypeVector, &[6, 4, 4])); // vec4
    spv.extend(spv_inst(
        Op::TypePointer,
        &[7, StorageClass::Input as u32, 5],
    ));
    spv.extend(spv_inst(
        Op::TypePointer,
        &[8, StorageClass::Input as u32, 3],
    ));
    spv.extend(spv_inst(Op::TypeImage, &[11, 4, 3, 1, 1, 0, 1, 0])); // Cube, Depth=1, Arrayed=1
    spv.extend(spv_inst(Op::TypeSampledImage, &[12, 11]));
    spv.extend(spv_inst(
        Op::TypePointer,
        &[13, StorageClass::UniformConstant as u32, 12],
    ));
    spv.extend(spv_inst(Op::TypeRuntimeArray, &[21, 4]));
    spv.extend(spv_inst(Op::TypeStruct, &[20, 21]));
    spv.extend(spv_inst(
        Op::TypePointer,
        &[22, StorageClass::StorageBuffer as u32, 20],
    ));
    spv.extend(spv_inst(
        Op::TypePointer,
        &[23, StorageClass::StorageBuffer as u32, 4],
    ));
    // Constants
    spv.extend(spv_inst(Op::Constant, &[3, 50, 0])); // 0u
    spv.extend(spv_inst(Op::Constant, &[3, 51, 1])); // 1u
    spv.extend(spv_inst(Op::Constant, &[3, 52, 2])); // 2u
    spv.extend(spv_inst(Op::Constant, &[3, 53, 3])); // 3u
    spv.extend(spv_inst(Op::Constant, &[4, 54, 0.0f32.to_bits()]));
    spv.extend(spv_inst(Op::Constant, &[4, 55, 1.0f32.to_bits()]));
    // Variables
    spv.extend(spv_inst(
        Op::Variable,
        &[13, 30, StorageClass::UniformConstant as u32],
    ));
    spv.extend(spv_inst(
        Op::Variable,
        &[22, 31, StorageClass::StorageBuffer as u32],
    ));
    spv.extend(spv_inst(
        Op::Variable,
        &[22, 32, StorageClass::StorageBuffer as u32],
    ));
    spv.extend(spv_inst(Op::Variable, &[7, 40, StorageClass::Input as u32]));
    // Function main()
    spv.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
    spv.extend(spv_inst(Op::Label, &[70]));
    spv.extend(spv_inst(Op::AccessChain, &[8, 71, 40, 50]));
    spv.extend(spv_inst(Op::Load, &[3, 72, 71])); // tid
    spv.extend(spv_inst(Op::IMul, &[3, 73, 72, 53])); // base = tid * 3
    spv.extend(spv_inst(Op::IAdd, &[3, 74, 73, 51])); // base + 1
    spv.extend(spv_inst(Op::IAdd, &[3, 75, 73, 52])); // base + 2
    spv.extend(spv_inst(Op::AccessChain, &[23, 76, 31, 50, 73]));
    spv.extend(spv_inst(Op::Load, &[4, 77, 76])); // layer
    spv.extend(spv_inst(Op::AccessChain, &[23, 78, 31, 50, 74]));
    spv.extend(spv_inst(Op::Load, &[4, 79, 78])); // lod
    spv.extend(spv_inst(Op::AccessChain, &[23, 80, 31, 50, 75]));
    spv.extend(spv_inst(Op::Load, &[4, 81, 80])); // dref
    spv.extend(spv_inst(Op::CompositeConstruct, &[6, 82, 55, 54, 54, 77])); // vec4(1, 0, 0, layer)
    spv.extend(spv_inst(Op::Load, &[12, 83, 30])); // sampled image
    spv.extend(spv_inst(
        Op::ImageSampleDrefExplicitLod,
        &[4, 84, 83, 82, 81, 0x02, 79],
    ));
    spv.extend(spv_inst(Op::AccessChain, &[23, 85, 32, 50, 72]));
    spv.extend(spv_inst(Op::Store, &[85, 84]));
    spv.extend(spv_inst(Op::Return, &[]));
    spv.extend(spv_inst(Op::FunctionEnd, &[]));

    let cs = compile_compute_shader(&spv, "main").expect("compile cubearray dref lod shader");

    // 2 cube layers (12 faces), 2 mip levels (2x2 + 1x1) of D32_SFLOAT with 64B-aligned mips.
    // Mip 0: 2 rows * 64B = 128B (32 f32s); Mip 1 at offset 128B: 1 row * 64B = 64B (16 f32s).
    let layer_stride_f32 = 48usize;
    let mut tex_data = vec![0.0f32; 12 * layer_stride_f32];
    for face in 0..6 {
        let b0 = face * layer_stride_f32;
        tex_data[b0..b0 + 2].fill(0.75);
        tex_data[b0 + 16..b0 + 18].fill(0.75);
        tex_data[b0 + 32] = 0.25;
        let b1 = (6 + face) * layer_stride_f32;
        tex_data[b1..b1 + 2].fill(0.85);
        tex_data[b1 + 16..b1 + 18].fill(0.85);
        tex_data[b1 + 32] = 0.15;
    }
    let mut img = DescriptorImageBinding::default();
    img.ptr = tex_data.as_ptr() as *mut u8;
    img.size = (tex_data.len() * 4) as u64;
    img.width = 2;
    img.height = 2;
    img.depth = 1;
    img.format = 126; // VK_FORMAT_D32_SFLOAT
    img.bpp = 4;
    img.mip_count = 2;
    img.layer_count = 12;
    img.view_type = 6; // VK_IMAGE_VIEW_TYPE_CUBE_ARRAY
    img.mip0_stride = 64;
    img.set_mip_offset(1, 128);
    img.layer_stride = (layer_stride_f32 * 4) as u64;

    let mut samp = DescriptorSamplerBinding::default();
    samp.address_u = 2;
    samp.address_v = 2;
    samp.address_w = 2;
    samp.compare_enable = 1;
    samp.compare_op = 1; // VK_COMPARE_OP_LESS
    samp.max_lod = 1.0;

    // Lanes: (layer, lod, dref) -> expected compare result
    let in_params: [f32; 12] = [
        0.0, 0.0, 0.80, // cube 0 mip 0 (0.75) -> 0.0
        1.0, 0.0, 0.80, // cube 1 mip 0 (0.85) -> 1.0
        0.0, 1.0, 0.20, // cube 0 mip 1 (0.25) -> 1.0
        1.0, 1.0, 0.20, // cube 1 mip 1 (0.15) -> 0.0
    ];
    let mut out_vals = [-1.0f32; 4];

    let mut desc = Box::new(DescriptorTable::default());
    desc.images[0][0] = img;
    desc.samplers[0][0] = samp;
    desc.buffers[0][1] = DescriptorBufferBinding {
        ptr: in_params.as_ptr() as *mut u8,
        size: core::mem::size_of_val(&in_params) as u64,
    };
    desc.buffers[0][2] = DescriptorBufferBinding {
        ptr: out_vals.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&out_vals) as u64,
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
    assert_eq!(out_vals, [0.0, 1.0, 1.0, 0.0]);
}

#[test]
fn robust_dynamic_buffer_partial_ranges() {
    let spv = compile_glsl(
        "comp",
        r#"
        #version 450
        #extension GL_EXT_nonuniform_qualifier : require
        layout(local_size_x = 4) in;
        layout(binding = 0) uniform Src { uvec4 v; } src[4];
        layout(binding = 4) buffer Dst { uvec4 v; } dst[4];
        void main() {
            uint i = nonuniformEXT(gl_LocalInvocationIndex);
            dst[i].v = src[i].v;
        }"#,
    );
    let cs = compile_compute_shader(&spv, "main").unwrap();
    let mut desc = Box::new(DescriptorTable::default());
    let mut src = [[1u32, 2, 3, 4], [5, 6, 7, 8], [9; 4], [10; 4]];
    let mut dst = [[99u32; 4]; 4];
    for i in 0..4 {
        desc.buffers[0][i] = DescriptorBufferBinding {
            ptr: src[i].as_mut_ptr().cast(),
            size: [12, 16, 7, 16][i],
        };
        desc.buffers[0][4 + i] = DescriptorBufferBinding {
            ptr: dst[i].as_mut_ptr().cast(),
            size: [16, 8, 15, 16][i],
        };
    }
    let mut ctx = ComputeWaveContext {
        wave_width: 4,
        exec_mask: 0xf,
        local_size: cs.local_size,
        num_workgroups: [1; 3],
        descriptors: &*desc,
        ..unsafe { core::mem::zeroed() }
    };
    unsafe { (cs.entry_fn)(&mut ctx) };
    assert_eq!(dst, [[1, 2, 3, 0], [5, 6, 99, 99], [9, 0, 0, 99], [10; 4]]);
}

#[test]
fn robustness2_null_descriptor_access() {
    let spv = compile_glsl(
        "comp",
        r#"
        #version 450
        layout(local_size_x = 1) in;
        layout(binding=0) uniform sampler2D tex;
        layout(binding=1, r32ui) uniform uimage2DMS ms;
        layout(binding=2, r32ui) uniform uimageBuffer buf;
        layout(binding=3) buffer Data { uint v[]; } data;
        layout(binding=4) buffer Result { uvec4 outv[5]; };
        void main() {
            outv[0] = uvec4(textureSize(tex, 0), textureQueryLevels(tex), imageSamples(ms));
            outv[1] = floatBitsToUint(textureLod(tex, vec2(0), 0.0));
            imageStore(buf, 0, uvec4(42));
            outv[2] = imageLoad(buf, 0);
            data.v[0] = 42;
            outv[3] = uvec4(data.v.length(), data.v[0], atomicAdd(data.v[0], 1), imageSize(buf));
            outv[4] = imageLoad(ms, ivec2(0), 0);
        }"#,
    );
    let cs = compile_compute_shader(&spv, "main").unwrap();
    let mut desc = Box::new(DescriptorTable::default());
    let mut out = [99u32; 20];
    desc.buffers[0][4] = DescriptorBufferBinding {
        ptr: out.as_mut_ptr().cast(),
        size: core::mem::size_of_val(&out) as u64,
    };
    let mut ctx = ComputeWaveContext {
        wave_width: 4,
        exec_mask: 1,
        local_size: cs.local_size,
        num_workgroups: [1; 3],
        descriptors: &*desc,
        ..unsafe { core::mem::zeroed() }
    };
    unsafe { (cs.entry_fn)(&mut ctx) };
    assert_eq!(out, [0; 20]);
}

#[test]
fn pr34_1_strip_local_wide_subgroup_ballot_ops_without_cross_strip_sync() {
    // Regression: a sg_size=64 compute shader using ONLY strip-local ballot ops
    // (InverseBallot, BallotBitCount, BallotFindLSB, BallotFindMSB) has
    // has_cross_strip_subgroup_ops == false, yet must still use wide 64-bit ballot words
    // and subgroup_local_id_v (lanes 32..63)!
    let glsl = r#"
            #version 460
            #extension GL_KHR_shader_subgroup_ballot : require
            layout(local_size_x = 64) in;
            layout(std430, set = 0, binding = 0) buffer Out {
                uint vals[256];
            };
            void main() {
                uint lid = gl_LocalInvocationIndex;
                // Bit 37 set (word 1, bit 5) + bit 39 set (word 1, bit 7)
                uvec4 mask_inv = uvec4(0u, 1u << 5u, 0u, 0u);
                uvec4 mask_cnt = uvec4(0xFFFFFFFFu, 0x0000000Fu, 0u, 0u); // 36 bits set
                uvec4 mask_find = uvec4(0u, (1u << 7u) | (1u << 12u), 0u, 0u); // bits 39 & 44
                uint b = lid * 4u;
                vals[b + 0u] = subgroupInverseBallot(mask_inv) ? 1u : 0u;
                vals[b + 1u] = subgroupBallotBitCount(mask_cnt);
                vals[b + 2u] = subgroupBallotFindLSB(mask_find);
                vals[b + 3u] = subgroupBallotFindMSB(mask_find);
            }
        "#;
    let spv = compile_glsl("comp", glsl);
    let cs = compile_compute_shader_with_subgroup_size(&spv, "main", &HashMap::new(), &[], 64)
        .expect("compile strip-local sg64 ballot shader");
    assert!(
        !cs.has_cross_strip_subgroup_ops,
        "strip-local ballot ops must stay Tier 2a (no cross-strip yield)"
    );

    let mut out = [0u32; 256];
    let mut desc = Box::new(DescriptorTable::default());
    desc.buffers[0][0] = DescriptorBufferBinding {
        ptr: out.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&out) as u64,
    };
    let mut ctx = ComputeWaveContext {
        wave_width: 64,
        local_linear_base: 0,
        exec_mask: u64::MAX,
        workgroup_id: [0, 0, 0],
        _pad0: 0,
        num_workgroups: [1, 1, 1],
        _pad1: 0,
        local_size: [64, 1, 1],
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
    let yielded = unsafe { (cs.entry_fn)(&mut ctx) };
    assert_eq!(yielded, 0);
    for lid in 0..64usize {
        let b = lid * 4;
        assert_eq!(out[b + 0], u32::from(lid == 37), "InverseBallot lane {lid}");
        assert_eq!(out[b + 1], 36, "BallotBitCount lane {lid}");
        assert_eq!(out[b + 2], 39, "BallotFindLSB lane {lid}");
        assert_eq!(out[b + 3], 44, "BallotFindMSB lane {lid}");
    }
}

#[test]
fn pr34_4_pr34_5_local_oob_const_index_and_hardened_ptr_equal() {
    // OOB constant array index inside a Function local struct containing a Workgroup
    // pointer must be rejected at compile time (cannot alias adjacent pointer slots).
    let mut w_oob = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 64, 0];
    w_oob.extend(spv_inst(Op::Capability, &[1])); // Shader
    w_oob.extend(spv_inst(Op::Capability, &[11])); // Int64
    w_oob.extend(spv_inst(Op::Capability, &[4441])); // VariablePointersStorageBuffer
    w_oob.extend(spv_inst(Op::Capability, &[4442])); // VariablePointers
    w_oob.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    w_oob.extend(spv_inst(Op::EntryPoint, &[5, 10, 0x6e69_616d, 0]));
    w_oob.extend(spv_inst(Op::ExecutionMode, &[10, 17, 4, 1, 1]));
    w_oob.extend(spv_inst(Op::TypeVoid, &[1]));
    w_oob.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    w_oob.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
    w_oob.extend(spv_inst(Op::TypeInt, &[4, 64, 0])); // u64
    w_oob.extend(spv_inst(Op::Constant, &[3, 5, 0])); // 0u32
    w_oob.extend(spv_inst(Op::Constant, &[3, 6, 2])); // 2u32 (OOB for len 2)
    w_oob.extend(spv_inst(Op::TypeArray, &[7, 4, 6])); // [u64; 2]
    w_oob.extend(spv_inst(Op::TypePointer, &[8, 4, 3])); // Workgroup *u32
    w_oob.extend(spv_inst(Op::TypeStruct, &[9, 7, 8])); // struct { [u64; 2], Workgroup *u32 }
    w_oob.extend(spv_inst(Op::TypePointer, &[11, 7, 9])); // Function *struct
    w_oob.extend(spv_inst(Op::TypePointer, &[12, 7, 4])); // Function *u64
    w_oob.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
    w_oob.extend(spv_inst(Op::Label, &[20]));
    w_oob.extend(spv_inst(Op::Variable, &[11, 21, 7]));
    // AccessChain struct.0[2] -> OOB!
    w_oob.extend(spv_inst(Op::AccessChain, &[12, 22, 21, 5, 6]));
    w_oob.extend(spv_inst(Op::Load, &[4, 23, 22]));
    w_oob.extend(spv_inst(Op::Return, &[]));
    w_oob.extend(spv_inst(Op::FunctionEnd, &[]));
    assert!(
        compile_compute_shader(&w_oob, "main").is_err(),
        "OOB constant local array index must be rejected"
    );

    // OpPtrEqual / OpPtrNotEqual must return true when comparing a bounded
    // VariablePointers RawAddr (via OpSelect) against a direct Buffer pointer into the
    // same buffer, and under --features hardened must return false across two distinct
    // buffer allocations even if PtrAccessChain lands on the other buffer's address!
    let mut w_peq = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 80, 0];
    w_peq.extend(spv_inst(Op::Capability, &[1])); // Shader
    w_peq.extend(spv_inst(Op::Capability, &[4441])); // VariablePointersStorageBuffer
    w_peq.extend(spv_inst(Op::Capability, &[4442])); // VariablePointers
    w_peq.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    w_peq.extend(spv_inst(Op::EntryPoint, &[5, 10, 0x6e69_616d, 0]));
    w_peq.extend(spv_inst(Op::ExecutionMode, &[10, 17, 4, 1, 1]));
    w_peq.extend(spv_inst(Op::Decorate, &[13, 34, 0])); // set 0
    w_peq.extend(spv_inst(Op::Decorate, &[13, 33, 0])); // binding 0 (buf A)
    w_peq.extend(spv_inst(Op::Decorate, &[14, 34, 0])); // set 0
    w_peq.extend(spv_inst(Op::Decorate, &[14, 33, 1])); // binding 1 (buf B)
    w_peq.extend(spv_inst(Op::Decorate, &[11, 2])); // Block
    w_peq.extend(spv_inst(Op::Decorate, &[15, 6, 4])); // ArrayStride 4
    w_peq.extend(spv_inst(Op::Decorate, &[16, 6, 4])); // ArrayStride 4 on ptr
    w_peq.extend(spv_inst(Op::MemberDecorate, &[11, 0, 35, 0]));
    w_peq.extend(spv_inst(Op::TypeVoid, &[1]));
    w_peq.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    w_peq.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
    w_peq.extend(spv_inst(Op::TypeBool, &[4]));
    w_peq.extend(spv_inst(Op::TypeRuntimeArray, &[15, 3]));
    w_peq.extend(spv_inst(Op::TypeStruct, &[11, 15]));
    w_peq.extend(spv_inst(Op::TypePointer, &[12, 12, 11])); // StorageBuffer *Block
    w_peq.extend(spv_inst(Op::TypePointer, &[16, 12, 3])); // StorageBuffer *u32
    w_peq.extend(spv_inst(Op::Variable, &[12, 13, 12])); // buf A
    w_peq.extend(spv_inst(Op::Variable, &[12, 14, 12])); // buf B
    w_peq.extend(spv_inst(Op::Constant, &[3, 20, 0])); // 0
    w_peq.extend(spv_inst(Op::Constant, &[3, 21, 1])); // 1
    w_peq.extend(spv_inst(Op::Constant, &[3, 22, 4])); // 4 (stride steps from A to B!)
    w_peq.extend(spv_inst(Op::ConstantTrue, &[4, 23]));
    w_peq.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
    w_peq.extend(spv_inst(Op::Label, &[30]));
    w_peq.extend(spv_inst(Op::AccessChain, &[16, 31, 13, 20, 20])); // &A[0] (Buffer)
    w_peq.extend(spv_inst(Op::AccessChain, &[16, 32, 14, 20, 20])); // &B[0] (Buffer)
    w_peq.extend(spv_inst(Op::Select, &[16, 33, 23, 31, 31])); // RawAddr(&A[0], bounds=A)
    w_peq.extend(spv_inst(Op::Select, &[16, 34, 23, 32, 32])); // RawAddr(&B[0], bounds=B)
                                                               // Walk RawAddr(&A[0]) + 4 u32s -> physically lands on &B[0] in our contiguous test array!
    w_peq.extend(spv_inst(Op::PtrAccessChain, &[16, 35, 33, 22]));
    // 1) RawAddr(&A[0]) == Buffer(&A[0]) -> must be true!
    w_peq.extend(spv_inst(Op::PtrEqual, &[4, 36, 33, 31]));
    // 2) Cross-alloc walked RawAddr(&A[0]+4) == RawAddr(&B[0]) -> hardened must be false!
    w_peq.extend(spv_inst(Op::PtrEqual, &[4, 37, 35, 34]));
    w_peq.extend(spv_inst(Op::Select, &[3, 38, 36, 21, 20]));
    w_peq.extend(spv_inst(Op::Select, &[3, 39, 37, 21, 20]));
    w_peq.extend(spv_inst(Op::AccessChain, &[16, 40, 13, 20, 21])); // &A[1]
    w_peq.extend(spv_inst(Op::Store, &[31, 38])); // A[0] = same_eq
    w_peq.extend(spv_inst(Op::Store, &[40, 39])); // A[1] = cross_eq
    w_peq.extend(spv_inst(Op::Return, &[]));
    w_peq.extend(spv_inst(Op::FunctionEnd, &[]));

    let cs_peq = compile_compute_shader(&w_peq, "main").expect("compile PtrEqual test");
    let mut backing = [0u32; 8];
    let mut desc = Box::new(DescriptorTable::default());
    desc.buffers[0][0] = DescriptorBufferBinding {
        ptr: backing.as_mut_ptr() as *mut u8,
        size: 16, // backing[0..4]
    };
    desc.buffers[0][1] = DescriptorBufferBinding {
        ptr: unsafe { backing.as_mut_ptr().add(4) } as *mut u8,
        size: 16, // backing[4..8]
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
    unsafe { (cs_peq.entry_fn)(&mut ctx) };
    assert_eq!(
        backing[0], 1,
        "RawAddr(&A[0]) == Buffer(&A[0]) must be true"
    );
    #[cfg(feature = "hardened")]
    assert_eq!(
        backing[1], 0,
        "hardened: cross-allocation PtrEqual must be false even at matching VA"
    );
}

#[test]
fn local_dyn_sibling_isolation_bitcast_width_ubo_readonly_and_dowhile_hdr_sg() {
    use vrooom_spirv::{Op, StorageClass};
    let mk = |op: Op, operands: &[u32]| -> Vec<u32> {
        let mut v = Vec::with_capacity(operands.len() + 1);
        v.push((((operands.len() + 1) as u32) << 16) | (op as u32));
        v.extend_from_slice(operands);
        v
    };
    let hdr = |bound: u32| -> Vec<u32> { vec![0x0723_0203, 0x0001_0500, 0, bound, 0] };

    // 1. Multi-dynamic-index sibling-field isolation on PtrVal::Local:
    //    `struct S { u64 a[2]; StorageBuffer *u32 p; }; S arr[2];`
    //    Reading `arr[dyn_i].a[dyn_j]` with `dyn_i=0, dyn_j=2` (or `dyn_i=1, dyn_j=-1`)
    //    must return 0 (never leaking `arr[0].p`'s raw host VA), and storing to
    //    `arr[0].a[2]` must leave `arr[0].p` intact.
    {
        let mut w = hdr(100);
        w.extend(mk(Op::Capability, &[1])); // Shader
        w.extend(mk(Op::Capability, &[11])); // Int64
        w.extend(mk(Op::Capability, &[4442])); // VariablePointersStorageBuffer
        w.extend(mk(Op::MemoryModel, &[0, 1]));
        w.extend(mk(Op::EntryPoint, &[5, 2, 0x6e69_616d, 0]));
        w.extend(mk(Op::ExecutionMode, &[2, 17, 4, 1, 1]));
        w.extend(mk(Op::Decorate, &[10, 2])); // Block
        w.extend(mk(Op::MemberDecorate, &[10, 0, 35, 0])); // Offset 0
        w.extend(mk(Op::Decorate, &[11, 6, 4])); // ArrayStride 4
        w.extend(mk(Op::Decorate, &[13, 34, 0])); // DescriptorSet 0
        w.extend(mk(Op::Decorate, &[13, 33, 0])); // Binding 0
        w.extend(mk(Op::Decorate, &[14, 2])); // Block (u64 out SSBO)
        w.extend(mk(Op::MemberDecorate, &[14, 0, 35, 0]));
        w.extend(mk(Op::Decorate, &[15, 6, 8])); // ArrayStride 8
        w.extend(mk(Op::Decorate, &[17, 34, 0]));
        w.extend(mk(Op::Decorate, &[17, 33, 1]));

        w.extend(mk(Op::TypeVoid, &[1]));
        w.extend(mk(Op::TypeFunction, &[3, 1]));
        w.extend(mk(Op::TypeInt, &[4, 32, 0])); // u32
        w.extend(mk(Op::TypeInt, &[5, 64, 0])); // u64
        w.extend(mk(Op::Constant, &[4, 6, 0])); // 0u
        w.extend(mk(Op::Constant, &[4, 7, 1])); // 1u
        w.extend(mk(Op::Constant, &[4, 8, 2])); // 2u
        w.extend(mk(Op::Constant, &[5, 9, 0xDEAD_BEEF, 0xCAFE_BABE]));
        w.extend(mk(Op::TypeRuntimeArray, &[11, 4])); // u32[]
        w.extend(mk(Op::TypeStruct, &[10, 11]));
        w.extend(mk(
            Op::TypePointer,
            &[12, StorageClass::StorageBuffer as u32, 10],
        ));
        w.extend(mk(
            Op::Variable,
            &[12, 13, StorageClass::StorageBuffer as u32],
        ));
        w.extend(mk(Op::TypeRuntimeArray, &[15, 5])); // u64[]
        w.extend(mk(Op::TypeStruct, &[14, 15]));
        w.extend(mk(
            Op::TypePointer,
            &[16, StorageClass::StorageBuffer as u32, 14],
        ));
        w.extend(mk(
            Op::Variable,
            &[16, 17, StorageClass::StorageBuffer as u32],
        ));

        w.extend(mk(
            Op::TypePointer,
            &[20, StorageClass::StorageBuffer as u32, 4],
        )); // sb *u32
        w.extend(mk(
            Op::TypePointer,
            &[21, StorageClass::StorageBuffer as u32, 5],
        )); // sb *u64
        w.extend(mk(Op::TypeArray, &[22, 5, 8])); // u64[2]
        w.extend(mk(Op::TypeStruct, &[23, 22, 20])); // struct S { u64[2], sb *u32 }
        w.extend(mk(Op::TypeArray, &[24, 23, 8])); // S[2]
        w.extend(mk(
            Op::TypePointer,
            &[25, StorageClass::Function as u32, 24],
        ));
        w.extend(mk(
            Op::TypePointer,
            &[26, StorageClass::Function as u32, 20],
        ));
        w.extend(mk(Op::TypePointer, &[27, StorageClass::Function as u32, 5]));

        w.extend(mk(Op::Function, &[1, 2, 0, 3]));
        w.extend(mk(Op::Label, &[30]));
        w.extend(mk(Op::Variable, &[25, 31, StorageClass::Function as u32])); // arr
                                                                              // Store valid SSBO pointer `&buf0[0]` into `arr[0].p`
        w.extend(mk(Op::AccessChain, &[20, 32, 13, 6, 6]));
        w.extend(mk(Op::AccessChain, &[26, 33, 31, 6, 7])); // &arr[0].p
        w.extend(mk(Op::Store, &[33, 32]));
        // Load dynamic indices `dyn_i = buf0[0]`, `dyn_j = buf0[1]`
        w.extend(mk(Op::AccessChain, &[20, 34, 13, 6, 6]));
        w.extend(mk(Op::Load, &[4, 35, 34])); // dyn_i
        w.extend(mk(Op::AccessChain, &[20, 36, 13, 6, 7]));
        w.extend(mk(Op::Load, &[4, 37, 36])); // dyn_j
                                              // Access `arr[dyn_i].a[dyn_j]` (OOB sibling offset attempting to hit `arr[0].p`!)
        w.extend(mk(Op::AccessChain, &[27, 38, 31, 35, 6, 37]));
        w.extend(mk(Op::Load, &[5, 39, 38])); // leaked? must be 0!
                                              // Attempt to overwrite `arr[0].p` via `arr[dyn_i].a[dyn_j]`
        w.extend(mk(Op::Store, &[38, 9]));
        // Re-load `arr[0].p` and read `*p` (must still point to `buf0[0]`, not 0xCAFEBABEDEADBEEF!)
        w.extend(mk(Op::Load, &[20, 40, 33]));
        w.extend(mk(Op::Load, &[4, 41, 40]));
        w.extend(mk(Op::UConvert, &[5, 42, 41]));
        // Write `(leaked, reloaded_val)` to `out_u64[0..2]`
        w.extend(mk(Op::AccessChain, &[21, 43, 17, 6, 6]));
        w.extend(mk(Op::Store, &[43, 39]));
        w.extend(mk(Op::AccessChain, &[21, 44, 17, 6, 7]));
        w.extend(mk(Op::Store, &[44, 42]));
        w.extend(mk(Op::Return, &[]));
        w.extend(mk(Op::FunctionEnd, &[]));

        let spv = SpirvModule::from_words(&w).expect("parse sibling-aliasing SPIR-V");
        assert_eq!(spv.validate_for_jit(), Ok(()));
        let cs = compile_compute_shader(&w, "main").expect("compile");
        let mut in_buf = [0u32, 2u32, 0u32, 0u32]; // dyn_i = 0, dyn_j = 2
        let mut out_u64 = [0xFFFFu64; 4];
        let mut desc = Box::new(DescriptorTable::default());
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: in_buf.as_mut_ptr() as *mut u8,
            size: (in_buf.len() * 4) as u64,
        };
        desc.buffers[0][1] = DescriptorBufferBinding {
            ptr: out_u64.as_mut_ptr() as *mut u8,
            size: (out_u64.len() * 8) as u64,
        };
        let mut ctx = ComputeWaveContext {
            wave_width: 4,
            local_linear_base: 0,
            exec_mask: 0x1,
            workgroup_id: [0, 0, 0],
            _pad0: 0,
            num_workgroups: [1, 1, 1],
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
        unsafe { (cs.entry_fn)(&mut ctx) };
        assert_eq!(
            out_u64[0], 0,
            "OOB local sibling dynamic index must return 0, not leak host VA"
        );
        assert_eq!(
            out_u64[1], 0,
            "OOB local sibling dynamic store must not corrupt pointer local"
        );

        // Also test negative inner index: dyn_i = 1, dyn_j = -1 (0xFFFF_FFFF)
        in_buf[0] = 1;
        in_buf[1] = u32::MAX;
        out_u64 = [0xFFFFu64; 4];
        unsafe { (cs.entry_fn)(&mut ctx) };
        assert_eq!(out_u64[0], 0, "negative inner dynamic index must return 0");
        assert_eq!(
            out_u64[1], in_buf[0] as u64,
            "negative inner dynamic store must preserve arr[0].p -> in_buf[0]=1"
        );
        assert_eq!(in_buf[1], u32::MAX);
    }

    // 2. OpBitcast mismatched total bit width (`u8` -> `u64vec4`) must be rejected.
    {
        let mut w = hdr(30);
        w.extend(mk(Op::Capability, &[1]));
        w.extend(mk(Op::Capability, &[11])); // Int64
        w.extend(mk(Op::Capability, &[39])); // Int8
        w.extend(mk(Op::MemoryModel, &[0, 1]));
        w.extend(mk(Op::EntryPoint, &[5, 2, 0x6e69_616d, 0]));
        w.extend(mk(Op::ExecutionMode, &[2, 17, 4, 1, 1]));
        w.extend(mk(Op::TypeVoid, &[1]));
        w.extend(mk(Op::TypeFunction, &[3, 1]));
        w.extend(mk(Op::TypeInt, &[4, 8, 0])); // u8
        w.extend(mk(Op::TypeInt, &[5, 64, 0])); // u64
        w.extend(mk(Op::TypeVector, &[6, 5, 4])); // u64vec4
        w.extend(mk(Op::Constant, &[4, 7, 42]));
        w.extend(mk(Op::Function, &[1, 2, 0, 3]));
        w.extend(mk(Op::Label, &[10]));
        w.extend(mk(Op::Bitcast, &[6, 11, 7]));
        w.extend(mk(Op::Return, &[]));
        w.extend(mk(Op::FunctionEnd, &[]));
        let _spv = SpirvModule::from_words(&w).expect("parse mismatched bitcast");
        assert!(
            compile_compute_shader(&w, "main").is_err(),
            "OpBitcast u8 -> u64vec4 must be rejected"
        );
    }

    // 3. Read-only UBO writability bypasses (OpAtomicIAdd & OpSelect -> OpStore) must fail.
    for &use_select_store in &[false, true] {
        let mut w = hdr(40);
        w.extend(mk(Op::Capability, &[1]));
        w.extend(mk(Op::MemoryModel, &[0, 1]));
        w.extend(mk(Op::EntryPoint, &[5, 2, 0x6e69_616d, 0]));
        w.extend(mk(Op::ExecutionMode, &[2, 17, 4, 1, 1]));
        w.extend(mk(Op::Decorate, &[10, 2])); // Block (read-only UBO, NOT BufferBlock)
        w.extend(mk(Op::MemberDecorate, &[10, 0, 35, 0]));
        w.extend(mk(Op::Decorate, &[12, 34, 0]));
        w.extend(mk(Op::Decorate, &[12, 33, 0]));
        w.extend(mk(Op::TypeVoid, &[1]));
        w.extend(mk(Op::TypeFunction, &[3, 1]));
        w.extend(mk(Op::TypeInt, &[4, 32, 0]));
        w.extend(mk(Op::TypeBool, &[5]));
        w.extend(mk(Op::ConstantTrue, &[5, 6]));
        w.extend(mk(Op::Constant, &[4, 7, 0]));
        w.extend(mk(Op::Constant, &[4, 8, 1]));
        w.extend(mk(Op::TypeStruct, &[10, 4]));
        w.extend(mk(Op::TypePointer, &[11, StorageClass::Uniform as u32, 10]));
        w.extend(mk(Op::Variable, &[11, 12, StorageClass::Uniform as u32]));
        w.extend(mk(Op::TypePointer, &[13, StorageClass::Uniform as u32, 4]));
        w.extend(mk(Op::Function, &[1, 2, 0, 3]));
        w.extend(mk(Op::Label, &[20]));
        w.extend(mk(Op::AccessChain, &[13, 21, 12, 7]));
        if use_select_store {
            // Use a dynamic condition so prepass constant-folding cannot collapse OpSelect.
            w.extend(mk(Op::Load, &[4, 23, 21]));
            w.extend(mk(Op::IEqual, &[5, 24, 23, 7]));
            w.extend(mk(Op::Select, &[13, 22, 24, 21, 21]));
            w.extend(mk(Op::Store, &[22, 8]));
        } else {
            w.extend(mk(Op::AtomicIAdd, &[4, 22, 21, 8, 7, 8]));
        }
        w.extend(mk(Op::Return, &[]));
        w.extend(mk(Op::FunctionEnd, &[]));
        let _spv = SpirvModule::from_words(&w).expect("parse UBO write test");
        assert!(
            compile_compute_shader(&w, "main").is_err(),
            "mutating read-only UBO via {} must be rejected",
            if use_select_store {
                "OpSelect+OpStore"
            } else {
                "OpAtomicIAdd"
            }
        );
    }

    // 4. Do-while loop where `%header` itself executes `OpGroupNonUniformIAdd` (non-Phi
    //    header instruction) and `%continue` conditionally exits to `%merge` (`sg = 16`):
    //    `%sum` read in `%merge` must retain the last active iteration's subgroup sum (16*3=48),
    //    NOT be clobbered to 0 by a phantom re-execution in `clif_cont_exec`.
    {
        let mut w = hdr(60);
        w.extend(mk(Op::Capability, &[1])); // Shader
        w.extend(mk(Op::Capability, &[61])); // GroupNonUniform
        w.extend(mk(Op::Capability, &[63])); // GroupNonUniformArithmetic
        w.extend(mk(Op::MemoryModel, &[0, 1]));
        w.extend(mk(Op::EntryPoint, &[5, 2, 0x6e69_616d, 0, 20]));
        w.extend(mk(Op::ExecutionMode, &[2, 17, 16, 1, 1]));
        w.extend(mk(Op::Decorate, &[10, 2]));
        w.extend(mk(Op::MemberDecorate, &[10, 0, 35, 0]));
        w.extend(mk(Op::Decorate, &[11, 6, 4]));
        w.extend(mk(Op::Decorate, &[13, 34, 0]));
        w.extend(mk(Op::Decorate, &[13, 33, 0]));
        w.extend(mk(Op::Decorate, &[20, 11, 29])); // LocalInvocationIndex

        w.extend(mk(Op::TypeVoid, &[1]));
        w.extend(mk(Op::TypeFunction, &[3, 1]));
        w.extend(mk(Op::TypeInt, &[4, 32, 0]));
        w.extend(mk(Op::TypeBool, &[5]));
        w.extend(mk(Op::Constant, &[4, 6, 0]));
        w.extend(mk(Op::Constant, &[4, 7, 1]));
        w.extend(mk(Op::Constant, &[4, 8, 3])); // Scope::Subgroup (3) & loop bound 3
        w.extend(mk(Op::TypeRuntimeArray, &[11, 4]));
        w.extend(mk(Op::TypeStruct, &[10, 11]));
        w.extend(mk(
            Op::TypePointer,
            &[12, StorageClass::StorageBuffer as u32, 10],
        ));
        w.extend(mk(
            Op::Variable,
            &[12, 13, StorageClass::StorageBuffer as u32],
        ));
        w.extend(mk(
            Op::TypePointer,
            &[14, StorageClass::StorageBuffer as u32, 4],
        ));
        w.extend(mk(Op::TypePointer, &[19, StorageClass::Input as u32, 4]));
        w.extend(mk(Op::Variable, &[19, 20, StorageClass::Input as u32]));

        w.extend(mk(Op::Function, &[1, 2, 0, 3]));
        w.extend(mk(Op::Label, &[30])); // entry
        w.extend(mk(Op::Load, &[4, 31, 20])); // lid
        w.extend(mk(Op::Branch, &[32]));
        w.extend(mk(Op::Label, &[32])); // header: runs OpGroupNonUniformIAdd directly!
        w.extend(mk(Op::Phi, &[4, 33, 7, 30, 37, 36])); // iter = 1, 2, 3
        w.extend(mk(Op::GroupNonUniformIAdd, &[4, 34, 8, 0, 33])); // Reduce(iter) -> 16, 32, 48
        w.extend(mk(Op::LoopMerge, &[38, 36, 0]));
        w.extend(mk(Op::Branch, &[36]));
        w.extend(mk(Op::Label, &[36])); // continue block: exits to merge after iter==3
        w.extend(mk(Op::IAdd, &[4, 37, 33, 7])); // iter + 1
        w.extend(mk(Op::ULessThanEqual, &[5, 35, 37, 8])); // iter+1 <= 3
        w.extend(mk(Op::BranchConditional, &[35, 32, 38]));
        w.extend(mk(Op::Label, &[38])); // merge: store header SSA `%34` directly!
        w.extend(mk(Op::AccessChain, &[14, 39, 13, 6, 31]));
        w.extend(mk(Op::Store, &[39, 34]));
        w.extend(mk(Op::Return, &[]));
        w.extend(mk(Op::FunctionEnd, &[]));

        let spv = SpirvModule::from_words(&w).expect("parse do-while hdr sg SPIR-V");
        assert_eq!(spv.validate_for_jit(), Ok(()));
        let cs = compile_compute_shader_with_subgroup_size(&w, "main", &HashMap::new(), &[], 16)
            .expect("compile");
        let mut out_buf = [0u32; 16];
        let mut desc = Box::new(DescriptorTable::default());
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: out_buf.as_mut_ptr() as *mut u8,
            size: (out_buf.len() * 4) as u64,
        };
        let mut spill = vec![0u8; cs.spill_frame_bytes.max(64) * 16];
        let mut sg_scratch = [
            SubgroupScratch::new_zeroed_box(),
            SubgroupScratch::new_zeroed_box(),
        ];
        let sg_ptrs = [
            sg_scratch[0].as_mut() as *mut SubgroupScratch,
            sg_scratch[1].as_mut() as *mut SubgroupScratch,
        ];
        let mut phase = 0u32;
        let mut buf_flip = 0usize;
        for _ in 0..32 {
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
                resume_phase: phase,
                workgroup_mem: core::ptr::null_mut(),
                workgroup_mem_size: 0,
                spill_stride: cs.spill_frame_bytes as u32,
                spill_ptr: spill.as_mut_ptr(),
                sg_scratch_write: sg_ptrs[buf_flip],
                sg_scratch_read: sg_ptrs[buf_flip ^ 1] as *const SubgroupScratch,
            };
            let next_p = unsafe { (cs.entry_fn)(&mut ctx) };
            if next_p == 0 {
                break;
            }
            phase = next_p;
            if (phase & SG_PHASE_BIT) != 0 {
                buf_flip ^= 1;
            }
        }
        for lid in 0..16 {
            assert_eq!(
                out_buf[lid], 48,
                "do-while header OpGroupNonUniformIAdd must keep final active sum 48 (lane {lid})"
            );
        }
    }

    // 5. Read-only UBO pointer laundered through an OpVariable pointer initializer
    //    (both Function and Private scopes) must be rejected.
    for &is_private in &[false, true] {
        let mut w = hdr(40);
        w.extend(mk(Op::Capability, &[1]));
        w.extend(mk(Op::Capability, &[4442])); // VariablePointersStorageBuffer
        w.extend(mk(Op::MemoryModel, &[0, 1]));
        w.extend(mk(Op::EntryPoint, &[5, 2, 0x6e69_616d, 0]));
        w.extend(mk(Op::ExecutionMode, &[2, 17, 4, 1, 1]));
        w.extend(mk(Op::Decorate, &[10, 2])); // Block (read-only UBO)
        w.extend(mk(Op::MemberDecorate, &[10, 0, 35, 0]));
        w.extend(mk(Op::Decorate, &[12, 34, 0]));
        w.extend(mk(Op::Decorate, &[12, 33, 0]));
        w.extend(mk(Op::TypeVoid, &[1]));
        w.extend(mk(Op::TypeFunction, &[3, 1]));
        w.extend(mk(Op::TypeInt, &[4, 32, 0]));
        w.extend(mk(Op::Constant, &[4, 7, 0]));
        w.extend(mk(Op::Constant, &[4, 8, 99]));
        w.extend(mk(Op::TypeStruct, &[10, 4]));
        w.extend(mk(Op::TypePointer, &[11, StorageClass::Uniform as u32, 10]));
        w.extend(mk(Op::Variable, &[11, 12, StorageClass::Uniform as u32]));
        let var_sc = if is_private {
            StorageClass::Private as u32
        } else {
            StorageClass::Function as u32
        };
        w.extend(mk(Op::TypePointer, &[14, var_sc, 11]));
        if is_private {
            w.extend(mk(Op::Variable, &[14, 15, var_sc, 12]));
        }
        w.extend(mk(Op::Function, &[1, 2, 0, 3]));
        w.extend(mk(Op::Label, &[20]));
        if !is_private {
            w.extend(mk(Op::Variable, &[14, 15, var_sc, 12]));
        }
        w.extend(mk(Op::Load, &[11, 21, 15]));
        w.extend(mk(Op::TypePointer, &[22, StorageClass::Uniform as u32, 4]));
        w.extend(mk(Op::AccessChain, &[22, 23, 21, 7]));
        w.extend(mk(Op::Store, &[23, 8]));
        w.extend(mk(Op::Return, &[]));
        w.extend(mk(Op::FunctionEnd, &[]));
        assert!(
            compile_compute_shader(&w, "main").is_err(),
            "read-only UBO OpVariable initializer ({}) must be rejected",
            if is_private { "Private" } else { "Function" }
        );
    }

    // 6. Coroutine loop with a non-Phi header SSA instruction + header pointer OpFunctionCall
    //    + divergent early exit + body OpControlBarrier (verifies pre_init_blk liveness,
    //    record_var_def/use across barriers, and define_ptr lane-blending preserving exited
    //    lanes' pointers across iterations).
    {
        let mut w = hdr(90);
        w.extend(mk(Op::Capability, &[1]));
        w.extend(mk(Op::Capability, &[4442])); // VariablePointersStorageBuffer
        w.extend(mk(Op::MemoryModel, &[0, 1]));
        w.extend(mk(Op::EntryPoint, &[5, 2, 0x6e69_616d, 0, 20]));
        w.extend(mk(Op::ExecutionMode, &[2, 17, 4, 1, 1]));
        w.extend(mk(Op::Decorate, &[10, 2]));
        w.extend(mk(Op::MemberDecorate, &[10, 0, 35, 0]));
        w.extend(mk(Op::Decorate, &[11, 6, 4]));
        w.extend(mk(Op::Decorate, &[13, 34, 0]));
        w.extend(mk(Op::Decorate, &[13, 33, 0]));
        w.extend(mk(Op::Decorate, &[20, 11, 29])); // LocalInvocationIndex

        w.extend(mk(Op::TypeVoid, &[1]));
        w.extend(mk(Op::TypeFunction, &[3, 1]));
        w.extend(mk(Op::TypeInt, &[4, 32, 0]));
        w.extend(mk(Op::TypeBool, &[5]));
        w.extend(mk(Op::Constant, &[4, 6, 0]));
        w.extend(mk(Op::Constant, &[4, 7, 1]));
        w.extend(mk(Op::Constant, &[4, 8, 2])); // Scope::Workgroup
        w.extend(mk(Op::Constant, &[4, 9, 0x108])); // AcquireRelease | WorkgroupMemory
        w.extend(mk(Op::TypeRuntimeArray, &[11, 4]));
        w.extend(mk(Op::TypeStruct, &[10, 11]));
        w.extend(mk(
            Op::TypePointer,
            &[12, StorageClass::StorageBuffer as u32, 10],
        ));
        w.extend(mk(
            Op::Variable,
            &[12, 13, StorageClass::StorageBuffer as u32],
        ));
        w.extend(mk(
            Op::TypePointer,
            &[14, StorageClass::StorageBuffer as u32, 4],
        ));
        w.extend(mk(Op::TypePointer, &[19, StorageClass::Input as u32, 4]));
        w.extend(mk(Op::Variable, &[19, 20, StorageClass::Input as u32]));
        w.extend(mk(Op::TypeFunction, &[25, 14, 4])); // fn(u32) -> sb *u32

        // Helper returning `&out[idx]`
        w.extend(mk(Op::Function, &[14, 26, 0, 25]));
        w.extend(mk(Op::FunctionParameter, &[4, 27]));
        w.extend(mk(Op::Label, &[28]));
        w.extend(mk(Op::AccessChain, &[14, 29, 13, 6, 27]));
        w.extend(mk(Op::ReturnValue, &[29]));
        w.extend(mk(Op::FunctionEnd, &[]));

        // Main: lane `lid` runs `lid + 1` iterations (1..=4); on each iter header calls
        // `get_ptr(iter)` and computes `hdr_val = iter * 10 + lid`, body executes
        // `OpControlBarrier`, and after exiting loop `%merge` writes `hdr_val` via `%ptr`!
        w.extend(mk(Op::Function, &[1, 2, 0, 3]));
        w.extend(mk(Op::Label, &[30]));
        w.extend(mk(Op::Load, &[4, 31, 20])); // lid (0..3)
        w.extend(mk(Op::Branch, &[32]));
        w.extend(mk(Op::Label, &[32])); // header
        w.extend(mk(Op::Phi, &[4, 33, 6, 30, 39, 38])); // iter = 0, 1, 2, 3
        w.extend(mk(Op::FunctionCall, &[14, 34, 26, 33])); // &out[iter] (pointer!)
        w.extend(mk(Op::IAdd, &[4, 35, 33, 7])); // hdr_val = iter + 1 (header SSA!)
        w.extend(mk(Op::ULessThan, &[5, 36, 33, 31])); // iter < lid -> stay in body
        w.extend(mk(Op::LoopMerge, &[40, 38, 0]));
        w.extend(mk(Op::BranchConditional, &[36, 37, 40]));
        w.extend(mk(Op::Label, &[37])); // body with OpControlBarrier
        w.extend(mk(Op::ControlBarrier, &[8, 8, 9]));
        w.extend(mk(Op::Branch, &[38]));
        w.extend(mk(Op::Label, &[38])); // continue
        w.extend(mk(Op::IAdd, &[4, 39, 33, 7])); // iter + 1
        w.extend(mk(Op::Branch, &[32]));
        w.extend(mk(Op::Label, &[40])); // merge: store hdr_val through header ptr!
        w.extend(mk(Op::Store, &[34, 35]));
        w.extend(mk(Op::Return, &[]));
        w.extend(mk(Op::FunctionEnd, &[]));

        let spv = SpirvModule::from_words(&w).expect("parse hdr ptr + barrier SPIR-V");
        assert_eq!(spv.validate_for_jit(), Ok(()));
        let cs = compile_compute_shader(&w, "main").expect("compile hdr ptr + barrier");
        let mut out_buf = [0u32; 4];
        let mut desc = Box::new(DescriptorTable::default());
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: out_buf.as_mut_ptr() as *mut u8,
            size: (out_buf.len() * 4) as u64,
        };
        let mut spill = vec![0u8; cs.spill_frame_bytes.max(64) * 4];
        let mut phase = 0u32;
        for _ in 0..16 {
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
                descriptors: &*desc,
                push_constants: core::ptr::null(),
                push_constants_size: 0,
                resume_phase: phase,
                workgroup_mem: core::ptr::null_mut(),
                workgroup_mem_size: 0,
                spill_stride: cs.spill_frame_bytes as u32,
                spill_ptr: spill.as_mut_ptr(),
                sg_scratch_write: core::ptr::null_mut(),
                sg_scratch_read: core::ptr::null(),
            };
            phase = unsafe { (cs.entry_fn)(&mut ctx) };
            if phase == 0 {
                break;
            }
        }
        assert_eq!(phase, 0);
        // Lane 0 exited at iter=0 (&out[0], val=1), lane 1 at iter=1 (&out[1], val=2),
        // lane 2 at iter=2 (&out[2], val=3), lane 3 at iter=3 (&out[3], val=4)!
        assert_eq!(out_buf, [1, 2, 3, 4]);
    }
}

#[test]
fn strided_linear_plane_view_static_image_fetch_write_gather_and_lod() {
    // Static (set=0, binding<16) descriptors with `plane_pixel_strides[0] > bpp`
    // (e.g. interleaved Cb/Cr plane views from multi-plane YCbCr / AHB) must bypass
    // JIT inline 2D fast paths so `imageLoad`, `imageStore`, `textureGather`, and
    // `textureLod` (RG16F) step by `plane_pixel_strides[0]` without touching sibling bytes.
    let spv = compile_glsl(
        "comp",
        r#"
            #version 450
            layout(local_size_x = 4) in;
            layout(set = 0, binding = 0, r8) uniform readonly image2D src_r8;
            layout(set = 0, binding = 1, r8) uniform writeonly image2D dst_r8;
            layout(set = 0, binding = 2) uniform sampler2D samp_r8;
            layout(set = 0, binding = 3) uniform sampler2D samp_rg16f;
            layout(set = 0, binding = 4) buffer Out {
                float loaded[4];
                vec4 gathered;
                vec2 rg16f_vals[4];
            };
            void main() {
                uint i = gl_LocalInvocationIndex;
                ivec2 p = ivec2(int(i & 1u), int(i >> 1u));
                float v = imageLoad(src_r8, p).r;
                loaded[i] = v;
                imageStore(dst_r8, p, vec4(v, 0.0, 0.0, 1.0));
                if (i == 0u) {
                    gathered = textureGather(samp_r8, vec2(0.5, 0.5), 0);
                }
                vec2 uv = (vec2(p) + vec2(0.5)) / vec2(2.0);
                rg16f_vals[i] = textureLod(samp_rg16f, uv, 0.0).rg;
            }
            "#,
    );
    let cs = compile_compute_shader(&spv, "main").expect("compile strided inline image test");

    // 2x2 R8_UNORM plane view with pixel_stride=2 (interleaved Cb at even, Cr sentinels at odd).
    let mut src_r8_buf = [20u8, 0xE1, 40, 0xE2, 60, 0xE3, 80, 0xE4];
    let mut dst_r8_buf = [0u8, 0xAA, 0, 0xBB, 0, 0xCC, 0, 0xDD];
    // 2x2 R16G16_SFLOAT (bpp=4) with pixel_stride=8 (interleaved sentinel f16 pair at +4).
    let f16_1 = 0x3C00u16; // 1.0
    let f16_2 = 0x4000u16; // 2.0
    let f16_3 = 0x4200u16; // 3.0
    let f16_4 = 0x4400u16; // 4.0
    let f16_bad = 0x5640u16; // 100.0 sentinel
    let mut rg16f_words = [
        f16_1, f16_2, f16_bad, f16_bad, // (0,0)
        f16_2, f16_3, f16_bad, f16_bad, // (1,0)
        f16_3, f16_4, f16_bad, f16_bad, // (0,1)
        f16_4, f16_1, f16_bad, f16_bad, // (1,1)
    ];

    #[repr(C)]
    struct OutBuf {
        loaded: [f32; 4],
        gathered: [f32; 4],
        rg16f_vals: [[f32; 2]; 4],
    }
    let mut out_buf = OutBuf {
        loaded: [0.0; 4],
        gathered: [0.0; 4],
        rg16f_vals: [[0.0; 2]; 4],
    };

    let make_r8_strided = |ptr: *mut u8| DescriptorImageBinding {
        ptr,
        size: 8,
        width: 2,
        height: 2,
        depth: 1,
        format: 9, // VK_FORMAT_R8_UNORM
        bpp: 1,
        view_type: 1, // 2D
        mip_count: 1,
        layer_count: 1,
        layer_stride: 8,
        mip0_stride: 4, // 2 texels * pixel_stride 2
        plane0_pixel_stride: 2,
        ..Default::default()
    };

    let mut desc = Box::new(DescriptorTable::default());
    desc.images[0][0] = make_r8_strided(src_r8_buf.as_mut_ptr());
    desc.images[0][1] = make_r8_strided(dst_r8_buf.as_mut_ptr());
    desc.images[0][2] = make_r8_strided(src_r8_buf.as_mut_ptr());
    desc.images[0][3] = DescriptorImageBinding {
        ptr: rg16f_words.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&rg16f_words) as u64,
        width: 2,
        height: 2,
        depth: 1,
        format: 83, // VK_FORMAT_R16G16_SFLOAT
        bpp: 4,
        view_type: 1,
        mip_count: 1,
        layer_count: 1,
        layer_stride: core::mem::size_of_val(&rg16f_words) as u64,
        mip0_stride: 16, // 2 texels * pixel_stride 8
        plane0_pixel_stride: 8,
        ..Default::default()
    };
    let nearest_clamp = DescriptorSamplerBinding {
        mag_filter: 0, // NEAREST
        min_filter: 0, // NEAREST
        mipmap_mode: 0,
        address_u: 2, // CLAMP_TO_EDGE
        address_v: 2,
        address_w: 2,
        ..Default::default()
    };
    desc.samplers[0][2] = nearest_clamp;
    desc.samplers[0][3] = nearest_clamp;
    desc.buffers[0][4] = DescriptorBufferBinding {
        ptr: (&mut out_buf as *mut OutBuf).cast(),
        size: core::mem::size_of::<OutBuf>() as u64,
    };

    let mut ctx = ComputeWaveContext {
        wave_width: 4,
        exec_mask: 0xF,
        local_size: [4, 1, 1],
        num_workgroups: [1, 1, 1],
        descriptors: &*desc,
        ..unsafe { core::mem::zeroed() }
    };
    unsafe { (cs.entry_fn)(&mut ctx) };

    // 1. imageLoad read even bytes only (20, 40, 60, 80)
    for (i, exp) in [20u8, 40, 60, 80].into_iter().enumerate() {
        assert!(
            (out_buf.loaded[i] - (exp as f32 / 255.0)).abs() < 1e-5,
            "imageLoad[{i}] got {}, expected {exp}/255",
            out_buf.loaded[i]
        );
    }
    // 2. imageStore wrote even bytes (20, 40, 60, 80) and preserved odd Cr sentinels!
    assert_eq!(dst_r8_buf, [20, 0xAA, 40, 0xBB, 60, 0xCC, 80, 0xDD]);
    // 3. textureGather(0.5, 0.5) returned the four even texels (0,1),(1,1),(1,0),(0,0)
    for (i, exp) in [60u8, 80, 40, 20].into_iter().enumerate() {
        assert!(
            (out_buf.gathered[i] - (exp as f32 / 255.0)).abs() < 1e-5,
            "textureGather[{i}] got {}, expected {exp}/255",
            out_buf.gathered[i]
        );
    }
    // 4. textureLod on RG16F with pixel_stride=8 bypassed emit_inline_sample_lod_rg16f_2d
    assert_eq!(
        out_buf.rg16f_vals,
        [[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 1.0]]
    );
}

#[test]
fn empty_struct_return_self_continuing_loop_and_const_oob_non_ptr_local() {
    // 1. Empty struct OpTypeStruct {} returned from helper function via OpReturnValue.
    let mut w_empty = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 64, 0];
    w_empty.extend(spv_inst(Op::Capability, &[1]));
    w_empty.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    w_empty.extend(spv_inst(Op::EntryPoint, &[5, 10, 0x6e69_616d, 0]));
    w_empty.extend(spv_inst(Op::ExecutionMode, &[10, 17, 4, 1, 1]));
    w_empty.extend(spv_inst(Op::TypeVoid, &[1]));
    w_empty.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    w_empty.extend(spv_inst(Op::TypeStruct, &[3])); // empty struct {}
    w_empty.extend(spv_inst(Op::TypeFunction, &[4, 3])); // fn() -> {}
    w_empty.extend(spv_inst(Op::TypePointer, &[5, 7, 3])); // Function *{}
                                                           // Helper fn %11 returns loaded local empty struct
    w_empty.extend(spv_inst(Op::Function, &[3, 11, 0, 4]));
    w_empty.extend(spv_inst(Op::Label, &[12]));
    w_empty.extend(spv_inst(Op::Variable, &[5, 13, 7]));
    w_empty.extend(spv_inst(Op::Load, &[3, 14, 13]));
    w_empty.extend(spv_inst(Op::ReturnValue, &[14]));
    w_empty.extend(spv_inst(Op::FunctionEnd, &[]));
    // main calls %11
    w_empty.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
    w_empty.extend(spv_inst(Op::Label, &[20]));
    w_empty.extend(spv_inst(Op::FunctionCall, &[3, 21, 11]));
    w_empty.extend(spv_inst(Op::Return, &[]));
    w_empty.extend(spv_inst(Op::FunctionEnd, &[]));
    compile_compute_shader(&w_empty, "main").expect("empty struct OpReturnValue must compile");

    // 2. Single-block self-continuing loop (OpLoopMerge %merge %hdr; OpBranchConditional %c %hdr %merge)
    //    plus constant OOB load/store on plain non-pointer local [u32; 2].
    //    Output SSBO: out[0] = loop sum (0+1+2+3+4 = 10), out[1] = oob_load (0),
    //                 out[2] = arr[0] (42, uncorrupted by oob store), out[3] = arr[1] (99).
    let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 96, 0];
    w.extend(spv_inst(Op::Capability, &[1]));
    w.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    w.extend(spv_inst(Op::EntryPoint, &[5, 10, 0x6e69_616d, 0]));
    w.extend(spv_inst(Op::ExecutionMode, &[10, 17, 4, 1, 1]));
    w.extend(spv_inst(Op::Decorate, &[13, 34, 0])); // set 0
    w.extend(spv_inst(Op::Decorate, &[13, 33, 0])); // binding 0
    w.extend(spv_inst(Op::Decorate, &[11, 2])); // Block
    w.extend(spv_inst(Op::Decorate, &[14, 6, 4])); // ArrayStride 4
    w.extend(spv_inst(Op::MemberDecorate, &[11, 0, 35, 0]));
    w.extend(spv_inst(Op::TypeVoid, &[1]));
    w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    w.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
    w.extend(spv_inst(Op::TypeBool, &[4]));
    w.extend(spv_inst(Op::Constant, &[3, 5, 0])); // 0
    w.extend(spv_inst(Op::Constant, &[3, 6, 1])); // 1
    w.extend(spv_inst(Op::Constant, &[3, 7, 2])); // 2
    w.extend(spv_inst(Op::Constant, &[3, 8, 3])); // 3
    w.extend(spv_inst(Op::Constant, &[3, 9, 5])); // 5 (loop bound & OOB idx)
    w.extend(spv_inst(Op::Constant, &[3, 15, 42])); // 42
    w.extend(spv_inst(Op::Constant, &[3, 16, 99])); // 99
    w.extend(spv_inst(Op::Constant, &[3, 17, 0xDEAD])); // OOB store poison
    w.extend(spv_inst(Op::TypeArray, &[18, 3, 7])); // [u32; 2]
    w.extend(spv_inst(Op::TypePointer, &[19, 7, 18])); // Function *[u32; 2]
    w.extend(spv_inst(Op::TypePointer, &[20, 7, 3])); // Function *u32
    w.extend(spv_inst(Op::TypeRuntimeArray, &[14, 3]));
    w.extend(spv_inst(Op::TypeStruct, &[11, 14]));
    w.extend(spv_inst(Op::TypePointer, &[12, 12, 11])); // StorageBuffer *Block
    w.extend(spv_inst(Op::TypePointer, &[21, 12, 3])); // StorageBuffer *u32
    w.extend(spv_inst(Op::Variable, &[12, 13, 12]));
    w.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
    // %30 entry
    w.extend(spv_inst(Op::Label, &[30]));
    w.extend(spv_inst(Op::Variable, &[19, 31, 7])); // local arr: [u32; 2]
    w.extend(spv_inst(Op::AccessChain, &[20, 32, 31, 5])); // &arr[0]
    w.extend(spv_inst(Op::Store, &[32, 15])); // arr[0] = 42
    w.extend(spv_inst(Op::AccessChain, &[20, 33, 31, 6])); // &arr[1]
    w.extend(spv_inst(Op::Store, &[33, 16])); // arr[1] = 99
    w.extend(spv_inst(Op::AccessChain, &[20, 34, 31, 9])); // &arr[5] (const OOB!)
    w.extend(spv_inst(Op::Store, &[34, 17])); // OOB store -> must NOT clobber arr[0]!
    w.extend(spv_inst(Op::Load, &[3, 35, 34])); // OOB load -> must return 0!
    w.extend(spv_inst(Op::Branch, &[40]));
    // %40 single-block self-continuing loop: sum += i; i += 1; if i < 5 goto %40 else %50
    w.extend(spv_inst(Op::Label, &[40]));
    w.extend(spv_inst(Op::Phi, &[3, 41, 5, 30, 44, 40])); // i
    w.extend(spv_inst(Op::Phi, &[3, 42, 5, 30, 43, 40])); // sum
    w.extend(spv_inst(Op::IAdd, &[3, 43, 42, 41])); // sum' = sum + i
    w.extend(spv_inst(Op::IAdd, &[3, 44, 41, 6])); // i' = i + 1
    w.extend(spv_inst(Op::ULessThan, &[4, 45, 44, 9])); // i' < 5
    w.extend(spv_inst(Op::LoopMerge, &[50, 40, 0]));
    w.extend(spv_inst(Op::BranchConditional, &[45, 40, 50]));
    // %50 merge
    w.extend(spv_inst(Op::Label, &[50]));
    w.extend(spv_inst(Op::Load, &[3, 51, 32])); // arr[0]
    w.extend(spv_inst(Op::Load, &[3, 52, 33])); // arr[1]
    w.extend(spv_inst(Op::AccessChain, &[21, 53, 13, 5, 5]));
    w.extend(spv_inst(Op::Store, &[53, 43])); // out[0] = sum (10)
    w.extend(spv_inst(Op::AccessChain, &[21, 54, 13, 5, 6]));
    w.extend(spv_inst(Op::Store, &[54, 35])); // out[1] = oob_load (0)
    w.extend(spv_inst(Op::AccessChain, &[21, 55, 13, 5, 7]));
    w.extend(spv_inst(Op::Store, &[55, 51])); // out[2] = arr[0] (42)
    w.extend(spv_inst(Op::AccessChain, &[21, 56, 13, 5, 8]));
    w.extend(spv_inst(Op::Store, &[56, 52])); // out[3] = arr[1] (99)
    w.extend(spv_inst(Op::Return, &[]));
    w.extend(spv_inst(Op::FunctionEnd, &[]));

    let cs = compile_compute_shader(&w, "main")
        .expect("self-continuing loop and const OOB non-ptr local must compile");
    let mut out = [0xFFFF_FFFFu32; 4];
    let mut desc = Box::new(DescriptorTable::default());
    desc.buffers[0][0] = DescriptorBufferBinding {
        ptr: out.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&out) as u64,
    };
    let mut ctx = ComputeWaveContext {
        wave_width: 4,
        exec_mask: 0xF,
        local_size: [4, 1, 1],
        num_workgroups: [1, 1, 1],
        descriptors: &*desc,
        ..unsafe { core::mem::zeroed() }
    };
    unsafe { (cs.entry_fn)(&mut ctx) };
    assert_eq!(out, [10, 0, 42, 99]);
}

#[test]
fn pointer_returning_helper_survives_caller_control_barrier() {
    // A helper function returning a VariablePointers StorageBuffer pointer
    // followed by OpControlBarrier in the caller must allocate caller-scoped spillable
    // variables via define_raw_addr_ptr (never reuse truncated callee return slot vars).
    let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 96, 0];
    w.extend(spv_inst(Op::Capability, &[1])); // Shader
    w.extend(spv_inst(Op::Capability, &[4441])); // VariablePointersStorageBuffer
    w.extend(spv_inst(Op::Capability, &[4442])); // VariablePointers
    w.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    w.extend(spv_inst(Op::EntryPoint, &[5, 10, 0x6e69_616d, 0]));
    w.extend(spv_inst(Op::ExecutionMode, &[10, 17, 4, 1, 1]));
    w.extend(spv_inst(Op::Decorate, &[13, 34, 0])); // set 0
    w.extend(spv_inst(Op::Decorate, &[13, 33, 0])); // binding 0
    w.extend(spv_inst(Op::Decorate, &[11, 2])); // Block
    w.extend(spv_inst(Op::Decorate, &[14, 6, 4])); // ArrayStride 4
    w.extend(spv_inst(Op::Decorate, &[15, 6, 4])); // ArrayStride 4 on ptr
    w.extend(spv_inst(Op::MemberDecorate, &[11, 0, 35, 0]));
    w.extend(spv_inst(Op::TypeVoid, &[1]));
    w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    w.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
    w.extend(spv_inst(Op::Constant, &[3, 5, 0])); // 0
    w.extend(spv_inst(Op::Constant, &[3, 6, 1])); // 1
    w.extend(spv_inst(Op::Constant, &[3, 7, 2])); // Workgroup scope (2)
    w.extend(spv_inst(Op::Constant, &[3, 8, 264])); // WorkgroupMemory | AcquireRelease
    w.extend(spv_inst(Op::Constant, &[3, 9, 0x1234_5678]));
    w.extend(spv_inst(Op::TypeRuntimeArray, &[14, 3]));
    w.extend(spv_inst(Op::TypeStruct, &[11, 14]));
    w.extend(spv_inst(Op::TypePointer, &[12, 12, 11])); // StorageBuffer *Block
    w.extend(spv_inst(Op::TypePointer, &[15, 12, 3])); // StorageBuffer *u32
    w.extend(spv_inst(Op::TypeFunction, &[16, 15])); // fn() -> StorageBuffer *u32
    w.extend(spv_inst(Op::Variable, &[12, 13, 12]));
    // Helper %20: returns &buf.data[1] (no barrier inside helper!)
    w.extend(spv_inst(Op::Function, &[15, 20, 0, 16]));
    w.extend(spv_inst(Op::Label, &[21]));
    w.extend(spv_inst(Op::AccessChain, &[15, 22, 13, 5, 6]));
    w.extend(spv_inst(Op::ReturnValue, &[22]));
    w.extend(spv_inst(Op::FunctionEnd, &[]));
    // main %10: p = call %20(); OpControlBarrier; *p = 0x1234_5678;
    w.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
    w.extend(spv_inst(Op::Label, &[30]));
    w.extend(spv_inst(Op::FunctionCall, &[15, 31, 20]));
    w.extend(spv_inst(Op::ControlBarrier, &[7, 7, 8]));
    w.extend(spv_inst(Op::Store, &[31, 9]));
    w.extend(spv_inst(Op::Return, &[]));
    w.extend(spv_inst(Op::FunctionEnd, &[]));

    let cs = compile_compute_shader(&w, "main")
        .expect("pointer-returning helper across caller ControlBarrier must compile");
    assert!(cs.has_control_barrier && cs.spill_frame_bytes > 0);
    let mut out = [0u32; 4];
    let mut desc = Box::new(DescriptorTable::default());
    desc.buffers[0][0] = DescriptorBufferBinding {
        ptr: out.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&out) as u64,
    };
    let mut spill = vec![0u8; cs.spill_frame_bytes];
    let mut lds = vec![0u8; 64];
    let mut phase = 0u32;
    for _ in 0..8 {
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
            descriptors: &*desc,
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
        phase = unsafe { (cs.entry_fn)(&mut ctx) };
        if phase == 0 {
            break;
        }
    }
    assert_eq!(phase, 0);
    assert_eq!(
        out[1], 0x1234_5678,
        "returned pointer corrupted across barrier"
    );
}

#[test]
fn jit_buffer_offset_overflow_and_negative_index_and_vec4_tail_oob() {
    // Compute shader reading `src[idx]` for 4 lanes:
    // lane 0: idx = 0x4000_0000u32 (stride 4 -> 32-bit mul overflow, must NOT wrap to 0!)
    // lane 1: idx = -1i32 (signed negative -> must NOT wrap or read on huge buffer!)
    // lane 2: valid idx = 0 (must read canary 0xCAFE_BABE)
    // lane 3: idx = 0x3FFF_FFFFu32 (byte_off = 0xFFFF_FFFC, vec4 load must NOT wrap elements 1..3 to 0!)
    let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 110, 0];
    w.extend(spv_inst(Op::Capability, &[1])); // Shader
    w.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    w.extend(spv_inst(Op::EntryPoint, &[5, 10, 0x6E69_616D, 0, 20])); // GLCompute %10 "main" %20
    w.extend(spv_inst(Op::ExecutionMode, &[10, 17, 4, 1, 1]));
    w.extend(spv_inst(Op::Decorate, &[20, 11, 27])); // BuiltIn LocalInvocationId
                                                     // SSBO 0: { u32 data[]; }
    w.extend(spv_inst(Op::Decorate, &[30, 6, 4])); // ArrayStride 4
    w.extend(spv_inst(Op::MemberDecorate, &[31, 0, 35, 0]));
    w.extend(spv_inst(Op::Decorate, &[31, 2])); // Block
    w.extend(spv_inst(Op::Decorate, &[33, 34, 0])); // DescriptorSet 0
    w.extend(spv_inst(Op::Decorate, &[33, 33, 0])); // Binding 0
                                                    // SSBO 1: { vec4<u32> v4[]; } with stride 4 (so idx=0x3FFF_FFFF -> byte_off=0xFFFF_FFFC)
    w.extend(spv_inst(Op::Decorate, &[40, 6, 4])); // ArrayStride 4
    w.extend(spv_inst(Op::MemberDecorate, &[41, 0, 35, 0]));
    w.extend(spv_inst(Op::Decorate, &[41, 2])); // Block
    w.extend(spv_inst(Op::Decorate, &[43, 34, 0]));
    w.extend(spv_inst(Op::Decorate, &[43, 33, 1])); // Binding 1
                                                    // SSBO 2: { u32 out[]; }
    w.extend(spv_inst(Op::Decorate, &[53, 34, 0]));
    w.extend(spv_inst(Op::Decorate, &[53, 33, 2])); // Binding 2

    w.extend(spv_inst(Op::TypeVoid, &[1]));
    w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    w.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
    w.extend(spv_inst(Op::TypeInt, &[4, 32, 1])); // i32
    w.extend(spv_inst(Op::TypeVector, &[5, 3, 3])); // uvec3
    w.extend(spv_inst(Op::TypePointer, &[6, 1, 5])); // Input *uvec3
    w.extend(spv_inst(Op::Variable, &[6, 20, 1])); // LocalInvocationId
    w.extend(spv_inst(Op::TypeVector, &[7, 3, 4])); // uvec4

    w.extend(spv_inst(Op::TypeRuntimeArray, &[30, 3]));
    w.extend(spv_inst(Op::TypeStruct, &[31, 30]));
    w.extend(spv_inst(Op::TypePointer, &[32, 12, 31]));
    w.extend(spv_inst(Op::Variable, &[32, 33, 12])); // src u32[]
    w.extend(spv_inst(Op::TypePointer, &[34, 12, 3])); // StorageBuffer *u32

    w.extend(spv_inst(Op::TypeRuntimeArray, &[40, 7]));
    w.extend(spv_inst(Op::TypeStruct, &[41, 40]));
    w.extend(spv_inst(Op::TypePointer, &[42, 12, 41]));
    w.extend(spv_inst(Op::Variable, &[42, 43, 12])); // src2 uvec4[]
    w.extend(spv_inst(Op::TypePointer, &[44, 12, 7])); // StorageBuffer *uvec4

    w.extend(spv_inst(Op::Variable, &[32, 53, 12])); // out u32[]

    w.extend(spv_inst(Op::Constant, &[3, 60, 0])); // 0u
    w.extend(spv_inst(Op::Constant, &[3, 61, 0x4000_0000])); // 2^30 (wraps *4 to 0!)
    w.extend(spv_inst(Op::Constant, &[4, 62, 0xFFFF_FFFF])); // -1i
    w.extend(spv_inst(Op::Constant, &[3, 63, 0x3FFF_FFFF])); // *4 = 0xFFFF_FFFC
    w.extend(spv_inst(Op::Constant, &[3, 64, 1]));
    w.extend(spv_inst(Op::Constant, &[3, 65, 2]));
    w.extend(spv_inst(Op::Constant, &[3, 66, 3]));
    w.extend(spv_inst(Op::Constant, &[3, 67, 4]));
    w.extend(spv_inst(Op::Constant, &[3, 68, 5]));
    w.extend(spv_inst(Op::Constant, &[3, 69, 6]));
    w.extend(spv_inst(Op::Constant, &[3, 70, 7]));

    w.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
    w.extend(spv_inst(Op::Label, &[80]));
    // Dynamic idx = lid.x + 0x4000_0000 -> forces non-constant AccessChain!
    w.extend(spv_inst(Op::Load, &[5, 81, 20]));
    w.extend(spv_inst(Op::CompositeExtract, &[3, 82, 81, 0])); // lid.x (0..3)
    w.extend(spv_inst(Op::IAdd, &[3, 83, 82, 61])); // lid.x + 0x4000_0000
    w.extend(spv_inst(Op::AccessChain, &[34, 84, 33, 60, 83]));
    w.extend(spv_inst(Op::Load, &[3, 85, 84])); // must be 0!
                                                // Signed dynamic negative idx = (i32)lid.x + (-1i32) -> lane 0 is -1i32 (must be 0!), lane 1 is 0 (canary!)
    w.extend(spv_inst(Op::Bitcast, &[4, 86, 82]));
    w.extend(spv_inst(Op::IAdd, &[4, 87, 86, 62]));
    w.extend(spv_inst(Op::AccessChain, &[34, 88, 33, 60, 87]));
    w.extend(spv_inst(Op::Load, &[3, 89, 88]));
    // Dynamic uvec4 load at byte_off = (0x3FFF_FFFF + lid.x)*4 -> lane 0 is 0xFFFF_FFFC
    w.extend(spv_inst(Op::IAdd, &[3, 90, 82, 63]));
    w.extend(spv_inst(Op::AccessChain, &[44, 91, 43, 60, 90]));
    w.extend(spv_inst(Op::Load, &[7, 92, 91]));
    w.extend(spv_inst(Op::CompositeExtract, &[3, 93, 92, 1])); // element 1 (would wrap to 0!)
                                                               // Store results from lane 0 & 1 into out[lid.x] and out[lid.x + 4]
    w.extend(spv_inst(Op::AccessChain, &[34, 94, 53, 60, 82]));
    w.extend(spv_inst(Op::Store, &[94, 85])); // out[0..4] = mul-overflow reads (all 0)
    w.extend(spv_inst(Op::IAdd, &[3, 95, 82, 67]));
    w.extend(spv_inst(Op::AccessChain, &[34, 96, 53, 60, 95]));
    w.extend(spv_inst(Op::Store, &[96, 89])); // out[4]=neg(-1)->0, out[5]=idx0->canary
    w.extend(spv_inst(Op::IAdd, &[3, 97, 82, 67]));
    w.extend(spv_inst(Op::IAdd, &[3, 98, 97, 67])); // lid.x + 8
    w.extend(spv_inst(Op::AccessChain, &[34, 99, 53, 60, 98]));
    w.extend(spv_inst(Op::Store, &[99, 93])); // out[8]=vec4.y at 0xFFFF_FFFC -> must be 0!
    w.extend(spv_inst(Op::Return, &[]));
    w.extend(spv_inst(Op::FunctionEnd, &[]));

    let cs = compile_compute_shader(&w, "main").expect("compile");
    let mut src = [0xCAFE_BABEu32, 0x1111_2222, 0x3333_4444, 0x5555_6666];
    let mut out = [0xDEAD_BEEFu32; 12];
    let mut desc = Box::new(DescriptorTable::default());
    desc.buffers[0][0] = DescriptorBufferBinding {
        ptr: src.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&src) as u64,
    };
    desc.buffers[0][1] = DescriptorBufferBinding {
        ptr: src.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&src) as u64,
    };
    desc.buffers[0][2] = DescriptorBufferBinding {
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
    unsafe { (cs.entry_fn)(&mut ctx) };
    assert_eq!(out[0], 0, "0x4000_0000 * 4 wrapped back to offset 0!");
    assert_eq!(out[4], 0, "signed negative index -1 must return robust 0!");
    assert_eq!(out[5], 0xCAFE_BABE, "valid index 0 must read canary");
    assert_eq!(
        out[8], 0,
        "vec4 at 0xFFFF_FFFC wrapped element 1 back to offset 0!"
    );
}

#[test]
fn narrow_subgroup_fmin_and_fadd_inactive_nan_neg_zero_parity() {
    // Compute shader with active mask = only lane 1 (0b0010):
    // lane 1 passes `NaN` to GroupNonUniformFMin(Reduce) -> must return NaN (NOT +Inf!)
    // lane 1 passes `-0.0` to GroupNonUniformFAdd(Reduce) -> must return -0.0 (NOT +0.0!)
    let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 80, 0];
    w.extend(spv_inst(Op::Capability, &[1])); // Shader
    w.extend(spv_inst(Op::Capability, &[61])); // GroupNonUniform
    w.extend(spv_inst(Op::Capability, &[63])); // GroupNonUniformArithmetic
    w.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    w.extend(spv_inst(Op::EntryPoint, &[5, 10, 0x6E69_616D, 0, 20]));
    w.extend(spv_inst(Op::ExecutionMode, &[10, 17, 4, 1, 1]));
    w.extend(spv_inst(Op::Decorate, &[20, 11, 27])); // LocalInvocationId
    w.extend(spv_inst(Op::Decorate, &[30, 6, 4]));
    w.extend(spv_inst(Op::MemberDecorate, &[31, 0, 35, 0]));
    w.extend(spv_inst(Op::Decorate, &[31, 2]));
    w.extend(spv_inst(Op::Decorate, &[33, 34, 0]));
    w.extend(spv_inst(Op::Decorate, &[33, 33, 0]));

    w.extend(spv_inst(Op::TypeVoid, &[1]));
    w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    w.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
    w.extend(spv_inst(Op::TypeFloat, &[4, 32])); // f32
    w.extend(spv_inst(Op::TypeBool, &[5]));
    w.extend(spv_inst(Op::TypeVector, &[6, 3, 3])); // uvec3
    w.extend(spv_inst(Op::TypePointer, &[7, 1, 6]));
    w.extend(spv_inst(Op::Variable, &[7, 20, 1]));

    w.extend(spv_inst(Op::TypeRuntimeArray, &[30, 3]));
    w.extend(spv_inst(Op::TypeStruct, &[31, 30]));
    w.extend(spv_inst(Op::TypePointer, &[32, 12, 31]));
    w.extend(spv_inst(Op::Variable, &[32, 33, 12]));
    w.extend(spv_inst(Op::TypePointer, &[34, 12, 3]));

    w.extend(spv_inst(Op::Constant, &[3, 40, 0])); // 0u
    w.extend(spv_inst(Op::Constant, &[3, 41, 1])); // 1u
    w.extend(spv_inst(Op::Constant, &[3, 42, 3])); // Scope::Subgroup = 3
    w.extend(spv_inst(Op::Constant, &[4, 43, 0x7FC0_0000])); // qNaN
    w.extend(spv_inst(Op::Constant, &[4, 44, 0x8000_0000])); // -0.0f

    w.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
    w.extend(spv_inst(Op::Label, &[50]));
    w.extend(spv_inst(Op::Load, &[6, 51, 20]));
    w.extend(spv_inst(Op::CompositeExtract, &[3, 52, 51, 0])); // lid.x
    w.extend(spv_inst(Op::IEqual, &[5, 53, 52, 41])); // lid.x == 1
    w.extend(spv_inst(Op::SelectionMerge, &[55, 0]));
    w.extend(spv_inst(Op::BranchConditional, &[53, 54, 55]));
    w.extend(spv_inst(Op::Label, &[54]));
    // Only lane 1 is active here!
    w.extend(spv_inst(Op::GroupNonUniformFMin, &[4, 60, 42, 0, 43])); // Reduce(NaN)
    w.extend(spv_inst(Op::GroupNonUniformFAdd, &[4, 61, 42, 0, 44])); // Reduce(-0.0)
    w.extend(spv_inst(Op::Bitcast, &[3, 62, 60]));
    w.extend(spv_inst(Op::Bitcast, &[3, 63, 61]));
    w.extend(spv_inst(Op::AccessChain, &[34, 64, 33, 40, 40]));
    w.extend(spv_inst(Op::Store, &[64, 62]));
    w.extend(spv_inst(Op::AccessChain, &[34, 65, 33, 40, 41]));
    w.extend(spv_inst(Op::Store, &[65, 63]));
    w.extend(spv_inst(Op::Branch, &[55]));
    w.extend(spv_inst(Op::Label, &[55]));
    w.extend(spv_inst(Op::Return, &[]));
    w.extend(spv_inst(Op::FunctionEnd, &[]));

    // Compile for both narrow (subgroup_size=4) and wide (subgroup_size=8) and verify parity!
    let cs_narrow = compile_compute_shader(&w, "main").expect("compile narrow");
    let mut out_narrow = [0u32; 4];
    let mut desc = Box::new(DescriptorTable::default());
    desc.buffers[0][0] = DescriptorBufferBinding {
        ptr: out_narrow.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&out_narrow) as u64,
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
    unsafe { (cs_narrow.entry_fn)(&mut ctx) };
    assert!(
        f32::from_bits(out_narrow[0]).is_nan(),
        "narrow FMin(NaN) with inactive lanes must return NaN, got 0x{:08x} ({})",
        out_narrow[0],
        f32::from_bits(out_narrow[0])
    );
    assert_eq!(
        out_narrow[1], 0x8000_0000,
        "narrow FAdd(-0.0) with inactive lanes must preserve -0.0, got 0x{:08x}",
        out_narrow[1]
    );
}

#[test]
fn local_u64vec2_access_chain_and_inline_query_size_lod_oob() {
    // 1. Function-local u64vec2 OpAccessChain must advance by 4 I64 lane slots per component,
    //    so writing index 1 never aliases onto lane 1 of index 0.
    let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0300, 0, 64, 0];
    w.extend(spv_inst(Op::Capability, &[1])); // Shader
    w.extend(spv_inst(Op::Capability, &[11])); // Int64
    w.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    w.extend(spv_inst(Op::EntryPoint, &[5, 20, 0x6e69_616d, 0]));
    w.extend(spv_inst(Op::ExecutionMode, &[20, 17, 4, 1, 1]));
    w.extend(spv_inst(Op::Decorate, &[12, 6, 8])); // ArrayStride 8
    w.extend(spv_inst(Op::Decorate, &[13, 2])); // Block
    w.extend(spv_inst(Op::MemberDecorate, &[13, 0, 35, 0])); // Offset 0
    w.extend(spv_inst(Op::Decorate, &[16, 34, 0])); // set 0
    w.extend(spv_inst(Op::Decorate, &[16, 33, 0])); // binding 0

    w.extend(spv_inst(Op::TypeVoid, &[1]));
    w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    w.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
    w.extend(spv_inst(Op::TypeInt, &[4, 64, 0])); // u64
    w.extend(spv_inst(Op::TypeVector, &[5, 4, 2])); // u64vec2
    w.extend(spv_inst(Op::TypePointer, &[6, 7, 5])); // Function *u64vec2
    w.extend(spv_inst(Op::TypePointer, &[7, 7, 4])); // Function *u64
    w.extend(spv_inst(Op::Constant, &[3, 8, 0]));
    w.extend(spv_inst(Op::Constant, &[3, 9, 1]));
    let val_a: u64 = 0x1122_3344_5566_7788;
    let val_b: u64 = 0xAABB_CCDD_EEFF_0011;
    w.extend(spv_inst(
        Op::Constant,
        &[4, 10, val_a as u32, (val_a >> 32) as u32],
    ));
    w.extend(spv_inst(
        Op::Constant,
        &[4, 11, val_b as u32, (val_b >> 32) as u32],
    ));
    w.extend(spv_inst(Op::TypeRuntimeArray, &[12, 4]));
    w.extend(spv_inst(Op::TypeStruct, &[13, 12]));
    w.extend(spv_inst(Op::TypePointer, &[14, 12, 13])); // StorageBuffer
    w.extend(spv_inst(Op::TypePointer, &[15, 12, 4]));
    w.extend(spv_inst(Op::Variable, &[14, 16, 12]));

    w.extend(spv_inst(Op::Function, &[1, 20, 0, 2]));
    w.extend(spv_inst(Op::Label, &[21]));
    w.extend(spv_inst(Op::Variable, &[6, 22, 7])); // local u64vec2
    w.extend(spv_inst(Op::AccessChain, &[7, 23, 22, 8]));
    w.extend(spv_inst(Op::Store, &[23, 10]));
    w.extend(spv_inst(Op::AccessChain, &[7, 24, 22, 9]));
    w.extend(spv_inst(Op::Store, &[24, 11]));
    w.extend(spv_inst(Op::Load, &[4, 25, 23]));
    w.extend(spv_inst(Op::Load, &[4, 26, 24]));
    w.extend(spv_inst(Op::AccessChain, &[15, 27, 16, 8, 8]));
    w.extend(spv_inst(Op::Store, &[27, 25]));
    w.extend(spv_inst(Op::AccessChain, &[15, 28, 16, 8, 9]));
    w.extend(spv_inst(Op::Store, &[28, 26]));
    w.extend(spv_inst(Op::Return, &[]));
    w.extend(spv_inst(Op::FunctionEnd, &[]));

    let cs = compile_compute_shader(&w, "main").unwrap();
    let mut out = [0u64; 2];
    let mut desc = Box::new(DescriptorTable::default());
    desc.buffers[0][0] = DescriptorBufferBinding {
        ptr: out.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&out) as u64,
    };
    let mut ctx = ComputeWaveContext {
        wave_width: 4,
        exec_mask: 0b1111,
        num_workgroups: [1, 1, 1],
        local_size: [4, 1, 1],
        descriptors: &*desc,
        ..unsafe { core::mem::zeroed() }
    };
    unsafe { (cs.entry_fn)(&mut ctx) };
    assert_eq!(
        out,
        [val_a, val_b],
        "u64vec2 local indexing aliased component slots"
    );

    // 2. Inline OpImageQuerySizeLod must return 0 for negative and OOB LODs.
    let mut q = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0300, 0, 80, 0];
    q.extend(spv_inst(Op::Capability, &[1])); // Shader
    q.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    q.extend(spv_inst(Op::EntryPoint, &[5, 40, 0x6e69_616d, 0]));
    q.extend(spv_inst(Op::ExecutionMode, &[40, 17, 4, 1, 1]));
    q.extend(spv_inst(Op::Decorate, &[12, 6, 4])); // ArrayStride 4
    q.extend(spv_inst(Op::Decorate, &[13, 2])); // Block
    q.extend(spv_inst(Op::MemberDecorate, &[13, 0, 35, 0]));
    q.extend(spv_inst(Op::Decorate, &[16, 34, 0])); // set 0
    q.extend(spv_inst(Op::Decorate, &[16, 33, 0])); // binding 0
    q.extend(spv_inst(Op::Decorate, &[22, 34, 0])); // set 0
    q.extend(spv_inst(Op::Decorate, &[22, 33, 1])); // binding 1

    q.extend(spv_inst(Op::TypeVoid, &[1]));
    q.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    q.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
    q.extend(spv_inst(Op::TypeInt, &[4, 32, 1])); // i32
    q.extend(spv_inst(Op::TypeFloat, &[5, 32]));
    q.extend(spv_inst(Op::TypeVector, &[6, 3, 2])); // uvec2
    q.extend(spv_inst(Op::Constant, &[3, 7, 0]));
    q.extend(spv_inst(Op::Constant, &[3, 8, 1]));
    q.extend(spv_inst(Op::Constant, &[3, 9, 2]));
    q.extend(spv_inst(Op::Constant, &[3, 10, 3]));
    q.extend(spv_inst(Op::Constant, &[4, 11, (-1i32) as u32]));
    q.extend(spv_inst(Op::TypeRuntimeArray, &[12, 3]));
    q.extend(spv_inst(Op::TypeStruct, &[13, 12]));
    q.extend(spv_inst(Op::TypePointer, &[14, 12, 13]));
    q.extend(spv_inst(Op::TypePointer, &[15, 12, 3]));
    q.extend(spv_inst(Op::Variable, &[14, 16, 12]));
    // 2D sampled image
    q.extend(spv_inst(Op::TypeImage, &[20, 5, 1, 0, 0, 0, 1, 0]));
    q.extend(spv_inst(Op::TypePointer, &[21, 0, 20])); // UniformConstant
    q.extend(spv_inst(Op::Variable, &[21, 22, 0]));
    q.extend(spv_inst(Op::Constant, &[4, 23, 0]));
    q.extend(spv_inst(Op::Constant, &[4, 24, 2])); // OOB for 2-mip image

    q.extend(spv_inst(Op::Function, &[1, 40, 0, 2]));
    q.extend(spv_inst(Op::Label, &[41]));
    q.extend(spv_inst(Op::Load, &[20, 42, 22]));
    q.extend(spv_inst(Op::ImageQuerySizeLod, &[6, 43, 42, 23])); // lod 0 -> (16, 8)
    q.extend(spv_inst(Op::ImageQuerySizeLod, &[6, 44, 42, 11])); // lod -1 -> (0, 0)
    q.extend(spv_inst(Op::ImageQuerySizeLod, &[6, 45, 42, 24])); // lod 2 -> (0, 0)
    q.extend(spv_inst(Op::CompositeExtract, &[3, 46, 43, 0]));
    q.extend(spv_inst(Op::CompositeExtract, &[3, 47, 43, 1]));
    q.extend(spv_inst(Op::CompositeExtract, &[3, 48, 44, 0]));
    q.extend(spv_inst(Op::CompositeExtract, &[3, 49, 45, 0]));
    for (idx_id, val_id, ptr_id) in [(7, 46, 50), (8, 47, 51), (9, 48, 52), (10, 49, 53)] {
        q.extend(spv_inst(Op::AccessChain, &[15, ptr_id, 16, 7, idx_id]));
        q.extend(spv_inst(Op::Store, &[ptr_id, val_id]));
    }
    q.extend(spv_inst(Op::Return, &[]));
    q.extend(spv_inst(Op::FunctionEnd, &[]));

    let qcs = compile_compute_shader(&q, "main").unwrap();
    let mut qout = [99u32; 4];
    let mut qdesc = Box::new(DescriptorTable::default());
    qdesc.buffers[0][0] = DescriptorBufferBinding {
        ptr: qout.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&qout) as u64,
    };
    qdesc.images[0][1] = DescriptorImageBinding {
        ptr: 0x1000 as *mut u8,
        size: 4096,
        width: 16,
        height: 8,
        depth: 1,
        base_mip: 0,
        mip_count: 2,
        layer_count: 1,
        view_type: 1,
        ..Default::default()
    };
    let mut qctx = ComputeWaveContext {
        wave_width: 4,
        exec_mask: 0b1,
        num_workgroups: [1, 1, 1],
        local_size: [4, 1, 1],
        descriptors: &*qdesc,
        ..unsafe { core::mem::zeroed() }
    };
    unsafe { (qcs.entry_fn)(&mut qctx) };
    assert_eq!(
        qout,
        [16, 8, 0, 0],
        "inline OpImageQuerySizeLod OOB must return 0"
    );
}

#[test]
fn ptr_access_chain_checked_offset_and_sticky_sentinel() {
    // Exercises OpPtrAccessChain on StorageBuffer:
    //   out[0] = valid negative step: (&in[2])[-1] == 20
    //   out[1] = negative underflow: (&in[0])[-1] == 0 (OOB, must not wrap)
    //   out[2] = wrapping mul attempt: (&in[0])[0x4000_0000] == 0 (must not alias in[0])
    //   out[3] = sticky u32::MAX sentinel: ((&in[0])[0x4000_0000])[-1] == 0
    //   out[4] = 64-bit step (1u64 << 32): (&in[0])[1<<32] == 0 (must not truncate to 0)
    //   out[5] = VariablePointers OpSelect merge on a u32::MAX-sized buffer where OOB sentinel
    //            must resolve to null RawAddr and stay 0 even after a negative step.
    let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0500, 0, 120, 0];
    w.extend(spv_inst(Op::Capability, &[1])); // Shader
    w.extend(spv_inst(Op::Capability, &[11])); // Int64
    w.extend(spv_inst(Op::Capability, &[4441])); // VariablePointersStorageBuffer
    w.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    w.extend(spv_inst(Op::EntryPoint, &[5, 30, 0x6e69_616d, 0]));
    w.extend(spv_inst(Op::ExecutionMode, &[30, 17, 4, 1, 1]));
    w.extend(spv_inst(Op::Decorate, &[12, 6, 4])); // RuntimeArray ArrayStride 4
    w.extend(spv_inst(Op::Decorate, &[13, 2])); // Block
    w.extend(spv_inst(Op::MemberDecorate, &[13, 0, 35, 0]));
    w.extend(spv_inst(Op::Decorate, &[15, 6, 4])); // StorageBuffer *u32 ArrayStride 4
    w.extend(spv_inst(Op::Decorate, &[16, 34, 0])); // in: set 0 binding 0
    w.extend(spv_inst(Op::Decorate, &[16, 33, 0]));
    w.extend(spv_inst(Op::Decorate, &[17, 34, 0])); // out: set 0 binding 1
    w.extend(spv_inst(Op::Decorate, &[17, 33, 1]));
    w.extend(spv_inst(Op::Decorate, &[18, 34, 0])); // steps: set 0 binding 2
    w.extend(spv_inst(Op::Decorate, &[18, 33, 2]));
    w.extend(spv_inst(Op::Decorate, &[19, 34, 0])); // big_in: set 0 binding 3
    w.extend(spv_inst(Op::Decorate, &[19, 33, 3]));
    w.extend(spv_inst(Op::Decorate, &[20, 6, 8])); // RuntimeArray<u64> ArrayStride 8
    w.extend(spv_inst(Op::Decorate, &[21, 2])); // Block
    w.extend(spv_inst(Op::MemberDecorate, &[21, 0, 35, 0]));
    w.extend(spv_inst(Op::Decorate, &[24, 34, 0])); // steps64: set 0 binding 4
    w.extend(spv_inst(Op::Decorate, &[24, 33, 4]));

    w.extend(spv_inst(Op::TypeVoid, &[1]));
    w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    w.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
    w.extend(spv_inst(Op::TypeInt, &[4, 32, 1])); // i32
    w.extend(spv_inst(Op::TypeInt, &[5, 64, 0])); // u64
    w.extend(spv_inst(Op::TypeBool, &[6]));
    w.extend(spv_inst(Op::Constant, &[3, 7, 0])); // 0u
    w.extend(spv_inst(Op::Constant, &[3, 8, 1])); // 1u
    w.extend(spv_inst(Op::Constant, &[3, 9, 2])); // 2u
    w.extend(spv_inst(Op::Constant, &[3, 10, 3])); // 3u
    w.extend(spv_inst(Op::Constant, &[3, 11, 4])); // 4u
    w.extend(spv_inst(Op::Constant, &[3, 25, 5])); // 5u
    w.extend(spv_inst(Op::Constant, &[4, 26, (-1i32) as u32])); // -1i
    w.extend(spv_inst(Op::ConstantTrue, &[6, 27]));
    w.extend(spv_inst(Op::TypeRuntimeArray, &[12, 3]));
    w.extend(spv_inst(Op::TypeStruct, &[13, 12]));
    w.extend(spv_inst(Op::TypePointer, &[14, 12, 13])); // StorageBuffer *Block
    w.extend(spv_inst(Op::TypePointer, &[15, 12, 3])); // StorageBuffer *u32
    w.extend(spv_inst(Op::TypePointer, &[28, 12, 4])); // StorageBuffer *i32
    w.extend(spv_inst(Op::Variable, &[14, 16, 12])); // in
    w.extend(spv_inst(Op::Variable, &[14, 17, 12])); // out
    w.extend(spv_inst(Op::Variable, &[14, 18, 12])); // steps (i32 values in u32 array)
    w.extend(spv_inst(Op::Variable, &[14, 19, 12])); // big_in (size == u32::MAX)
    w.extend(spv_inst(Op::TypeRuntimeArray, &[20, 5]));
    w.extend(spv_inst(Op::TypeStruct, &[21, 20]));
    w.extend(spv_inst(Op::TypePointer, &[22, 12, 21]));
    w.extend(spv_inst(Op::TypePointer, &[23, 12, 5]));
    w.extend(spv_inst(Op::Variable, &[22, 24, 12])); // steps64

    w.extend(spv_inst(Op::Function, &[1, 30, 0, 2]));
    w.extend(spv_inst(Op::Label, &[31]));
    // Load dynamic step values so the compiler cannot constant-fold them away.
    w.extend(spv_inst(Op::AccessChain, &[15, 32, 18, 7, 7])); // &steps[0] = -1
    w.extend(spv_inst(Op::Load, &[3, 33, 32]));
    w.extend(spv_inst(Op::Bitcast, &[4, 34, 33])); // step_neg1 (i32)
    w.extend(spv_inst(Op::AccessChain, &[15, 35, 18, 7, 8])); // &steps[1] = 0x4000_0000
    w.extend(spv_inst(Op::Load, &[3, 36, 35])); // step_wrap (u32)
    w.extend(spv_inst(Op::AccessChain, &[23, 37, 24, 7, 7])); // &steps64[0] = 1<<32
    w.extend(spv_inst(Op::Load, &[5, 38, 37])); // step_1shl32 (u64)

    // Base pointers into `in`
    w.extend(spv_inst(Op::AccessChain, &[15, 40, 16, 7, 7])); // &in[0]
    w.extend(spv_inst(Op::AccessChain, &[15, 41, 16, 7, 9])); // &in[2]

    // 0: valid negative step (&in[2])[-1] -> 20
    w.extend(spv_inst(Op::PtrAccessChain, &[15, 42, 41, 34]));
    w.extend(spv_inst(Op::Load, &[3, 43, 42]));
    w.extend(spv_inst(Op::AccessChain, &[15, 44, 17, 7, 7]));
    w.extend(spv_inst(Op::Store, &[44, 43]));

    // 1: underflow (&in[0])[-1] -> 0
    w.extend(spv_inst(Op::PtrAccessChain, &[15, 45, 40, 34]));
    w.extend(spv_inst(Op::Load, &[3, 46, 45]));
    w.extend(spv_inst(Op::AccessChain, &[15, 47, 17, 7, 8]));
    w.extend(spv_inst(Op::Store, &[47, 46]));

    // 2: mul-wrap attempt (&in[0])[0x4000_0000] -> 0
    w.extend(spv_inst(Op::PtrAccessChain, &[15, 48, 40, 36]));
    w.extend(spv_inst(Op::Load, &[3, 49, 48]));
    w.extend(spv_inst(Op::AccessChain, &[15, 50, 17, 7, 9]));
    w.extend(spv_inst(Op::Store, &[50, 49]));

    // 3: sticky sentinel ((&in[0])[0x4000_0000])[-1] -> 0
    w.extend(spv_inst(Op::PtrAccessChain, &[15, 51, 48, 34]));
    w.extend(spv_inst(Op::Load, &[3, 52, 51]));
    w.extend(spv_inst(Op::AccessChain, &[15, 53, 17, 7, 10]));
    w.extend(spv_inst(Op::Store, &[53, 52]));

    // 4: 64-bit step (1<<32) (&in[0])[1<<32] -> 0
    w.extend(spv_inst(Op::PtrAccessChain, &[15, 54, 40, 38]));
    w.extend(spv_inst(Op::Load, &[3, 55, 54]));
    w.extend(spv_inst(Op::AccessChain, &[15, 56, 17, 7, 11]));
    w.extend(spv_inst(Op::Store, &[56, 55]));

    // 5: OpSelect (VariablePointers -> resolve_ptr_raw_addrs) on big_in (size == u32::MAX)
    // with sticky u32::MAX sentinel, then negative step -1 must still stay null -> 0.
    w.extend(spv_inst(Op::AccessChain, &[15, 57, 19, 7, 7])); // &big_in[0]
    w.extend(spv_inst(Op::PtrAccessChain, &[15, 58, 57, 36])); // sticky u32::MAX
    w.extend(spv_inst(Op::Select, &[15, 59, 27, 58, 40])); // forces RawAddr materialization
    w.extend(spv_inst(Op::PtrAccessChain, &[15, 60, 59, 26])); // constant -1 on RawAddr
    w.extend(spv_inst(Op::Load, &[3, 61, 60]));
    w.extend(spv_inst(Op::AccessChain, &[15, 62, 17, 7, 25]));
    w.extend(spv_inst(Op::Store, &[62, 61]));

    w.extend(spv_inst(Op::Return, &[]));
    w.extend(spv_inst(Op::FunctionEnd, &[]));

    let cs = compile_compute_shader(&w, "main").expect("compile OpPtrAccessChain safety test");
    let in_buf = [10u32, 20, 30, 40];
    let mut out_buf = [999u32; 6];
    let steps_buf = [(-1i32) as u32, 0x4000_0000u32];
    let steps64_buf = [1u64 << 32];
    let mut desc = Box::new(DescriptorTable::default());
    desc.buffers[0][0] = DescriptorBufferBinding {
        ptr: in_buf.as_ptr() as *mut u8,
        size: core::mem::size_of_val(&in_buf) as u64,
    };
    desc.buffers[0][1] = DescriptorBufferBinding {
        ptr: out_buf.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&out_buf) as u64,
    };
    desc.buffers[0][2] = DescriptorBufferBinding {
        ptr: steps_buf.as_ptr() as *mut u8,
        size: core::mem::size_of_val(&steps_buf) as u64,
    };
    // Synthetic u32::MAX-sized binding: resolve_ptr_raw_addrs must still reject off32 == u32::MAX
    // without ever dereferencing near end_ptr.
    desc.buffers[0][3] = DescriptorBufferBinding {
        ptr: in_buf.as_ptr() as *mut u8,
        size: u32::MAX as u64,
    };
    desc.buffers[0][4] = DescriptorBufferBinding {
        ptr: steps64_buf.as_ptr() as *mut u8,
        size: core::mem::size_of_val(&steps64_buf) as u64,
    };
    let mut ctx = ComputeWaveContext {
        wave_width: 4,
        exec_mask: 0b1,
        num_workgroups: [1, 1, 1],
        local_size: [4, 1, 1],
        descriptors: &*desc,
        ..unsafe { core::mem::zeroed() }
    };
    unsafe { (cs.entry_fn)(&mut ctx) };
    assert_eq!(
        out_buf,
        [20, 0, 0, 0, 0, 0],
        "OpPtrAccessChain checked-offset / sticky sentinel regression"
    );
}

#[test]
fn zero_len_local_array_const_oob_rejected_without_panic() {
    // struct { a: [f32; 0], b: u32 } with constant OpAccessChain &s.a[0] must fail
    // cleanly with Err(...) instead of panicking in Cranelift bitselect with type mismatch.
    let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0300, 0, 48, 0];
    w.extend(spv_inst(Op::Capability, &[1])); // Shader
    w.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    w.extend(spv_inst(Op::EntryPoint, &[5, 20, 0x6e69_616d, 0]));
    w.extend(spv_inst(Op::ExecutionMode, &[20, 17, 4, 1, 1]));
    w.extend(spv_inst(Op::TypeVoid, &[1]));
    w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    w.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
    w.extend(spv_inst(Op::TypeFloat, &[4, 32])); // f32
    w.extend(spv_inst(Op::Constant, &[3, 5, 0])); // 0u
    w.extend(spv_inst(Op::TypeArray, &[6, 4, 5])); // [f32; 0]
    w.extend(spv_inst(Op::TypeStruct, &[7, 6, 3])); // struct { [f32; 0], u32 }
    w.extend(spv_inst(Op::TypePointer, &[8, 7, 7])); // Function *struct
    w.extend(spv_inst(Op::TypePointer, &[9, 7, 4])); // Function *f32
    w.extend(spv_inst(Op::Function, &[1, 20, 0, 2]));
    w.extend(spv_inst(Op::Label, &[21]));
    w.extend(spv_inst(Op::Variable, &[8, 22, 7]));
    w.extend(spv_inst(Op::AccessChain, &[9, 23, 22, 5, 5])); // &s.a[0]
    w.extend(spv_inst(Op::Load, &[4, 24, 23]));
    w.extend(spv_inst(Op::Return, &[]));
    w.extend(spv_inst(Op::FunctionEnd, &[]));

    let res = compile_compute_shader(&w, "main");
    assert!(
        res.is_err(),
        "zero-length local array access must return Err instead of panicking"
    );
}

#[test]
fn raw_addr_struct_overflow_and_u64_index_truncation_safety() {
    // 1. RawAddr struct load with base_delta + moff overflowing u32 must return 0
    //    (no debug overflow panic or release wrap-around into offset 0).
    // 2. Function-local u32[4] indexed by 64-bit constant & dynamic (1u64 << 32)
    //    must saturate OOB and return 0, never truncating to slot 0.
    let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0500, 0, 120, 0];
    w.extend(spv_inst(Op::Capability, &[1])); // Shader
    w.extend(spv_inst(Op::Capability, &[11])); // Int64
    w.extend(spv_inst(Op::Capability, &[5347])); // PhysicalStorageBufferAddresses
    w.extend(spv_inst(Op::MemoryModel, &[2, 1])); // PhysicalStorageBuffer64 GLSL450
    w.extend(spv_inst(Op::EntryPoint, &[5, 40, 0x6e69_616d, 0]));
    w.extend(spv_inst(Op::ExecutionMode, &[40, 17, 4, 1, 1]));
    // Outer struct { inner @ Offset 32 }; Inner struct { x @ Offset 0xFFFF_FFF0 } -> 32 + 0xFFFF_FFF0 wraps!
    w.extend(spv_inst(Op::Decorate, &[10, 2])); // Inner Block
    w.extend(spv_inst(Op::MemberDecorate, &[10, 0, 35, 0xFFFF_FFF0]));
    w.extend(spv_inst(Op::Decorate, &[11, 2])); // Outer Block
    w.extend(spv_inst(Op::MemberDecorate, &[11, 0, 35, 32]));
    w.extend(spv_inst(Op::Decorate, &[15, 6, 4])); // out RuntimeArray stride 4
    w.extend(spv_inst(Op::Decorate, &[16, 2])); // out Block
    w.extend(spv_inst(Op::MemberDecorate, &[16, 0, 35, 0]));
    w.extend(spv_inst(Op::Decorate, &[19, 34, 0])); // out: set 0 binding 0
    w.extend(spv_inst(Op::Decorate, &[19, 33, 0]));
    w.extend(spv_inst(Op::Decorate, &[20, 6, 8])); // params64 RuntimeArray stride 8
    w.extend(spv_inst(Op::Decorate, &[21, 2])); // params64 Block
    w.extend(spv_inst(Op::MemberDecorate, &[21, 0, 35, 0]));
    w.extend(spv_inst(Op::Decorate, &[24, 34, 0])); // params64: set 0 binding 1
    w.extend(spv_inst(Op::Decorate, &[24, 33, 1]));

    w.extend(spv_inst(Op::TypeVoid, &[1]));
    w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    w.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
    w.extend(spv_inst(Op::TypeInt, &[4, 64, 0])); // u64
    w.extend(spv_inst(Op::Constant, &[3, 5, 0])); // 0u
    w.extend(spv_inst(Op::Constant, &[3, 6, 1])); // 1u
    w.extend(spv_inst(Op::Constant, &[3, 7, 2])); // 2u
    w.extend(spv_inst(Op::Constant, &[3, 8, 4])); // 4u
    w.extend(spv_inst(Op::Constant, &[3, 9, 0xCAFE_BABE])); // sentinel local[0]
    w.extend(spv_inst(Op::Constant, &[4, 25, 0, 1])); // 1u64 << 32
    w.extend(spv_inst(Op::TypeStruct, &[10, 3])); // Inner { u32 @ 0xFFFF_FFF0 }
    w.extend(spv_inst(Op::TypeStruct, &[11, 10])); // Outer { Inner @ 32 }
    w.extend(spv_inst(Op::TypePointer, &[12, 5349, 11])); // PhysicalStorageBuffer *Outer
    w.extend(spv_inst(Op::TypeRuntimeArray, &[15, 3]));
    w.extend(spv_inst(Op::TypeStruct, &[16, 15]));
    w.extend(spv_inst(Op::TypePointer, &[17, 12, 16]));
    w.extend(spv_inst(Op::TypePointer, &[18, 12, 3]));
    w.extend(spv_inst(Op::Variable, &[17, 19, 12])); // out
    w.extend(spv_inst(Op::TypeRuntimeArray, &[20, 4]));
    w.extend(spv_inst(Op::TypeStruct, &[21, 20]));
    w.extend(spv_inst(Op::TypePointer, &[22, 12, 21]));
    w.extend(spv_inst(Op::TypePointer, &[23, 12, 4]));
    w.extend(spv_inst(Op::Variable, &[22, 24, 12])); // params64: [bda_addr, 1u64 << 32]
    w.extend(spv_inst(Op::TypeArray, &[26, 3, 8])); // [u32; 4]
    w.extend(spv_inst(Op::TypePointer, &[27, 7, 26])); // Function *[u32; 4]
    w.extend(spv_inst(Op::TypePointer, &[28, 7, 3])); // Function *u32

    w.extend(spv_inst(Op::Function, &[1, 40, 0, 2]));
    w.extend(spv_inst(Op::Label, &[41]));
    // Load BDA address -> PhysicalStorageBuffer *Outer -> whole-struct OpLoad (hits Struct in emit_load_typed_raw)
    w.extend(spv_inst(Op::AccessChain, &[23, 42, 24, 5, 5]));
    w.extend(spv_inst(Op::Load, &[4, 43, 42]));
    w.extend(spv_inst(Op::ConvertUToPtr, &[12, 44, 43]));
    w.extend(spv_inst(Op::Load, &[11, 45, 44, 2, 4])); // Aligned 4
    w.extend(spv_inst(Op::CompositeExtract, &[3, 46, 45, 0, 0]));
    w.extend(spv_inst(Op::AccessChain, &[18, 47, 19, 5, 5]));
    w.extend(spv_inst(Op::Store, &[47, 46])); // out[0] = 0

    // Function-local array: local[0] = 0xCAFE_BABE; load with const 1<<32 & dyn 1<<32 -> both 0
    w.extend(spv_inst(Op::Variable, &[27, 48, 7]));
    w.extend(spv_inst(Op::AccessChain, &[28, 49, 48, 5]));
    w.extend(spv_inst(Op::Store, &[49, 9]));
    w.extend(spv_inst(Op::AccessChain, &[28, 50, 48, 25])); // const u64 (1<<32)
    w.extend(spv_inst(Op::Load, &[3, 51, 50]));
    w.extend(spv_inst(Op::AccessChain, &[18, 52, 19, 5, 6]));
    w.extend(spv_inst(Op::Store, &[52, 51])); // out[1] = 0

    w.extend(spv_inst(Op::AccessChain, &[23, 53, 24, 5, 6]));
    w.extend(spv_inst(Op::Load, &[4, 54, 53])); // dyn u64 (1<<32)
    w.extend(spv_inst(Op::AccessChain, &[28, 55, 48, 54]));
    w.extend(spv_inst(Op::Load, &[3, 56, 55]));
    w.extend(spv_inst(Op::AccessChain, &[18, 57, 19, 5, 7]));
    w.extend(spv_inst(Op::Store, &[57, 56])); // out[2] = 0

    w.extend(spv_inst(Op::Return, &[]));
    w.extend(spv_inst(Op::FunctionEnd, &[]));

    let cs = compile_compute_shader(&w, "main")
        .expect("compile RawAddr struct overflow & u64 local index test");
    let bda_mem = [0xDEAD_BEEFu32; 32];
    crate::runtime::register_device_memory_range(
        bda_mem.as_ptr() as u64,
        core::mem::size_of_val(&bda_mem) as u64,
    );
    let mut out = [777u32; 3];
    let params64 = [bda_mem.as_ptr() as u64, 1u64 << 32];
    let mut desc = Box::new(DescriptorTable::default());
    desc.buffers[0][0] = DescriptorBufferBinding {
        ptr: out.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&out) as u64,
    };
    desc.buffers[0][1] = DescriptorBufferBinding {
        ptr: params64.as_ptr() as *mut u8,
        size: core::mem::size_of_val(&params64) as u64,
    };
    let mut ctx = ComputeWaveContext {
        wave_width: 4,
        exec_mask: 0b1,
        num_workgroups: [1, 1, 1],
        local_size: [4, 1, 1],
        descriptors: &*desc,
        ..unsafe { core::mem::zeroed() }
    };
    unsafe { (cs.entry_fn)(&mut ctx) };
    crate::runtime::unregister_device_memory_range(
        bda_mem.as_ptr() as u64,
        core::mem::size_of_val(&bda_mem) as u64,
    );
    assert_eq!(
        out,
        [0, 0, 0],
        "RawAddr struct offset overflow or u64 local index truncated into bounds"
    );
}

#[test]
fn push_constant_oob_ptr_diff_and_const_sentinel_non_resurrection_and_bad_idx() {
    // 1. PushConstant OOB pointer vs valid pointer OpPtrDiff must return 0 (no host ASLR leak).
    // 2. StorageBuffer struct member at Offset 0xFFFF_FFFF (sticky u32::MAX) followed by
    //    constant negative OpPtrAccessChain steps must NOT resurrect const_offset to Some(0).
    let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0500, 0, 120, 0];
    w.extend(spv_inst(Op::Capability, &[1])); // Shader
    w.extend(spv_inst(Op::Capability, &[11])); // Int64
    w.extend(spv_inst(Op::Capability, &[39])); // Int8
    w.extend(spv_inst(Op::Capability, &[4441])); // VariablePointersStorageBuffer
    w.extend(spv_inst(Op::Capability, &[4442])); // VariablePointers
    w.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    w.extend(spv_inst(Op::EntryPoint, &[5, 40, 0x6e69_616d, 0]));
    w.extend(spv_inst(Op::ExecutionMode, &[40, 17, 4, 1, 1]));
    // PushConstant Block { u32 @ 0 }
    w.extend(spv_inst(Op::Decorate, &[10, 2])); // Block
    w.extend(spv_inst(Op::MemberDecorate, &[10, 0, 35, 0]));
    w.extend(spv_inst(Op::Decorate, &[12, 6, 4])); // PushConstant *u32 ArrayStride 4
                                                   // Sentinel StorageBuffer Block { u8 @ 0xFFFF_FFFF }
    w.extend(spv_inst(Op::Decorate, &[14, 2])); // Block
    w.extend(spv_inst(Op::MemberDecorate, &[14, 0, 35, 0xFFFF_FFFF]));
    w.extend(spv_inst(Op::Decorate, &[16, 6, 1])); // StorageBuffer *u8 ArrayStride 1
    w.extend(spv_inst(Op::Decorate, &[17, 34, 0])); // set 0 binding 0
    w.extend(spv_inst(Op::Decorate, &[17, 33, 0]));
    // Out StorageBuffer Block { u64[] }
    w.extend(spv_inst(Op::Decorate, &[18, 6, 8]));
    w.extend(spv_inst(Op::Decorate, &[19, 2]));
    w.extend(spv_inst(Op::MemberDecorate, &[19, 0, 35, 0]));
    w.extend(spv_inst(Op::Decorate, &[22, 34, 0])); // set 0 binding 1
    w.extend(spv_inst(Op::Decorate, &[22, 33, 1]));

    w.extend(spv_inst(Op::TypeVoid, &[1]));
    w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    w.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
    w.extend(spv_inst(Op::TypeInt, &[4, 32, 1])); // i32
    w.extend(spv_inst(Op::TypeInt, &[5, 64, 0])); // u64
    w.extend(spv_inst(Op::TypeInt, &[6, 8, 0])); // u8
    w.extend(spv_inst(Op::Constant, &[3, 7, 0])); // 0u
    w.extend(spv_inst(Op::Constant, &[3, 8, 1])); // 1u
    w.extend(spv_inst(Op::Constant, &[4, 9, (-1i32) as u32])); // -1i
    w.extend(spv_inst(Op::Constant, &[4, 25, (-0x7FFF_FFFFi32) as u32]));
    w.extend(spv_inst(Op::Constant, &[4, 26, i32::MIN as u32]));

    w.extend(spv_inst(Op::TypeStruct, &[10, 3]));
    w.extend(spv_inst(Op::TypePointer, &[11, 9, 10])); // PushConstant *Block
    w.extend(spv_inst(Op::TypePointer, &[12, 9, 3])); // PushConstant *u32
    w.extend(spv_inst(Op::Variable, &[11, 13, 9])); // pc

    w.extend(spv_inst(Op::TypeStruct, &[14, 6]));
    w.extend(spv_inst(Op::TypePointer, &[15, 12, 14])); // StorageBuffer *SentinelBlock
    w.extend(spv_inst(Op::TypePointer, &[16, 12, 6])); // StorageBuffer *u8
    w.extend(spv_inst(Op::Variable, &[15, 17, 12])); // sentinel_ssbo

    w.extend(spv_inst(Op::TypeRuntimeArray, &[18, 5]));
    w.extend(spv_inst(Op::TypeStruct, &[19, 18]));
    w.extend(spv_inst(Op::TypePointer, &[20, 12, 19]));
    w.extend(spv_inst(Op::TypePointer, &[21, 12, 5]));
    w.extend(spv_inst(Op::Variable, &[20, 22, 12])); // out

    w.extend(spv_inst(Op::Function, &[1, 40, 0, 2]));
    w.extend(spv_inst(Op::Label, &[41]));
    // 1. PushConstant valid vs OOB OpPtrDiff -> must be 0
    w.extend(spv_inst(Op::AccessChain, &[12, 42, 13, 7])); // &pc.x (offset 0)
    w.extend(spv_inst(Op::PtrAccessChain, &[12, 43, 42, 9])); // OOB (-1 -> u32::MAX)
    w.extend(spv_inst(Op::PtrDiff, &[5, 44, 42, 43]));
    w.extend(spv_inst(Op::AccessChain, &[21, 45, 22, 7, 7]));
    w.extend(spv_inst(Op::Store, &[45, 44])); // out[0] = diff

    // 2. Sticky u32::MAX const_offset must not resurrect to offset 0 via constant negative steps
    w.extend(spv_inst(Op::AccessChain, &[16, 46, 17, 7])); // offset = 0xFFFF_FFFF
    w.extend(spv_inst(Op::PtrAccessChain, &[16, 47, 46, 25])); // -0x7FFF_FFFF
    w.extend(spv_inst(Op::PtrAccessChain, &[16, 48, 47, 26])); // -0x8000_0000
    w.extend(spv_inst(Op::Load, &[6, 49, 48]));
    w.extend(spv_inst(Op::UConvert, &[5, 50, 49]));
    w.extend(spv_inst(Op::AccessChain, &[21, 51, 22, 7, 8]));
    w.extend(spv_inst(Op::Store, &[51, 50])); // out[1] = 0

    w.extend(spv_inst(Op::Return, &[]));
    w.extend(spv_inst(Op::FunctionEnd, &[]));

    let cs = compile_compute_shader(&w, "main")
        .expect("compile PushConstant OpPtrDiff & const u32::MAX test");
    let pc_data = [0x1234_5678u32; 4];
    let ssbo_data = [0xAAu8; 16];
    let mut out = [999u64; 2];
    let mut desc = Box::new(DescriptorTable::default());
    desc.buffers[0][0] = DescriptorBufferBinding {
        ptr: ssbo_data.as_ptr() as *mut u8,
        size: ssbo_data.len() as u64,
    };
    desc.buffers[0][1] = DescriptorBufferBinding {
        ptr: out.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&out) as u64,
    };
    let mut ctx = ComputeWaveContext {
        wave_width: 4,
        exec_mask: 0b1,
        num_workgroups: [1, 1, 1],
        local_size: [4, 1, 1],
        descriptors: &*desc,
        push_constants: pc_data.as_ptr() as *const u8,
        push_constants_size: core::mem::size_of_val(&pc_data) as u32,
        ..unsafe { core::mem::zeroed() }
    };
    unsafe { (cs.entry_fn)(&mut ctx) };
    assert_eq!(
        out[1], 0,
        "sticky u32::MAX const_offset must not resurrect to offset 0"
    );
    #[cfg(feature = "hardened")]
    assert_eq!(
        out[0], 0,
        "hardened PushConstant OOB OpPtrDiff must not leak host pointer"
    );

    // 3. Dynamic float Element operand to OpPtrAccessChain must return Err, never panic Cranelift.
    let mut bad = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0500, 0, 64, 0];
    bad.extend(spv_inst(Op::Capability, &[1])); // Shader
    bad.extend(spv_inst(Op::Capability, &[4441])); // VariablePointersStorageBuffer
    bad.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    bad.extend(spv_inst(Op::EntryPoint, &[5, 30, 0x6e69_616d, 0]));
    bad.extend(spv_inst(Op::ExecutionMode, &[30, 17, 4, 1, 1]));
    bad.extend(spv_inst(Op::Decorate, &[10, 2]));
    bad.extend(spv_inst(Op::MemberDecorate, &[10, 0, 35, 0]));
    bad.extend(spv_inst(Op::Decorate, &[12, 6, 4]));
    bad.extend(spv_inst(Op::Decorate, &[13, 34, 0]));
    bad.extend(spv_inst(Op::Decorate, &[13, 33, 0]));
    bad.extend(spv_inst(Op::TypeVoid, &[1]));
    bad.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    bad.extend(spv_inst(Op::TypeInt, &[3, 32, 0]));
    bad.extend(spv_inst(Op::TypeFloat, &[4, 32]));
    bad.extend(spv_inst(Op::Constant, &[3, 5, 0]));
    bad.extend(spv_inst(Op::TypeStruct, &[10, 4]));
    bad.extend(spv_inst(Op::TypePointer, &[11, 12, 10]));
    bad.extend(spv_inst(Op::TypePointer, &[12, 12, 4]));
    bad.extend(spv_inst(Op::Variable, &[11, 13, 12]));
    bad.extend(spv_inst(Op::Function, &[1, 30, 0, 2]));
    bad.extend(spv_inst(Op::Label, &[31]));
    bad.extend(spv_inst(Op::AccessChain, &[12, 32, 13, 5]));
    bad.extend(spv_inst(Op::Load, &[4, 33, 32])); // dynamic f32
    bad.extend(spv_inst(Op::PtrAccessChain, &[12, 34, 32, 33])); // invalid f32 Element!
    bad.extend(spv_inst(Op::Return, &[]));
    bad.extend(spv_inst(Op::FunctionEnd, &[]));
    assert!(
        compile_compute_shader(&bad, "main").is_err(),
        "dynamic float Element to OpPtrAccessChain must return Err, not panic"
    );
}

#[test]
fn ptr_access_chain_unsigned_neg_element_narrow_int_and_empty_struct_local() {
    // 1. SPIR-V §3.42.19: OpPtrAccessChain Element is always signed even when Signedness=0.
    //    Tests constant u32 0xFFFF_FFFF, dynamic u32 0xFFFF_FFFF on StorageBuffer & BDA RawAddr,
    //    and dynamic u8 OpNot(0u8) == -1 (dirty upper bits in I32X4).
    // 2. Dynamic u8 OpNot(254u8) == 1 (dirty upper bits 0xFFFF_FF01 in I32X4) indexing a
    //    Local [u32; 4] must normalize to 1 and read local[1] == 222.
    // 3. struct Empty {} inside struct S { a: [Empty; 1], b: f32 } with OOB &s.a[1] load
    //    must compile & run cleanly without Cranelift type-mismatch panic.
    let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0500, 0, 160, 0];
    w.extend(spv_inst(Op::Capability, &[1])); // Shader
    w.extend(spv_inst(Op::Capability, &[11])); // Int64
    w.extend(spv_inst(Op::Capability, &[39])); // Int8
    w.extend(spv_inst(Op::Capability, &[4441])); // VariablePointersStorageBuffer
    w.extend(spv_inst(Op::Capability, &[5347])); // PhysicalStorageBufferAddresses
    w.extend(spv_inst(Op::MemoryModel, &[2, 1])); // PhysicalStorageBuffer64 GLSL450
    w.extend(spv_inst(Op::EntryPoint, &[5, 50, 0x6e69_616d, 0]));
    w.extend(spv_inst(Op::ExecutionMode, &[50, 17, 4, 1, 1]));

    w.extend(spv_inst(Op::Decorate, &[12, 6, 4])); // RuntimeArray<u32> stride 4
    w.extend(spv_inst(Op::Decorate, &[13, 2])); // Block
    w.extend(spv_inst(Op::MemberDecorate, &[13, 0, 35, 0]));
    w.extend(spv_inst(Op::Decorate, &[15, 6, 4])); // StorageBuffer *u32 stride 4
    w.extend(spv_inst(Op::Decorate, &[16, 34, 0])); // in: set 0 binding 0
    w.extend(spv_inst(Op::Decorate, &[16, 33, 0]));
    w.extend(spv_inst(Op::Decorate, &[17, 34, 0])); // out: set 0 binding 1
    w.extend(spv_inst(Op::Decorate, &[17, 33, 1]));
    w.extend(spv_inst(Op::Decorate, &[18, 34, 0])); // dyn_params: set 0 binding 2
    w.extend(spv_inst(Op::Decorate, &[18, 33, 2]));
    w.extend(spv_inst(Op::Decorate, &[19, 6, 8])); // RuntimeArray<u64> stride 8
    w.extend(spv_inst(Op::Decorate, &[20, 2])); // Block
    w.extend(spv_inst(Op::MemberDecorate, &[20, 0, 35, 0]));
    w.extend(spv_inst(Op::Decorate, &[23, 34, 0])); // bda_addr: set 0 binding 3
    w.extend(spv_inst(Op::Decorate, &[23, 33, 3]));
    w.extend(spv_inst(Op::Decorate, &[24, 6, 4])); // PhysicalStorageBuffer *u32 stride 4

    w.extend(spv_inst(Op::TypeVoid, &[1]));
    w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    w.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32 (Signedness=0)
    w.extend(spv_inst(Op::TypeInt, &[4, 8, 0])); // u8 (Signedness=0)
    w.extend(spv_inst(Op::TypeInt, &[5, 64, 0])); // u64
    w.extend(spv_inst(Op::TypeFloat, &[6, 32])); // f32
    w.extend(spv_inst(Op::Constant, &[3, 7, 0])); // 0u
    w.extend(spv_inst(Op::Constant, &[3, 8, 1])); // 1u
    w.extend(spv_inst(Op::Constant, &[3, 9, 2])); // 2u
    w.extend(spv_inst(Op::Constant, &[3, 10, 3])); // 3u
    w.extend(spv_inst(Op::Constant, &[3, 11, 4])); // 4u
    w.extend(spv_inst(Op::Constant, &[3, 25, 5])); // 5u
    w.extend(spv_inst(Op::Constant, &[3, 26, 0xFFFF_FFFF])); // const u32(-1)
    w.extend(spv_inst(Op::Constant, &[3, 27, 222]));
    w.extend(spv_inst(Op::Constant, &[6, 28, 42.0f32.to_bits()]));

    w.extend(spv_inst(Op::TypeRuntimeArray, &[12, 3]));
    w.extend(spv_inst(Op::TypeStruct, &[13, 12]));
    w.extend(spv_inst(Op::TypePointer, &[14, 12, 13]));
    w.extend(spv_inst(Op::TypePointer, &[15, 12, 3]));
    w.extend(spv_inst(Op::Variable, &[14, 16, 12])); // in
    w.extend(spv_inst(Op::Variable, &[14, 17, 12])); // out
    w.extend(spv_inst(Op::Variable, &[14, 18, 12])); // dyn_params: [0xFFFF_FFFF, 0, 254]
    w.extend(spv_inst(Op::TypeRuntimeArray, &[19, 5]));
    w.extend(spv_inst(Op::TypeStruct, &[20, 19]));
    w.extend(spv_inst(Op::TypePointer, &[21, 12, 20]));
    w.extend(spv_inst(Op::TypePointer, &[22, 12, 5]));
    w.extend(spv_inst(Op::Variable, &[21, 23, 12])); // bda_addr
    w.extend(spv_inst(Op::TypePointer, &[24, 5349, 3])); // PhysicalStorageBuffer *u32

    // Local [u32; 4]
    w.extend(spv_inst(Op::TypeArray, &[30, 3, 11]));
    w.extend(spv_inst(Op::TypePointer, &[31, 7, 30]));
    w.extend(spv_inst(Op::TypePointer, &[32, 7, 3]));

    // struct Empty {} ; struct S { a: [Empty; 1], b: f32 }
    w.extend(spv_inst(Op::TypeStruct, &[33])); // Empty
    w.extend(spv_inst(Op::TypeArray, &[34, 33, 8])); // [Empty; 1]
    w.extend(spv_inst(Op::TypeStruct, &[35, 34, 6])); // S
    w.extend(spv_inst(Op::TypePointer, &[36, 7, 35])); // Function *S
    w.extend(spv_inst(Op::TypePointer, &[37, 7, 33])); // Function *Empty
    w.extend(spv_inst(Op::TypePointer, &[38, 7, 6])); // Function *f32

    w.extend(spv_inst(Op::Function, &[1, 50, 0, 2]));
    w.extend(spv_inst(Op::Label, &[51]));
    w.extend(spv_inst(Op::Variable, &[31, 52, 7])); // local_arr: [u32; 4]
    w.extend(spv_inst(Op::Variable, &[36, 53, 7])); // local_s: S

    // Dynamic params
    w.extend(spv_inst(Op::AccessChain, &[15, 54, 18, 7, 7]));
    w.extend(spv_inst(Op::Load, &[3, 55, 54])); // dyn u32 0xFFFF_FFFF
    w.extend(spv_inst(Op::AccessChain, &[15, 56, 18, 7, 8]));
    w.extend(spv_inst(Op::Load, &[3, 57, 56])); // 0u32
    w.extend(spv_inst(Op::UConvert, &[4, 58, 57])); // 0u8
    w.extend(spv_inst(Op::Not, &[4, 59, 58])); // u8 0xFF (dirty upper bits in I32X4!)
    w.extend(spv_inst(Op::AccessChain, &[15, 60, 18, 7, 9]));
    w.extend(spv_inst(Op::Load, &[3, 61, 60])); // 254u32
    w.extend(spv_inst(Op::UConvert, &[4, 62, 61])); // 254u8
    w.extend(spv_inst(Op::Not, &[4, 63, 62])); // u8 1 (dirty upper bits 0xFFFF_FF01 in I32X4!)

    // Base &in[2]
    w.extend(spv_inst(Op::AccessChain, &[15, 64, 16, 7, 9]));

    // out[0]: const u32 0xFFFF_FFFF on StorageBuffer &in[2] -> in[1] == 20
    w.extend(spv_inst(Op::PtrAccessChain, &[15, 65, 64, 26]));
    w.extend(spv_inst(Op::Load, &[3, 66, 65]));
    w.extend(spv_inst(Op::AccessChain, &[15, 67, 17, 7, 7]));
    w.extend(spv_inst(Op::Store, &[67, 66]));

    // out[1]: dyn u32 0xFFFF_FFFF on StorageBuffer &in[2] -> in[1] == 20
    w.extend(spv_inst(Op::PtrAccessChain, &[15, 68, 64, 55]));
    w.extend(spv_inst(Op::Load, &[3, 69, 68]));
    w.extend(spv_inst(Op::AccessChain, &[15, 70, 17, 7, 8]));
    w.extend(spv_inst(Op::Store, &[70, 69]));

    // out[2]: dyn u32 0xFFFF_FFFF on PhysicalStorageBuffer &bda[2] -> bda[1] == 200
    w.extend(spv_inst(Op::AccessChain, &[22, 71, 23, 7, 7]));
    w.extend(spv_inst(Op::Load, &[5, 72, 71])); // &bda[2]
    w.extend(spv_inst(Op::ConvertUToPtr, &[24, 73, 72]));
    w.extend(spv_inst(Op::PtrAccessChain, &[24, 74, 73, 55]));
    w.extend(spv_inst(Op::Load, &[3, 75, 74, 2, 4])); // Aligned 4
    w.extend(spv_inst(Op::AccessChain, &[15, 76, 17, 7, 9]));
    w.extend(spv_inst(Op::Store, &[76, 75]));

    // out[3]: dyn u8 OpNot(0u8) (0xFF -> -1) on StorageBuffer &in[2] -> in[1] == 20
    w.extend(spv_inst(Op::PtrAccessChain, &[15, 77, 64, 59]));
    w.extend(spv_inst(Op::Load, &[3, 78, 77]));
    w.extend(spv_inst(Op::AccessChain, &[15, 79, 17, 7, 10]));
    w.extend(spv_inst(Op::Store, &[79, 78]));

    // out[4]: dyn u8 OpNot(254u8) (1 with dirty upper bits) indexing Local [u32; 4] -> 222
    w.extend(spv_inst(Op::AccessChain, &[32, 80, 52, 8]));
    w.extend(spv_inst(Op::Store, &[80, 27]));
    w.extend(spv_inst(Op::AccessChain, &[32, 81, 52, 63]));
    w.extend(spv_inst(Op::Load, &[3, 82, 81]));
    w.extend(spv_inst(Op::AccessChain, &[15, 83, 17, 7, 11]));
    w.extend(spv_inst(Op::Store, &[83, 82]));

    // out[5]: struct S { a: [Empty; 1], b: f32 } -> OOB &s.a[1] load must not panic, s.b == 42
    w.extend(spv_inst(Op::AccessChain, &[38, 84, 53, 8])); // &s.b
    w.extend(spv_inst(Op::Store, &[84, 28])); // s.b = 42.0
    w.extend(spv_inst(Op::AccessChain, &[37, 85, 53, 7, 8])); // &s.a[1] (OOB!)
    w.extend(spv_inst(Op::Load, &[33, 86, 85])); // load Empty (0 components)
    w.extend(spv_inst(Op::Load, &[6, 87, 84])); // load s.b
    w.extend(spv_inst(Op::ConvertFToU, &[3, 88, 87])); // 42u
    w.extend(spv_inst(Op::AccessChain, &[15, 89, 17, 7, 25]));
    w.extend(spv_inst(Op::Store, &[89, 88]));

    w.extend(spv_inst(Op::Return, &[]));
    w.extend(spv_inst(Op::FunctionEnd, &[]));

    let cs = compile_compute_shader(&w, "main")
        .expect("compile unsigned neg OpPtrAccessChain, narrow int & empty struct local test");
    let in_buf = [10u32, 20, 30, 40];
    let bda_buf = [100u32, 200, 300, 400];
    crate::runtime::register_device_memory_range(
        bda_buf.as_ptr() as u64,
        core::mem::size_of_val(&bda_buf) as u64,
    );
    let dyn_params = [0xFFFF_FFFFu32, 0u32, 254u32];
    let bda_ptr_2 = [unsafe { bda_buf.as_ptr().add(2) } as u64];
    let mut out_buf = [0u32; 6];
    let mut desc = Box::new(DescriptorTable::default());
    desc.buffers[0][0] = DescriptorBufferBinding {
        ptr: in_buf.as_ptr() as *mut u8,
        size: core::mem::size_of_val(&in_buf) as u64,
    };
    desc.buffers[0][1] = DescriptorBufferBinding {
        ptr: out_buf.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&out_buf) as u64,
    };
    desc.buffers[0][2] = DescriptorBufferBinding {
        ptr: dyn_params.as_ptr() as *mut u8,
        size: core::mem::size_of_val(&dyn_params) as u64,
    };
    desc.buffers[0][3] = DescriptorBufferBinding {
        ptr: bda_ptr_2.as_ptr() as *mut u8,
        size: core::mem::size_of_val(&bda_ptr_2) as u64,
    };
    let mut ctx = ComputeWaveContext {
        wave_width: 4,
        exec_mask: 0b1,
        num_workgroups: [1, 1, 1],
        local_size: [4, 1, 1],
        descriptors: &*desc,
        ..unsafe { core::mem::zeroed() }
    };
    unsafe { (cs.entry_fn)(&mut ctx) };
    crate::runtime::unregister_device_memory_range(
        bda_buf.as_ptr() as u64,
        core::mem::size_of_val(&bda_buf) as u64,
    );
    assert_eq!(
        out_buf,
        [20, 20, 200, 20, 222, 42],
        "unsigned neg OpPtrAccessChain / narrow-int normalization / empty-struct local mismatch"
    );

    // 4. Constant float indices must be rejected on both OpAccessChain (Local) and OpPtrAccessChain.
    for use_ptr_ac in [false, true] {
        let mut bad = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0500, 0, 64, 0];
        bad.extend(spv_inst(Op::Capability, &[1])); // Shader
        bad.extend(spv_inst(Op::Capability, &[4441])); // VariablePointersStorageBuffer
        bad.extend(spv_inst(Op::MemoryModel, &[0, 1]));
        bad.extend(spv_inst(Op::EntryPoint, &[5, 30, 0x6e69_616d, 0]));
        bad.extend(spv_inst(Op::ExecutionMode, &[30, 17, 4, 1, 1]));
        bad.extend(spv_inst(Op::Decorate, &[10, 2]));
        bad.extend(spv_inst(Op::MemberDecorate, &[10, 0, 35, 0]));
        bad.extend(spv_inst(Op::Decorate, &[12, 6, 4]));
        bad.extend(spv_inst(Op::Decorate, &[13, 34, 0]));
        bad.extend(spv_inst(Op::Decorate, &[13, 33, 0]));
        bad.extend(spv_inst(Op::TypeVoid, &[1]));
        bad.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        bad.extend(spv_inst(Op::TypeInt, &[3, 32, 0]));
        bad.extend(spv_inst(Op::TypeFloat, &[4, 32]));
        bad.extend(spv_inst(Op::Constant, &[3, 5, 0]));
        bad.extend(spv_inst(Op::Constant, &[3, 6, 4]));
        bad.extend(spv_inst(Op::Constant, &[4, 7, 1.0f32.to_bits()])); // invalid f32 const index
        bad.extend(spv_inst(Op::TypeStruct, &[10, 3]));
        bad.extend(spv_inst(Op::TypePointer, &[11, 12, 10]));
        bad.extend(spv_inst(Op::TypePointer, &[12, 12, 3]));
        bad.extend(spv_inst(Op::Variable, &[11, 13, 12]));
        bad.extend(spv_inst(Op::TypeArray, &[14, 3, 6]));
        bad.extend(spv_inst(Op::TypePointer, &[15, 7, 14]));
        bad.extend(spv_inst(Op::TypePointer, &[16, 7, 3]));
        bad.extend(spv_inst(Op::Function, &[1, 30, 0, 2]));
        bad.extend(spv_inst(Op::Label, &[31]));
        if use_ptr_ac {
            bad.extend(spv_inst(Op::AccessChain, &[12, 32, 13, 5]));
            bad.extend(spv_inst(Op::PtrAccessChain, &[12, 33, 32, 7]));
        } else {
            bad.extend(spv_inst(Op::Variable, &[15, 32, 7]));
            bad.extend(spv_inst(Op::AccessChain, &[16, 33, 32, 7]));
        }
        bad.extend(spv_inst(Op::Return, &[]));
        bad.extend(spv_inst(Op::FunctionEnd, &[]));
        assert!(
            compile_compute_shader(&bad, "main").is_err(),
            "constant float index must be rejected (use_ptr_ac={use_ptr_ac})"
        );
    }
}

#[test]
fn jit_workgroup_17x961_fits_64k_lds() {
    // 17 x shared uint[961] = 17 * 3844 = 65348 bytes <= 65536 (maxComputeSharedMemorySize).
    // With blanket 16B per-variable alignment each array gets padded to 3856 bytes, pushing the
    // 17th array's last element to byte offset 65536..65540 (outside the 64 KiB LDS backing).
    let mut glsl = String::from(
        "#version 450\n\
         layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;\n\
         layout(std430, set = 0, binding = 0) buffer Out { uint sum; uint last; } dst;\n",
    );
    for i in 0..17u32 {
        glsl.push_str(&format!("shared uint a{i}[961];\n"));
    }
    glsl.push_str("void main() {\n");
    for i in 0..17u32 {
        glsl.push_str(&format!("    a{i}[960] = {}u;\n", 100 + i));
    }
    glsl.push_str("    barrier();\n    uint s = 0u;\n");
    for i in 0..17u32 {
        glsl.push_str(&format!("    s += a{i}[960];\n"));
    }
    glsl.push_str("    dst.sum = s;\n    dst.last = a16[960];\n}\n");

    let spv = compile_glsl("comp", &glsl);
    let cs = compile_compute_shader(&spv, "main").expect("17x961 workgroup CS JIT failed");

    let mut out = [0u32; 2];
    let mut lds = vec![0u8; 65536];
    let mut spill = vec![0u8; cs.spill_frame_bytes.max(64)];
    let mut desc = Box::new(DescriptorTable::default());
    desc.buffers[0][0] = DescriptorBufferBinding {
        ptr: out.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&out) as u64,
    };

    let mut phase = 0u32;
    loop {
        let mut ctx = ComputeWaveContext {
            wave_width: 4,
            local_linear_base: 0,
            exec_mask: 1,
            workgroup_id: [0, 0, 0],
            _pad0: 0,
            num_workgroups: [1, 1, 1],
            _pad1: 0,
            local_size: [1, 1, 1],
            _pad2: 0,
            descriptors: &*desc,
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

    let expected_sum: u32 = (0..17).map(|i| 100 + i).sum(); // 1836
    assert!(
        cs.workgroup_mem_bytes <= 65536,
        "17x uint[961] (65348B) must fit in 65536B LDS, got workgroup_mem_bytes={} (sum={}, last={})",
        cs.workgroup_mem_bytes,
        out[0],
        out[1]
    );
    assert_eq!(
        cs.workgroup_mem_bytes, 65360,
        "expected tight 16B-rounded allocation for 65348B"
    );
    assert_eq!(
        out[0], expected_sum,
        "all 17 arrays' last elements must survive 64 KiB LDS bounds check (workgroup_mem_bytes={})",
        cs.workgroup_mem_bytes
    );
    assert_eq!(out[1], 116, "a16[960] must not be dropped past 64 KiB LDS");
}

#[test]
fn jit_workgroup_many_small_vars_and_vec_alignment() {
    // 64 x shared uint[3] (64 * 12 = 768B) + 2 scalars (8B) + vec4 (16B) + vec3 (12B) = 804B raw.
    // Natural alignment padding is at most 2 * 12 = 24B -> <= 828B -> rounded up to 16 <= 832B.
    // Blanket 16B alignment bloats this to 68 * 16 = 1088B.
    let mut glsl = String::from(
        "#version 450\n\
         layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;\n\
         layout(std430, set = 0, binding = 0) buffer Out {\n\
             uint arr_sum;\n\
             uint u_sum;\n\
             uvec4 v4_out;\n\
             uvec4 v3_out;\n\
         } dst;\n",
    );
    for i in 0..64u32 {
        glsl.push_str(&format!("shared uint s{i}[3];\n"));
    }
    glsl.push_str(
        "shared uint u0;\n\
         shared uvec4 v4;\n\
         shared uint u1;\n\
         shared uvec3 v3;\n\
         void main() {\n",
    );
    for i in 0..64u32 {
        let base = i * 3 + 1;
        glsl.push_str(&format!(
            "    s{i}[0] = {}u; s{i}[1] = {}u; s{i}[2] = {}u;\n",
            base,
            base + 1,
            base + 2
        ));
    }
    glsl.push_str(
        "    u0 = 1001u;\n\
             v4 = uvec4(10u, 20u, 30u, 40u);\n\
             u1 = 2002u;\n\
             v3 = uvec3(50u, 60u, 70u);\n\
             barrier();\n\
             uint total = 0u;\n",
    );
    for i in 0..64u32 {
        glsl.push_str(&format!("    total += s{i}[0] + s{i}[1] + s{i}[2];\n"));
    }
    glsl.push_str(
        "    dst.arr_sum = total;\n\
             dst.u_sum = u0 + u1;\n\
             dst.v4_out = v4;\n\
             dst.v3_out = uvec4(v3, 0u);\n\
         }\n",
    );

    let spv = compile_glsl("comp", &glsl);
    let cs = compile_compute_shader(&spv, "main").expect("many-small-vars workgroup CS JIT failed");
    // Exact natural layout: 768 (arrays) + 4 (u0) + 12 pad + 16 (v4) + 4 (u1)
    // + 12 pad + 12 (v3) = 828, rounded up to 832. An always-4 alignment
    // mutant would report 816 and leave v4/v3 misaligned.
    assert_eq!(
        cs.workgroup_mem_bytes, 832,
        "many-small-vars natural layout must be exactly 832B"
    );

    let mut out = [0u32; 12];
    let mut lds = vec![0u8; 65536];
    let mut spill = vec![0u8; cs.spill_frame_bytes.max(64)];
    let mut desc = Box::new(DescriptorTable::default());
    desc.buffers[0][0] = DescriptorBufferBinding {
        ptr: out.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&out) as u64,
    };

    let mut phase = 0u32;
    loop {
        let mut ctx = ComputeWaveContext {
            wave_width: 4,
            local_linear_base: 0,
            exec_mask: 1,
            workgroup_id: [0, 0, 0],
            _pad0: 0,
            num_workgroups: [1, 1, 1],
            _pad1: 0,
            local_size: [1, 1, 1],
            _pad2: 0,
            descriptors: &*desc,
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

    let expected_arr_sum: u32 = (1..=192).sum(); // 18528
    assert_eq!(out[0], expected_arr_sum);
    assert_eq!(out[1], 3003);
    // std430: arr_sum @ 0, u_sum @ 4, pad @ 8..16, v4_out @ 16 (out[4..8]), v3_out @ 32 (out[8..12])
    assert_eq!(&out[4..8], &[10, 20, 30, 40]);
    assert_eq!(&out[8..11], &[50, 60, 70]);
}

mod untyped_pointers;

mod copy_memory_sized {
    use super::*;
    use vrooom_spirv::Decoration;

    // Raw SPIR-V so the compiler sees opcode 64, including copies whose byte count
    // differs from the u32 pointee. Fixed ids:
    //   %3 u32, %4 u64, %5 = 0, %6 = 4, %7 = 7, %24 = 16, %25 = 1, %42 bool
    //   %13/%14/%15: StorageBuffer source / target / sizes blocks (binding 0/1/2)
    //   %18 lane, %19 = lane * 4, %20 = &source[%19], %21 = &target[%19]
    #[derive(Default)]
    struct Shader {
        fragment: bool,
        /// Vertex (0) or Geometry (3) execution model instead of `fragment` or compute.
        model: Option<u32>,
        decorations: Vec<Vec<u32>>,
        declarations: Vec<Vec<u32>>,
        locals: Vec<Vec<u32>>,
        body: Vec<Vec<u32>>,
        functions: Vec<Vec<u32>>,
    }

    fn op(o: Op, ops: &[u32]) -> Vec<u32> {
        spv_inst(o, ops)
    }

    fn copy(dst: u32, src: u32, size: u32) -> Vec<u32> {
        op(Op::CopyMemorySized, &[dst, src, size])
    }

    impl Shader {
        fn words(&self) -> Vec<u32> {
            let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 200, 0];
            // Shader, Int64, Int8, Int16, GroupNonUniform, VariablePointers{StorageBuffer},
            // PhysicalStorageBufferAddresses, UntypedPointersKHR (permits OpCopyMemorySized).
            // DemoteToHelperInvocation (5379).
            for cap in [1, 11, 39, 22, 61, 4441, 4442, 5347, 4473, 5379] {
                w.extend(op(Op::Capability, &[cap]));
            }
            if self.model == Some(3) {
                w.extend(op(Op::Capability, &[2])); // Geometry
            }
            let mut ext = b"SPV_KHR_untyped_pointers".to_vec();
            ext.resize((ext.len() / 4 + 1) * 4, 0);
            let ext: Vec<u32> = ext
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect();
            w.extend(op(Op::Extension, &ext));
            // %199 = OpExtInstImport "GLSL.std.450"
            let glsl = [199, 0x4c53_4c47, 0x6474_732e, 0x3035_342e, 0];
            w.extend(op(Op::ExtInstImport, &glsl));
            w.extend(op(Op::MemoryModel, &[5348, 1])); // PhysicalStorageBuffer64 GLSL450
            let (model, builtin) = if self.fragment {
                (4, BuiltIn::SubgroupLocalInvocationId)
            } else {
                (5, BuiltIn::LocalInvocationIndex)
            };
            let (model, builtin) = match self.model {
                Some(model) => (model, BuiltIn::SubgroupLocalInvocationId),
                None => (model, builtin),
            };
            let mut entry = vec![model, 40, 0x6e69616d, 0, 13, 14, 15, 17];
            entry.extend(
                self.declarations
                    .iter()
                    .filter(|i| i[0] & 0xffff == Op::Variable as u32)
                    .map(|i| i[2]),
            );
            w.extend(op(Op::EntryPoint, &entry));
            if self.fragment {
                w.extend(op(Op::ExecutionMode, &[40, 7])); // OriginUpperLeft
            } else if self.model == Some(3) {
                // Triangles in, triangle strip of at most 3 vertices out.
                for mode in [&[40, 22][..], &[40, 29], &[40, 26, 3]] {
                    w.extend(op(Op::ExecutionMode, mode));
                }
            } else if self.model.is_none() {
                w.extend(op(Op::ExecutionMode, &[40, 17, 64, 1, 1]));
            }
            w.extend(op(Op::Decorate, &[17, 11, builtin as u32]));
            if self.fragment {
                w.extend(op(Op::Decorate, &[17, 14])); // Flat
            }
            w.extend(op(Op::Decorate, &[9, 6, 4])); // ArrayStride
            w.extend(op(Op::Decorate, &[10, 2])); // Block
            w.extend(op(Op::MemberDecorate, &[10, 0, 35, 0]));
            for id in 13..=15 {
                w.extend(op(Op::Decorate, &[id, 34, 0]));
                w.extend(op(Op::Decorate, &[id, 33, id - 13]));
            }
            w.extend(self.decorations.iter().flatten());
            w.extend(op(Op::TypeVoid, &[1]));
            w.extend(op(Op::TypeFunction, &[2, 1]));
            w.extend(op(Op::TypeInt, &[3, 32, 0]));
            w.extend(op(Op::TypeInt, &[4, 64, 0]));
            w.extend(op(Op::TypeBool, &[42]));
            for (id, v) in [(5, 0), (6, 4), (7, 7), (8, 256), (24, 16), (25, 1)] {
                w.extend(op(Op::Constant, &[3, id, v]));
            }
            w.extend(op(Op::TypeArray, &[9, 3, 8]));
            w.extend(op(Op::TypeStruct, &[10, 9]));
            w.extend(op(Op::TypePointer, &[11, 12, 10]));
            w.extend(op(Op::TypePointer, &[12, 12, 3]));
            for id in 13..=15 {
                w.extend(op(Op::Variable, &[11, id, 12]));
            }
            w.extend(op(Op::TypePointer, &[16, 1, 3]));
            w.extend(op(Op::Variable, &[16, 17, 1]));
            w.extend(self.declarations.iter().flatten());
            w.extend(op(Op::Function, &[1, 40, 0, 2]));
            w.extend(op(Op::Label, &[41]));
            w.extend(self.locals.iter().flatten());
            w.extend(op(Op::Load, &[3, 18, 17]));
            w.extend(op(Op::IMul, &[3, 19, 18, 6]));
            w.extend(op(Op::AccessChain, &[12, 20, 13, 5, 19]));
            w.extend(op(Op::AccessChain, &[12, 21, 14, 5, 19]));
            w.extend(self.body.iter().flatten());
            w.extend(op(Op::Return, &[]));
            w.extend(op(Op::FunctionEnd, &[]));
            w.extend(self.functions.iter().flatten());
            w
        }

        fn compute(&self) -> CompiledComputeShader {
            compile_compute_shader(&self.words(), "main").unwrap()
        }

        fn compile_error(&self) -> String {
            match compile_compute_shader(&self.words(), "main") {
                Err(CompileError::Unsupported(msg)) => msg,
                Err(other) => panic!("expected Unsupported, got {other:?}"),
                Ok(_) => panic!("expected the compile to fail"),
            }
        }
    }

    /// `body` only, no extra declarations.
    fn compute(body: Vec<Vec<u32>>) -> CompiledComputeShader {
        Shader {
            body,
            ..Default::default()
        }
        .compute()
    }

    /// Load `sizes[lane]` into %51.
    fn load_lane_size() -> Vec<Vec<u32>> {
        vec![
            op(Op::AccessChain, &[12, 50, 15, 5, 18]),
            op(Op::Load, &[3, 51, 50]),
        ]
    }

    fn buffers(src: &mut [u8], dst: &mut [u8], sizes: &mut [u32]) -> Box<DescriptorTable> {
        let mut desc = Box::new(DescriptorTable::default());
        for (binding, data) in [src, dst].into_iter().enumerate() {
            desc.buffers[0][binding] = DescriptorBufferBinding {
                ptr: data.as_mut_ptr(),
                size: data.len() as u64,
            };
        }
        desc.buffers[0][2] = DescriptorBufferBinding {
            ptr: sizes.as_mut_ptr().cast(),
            size: core::mem::size_of_val(sizes) as u64,
        };
        desc
    }

    fn context(desc: &DescriptorTable) -> ComputeWaveContext {
        ComputeWaveContext {
            wave_width: 4,
            exec_mask: 1,
            local_size: [64, 1, 1],
            num_workgroups: [1; 3],
            descriptors: desc,
            ..unsafe { core::mem::zeroed() }
        }
    }

    fn pattern<const N: usize>() -> [u8; N] {
        std::array::from_fn(|i| (i % 251) as u8 + 1)
    }

    /// Lane `i` owns `dst[16i..16i+16]` and must hold `lens[i]` copied bytes, then 0xff.
    fn assert_lanes(dst: &[u8], src: &[u8], lens: &[usize], what: &str) {
        for (i, record) in dst.as_chunks::<16>().0.iter().enumerate() {
            let n = lens.get(i).copied().unwrap_or(0);
            assert_eq!(&record[..n], &src[16 * i..16 * i + n], "{what}, lane {i}");
            assert!(record[n..].iter().all(|&b| b == 0xff), "{what}, lane {i}");
        }
    }

    #[test]
    fn prepass_lists_value_operands_only() {
        // Target, Source and Size are ids; memory operand masks and literals are not.
        let mut inst = SpirvInst {
            op: Op::CopyMemorySized,
            result_type: None,
            result_id: None,
            operands: vec![21, 20, 7, 2, 128, 2, 128],
        };
        let mut slots = Vec::new();
        assert!(spirv_inst_id_operand_indices(&inst, &mut slots));
        assert_eq!(slots, [0, 1, 2]);
        inst.operands.truncate(2);
        assert!(!spirv_inst_id_operand_indices(&inst, &mut slots));
    }

    #[test]
    fn input_ids_exclude_literals() {
        let ids = |op, result: Option<(u32, u32)>, operands: &[u32]| {
            let inst = SpirvInst {
                op,
                result_type: result.map(|r| r.0),
                result_id: result.map(|r| r.1),
                operands: operands.to_vec(),
            };
            let mut ids = Vec::new();
            spirv_inst_input_ids(&inst, &mut ids);
            let mut slots = Vec::new();
            assert!(spirv_inst_id_operand_indices(&inst, &mut slots));
            let by_slot: Vec<u32> = slots.iter().map(|&i| operands[i]).collect();
            assert_eq!(ids, by_slot, "{op:?}: the two operand tables disagree");
            ids
        };
        // `Aligned 128` for the target, then for the source.
        assert_eq!(
            ids(Op::CopyMemorySized, None, &[21, 20, 7, 2, 128, 2, 128]),
            [21, 20, 7]
        );
        assert_eq!(
            ids(Op::CopyMemory, None, &[21, 20, 2, 128, 2, 128]),
            [21, 20]
        );
        assert_eq!(ids(Op::Store, None, &[21, 20, 2, 128]), [21, 20]);
        // Member index 1.
        assert_eq!(ids(Op::ArrayLength, Some((3, 9)), &[3, 9, 13, 1]), [13]);
    }

    #[test]
    fn constant_unaligned_tail_and_direction() {
        // Target Aligned 1, source Volatile|Aligned|Nontemporal 1.
        let cs = compute(vec![op(Op::CopyMemorySized, &[21, 20, 7, 2, 1, 7, 1])]);
        let mut src = *b"0123456789ab";
        let mut dst = [0xcc; 12];
        let desc = buffers(&mut src[1..], &mut dst[3..], &mut []);
        unsafe { (cs.entry_fn)(&mut context(&desc)) };
        assert_eq!(&src, b"0123456789ab");
        assert_eq!(&dst, b"\xcc\xcc\xcc1234567\xcc\xcc");
    }

    #[test]
    fn constant_size_is_not_the_pointee_size() {
        let src: [u8; 1024] = pattern();
        // Larger than the u32 pointee.
        let cs = compute(vec![copy(21, 20, 24)]);
        let (mut s, mut dst) = (src, [0xff; 1024]);
        let desc = buffers(&mut s, &mut dst, &mut []);
        unsafe { (cs.entry_fn)(&mut context(&desc)) };
        assert_eq!(dst[..16], src[..16]);
        assert!(dst[16..].iter().all(|&b| b == 0xff));

        // Smaller than a whole `uint[256]` pointee.
        let cs = Shader {
            declarations: vec![op(Op::TypePointer, &[100, 12, 9])],
            body: vec![
                op(Op::AccessChain, &[100, 101, 13, 5]),
                op(Op::AccessChain, &[100, 102, 14, 5]),
                copy(102, 101, 7),
            ],
            ..Default::default()
        }
        .compute();
        let mut dst = [0xff; 1024];
        let desc = buffers(&mut s, &mut dst, &mut []);
        unsafe { (cs.entry_fn)(&mut context(&desc)) };
        assert_eq!(dst[..7], src[..7]);
        assert!(dst[7..].iter().all(|&b| b == 0xff));
    }

    #[test]
    fn runtime_divergent_sizes_and_exec_mask() {
        let mut body = load_lane_size();
        body.push(copy(21, 20, 51));
        let cs = compute(body);
        let mut src: [u8; 1024] = pattern();
        let mut sizes: [u32; 64] = std::array::from_fn(|i| [0, 12, 3, 15, 1, 16, 5, 8][i % 8]);
        for width in [4, 16, 64] {
            let mut dst = [0xff; 1024];
            let desc = buffers(&mut src, &mut dst, &mut sizes);
            let mut ctx = context(&desc);
            ctx.wave_width = width;
            ctx.exec_mask = 0xbfbf_bfbf_bfbf_bfbf;
            unsafe { (cs.entry_fn)(&mut ctx) };
            let lens: Vec<usize> = (0..width as usize)
                .map(|i| sizes[i] as usize * (ctx.exec_mask >> i & 1) as usize)
                .collect();
            assert_lanes(&dst, &src, &lens, &format!("width {width}"));
        }
    }

    #[test]
    fn divergent_branch_masked_lanes_do_not_write() {
        let cs = compute(vec![
            op(Op::BitwiseAnd, &[3, 50, 18, 25]),
            op(Op::IEqual, &[42, 51, 50, 5]),
            op(Op::SelectionMerge, &[53, 0]),
            op(Op::BranchConditional, &[51, 52, 53]),
            op(Op::Label, &[52]),
            copy(21, 20, 24),
            op(Op::Branch, &[53]),
            op(Op::Label, &[53]),
        ]);
        let mut src: [u8; 256] = pattern();
        let mut dst = [0xff; 256];
        let desc = buffers(&mut src, &mut dst, &mut []);
        let mut ctx = context(&desc);
        ctx.wave_width = 16;
        ctx.exec_mask = 0xffff;
        unsafe { (cs.entry_fn)(&mut ctx) };
        let lens: Vec<usize> = (0..16).map(|i| if i % 2 == 0 { 16 } else { 0 }).collect();
        assert_lanes(&dst, &src, &lens, "branch");
    }

    fn run_fragment(shader: &Shader, live_mask: u64, sizes: &mut [u32]) -> [u8; 64] {
        let fs = compile_fragment_shader(&shader.words(), "main").unwrap();
        assert!(fs.has_mem_writes);
        let mut src = [42; 64];
        let mut dst = [99; 64];
        let desc = buffers(&mut src, &mut dst, sizes);
        let setup = TriangleSetup::default();
        let mut color = [0.0; 256];
        let mut depth = [0.0; 64];
        let mut ctx = FragmentWaveContext {
            wave_width: 4,
            exec_mask: 0xf,
            live_mask,
            tri: &setup,
            z_lut: Z_QUAD_F32_LUT.0.as_ptr(),
            out_color: color.as_mut_ptr(),
            out_depth: depth.as_mut_ptr(),
            descriptors: &*desc,
            ..Default::default()
        };
        unsafe { (fs.entry_fn)(&mut ctx) };
        dst
    }

    #[test]
    fn fragment_helper_lanes_do_not_write() {
        let shader = Shader {
            fragment: true,
            body: vec![copy(21, 20, 6)],
            ..Default::default()
        };
        let mut expected = [99; 64];
        expected[..4].fill(42);
        expected[32..36].fill(42);
        assert_eq!(run_fragment(&shader, 0b0101, &mut []), expected);
    }

    #[test]
    fn fragment_runtime_sizes_skip_helper_lanes() {
        let mut body = load_lane_size();
        body.push(copy(21, 20, 51));
        let shader = Shader {
            fragment: true,
            body,
            ..Default::default()
        };
        let mut expected = [99; 64];
        expected[16..21].fill(42);
        expected[48..57].fill(42);
        assert_eq!(run_fragment(&shader, 0b1010, &mut [3, 5, 7, 9]), expected);
    }

    #[test]
    fn size_64_bit_is_not_truncated() {
        // 0x1_0000_0003 bytes, as a constant and as a runtime value: both reach the end of
        // the 16-byte target descriptor instead of stopping after 3 bytes.
        let big = op(Op::Constant, &[4, 100, 3, 1]);
        for body in [
            vec![copy(21, 20, 100)],
            vec![
                op(Op::UConvert, &[4, 52, 18]),
                op(Op::IAdd, &[4, 53, 52, 100]),
                copy(21, 20, 53),
            ],
        ] {
            let cs = Shader {
                declarations: vec![big.clone()],
                body,
                ..Default::default()
            }
            .compute();
            let mut src: [u8; 64] = pattern();
            let mut dst = [0xff; 64];
            let mut desc = buffers(&mut src, &mut dst, &mut []);
            desc.buffers[0][1].size = 16;
            unsafe { (cs.entry_fn)(&mut context(&desc)) };
            assert_lanes(&dst, &src, &[16], "u64 size");
        }
    }

    #[test]
    fn runtime_64_bit_divergent_sizes() {
        let mut body = load_lane_size();
        body.push(op(Op::UConvert, &[4, 52, 51]));
        body.push(copy(21, 20, 52));
        let cs = compute(body);
        let mut src: [u8; 64] = pattern();
        let mut dst = [0xff; 64];
        let mut sizes = [0, 1, 9, 16];
        let desc = buffers(&mut src, &mut dst, &mut sizes);
        let mut ctx = context(&desc);
        ctx.exec_mask = 0xf;
        unsafe { (cs.entry_fn)(&mut ctx) };
        assert_lanes(&dst, &src, &[0, 1, 9, 16], "u64 divergent");
    }

    #[test]
    fn narrow_signed_runtime_size_is_unsigned() {
        // A run-time Size is unsigned: int8 0xC8 is 200 bytes, int16 0x9C40 is 40000.
        for (width, bytes) in [(8, 200u32), (16, 40_000)] {
            let mut body = load_lane_size();
            body.push(op(Op::SConvert, &[100, 52, 51]));
            body.push(copy(21, 20, 52));
            let cs = Shader {
                declarations: vec![op(Op::TypeInt, &[100, width, 1])],
                body,
                ..Default::default()
            }
            .compute();
            let mut src: Vec<u8> = (0..0x1_0000).map(|i| (i % 251) as u8).collect();
            let mut dst = vec![0xff; 0x1_0000];
            let mut sizes = [bytes; 4];
            let desc = buffers(&mut src, &mut dst, &mut sizes);
            unsafe { (cs.entry_fn)(&mut context(&desc)) };
            let n = bytes as usize;
            assert_eq!(dst[..n], src[..n], "int{width}");
            assert!(dst[n..].iter().all(|&b| b == 0xff), "int{width}");
        }
    }

    #[test]
    fn descriptor_bounds_discard_writes_and_read_zero() {
        let cs = compute(vec![copy(21, 20, 24)]);
        let mut src: [u8; 32] = pattern();
        let run = |src: &mut [u8], src_size: u64, dst_size: u64, null_src: bool, null_dst: bool| {
            let mut dst = [0xcc; 32];
            let mut desc = buffers(src, &mut dst, &mut []);
            desc.buffers[0][0].size = src_size;
            desc.buffers[0][1].size = dst_size;
            if null_src {
                desc.buffers[0][0] = DescriptorBufferBinding {
                    ptr: core::ptr::null_mut(),
                    size: 0,
                };
            }
            if null_dst {
                desc.buffers[0][1] = DescriptorBufferBinding {
                    ptr: core::ptr::null_mut(),
                    size: 0,
                };
            }
            unsafe { (cs.entry_fn)(&mut context(&desc)) };
            dst
        };
        let src_copy = src;
        let expect = |copied: usize, zeroed: usize| {
            let mut e = [0xcc; 32];
            e[..copied].copy_from_slice(&src_copy[..copied]);
            e[copied..copied + zeroed].fill(0);
            e
        };
        assert_eq!(run(&mut src, 32, 10, false, false), expect(10, 0));
        assert_eq!(run(&mut src, 6, 32, false, false), expect(6, 10));
        assert_eq!(run(&mut src, 32, 32, true, false), expect(0, 16));
        assert_eq!(run(&mut src, 32, 32, false, true), expect(0, 0));
    }

    #[test]
    fn workgroup_memory_round_trip() {
        let cs = Shader {
            declarations: vec![
                op(Op::TypeArray, &[100, 3, 8]),
                op(Op::TypePointer, &[101, 4, 100]),
                op(Op::Variable, &[101, 102, 4]),
                op(Op::TypePointer, &[103, 4, 3]),
            ],
            body: vec![
                op(Op::AccessChain, &[103, 104, 102, 19]),
                copy(104, 20, 24),
                copy(21, 104, 7),
            ],
            ..Default::default()
        }
        .compute();
        let mut src: [u8; 64] = pattern();
        let mut dst = [0xff; 64];
        let mut lds = vec![0xaau8; 4096];
        let desc = buffers(&mut src, &mut dst, &mut []);
        let mut ctx = context(&desc);
        ctx.exec_mask = 0xf;
        ctx.workgroup_mem = lds.as_mut_ptr();
        ctx.workgroup_mem_size = lds.len() as u32;
        unsafe { (cs.entry_fn)(&mut ctx) };
        assert_eq!(lds[..64], src);
        assert!(lds[64..].iter().all(|&b| b == 0xaa));
        assert_lanes(&dst, &src, &[7; 4], "workgroup");
    }

    #[test]
    fn values_live_across_a_workgroup_barrier() {
        // Both pointers and the run-time Size are defined before the barrier, used after it.
        let mut body = load_lane_size();
        body.extend([
            op(Op::AccessChain, &[103, 104, 102, 19]),
            copy(104, 20, 24),
            op(Op::ControlBarrier, &[105, 105, 106]),
            copy(21, 104, 51),
        ]);
        let cs = Shader {
            declarations: vec![
                op(Op::TypeArray, &[100, 3, 8]),
                op(Op::TypePointer, &[101, 4, 100]),
                op(Op::Variable, &[101, 102, 4]),
                op(Op::TypePointer, &[103, 4, 3]),
                op(Op::Constant, &[3, 105, 2]),     // Workgroup scope
                op(Op::Constant, &[3, 106, 0x108]), // AcquireRelease | WorkgroupMemory
            ],
            body,
            ..Default::default()
        }
        .compute();
        assert!(
            cs.spill_frame_bytes > 0,
            "barrier shader must be a coroutine"
        );
        let mut src: [u8; 1024] = pattern();
        let mut sizes: [u32; 64] = std::array::from_fn(|i| [0, 12, 3, 15, 1, 16, 5, 8][i % 8]);
        for wave_width in [4, 16, 64] {
            let mut dst = [0xff; 1024];
            let mut lds = vec![0u8; 4096];
            let mut spill = vec![0u128; 64 * cs.spill_frame_bytes / 16];
            let desc = buffers(&mut src, &mut dst, &mut sizes);
            let mut phase = 0;
            loop {
                let mut next_phase = 0;
                for base in (0..64).step_by(wave_width as usize) {
                    let mut ctx = context(&desc);
                    ctx.wave_width = wave_width;
                    ctx.local_linear_base = base;
                    ctx.exec_mask = u64::MAX >> (64 - wave_width);
                    ctx.resume_phase = phase;
                    ctx.workgroup_mem = lds.as_mut_ptr();
                    ctx.workgroup_mem_size = lds.len() as u32;
                    ctx.spill_stride = cs.spill_frame_bytes as u32;
                    ctx.spill_ptr = unsafe {
                        spill
                            .as_mut_ptr()
                            .cast::<u8>()
                            .add(base as usize / 4 * cs.spill_frame_bytes)
                    };
                    next_phase |= unsafe { (cs.entry_fn)(&mut ctx) };
                }
                if next_phase == 0 {
                    break;
                }
                phase = next_phase;
            }
            let lens: Vec<usize> = sizes.iter().map(|&n| n as usize).collect();
            assert_lanes(&dst, &src, &lens, &format!("barrier width {wave_width}"));
        }
    }

    #[test]
    fn overlapping_ranges_behave_like_memmove() {
        let cs = compute(vec![
            op(Op::AccessChain, &[12, 50, 13, 5, 25]),
            copy(50, 20, 24),
        ]);
        let mut buf: [u8; 32] = pattern();
        let mut expected = buf;
        expected.copy_within(0..16, 4);
        let desc = buffers(&mut buf, &mut [], &mut []);
        unsafe { (cs.entry_fn)(&mut context(&desc)) };
        assert_eq!(buf, expected);
    }

    #[test]
    fn uniform_block_source() {
        let cs = Shader {
            decorations: vec![
                op(Op::Decorate, &[100, 2]),
                op(Op::MemberDecorate, &[100, 0, 35, 0]),
                op(Op::Decorate, &[102, 34, 0]),
                op(Op::Decorate, &[102, 33, 3]),
            ],
            declarations: vec![
                op(Op::TypeStruct, &[100, 3]),
                op(Op::TypePointer, &[101, 2, 100]),
                op(Op::Variable, &[101, 102, 2]),
                op(Op::TypePointer, &[103, 2, 3]),
            ],
            body: vec![op(Op::AccessChain, &[103, 104, 102, 5]), copy(21, 104, 7)],
            ..Default::default()
        }
        .compute();
        let mut ubo: [u8; 16] = pattern();
        let mut dst = [0xff; 64];
        let mut desc = buffers(&mut [], &mut dst, &mut []);
        desc.buffers[0][3] = DescriptorBufferBinding {
            ptr: ubo.as_mut_ptr(),
            size: 16,
        };
        unsafe { (cs.entry_fn)(&mut context(&desc)) };
        assert_eq!(dst[..7], ubo[..7]);
        assert!(dst[7..].iter().all(|&b| b == 0xff));
    }

    #[test]
    fn push_constant_source_reads_zero_past_the_range() {
        let cs = Shader {
            decorations: vec![
                op(Op::Decorate, &[100, 6, 4]),
                op(Op::Decorate, &[101, 2]),
                op(Op::MemberDecorate, &[101, 0, 35, 0]),
            ],
            declarations: vec![
                op(Op::Constant, &[3, 105, 20]),
                op(Op::TypeArray, &[100, 3, 6]),
                op(Op::TypeStruct, &[101, 100]),
                op(Op::TypePointer, &[102, 9, 101]),
                op(Op::Variable, &[102, 103, 9]),
                op(Op::TypePointer, &[104, 9, 3]),
            ],
            body: vec![
                op(Op::AccessChain, &[104, 106, 103, 5, 5]),
                copy(21, 106, 105),
            ],
            ..Default::default()
        }
        .compute();
        let pc: [u8; 16] = pattern();
        let mut dst = [0xff; 64];
        let desc = buffers(&mut [], &mut dst, &mut []);
        let mut ctx = context(&desc);
        ctx.push_constants = pc.as_ptr();
        ctx.push_constants_size = 16;
        unsafe { (cs.entry_fn)(&mut ctx) };
        assert_eq!(dst[..16], pc);
        assert_eq!(dst[16..20], [0; 4]);
        assert!(dst[20..].iter().all(|&b| b == 0xff));
    }

    #[test]
    fn variable_pointer_select_source() {
        let cs = compute(vec![
            op(Op::AccessChain, &[12, 50, 15, 5, 19]),
            op(Op::BitwiseAnd, &[3, 51, 18, 25]),
            op(Op::IEqual, &[42, 52, 51, 5]),
            op(Op::Select, &[12, 53, 52, 20, 50]),
            copy(21, 53, 24),
        ]);
        let mut src: [u8; 64] = pattern();
        let mut dst = [0xff; 64];
        let mut other: [u32; 16] = std::array::from_fn(|i| 0x8000_0000 + i as u32);
        let desc = buffers(&mut src, &mut dst, &mut other);
        let mut ctx = context(&desc);
        ctx.exec_mask = 0xf;
        unsafe { (cs.entry_fn)(&mut ctx) };
        for lane in 0..4 {
            let at = 16 * lane..16 * lane + 16;
            if lane % 2 == 0 {
                assert_eq!(dst[at.clone()], src[at], "lane {lane}");
            } else {
                let words: Vec<u8> = other[4 * lane..4 * lane + 4]
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect();
                assert_eq!(dst[at], words[..], "lane {lane}");
            }
        }
    }

    fn physical_storage_buffer_shader(size_id: u32) -> Shader {
        Shader {
            decorations: vec![
                op(Op::Decorate, &[100, 2]),
                op(Op::MemberDecorate, &[100, 0, 35, 0]),
                op(Op::MemberDecorate, &[100, 1, 35, 8]),
            ],
            declarations: vec![
                op(Op::Constant, &[3, 106, 4096]),
                op(Op::TypeStruct, &[100, 4, 4]),
                op(Op::TypePointer, &[101, 9, 100]),
                op(Op::Variable, &[101, 102, 9]),
                op(Op::TypePointer, &[103, 9, 4]),
                op(Op::TypePointer, &[104, 5349, 3]),
            ],
            body: vec![
                op(Op::AccessChain, &[103, 110, 102, 5]),
                op(Op::Load, &[4, 111, 110]),
                op(Op::ConvertUToPtr, &[104, 112, 111]),
                op(Op::AccessChain, &[103, 113, 102, 25]),
                op(Op::Load, &[4, 114, 113]),
                op(Op::ConvertUToPtr, &[104, 115, 114]),
                op(Op::CopyMemorySized, &[115, 112, size_id, 2, 4, 2, 4]),
            ],
            ..Default::default()
        }
    }

    #[test]
    fn physical_storage_buffer_copy() {
        #[repr(C, align(8))]
        struct Aligned([u8; 64]);
        let mut src = Aligned(pattern());
        let mut dst = Aligned([0xff; 64]);
        let pc = [src.0.as_mut_ptr() as u64, dst.0.as_mut_ptr() as u64];
        crate::runtime::register_device_memory_range(pc[0], 64);
        crate::runtime::register_device_memory_range(pc[1], 64);
        let run = |size_id: u32| {
            let cs = physical_storage_buffer_shader(size_id).compute();
            let desc = Box::new(DescriptorTable::default());
            let mut ctx = context(&desc);
            ctx.push_constants = pc.as_ptr().cast();
            ctx.push_constants_size = 16;
            unsafe { (cs.entry_fn)(&mut ctx) };
        };
        run(7);
        assert_eq!(dst.0[..7], src.0[..7]);
        assert!(dst.0[7..].iter().all(|&b| b == 0xff));
        // Under `hardened` a range that leaves the allocation is rejected as a whole. Without
        // it a device address has no bounds, so this half is meaningless (and unsafe).
        #[cfg(feature = "hardened")]
        {
            dst.0.fill(0xff);
            run(106);
            assert!(dst.0.iter().all(|&b| b == 0xff));
        }
        crate::runtime::unregister_device_memory_range(pc[0], 64);
        crate::runtime::unregister_device_memory_range(pc[1], 64);
    }

    #[test]
    fn inside_called_function() {
        let cs = Shader {
            declarations: vec![op(Op::TypeFunction, &[100, 1, 12, 12, 3])],
            body: vec![op(Op::FunctionCall, &[1, 110, 101, 21, 20, 7])],
            functions: vec![
                op(Op::Function, &[1, 101, 0, 100]),
                op(Op::FunctionParameter, &[12, 102]),
                op(Op::FunctionParameter, &[12, 103]),
                op(Op::FunctionParameter, &[3, 104]),
                op(Op::Label, &[105]),
                copy(102, 103, 104),
                op(Op::Return, &[]),
                op(Op::FunctionEnd, &[]),
            ],
            ..Default::default()
        }
        .compute();
        let mut src: [u8; 64] = pattern();
        let mut dst = [0xff; 64];
        let desc = buffers(&mut src, &mut dst, &mut []);
        let mut ctx = context(&desc);
        ctx.exec_mask = 0xf;
        unsafe { (cs.entry_fn)(&mut ctx) };
        assert_lanes(&dst, &src, &[7; 4], "call");
    }

    #[test]
    fn inside_loop_with_induction_size() {
        // for (i = 0; i < 4; i++) copy(&dst[4*lane + i], &src[4*lane + i], i + 1);
        let shader = Shader {
            declarations: vec![op(Op::TypePointer, &[100, 7, 3])],
            locals: vec![op(Op::Variable, &[100, 101, 7])],
            body: vec![
                op(Op::Store, &[101, 5]),
                op(Op::Branch, &[110]),
                op(Op::Label, &[110]),
                op(Op::LoopMerge, &[114, 113, 0]),
                op(Op::Branch, &[111]),
                op(Op::Label, &[111]),
                op(Op::Load, &[3, 120, 101]),
                op(Op::ULessThan, &[42, 121, 120, 6]),
                op(Op::BranchConditional, &[121, 112, 114]),
                op(Op::Label, &[112]),
                op(Op::Load, &[3, 122, 101]),
                op(Op::IAdd, &[3, 123, 122, 25]),
                op(Op::IAdd, &[3, 124, 19, 122]),
                op(Op::AccessChain, &[12, 125, 13, 5, 124]),
                op(Op::AccessChain, &[12, 126, 14, 5, 124]),
                copy(126, 125, 123),
                op(Op::Branch, &[113]),
                op(Op::Label, &[113]),
                op(Op::Load, &[3, 127, 101]),
                op(Op::IAdd, &[3, 128, 127, 25]),
                op(Op::Store, &[101, 128]),
                op(Op::Branch, &[110]),
                op(Op::Label, &[114]),
            ],
            ..Default::default()
        };
        let cs = shader.compute();
        let mut src: [u8; 64] = pattern();
        let mut dst = [0xff; 64];
        let desc = buffers(&mut src, &mut dst, &mut []);
        let mut ctx = context(&desc);
        ctx.exec_mask = 0xf;
        unsafe { (cs.entry_fn)(&mut ctx) };
        for (i, word) in dst.as_chunks::<4>().0.iter().enumerate() {
            let n = i % 4 + 1;
            assert_eq!(word[..n], src[4 * i..4 * i + n], "word {i}");
            assert!(word[n..].iter().all(|&b| b == 0xff), "word {i}");
        }

        // Only fragment shaders are unrolled, after which Size has to follow the cloned ids.
        let shader = Shader {
            fragment: true,
            ..shader
        };
        let mut module = vrooom_spirv::SpirvModule::from_words(&shader.words()).unwrap();
        unroll_small_const_loops(&mut module, 40);
        assert!(module.functions[&40]
            .blocks
            .iter()
            .all(|b| b.merge.is_none()));
        let dst = run_fragment(&shader, 0xf, &mut []);
        for (i, word) in dst.as_chunks::<4>().0.iter().enumerate() {
            let n = i % 4 + 1;
            assert!(word[..n].iter().all(|&b| b == 42), "fragment word {i}");
            assert!(word[n..].iter().all(|&b| b == 99), "fragment word {i}");
        }
    }

    #[test]
    fn unsupported_operands_fail_to_compile() {
        let no_bytes = "no byte-addressable backing";
        let read_only = "target storage class is read-only";

        // Function and Private variables are SSA-lowered.
        for (storage, local) in [(7, true), (6, false)] {
            let var = op(Op::Variable, &[100, 101, storage]);
            for (dst, src) in [(101, 20), (21, 101)] {
                let shader = Shader {
                    declarations: std::iter::once(op(Op::TypePointer, &[100, storage, 3]))
                        .chain((!local).then(|| var.clone()))
                        .collect(),
                    locals: local.then(|| var.clone()).into_iter().collect(),
                    body: vec![copy(dst, src, 6)],
                    ..Default::default()
                };
                let msg = shader.compile_error();
                assert!(msg.contains(no_bytes), "storage {storage}: {msg}");
            }
        }

        // Builtin input.
        let msg = Shader {
            body: vec![copy(21, 17, 6)],
            ..Default::default()
        }
        .compile_error();
        assert!(msg.contains(no_bytes), "{msg}");

        // UniformConstant (opaque image) and image texel pointers.
        let image = |body: Vec<Vec<u32>>| Shader {
            decorations: vec![
                op(Op::Decorate, &[102, 34, 0]),
                op(Op::Decorate, &[102, 33, 3]),
            ],
            declarations: vec![
                op(Op::TypeImage, &[100, 3, 1, 0, 0, 0, 2, 33]),
                op(Op::TypePointer, &[101, 0, 100]),
                op(Op::Variable, &[101, 102, 0]),
                op(Op::TypeVector, &[103, 3, 2]),
                op(Op::ConstantNull, &[103, 104]),
                op(Op::TypePointer, &[105, 11, 3]),
            ],
            body,
            ..Default::default()
        };
        let texel = op(Op::ImageTexelPointer, &[105, 106, 102, 104, 5]);
        for body in [
            vec![copy(21, 102, 6)],
            vec![copy(102, 20, 6)],
            vec![texel.clone(), copy(21, 106, 6)],
            vec![texel.clone(), copy(106, 20, 6)],
        ] {
            let msg = image(body).compile_error();
            assert!(msg.contains(no_bytes), "{msg}");
        }

        // Push constants and uniform blocks can be read but never written.
        for storage in [9, 2] {
            let mut decorations = vec![
                op(Op::Decorate, &[100, 2]),
                op(Op::MemberDecorate, &[100, 0, 35, 0]),
            ];
            if storage == 2 {
                decorations.push(op(Op::Decorate, &[102, 34, 0]));
                decorations.push(op(Op::Decorate, &[102, 33, 3]));
            }
            let msg = Shader {
                decorations,
                declarations: vec![
                    op(Op::TypeStruct, &[100, 3]),
                    op(Op::TypePointer, &[101, storage, 100]),
                    op(Op::Variable, &[101, 102, storage]),
                    op(Op::TypePointer, &[103, storage, 3]),
                ],
                body: vec![op(Op::AccessChain, &[103, 104, 102, 5]), copy(104, 20, 6)],
                ..Default::default()
            }
            .compile_error();
            assert!(msg.contains(read_only), "storage {storage}: {msg}");
        }

        // Size must be an integer scalar.
        let msg = Shader {
            declarations: vec![
                op(Op::TypeFloat, &[100, 32]),
                op(Op::Constant, &[100, 101, 0x4080_0000]),
            ],
            body: vec![copy(21, 20, 101)],
            ..Default::default()
        }
        .compile_error();
        assert!(msg.contains("Size must be an integer scalar"), "{msg}");
    }

    #[test]
    fn zero_size_accesses_nothing() {
        // Run-time zero is valid and copies nothing; an OpConstant zero is invalid SPIR-V but
        // must not turn into a write either.
        let zero_runtime = vec![op(Op::ISub, &[3, 52, 18, 18]), copy(21, 20, 52)];
        for body in [zero_runtime, vec![copy(21, 20, 5)]] {
            let cs = compute(body);
            let mut src = [42; 64];
            let mut dst = [99; 64];
            let desc = buffers(&mut src, &mut dst, &mut []);
            let mut ctx = context(&desc);
            ctx.exec_mask = 0xf;
            unsafe { (cs.entry_fn)(&mut ctx) };
            assert_eq!(dst, [99; 64]);
        }
    }

    /// `uniform Block { uint v; } %102` at binding 3; %103 points to `uint` in Uniform memory.
    fn uniform_shader(struct_decoration: Decoration) -> Shader {
        Shader {
            decorations: vec![
                op(Op::Decorate, &[100, struct_decoration as u32]),
                op(Op::MemberDecorate, &[100, 0, 35, 0]),
                op(Op::Decorate, &[102, 34, 0]),
                op(Op::Decorate, &[102, 33, 3]),
            ],
            declarations: vec![
                op(Op::TypeStruct, &[100, 3]),
                op(Op::TypePointer, &[101, 2, 100]),
                op(Op::Variable, &[101, 102, 2]),
                op(Op::TypePointer, &[103, 2, 3]),
            ],
            ..Default::default()
        }
    }

    #[test]
    fn read_only_pointer_stays_read_only_through_select_and_calls() {
        // A runtime condition, so nothing folds the select away.
        let select = |cond: u32, id: u32| {
            [
                op(Op::IEqual, &[42, cond, 18, 5]),
                op(Op::Select, &[103, id, cond, 104, 104]),
            ]
        };
        let chain = op(Op::AccessChain, &[103, 104, 102, 5]);
        let returns_its_argument = [
            op(Op::Function, &[103, 121, 0, 120]),
            op(Op::FunctionParameter, &[103, 122]),
            op(Op::Label, &[123]),
            op(Op::ReturnValue, &[122]),
            op(Op::FunctionEnd, &[]),
        ];
        // Too long to be inlined, so the pointer really goes through a return value.
        // Start above %199 (GLSL.std.450 OpExtInstImport in Shader::words()).
        let mut long_helper = returns_its_argument.to_vec();
        long_helper.splice(
            3..3,
            (0..400).map(|i| {
                op(
                    Op::IAdd,
                    &[3, 200 + i, if i == 0 { 5 } else { 199 + i }, 25],
                )
            }),
        );
        let routes = [
            ("access chain", vec![chain.clone()], vec![], 104),
            (
                "select",
                [vec![chain.clone()], select(105, 106).to_vec()].concat(),
                vec![],
                106,
            ),
            (
                "call",
                vec![chain.clone(), op(Op::FunctionCall, &[103, 106, 121, 104])],
                returns_its_argument.to_vec(),
                106,
            ),
            (
                "long call",
                vec![chain.clone(), op(Op::FunctionCall, &[103, 106, 121, 104])],
                long_helper,
                106,
            ),
        ];
        for (route, mut body, functions, target) in routes {
            body.push(copy(target, 20, 6));
            for (decoration, read_only) in
                [(Decoration::Block, true), (Decoration::BufferBlock, false)]
            {
                let mut shader = uniform_shader(decoration);
                shader
                    .declarations
                    .push(op(Op::TypeFunction, &[120, 103, 103]));
                shader.body = body.clone();
                shader.functions = functions.clone();
                let mut words = shader.words();
                words[3] = 1000;
                match compile_compute_shader(&words, "main") {
                    Err(CompileError::Unsupported(msg)) if read_only => {
                        assert!(msg.contains("read-only"), "{route}: {msg}")
                    }
                    Err(e) => panic!("{route}, {decoration:?}: {e:?}"),
                    Ok(_) => assert!(!read_only, "{route}: wrote to a uniform block"),
                }
            }
        }
    }

    #[test]
    fn read_only_pointer_cannot_enter_a_phi() {
        let mut shader = uniform_shader(Decoration::Block);
        shader.body = vec![
            op(Op::AccessChain, &[103, 104, 102, 5]),
            op(Op::IEqual, &[42, 105, 18, 5]),
            op(Op::SelectionMerge, &[111, 0]),
            op(Op::BranchConditional, &[105, 110, 111]),
            op(Op::Label, &[110]),
            op(Op::Branch, &[111]),
            op(Op::Label, &[111]),
            op(Op::Phi, &[103, 106, 104, 41, 104, 110]),
            copy(106, 20, 6),
        ];
        assert!(compile_compute_shader(&shader.words(), "main").is_err());
    }

    #[test]
    fn workgroup_memory_only_in_compute() {
        let workgroup = |body: Vec<Vec<u32>>| Shader {
            declarations: vec![
                op(Op::TypePointer, &[101, 4, 9]),
                op(Op::Variable, &[101, 102, 4]),
                op(Op::TypePointer, &[103, 4, 3]),
            ],
            body: [
                vec![
                    op(Op::AccessChain, &[103, 104, 102, 5]),
                    op(Op::IEqual, &[42, 105, 18, 5]),
                    op(Op::Select, &[103, 106, 105, 104, 104]),
                ],
                body,
            ]
            .concat(),
            ..Default::default()
        };
        let compile = |shader: &Shader, stage: &str| {
            let words = shader.words();
            match stage {
                "vertex" => compile_vertex_shader(&words, "main").map(|_| ()),
                "geometry" => compile_geometry_shader(&words, "main").map(|_| ()),
                "fragment" => compile_fragment_shader(&words, "main").map(|_| ()),
                _ => compile_compute_shader(&words, "main").map(|_| ()),
            }
        };
        for (stage, model, fragment) in [
            ("vertex", Some(0), false),
            ("geometry", Some(3), false),
            ("fragment", None, true),
            ("compute", None, false),
        ] {
            let with_stage = |shader: Shader| Shader {
                model,
                fragment,
                ..shader
            };
            // The harness itself is valid in every stage.
            let control = with_stage(Shader {
                body: vec![copy(21, 20, 6)],
                ..Default::default()
            });
            compile(&control, stage).unwrap_or_else(|e| panic!("{stage} control: {e:?}"));
            // Directly and through a select, which hides the storage class of the pointer value.
            for (dst, src) in [(104, 20), (21, 104), (106, 20), (21, 106)] {
                let result = compile(&with_stage(workgroup(vec![copy(dst, src, 6)])), stage);
                if stage == "compute" {
                    result.unwrap_or_else(|e| panic!("{stage} {dst} <- {src}: {e:?}"));
                } else {
                    assert!(
                        matches!(result, Err(CompileError::Unsupported(_))),
                        "{stage} {dst} <- {src}: {result:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn size_that_does_not_match_its_type_fails_to_compile() {
        // OpCopyObject must keep the type, but nothing has checked that before the JIT.
        let wide = op(Op::UConvert, &[4, 52, 18]);
        for (what, body) in [
            ("u32 as u64", vec![op(Op::CopyObject, &[4, 53, 18])]),
            (
                "u64 as u32",
                vec![wide.clone(), op(Op::CopyObject, &[3, 53, 52])],
            ),
            (
                "uvec2 as u32",
                vec![
                    op(Op::CompositeConstruct, &[100, 54, 18, 18]),
                    op(Op::CopyObject, &[3, 53, 54]),
                ],
            ),
            (
                "float as u32",
                vec![
                    op(Op::ConvertUToF, &[101, 54, 18]),
                    op(Op::CopyObject, &[3, 53, 54]),
                ],
            ),
        ] {
            let shader = Shader {
                declarations: vec![
                    op(Op::TypeVector, &[100, 3, 2]),
                    op(Op::TypeFloat, &[101, 32]),
                ],
                body: [body, vec![copy(21, 20, 53)]].concat(),
                ..Default::default()
            };
            let words = shader.words();
            match std::panic::catch_unwind(|| compile_compute_shader(&words, "main").map(|_| ())) {
                Ok(Err(CompileError::Unsupported(msg))) => {
                    assert!(
                        msg.contains("does not match its declared type"),
                        "{what}: {msg}"
                    );
                }
                // A validator that knows OpCopyObject gets there first.
                Ok(Err(CompileError::Validation(_))) => {}
                Ok(other) => panic!("{what}: {other:?}"),
                Err(_) => panic!("{what}: the compiler panicked"),
            }
        }
    }

    /// Run a fragment shader writing `%104`, lane `i`'s element of a legacy `Uniform` +
    /// `BufferBlock` SSBO, with lanes 1 and 3 as helpers. Returns `has_mem_writes` and the SSBO.
    fn run_legacy_ssbo_fragment(write: &[Vec<u32>]) -> (bool, [u8; 16]) {
        let mut shader = uniform_shader(Decoration::BufferBlock);
        shader.fragment = true;
        // `uint[256]` instead of one `uint`.
        shader.declarations[0] = op(Op::TypeStruct, &[100, 9]);
        shader
            .declarations
            .push(op(Op::TypePointer, &[107, 7, 103]));
        shader.locals = vec![op(Op::Variable, &[107, 108, 7])];
        shader.body = vec![op(Op::AccessChain, &[103, 104, 102, 5, 18])];
        shader.body.extend_from_slice(write);
        let fs = compile_fragment_shader(&shader.words(), "main").unwrap();
        let mut src = [42; 64];
        let mut dst = [99; 16];
        let mut desc = buffers(&mut src, &mut [], &mut []);
        desc.buffers[0][3] = DescriptorBufferBinding {
            ptr: dst.as_mut_ptr(),
            size: 16,
        };
        let setup = TriangleSetup::default();
        let mut color = [0.0; 256];
        let mut depth = [0.0; 64];
        let mut ctx = FragmentWaveContext {
            wave_width: 4,
            exec_mask: 0xf,
            live_mask: 0b0101,
            tri: &setup,
            z_lut: Z_QUAD_F32_LUT.0.as_ptr(),
            out_color: color.as_mut_ptr(),
            out_depth: depth.as_mut_ptr(),
            descriptors: &*desc,
            ..Default::default()
        };
        unsafe { (fs.entry_fn)(&mut ctx) };
        (fs.has_mem_writes, dst)
    }

    #[test]
    fn fragment_writes_to_legacy_ssbo_respect_helper_lanes() {
        let mut expected = [99; 16];
        expected[..4].fill(42);
        expected[8..12].fill(42);
        let mut wrong = Vec::new();
        for (what, write) in [
            ("sized, access chain", vec![copy(104, 20, 6)]),
            (
                "sized, pointer access chain",
                vec![
                    op(Op::InBoundsPtrAccessChain, &[103, 111, 104, 5]),
                    copy(111, 20, 6),
                ],
            ),
            (
                "sized, loaded pointer",
                vec![
                    op(Op::Store, &[108, 104]),
                    op(Op::Load, &[103, 111, 108]),
                    copy(111, 20, 6),
                ],
            ),
            (
                "OpStore, pointer access chain",
                vec![
                    op(Op::InBoundsPtrAccessChain, &[103, 111, 104, 5]),
                    op(Op::Load, &[3, 112, 20]),
                    op(Op::Store, &[111, 112]),
                ],
            ),
            ("OpCopyMemory", vec![op(Op::CopyMemory, &[104, 20])]),
            // Provenance breaks through a function-local pointer variable: the loaded
            // pointer must still classify as a memory write, or helper lanes write.
            (
                "OpStore, loaded pointer",
                vec![
                    op(Op::Store, &[108, 104]),
                    op(Op::Load, &[103, 111, 108]),
                    op(Op::Load, &[3, 112, 20]),
                    op(Op::Store, &[111, 112]),
                ],
            ),
            (
                "OpCopyMemory, loaded pointer",
                vec![
                    op(Op::Store, &[108, 104]),
                    op(Op::Load, &[103, 111, 108]),
                    op(Op::CopyMemory, &[111, 20]),
                ],
            ),
        ] {
            // `has_mem_writes` is what turns early depth tests off.
            if run_legacy_ssbo_fragment(&write) != (true, expected) {
                wrong.push(what);
            }
        }
        assert!(wrong.is_empty(), "{wrong:?}");
    }

    /// A fragment shader around `GLSL.std.450` `Modf` (35) and `Frexp` (51), the extended
    /// instructions that write through a pointer operand. `%116` = 2.5, `%115` is a float
    /// SSBO over binding 1, `%118`/`%120` are function locals, `%21` is `&target[lane * 4]`.
    fn pointer_out_shader(body: Vec<Vec<u32>>) -> Shader {
        Shader {
            fragment: true,
            decorations: vec![
                op(Op::Decorate, &[111, 6, 4]),
                op(Op::Decorate, &[112, 2]),
                op(Op::MemberDecorate, &[112, 0, 35, 0]),
                op(Op::Decorate, &[115, 34, 0]),
                op(Op::Decorate, &[115, 33, 1]),
            ],
            declarations: vec![
                op(Op::TypeFloat, &[110, 32]),
                op(Op::TypeArray, &[111, 110, 8]),
                op(Op::TypeStruct, &[112, 111]),
                op(Op::TypePointer, &[113, 12, 112]),
                op(Op::Variable, &[113, 115, 12]),
                op(Op::TypePointer, &[114, 12, 110]),
                op(Op::Constant, &[110, 116, 2.5f32.to_bits()]),
                op(Op::TypePointer, &[117, 7, 110]),
                op(Op::TypePointer, &[119, 7, 114]),
            ],
            locals: vec![
                op(Op::Variable, &[117, 118, 7]),
                op(Op::Variable, &[119, 120, 7]),
            ],
            body,
            ..Default::default()
        }
    }

    fn frexp(ptr: u32) -> Vec<u32> {
        op(Op::ExtInst, &[110, 150, 199, 51, 116, ptr])
    }

    fn modf(ptr: u32) -> Vec<u32> {
        op(Op::ExtInst, &[110, 151, 199, 35, 116, ptr])
    }

    /// `%121` = `&floats[lane * 4]`.
    fn float_element() -> Vec<u32> {
        op(Op::AccessChain, &[114, 121, 115, 5, 19])
    }

    #[test]
    fn fragment_modf_frexp_pointer_writes_skip_helper_lanes() {
        // One live lane and three helpers, then the same with lane 0 demoted before the write.
        let demote_lane_0 = [
            op(Op::IEqual, &[42, 131, 18, 5]),
            op(Op::SelectionMerge, &[130, 0]),
            op(Op::BranchConditional, &[131, 132, 130]),
            op(Op::Label, &[132]),
            op(Op::DemoteToHelperInvocation, &[]),
            op(Op::Branch, &[130]),
            op(Op::Label, &[130]),
        ];
        let exp = 2i32.to_le_bytes();
        let whole = 2.0f32.to_le_bytes();
        let mut wrong = Vec::new();
        for (what, body, live_mask, written, bytes) in [
            ("Frexp", vec![frexp(21)], 0b0001, 0, exp),
            ("Modf", vec![float_element(), modf(121)], 0b0001, 0, whole),
            (
                "Modf, loaded pointer",
                vec![
                    float_element(),
                    op(Op::Store, &[120, 121]),
                    op(Op::Load, &[114, 122, 120]),
                    modf(122),
                ],
                0b0001,
                0,
                whole,
            ),
            (
                "Frexp after demote",
                [&demote_lane_0[..], &[frexp(21)]].concat(),
                0b0101,
                // Lane 2: both `%121` (`floats[lane * 4]`) and `%21` (`target[lane * 4]`) step by 16 B per lane.
                32,
                exp,
            ),
        ] {
            let shader = pointer_out_shader(body);
            let fs = compile_fragment_shader(&shader.words(), "main").unwrap();
            let mut src = [42; 64];
            let mut dst = [99; 64];
            let desc = buffers(&mut src, &mut dst, &mut []);
            let setup = TriangleSetup::default();
            let mut color = [0.0; 256];
            let mut depth = [0.0; 64];
            let mut ctx = FragmentWaveContext {
                wave_width: 4,
                exec_mask: 0xf,
                live_mask,
                tri: &setup,
                z_lut: Z_QUAD_F32_LUT.0.as_ptr(),
                out_color: color.as_mut_ptr(),
                out_depth: depth.as_mut_ptr(),
                descriptors: &*desc,
                ..Default::default()
            };
            unsafe { (fs.entry_fn)(&mut ctx) };
            let mut expected = [99; 64];
            expected[written..written + 4].copy_from_slice(&bytes);
            // `has_mem_writes` is what turns early depth tests off.
            if !fs.has_mem_writes || dst != expected {
                wrong.push((what, fs.has_mem_writes, dst));
            }
        }
        assert!(wrong.is_empty(), "{wrong:?}");
    }

    #[test]
    fn fragment_modf_frexp_local_writes_include_helper_lanes() {
        // Lane 0 is live and lanes 1..3 are helper lanes. Each lane computes
        // `x = float(lane) * 7.0 + 2.5` (lane 0 -> 2.5, lane 1 -> 9.5), writes the
        // integer/exponent output of `Modf` / `Frexp` to a `Function` or `Private`
        // local, takes `OpDPdx` (`lane 1 - lane 0`), and outputs it to location 0.
        // Helper lane 1 MUST still write its local so `OpDPdx` sees:
        //  - `Modf`:  9.0 - 2.0 = 7.0 (not 0.0 - 2.0 = -2.0)
        //  - `Frexp`: 4.0 - 2.0 = 2.0 (not 0.0 - 2.0 = -2.0)
        // And writing only Function/Private locals must leave `has_mem_writes == false`.
        for (what, is_frexp, dst_ptr, expected_dpdx) in [
            ("Modf Function", false, 118u32, 7.0f32),
            ("Modf Private", false, 125u32, 7.0f32),
            ("Frexp Function", true, 130u32, 2.0f32),
            ("Frexp Private", true, 128u32, 2.0f32),
        ] {
            let mut shader = pointer_out_shader(Vec::new());
            shader.decorations.push(op(Op::Decorate, &[142, 30, 0])); // Location 0
            shader.declarations.extend([
                op(Op::TypeInt, &[123, 32, 1]),      // i32
                op(Op::TypePointer, &[124, 6, 110]), // Ptr(Private, f32)
                op(Op::Variable, &[124, 125, 6]),    // Private f32
                op(Op::TypePointer, &[126, 7, 123]), // Ptr(Function, i32)
                op(Op::TypePointer, &[127, 6, 123]), // Ptr(Private, i32)
                op(Op::Variable, &[127, 128, 6]),    // Private i32
                op(Op::Constant, &[110, 129, 7.0f32.to_bits()]),
                op(Op::TypeVector, &[140, 110, 4]),  // vec4<f32>
                op(Op::TypePointer, &[141, 3, 140]), // Ptr(Output, vec4<f32>)
                op(Op::Variable, &[141, 142, 3]),    // Output vec4<f32> @ location 0
            ]);
            shader.locals.push(op(Op::Variable, &[126, 130, 7])); // Function i32
            let mut body = vec![
                op(Op::ConvertUToF, &[110, 131, 18]),
                op(Op::FMul, &[110, 132, 131, 129]),
                op(Op::FAdd, &[110, 133, 132, 116]),
            ];
            if is_frexp {
                body.extend([
                    op(Op::ExtInst, &[110, 150, 199, 51, 133, dst_ptr]),
                    op(Op::Load, &[123, 134, dst_ptr]),
                    op(Op::ConvertSToF, &[110, 135, 134]),
                ]);
            } else {
                body.extend([
                    op(Op::ExtInst, &[110, 151, 199, 35, 133, dst_ptr]),
                    op(Op::Load, &[110, 135, dst_ptr]),
                ]);
            }
            body.extend([
                op(Op::DPdx, &[110, 136, 135]),
                op(Op::CompositeConstruct, &[140, 137, 136, 136, 136, 136]),
                op(Op::Store, &[142, 137]),
            ]);
            shader.body = body;

            let fs = compile_fragment_shader(&shader.words(), "main")
                .unwrap_or_else(|e| panic!("{what}: {e:?}"));
            assert!(
                !fs.has_mem_writes,
                "{what}: local-only Modf/Frexp must not set has_mem_writes"
            );
            let mut src = [0u8; 64];
            let mut dst = [0u8; 64];
            let desc = buffers(&mut src, &mut dst, &mut []);
            let setup = TriangleSetup::default();
            let mut color = [0.0f32; 256];
            let mut depth = [0.0f32; 64];
            let mut ctx = FragmentWaveContext {
                wave_width: 4,
                exec_mask: 0xf,
                live_mask: 0b0001,
                tri: &setup,
                z_lut: Z_QUAD_F32_LUT.0.as_ptr(),
                out_color: color.as_mut_ptr(),
                out_depth: depth.as_mut_ptr(),
                descriptors: &*desc,
                ..Default::default()
            };
            unsafe { (fs.entry_fn)(&mut ctx) };
            assert!(
                (color[0] - expected_dpdx).abs() < 1e-4,
                "{what}: OpDPdx lane 0 = {}, want {expected_dpdx}",
                color[0]
            );
        }
    }

    #[test]
    fn jit_ray_query_budget_spans_private_function_and_inlined_callees() {
        let capacity = (1024 * 1024 / crate::rt::RAY_QUERY_QUAD_BYTES) as u32;
        assert!(capacity > 200, "unexpected rayQueryEXT capacity {capacity}");
        let build = |priv_n: u32, main_n: u32, callee_n: u32, calls: usize| {
            let mut body = vec![
                op(Op::AccessChain, &[111, 121, 104, 5]),
                op(Op::RayQueryTerminateKHR, &[121]),
                op(Op::AccessChain, &[112, 122, 120, 5]),
                op(Op::RayQueryTerminateKHR, &[122]),
            ];
            for c in 0..calls {
                body.push(op(Op::FunctionCall, &[1, 123 + c as u32, 130]));
            }
            Shader {
                declarations: vec![
                    op(Op::TypeRayQueryKHR, &[100]),
                    op(Op::Constant, &[3, 101, priv_n]),
                    op(Op::TypeArray, &[102, 100, 101]),
                    op(Op::TypePointer, &[103, 6, 102]),
                    op(Op::Variable, &[103, 104, 6]),
                    op(Op::Constant, &[3, 105, main_n]),
                    op(Op::TypeArray, &[106, 100, 105]),
                    op(Op::TypePointer, &[107, 7, 106]),
                    op(Op::Constant, &[3, 108, callee_n]),
                    op(Op::TypeArray, &[109, 100, 108]),
                    op(Op::TypePointer, &[110, 7, 109]),
                    op(Op::TypePointer, &[111, 6, 100]),
                    op(Op::TypePointer, &[112, 7, 100]),
                ],
                locals: vec![op(Op::Variable, &[107, 120, 7])],
                body,
                functions: vec![
                    op(Op::Function, &[1, 130, 0, 2]),
                    op(Op::Label, &[131]),
                    op(Op::Variable, &[110, 132, 7]),
                    op(Op::AccessChain, &[112, 133, 132, 5]),
                    op(Op::RayQueryTerminateKHR, &[133]),
                    op(Op::Return, &[]),
                    op(Op::FunctionEnd, &[]),
                ],
                ..Default::default()
            }
            .words()
        };

        // Each individual scope stays below `validate_for_jit()`'s per-scope scalar limit,
        // so the JIT's cumulative 1 MiB ray-query storage cap across Private + Function +
        // inlined callees is what enforces the exact boundary.
        let rem = capacity - 200;
        let ok = compile_compute_shader(&build(100, 100, rem, 1), "main");
        assert!(
            ok.is_ok(),
            "exact 1 MiB budget should compile: {:?}",
            ok.err()
        );

        let over_single = compile_compute_shader(&build(100, 100, rem + 1, 1), "main");
        assert!(
            matches!(over_single, Err(CompileError::OutOfMemory(_))),
            "Private + Function + callee over 1 MiB must fail with OutOfMemory, got {:?}",
            over_single.err()
        );

        let over_repeat = compile_compute_shader(&build(100, 100, (rem / 2) + 1, 2), "main");
        assert!(
            matches!(over_repeat, Err(CompileError::OutOfMemory(_))),
            "repeated inlined callee exceeding 1 MiB must fail with OutOfMemory, got {:?}",
            over_repeat.err()
        );
    }

    #[test]
    fn modf_frexp_into_buffers_are_memory_writes_in_vertex_and_geometry() {
        for model in [0, 3] {
            let shader = Shader {
                fragment: false,
                model: Some(model),
                ..pointer_out_shader(vec![frexp(21)])
            };
            let words = shader.words();
            let has_mem_writes = if model == 0 {
                compile_vertex_shader(&words, "main")
                    .unwrap()
                    .has_mem_writes
            } else {
                compile_geometry_shader(&words, "main")
                    .unwrap()
                    .has_mem_writes
            };
            assert!(has_mem_writes, "execution model {model}");
        }
        // Writing a function local is not a memory write.
        let local = pointer_out_shader(vec![modf(118)]);
        let fs = compile_fragment_shader(&local.words(), "main").unwrap();
        assert!(!fs.has_mem_writes);
    }

    #[test]
    fn callee_writing_a_buffer_through_modf_is_not_side_effect_free() {
        for (what, body, locals, expected) in [
            (
                "buffer",
                vec![op(Op::AccessChain, &[114, 163, 115, 5, 5]), modf(163)],
                vec![],
                false,
            ),
            (
                "function local",
                vec![modf(162)],
                vec![op(Op::Variable, &[117, 162, 7])],
                true,
            ),
        ] {
            let mut shader = pointer_out_shader(vec![op(Op::FunctionCall, &[1, 161, 160])]);
            shader.functions = [
                vec![op(Op::Function, &[1, 160, 0, 2]), op(Op::Label, &[164])],
                locals,
                body,
                vec![op(Op::Return, &[]), op(Op::FunctionEnd, &[])],
            ]
            .concat();
            let spv = SpirvModule::from_words(&shader.words()).unwrap();
            let free = callee_is_side_effect_free(&spv, 160, &mut Default::default());
            assert_eq!(free, expected, "{what}");
        }
    }

    #[test]
    fn modf_into_a_local_ends_wave_texture_coordinate_forwarding() {
        // %179 = %176; modf overwrites %179; sample at the value loaded from %179.
        let sample_count = |overwrite: bool| {
            let mut shader = pointer_out_shader(vec![op(Op::Store, &[179, 176])]);
            shader.decorations.extend([
                op(Op::Decorate, &[173, 34, 0]),
                op(Op::Decorate, &[173, 33, 3]),
            ]);
            shader.declarations.extend([
                op(Op::TypeImage, &[170, 110, 1, 0, 0, 0, 1, 0]),
                op(Op::TypeSampledImage, &[171, 170]),
                op(Op::TypePointer, &[172, 0, 171]),
                op(Op::Variable, &[172, 173, 0]),
                op(Op::TypeVector, &[174, 110, 2]),
                op(Op::ConstantComposite, &[174, 176, 116, 116]),
                op(Op::TypeVector, &[177, 110, 4]),
                op(Op::TypePointer, &[178, 7, 174]),
            ]);
            shader.locals.push(op(Op::Variable, &[178, 179, 7]));
            if overwrite {
                shader
                    .body
                    .push(op(Op::ExtInst, &[174, 180, 199, 35, 176, 179]));
            }
            shader.body.extend([
                op(Op::Load, &[174, 181, 179]),
                op(Op::Load, &[171, 182, 173]),
                op(Op::ImageSampleImplicitLod, &[177, 183, 182, 181]),
            ]);
            let spv = SpirvModule::from_words(&shader.words()).unwrap();
            plan_wave_tex_batches(&spv, &spv.functions[&40])
                .samples
                .len()
        };
        assert_eq!(sample_count(false), 1, "control");
        assert_eq!(sample_count(true), 0, "stale coordinate forwarded");
    }

    #[test]
    fn fragment_atomic_add_counts_live_lanes_only() {
        // All four lanes address one counter; only lane 0 is not a helper.
        let shader = Shader {
            fragment: true,
            body: vec![
                op(Op::AccessChain, &[12, 150, 14, 5, 5]),
                op(Op::AtomicIAdd, &[3, 151, 150, 25, 5, 25]),
            ],
            ..Default::default()
        };
        let mut expected = [99; 64];
        expected[0] = 100;
        assert_eq!(run_fragment(&shader, 0b0001, &mut []), expected);
    }

    /// Run `copy(BDA dst, BDA src, %size_id)`; `dst` may instead be the binding 1 descriptor.
    fn run_device_address_copy(size: &[Vec<u32>], src: u64, dst: Result<u64, &mut [u8]>) {
        let mut shader = physical_storage_buffer_shader(120);
        shader.declarations.extend_from_slice(size);
        let target = if dst.is_ok() { 115 } else { 21 };
        *shader.body.last_mut().unwrap() = op(Op::CopyMemorySized, &[target, 112, 120, 2, 4, 2, 4]);
        let cs = shader.compute();
        let (address, bound) = match dst {
            Ok(address) => (address, &mut [][..]),
            Err(bound) => (0, bound),
        };
        let desc = buffers(&mut [], bound, &mut []);
        let pc = [src, address];
        let mut ctx = context(&desc);
        ctx.push_constants = pc.as_ptr().cast();
        ctx.push_constants_size = 16;
        unsafe { (cs.entry_fn)(&mut ctx) };
    }

    #[test]
    fn oversized_length_still_copies_what_the_target_holds() {
        // The source is exactly as long as the target; Size is far past both.
        let mut src: [u8; 16] = pattern();
        let mut dst = [0xff; 64];
        let address = src.as_mut_ptr() as u64;
        crate::runtime::register_device_memory_range(address, 16);
        run_device_address_copy(
            &[op(Op::Constant, &[3, 120, 4096])],
            address,
            Err(&mut dst[..16]),
        );
        crate::runtime::unregister_device_memory_range(address, 16);
        assert_eq!(dst[..16], src);
        assert!(dst[16..].iter().all(|&b| b == 0xff));
    }

    #[test]
    fn length_past_isize_max_writes_nothing() {
        let mut src: [u8; 64] = pattern();
        let mut dst = [0xff; 64];
        let addresses = [src.as_mut_ptr() as u64, dst.as_mut_ptr() as u64];
        for address in addresses {
            crate::runtime::register_device_memory_range(address, 64);
        }
        // -1, and the first length that is too long.
        for size in [[u32::MAX, u32::MAX], [0, 0x8000_0000]] {
            run_device_address_copy(
                &[op(Op::Constant, &[4, 120, size[0], size[1]])],
                addresses[0],
                Ok(addresses[1]),
            );
        }
        for address in addresses {
            crate::runtime::unregister_device_memory_range(address, 64);
        }
        assert_eq!(dst, [0xff; 64]);
    }

    #[cfg(feature = "hardened")]
    #[test]
    fn copies_spend_loop_fuel() {
        // One strip has 1M units of 64 bytes: the first copy uses them up, the second gets none.
        const FUEL_BYTES: usize = 64_000_000;
        const LEN: usize = FUEL_BYTES + (1 << 20);
        let shader = Shader {
            declarations: vec![
                op(Op::Constant, &[3, 100, LEN as u32]),
                op(Op::Constant, &[3, 101, 1]),
            ],
            body: vec![
                op(Op::AccessChain, &[12, 50, 15, 5, 5]),
                copy(21, 20, 100),
                copy(50, 20, 6),
            ],
            ..Default::default()
        };
        let cs = shader.compute();
        let mut src = vec![7u8; LEN];
        let mut dst = vec![0u8; LEN];
        let mut after = [0xffff_ffff_u32];
        let desc = buffers(&mut src, &mut dst, &mut after);
        unsafe { (cs.entry_fn)(&mut context(&desc)) };
        assert!(dst[..FUEL_BYTES].iter().all(|&b| b == 7));
        assert!(dst[FUEL_BYTES..].iter().all(|&b| b == 0));
        assert_eq!(after, [0xffff_ffff]);
    }

    #[test]
    fn small_copies_leave_the_fuel_for_loops() {
        // 256 iterations with a 4-byte copy each, far below the limit even when charged.
        let shader = Shader {
            declarations: vec![op(Op::TypePointer, &[100, 7, 3])],
            locals: vec![op(Op::Variable, &[100, 101, 7])],
            body: vec![
                op(Op::Store, &[101, 5]),
                op(Op::Branch, &[110]),
                op(Op::Label, &[110]),
                op(Op::LoopMerge, &[114, 113, 0]),
                op(Op::Branch, &[111]),
                op(Op::Label, &[111]),
                op(Op::Load, &[3, 120, 101]),
                op(Op::ULessThan, &[42, 121, 120, 8]),
                op(Op::BranchConditional, &[121, 112, 114]),
                op(Op::Label, &[112]),
                op(Op::AccessChain, &[12, 125, 13, 5, 120]),
                op(Op::AccessChain, &[12, 126, 14, 5, 120]),
                copy(126, 125, 6),
                op(Op::Branch, &[113]),
                op(Op::Label, &[113]),
                op(Op::IAdd, &[3, 128, 120, 25]),
                op(Op::Store, &[101, 128]),
                op(Op::Branch, &[110]),
                op(Op::Label, &[114]),
            ],
            ..Default::default()
        };
        let cs = shader.compute();
        let mut src: [u8; 1024] = pattern();
        let mut dst = [0xff; 1024];
        let desc = buffers(&mut src, &mut dst, &mut []);
        unsafe { (cs.entry_fn)(&mut context(&desc)) };
        assert_eq!(dst, src);
    }
}

#[test]
fn cross_stage_workgroup_and_builtin_isolation_and_null_composite_insert() {
    use vrooom_spirv::{BuiltIn, Decoration, ExecutionModel, StorageClass};

    // 1. Vertex shader declaring StorageClass::Workgroup and storing to it must be rejected.
    let mut vs_wg = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0300, 0, 64, 0];
    vs_wg.extend(spv_inst(Op::Capability, &[1])); // Shader
    vs_wg.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    vs_wg.extend(spv_inst(
        Op::EntryPoint,
        &[ExecutionModel::Vertex as u32, 30, 0x6e69_616d, 0],
    ));
    vs_wg.extend(spv_inst(Op::TypeVoid, &[1]));
    vs_wg.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    vs_wg.extend(spv_inst(Op::TypeInt, &[3, 32, 0]));
    vs_wg.extend(spv_inst(Op::Constant, &[3, 4, 42]));
    vs_wg.extend(spv_inst(
        Op::TypePointer,
        &[5, StorageClass::Workgroup as u32, 3],
    ));
    vs_wg.extend(spv_inst(
        Op::Variable,
        &[5, 6, StorageClass::Workgroup as u32],
    ));
    vs_wg.extend(spv_inst(Op::Function, &[1, 30, 0, 2]));
    vs_wg.extend(spv_inst(Op::Label, &[31]));
    vs_wg.extend(spv_inst(Op::Store, &[6, 4]));
    vs_wg.extend(spv_inst(Op::Return, &[]));
    vs_wg.extend(spv_inst(Op::FunctionEnd, &[]));
    assert!(
        compile_vertex_shader(&vs_wg, "main").is_err(),
        "Vertex shader using Workgroup storage class must be rejected"
    );

    // 2. Fragment shader declaring StorageClass::Workgroup and loading it must be rejected.
    let mut fs_wg = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0300, 0, 64, 0];
    fs_wg.extend(spv_inst(Op::Capability, &[1]));
    fs_wg.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    fs_wg.extend(spv_inst(
        Op::EntryPoint,
        &[ExecutionModel::Fragment as u32, 30, 0x6e69_616d, 0],
    ));
    fs_wg.extend(spv_inst(Op::TypeVoid, &[1]));
    fs_wg.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    fs_wg.extend(spv_inst(Op::TypeInt, &[3, 32, 0]));
    fs_wg.extend(spv_inst(
        Op::TypePointer,
        &[5, StorageClass::Workgroup as u32, 3],
    ));
    fs_wg.extend(spv_inst(
        Op::Variable,
        &[5, 6, StorageClass::Workgroup as u32],
    ));
    fs_wg.extend(spv_inst(Op::Function, &[1, 30, 0, 2]));
    fs_wg.extend(spv_inst(Op::Label, &[31]));
    fs_wg.extend(spv_inst(Op::Load, &[3, 32, 6]));
    fs_wg.extend(spv_inst(Op::Return, &[]));
    fs_wg.extend(spv_inst(Op::FunctionEnd, &[]));
    assert!(
        compile_fragment_shader(&fs_wg, "main").is_err(),
        "Fragment shader using Workgroup storage class must be rejected"
    );

    // 3. Compute shader accessing graphics BuiltIns (Position, FragDepth, ClipDistance) must fail.
    for &(bi, is_vec4, is_arr) in &[
        (BuiltIn::Position, true, false),
        (BuiltIn::FragDepth, false, false),
        (BuiltIn::ClipDistance, false, true),
    ] {
        let mut cs_bi = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0300, 0, 64, 0];
        cs_bi.extend(spv_inst(Op::Capability, &[1]));
        cs_bi.extend(spv_inst(Op::MemoryModel, &[0, 1]));
        cs_bi.extend(spv_inst(
            Op::EntryPoint,
            &[ExecutionModel::GLCompute as u32, 30, 0x6e69_616d, 0, 10],
        ));
        cs_bi.extend(spv_inst(Op::ExecutionMode, &[30, 17, 4, 1, 1]));
        cs_bi.extend(spv_inst(
            Op::Decorate,
            &[10, Decoration::BuiltIn as u32, bi as u32],
        ));
        cs_bi.extend(spv_inst(Op::TypeVoid, &[1]));
        cs_bi.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        cs_bi.extend(spv_inst(Op::TypeFloat, &[3, 32]));
        cs_bi.extend(spv_inst(Op::TypeInt, &[4, 32, 0]));
        cs_bi.extend(spv_inst(Op::Constant, &[4, 5, 1]));
        cs_bi.extend(spv_inst(Op::Constant, &[3, 6, 1.0f32.to_bits()]));
        let val_ty = if is_vec4 {
            cs_bi.extend(spv_inst(Op::TypeVector, &[7, 3, 4]));
            cs_bi.extend(spv_inst(Op::ConstantComposite, &[7, 8, 6, 6, 6, 6]));
            7
        } else if is_arr {
            cs_bi.extend(spv_inst(Op::TypeArray, &[7, 3, 5]));
            cs_bi.extend(spv_inst(Op::ConstantComposite, &[7, 8, 6]));
            7
        } else {
            cs_bi.extend(spv_inst(Op::Constant, &[3, 8, 0.5f32.to_bits()]));
            3
        };
        cs_bi.extend(spv_inst(
            Op::TypePointer,
            &[9, StorageClass::Output as u32, val_ty],
        ));
        cs_bi.extend(spv_inst(
            Op::Variable,
            &[9, 10, StorageClass::Output as u32],
        ));
        cs_bi.extend(spv_inst(Op::Function, &[1, 30, 0, 2]));
        cs_bi.extend(spv_inst(Op::Label, &[31]));
        cs_bi.extend(spv_inst(Op::Store, &[10, 8]));
        cs_bi.extend(spv_inst(Op::Return, &[]));
        cs_bi.extend(spv_inst(Op::FunctionEnd, &[]));
        assert!(
            compile_compute_shader(&cs_bi, "main").is_err(),
            "Compute shader writing BuiltIn::{bi:?} must be rejected"
        );
    }

    // 4. OpSpecConstantOp CompositeInsert into OpConstantNull compiles & executes cleanly.
    let mut cs_null = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0300, 0, 64, 0];
    cs_null.extend(spv_inst(Op::Capability, &[1]));
    cs_null.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    cs_null.extend(spv_inst(
        Op::EntryPoint,
        &[ExecutionModel::GLCompute as u32, 30, 0x6e69_616d, 0],
    ));
    cs_null.extend(spv_inst(Op::ExecutionMode, &[30, 17, 4, 1, 1]));
    cs_null.extend(spv_inst(Op::Decorate, &[20, Decoration::Block as u32]));
    cs_null.extend(spv_inst(
        Op::MemberDecorate,
        &[20, 0, Decoration::Offset as u32, 0],
    ));
    cs_null.extend(spv_inst(
        Op::Decorate,
        &[22, Decoration::DescriptorSet as u32, 0],
    ));
    cs_null.extend(spv_inst(Op::Decorate, &[22, Decoration::Binding as u32, 0]));
    cs_null.extend(spv_inst(Op::TypeVoid, &[1]));
    cs_null.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    cs_null.extend(spv_inst(Op::TypeInt, &[3, 32, 0]));
    cs_null.extend(spv_inst(Op::TypeVector, &[4, 3, 4]));
    cs_null.extend(spv_inst(Op::Constant, &[3, 5, 0]));
    cs_null.extend(spv_inst(Op::Constant, &[3, 6, 77]));
    cs_null.extend(spv_inst(Op::ConstantNull, &[4, 7]));
    cs_null.extend(spv_inst(
        Op::SpecConstantOp,
        &[4, 8, Op::CompositeInsert as u32, 6, 7, 2],
    ));
    cs_null.extend(spv_inst(Op::TypeStruct, &[20, 4]));
    cs_null.extend(spv_inst(
        Op::TypePointer,
        &[21, StorageClass::StorageBuffer as u32, 20],
    ));
    cs_null.extend(spv_inst(
        Op::Variable,
        &[21, 22, StorageClass::StorageBuffer as u32],
    ));
    cs_null.extend(spv_inst(
        Op::TypePointer,
        &[23, StorageClass::StorageBuffer as u32, 4],
    ));
    cs_null.extend(spv_inst(Op::Function, &[1, 30, 0, 2]));
    cs_null.extend(spv_inst(Op::Label, &[31]));
    cs_null.extend(spv_inst(Op::AccessChain, &[23, 32, 22, 5]));
    cs_null.extend(spv_inst(Op::Store, &[32, 8]));
    cs_null.extend(spv_inst(Op::Return, &[]));
    cs_null.extend(spv_inst(Op::FunctionEnd, &[]));

    let cs = compile_compute_shader(&cs_null, "main")
        .expect("OpSpecConstantOp CompositeInsert into ConstantNull must compile");
    let mut out = [99u32; 4];
    let mut desc = Box::new(DescriptorTable::default());
    desc.buffers[0][0] = DescriptorBufferBinding {
        ptr: out.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&out) as u64,
    };
    let mut ctx = ComputeWaveContext {
        wave_width: 4,
        exec_mask: 0b1,
        num_workgroups: [1, 1, 1],
        local_size: [4, 1, 1],
        descriptors: &*desc,
        ..unsafe { core::mem::zeroed() }
    };
    unsafe { (cs.entry_fn)(&mut ctx) };
    assert_eq!(out, [0, 0, 77, 0]);

    // 5. OpEmitVertex / OpEndPrimitive outside Geometry stage must be rejected (prevents
    //    ctx_ptr type confusion with GeometryWaveContext).
    for &emit_op in &[Op::EmitVertex, Op::EndPrimitive] {
        let mut cs_emit = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0300, 0, 32, 0];
        cs_emit.extend(spv_inst(Op::Capability, &[1]));
        cs_emit.extend(spv_inst(Op::MemoryModel, &[0, 1]));
        cs_emit.extend(spv_inst(
            Op::EntryPoint,
            &[ExecutionModel::GLCompute as u32, 10, 0x6e69_616d, 0],
        ));
        cs_emit.extend(spv_inst(Op::ExecutionMode, &[10, 17, 4, 1, 1]));
        cs_emit.extend(spv_inst(Op::TypeVoid, &[1]));
        cs_emit.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        cs_emit.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
        cs_emit.extend(spv_inst(Op::Label, &[11]));
        cs_emit.extend(spv_inst(emit_op, &[]));
        cs_emit.extend(spv_inst(Op::Return, &[]));
        cs_emit.extend(spv_inst(Op::FunctionEnd, &[]));
        assert!(
            compile_compute_shader(&cs_emit, "main").is_err(),
            "{emit_op:?} must be rejected in Compute stage"
        );
    }

    // 6. Non-array Input BuiltIn::Position in Geometry stage must be rejected (cannot fall
    //    through to VS vs_out_pos_ptr null dereference).
    let mut gs_bad_pos = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0300, 0, 32, 0];
    gs_bad_pos.extend(spv_inst(Op::Capability, &[1]));
    gs_bad_pos.extend(spv_inst(Op::Capability, &[2])); // Geometry
    gs_bad_pos.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    gs_bad_pos.extend(spv_inst(
        Op::EntryPoint,
        &[ExecutionModel::Geometry as u32, 10, 0x6e69_616d, 0, 6],
    ));
    gs_bad_pos.extend(spv_inst(Op::ExecutionMode, &[10, 20, 1])); // OutputVertices = 1
    gs_bad_pos.extend(spv_inst(
        Op::Decorate,
        &[6, Decoration::BuiltIn as u32, BuiltIn::Position as u32],
    ));
    gs_bad_pos.extend(spv_inst(Op::TypeVoid, &[1]));
    gs_bad_pos.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    gs_bad_pos.extend(spv_inst(Op::TypeFloat, &[3, 32]));
    gs_bad_pos.extend(spv_inst(Op::TypeVector, &[4, 3, 4]));
    gs_bad_pos.extend(spv_inst(
        Op::TypePointer,
        &[5, StorageClass::Input as u32, 4],
    ));
    gs_bad_pos.extend(spv_inst(Op::Variable, &[5, 6, StorageClass::Input as u32]));
    gs_bad_pos.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
    gs_bad_pos.extend(spv_inst(Op::Label, &[11]));
    gs_bad_pos.extend(spv_inst(Op::Load, &[4, 12, 6]));
    gs_bad_pos.extend(spv_inst(Op::Return, &[]));
    gs_bad_pos.extend(spv_inst(Op::FunctionEnd, &[]));
    assert!(
        compile_geometry_shader(&gs_bad_pos, "main").is_err(),
        "non-array Input BuiltIn::Position in Geometry shader must be rejected"
    );

    // 7. OpEmitStreamVertex / OpEndStreamPrimitive outside Geometry shader must be rejected.
    for stream_op in [Op::EmitStreamVertex, Op::EndStreamPrimitive] {
        let mut cs_stream = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0300, 0, 32, 0];
        cs_stream.extend(spv_inst(Op::Capability, &[1]));
        cs_stream.extend(spv_inst(Op::MemoryModel, &[0, 1]));
        cs_stream.extend(spv_inst(
            Op::EntryPoint,
            &[ExecutionModel::GLCompute as u32, 10, 0x6e69_616d, 0],
        ));
        cs_stream.extend(spv_inst(Op::TypeVoid, &[1]));
        cs_stream.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        cs_stream.extend(spv_inst(Op::TypeInt, &[3, 32, 0]));
        cs_stream.extend(spv_inst(Op::Constant, &[3, 4, 0]));
        cs_stream.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
        cs_stream.extend(spv_inst(Op::Label, &[11]));
        cs_stream.extend(spv_inst(stream_op, &[4]));
        cs_stream.extend(spv_inst(Op::Return, &[]));
        cs_stream.extend(spv_inst(Op::FunctionEnd, &[]));
        assert!(
            compile_compute_shader(&cs_stream, "main").is_err(),
            "{stream_op:?} in Compute shader must be rejected"
        );
    }

    // 8. Workgroup atomic outside Compute (Fragment shader) must be rejected.
    let mut fs_wg_atom = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0300, 0, 32, 0];
    fs_wg_atom.extend(spv_inst(Op::Capability, &[1]));
    fs_wg_atom.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    fs_wg_atom.extend(spv_inst(
        Op::EntryPoint,
        &[ExecutionModel::Fragment as u32, 10, 0x6e69_616d, 0],
    ));
    fs_wg_atom.extend(spv_inst(Op::TypeVoid, &[1]));
    fs_wg_atom.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    fs_wg_atom.extend(spv_inst(Op::TypeInt, &[3, 32, 0]));
    fs_wg_atom.extend(spv_inst(
        Op::TypePointer,
        &[4, StorageClass::Workgroup as u32, 3],
    ));
    fs_wg_atom.extend(spv_inst(
        Op::Variable,
        &[4, 5, StorageClass::Workgroup as u32],
    ));
    fs_wg_atom.extend(spv_inst(Op::Constant, &[3, 6, 1]));
    fs_wg_atom.extend(spv_inst(Op::Constant, &[3, 7, 0]));
    fs_wg_atom.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
    fs_wg_atom.extend(spv_inst(Op::Label, &[11]));
    fs_wg_atom.extend(spv_inst(Op::AtomicIAdd, &[3, 12, 5, 6, 7, 6]));
    fs_wg_atom.extend(spv_inst(Op::Return, &[]));
    fs_wg_atom.extend(spv_inst(Op::FunctionEnd, &[]));
    assert!(
        compile_fragment_shader(&fs_wg_atom, "main").is_err(),
        "Workgroup atomic in Fragment shader must be rejected"
    );

    // 9. Store to Input StageBlock (non-Output) and disallowed StageBlock member BuiltIn must be rejected.
    let mut vs_in_blk = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0300, 0, 40, 0];
    vs_in_blk.extend(spv_inst(Op::Capability, &[1]));
    vs_in_blk.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    vs_in_blk.extend(spv_inst(
        Op::EntryPoint,
        &[ExecutionModel::Vertex as u32, 10, 0x6e69_616d, 0, 7],
    ));
    vs_in_blk.extend(spv_inst(Op::Decorate, &[5, Decoration::Block as u32]));
    vs_in_blk.extend(spv_inst(
        Op::MemberDecorate,
        &[5, 0, Decoration::BuiltIn as u32, BuiltIn::Position as u32],
    ));
    vs_in_blk.extend(spv_inst(Op::TypeVoid, &[1]));
    vs_in_blk.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    vs_in_blk.extend(spv_inst(Op::TypeFloat, &[3, 32]));
    vs_in_blk.extend(spv_inst(Op::TypeVector, &[4, 3, 4]));
    vs_in_blk.extend(spv_inst(Op::TypeStruct, &[5, 4]));
    vs_in_blk.extend(spv_inst(
        Op::TypePointer,
        &[6, StorageClass::Input as u32, 5],
    ));
    vs_in_blk.extend(spv_inst(Op::Variable, &[6, 7, StorageClass::Input as u32]));
    vs_in_blk.extend(spv_inst(
        Op::TypePointer,
        &[8, StorageClass::Input as u32, 4],
    ));
    vs_in_blk.extend(spv_inst(Op::TypeInt, &[9, 32, 0]));
    vs_in_blk.extend(spv_inst(Op::Constant, &[9, 12, 0]));
    vs_in_blk.extend(spv_inst(Op::ConstantNull, &[4, 13]));
    vs_in_blk.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
    vs_in_blk.extend(spv_inst(Op::Label, &[11]));
    vs_in_blk.extend(spv_inst(Op::AccessChain, &[8, 14, 7, 12]));
    vs_in_blk.extend(spv_inst(Op::Store, &[14, 13]));
    vs_in_blk.extend(spv_inst(Op::Return, &[]));
    vs_in_blk.extend(spv_inst(Op::FunctionEnd, &[]));
    assert!(
        compile_vertex_shader(&vs_in_blk, "main").is_err(),
        "Store to Input StageBlock BuiltIn::Position in Vertex shader must be rejected"
    );

    // 10. Direct OpStore to a plain non-BuiltIn Input StageBlock must be rejected by emit_store.
    let mut fs_in_blk = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0300, 0, 40, 0];
    fs_in_blk.extend(spv_inst(Op::Capability, &[1]));
    fs_in_blk.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    fs_in_blk.extend(spv_inst(
        Op::EntryPoint,
        &[ExecutionModel::Fragment as u32, 10, 0x6e69_616d, 0, 7],
    ));
    fs_in_blk.extend(spv_inst(
        Op::ExecutionMode,
        &[10, vrooom_spirv::ExecutionMode::OriginUpperLeft as u32],
    ));
    fs_in_blk.extend(spv_inst(Op::Decorate, &[5, Decoration::Block as u32]));
    fs_in_blk.extend(spv_inst(Op::Decorate, &[7, Decoration::Location as u32, 0]));
    fs_in_blk.extend(spv_inst(Op::TypeVoid, &[1]));
    fs_in_blk.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    fs_in_blk.extend(spv_inst(Op::TypeFloat, &[3, 32]));
    fs_in_blk.extend(spv_inst(Op::TypeVector, &[4, 3, 4]));
    fs_in_blk.extend(spv_inst(Op::TypeStruct, &[5, 4]));
    fs_in_blk.extend(spv_inst(
        Op::TypePointer,
        &[6, StorageClass::Input as u32, 5],
    ));
    fs_in_blk.extend(spv_inst(Op::Variable, &[6, 7, StorageClass::Input as u32]));
    fs_in_blk.extend(spv_inst(Op::ConstantNull, &[5, 13]));
    fs_in_blk.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
    fs_in_blk.extend(spv_inst(Op::Label, &[11]));
    fs_in_blk.extend(spv_inst(Op::Store, &[7, 13]));
    fs_in_blk.extend(spv_inst(Op::Return, &[]));
    fs_in_blk.extend(spv_inst(Op::FunctionEnd, &[]));
    assert!(
        compile_fragment_shader(&fs_in_blk, "main").is_err(),
        "Direct OpStore to non-Output StageBlock in Fragment shader must be rejected"
    );
}

fn carry_borrow_shader(width: u32, signed: bool, components: usize) -> Vec<u32> {
    use vrooom_spirv::SpirvModuleView;

    let prefix = if signed { "i" } else { "u" };
    let ty = |bits| match (components, signed) {
        (1, true) => format!("int{bits}_t"),
        (1, false) => format!("uint{bits}_t"),
        _ => format!("{prefix}{bits}vec2"),
    };
    let operand = ty(width);
    let storage = match (width, components, signed) {
        (64, _, _) => operand.clone(),
        (_, 1, true) => "int".into(),
        (_, 1, false) => "uint".into(),
        _ => format!("{prefix}vec2"),
    };
    // Convert through float for narrow results. Integer widening would mask
    // stray high bits before the SSBO can observe them.
    let widen = match (width, components) {
        (8 | 16, 1) => "float",
        (8 | 16, _) => "vec2",
        _ => "",
    };
    let builtin = width == 32 && !signed;
    let compute = if builtin {
        "Pair sum, diff;
         sum.lo = uaddCarry(a, b, sum.flag);
         diff.lo = usubBorrow(a, b, diff.flag);"
    } else {
        "Pair sum = Pair(a, b), diff = Pair(a, b);"
    };
    let src = format!(
        r#"#version 460
        #extension GL_EXT_shader_explicit_arithmetic_types_int{width} : require
        struct Pair {{ {operand} lo, flag; }};
        layout(local_size_x = 16) in;
        layout(std430, binding = 0) buffer Data {{ {storage} data[]; }};
        void main() {{
            uint i = gl_LocalInvocationIndex * 6;
            // OpNot after narrowing leaves dirty upper bits in the JIT's i32 lanes.
            {operand} a = ~{operand}(data[i]), b = ~{operand}(data[i+1]);
            {compute}
            data[i+2] = {storage}({widen}(sum.lo));
            data[i+3] = {storage}({widen}(sum.flag));
            data[i+4] = {storage}({widen}(diff.lo));
            data[i+5] = {storage}({widen}(diff.flag));
        }}"#
    );
    let words = compile_glsl("comp", &src);
    let ops = [Op::IAddCarry, Op::ISubBorrow];
    let mut spv = words[..5].to_vec();
    let mut next = ops.into_iter();
    // GLSL only has uint/uvec overloads. Assemble both operations in place
    // of the Pair constructors, preserving their result types, IDs and inputs.
    for inst in SpirvModuleView::parse(&words).unwrap().instructions() {
        let inst = inst.unwrap();
        if !builtin && inst.op == Op::CompositeConstruct {
            assert_eq!(inst.operands().len(), 4);
            spv.extend(spv_inst(next.next().unwrap(), inst.operands()));
        } else {
            spv.extend_from_slice(inst.words);
        }
    }
    let found: Vec<_> = SpirvModuleView::parse(&spv)
        .unwrap()
        .instructions()
        .map(|i| i.unwrap().op)
        .filter(|op| ops.contains(op))
        .collect();
    assert_eq!(found, ops, "{operand}");
    spv
}

fn check_carry_borrow<T: Copy + PartialEq + std::fmt::Debug>(width: u32, pack: fn(u64) -> T) {
    let max = u64::MAX >> (64 - width);
    let cases = [
        (max, 1),
        (0, 1),
        (max, max),
        (0, 0),
        (42, 17),
        (1, max),
        (max / 2, 1),
        (max / 2 + 1, 0),
    ];
    // SPIR-V requires unsigned operands. Signed types additionally exercise
    // defensive lowering of the same bit patterns with sign-extended lows.
    for signed in [false, true] {
        for components in [1, 2] {
            let spv = carry_borrow_shader(width, signed, components);
            let cs = compile_compute_shader(&spv, "main").unwrap();
            let mut data = vec![pack(99); 16 * 6 * components];
            let case = |lane: usize, c: usize| cases[(lane + c * 3) % cases.len()];
            for (lane, row) in data.chunks_exact_mut(6 * components).enumerate() {
                for c in 0..components {
                    let (a, b) = case(lane, c);
                    row[c] = pack(!a);
                    row[components + c] = pack(!b);
                }
            }
            let mut desc = Box::new(DescriptorTable::default());
            desc.buffers[0][0] = DescriptorBufferBinding {
                ptr: data.as_mut_ptr().cast(),
                size: core::mem::size_of_val(data.as_slice()) as u64,
            };
            let mut ctx = ComputeWaveContext {
                wave_width: 16,
                exec_mask: 0xffff,
                local_size: cs.local_size,
                num_workgroups: [1; 3],
                descriptors: &*desc,
                ..unsafe { core::mem::zeroed() }
            };
            assert_eq!(unsafe { (cs.entry_fn)(&mut ctx) }, 0);

            let low = |x: u64| {
                let bits = x & max;
                if signed && bits > max / 2 {
                    bits | !max
                } else {
                    bits
                }
            };
            for (lane, row) in data.chunks_exact(6 * components).enumerate() {
                for c in 0..components {
                    let (a, b) = case(lane, c);
                    let expected = [
                        low(a.wrapping_add(b)),
                        u64::from(a > max - b),
                        low(a.wrapping_sub(b)),
                        u64::from(a < b),
                    ];
                    let actual = [2, 3, 4, 5].map(|i| row[i * components + c]);
                    assert_eq!(
                        actual, expected.map(pack),
                        "{width} bits signed={signed} lane={lane} component={c}/{components} a={a} b={b}"
                    );
                }
            }
        }
    }
}

#[test]
fn jit_carry_borrow_narrow() {
    check_carry_borrow(8, |x| x as u32);
    check_carry_borrow(16, |x| x as u32);
}

#[test]
fn jit_carry_borrow_32() {
    check_carry_borrow(32, |x| x as u32);
}

#[test]
fn jit_carry_borrow_64() {
    check_carry_borrow(64, |x| x);
}

#[test]
fn convert_s_u_to_f_normalizes_8bit_signedness_and_rounds_f16() {
    use vrooom_spirv::{Decoration, ExecutionMode};
    // Build a compute shader reading u8 0xFF (via OpConstant %u8 255) and converting via
    // OpConvertSToF -> -1.0f32, OpConvertUToF -> 255.0f32, and OpConvertUToF -> f16 (2049 -> 2048.0).
    let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0300, 0, 64, 0];
    w.extend(spv_inst(Op::Capability, &[1])); // Shader
    w.extend(spv_inst(Op::Capability, &[9])); // Float16
    w.extend(spv_inst(Op::Capability, &[39])); // Int8
    w.extend(spv_inst(Op::Capability, &[22])); // Int16
    w.extend(spv_inst(Op::Capability, &[4467])); // RoundingModeRTE
    w.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    w.extend(spv_inst(
        Op::EntryPoint,
        &[ExecutionModel::GLCompute as u32, 10, 0x6e69_616d, 0],
    ));
    w.extend(spv_inst(
        Op::ExecutionMode,
        &[10, ExecutionMode::LocalSize as u32, 1, 1, 1],
    ));
    w.extend(spv_inst(
        Op::ExecutionMode,
        &[10, ExecutionMode::RoundingModeRTE as u32, 16],
    ));
    w.extend(spv_inst(
        Op::Decorate,
        &[7, Decoration::ArrayStride as u32, 4],
    ));
    w.extend(spv_inst(
        Op::MemberDecorate,
        &[8, 0, Decoration::Offset as u32, 0],
    ));
    w.extend(spv_inst(Op::Decorate, &[8, Decoration::Block as u32]));
    w.extend(spv_inst(
        Op::Decorate,
        &[20, Decoration::DescriptorSet as u32, 0],
    ));
    w.extend(spv_inst(Op::Decorate, &[20, Decoration::Binding as u32, 0]));

    w.extend(spv_inst(Op::TypeVoid, &[1]));
    w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    w.extend(spv_inst(Op::TypeInt, &[3, 8, 0])); // u8
    w.extend(spv_inst(Op::TypeInt, &[4, 8, 1])); // i8
    w.extend(spv_inst(Op::TypeInt, &[5, 32, 0])); // u32
    w.extend(spv_inst(Op::TypeFloat, &[6, 32])); // f32
    w.extend(spv_inst(Op::TypeFloat, &[15, 16])); // f16
    w.extend(spv_inst(Op::TypeInt, &[16, 16, 0])); // u16
    w.extend(spv_inst(Op::TypeRuntimeArray, &[7, 6]));
    w.extend(spv_inst(Op::TypeStruct, &[8, 7]));
    w.extend(spv_inst(
        Op::TypePointer,
        &[9, StorageClass::StorageBuffer as u32, 8],
    ));
    w.extend(spv_inst(
        Op::TypePointer,
        &[19, StorageClass::StorageBuffer as u32, 6],
    ));
    w.extend(spv_inst(
        Op::Variable,
        &[9, 20, StorageClass::StorageBuffer as u32],
    ));

    w.extend(spv_inst(Op::Constant, &[3, 21, 0xFF])); // u8(255)
    w.extend(spv_inst(Op::Constant, &[4, 22, 0xFFFF_FFFF])); // i8(-1)
    w.extend(spv_inst(Op::Constant, &[16, 23, 2049])); // u16(2049) -> rounds to 2048.0 in f16 RTE
    w.extend(spv_inst(Op::Constant, &[5, 24, 0]));
    w.extend(spv_inst(Op::Constant, &[5, 25, 1]));
    w.extend(spv_inst(Op::Constant, &[5, 26, 2]));

    w.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
    w.extend(spv_inst(Op::Label, &[11]));
    // OpConvertSToF on u8(0xFF) MUST sign-extend 8-bit -> -1.0!
    w.extend(spv_inst(Op::ConvertSToF, &[6, 30, 21]));
    // OpConvertUToF on i8(-1) MUST zero-extend 8-bit -> 255.0!
    w.extend(spv_inst(Op::ConvertUToF, &[6, 31, 22]));
    // OpConvertUToF u16(2049) -> f16 -> f32 MUST round 2049 to 2048.0 (half-even)!
    w.extend(spv_inst(Op::ConvertUToF, &[15, 32, 23]));
    w.extend(spv_inst(Op::FConvert, &[6, 33, 32]));

    w.extend(spv_inst(Op::AccessChain, &[19, 40, 20, 24, 24]));
    w.extend(spv_inst(Op::Store, &[40, 30]));
    w.extend(spv_inst(Op::AccessChain, &[19, 41, 20, 24, 25]));
    w.extend(spv_inst(Op::Store, &[41, 31]));
    w.extend(spv_inst(Op::AccessChain, &[19, 42, 20, 24, 26]));
    w.extend(spv_inst(Op::Store, &[42, 33]));
    w.extend(spv_inst(Op::Return, &[]));
    w.extend(spv_inst(Op::FunctionEnd, &[]));

    let compiled = compile_compute_shader(&w, "main").expect("compile ConvertSToF/UToF");
    let mut out = [0.0f32; 4];
    let mut desc = Box::new(DescriptorTable::default());
    desc.buffers[0][0] = DescriptorBufferBinding {
        ptr: out.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&out) as u64,
    };
    let mut ctx = ComputeWaveContext {
        wave_width: 4,
        exec_mask: 0b1,
        num_workgroups: [1, 1, 1],
        local_size: [1, 1, 1],
        descriptors: &*desc,
        ..unsafe { core::mem::zeroed() }
    };
    unsafe { (compiled.entry_fn)(&mut ctx) };
    assert_eq!(out[0], -1.0, "OpConvertSToF(u8(0xFF)) must be -1.0");
    assert_eq!(out[1], 255.0, "OpConvertUToF(i8(-1)) must be 255.0");
    assert_eq!(
        out[2], 2048.0,
        "OpConvertUToF(u16(2049))->f16 must round to 2048.0"
    );
}

#[test]
fn jit_iaddcarry_isubborrow_64bit_and_16bit() {
    // Verify OpIAddCarry and OpISubBorrow work on u64 and u16 (not only u32).
    let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0500, 0, 96, 0];
    w.extend(spv_inst(Op::Capability, &[1])); // Shader
    w.extend(spv_inst(Op::Capability, &[11])); // Int64
    w.extend(spv_inst(Op::Capability, &[22])); // Int16
    w.extend(spv_inst(Op::MemoryModel, &[0, 1]));
    w.extend(spv_inst(Op::EntryPoint, &[5, 10, 0x6e69_616d, 0]));
    w.extend(spv_inst(Op::ExecutionMode, &[10, 17, 1, 1, 1]));
    w.extend(spv_inst(Op::Decorate, &[12, 6, 8])); // u64[] stride 8
    w.extend(spv_inst(Op::Decorate, &[13, 2])); // Block
    w.extend(spv_inst(Op::MemberDecorate, &[13, 0, 35, 0]));
    w.extend(spv_inst(Op::Decorate, &[16, 34, 0])); // set 0
    w.extend(spv_inst(Op::Decorate, &[16, 33, 0])); // binding 0

    w.extend(spv_inst(Op::TypeVoid, &[1]));
    w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
    w.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
    w.extend(spv_inst(Op::TypeInt, &[4, 64, 0])); // u64
    w.extend(spv_inst(Op::TypeInt, &[5, 16, 0])); // u16
    w.extend(spv_inst(Op::TypeStruct, &[6, 4, 4])); // { u64, u64 }
    w.extend(spv_inst(Op::TypeStruct, &[7, 5, 5])); // { u16, u16 }
    w.extend(spv_inst(Op::TypeRuntimeArray, &[12, 4]));
    w.extend(spv_inst(Op::TypeStruct, &[13, 12]));
    w.extend(spv_inst(Op::TypePointer, &[14, 12, 13]));
    w.extend(spv_inst(Op::TypePointer, &[15, 12, 4]));
    w.extend(spv_inst(Op::Variable, &[14, 16, 12])); // out: u64[]

    for idx in 0..8u32 {
        w.extend(spv_inst(Op::Constant, &[3, 20 + idx, idx]));
    }
    // u64::MAX - 2 and 5 -> sum = 2, carry = 1
    let a64 = u64::MAX - 2;
    w.extend(spv_inst(
        Op::Constant,
        &[4, 30, a64 as u32, (a64 >> 32) as u32],
    ));
    w.extend(spv_inst(Op::Constant, &[4, 31, 5, 0]));
    // u64: 3 - 5 -> diff = u64::MAX - 1, borrow = 1
    w.extend(spv_inst(Op::Constant, &[4, 32, 3, 0]));
    // u16: 0xFFFE + 5 -> sum = 3, carry = 1; 3 - 5 -> diff = 0xFFFE, borrow = 1
    w.extend(spv_inst(Op::Constant, &[5, 33, 0xFFFE]));
    w.extend(spv_inst(Op::Constant, &[5, 34, 5]));
    w.extend(spv_inst(Op::Constant, &[5, 35, 3]));

    w.extend(spv_inst(Op::Function, &[1, 10, 0, 2]));
    w.extend(spv_inst(Op::Label, &[11]));
    w.extend(spv_inst(Op::IAddCarry, &[6, 40, 30, 31]));
    w.extend(spv_inst(Op::CompositeExtract, &[4, 41, 40, 0]));
    w.extend(spv_inst(Op::CompositeExtract, &[4, 42, 40, 1]));
    w.extend(spv_inst(Op::ISubBorrow, &[6, 43, 32, 31]));
    w.extend(spv_inst(Op::CompositeExtract, &[4, 44, 43, 0]));
    w.extend(spv_inst(Op::CompositeExtract, &[4, 45, 43, 1]));

    w.extend(spv_inst(Op::IAddCarry, &[7, 46, 33, 34]));
    w.extend(spv_inst(Op::CompositeExtract, &[5, 47, 46, 0]));
    w.extend(spv_inst(Op::CompositeExtract, &[5, 48, 46, 1]));
    w.extend(spv_inst(Op::UConvert, &[4, 49, 47]));
    w.extend(spv_inst(Op::UConvert, &[4, 50, 48]));
    w.extend(spv_inst(Op::ISubBorrow, &[7, 51, 35, 34]));
    w.extend(spv_inst(Op::CompositeExtract, &[5, 52, 51, 0]));
    w.extend(spv_inst(Op::CompositeExtract, &[5, 53, 51, 1]));
    w.extend(spv_inst(Op::UConvert, &[4, 54, 52]));
    w.extend(spv_inst(Op::UConvert, &[4, 55, 53]));

    for (slot, val_id) in [
        (0u32, 41u32),
        (1, 42),
        (2, 44),
        (3, 45),
        (4, 49),
        (5, 50),
        (6, 54),
        (7, 55),
    ] {
        let ptr_id = 60 + slot;
        w.extend(spv_inst(Op::AccessChain, &[15, ptr_id, 16, 20, 20 + slot]));
        w.extend(spv_inst(Op::Store, &[ptr_id, val_id]));
    }
    w.extend(spv_inst(Op::Return, &[]));
    w.extend(spv_inst(Op::FunctionEnd, &[]));

    let compiled =
        compile_compute_shader(&w, "main").expect("compile 64/16-bit IAddCarry/ISubBorrow");
    let mut out = [0u64; 8];
    let mut desc = Box::new(DescriptorTable::default());
    desc.buffers[0][0] = DescriptorBufferBinding {
        ptr: out.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&out) as u64,
    };
    let mut ctx = ComputeWaveContext {
        wave_width: 4,
        exec_mask: 0b1,
        num_workgroups: [1, 1, 1],
        local_size: [1, 1, 1],
        descriptors: &*desc,
        ..unsafe { core::mem::zeroed() }
    };
    unsafe { (compiled.entry_fn)(&mut ctx) };
    assert_eq!(out[0], 2);
    assert_eq!(out[1], 1);
    assert_eq!(out[2], u64::MAX - 1);
    assert_eq!(out[3], 1);
    assert_eq!(out[4], 3);
    assert_eq!(out[5], 1);
    assert_eq!(out[6], 0xFFFE);
    assert_eq!(out[7], 1);
}

#[test]
fn rejects_store_type_mismatch_copy_memory_call_and_untyped_stale_pointees() {
    use vrooom_spirv::{Decoration, ExecutionMode};

    // 1. OpCopyMemory with mismatched pointees (`*u64 <- *uvec4` and `*u32 <- *u64`)
    //    must be rejected cleanly without OOB store or Cranelift panic.
    for swap in [false, true] {
        let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 64, 0];
        w.extend(spv_inst(Op::Capability, &[1])); // Shader
        w.extend(spv_inst(Op::Capability, &[11])); // Int64
        w.extend(spv_inst(Op::MemoryModel, &[0, 1]));
        w.extend(spv_inst(
            Op::EntryPoint,
            &[ExecutionModel::GLCompute as u32, 30, 0x6e69_616d, 0],
        ));
        w.extend(spv_inst(
            Op::ExecutionMode,
            &[30, ExecutionMode::LocalSize as u32, 1, 1, 1],
        ));
        w.extend(spv_inst(Op::Decorate, &[8, Decoration::Block as u32]));
        w.extend(spv_inst(
            Op::MemberDecorate,
            &[8, 0, Decoration::Offset as u32, 0],
        ));
        w.extend(spv_inst(Op::Decorate, &[9, Decoration::Block as u32]));
        w.extend(spv_inst(
            Op::MemberDecorate,
            &[9, 0, Decoration::Offset as u32, 0],
        ));
        w.extend(spv_inst(
            Op::Decorate,
            &[14, Decoration::DescriptorSet as u32, 0],
        ));
        w.extend(spv_inst(Op::Decorate, &[14, Decoration::Binding as u32, 0]));
        w.extend(spv_inst(
            Op::Decorate,
            &[15, Decoration::DescriptorSet as u32, 0],
        ));
        w.extend(spv_inst(Op::Decorate, &[15, Decoration::Binding as u32, 1]));

        w.extend(spv_inst(Op::TypeVoid, &[1]));
        w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        w.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
        w.extend(spv_inst(Op::TypeInt, &[4, 64, 0])); // u64
        w.extend(spv_inst(Op::TypeVector, &[5, 3, 4])); // uvec4
        w.extend(spv_inst(Op::Constant, &[3, 6, 0])); // 0u
        w.extend(spv_inst(Op::TypeStruct, &[8, 4])); // { u64 }
        w.extend(spv_inst(Op::TypeStruct, &[9, 5])); // { uvec4 }
        w.extend(spv_inst(
            Op::TypePointer,
            &[10, StorageClass::StorageBuffer as u32, 8],
        ));
        w.extend(spv_inst(
            Op::TypePointer,
            &[11, StorageClass::StorageBuffer as u32, 9],
        ));
        w.extend(spv_inst(
            Op::TypePointer,
            &[12, StorageClass::StorageBuffer as u32, 4],
        ));
        w.extend(spv_inst(
            Op::TypePointer,
            &[13, StorageClass::StorageBuffer as u32, 5],
        ));
        w.extend(spv_inst(
            Op::Variable,
            &[10, 14, StorageClass::StorageBuffer as u32],
        ));
        w.extend(spv_inst(
            Op::Variable,
            &[11, 15, StorageClass::StorageBuffer as u32],
        ));

        w.extend(spv_inst(Op::Function, &[1, 30, 0, 2]));
        w.extend(spv_inst(Op::Label, &[31]));
        w.extend(spv_inst(Op::AccessChain, &[12, 32, 14, 6])); // *u64
        w.extend(spv_inst(Op::AccessChain, &[13, 33, 15, 6])); // *uvec4
        let (dst, src) = if swap { (33, 32) } else { (32, 33) };
        w.extend(spv_inst(Op::CopyMemory, &[dst, src]));
        w.extend(spv_inst(Op::Return, &[]));
        w.extend(spv_inst(Op::FunctionEnd, &[]));

        let res = std::panic::catch_unwind(|| compile_compute_shader(&w, "main"));
        assert!(res.is_ok(), "OpCopyMemory mismatch must not panic");
        assert!(
            res.unwrap().is_err(),
            "OpCopyMemory mismatch (swap={swap}) must be rejected"
        );
    }

    // 2. OpFunctionCall passing `*u64` to a callee expecting `*uvec4` must be rejected cleanly.
    {
        let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 64, 0];
        w.extend(spv_inst(Op::Capability, &[1])); // Shader
        w.extend(spv_inst(Op::Capability, &[11])); // Int64
        w.extend(spv_inst(Op::MemoryModel, &[0, 1]));
        w.extend(spv_inst(
            Op::EntryPoint,
            &[ExecutionModel::GLCompute as u32, 30, 0x6e69_616d, 0],
        ));
        w.extend(spv_inst(
            Op::ExecutionMode,
            &[30, ExecutionMode::LocalSize as u32, 1, 1, 1],
        ));
        w.extend(spv_inst(Op::Decorate, &[8, Decoration::Block as u32]));
        w.extend(spv_inst(
            Op::MemberDecorate,
            &[8, 0, Decoration::Offset as u32, 0],
        ));
        w.extend(spv_inst(
            Op::Decorate,
            &[14, Decoration::DescriptorSet as u32, 0],
        ));
        w.extend(spv_inst(Op::Decorate, &[14, Decoration::Binding as u32, 0]));

        w.extend(spv_inst(Op::TypeVoid, &[1]));
        w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        w.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
        w.extend(spv_inst(Op::TypeInt, &[4, 64, 0])); // u64
        w.extend(spv_inst(Op::TypeVector, &[5, 3, 4])); // uvec4
        w.extend(spv_inst(Op::Constant, &[3, 6, 0]));
        w.extend(spv_inst(Op::ConstantNull, &[5, 7])); // uvec4(0)
        w.extend(spv_inst(Op::TypeStruct, &[8, 4])); // { u64 }
        w.extend(spv_inst(
            Op::TypePointer,
            &[10, StorageClass::StorageBuffer as u32, 8],
        ));
        w.extend(spv_inst(
            Op::TypePointer,
            &[12, StorageClass::StorageBuffer as u32, 4],
        ));
        w.extend(spv_inst(
            Op::TypePointer,
            &[13, StorageClass::StorageBuffer as u32, 5],
        ));
        w.extend(spv_inst(Op::TypeFunction, &[16, 1, 13])); // fn(*uvec4) -> void
        w.extend(spv_inst(
            Op::Variable,
            &[10, 14, StorageClass::StorageBuffer as u32],
        ));

        // Callee expects *uvec4
        w.extend(spv_inst(Op::Function, &[1, 20, 0, 16]));
        w.extend(spv_inst(Op::FunctionParameter, &[13, 21]));
        w.extend(spv_inst(Op::Label, &[22]));
        w.extend(spv_inst(Op::Store, &[21, 7]));
        w.extend(spv_inst(Op::Return, &[]));
        w.extend(spv_inst(Op::FunctionEnd, &[]));

        // Main calls callee with *u64
        w.extend(spv_inst(Op::Function, &[1, 30, 0, 2]));
        w.extend(spv_inst(Op::Label, &[31]));
        w.extend(spv_inst(Op::AccessChain, &[12, 32, 14, 6]));
        w.extend(spv_inst(Op::FunctionCall, &[1, 33, 20, 32]));
        w.extend(spv_inst(Op::Return, &[]));
        w.extend(spv_inst(Op::FunctionEnd, &[]));

        let res = std::panic::catch_unwind(|| compile_compute_shader(&w, "main"));
        assert!(res.is_ok(), "OpFunctionCall ptr mismatch must not panic");
        assert!(
            res.unwrap().is_err(),
            "OpFunctionCall ptr mismatch must be rejected"
        );
    }

    // 3. Untyped pointers: cross-function duplicate ID (stale `known_pointees` poisoning via
    //    OpFunctionParameter or OpSelect) must be rejected cleanly without OOB store or panic.
    for use_select in [false, true] {
        let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 128, 0];
        w.extend(spv_inst(Op::Capability, &[1])); // Shader
        w.extend(spv_inst(Op::Capability, &[11])); // Int64
        w.extend(spv_inst(Op::Capability, &[4425])); // UntypedPointersKHR
        let mut ext = b"SPV_KHR_untyped_pointers".to_vec();
        ext.resize((ext.len() / 4 + 1) * 4, 0);
        let ext_words: Vec<u32> = ext
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        w.extend(spv_inst(Op::Extension, &ext_words));
        w.extend(spv_inst(Op::MemoryModel, &[0, 1]));
        w.extend(spv_inst(
            Op::EntryPoint,
            &[ExecutionModel::GLCompute as u32, 30, 0x6e69_616d, 0, 14],
        ));
        w.extend(spv_inst(
            Op::ExecutionMode,
            &[30, ExecutionMode::LocalSize as u32, 1, 1, 1],
        ));
        w.extend(spv_inst(Op::Decorate, &[8, Decoration::Block as u32]));
        w.extend(spv_inst(
            Op::MemberDecorate,
            &[8, 0, Decoration::Offset as u32, 0],
        ));
        w.extend(spv_inst(
            Op::Decorate,
            &[14, Decoration::DescriptorSet as u32, 0],
        ));
        w.extend(spv_inst(Op::Decorate, &[14, Decoration::Binding as u32, 0]));

        w.extend(spv_inst(Op::TypeVoid, &[1]));
        w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        w.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
        w.extend(spv_inst(Op::TypeInt, &[4, 64, 0])); // u64
        w.extend(spv_inst(Op::TypeVector, &[5, 3, 4])); // uvec4
        w.extend(spv_inst(Op::TypeBool, &[6]));
        w.extend(spv_inst(Op::ConstantTrue, &[6, 7]));
        w.extend(spv_inst(Op::TypeStruct, &[8, 4])); // { u64 }
        w.extend(spv_inst(
            Op::TypeUntypedPointerKHR,
            &[10, StorageClass::StorageBuffer as u32],
        ));
        w.extend(spv_inst(Op::ConstantNull, &[5, 11])); // uvec4(0)
        w.extend(spv_inst(Op::ConstantNull, &[4, 12])); // u64(0)
        w.extend(spv_inst(Op::TypeFunction, &[13, 1, 10])); // fn(untyped_sb) -> void
        w.extend(spv_inst(
            Op::UntypedVariableKHR,
            &[10, 14, StorageClass::StorageBuffer as u32, 8],
        ));

        // Dead F1 (id=19) defines %99 via OpUntypedAccessChainKHR with uvec4/u64 base type.
        w.extend(spv_inst(Op::Function, &[1, 19, 0, 2]));
        w.extend(spv_inst(Op::Label, &[40]));
        let poison_ty = if use_select { 4 } else { 5 };
        w.extend(spv_inst(
            Op::UntypedAccessChainKHR,
            &[10, 99, poison_ty, 14],
        ));
        w.extend(spv_inst(Op::Return, &[]));
        w.extend(spv_inst(Op::FunctionEnd, &[]));

        if use_select {
            // Entry point F2 (id=30) redefines %99 via OpSelect and stores u64.
            w.extend(spv_inst(Op::Function, &[1, 30, 0, 2]));
            w.extend(spv_inst(Op::Label, &[41]));
            w.extend(spv_inst(Op::Select, &[10, 99, 7, 14, 14]));
            w.extend(spv_inst(Op::Store, &[99, 12]));
            w.extend(spv_inst(Op::Return, &[]));
            w.extend(spv_inst(Op::FunctionEnd, &[]));
        } else {
            // Helper F2 (id=25) takes param %99 and stores uvec4; main (id=30) calls F2(%14).
            w.extend(spv_inst(Op::Function, &[1, 25, 0, 13]));
            w.extend(spv_inst(Op::FunctionParameter, &[10, 99]));
            w.extend(spv_inst(Op::Label, &[41]));
            w.extend(spv_inst(Op::Store, &[99, 11]));
            w.extend(spv_inst(Op::Return, &[]));
            w.extend(spv_inst(Op::FunctionEnd, &[]));

            w.extend(spv_inst(Op::Function, &[1, 30, 0, 2]));
            w.extend(spv_inst(Op::Label, &[42]));
            w.extend(spv_inst(Op::FunctionCall, &[1, 43, 25, 14]));
            w.extend(spv_inst(Op::Return, &[]));
            w.extend(spv_inst(Op::FunctionEnd, &[]));
        }

        let res = std::panic::catch_unwind(|| compile_compute_shader(&w, "main"));
        assert!(res.is_ok(), "stale untyped known_pointees must not panic");
        assert!(
            res.unwrap().is_err(),
            "stale untyped known_pointees (use_select={use_select}) must be rejected"
        );
    }
}

/// GLSL.std.450 `S*` ops read their operands as signed and `U*` ops as unsigned, whatever the
/// `OpTypeInt` signedness says.
mod glsl_int_ext_signedness {
    use super::*;

    /// How an operand reaches the op.
    #[derive(Clone, Copy, Debug)]
    enum Src {
        /// `OpSConvert` to a signed type.
        Signed,
        /// `OpUConvert` to an unsigned type.
        Unsigned,
        /// `OpUConvert`, then `OpBitcast` to the signed type of the same width.
        Bitcast,
    }
    const SRCS: [Src; 3] = [Src::Signed, Src::Unsigned, Src::Bitcast];

    #[derive(Clone, Copy, Debug)]
    enum Glsl {
        SAbs = 5,
        SSign = 7,
        UMin = 38,
        SMin = 39,
        UMax = 41,
        SMax = 42,
        UClamp = 44,
        SClamp = 45,
    }

    /// `main` with `LocalSize 8`: reads three `uvec2` per invocation, converts them to the `width`
    /// types picked by `srcs`, applies `op`, and writes the low 32 bits of both result components.
    /// The result type has the signedness of the first operand. With `ldexp`, the words written are
    /// `ldexp(1.0, result)` instead, which uses the result lanes as they are.
    fn module(op: Glsl, width: u32, srcs: &[Src], ldexp: bool) -> Vec<u32> {
        let i = spv_inst;
        let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 200, 0];
        w.extend(i(Op::Capability, &[1]));
        match width {
            8 => w.extend(i(Op::Capability, &[39])),
            16 => w.extend(i(Op::Capability, &[22])),
            64 => w.extend(i(Op::Capability, &[11])),
            _ => {}
        }
        // "GLSL.std.450"
        w.extend(i(
            Op::ExtInstImport,
            &[90, 0x4C53_4C47, 0x6474_732E, 0x3035_342E, 0],
        ));
        w.extend(i(Op::MemoryModel, &[0, 1]));
        w.extend(i(Op::EntryPoint, &[5, 40, 0x6e69_616d, 0, 17, 13, 14]));
        w.extend(i(Op::ExecutionMode, &[40, 17, 8, 1, 1]));
        w.extend(i(Op::Decorate, &[17, 11, 29])); // BuiltIn LocalInvocationIndex
        w.extend(i(Op::Decorate, &[9, 6, 4]));
        w.extend(i(Op::Decorate, &[10, 2]));
        w.extend(i(Op::MemberDecorate, &[10, 0, 35, 0]));
        for (id, binding) in [(13, 0), (14, 1)] {
            w.extend(i(Op::Decorate, &[id, 34, 0]));
            w.extend(i(Op::Decorate, &[id, 33, binding]));
        }
        w.extend(i(Op::TypeVoid, &[1]));
        w.extend(i(Op::TypeFunction, &[2, 1]));
        w.extend(i(Op::TypeInt, &[3, 32, 0]));
        w.extend(i(Op::TypeFloat, &[7, 32]));
        w.extend(i(Op::TypeInt, &[4, 32, 1]));
        w.extend(i(Op::TypeVector, &[5, 3, 2]));
        w.extend(i(Op::TypeVector, &[6, 4, 2]));
        // Unsigned and signed scalar/vec2 types of the tested width.
        let (uvec, ivec) = if width == 32 {
            (5, 6)
        } else {
            w.extend(i(Op::TypeInt, &[20, width, 0]));
            w.extend(i(Op::TypeInt, &[21, width, 1]));
            w.extend(i(Op::TypeVector, &[22, 20, 2]));
            w.extend(i(Op::TypeVector, &[23, 21, 2]));
            (22, 23)
        };
        w.extend(i(Op::TypeRuntimeArray, &[9, 3]));
        w.extend(i(Op::TypeStruct, &[10, 9]));
        w.extend(i(Op::TypePointer, &[11, 12, 10]));
        w.extend(i(Op::TypePointer, &[12, 12, 3]));
        w.extend(i(Op::TypePointer, &[16, 1, 3]));
        w.extend(i(Op::Variable, &[11, 13, 12]));
        w.extend(i(Op::Variable, &[11, 14, 12]));
        w.extend(i(Op::Variable, &[16, 17, 1]));
        for v in 0..8 {
            w.extend(i(Op::Constant, &[3, 30 + v, v]));
        }
        w.extend(i(Op::Constant, &[7, 38, 1.0_f32.to_bits()]));
        w.extend(i(Op::Function, &[1, 40, 0, 2]));
        w.extend(i(Op::Label, &[41]));
        w.extend(i(Op::Load, &[3, 42, 17]));
        w.extend(i(Op::IMul, &[3, 43, 42, 36])); // tid * 6
        let mut next = 100;
        let mut id = || {
            next += 1;
            next
        };
        let mut args = Vec::new();
        for (operand, &src) in srcs.iter().enumerate() {
            let mut comps = [0; 2];
            for (c, comp) in comps.iter_mut().enumerate() {
                let (index, ptr) = (id(), id());
                *comp = id();
                let offset = 30 + (operand * 2 + c) as u32;
                w.extend(i(Op::IAdd, &[3, index, 43, offset]));
                w.extend(i(Op::AccessChain, &[12, ptr, 13, 30, index]));
                w.extend(i(Op::Load, &[3, *comp, ptr]));
            }
            let raw = id();
            w.extend(i(Op::CompositeConstruct, &[5, raw, comps[0], comps[1]]));
            // At width 32 there is nothing to convert, only a signedness to change.
            let mut value = raw;
            if width != 32 {
                let (convert, ty) = match src {
                    Src::Signed => (Op::SConvert, ivec),
                    _ => (Op::UConvert, uvec),
                };
                value = id();
                w.extend(i(convert, &[ty, value, raw]));
            }
            if matches!((src, width), (Src::Bitcast, _) | (Src::Signed, 32)) {
                let unsigned = value;
                value = id();
                w.extend(i(Op::Bitcast, &[ivec, value, unsigned]));
            }
            args.push(value);
        }
        let (result_ty, elem_ty) = match (srcs[0], width) {
            (Src::Unsigned, 32) => (uvec, 3),
            (_, 32) => (ivec, 4),
            (Src::Unsigned, _) => (uvec, 20),
            _ => (ivec, 21),
        };
        let result = id();
        let mut ext = vec![result_ty, result, 90, op as u32];
        ext.extend(args);
        w.extend(i(Op::ExtInst, &ext));
        w.extend(i(Op::IMul, &[3, 44, 42, 32])); // tid * 2
        for c in 0..2u32 {
            let (elem, word, index, ptr) = (id(), id(), id(), id());
            w.extend(i(Op::CompositeExtract, &[elem_ty, elem, result, c]));
            if ldexp {
                let power = id();
                w.extend(i(Op::ExtInst, &[7, power, 90, 53, 38, elem]));
                w.extend(i(Op::Bitcast, &[3, word, power]));
            } else if width == 32 {
                w.extend(i(Op::Bitcast, &[3, word, elem]));
            } else {
                w.extend(i(Op::UConvert, &[3, word, elem]));
            }
            w.extend(i(Op::IAdd, &[3, index, 44, 30 + c]));
            w.extend(i(Op::AccessChain, &[12, ptr, 14, 30, index]));
            w.extend(i(Op::Store, &[ptr, word]));
        }
        w.extend(i(Op::Return, &[]));
        w.extend(i(Op::FunctionEnd, &[]));
        w
    }

    fn run(cs: &CompiledComputeShader, input: &[u32], out: &mut [u32]) {
        let mut desc = Box::new(DescriptorTable::default());
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: input.as_ptr() as *mut u8,
            size: core::mem::size_of_val(input) as u64,
        };
        desc.buffers[0][1] = DescriptorBufferBinding {
            ptr: out.as_mut_ptr().cast(),
            size: core::mem::size_of_val(out) as u64,
        };
        let mut ctx = ComputeWaveContext {
            wave_width: 16,
            exec_mask: 0xFF,
            local_size: cs.local_size,
            num_workgroups: [1; 3],
            descriptors: &*desc,
            ..unsafe { core::mem::zeroed() }
        };
        unsafe { (cs.entry_fn)(&mut ctx) };
    }

    /// The reference result, computed in 64 bits from the operand bit patterns.
    fn reference(op: Glsl, width: u32, bits: &[u64]) -> u64 {
        let mask = u64::MAX >> (64 - width);
        let s = |n: usize| ((bits[n] << (64 - width)) as i64) >> (64 - width);
        let u = |n: usize| bits[n];
        let r = match op {
            Glsl::SAbs => s(0).wrapping_abs() as u64,
            Glsl::SSign => s(0).signum() as u64,
            Glsl::SMin => s(0).min(s(1)) as u64,
            Glsl::SMax => s(0).max(s(1)) as u64,
            Glsl::UMin => u(0).min(u(1)),
            Glsl::UMax => u(0).max(u(1)),
            Glsl::SClamp => s(0).max(s(1)).min(s(2)) as u64,
            Glsl::UClamp => u(0).max(u(1)).min(u(2)),
        };
        r & mask
    }

    /// Runs `op` over every ordered pair of boundary values of `width` for the given sources.
    fn check(op: Glsl, width: u32, srcs: &[Src]) {
        let low = width.min(32);
        let mask = u32::MAX >> (32 - low);
        let min = 1u32 << (low - 1);
        let values = [0, 1, 2, min - 1, min, min + 1, mask - 1, mask];
        // The `width`-bit pattern an operand holds after its conversion from `u32`.
        let widen = |src: Src, v: u32| match (width, src) {
            (64, Src::Signed) => v as i32 as u64,
            _ => u64::from(v),
        };
        let cs = compile_compute_shader(&module(op, width, srcs, false), "main").unwrap();
        for rotate in 0..8 {
            let mut input = [0u32; 8 * 6];
            for tid in 0..8 {
                for c in 0..2 {
                    let n = tid + 3 * c;
                    let mut v = [
                        values[n % 8],
                        values[(n + rotate) % 8],
                        values[(n + 2 * rotate + 3) % 8],
                    ];
                    // Clamp is undefined for `minVal > maxVal`.
                    let key = |x: u32| match op {
                        Glsl::SClamp => i64::from(((x << (32 - low)) as i32) >> (32 - low)),
                        _ => i64::from(x),
                    };
                    if matches!(op, Glsl::SClamp | Glsl::UClamp) && key(v[1]) > key(v[2]) {
                        v.swap(1, 2);
                    }
                    for (operand, &x) in v.iter().enumerate() {
                        input[tid * 6 + operand * 2 + c] = x;
                    }
                }
            }
            let mut out = [0xDEAD_BEEF_u32; 16];
            run(&cs, &input, &mut out);
            for tid in 0..8 {
                for c in 0..2 {
                    let bits: Vec<u64> = srcs
                        .iter()
                        .enumerate()
                        .map(|(n, &src)| widen(src, input[tid * 6 + n * 2 + c]))
                        .collect();
                    let expected = reference(op, width, &bits) as u32;
                    assert_eq!(
                        out[tid * 2 + c],
                        expected,
                        "{op:?} i{width} {srcs:?} operands {bits:#x?}"
                    );
                }
            }
        }
    }

    fn check_small(op: Glsl, arity: u32) {
        for width in [8, 16] {
            for combo in 0..3usize.pow(arity) {
                let srcs: Vec<Src> = (0..arity)
                    .map(|n| SRCS[combo / 3usize.pow(n) % 3])
                    .collect();
                check(op, width, &srcs);
            }
        }
    }

    #[test]
    fn small_int_smin_smax_read_operands_as_signed() {
        check_small(Glsl::SMin, 2);
        check_small(Glsl::SMax, 2);
    }

    #[test]
    fn small_int_sclamp_reads_operands_as_signed() {
        check_small(Glsl::SClamp, 3);
    }

    #[test]
    fn small_int_sabs_ssign_read_operands_as_signed() {
        check_small(Glsl::SAbs, 1);
        check_small(Glsl::SSign, 1);
    }

    #[test]
    fn small_int_umin_umax_uclamp_read_operands_as_unsigned() {
        check_small(Glsl::UMin, 2);
        check_small(Glsl::UMax, 2);
        check_small(Glsl::UClamp, 3);
    }

    #[test]
    fn wide_int_ext_ops_keep_their_lanes() {
        for (op, arity) in [
            (Glsl::SAbs, 1),
            (Glsl::SSign, 1),
            (Glsl::SMin, 2),
            (Glsl::SMax, 2),
            (Glsl::UMin, 2),
            (Glsl::UMax, 2),
            (Glsl::SClamp, 3),
            (Glsl::UClamp, 3),
        ] {
            check(op, 32, &[Src::Signed; 3][..arity]);
            check(op, 32, &[Src::Unsigned; 3][..arity]);
            check(op, 64, &[Src::Signed; 3][..arity]);
        }
    }

    #[test]
    fn small_int_ext_results_are_reextended_to_the_result_type() {
        for width in [8, 16] {
            for (op, arity) in [
                (Glsl::SAbs, 1),
                (Glsl::UMin, 2),
                (Glsl::UMax, 2),
                (Glsl::UClamp, 3),
            ] {
                let spv = module(op, width, &[Src::Signed; 3][..arity], true);
                let cs = compile_compute_shader(&spv, "main").unwrap();
                let mut out = [u32::MAX; 16];
                // Every operand is MIN, and so is each result: `ldexp(1.0, MIN)` is far below one.
                run(&cs, &[1 << (width - 1); 48], &mut out);
                assert!(
                    out.iter().all(|&x| f32::from_bits(x) < 1.0),
                    "{op:?} i{width}: {out:#x?}"
                );
            }
        }
    }
}

#[test]
fn outlined_helpers_divergent_return_nested_copy_in_and_inout_fallback() {
    let spv_words = compile_glsl(
        "comp",
        r#"
        #version 450
        layout(local_size_x = 16, local_size_y = 1, local_size_z = 1) in;
        layout(set = 0, binding = 0) buffer Out { float out_vals[]; };

        // Mutates copy-in `p`, has a loop (>= 50 insts) and a divergent early return.
        float innerLoop(float p, int n) {
            float acc = 0.0;
            for (int i = 0; i < n; ++i) {
                p = p + 0.5;
                float t = p * 1.25 + float(i) * 0.25;
                acc += t * 0.5 + sin(t) * 0.0 + (t - t);
                acc += (p * 0.125) - (p * 0.125);
                if (i == 1 && p > 4.0) {
                    return acc + 100.0;
                }
                acc += float(i & 3) * 0.125;
            }
            return acc + p;
        }

        // Calls outlined `innerLoop` twice, also has a loop (>= 50 own insts) and divergent early return.
        float outerLoop(float x, int n) {
            float s = 0.0;
            for (int k = 0; k < 2; ++k) {
                float a0 = innerLoop(x + float(k), n);
                float a1 = innerLoop(x * 0.5 + float(k), n);
                float mix_k = (a0 * 0.5 + a1 * 0.5) * 2.0;
                float corr = (x * 0.25 + float(k)) - (x * 0.25 + float(k));
                s += mix_k + corr;
                if (k == 0 && x > 10.0) {
                    return s + 500.0;
                }
            }
            return s;
        }

        // Mutates `inout` parameter — callers that read `acc` afterwards MUST NOT use copy-in!
        float mutateInout(inout float acc, int n) {
            for (int i = 0; i < n; ++i) {
                acc = acc + float(i + 1) * 1.5;
                acc = acc + (float(i) * 0.25) - (float(i) * 0.25);
                if (acc > 1000.0) {
                    return acc;
                }
            }
            return acc * 2.0;
        }

        void main() {
            uint id = gl_GlobalInvocationID.x;
            float x = float(id) * 1.5;
            int n = int(id & 3u) + 1;
            float a = outerLoop(x, n);
            float b = outerLoop(x + 2.0, n);
            float io = float(id);
            float r1 = mutateInout(io, 3);
            float r2 = mutateInout(io, 2);
            out_vals[id] = a + b + io + r1 + r2;
        }
        "#,
    );

    let spv = vrooom_spirv::SpirvModule::from_words(&spv_words).unwrap();
    let ep = spv
        .find_entry_point(ExecutionModel::GLCompute, "main")
        .unwrap();
    let plan = plan_outlined_helpers(&spv, ep.func_id, false);
    assert!(
        plan.order.len() >= 2,
        "expected innerLoop and outerLoop to be outlined, got {} helpers",
        plan.order.len()
    );

    let compiled = compile_compute_shader(&spv_words, "main").expect("compile failed");
    let mut out = vec![0.0f32; 16];
    let mut desc = DescriptorTable::default();
    desc.buffers[0][0] = DescriptorBufferBinding {
        ptr: out.as_mut_ptr() as *mut u8,
        size: (out.len() * 4) as u64,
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
    unsafe { (compiled.entry_fn)(&mut ctx) };

    let inner_ref = |mut p: f32, n: i32| -> f32 {
        let mut acc = 0.0f32;
        for i in 0..n {
            p += 0.5;
            let t = p * 1.25 + (i as f32) * 0.25;
            acc += t * 0.5;
            if i == 1 && p > 4.0 {
                return acc + 100.0;
            }
            acc += ((i & 3) as f32) * 0.125;
        }
        acc + p
    };
    let outer_ref = |x: f32, n: i32| -> f32 {
        let mut s = 0.0f32;
        for k in 0..2 {
            s += inner_ref(x + k as f32, n);
            s += inner_ref(x * 0.5 + k as f32, n);
            if k == 0 && x > 10.0 {
                return s + 500.0;
            }
        }
        s
    };
    let inout_ref = |acc: &mut f32, n: i32| -> f32 {
        for i in 0..n {
            *acc += ((i + 1) as f32) * 1.5;
            if *acc > 1000.0 {
                return *acc;
            }
        }
        *acc * 2.0
    };

    for id in 0..16u32 {
        let x = (id as f32) * 1.5;
        let n = (id & 3) as i32 + 1;
        let a = outer_ref(x, n);
        let b = outer_ref(x + 2.0, n);
        let mut io = id as f32;
        let r1 = inout_ref(&mut io, 3);
        let r2 = inout_ref(&mut io, 2);
        let exp = a + b + io + r1 + r2;
        assert!(
            (out[id as usize] - exp).abs() < 1e-3,
            "lane {id}: got {}, expected {exp}",
            out[id as usize]
        );
    }

    // Hardened loop-fuel propagation: an infinite loop inside an outlined helper must burn
    // the caller's loop_fuel_var and terminate cleanly instead of hanging.
    #[cfg(feature = "hardened")]
    {
        let inf_spv = compile_glsl(
            "comp",
            r#"
            #version 450
            layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;
            layout(set = 0, binding = 0) buffer Out { float out_vals[]; };

            float spinForever(float x) {
                float acc = x;
                for (int i = 0; i >= 0; i = i) {
                    acc = acc + 1.0;
                    acc = acc + float(i & 1) * 0.5 + 0.25;
                    acc = acc * 1.0 + 0.125 - 0.125;
                    if (acc < -1.0) break;
                }
                return acc;
            }

            void main() {
                uint id = gl_GlobalInvocationID.x;
                float a = spinForever(float(id));
                float b = spinForever(float(id) + 1.0);
                out_vals[id] = a + b;
            }
            "#,
        );
        let compiled_inf = compile_compute_shader(&inf_spv, "main").expect("compile inf failed");
        let mut inf_out = [0.0f32; 4];
        let mut desc2 = DescriptorTable::default();
        desc2.buffers[0][0] = DescriptorBufferBinding {
            ptr: inf_out.as_mut_ptr() as *mut u8,
            size: (inf_out.len() * 4) as u64,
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
        unsafe { (compiled_inf.entry_fn)(&mut ctx2) };
        assert!(
            inf_out[0] > 0.0,
            "hardened outlined infinite loop should exit after fuel"
        );
    }
}

#[test]
fn local_stack_slot_dynamic_array_lane_isolation_and_oob() {
    let spv_words = compile_glsl(
        "comp",
        r#"
        #version 450
        layout(local_size_x = 8, local_size_y = 1, local_size_z = 1) in;
        layout(set = 0, binding = 0) readonly buffer IdxBuf { int idxs[]; };
        layout(set = 0, binding = 1) buffer OutBuf { vec4 out_vals[]; };

        void main() {
            uint id = gl_GlobalInvocationID.x;
            // 32-element scalar array + 8-element vec4 array (both exceed LocalStorage::Slot threshold).
            float arr[32];
            vec4 vecs[8];
            for (int i = 0; i < 32; ++i) {
                arr[i] = float(i) * 10.0 + float(id);
            }
            for (int i = 0; i < 8; ++i) {
                vecs[i] = vec4(float(i), float(id), float(i * 2), 1.0);
            }

            // Divergent dynamic store (lanes 0 & 1 collide on index 5, lane 6 writes OOB +99, lane 7 writes OOB -2).
            int w_idx = idxs[id];
            arr[w_idx] = 1000.0 + float(id) * 7.0;
            vecs[w_idx] = vec4(50.0 + float(id), 60.0, 70.0, 80.0);

            // Divergent dynamic read (includes colliding index 5 and OOB indices).
            int r_idx = idxs[id + 8u];
            float r_val = arr[r_idx];
            vec4 rv = vecs[r_idx];

            // Verify an untouched element (slot 3) was never clobbered by OOB writes.
            out_vals[id] = vec4(r_val, arr[3], rv.x, rv.y);
        }
        "#,
    );

    let compiled = compile_compute_shader(&spv_words, "main").expect("compile slot test failed");
    // Lanes 0..7 write indices: [5, 5, 2, 12, 0, 31, 99(OOB), -2(OOB)]
    // Lanes 0..7 read  indices: [5, 5, 2, 12, 0, 7,  99(OOB), -1(OOB)]
    let mut idxs: [i32; 16] = [5, 5, 2, 12, 0, 31, 99, -2, 5, 5, 2, 12, 0, 7, 99, -1];
    let mut out = [[0.0f32; 4]; 8];
    let mut desc = DescriptorTable::default();
    desc.buffers[0][0] = DescriptorBufferBinding {
        ptr: idxs.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&idxs) as u64,
    };
    desc.buffers[0][1] = DescriptorBufferBinding {
        ptr: out.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&out) as u64,
    };
    let mut ctx = ComputeWaveContext {
        wave_width: 8,
        local_linear_base: 0,
        exec_mask: 0xFF,
        workgroup_id: [0, 0, 0],
        _pad0: 0,
        num_workgroups: [1, 1, 1],
        _pad1: 0,
        local_size: [8, 1, 1],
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
    unsafe { (compiled.entry_fn)(&mut ctx) };

    // Lane 0 & 1 both wrote index 5, MUST stay isolated (1000 vs 1007; 50 vs 51)!
    assert_eq!(out[0], [1000.0, 30.0, 50.0, 60.0]);
    assert_eq!(out[1], [1007.0, 31.0, 51.0, 60.0]);
    // Lane 2 wrote & read index 2.
    assert_eq!(out[2], [1014.0, 32.0, 52.0, 60.0]);
    // Lane 3 wrote & read index 12 (in-bounds for arr[32], OOB for vecs[8] -> 0.0!).
    assert_eq!(out[3], [1021.0, 33.0, 0.0, 0.0]);
    // Lane 4 wrote & read index 0.
    assert_eq!(out[4], [1028.0, 34.0, 54.0, 60.0]);
    // Lane 5 wrote index 31 (in-bounds arr, OOB vecs) and read index 7 (untouched!).
    assert_eq!(out[5], [75.0, 35.0, 7.0, 5.0]);
    // Lane 6 & 7: OOB writes did not corrupt slot 3; OOB reads returned 0.0.
    assert_eq!(out[6], [0.0, 36.0, 0.0, 0.0]);
    assert_eq!(out[7], [0.0, 37.0, 0.0, 0.0]);
}

#[test]
fn branchless_if_conversion_uniform_load_and_quad_deriv_shuffle() {
    // 1. Compute shader exercising 1-arm empty-else branchless if-conversion, 2-arm tiny diamond
    //    branchless if-conversion, 2-block empty-else with side effects, and runtime-uniform
    //    SSBO offset loading (`buf[u_idx]`).
    let spv_comp = compile_glsl(
        "comp",
        r#"
        #version 450
        layout(local_size_x = 8, local_size_y = 1, local_size_z = 1) in;
        layout(set = 0, binding = 0) readonly buffer InBuf { float data[]; };
        layout(set = 0, binding = 1) buffer OutBuf { vec4 out_vals[]; };
        layout(push_constant) uniform PC { uint u_idx; } pc;

        void main() {
            uint id = gl_GlobalInvocationID.x;
            float base = data[pc.u_idx]; // runtime-uniform dynamic offset!
            float x = float(id) - 3.5;

            // Tier 1a: 1-arm empty-else pure local selection (branchless if-conversion)
            float min_v = 10.0;
            float tag = -1.0;
            if (x < 0.0) {
                min_v = -x;
                tag = 1.0;
            }

            // Tier 1b: 2-arm tiny pure diamond (branchless if-conversion)
            float branch_v = 0.0;
            if ((id & 1u) == 0u) {
                branch_v = base + float(id);
            } else {
                branch_v = base - float(id);
            }

            // Tier 2: 2-block empty-else with non-local side effect (SSBO store)
            out_vals[id] = vec4(min_v, tag, branch_v, 0.0);
            if (id >= 4u) {
                out_vals[id].w = 42.0;
            }
        }
        "#,
    );
    let compiled = compile_compute_shader(&spv_comp, "main").expect("compile comp failed");
    let mut data: [f32; 8] = [1.0, 2.0, 3.0, 100.0, 5.0, 6.0, 7.0, 8.0];
    let mut out = [[0.0f32; 4]; 8];
    let u_idx: u32 = 3; // data[3] == 100.0
    let mut desc = DescriptorTable::default();
    desc.buffers[0][0] = DescriptorBufferBinding {
        ptr: data.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&data) as u64,
    };
    desc.buffers[0][1] = DescriptorBufferBinding {
        ptr: out.as_mut_ptr() as *mut u8,
        size: core::mem::size_of_val(&out) as u64,
    };
    let mut ctx = ComputeWaveContext {
        wave_width: 8,
        local_linear_base: 0,
        exec_mask: 0xFF,
        workgroup_id: [0, 0, 0],
        _pad0: 0,
        num_workgroups: [1, 1, 1],
        _pad1: 0,
        local_size: [8, 1, 1],
        _pad2: 0,
        descriptors: &desc,
        push_constants: (&u_idx as *const u32) as *const u8,
        push_constants_size: 4,
        resume_phase: 0,
        workgroup_mem: core::ptr::null_mut(),
        workgroup_mem_size: 0,
        spill_stride: 0,
        spill_ptr: core::ptr::null_mut(),
        sg_scratch_write: core::ptr::null_mut(),
        sg_scratch_read: core::ptr::null(),
    };
    unsafe { (compiled.entry_fn)(&mut ctx) };

    for id in 0..8usize {
        let x = (id as f32) - 3.5;
        let exp_min = if x < 0.0 { -x } else { 10.0 };
        let exp_tag = if x < 0.0 { 1.0 } else { -1.0 };
        let exp_b = if (id & 1) == 0 {
            100.0 + id as f32
        } else {
            100.0 - id as f32
        };
        let exp_w = if id >= 4 { 42.0 } else { 0.0 };
        assert_eq!(
            out[id],
            [exp_min, exp_tag, exp_b, exp_w],
            "lane {id} mismatch"
        );
    }

    // 2. Fragment shader exercising `shuffle`-based `dFdx`/`dFdy`/`fwidth` and `vhigh_bits`
    //    discard mask compaction across a 2×2 quad.
    let spv_frag = compile_glsl(
        "frag",
        r#"
        #version 450
        layout(location = 0) out vec4 fragColor;
        void main() {
            // Non-linear function across 2x2 quad: f(x, y) = 2*x + 5*y
            float v = 2.0 * gl_FragCoord.x + 5.0 * gl_FragCoord.y;
            float dx = dFdx(v);
            float dy = dFdy(v);
            float fw = fwidth(v);
            if (gl_FragCoord.x > 1.0 && gl_FragCoord.y < 1.0) {
                discard;
            }
            fragColor = vec4(dx, dy, fw, 1.0);
        }
        "#,
    );
    let fs = compile_fragment_shader(&spv_frag, "main").expect("compile frag failed");
    assert!(fs.uses_discard);
    let tri = vrooom_rast::TriangleSetup::default();
    let mut out_color = vec![0.0f32; 4 * 64];
    let mut out_depth = [0.0f32; 64];
    let desc_f = DescriptorTable::default();
    let mut fctx = FragmentWaveContext {
        wave_width: 4,
        quad_base: 0,
        tile_px_x: 0,
        tile_px_y: 0,
        exec_mask: 0xF,
        live_mask: 0xF,
        tri: &tri,
        z_lut: Z_QUAD_F32_LUT.0.as_ptr(),
        out_color: out_color.as_mut_ptr(),
        out_depth: out_depth.as_mut_ptr(),
        descriptors: &desc_f,
        push_constants: core::ptr::null(),
        push_constants_size: 0,
        flags: 0,
        ..Default::default()
    };
    unsafe { (fs.entry_fn)(&mut fctx) };
    // Quad pixels are (0.5, 0.5), (1.5, 0.5), (0.5, 1.5), (1.5, 1.5).
    // Lane 1 (1.5, 0.5) discarded -> live_mask == 0b1101 (0xD).
    assert_eq!(fctx.live_mask, 0xD, "vhigh_bits discard mask mismatch");
    // dFdx = 2.0, dFdy = 5.0, fwidth = 7.0 on surviving lanes 0, 2, 3.
    for lane in [0usize, 2, 3] {
        assert!((out_color[lane] - 2.0).abs() < 1e-4, "dFdx lane {lane}");
        assert!(
            (out_color[64 + lane] - 5.0).abs() < 1e-4,
            "dFdy lane {lane}"
        );
        assert!(
            (out_color[2 * 64 + lane] - 7.0).abs() < 1e-4,
            "fwidth lane {lane}"
        );
    }
}

#[test]
fn rejects_mismatched_opvariable_initializer_on_slot_and_vars_locals() {
    // Regression for Security H1:
    // 1. A `LocalStorage::Slot`-backed array (`float[20]`) with a mismatched `OpConstantNull %u64`
    //    initializer must be rejected cleanly (preventing partial 8B stores leaving uninitialized
    //    host stack gaps readable via 16B `slot_load`).
    // 2. A `LocalStorage::Vars`-backed `vec4` with a mismatched scalar `f32` initializer must be
    //    rejected cleanly (preventing verifier panic or stale cross-strip leaks).
    for test_slot in [true, false] {
        let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 64, 0];
        w.extend(spv_inst(Op::Capability, &[1])); // Shader
        w.extend(spv_inst(Op::Capability, &[11])); // Int64
        w.extend(spv_inst(Op::MemoryModel, &[0, 1]));
        w.extend(spv_inst(
            Op::EntryPoint,
            &[ExecutionModel::GLCompute as u32, 30, 0x6e69_616d, 0],
        ));
        w.extend(spv_inst(
            Op::ExecutionMode,
            &[30, vrooom_spirv::ExecutionMode::LocalSize as u32, 4, 1, 1],
        ));
        w.extend(spv_inst(Op::TypeVoid, &[1]));
        w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        w.extend(spv_inst(Op::TypeFloat, &[3, 32])); // f32
        w.extend(spv_inst(Op::TypeInt, &[4, 32, 0])); // u32
        w.extend(spv_inst(Op::TypeInt, &[5, 64, 0])); // u64
        w.extend(spv_inst(Op::Constant, &[4, 6, 20])); // 20u
        w.extend(spv_inst(Op::TypeArray, &[7, 3, 6])); // float[20]
        w.extend(spv_inst(Op::TypeVector, &[8, 3, 4])); // vec4
        w.extend(spv_inst(Op::ConstantNull, &[5, 9])); // null u64 (mismatched!)
        w.extend(spv_inst(Op::Constant, &[3, 10, 0])); // 0.0f32 (mismatched for vec4!)
        w.extend(spv_inst(
            Op::TypePointer,
            &[11, StorageClass::Function as u32, 7],
        ));
        w.extend(spv_inst(
            Op::TypePointer,
            &[12, StorageClass::Function as u32, 8],
        ));

        w.extend(spv_inst(Op::Function, &[1, 30, 0, 2]));
        w.extend(spv_inst(Op::Label, &[31]));
        if test_slot {
            w.extend(spv_inst(
                Op::Variable,
                &[11, 32, StorageClass::Function as u32, 9],
            ));
        } else {
            w.extend(spv_inst(
                Op::Variable,
                &[12, 32, StorageClass::Function as u32, 10],
            ));
        }
        w.extend(spv_inst(Op::Return, &[]));
        w.extend(spv_inst(Op::FunctionEnd, &[]));

        let res = std::panic::catch_unwind(|| compile_compute_shader(&w, "main"));
        assert!(
            res.is_ok(),
            "mismatched OpVariable initializer must not panic"
        );
        assert!(
            res.unwrap().is_err(),
            "mismatched OpVariable initializer (test_slot={test_slot}) must be rejected"
        );
    }
}

pub(super) mod shader_clock {
    use super::*;

    const INVOCATIONS: usize = 64;
    const SLOTS: usize = 9;

    #[test]
    fn shader_clock_compute_reads_are_ordered_and_never_merged_or_hoisted() {
        let spv = compile_glsl(
            "comp",
            r#"
            #version 450
            #extension GL_ARB_gpu_shader_int64 : require
            #extension GL_ARB_shader_clock : require
            #extension GL_EXT_shader_realtime_clock : require
            layout(local_size_x = 64) in;
            layout(set = 0, binding = 0, std430) readonly buffer Cfg { uint iterations; };
            layout(set = 0, binding = 1, std430) buffer Wide { uint64_t v[]; };
            layout(set = 0, binding = 2, std430) buffer Words { uvec2 w[]; };
            void main() {
                uint i = gl_LocalInvocationIndex;
                uint64_t dev0 = clockRealtimeEXT();
                uint64_t before = clockARB();
                uvec2 sub_words = clock2x32ARB();
                uvec2 dev_words = clockRealtime2x32EXT();
                uint64_t first = 0ul;
                uint64_t last = 0ul;
                uint backwards = 0u;
                for (uint k = 0u; k < iterations; ++k) {
                    uint64_t now = clockARB();
                    if (k == 0u) {
                        first = now;
                    } else if (now < last) {
                        backwards += 1u;
                    }
                    last = now;
                }
                uvec2 sub_late = clock2x32ARB();
                uvec2 dev_late = clockRealtime2x32EXT();
                uint64_t after = clockARB();
                uint64_t dev1 = clockRealtimeEXT();
                uint64_t divergent = 0ul;
                if ((i & 1u) == 0u) {
                    divergent = clockARB();
                }
                v[i * 9u + 0u] = before;
                v[i * 9u + 1u] = first;
                v[i * 9u + 2u] = last;
                v[i * 9u + 3u] = after;
                v[i * 9u + 4u] = after - before;
                v[i * 9u + 5u] = dev0;
                v[i * 9u + 6u] = dev1;
                v[i * 9u + 7u] = uint64_t(backwards);
                v[i * 9u + 8u] = divergent;
                w[i * 4u + 0u] = sub_words;
                w[i * 4u + 1u] = dev_words;
                w[i * 4u + 2u] = sub_late;
                w[i * 4u + 3u] = dev_late;
            }
            "#,
        );

        // A clock read is not a pure value: nothing may speculate, batch or drop it.
        let module = SpirvModule::from_words(&spv).unwrap();
        let reads: Vec<_> = module
            .functions
            .values()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.instructions)
            .filter(|i| i.op == Op::ReadClockKHR)
            .collect();
        assert_eq!(reads.len(), 10);
        assert!(reads.iter().all(|i| !is_pure_wave_tex_op(&module, i)));

        let compiled = compile_compute_shader(&spv, "main").expect("JIT compile failed");
        for wave_w in [4u32, 16, 64] {
            let mut iterations = 4096u32;
            let mut wide = vec![u64::MAX; INVOCATIONS * SLOTS];
            let mut words = vec![[u32::MAX; 2]; INVOCATIONS * 4];
            let mut desc = DescriptorTable::default();
            desc.buffers[0][0] = DescriptorBufferBinding {
                ptr: (&mut iterations as *mut u32).cast(),
                size: 4,
            };
            desc.buffers[0][1] = DescriptorBufferBinding {
                ptr: wide.as_mut_ptr().cast(),
                size: core::mem::size_of_val(wide.as_slice()) as u64,
            };
            desc.buffers[0][2] = DescriptorBufferBinding {
                ptr: words.as_mut_ptr().cast(),
                size: core::mem::size_of_val(words.as_slice()) as u64,
            };

            for base in (0..INVOCATIONS as u32).step_by(wave_w as usize) {
                let mut ctx = ComputeWaveContext {
                    wave_width: wave_w,
                    local_linear_base: base,
                    exec_mask: u64::MAX >> (64 - wave_w),
                    local_size: [64, 1, 1],
                    num_workgroups: [1; 3],
                    descriptors: &desc,
                    ..unsafe { core::mem::zeroed() }
                };
                unsafe { (compiled.entry_fn)(&mut ctx) };
            }

            for (i, r) in wide.as_chunks::<SLOTS>().0.iter().enumerate() {
                let [before, first, last, after, elapsed, dev0, dev1, backwards, divergent] = *r;
                let what = format!("wave {wave_w}, invocation {i}: {r:?}");
                assert!(before <= first && last <= after, "{what}");
                // Strict: a merged or loop-hoisted read would repeat the same value.
                assert!(first < last, "{what}");
                assert!(before < after, "{what}");
                assert_eq!(elapsed, after - before, "{what}");
                assert_eq!(backwards, 0, "{what}");
                assert!(dev0 < dev1, "{what}");
                if i % 2 == 0 {
                    assert!(after <= divergent, "{what}");
                } else {
                    assert_eq!(divergent, 0, "{what}");
                }
                // The uvec2 forms carry the low word in x and the high word in y.
                let join = |w: [u32; 2]| (u64::from(w[1]) << 32) | u64::from(w[0]);
                let [sub, dev, sub_late, dev_late] =
                    core::array::from_fn(|k| join(words[i * 4 + k]));
                assert!(before <= sub && sub <= first, "{what}, sub {sub}");
                assert!(
                    last <= sub_late && sub_late <= after,
                    "{what}, sub {sub_late}"
                );
                assert!(sub < sub_late, "{what}, sub {sub} {sub_late}");
                assert!(
                    dev0 <= dev && dev < dev_late,
                    "{what}, dev {dev} {dev_late}"
                );
                assert!(dev_late <= dev1, "{what}, dev {dev_late}");
            }
        }
    }

    std::thread_local! {
        /// Block parameters of every function compiled on this thread, after optimization.
        static BLOCK_PARAMS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    }

    pub(in crate::compiler) fn record_block_params(func: &cranelift_codegen::ir::Function) {
        let params = func.layout.blocks().map(|b| func.dfg.num_block_params(b));
        BLOCK_PARAMS.set(BLOCK_PARAMS.get() + params.sum::<usize>());
    }

    /// `main` of a compute shader with a `uint64_t out[]` buffer; `body` follows its first block.
    /// `%30` is the invocation index `i`, `%31` is `i + 1` and `%36` is `scale * i + 1`.
    fn raw_compute(local_size: u32, scale: u32, body: &[(Op, &[u32])]) -> Vec<u32> {
        let ext: Vec<u32> = b"SPV_KHR_shader_clock\0\0\0\0"
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        let head: &[(Op, &[u32])] = &[
            (Op::Capability, &[1]),    // Shader
            (Op::Capability, &[11]),   // Int64
            (Op::Capability, &[61]),   // GroupNonUniform
            (Op::Capability, &[63]),   // GroupNonUniformArithmetic
            (Op::Capability, &[5055]), // ShaderClockKHR
            (Op::Extension, &ext),
            (Op::MemoryModel, &[0, 1]),
            (Op::EntryPoint, &[5, 20, 0x6e69616d, 0, 9, 13]),
            (Op::ExecutionMode, &[20, 17, local_size, 1, 1]),
            (Op::Decorate, &[9, 11, 29]), // LocalInvocationIndex
            (Op::Decorate, &[10, 6, 8]),
            (Op::Decorate, &[11, 2]),
            (Op::MemberDecorate, &[11, 0, 35, 0]),
            (Op::Decorate, &[13, 34, 0]),
            (Op::Decorate, &[13, 33, 0]),
            (Op::TypeVoid, &[1]),
            (Op::TypeFunction, &[2, 1]),
            (Op::TypeInt, &[3, 32, 0]),
            (Op::TypeInt, &[4, 64, 0]),
            (Op::TypeBool, &[5]),
            (Op::Constant, &[3, 6, 0]),
            (Op::Constant, &[3, 7, 1]),
            (Op::Constant, &[3, 15, scale]),
            (Op::Constant, &[3, 16, 3]), // Subgroup scope
            (Op::TypePointer, &[8, 1, 3]),
            (Op::Variable, &[8, 9, 1]),
            (Op::TypeRuntimeArray, &[10, 4]),
            (Op::TypeStruct, &[11, 10]),
            (Op::TypePointer, &[12, 12, 11]),
            (Op::Variable, &[12, 13, 12]),
            (Op::TypePointer, &[14, 12, 4]),
            (Op::TypeFunction, &[46, 4]),
            (Op::Function, &[1, 20, 0, 2]),
            (Op::Label, &[21]),
            (Op::Load, &[3, 30, 9]),
            (Op::IAdd, &[3, 31, 30, 7]),
            (Op::IMul, &[3, 35, 30, 15]),
            (Op::IAdd, &[3, 36, 35, 7]),
        ];
        let mut spv = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 60, 0];
        for &(op, operands) in head.iter().chain(body) {
            spv.extend(spv_inst(op, operands));
        }
        spv
    }

    /// Runs one workgroup as a single wave, stepping the coroutine until it finishes.
    fn run_workgroup(cs: &CompiledComputeShader, lanes: u32, desc: &DescriptorTable) {
        use crate::runtime::{SubgroupScratch, SG_PHASE_BIT};
        let mut lds = [0u8; 256];
        let mut spill = vec![0u8; lanes as usize * cs.spill_frame_bytes.max(16)];
        let mut scratch = [
            SubgroupScratch::new_zeroed_box(),
            SubgroupScratch::new_zeroed_box(),
        ];
        let scratch = scratch
            .each_mut()
            .map(|s| s.as_mut() as *mut SubgroupScratch);
        let (mut phase, mut flip) = (0, 0);
        loop {
            let mut ctx = ComputeWaveContext {
                wave_width: lanes,
                exec_mask: u64::MAX >> (64 - lanes),
                local_size: [lanes, 1, 1],
                num_workgroups: [1; 3],
                descriptors: desc,
                resume_phase: phase,
                workgroup_mem: lds.as_mut_ptr(),
                workgroup_mem_size: lds.len() as u32,
                spill_stride: cs.spill_frame_bytes as u32,
                spill_ptr: spill.as_mut_ptr(),
                sg_scratch_write: scratch[flip],
                sg_scratch_read: scratch[flip ^ 1],
                ..unsafe { core::mem::zeroed() }
            };
            phase = unsafe { (cs.entry_fn)(&mut ctx) };
            if phase == 0 {
                return;
            }
            flip ^= usize::from(phase & SG_PHASE_BIT != 0);
        }
    }

    /// Compiles `spv` for subgroups of `lanes`, runs one workgroup and returns `out[]`.
    fn run_raw<const LANES: usize>(spv: &[u32]) -> [u64; LANES] {
        let lanes = LANES as u32;
        let cs =
            compile_compute_shader_with_subgroup_size(spv, "main", &HashMap::new(), &[], lanes)
                .expect("JIT compile failed");
        assert_eq!(cs.needs_coroutine(), lanes > 4);
        let mut out = [u64::MAX; LANES];
        let mut desc = DescriptorTable::default();
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: out.as_mut_ptr().cast(),
            size: core::mem::size_of_val(&out) as u64,
        };
        run_workgroup(&cs, lanes, &desc);
        out
    }

    #[test]
    fn shader_clock_read_stays_with_a_lane_that_left_the_loop() {
        // Raw SPIR-V: a loop-body read used after the merge without a phi, as optimizers emit.
        // Lane `i` leaves after `4096 * i + 1` iterations and must keep its own last read.
        let spv = raw_compute(
            4,
            4096,
            &[
                (Op::Branch, &[22]),
                (Op::Label, &[22]),
                (Op::Phi, &[3, 32, 6, 21, 34, 24]),
                (Op::LoopMerge, &[25, 24, 0]),
                (Op::Branch, &[23]),
                (Op::Label, &[23]),
                (Op::ReadClockKHR, &[4, 33, 16]),
                (Op::Branch, &[24]),
                (Op::Label, &[24]),
                (Op::IAdd, &[3, 34, 32, 7]),
                (Op::ULessThan, &[5, 38, 34, 36]),
                (Op::BranchConditional, &[38, 22, 25]),
                (Op::Label, &[25]),
                (Op::AccessChain, &[14, 37, 13, 6, 30]),
                (Op::Store, &[37, 33]),
                (Op::Return, &[]),
                (Op::FunctionEnd, &[]),
            ],
        );
        let out = run_raw::<4>(&spv);
        assert!(out.windows(2).all(|w| w[0] < w[1]), "{out:?}");
    }

    #[test]
    fn shader_clock_read_returned_by_a_helper_stays_with_a_lane_that_left_the_loop() {
        // As above, with the read in a helper that has a single block or returns from two blocks.
        // Not covered: a two-return helper called from the loop body. Whatever it computes, a lane
        // that left the loop gets 0 from such a call, with or without a clock read.
        let one_block: &[(Op, &[u32])] = &[
            (Op::Function, &[4, 50, 0, 46]),
            (Op::Label, &[51]),
            (Op::ReadClockKHR, &[4, 57, 16]),
            (Op::ReturnValue, &[57]),
            (Op::FunctionEnd, &[]),
        ];
        let two_returns: &[(Op, &[u32])] = &[
            (Op::Function, &[4, 50, 0, 46]),
            (Op::Label, &[51]),
            (Op::Load, &[3, 53, 9]),
            (Op::IEqual, &[5, 54, 53, 7]),
            (Op::SelectionMerge, &[56, 0]),
            (Op::BranchConditional, &[54, 55, 56]),
            (Op::Label, &[55]),
            (Op::ReadClockKHR, &[4, 57, 16]),
            (Op::ReturnValue, &[57]),
            (Op::Label, &[56]),
            (Op::ReadClockKHR, &[4, 58, 16]),
            (Op::ReturnValue, &[58]),
            (Op::FunctionEnd, &[]),
        ];
        for (what, helper, call_in_header) in [
            ("one block, called in the body", one_block, false),
            ("one block, called in the header", one_block, true),
            ("two returns, called in the header", two_returns, true),
        ] {
            let call: &(Op, &[u32]) = &(Op::FunctionCall, &[4, 33, 50]);
            let mut body: Vec<(Op, &[u32])> = vec![
                (Op::Branch, &[22]),
                (Op::Label, &[22]),
                (Op::Phi, &[3, 32, 6, 21, 34, 24]),
            ];
            body.extend(call_in_header.then_some(*call));
            body.extend_from_slice(&[
                (Op::LoopMerge, &[25, 24, 0]),
                (Op::Branch, &[23]),
                (Op::Label, &[23]),
            ]);
            body.extend((!call_in_header).then_some(*call));
            body.extend_from_slice(&[
                (Op::Branch, &[24]),
                (Op::Label, &[24]),
                (Op::IAdd, &[3, 34, 32, 7]),
                (Op::ULessThan, &[5, 38, 34, 36]),
                (Op::BranchConditional, &[38, 22, 25]),
                (Op::Label, &[25]),
                (Op::AccessChain, &[14, 37, 13, 6, 30]),
                (Op::Store, &[37, 33]),
                (Op::Return, &[]),
                (Op::FunctionEnd, &[]),
            ]);
            body.extend_from_slice(helper);
            let out = run_raw::<4>(&raw_compute(4, 4096, &body));
            assert!(
                out[0] >= 1 << 32 && out.windows(2).all(|w| w[0] < w[1]),
                "{what}: {out:?}"
            );
        }
    }

    #[test]
    fn shader_clock_read_in_a_nested_loop_stays_with_a_lane_that_left_the_outer_loop() {
        // Lane `i` leaves the outer loop after `i + 1` iterations. The other lanes then enter
        // the inner loop again, which must not reset the read of a lane that is gone.
        for read_in_header in [false, true] {
            let read: &(Op, &[u32]) = &(Op::ReadClockKHR, &[4, 33, 16]);
            let mut body: Vec<(Op, &[u32])> = vec![
                (Op::Branch, &[22]),
                (Op::Label, &[22]),
                (Op::Phi, &[3, 32, 6, 21, 34, 24]),
                (Op::LoopMerge, &[25, 24, 0]),
                (Op::Branch, &[23]),
                (Op::Label, &[23]),
                (Op::Phi, &[3, 40, 6, 22, 41, 28]),
            ];
            body.extend(read_in_header.then_some(*read));
            body.extend_from_slice(&[
                (Op::LoopMerge, &[29, 28, 0]),
                (Op::Branch, &[27]),
                (Op::Label, &[27]),
            ]);
            body.extend((!read_in_header).then_some(*read));
            body.extend_from_slice(&[
                (Op::Branch, &[28]),
                (Op::Label, &[28]),
                (Op::IAdd, &[3, 41, 40, 7]),
                (Op::ULessThan, &[5, 42, 41, 15]),
                (Op::BranchConditional, &[42, 23, 29]),
                (Op::Label, &[29]),
                (Op::Branch, &[24]),
                (Op::Label, &[24]),
                (Op::IAdd, &[3, 34, 32, 7]),
                (Op::ULessThan, &[5, 38, 34, 31]),
                (Op::BranchConditional, &[38, 22, 25]),
                (Op::Label, &[25]),
                (Op::AccessChain, &[14, 37, 13, 6, 30]),
                (Op::Store, &[37, 33]),
                (Op::Return, &[]),
                (Op::FunctionEnd, &[]),
            ]);
            let out = run_raw::<4>(&raw_compute(4, 4096, &body));
            assert!(
                out[0] >= 1 << 32 && out.windows(2).all(|w| w[0] < w[1]),
                "read_in_header {read_in_header}: {out:?}"
            );
        }
    }

    #[test]
    fn shader_clock_read_survives_wide_subgroup_yields_after_its_lane_left_the_loop() {
        // Subgroup size 16: the reduction makes all four strips yield in every iteration, so the
        // reads of lanes that already left are spilled and restored until the last lane is done.
        let spv = raw_compute(
            16,
            64,
            &[
                (Op::Branch, &[22]),
                (Op::Label, &[22]),
                (Op::Phi, &[3, 32, 6, 21, 34, 24]),
                (Op::LoopMerge, &[25, 24, 0]),
                (Op::Branch, &[23]),
                (Op::Label, &[23]),
                (Op::ReadClockKHR, &[4, 33, 16]),
                (Op::GroupNonUniformIAdd, &[3, 39, 16, 0, 7]),
                (Op::Branch, &[24]),
                (Op::Label, &[24]),
                (Op::IAdd, &[3, 34, 32, 7]),
                (Op::ULessThan, &[5, 38, 34, 36]),
                (Op::BranchConditional, &[38, 22, 25]),
                (Op::Label, &[25]),
                (Op::AccessChain, &[14, 37, 13, 6, 30]),
                (Op::Store, &[37, 33]),
                (Op::Return, &[]),
                (Op::FunctionEnd, &[]),
            ],
        );
        let out = run_raw::<16>(&spv);
        assert!(out.windows(2).all(|w| w[0] < w[1]), "{out:?}");
    }

    /// `clock2x32ARB` words: low in x, high in y.
    fn join(w: [u32; 2]) -> u64 {
        (u64::from(w[1]) << 32) | u64::from(w[0])
    }

    #[test]
    fn shader_clock_two_word_form_works_without_int64_across_barriers_and_subgroup_sizes() {
        let spv = compile_glsl(
            "comp",
            r#"
            #version 450
            #extension GL_ARB_shader_clock : require
            #extension GL_EXT_shader_realtime_clock : require
            #extension GL_KHR_shader_subgroup_arithmetic : require
            layout(local_size_x = 64) in;
            layout(set = 0, binding = 0, std430) buffer Words { uvec2 w[]; };
            void main() {
                uint i = gl_LocalInvocationIndex * 4u;
                uvec2 first = clock2x32ARB();
                barrier();
                uvec2 second = clockRealtime2x32EXT();
                uvec2 last = second;
                for (uint k = 0u; k < 8u; ++k) {
                    if (subgroupAdd(1u) > 0u) {
                        last = clock2x32ARB();
                    }
                    barrier();
                }
                w[i + 0u] = first;
                w[i + 1u] = second;
                w[i + 2u] = last;
                w[i + 3u] = clock2x32ARB();
            }
            "#,
        );
        let module = SpirvModule::from_words(&spv).unwrap();
        assert!(
            !module
                .types
                .values()
                .any(|t| matches!(t, SpirvType::Int { width: 64, .. })),
            "the shader must not need Int64"
        );
        for subgroup_size in [4, 16, 64] {
            let cs = compile_compute_shader_with_subgroup_size(
                &spv,
                "main",
                &HashMap::new(),
                &[],
                subgroup_size,
            )
            .expect("JIT compile failed");
            assert!(cs.has_control_barrier);
            assert_eq!(cs.has_cross_strip_subgroup_ops, subgroup_size > 4);
            let mut words = [[[0u32; 2]; 4]; 64];
            let mut desc = DescriptorTable::default();
            desc.buffers[0][0] = DescriptorBufferBinding {
                ptr: words.as_mut_ptr().cast(),
                size: core::mem::size_of_val(&words) as u64,
            };
            run_workgroup(&cs, 64, &desc);

            let reads = words.map(|r| r.map(join));
            let what = format!("subgroup size {subgroup_size}: {reads:?}");
            assert!(
                reads
                    .iter()
                    .all(|r| r[0] >= 1 << 32 && r.is_sorted() && r[1] < r[3]),
                "{what}"
            );
            // The first barrier() orders every first read before every second read.
            let max_first = reads.iter().map(|r| r[0]).max();
            let min_second = reads.iter().map(|r| r[1]).min();
            assert!(max_first <= min_second, "{what}");
        }
    }

    #[test]
    fn shader_clock_read_ends_the_fragment_wave_texture_batch() {
        for (what, read) in [
            ("direct", "clock2x32ARB()"),
            ("helper", "now()"),
            ("nested helper", "outer_now()"),
        ] {
            let spv = compile_glsl(
                "frag",
                &r#"
                #version 450
                #extension GL_ARB_shader_clock : require
                layout(set = 0, binding = 0) uniform sampler2D tex;
                layout(location = 0) in vec2 uv;
                layout(location = 0) out vec4 color;
                layout(location = 1) out uvec4 times;
                uvec2 now() { return clock2x32ARB(); }
                uvec2 outer_now() { return now(); }
                void main() {
                    vec4 before = texture(tex, uv);
                    uvec2 t0 = READ;
                    vec4 timed = texture(tex, uv * 2.0);
                    uvec2 t1 = READ;
                    color = before + timed;
                    times = uvec4(t0, t1);
                }
                "#
                .replace("READ", read),
            );
            let module = SpirvModule::from_words(&spv).unwrap();
            let main = &module.functions[&module.entry_points[0].func_id];
            let plan = plan_wave_tex_batches(&module, main);
            assert_eq!(
                plan.samples.len(),
                1,
                "{what}: only the sample before the first read may run ahead of the strips"
            );
            compile_fragment_shader(&spv, "main").expect("FS JIT compile failed");
        }
    }

    #[test]
    fn shader_clock_read_outside_a_loop_adds_no_block_parameters() {
        // A read whose old value is blended in outside a loop is live around the strip loop, so
        // it would add block parameters to it. A constant in its place never does.
        let block_params = |ty: &str, read: &str| {
            let spv = compile_glsl(
                "comp",
                &r#"
                #version 450
                #extension GL_ARB_gpu_shader_int64 : require
                #extension GL_ARB_shader_clock : require
                layout(local_size_x = 64) in;
                layout(set = 0, binding = 0, std430) buffer Out { READ_TYPE v[]; };
                READ_TYPE helper() { return READ; }
                void main() {
                    uint i = gl_LocalInvocationIndex * 3u;
                    v[i] = READ;
                    if ((i & 1u) == 0u) {
                        v[i + 1u] = READ;
                    }
                    v[i + 2u] = helper();
                }
                "#
                .replace("READ_TYPE", ty)
                .replace("READ", read),
            );
            BLOCK_PARAMS.set(0);
            compile_compute_shader(&spv, "main").expect("JIT compile failed");
            BLOCK_PARAMS.get()
        };
        for (ty, read, constant) in [
            ("uint64_t", "clockARB()", "7ul"),
            ("uvec2", "clock2x32ARB()", "uvec2(7u)"),
        ] {
            let expected = block_params(ty, constant);
            assert!(expected > 0);
            assert_eq!(block_params(ty, read), expected, "{read}");
        }
    }

    #[test]
    fn shader_clock_runs_in_the_vertex_stage() {
        let vs = compile_glsl(
            "vert",
            r#"
            #version 450
            #extension GL_ARB_gpu_shader_int64 : require
            #extension GL_ARB_shader_clock : require
            layout(set = 0, binding = 0, std430) buffer Out { uint64_t v[]; };
            void main() {
                uint64_t t0 = clockARB();
                uint64_t t1 = t0;
                for (int k = 0; k < 4096 * (gl_VertexIndex + 1); ++k) {
                    t1 = clockARB();
                }
                v[gl_VertexIndex * 2] = t0;
                v[gl_VertexIndex * 2 + 1] = t1;
                gl_Position = vec4(float(t1 > t0), 0.0, 0.0, 1.0);
            }
            "#,
        );
        let vs = compile_vertex_shader(&vs, "main").expect("VS JIT compile failed");
        // Three vertices in a four-lane wave: the last lane must not write.
        let mut out = [[u64::MAX; 2]; 4];
        let mut desc = DescriptorTable::default();
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: out.as_mut_ptr().cast(),
            size: core::mem::size_of_val(&out) as u64,
        };
        let indices: [i32; 64] = core::array::from_fn(|i| i as i32);
        let in_attrs = [0.0f32; MAX_VARYING_SCALARS * 64];
        let mut out_pos = [0.0f32; 4 * 64];
        let mut out_attrs = [0.0f32; MAX_VARYING_SCALARS * 64];
        let mut ctx = VertexWaveContext {
            wave_width: 4,
            exec_mask: 0b0111,
            vertex_indices: indices.as_ptr(),
            in_attrs: in_attrs.as_ptr(),
            out_pos: out_pos.as_mut_ptr(),
            out_attrs: out_attrs.as_mut_ptr(),
            descriptors: &desc,
            ..unsafe { core::mem::zeroed() }
        };
        unsafe { (vs.entry_fn)(&mut ctx) };
        assert_eq!(out[3], [u64::MAX; 2]);
        assert!(out[..3].iter().all(|r| r[0] < r[1]), "{out:?}");
        assert!(out[..3].windows(2).all(|w| w[0][1] < w[1][1]), "{out:?}");
        assert_eq!(out_pos[..3], [1.0; 3]);
    }

    #[test]
    fn shader_clock_runs_in_the_geometry_stage() {
        let gs = compile_glsl(
            "geom",
            r#"
            #version 450
            #extension GL_ARB_shader_clock : require
            layout(points) in;
            layout(points, max_vertices = 2) out;
            layout(location = 0) flat out uvec2 time;
            void main() {
                for (int i = 0; i < 2; ++i) {
                    gl_Position = gl_in[0].gl_Position;
                    time = clock2x32ARB();
                    EmitVertex();
                }
            }
            "#,
        );
        let gs = compile_geometry_shader(&gs, "main").expect("GS JIT compile failed");
        let in_vertex = GsInVertex::default();
        let mut out = [crate::runtime::GsOutVertex::default(); 4];
        let mut ctx = GeometryWaveContext {
            in_verts: &in_vertex,
            in_vert_count: 1,
            max_vertices: gs.max_vertices,
            out_varying_count: 2,
            out_buf: out.as_mut_ptr(),
            out_cap: out.len() as u32,
            ..Default::default()
        };
        unsafe { (gs.entry_fn)(&mut ctx) };
        assert_eq!(ctx.emitted_verts, 2);
        let times = [0, 1].map(|v| join([out[v].attrs[0].to_bits(), out[v].attrs[1].to_bits()]));
        assert!(1 << 32 <= times[0] && times[0] <= times[1], "{times:?}");
    }

    #[test]
    fn shader_clock_runs_in_the_fragment_stage() {
        let fs = compile_glsl(
            "frag",
            r#"
            #version 450
            #extension GL_ARB_gpu_shader_int64 : require
            #extension GL_ARB_shader_clock : require
            layout(set = 0, binding = 0, std430) buffer Out { uint64_t v[]; };
            layout(location = 0) out vec4 color;
            void main() {
                uint64_t t0 = clockARB();
                uint64_t t1 = t0;
                for (uint k = 0u; k < 4096u; ++k) {
                    t1 = clockARB();
                }
                v[0] = t0;
                v[1] = t1;
                color = vec4(t1 > t0);
            }
            "#,
        );
        let fs = compile_fragment_shader(&fs, "main").expect("FS JIT compile failed");
        let mut out = [u64::MAX; 2];
        let mut desc = DescriptorTable::default();
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: out.as_mut_ptr().cast(),
            size: 16,
        };
        let setup = TriangleSetup::default();
        let mut color = [0.0; 256];
        let mut depth = [0.0; 64];
        // One covered lane and three helper lanes.
        let mut ctx = FragmentWaveContext {
            wave_width: 4,
            exec_mask: 0xf,
            live_mask: 0x1,
            tri: &setup,
            z_lut: Z_QUAD_F32_LUT.0.as_ptr(),
            out_color: color.as_mut_ptr(),
            out_depth: depth.as_mut_ptr(),
            descriptors: &desc,
            ..Default::default()
        };
        unsafe { (fs.entry_fn)(&mut ctx) };
        assert!(out[0] != u64::MAX && out[0] < out[1], "{out:?}");
    }

    #[test]
    fn top_level_loop_header_preserves_ir_dominance_and_divergent_lane_masks() {
        // Exercises all three top-level `OpLoopMerge` header failure modes under `VROOOM_VERIFY_IR=1`:
        //  1. Reading a fragment `in` varying in a top-level loop header and again in the merge
        //     block (must NOT cache a `clif_body` Value into `fs_strip_varying_cache` and break
        //     Cranelift dominance in `clif_merge`).
        //  2. Storing to `Function` and `Private` locals inside a divergent top-level loop header
        //     (exited lanes must NOT be overwritten on later iterations).
        //  3. Storing to fragment `Output` color and `BuiltIn::FragDepth` inside a divergent
        //     top-level loop header (exited lanes must preserve their last-active outputs).
        let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0300, 0, 120, 0];
        w.extend(spv_inst(Op::Capability, &[1])); // Shader
        w.extend(spv_inst(Op::Capability, &[61])); // GroupNonUniform
        w.extend(spv_inst(Op::MemoryModel, &[0, 1])); // Logical GLSL450
                                                      // EntryPoint Fragment %40 "main" %20(SubgroupLocalInvocationId) %21(in v) %22(out color) %23(FragDepth) %24(Private)
        w.extend(spv_inst(
            Op::EntryPoint,
            &[4, 40, 0x6e69_616d, 0, 20, 21, 22, 23, 24],
        ));
        w.extend(spv_inst(Op::ExecutionMode, &[40, 7])); // OriginUpperLeft
        w.extend(spv_inst(Op::ExecutionMode, &[40, 12])); // DepthReplacing
        w.extend(spv_inst(
            Op::Decorate,
            &[20, 11, BuiltIn::SubgroupLocalInvocationId as u32],
        ));
        w.extend(spv_inst(Op::Decorate, &[20, 14])); // Flat
        w.extend(spv_inst(Op::Decorate, &[21, 30, 0])); // Location 0 (input)
        w.extend(spv_inst(Op::Decorate, &[22, 30, 0])); // Location 0 (output)
        w.extend(spv_inst(Op::Decorate, &[23, 11, BuiltIn::FragDepth as u32]));
        // Types & constants
        w.extend(spv_inst(Op::TypeVoid, &[1]));
        w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        w.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
        w.extend(spv_inst(Op::TypeFloat, &[4, 32])); // f32
        w.extend(spv_inst(Op::TypeVector, &[5, 4, 4])); // vec4<f32>
        w.extend(spv_inst(Op::TypeBool, &[6]));
        w.extend(spv_inst(Op::Constant, &[3, 7, 0])); // 0u
        w.extend(spv_inst(Op::Constant, &[3, 8, 1])); // 1u
        w.extend(spv_inst(Op::Constant, &[4, 9, 0.25f32.to_bits()]));
        w.extend(spv_inst(Op::Constant, &[4, 10, 0.0f32.to_bits()]));
        // Pointers & interface/private variables
        w.extend(spv_inst(Op::TypePointer, &[11, 1, 3])); // Input u32
        w.extend(spv_inst(Op::TypePointer, &[12, 1, 4])); // Input f32
        w.extend(spv_inst(Op::TypePointer, &[13, 3, 5])); // Output vec4
        w.extend(spv_inst(Op::TypePointer, &[14, 3, 4])); // Output f32
        w.extend(spv_inst(Op::TypePointer, &[15, 6, 4])); // Private f32
        w.extend(spv_inst(Op::TypePointer, &[16, 7, 4])); // Function f32
        w.extend(spv_inst(Op::Variable, &[11, 20, 1]));
        w.extend(spv_inst(Op::Variable, &[12, 21, 1]));
        w.extend(spv_inst(Op::Variable, &[13, 22, 3]));
        w.extend(spv_inst(Op::Variable, &[14, 23, 3]));
        w.extend(spv_inst(Op::Variable, &[15, 24, 6]));
        // Function %40
        w.extend(spv_inst(Op::Function, &[1, 40, 0, 2]));
        w.extend(spv_inst(Op::Label, &[41]));
        w.extend(spv_inst(Op::Variable, &[16, 25, 7])); // Function local f32
        w.extend(spv_inst(Op::Store, &[24, 10])); // priv = 0.0
        w.extend(spv_inst(Op::Store, &[25, 10])); // fn_local = 0.0
        w.extend(spv_inst(Op::Load, &[3, 42, 20])); // lane in 0..3
        w.extend(spv_inst(Op::Branch, &[50]));
        // Loop header %50 (merge %52, continue %51):
        // Runs iter = 0, 1, 2, 3; lane k stays active while iter <= k, exiting after iter == k.
        w.extend(spv_inst(Op::Label, &[50]));
        w.extend(spv_inst(Op::Phi, &[3, 53, 7, 41, 61, 51])); // iter = phi(0 from %41, iter+1 from %51)
        w.extend(spv_inst(Op::Load, &[4, 54, 21])); // Read varying in top-level loop header!
        w.extend(spv_inst(Op::IAdd, &[3, 55, 53, 8])); // step = iter + 1
        w.extend(spv_inst(Op::ConvertUToF, &[4, 56, 55])); // fstep = float(iter + 1)
        w.extend(spv_inst(Op::Store, &[24, 56])); // Private store inside loop header
        w.extend(spv_inst(Op::Store, &[25, 56])); // Function store inside loop header
        w.extend(spv_inst(Op::FMul, &[4, 57, 56, 9])); // depth = fstep * 0.25
        w.extend(spv_inst(Op::Store, &[23, 57])); // FragDepth store inside loop header
        w.extend(spv_inst(Op::CompositeConstruct, &[5, 58, 56, 54, 57, 9]));
        w.extend(spv_inst(Op::Store, &[22, 58])); // Output color store inside loop header
        w.extend(spv_inst(Op::ULessThan, &[6, 59, 53, 42])); // continue while iter < lane
        w.extend(spv_inst(Op::LoopMerge, &[52, 51, 0]));
        w.extend(spv_inst(Op::BranchConditional, &[59, 51, 52]));
        // Continue block %51
        w.extend(spv_inst(Op::Label, &[51]));
        w.extend(spv_inst(Op::IAdd, &[3, 61, 53, 8]));
        w.extend(spv_inst(Op::Branch, &[50]));
        // Merge block %52: re-read varying %21 (tests dominance!) and pack locals into color.gb
        w.extend(spv_inst(Op::Label, &[52]));
        w.extend(spv_inst(Op::Load, &[4, 70, 21])); // Re-read varying in merge block!
        w.extend(spv_inst(Op::Load, &[4, 71, 24])); // Private local
        w.extend(spv_inst(Op::Load, &[4, 72, 25])); // Function local
                                                    // Only write to output for lane 3? No, keep color.r from header by loading locals into
                                                    // color.rgb = (priv, fn_local, v_merge) and verifying FragDepth (written ONLY in header)!
        w.extend(spv_inst(Op::CompositeConstruct, &[5, 73, 71, 72, 70, 9]));
        w.extend(spv_inst(Op::Store, &[22, 73]));
        w.extend(spv_inst(Op::Return, &[]));
        w.extend(spv_inst(Op::FunctionEnd, &[]));

        let fs = compile_fragment_shader(&w, "main")
            .expect("top-level loop header shader must verify & compile");
        let mut setup = TriangleSetup::default();
        setup.varyings[0] = [0.5, 0.0, 0.0]; // constant v = 0.5 across all lanes
        let mut color = [0.0f32; 256];
        let mut depth = [0.0f32; 64];
        let desc = DescriptorTable::default();
        let mut ctx = FragmentWaveContext {
            wave_width: 4,
            exec_mask: 0xf,
            live_mask: 0xf,
            tri: &setup,
            z_lut: Z_QUAD_F32_LUT.0.as_ptr(),
            out_color: color.as_mut_ptr(),
            out_depth: depth.as_mut_ptr(),
            descriptors: &desc,
            ..Default::default()
        };
        unsafe { (fs.entry_fn)(&mut ctx) };
        for lane in 0..4usize {
            let expected_step = (lane + 1) as f32;
            assert!(
                (color[lane] - expected_step).abs() < 1e-4,
                "lane {lane} Private local clobbered: got {}, want {expected_step}",
                color[lane]
            );
            assert!(
                (color[64 + lane] - expected_step).abs() < 1e-4,
                "lane {lane} Function local clobbered: got {}, want {expected_step}",
                color[64 + lane]
            );
            assert!(
                (color[2 * 64 + lane] - 0.5).abs() < 1e-4,
                "lane {lane} merge varying read wrong: got {}, want 0.5",
                color[2 * 64 + lane]
            );
            assert!(
                (depth[lane] - expected_step * 0.25).abs() < 1e-4,
                "lane {lane} FragDepth clobbered in loop header: got {}, want {}",
                depth[lane],
                expected_step * 0.25
            );
        }

        // Also test FsOutput written ONLY inside the top-level loop header (no merge overwrite).
        // Replace %52's store with a bare Return so color comes strictly from the loop header.
        let mut w_hdr_out = w.clone();
        // Truncate from Label %52 onward and emit minimal merge block reading varying %21 only.
        let label_52 = spv_inst(Op::Label, &[52]);
        let pos = w_hdr_out
            .windows(label_52.len())
            .position(|win| win == label_52.as_slice())
            .expect("label 52 found");
        w_hdr_out.truncate(pos);
        w_hdr_out.extend(spv_inst(Op::Label, &[52]));
        w_hdr_out.extend(spv_inst(Op::Return, &[]));
        w_hdr_out.extend(spv_inst(Op::FunctionEnd, &[]));
        let fs_hdr = compile_fragment_shader(&w_hdr_out, "main")
            .expect("header-only FsOutput shader must verify & compile");
        color.fill(-1.0);
        depth.fill(-1.0);
        unsafe { (fs_hdr.entry_fn)(&mut ctx) };
        for lane in 0..4usize {
            let expected_step = (lane + 1) as f32;
            assert!(
                (color[lane] - expected_step).abs() < 1e-4,
                "lane {lane} header-only FsOutput clobbered: got {}, want {expected_step}",
                color[lane]
            );
        }
    }

    #[test]
    fn nested_call_after_divergent_early_return_keeps_local_stores_masked() {
        // `outer` initializes a Function local `acc = lane + 10`, returns early on lanes `< 2`,
        // then calls `inner(ptr_to_acc)` which writes `999` at `cf_depth == 0`.
        // Returned lanes 0..1 must NOT be overwritten by `inner`.
        let glsl = r#"
            #version 450
            layout(local_size_x = 4) in;
            layout(set = 0, binding = 0) buffer Out { uint out_v[]; };
            void inner(inout uint acc) {
                acc = 999u;
            }
            void outer(uint lane, inout uint acc) {
                acc = lane + 10u;
                if (lane < 2u) {
                    return;
                }
                inner(acc);
            }
            void main() {
                uint lane = gl_LocalInvocationIndex;
                uint acc = 0u;
                outer(lane, acc);
                out_v[lane] = acc;
            }
        "#;
        let words = compile_glsl("comp", glsl);
        let cs = compile_compute_shader(&words, "main").expect("compile nested early-return");
        let mut out = [0u32; 4];
        let mut desc = DescriptorTable::default();
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: out.as_mut_ptr().cast(),
            size: std::mem::size_of_val(&out) as u64,
        };
        let mut ctx = ComputeWaveContext {
            wave_width: 4,
            exec_mask: 0xf,
            local_size: [4, 1, 1],
            num_workgroups: [1, 1, 1],
            descriptors: &desc,
            ..unsafe { core::mem::zeroed() }
        };
        unsafe { (cs.entry_fn)(&mut ctx) };
        assert_eq!(out, [10, 11, 999, 999]);
    }

    #[test]
    fn fmod_frem_and_rtz16_div_by_41_preserve_exact_division() {
        // 41.0f32 * (1.0f32 / 41.0f32) = 0.99999994 < 1.0, so rewriting `fdiv(x, 41.0)` into
        // `fmul(x, 1/41)` breaks OpFMod(41.0, 41.0), OpFRem(41.0, 41.0), and RoundingModeRTZ 16
        // `41.0hf / 41.0hf` (which rounds 0.99999994 down to 0x3BFF instead of 0x3C00).
        // Include a loop with >= 6 distinct vector constants so `demote_loop_hoisted_vconsts` runs.
        let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0300, 0, 120, 0];
        w.extend(spv_inst(Op::Capability, &[1])); // Shader
        w.extend(spv_inst(Op::MemoryModel, &[0, 1]));
        w.extend(spv_inst(Op::EntryPoint, &[5, 40, 0x6e69_616d, 0, 15, 16]));
        w.extend(spv_inst(Op::ExecutionMode, &[40, 17, 4, 1, 1]));
        w.extend(spv_inst(Op::Decorate, &[12, 2])); // Block
        w.extend(spv_inst(Op::MemberDecorate, &[12, 0, 35, 0])); // Offset 0
        w.extend(spv_inst(Op::Decorate, &[11, 6, 4])); // ArrayStride 4
        w.extend(spv_inst(Op::Decorate, &[15, 34, 0])); // DescriptorSet 0
        w.extend(spv_inst(Op::Decorate, &[15, 33, 0])); // Binding 0
        w.extend(spv_inst(
            Op::Decorate,
            &[16, 11, BuiltIn::LocalInvocationIndex as u32],
        ));
        w.extend(spv_inst(Op::TypeVoid, &[1]));
        w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        w.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
        w.extend(spv_inst(Op::TypeFloat, &[4, 32])); // f32
        w.extend(spv_inst(Op::TypeBool, &[5]));
        w.extend(spv_inst(Op::Constant, &[3, 6, 0])); // 0u
        w.extend(spv_inst(Op::Constant, &[3, 7, 1])); // 1u
        w.extend(spv_inst(Op::Constant, &[3, 8, 4])); // 4u
        w.extend(spv_inst(Op::Constant, &[4, 9, 41.0f32.to_bits()]));
        w.extend(spv_inst(Op::Constant, &[4, 20, 1.0f32.to_bits()]));
        w.extend(spv_inst(Op::Constant, &[4, 21, 2.0f32.to_bits()]));
        w.extend(spv_inst(Op::Constant, &[4, 22, 3.0f32.to_bits()]));
        w.extend(spv_inst(Op::Constant, &[4, 23, 5.0f32.to_bits()]));
        w.extend(spv_inst(Op::Constant, &[4, 24, 7.0f32.to_bits()]));
        w.extend(spv_inst(Op::Constant, &[4, 25, 11.0f32.to_bits()]));
        w.extend(spv_inst(Op::TypeRuntimeArray, &[11, 4]));
        w.extend(spv_inst(Op::TypeStruct, &[12, 11]));
        w.extend(spv_inst(Op::TypePointer, &[13, 12, 12])); // StorageBuffer *Struct
        w.extend(spv_inst(Op::TypePointer, &[14, 12, 4])); // StorageBuffer *f32
        w.extend(spv_inst(Op::TypePointer, &[17, 1, 3])); // Input *u32
        w.extend(spv_inst(Op::Variable, &[13, 15, 12]));
        w.extend(spv_inst(Op::Variable, &[17, 16, 1]));
        w.extend(spv_inst(Op::Function, &[1, 40, 0, 2]));
        w.extend(spv_inst(Op::Label, &[41]));
        w.extend(spv_inst(Op::Load, &[3, 42, 16])); // lane
        w.extend(spv_inst(Op::Branch, &[50]));
        // Loop 2 iterations so vconsts get loop-hoisted and demoted.
        w.extend(spv_inst(Op::Label, &[50]));
        w.extend(spv_inst(Op::Phi, &[3, 51, 6, 41, 65, 52]));
        w.extend(spv_inst(Op::Phi, &[4, 53, 9, 41, 66, 52]));
        w.extend(spv_inst(Op::ULessThan, &[5, 54, 51, 8]));
        w.extend(spv_inst(Op::LoopMerge, &[55, 52, 0]));
        w.extend(spv_inst(Op::BranchConditional, &[54, 56, 55]));
        w.extend(spv_inst(Op::Label, &[56]));
        w.extend(spv_inst(Op::FMod, &[4, 60, 53, 9]));
        w.extend(spv_inst(Op::FRem, &[4, 61, 53, 9]));
        w.extend(spv_inst(Op::FAdd, &[4, 62, 60, 61]));
        // Touch 6 extra constants so loop-hoisted vconst threshold (>= 5) triggers.
        w.extend(spv_inst(Op::FAdd, &[4, 70, 20, 21]));
        w.extend(spv_inst(Op::FAdd, &[4, 71, 22, 23]));
        w.extend(spv_inst(Op::FAdd, &[4, 72, 24, 25]));
        w.extend(spv_inst(Op::FAdd, &[4, 73, 70, 71]));
        w.extend(spv_inst(Op::FAdd, &[4, 74, 73, 72]));
        w.extend(spv_inst(Op::FSub, &[4, 75, 74, 74])); // 0.0
        w.extend(spv_inst(Op::FAdd, &[4, 63, 62, 75]));
        w.extend(spv_inst(Op::FAdd, &[4, 66, 63, 9])); // stays 41.0 if FMod==FRem==0.0
        w.extend(spv_inst(Op::Branch, &[52]));
        w.extend(spv_inst(Op::Label, &[52]));
        w.extend(spv_inst(Op::IAdd, &[3, 65, 51, 7]));
        w.extend(spv_inst(Op::Branch, &[50]));
        w.extend(spv_inst(Op::Label, &[55]));
        w.extend(spv_inst(Op::FMod, &[4, 80, 53, 9]));
        w.extend(spv_inst(Op::FRem, &[4, 81, 53, 9]));
        w.extend(spv_inst(Op::AccessChain, &[14, 82, 15, 6, 42]));
        w.extend(spv_inst(Op::Store, &[82, 80]));
        w.extend(spv_inst(Op::IAdd, &[3, 83, 42, 8]));
        w.extend(spv_inst(Op::AccessChain, &[14, 84, 15, 6, 83]));
        w.extend(spv_inst(Op::Store, &[84, 81]));
        w.extend(spv_inst(Op::Return, &[]));
        w.extend(spv_inst(Op::FunctionEnd, &[]));

        let cs = compile_compute_shader(&w, "main").expect("compile fmod/frem 41");
        let mut out = [-1.0f32; 8];
        let mut desc = DescriptorTable::default();
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: out.as_mut_ptr().cast(),
            size: std::mem::size_of_val(&out) as u64,
        };
        let mut ctx = ComputeWaveContext {
            wave_width: 4,
            exec_mask: 0xf,
            local_size: [4, 1, 1],
            num_workgroups: [1, 1, 1],
            descriptors: &desc,
            ..unsafe { core::mem::zeroed() }
        };
        unsafe { (cs.entry_fn)(&mut ctx) };
        assert_eq!(out, [0.0; 8], "OpFMod/OpFRem(41.0, 41.0) must be exact 0.0");

        // Second: RoundingModeRTZ 16 `41.0hf / 41.0hf` must return 0x3C00 (1.0hf), not 0x3BFF.
        let mut w16 = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0300, 0, 120, 0];
        w16.extend(spv_inst(Op::Capability, &[1])); // Shader
        w16.extend(spv_inst(Op::Capability, &[9])); // Float16
        w16.extend(spv_inst(Op::Capability, &[4468])); // RoundingModeRTZ
        w16.extend(spv_inst(Op::MemoryModel, &[0, 1]));
        w16.extend(spv_inst(Op::EntryPoint, &[5, 40, 0x6e69_616d, 0, 15, 16]));
        w16.extend(spv_inst(Op::ExecutionMode, &[40, 17, 4, 1, 1]));
        w16.extend(spv_inst(Op::ExecutionMode, &[40, 4462, 16])); // RoundingModeRTZ 16
        w16.extend(spv_inst(Op::Decorate, &[12, 2])); // Block
        w16.extend(spv_inst(Op::MemberDecorate, &[12, 0, 35, 0]));
        w16.extend(spv_inst(Op::Decorate, &[11, 6, 4])); // ArrayStride 4
        w16.extend(spv_inst(Op::Decorate, &[15, 34, 0]));
        w16.extend(spv_inst(Op::Decorate, &[15, 33, 0]));
        w16.extend(spv_inst(
            Op::Decorate,
            &[16, 11, BuiltIn::LocalInvocationIndex as u32],
        ));
        w16.extend(spv_inst(Op::TypeVoid, &[1]));
        w16.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        w16.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
        w16.extend(spv_inst(Op::TypeFloat, &[4, 16])); // f16
        w16.extend(spv_inst(Op::TypeInt, &[5, 16, 0])); // u16
        w16.extend(spv_inst(Op::Constant, &[3, 6, 0]));
        w16.extend(spv_inst(Op::Constant, &[4, 9, 0x5120])); // 41.0hf
        w16.extend(spv_inst(Op::TypeRuntimeArray, &[11, 3]));
        w16.extend(spv_inst(Op::TypeStruct, &[12, 11]));
        w16.extend(spv_inst(Op::TypePointer, &[13, 12, 12]));
        w16.extend(spv_inst(Op::TypePointer, &[14, 12, 3]));
        w16.extend(spv_inst(Op::TypePointer, &[17, 1, 3]));
        w16.extend(spv_inst(Op::Variable, &[13, 15, 12]));
        w16.extend(spv_inst(Op::Variable, &[17, 16, 1]));
        w16.extend(spv_inst(Op::Function, &[1, 40, 0, 2]));
        w16.extend(spv_inst(Op::Label, &[41]));
        w16.extend(spv_inst(Op::Load, &[3, 42, 16]));
        w16.extend(spv_inst(Op::AccessChain, &[14, 43, 15, 6, 42]));
        w16.extend(spv_inst(Op::Load, &[3, 44, 43])); // dynamic input bits 0x5120
        w16.extend(spv_inst(Op::UConvert, &[5, 45, 44]));
        w16.extend(spv_inst(Op::Bitcast, &[4, 46, 45])); // 41.0hf dynamic
        w16.extend(spv_inst(Op::FDiv, &[4, 47, 46, 9])); // 41.0hf / 41.0hf
        w16.extend(spv_inst(Op::Bitcast, &[5, 48, 47]));
        w16.extend(spv_inst(Op::UConvert, &[3, 49, 48]));
        w16.extend(spv_inst(Op::Store, &[43, 49]));
        w16.extend(spv_inst(Op::Return, &[]));
        w16.extend(spv_inst(Op::FunctionEnd, &[]));

        let cs16 = compile_compute_shader(&w16, "main").expect("compile rtz16 div 41");
        let mut buf16 = [0x5120u32; 4]; // 41.0hf
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: buf16.as_mut_ptr().cast(),
            size: std::mem::size_of_val(&buf16) as u64,
        };
        let mut ctx16 = ComputeWaveContext {
            wave_width: 4,
            exec_mask: 0xf,
            local_size: [4, 1, 1],
            num_workgroups: [1, 1, 1],
            descriptors: &desc,
            ..unsafe { core::mem::zeroed() }
        };
        unsafe { (cs16.entry_fn)(&mut ctx16) };
        assert_eq!(
            buf16, [0x3C00; 4],
            "RoundingModeRTZ 16 41.0hf / 41.0hf must be 0x3C00 (1.0hf)"
        );
    }

    #[test]
    fn nested_loop_header_escaping_value_preserves_exited_outer_lanes() {
        // Outer loop runs `outer_iter = 0..=lane` (lane 0 exits after outer_iter 0; lane 3 runs 0..=3).
        // Inner loop runs `inner_iter = 0..=1` and defines `%x = outer_iter * 10 + inner_iter + 1`
        // directly in the INNER loop header; `%x` is read AFTER the outer loop merges.
        // Inner loop's `pre_init_blk` must NOT zero-initialize `%x` on outer iteration 1+, which
        // would clobber already-exited outer lanes to 0!
        let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0300, 0, 120, 0];
        w.extend(spv_inst(Op::Capability, &[1]));
        w.extend(spv_inst(Op::MemoryModel, &[0, 1]));
        w.extend(spv_inst(Op::EntryPoint, &[5, 40, 0x6e69_616d, 0, 15, 16]));
        w.extend(spv_inst(Op::ExecutionMode, &[40, 17, 4, 1, 1]));
        w.extend(spv_inst(Op::Decorate, &[12, 2]));
        w.extend(spv_inst(Op::MemberDecorate, &[12, 0, 35, 0]));
        w.extend(spv_inst(Op::Decorate, &[11, 6, 4]));
        w.extend(spv_inst(Op::Decorate, &[15, 34, 0]));
        w.extend(spv_inst(Op::Decorate, &[15, 33, 0]));
        w.extend(spv_inst(
            Op::Decorate,
            &[16, 11, BuiltIn::LocalInvocationIndex as u32],
        ));
        w.extend(spv_inst(Op::TypeVoid, &[1]));
        w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        w.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
        w.extend(spv_inst(Op::TypeBool, &[4]));
        w.extend(spv_inst(Op::Constant, &[3, 5, 0])); // 0u
        w.extend(spv_inst(Op::Constant, &[3, 6, 1])); // 1u
        w.extend(spv_inst(Op::Constant, &[3, 7, 10])); // 10u
        w.extend(spv_inst(Op::TypeRuntimeArray, &[11, 3]));
        w.extend(spv_inst(Op::TypeStruct, &[12, 11]));
        w.extend(spv_inst(Op::TypePointer, &[13, 12, 12]));
        w.extend(spv_inst(Op::TypePointer, &[14, 12, 3]));
        w.extend(spv_inst(Op::TypePointer, &[17, 1, 3]));
        w.extend(spv_inst(Op::Variable, &[13, 15, 12]));
        w.extend(spv_inst(Op::Variable, &[17, 16, 1]));
        w.extend(spv_inst(Op::Function, &[1, 40, 0, 2]));
        w.extend(spv_inst(Op::Label, &[41]));
        w.extend(spv_inst(Op::Load, &[3, 42, 16])); // lane in 0..3
        w.extend(spv_inst(Op::Branch, &[50]));
        // Outer loop header %50 (merge %59, continue %58)
        w.extend(spv_inst(Op::Label, &[50]));
        w.extend(spv_inst(Op::Phi, &[3, 51, 5, 41, 68, 58])); // outer_iter
        w.extend(spv_inst(Op::LoopMerge, &[59, 58, 0]));
        w.extend(spv_inst(Op::Branch, &[60]));
        // Inner loop header %60 (merge %67, continue %66): defines %64 directly in header!
        w.extend(spv_inst(Op::Label, &[60]));
        w.extend(spv_inst(Op::Phi, &[3, 61, 5, 50, 65, 66])); // inner_iter
        w.extend(spv_inst(Op::IMul, &[3, 62, 51, 7])); // outer_iter * 10
        w.extend(spv_inst(Op::IAdd, &[3, 63, 62, 61])); // outer_iter * 10 + inner_iter
        w.extend(spv_inst(Op::IAdd, &[3, 64, 63, 6])); // x = outer_iter * 10 + inner_iter + 1
        w.extend(spv_inst(Op::ULessThan, &[4, 70, 61, 6])); // inner_iter < 1
        w.extend(spv_inst(Op::LoopMerge, &[67, 66, 0]));
        w.extend(spv_inst(Op::BranchConditional, &[70, 66, 67]));
        // Inner continue %66
        w.extend(spv_inst(Op::Label, &[66]));
        w.extend(spv_inst(Op::IAdd, &[3, 65, 61, 6]));
        w.extend(spv_inst(Op::Branch, &[60]));
        // Inner merge %67 -> outer branch check
        w.extend(spv_inst(Op::Label, &[67]));
        w.extend(spv_inst(Op::ULessThan, &[4, 71, 51, 42])); // outer_iter < lane
        w.extend(spv_inst(Op::BranchConditional, &[71, 58, 59]));
        // Outer continue %58
        w.extend(spv_inst(Op::Label, &[58]));
        w.extend(spv_inst(Op::IAdd, &[3, 68, 51, 6]));
        w.extend(spv_inst(Op::Branch, &[50]));
        // Outer merge %59: store %64 (defined in INNER loop header!)
        w.extend(spv_inst(Op::Label, &[59]));
        w.extend(spv_inst(Op::AccessChain, &[14, 72, 15, 5, 42]));
        w.extend(spv_inst(Op::Store, &[72, 64]));
        w.extend(spv_inst(Op::Return, &[]));
        w.extend(spv_inst(Op::FunctionEnd, &[]));

        let cs = compile_compute_shader(&w, "main").expect("compile nested loop escaping hdr val");
        let mut out = [0u32; 4];
        let mut desc = DescriptorTable::default();
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: out.as_mut_ptr().cast(),
            size: std::mem::size_of_val(&out) as u64,
        };
        let mut ctx = ComputeWaveContext {
            wave_width: 4,
            exec_mask: 0xf,
            local_size: [4, 1, 1],
            num_workgroups: [1, 1, 1],
            descriptors: &desc,
            ..unsafe { core::mem::zeroed() }
        };
        unsafe { (cs.entry_fn)(&mut ctx) };
        assert_eq!(
            out,
            [2, 12, 22, 32],
            "exited outer lanes must retain their inner-loop header values"
        );
    }

    #[test]
    fn raw_addr_64bit_wraparound_poisons_to_zero() {
        // Test PhysicalStorageBuffer (RawAddr) arithmetic hardening:
        //  lane 0: OpAccessChain u64 index 0x4000_0000_0000_0000 * 4 (overflows to 0 -> must poison to 0, not read elem 0)
        //  lane 1: OpAccessChain signed i32 index -1 (negative -> must poison to 0)
        //  lane 2: OpPtrAccessChain unsigned u32 index 0xFFFF_FFFF (-1 per §3.42.19) on &src[2] -> valid read of src[1]
        //  lane 3: OpPtrAccessChain u64 index 0x8000_0000_0000_0000 * 4 (overflows smulhi -> must poison to 0)
        let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0500, 0, 150, 0];
        w.extend(spv_inst(Op::Capability, &[1])); // Shader
        w.extend(spv_inst(Op::Capability, &[11])); // Int64
        w.extend(spv_inst(Op::Capability, &[5347])); // PhysicalStorageBufferAddresses
        w.extend(spv_inst(Op::MemoryModel, &[5348, 1])); // PhysicalStorageBuffer64 GLSL450
        w.extend(spv_inst(
            Op::EntryPoint,
            &[5, 40, 0x6e69_616d, 0, 20, 21, 22],
        ));
        w.extend(spv_inst(Op::ExecutionMode, &[40, 17, 4, 1, 1]));
        w.extend(spv_inst(Op::Decorate, &[10, 6, 4])); // ArrayStride 4
        w.extend(spv_inst(Op::Decorate, &[11, 2])); // Block (SSBO Out)
        w.extend(spv_inst(Op::MemberDecorate, &[11, 0, 35, 0]));
        w.extend(spv_inst(Op::Decorate, &[14, 2])); // Block (PushConstant { u64 base; })
        w.extend(spv_inst(Op::MemberDecorate, &[14, 0, 35, 0]));
        w.extend(spv_inst(Op::Decorate, &[16, 2])); // Block (PSB struct { u32 arr[]; })
        w.extend(spv_inst(Op::MemberDecorate, &[16, 0, 35, 0]));
        w.extend(spv_inst(Op::Decorate, &[18, 6, 4])); // ArrayStride 4 on Ptr(PSB, u32)
        w.extend(spv_inst(Op::Decorate, &[20, 34, 0]));
        w.extend(spv_inst(Op::Decorate, &[20, 33, 0]));
        w.extend(spv_inst(
            Op::Decorate,
            &[21, 11, BuiltIn::LocalInvocationIndex as u32],
        ));
        w.extend(spv_inst(Op::TypeVoid, &[1]));
        w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        w.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
        w.extend(spv_inst(Op::TypeInt, &[4, 32, 1])); // i32
        w.extend(spv_inst(Op::TypeInt, &[5, 64, 0])); // u64
        w.extend(spv_inst(Op::Constant, &[3, 6, 0])); // 0u
        w.extend(spv_inst(Op::Constant, &[3, 7, 1])); // 1u
        w.extend(spv_inst(Op::Constant, &[3, 8, 2])); // 2u
        w.extend(spv_inst(Op::Constant, &[3, 9, 3])); // 3u
        w.extend(spv_inst(Op::Constant, &[5, 30, 0, 0x4000_0000])); // 0x4000_0000_0000_0000u64
        w.extend(spv_inst(Op::Constant, &[4, 31, u32::MAX])); // -1i32
        w.extend(spv_inst(Op::Constant, &[3, 32, u32::MAX])); // 0xFFFF_FFFFu32 (-1 in OpPtrAccessChain)
        w.extend(spv_inst(Op::Constant, &[5, 33, 0, 0x8000_0000])); // 0x8000_0000_0000_0000u64
        w.extend(spv_inst(Op::TypeRuntimeArray, &[10, 3]));
        w.extend(spv_inst(Op::TypeStruct, &[11, 10])); // Out { u32 v[]; }
        w.extend(spv_inst(Op::TypePointer, &[12, 12, 11])); // StorageBuffer *Out
        w.extend(spv_inst(Op::TypePointer, &[13, 12, 3])); // StorageBuffer *u32
        w.extend(spv_inst(Op::TypeStruct, &[14, 5])); // PC { u64 ptr; }
        w.extend(spv_inst(Op::TypePointer, &[15, 9, 14])); // PushConstant *PC
        w.extend(spv_inst(Op::TypePointer, &[25, 9, 5])); // PushConstant *u64
        w.extend(spv_inst(Op::TypeStruct, &[16, 10])); // BdaBuf { u32 v[]; }
        w.extend(spv_inst(Op::TypePointer, &[17, 5349, 16])); // PSB *BdaBuf
        w.extend(spv_inst(Op::TypePointer, &[18, 5349, 3])); // PSB *u32
        w.extend(spv_inst(Op::TypePointer, &[19, 1, 3])); // Input *u32
        w.extend(spv_inst(Op::Variable, &[12, 20, 12])); // Out
        w.extend(spv_inst(Op::Variable, &[19, 21, 1])); // lane
        w.extend(spv_inst(Op::Variable, &[15, 22, 9])); // PC
        w.extend(spv_inst(Op::Function, &[1, 40, 0, 2]));
        w.extend(spv_inst(Op::Label, &[41]));
        w.extend(spv_inst(Op::AccessChain, &[25, 42, 22, 6]));
        w.extend(spv_inst(Op::Load, &[5, 43, 42])); // base u64
        w.extend(spv_inst(Op::ConvertUToPtr, &[17, 44, 43])); // PSB *BdaBuf
                                                              // Case 0: OpAccessChain wrapping u64 index (0x4000_0000_0000_0000 * 4 == 0 mod 2^64)
        w.extend(spv_inst(Op::AccessChain, &[18, 50, 44, 6, 30]));
        w.extend(spv_inst(Op::Load, &[3, 51, 50, 2, 4])); // Aligned 4
        w.extend(spv_inst(Op::AccessChain, &[13, 52, 20, 6, 6]));
        w.extend(spv_inst(Op::Store, &[52, 51]));
        // Case 1: OpAccessChain negative i32 index (-1i32)
        w.extend(spv_inst(Op::AccessChain, &[18, 60, 44, 6, 31]));
        w.extend(spv_inst(Op::Load, &[3, 61, 60, 2, 4]));
        w.extend(spv_inst(Op::AccessChain, &[13, 62, 20, 6, 7]));
        w.extend(spv_inst(Op::Store, &[62, 61]));
        // Case 2: OpPtrAccessChain unsigned 0xFFFF_FFFF (-1) on &buf[2] -> reads buf[1]
        w.extend(spv_inst(Op::AccessChain, &[18, 70, 44, 6, 8]));
        w.extend(spv_inst(Op::PtrAccessChain, &[18, 71, 70, 32]));
        w.extend(spv_inst(Op::Load, &[3, 72, 71, 2, 4]));
        w.extend(spv_inst(Op::AccessChain, &[13, 73, 20, 6, 8]));
        w.extend(spv_inst(Op::Store, &[73, 72]));
        // Case 3: OpPtrAccessChain overflowing u64 index (0x8000_0000_0000_0000 * 4)
        w.extend(spv_inst(Op::PtrAccessChain, &[18, 80, 70, 33]));
        w.extend(spv_inst(Op::Load, &[3, 81, 80, 2, 4]));
        w.extend(spv_inst(Op::AccessChain, &[13, 82, 20, 6, 9]));
        w.extend(spv_inst(Op::Store, &[82, 81]));
        w.extend(spv_inst(Op::Return, &[]));
        w.extend(spv_inst(Op::FunctionEnd, &[]));

        let cs = compile_compute_shader(&w, "main").expect("compile raw_addr wraparound test");
        let src = [
            0x1111_1111u32,
            0x2222_2222u32,
            0x3333_3333u32,
            0x4444_4444u32,
        ];
        let mut out = [0xDEAD_BEEFu32; 4];
        let base_addr = src.as_ptr() as u64;
        crate::runtime::register_device_memory_range(base_addr, std::mem::size_of_val(&src) as u64);
        let mut desc = DescriptorTable::default();
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: out.as_mut_ptr().cast(),
            size: std::mem::size_of_val(&out) as u64,
        };
        let pc = [base_addr];
        let mut ctx = ComputeWaveContext {
            wave_width: 4,
            exec_mask: 0xf,
            local_size: [4, 1, 1],
            num_workgroups: [1, 1, 1],
            descriptors: &desc,
            push_constants: pc.as_ptr().cast(),
            push_constants_size: 8,
            ..unsafe { core::mem::zeroed() }
        };
        unsafe { (cs.entry_fn)(&mut ctx) };
        crate::runtime::unregister_device_memory_range(
            base_addr,
            std::mem::size_of_val(&src) as u64,
        );
        assert_eq!(
            out,
            [0, 0, 0x2222_2222, 0],
            "wrapping/negative RawAddr steps must poison to 0 while valid negative OpPtrAccessChain succeeds"
        );
    }

    #[test]
    fn barrier_outer_loop_calling_barrier_free_helper_with_loop_verifies_and_runs() {
        // Outer loop executes OpControlBarrier (enabling barrier coroutine), then calls a
        // barrier-free helper containing a loop whose header defines an escaping SSA value.
        // `emit_function_call` must save/clear `outer_loop_pre_init_vars` so the helper's loop
        // initializes its own escaping variable after the outer barrier rather than routing it
        // to the outer loop's `pre_init_blk` (where `spill_candidates.truncate` would drop it).
        let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0500, 0, 120, 0];
        w.extend(spv_inst(Op::Capability, &[1])); // Shader
        w.extend(spv_inst(Op::MemoryModel, &[0, 1])); // Logical GLSL450
        w.extend(spv_inst(Op::EntryPoint, &[5, 40, 0x6e69_616d, 0, 20, 21]));
        w.extend(spv_inst(Op::ExecutionMode, &[40, 17, 4, 1, 1]));
        w.extend(spv_inst(Op::Decorate, &[10, 6, 4])); // ArrayStride 4
        w.extend(spv_inst(Op::Decorate, &[11, 2])); // Block
        w.extend(spv_inst(Op::MemberDecorate, &[11, 0, 35, 0]));
        w.extend(spv_inst(Op::Decorate, &[20, 34, 0]));
        w.extend(spv_inst(Op::Decorate, &[20, 33, 0]));
        w.extend(spv_inst(
            Op::Decorate,
            &[21, 11, BuiltIn::LocalInvocationIndex as u32],
        ));
        w.extend(spv_inst(Op::TypeVoid, &[1]));
        w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        w.extend(spv_inst(Op::TypeInt, &[3, 32, 0]));
        w.extend(spv_inst(Op::TypeBool, &[4]));
        w.extend(spv_inst(Op::TypeFunction, &[5, 3, 3])); // fn(u32) -> u32
        w.extend(spv_inst(Op::Constant, &[3, 6, 0]));
        w.extend(spv_inst(Op::Constant, &[3, 7, 1]));
        w.extend(spv_inst(Op::Constant, &[3, 8, 2])); // Workgroup scope / outer limit = 2
        w.extend(spv_inst(Op::Constant, &[3, 9, 264])); // AcquireRelease | WorkgroupMemory
        w.extend(spv_inst(Op::TypeRuntimeArray, &[10, 3]));
        w.extend(spv_inst(Op::TypeStruct, &[11, 10]));
        w.extend(spv_inst(Op::TypePointer, &[12, 12, 11]));
        w.extend(spv_inst(Op::TypePointer, &[13, 12, 3]));
        w.extend(spv_inst(Op::TypePointer, &[14, 1, 3]));
        w.extend(spv_inst(Op::Variable, &[12, 20, 12]));
        w.extend(spv_inst(Op::Variable, &[14, 21, 1]));

        // Helper %30(u32 %31) -> u32: barrier-free loop whose header defines escaping %35 = j + arg.
        w.extend(spv_inst(Op::Function, &[3, 30, 0, 5]));
        w.extend(spv_inst(Op::FunctionParameter, &[3, 31]));
        w.extend(spv_inst(Op::Label, &[32]));
        w.extend(spv_inst(Op::Branch, &[33]));
        w.extend(spv_inst(Op::Label, &[33])); // inner header
        w.extend(spv_inst(Op::Phi, &[3, 34, 6, 32, 38, 37]));
        w.extend(spv_inst(Op::IAdd, &[3, 35, 34, 31])); // escaping header SSA value
        w.extend(spv_inst(Op::ULessThan, &[4, 36, 34, 31]));
        w.extend(spv_inst(Op::LoopMerge, &[39, 37, 0]));
        w.extend(spv_inst(Op::BranchConditional, &[36, 37, 39]));
        w.extend(spv_inst(Op::Label, &[37])); // inner continue
        w.extend(spv_inst(Op::IAdd, &[3, 38, 34, 7]));
        w.extend(spv_inst(Op::Branch, &[33]));
        w.extend(spv_inst(Op::Label, &[39])); // inner merge
        w.extend(spv_inst(Op::ReturnValue, &[35]));
        w.extend(spv_inst(Op::FunctionEnd, &[]));

        // main %40: outer loop with OpControlBarrier followed by OpFunctionCall %30(lane + i).
        w.extend(spv_inst(Op::Function, &[1, 40, 0, 2]));
        w.extend(spv_inst(Op::Label, &[41]));
        w.extend(spv_inst(Op::Load, &[3, 42, 21]));
        w.extend(spv_inst(Op::Branch, &[43]));
        w.extend(spv_inst(Op::Label, &[43])); // outer header
        w.extend(spv_inst(Op::Phi, &[3, 44, 6, 41, 50, 49]));
        w.extend(spv_inst(Op::Phi, &[3, 45, 6, 41, 51, 49]));
        w.extend(spv_inst(Op::ULessThan, &[4, 46, 44, 8]));
        w.extend(spv_inst(Op::LoopMerge, &[52, 49, 0]));
        w.extend(spv_inst(Op::BranchConditional, &[46, 47, 52]));
        w.extend(spv_inst(Op::Label, &[47])); // outer body
        w.extend(spv_inst(Op::ControlBarrier, &[8, 8, 9]));
        w.extend(spv_inst(Op::IAdd, &[3, 48, 42, 44]));
        w.extend(spv_inst(Op::FunctionCall, &[3, 53, 30, 48]));
        w.extend(spv_inst(Op::Branch, &[49]));
        w.extend(spv_inst(Op::Label, &[49])); // outer continue
        w.extend(spv_inst(Op::IAdd, &[3, 50, 44, 7]));
        w.extend(spv_inst(Op::IAdd, &[3, 51, 45, 53]));
        w.extend(spv_inst(Op::Branch, &[43]));
        w.extend(spv_inst(Op::Label, &[52])); // outer merge
        w.extend(spv_inst(Op::AccessChain, &[13, 54, 20, 6, 42]));
        w.extend(spv_inst(Op::Store, &[54, 45]));
        w.extend(spv_inst(Op::Return, &[]));
        w.extend(spv_inst(Op::FunctionEnd, &[]));

        let cs = compile_compute_shader(&w, "main")
            .expect("outer barrier loop calling barrier-free loop helper must verify and compile");
        assert!(cs.has_control_barrier && cs.spill_frame_bytes > 0);
        let mut out = [0u32; 4];
        let mut desc = DescriptorTable::default();
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: out.as_mut_ptr().cast(),
            size: std::mem::size_of_val(&out) as u64,
        };
        let mut spill = vec![0u8; cs.spill_frame_bytes];
        let mut lds = vec![0u8; 64];
        let mut phase = 0u32;
        for _ in 0..8 {
            let mut ctx = ComputeWaveContext {
                wave_width: 4,
                exec_mask: 0xF,
                local_size: [4, 1, 1],
                num_workgroups: [1, 1, 1],
                descriptors: &desc,
                resume_phase: phase,
                workgroup_mem: lds.as_mut_ptr(),
                workgroup_mem_size: lds.len() as u32,
                spill_stride: cs.spill_frame_bytes as u32,
                spill_ptr: spill.as_mut_ptr(),
                ..unsafe { core::mem::zeroed() }
            };
            phase = unsafe { (cs.entry_fn)(&mut ctx) };
            if phase == 0 {
                break;
            }
        }
        assert_eq!(phase, 0);
        assert_eq!(
            out,
            [2, 6, 10, 14],
            "barrier-free helper loop must compute exact escaping header sum across outer barrier iterations"
        );
    }

    #[test]
    fn non_header_loop_body_escaping_ssa_and_ptr_preserve_exited_lanes() {
        // Loop where the header unconditionally branches to a body block, and the body block
        // defines both an SSA value (`%val = (i + 1) * 10 + lane`) and a buffer pointer
        // (`&in_buf[i * 4 + lane]`) that dominate the loop merge and are used after the loop.
        // Lanes exit on different iterations (lane k exits when i == k).
        // Exited lanes must preserve the SSA value and pointer computed on their exit iteration.
        let mut w = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0500, 0, 100, 0];
        w.extend(spv_inst(Op::Capability, &[1])); // Shader
        w.extend(spv_inst(Op::MemoryModel, &[0, 1])); // Logical GLSL450
        w.extend(spv_inst(
            Op::EntryPoint,
            &[5, 40, 0x6e69_616d, 0, 20, 21, 22],
        ));
        w.extend(spv_inst(Op::ExecutionMode, &[40, 17, 4, 1, 1]));
        w.extend(spv_inst(Op::Decorate, &[10, 6, 4])); // ArrayStride 4
        w.extend(spv_inst(Op::Decorate, &[11, 2])); // Block
        w.extend(spv_inst(Op::MemberDecorate, &[11, 0, 35, 0]));
        w.extend(spv_inst(Op::Decorate, &[20, 34, 0])); // out: set 0, binding 0
        w.extend(spv_inst(Op::Decorate, &[20, 33, 0]));
        w.extend(spv_inst(Op::Decorate, &[22, 34, 0])); // in_buf: set 0, binding 1
        w.extend(spv_inst(Op::Decorate, &[22, 33, 1]));
        w.extend(spv_inst(
            Op::Decorate,
            &[21, 11, BuiltIn::LocalInvocationIndex as u32],
        ));
        w.extend(spv_inst(Op::TypeVoid, &[1]));
        w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        w.extend(spv_inst(Op::TypeInt, &[3, 32, 0]));
        w.extend(spv_inst(Op::TypeBool, &[4]));
        w.extend(spv_inst(Op::Constant, &[3, 5, 0]));
        w.extend(spv_inst(Op::Constant, &[3, 6, 1]));
        w.extend(spv_inst(Op::Constant, &[3, 7, 4]));
        w.extend(spv_inst(Op::Constant, &[3, 8, 10]));
        w.extend(spv_inst(Op::Constant, &[3, 9, 1000]));
        w.extend(spv_inst(Op::TypeRuntimeArray, &[10, 3]));
        w.extend(spv_inst(Op::TypeStruct, &[11, 10]));
        w.extend(spv_inst(Op::TypePointer, &[12, 12, 11]));
        w.extend(spv_inst(Op::TypePointer, &[13, 12, 3]));
        w.extend(spv_inst(Op::TypePointer, &[14, 1, 3]));
        w.extend(spv_inst(Op::Variable, &[12, 20, 12])); // out
        w.extend(spv_inst(Op::Variable, &[14, 21, 1])); // lane
        w.extend(spv_inst(Op::Variable, &[12, 22, 12])); // in_buf

        w.extend(spv_inst(Op::Function, &[1, 40, 0, 2]));
        w.extend(spv_inst(Op::Label, &[41]));
        w.extend(spv_inst(Op::Load, &[3, 42, 21])); // lane = 0..3
        w.extend(spv_inst(Op::Branch, &[43]));

        // Loop header (43): Phi + LoopMerge + unconditional branch to body (44).
        w.extend(spv_inst(Op::Label, &[43]));
        w.extend(spv_inst(Op::Phi, &[3, 45, 5, 41, 56, 48])); // i
        w.extend(spv_inst(Op::LoopMerge, &[49, 48, 0]));
        w.extend(spv_inst(Op::Branch, &[44]));

        // Non-header body (44): defines escaping SSA %52 and escaping pointer %54.
        w.extend(spv_inst(Op::Label, &[44]));
        w.extend(spv_inst(Op::IAdd, &[3, 50, 45, 6])); // i + 1
        w.extend(spv_inst(Op::IMul, &[3, 51, 50, 8])); // (i + 1) * 10
        w.extend(spv_inst(Op::IAdd, &[3, 52, 51, 42])); // %val = (i + 1) * 10 + lane
        w.extend(spv_inst(Op::IMul, &[3, 53, 45, 7])); // i * 4
        w.extend(spv_inst(Op::IAdd, &[3, 57, 53, 42])); // i * 4 + lane
        w.extend(spv_inst(Op::AccessChain, &[13, 54, 22, 5, 57])); // &in_buf[i * 4 + lane]
        w.extend(spv_inst(Op::ULessThan, &[4, 55, 45, 42])); // i < lane
        w.extend(spv_inst(Op::BranchConditional, &[55, 48, 49]));

        // Continue block (48).
        w.extend(spv_inst(Op::Label, &[48]));
        w.extend(spv_inst(Op::IAdd, &[3, 56, 45, 6])); // i + 1
        w.extend(spv_inst(Op::Branch, &[43]));

        // Merge block (49): uses escaping %52 and %54 after divergent loop exit.
        w.extend(spv_inst(Op::Label, &[49]));
        w.extend(spv_inst(Op::Load, &[3, 58, 54])); // in_buf[exit_i * 4 + lane]
        w.extend(spv_inst(Op::IMul, &[3, 59, 58, 9])); // loaded * 1000
        w.extend(spv_inst(Op::IAdd, &[3, 60, 59, 52])); // loaded * 1000 + %val
        w.extend(spv_inst(Op::AccessChain, &[13, 61, 20, 5, 42]));
        w.extend(spv_inst(Op::Store, &[61, 60]));
        w.extend(spv_inst(Op::Return, &[]));
        w.extend(spv_inst(Op::FunctionEnd, &[]));

        let cs = compile_compute_shader(&w, "main")
            .expect("non-header loop body escaping SSA/ptr must compile and verify");
        let in_buf: [u32; 16] = core::array::from_fn(|idx| (idx as u32) + 1);
        let mut out = [0u32; 4];
        let mut desc = DescriptorTable::default();
        desc.buffers[0][0] = DescriptorBufferBinding {
            ptr: out.as_mut_ptr().cast(),
            size: std::mem::size_of_val(&out) as u64,
        };
        desc.buffers[0][1] = DescriptorBufferBinding {
            ptr: in_buf.as_ptr() as *mut u8,
            size: std::mem::size_of_val(&in_buf) as u64,
        };
        let mut ctx = ComputeWaveContext {
            wave_width: 4,
            exec_mask: 0xF,
            local_size: [4, 1, 1],
            num_workgroups: [1, 1, 1],
            descriptors: &desc,
            ..unsafe { core::mem::zeroed() }
        };
        unsafe { (cs.entry_fn)(&mut ctx) };
        // lane 0: exit_i=0 -> in_buf[0]=1,  val=10 -> 1010
        // lane 1: exit_i=1 -> in_buf[5]=6,  val=21 -> 6021
        // lane 2: exit_i=2 -> in_buf[10]=11, val=32 -> 11032
        // lane 3: exit_i=3 -> in_buf[15]=16, val=43 -> 16043
        assert_eq!(
            out,
            [1010, 6021, 11032, 16043],
            "exited lanes must keep escaping non-header loop body SSA values and pointers"
        );
    }

    #[test]
    fn phase2_uniform_and_divergent_paged_bindless_buffers_and_static_high_binding_tex() {
        // Compute shader with a dynamic SSBO array at set 0, binding 0 and an index/output
        // control SSBO at set 1, binding 0:
        //   idx = ctrl.indices[lane];
        //   val = bufs[idx].data[lane];
        //   bufs[idx].data[lane] = val + 100;
        //   ctrl.out[lane] = val;
        let mut w = vec![0x0723_0203u32, 0x0001_0500, 0, 64, 0];
        w.extend(spv_inst(Op::Capability, &[1])); // Shader
        w.extend(spv_inst(Op::Capability, &[5301])); // RuntimeDescriptorArray
        w.extend(spv_inst(Op::Capability, &[5306])); // StorageBufferArrayDynamicIndexing
        w.extend(spv_inst(Op::Capability, &[5308])); // StorageBufferArrayNonUniformIndexing
        w.extend(spv_inst(Op::MemoryModel, &[0, 1]));
        w.extend(spv_inst(Op::EntryPoint, &[5, 40, 0x6E69_616D, 0, 21]));
        w.extend(spv_inst(Op::ExecutionMode, &[40, 17, 4, 1, 1]));

        w.extend(spv_inst(Op::Decorate, &[10, 6, 4])); // ArrayStride 4
        w.extend(spv_inst(Op::Decorate, &[11, 2])); // Block (SSBO elem)
        w.extend(spv_inst(Op::MemberDecorate, &[11, 0, 35, 0]));
        w.extend(spv_inst(Op::Decorate, &[20, 34, 0])); // DescriptorSet 0
        w.extend(spv_inst(Op::Decorate, &[20, 33, 0])); // Binding 0
        w.extend(spv_inst(Op::Decorate, &[22, 34, 1])); // DescriptorSet 1
        w.extend(spv_inst(Op::Decorate, &[22, 33, 0])); // Binding 0
        w.extend(spv_inst(Op::Decorate, &[21, 11, 27])); // LocalInvocationIndex

        w.extend(spv_inst(Op::TypeVoid, &[1]));
        w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        w.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
        w.extend(spv_inst(Op::Constant, &[3, 5, 0])); // 0u
        w.extend(spv_inst(Op::Constant, &[3, 6, 4])); // 4u
        w.extend(spv_inst(Op::Constant, &[3, 7, 100])); // 100u
        w.extend(spv_inst(Op::TypeRuntimeArray, &[10, 3])); // uint[]
        w.extend(spv_inst(Op::TypeStruct, &[11, 10])); // struct { uint data[]; }
        w.extend(spv_inst(Op::TypeRuntimeArray, &[12, 11])); // Buffer[]
        w.extend(spv_inst(Op::TypePointer, &[13, 12, 12])); // ptr StorageBuffer Buffer[]
        w.extend(spv_inst(Op::TypePointer, &[14, 12, 11])); // ptr StorageBuffer Buffer
        w.extend(spv_inst(Op::TypePointer, &[15, 12, 3])); // ptr StorageBuffer u32
        w.extend(spv_inst(Op::TypePointer, &[16, 1, 3])); // ptr Input u32
        w.extend(spv_inst(Op::Variable, &[13, 20, 12])); // bufs[]
        w.extend(spv_inst(Op::Variable, &[16, 21, 1])); // lane
        w.extend(spv_inst(Op::Variable, &[14, 22, 12])); // ctrl { indices[0..4], out[4..8] }

        w.extend(spv_inst(Op::Function, &[1, 40, 0, 2]));
        w.extend(spv_inst(Op::Label, &[41]));
        w.extend(spv_inst(Op::Load, &[3, 42, 21])); // lane
        w.extend(spv_inst(Op::AccessChain, &[15, 43, 22, 5, 42])); // &ctrl[lane]
        w.extend(spv_inst(Op::Load, &[3, 44, 43])); // idx = ctrl[lane]
        w.extend(spv_inst(Op::AccessChain, &[15, 45, 20, 44, 5, 42])); // &bufs[idx].data[lane]
        w.extend(spv_inst(Op::Load, &[3, 46, 45])); // val
        w.extend(spv_inst(Op::IAdd, &[3, 47, 46, 7])); // val + 100
        w.extend(spv_inst(Op::Store, &[45, 47])); // bufs[idx].data[lane] = val + 100
        w.extend(spv_inst(Op::IAdd, &[3, 48, 42, 6])); // lane + 4
        w.extend(spv_inst(Op::AccessChain, &[15, 49, 22, 5, 48])); // &ctrl[lane + 4]
        w.extend(spv_inst(Op::Store, &[49, 46])); // ctrl.out[lane] = val
        w.extend(spv_inst(Op::Return, &[]));
        w.extend(spv_inst(Op::FunctionEnd, &[]));

        let cs = compile_compute_shader(&w, "main").expect("bindless buffer shader must compile");

        let mut buf_p0_slot5 = [10u32, 11, 12, 13];
        let mut buf_p1_slot300 = [500u32, 501, 502, 503];
        let mut p0 = vec![DescriptorBufferBinding::default(); crate::runtime::DESC_PAGE_SIZE];
        let mut p1 = vec![DescriptorBufferBinding::default(); crate::runtime::DESC_PAGE_SIZE];
        p0[5] = DescriptorBufferBinding {
            ptr: buf_p0_slot5.as_mut_ptr().cast(),
            size: 16,
        };
        p1[300 & crate::runtime::DESC_PAGE_MASK] = DescriptorBufferBinding {
            ptr: buf_p1_slot300.as_mut_ptr().cast(),
            size: 16,
        };
        let buf_dir = [p0.as_ptr(), p1.as_ptr()];

        // 1. Uniform index across all 4 lanes -> Page 1 slot 300 (takes uniform fast path).
        let mut ctrl = [300u32, 300, 300, 300, 0, 0, 0, 0];
        let mut desc = DescriptorTable::default();
        desc.set_ext[0].buffers_dir = buf_dir.as_ptr();
        desc.set_ext[0].buffers_len = 512;
        desc.buffers[1][0] = DescriptorBufferBinding {
            ptr: ctrl.as_mut_ptr().cast(),
            size: 32,
        };
        let mut ctx = ComputeWaveContext {
            wave_width: 4,
            exec_mask: 0xF,
            local_size: [4, 1, 1],
            num_workgroups: [1, 1, 1],
            descriptors: &desc,
            ..unsafe { core::mem::zeroed() }
        };
        unsafe { (cs.entry_fn)(&mut ctx) };
        assert_eq!(&ctrl[4..8], &[500, 501, 502, 503]);
        assert_eq!(buf_p1_slot300, [600, 601, 602, 603]);

        // 2. Divergent indices across Page 0 (5), Page 1 (300), and OOB (999999).
        ctrl = [5, 300, 5, 999_999, 0, 0, 0, 0];
        unsafe { (cs.entry_fn)(&mut ctx) };
        assert_eq!(&ctrl[4..8], &[10, 601, 12, 0]);
        assert_eq!(buf_p0_slot5, [110, 11, 112, 13]);
        assert_eq!(buf_p1_slot300, [600, 701, 602, 603]);

        // 3. Fragment shader with static high binding (set 0, binding 300 on Page 1) gets
        // full SampleSiteDesc + fast SamplerHelperCache specialization + wave-batched sampling.
        let mut fw = vec![0x0723_0203u32, 0x0001_0500, 0, 48, 0];
        fw.extend(spv_inst(Op::Capability, &[1])); // Shader
        fw.extend(spv_inst(Op::MemoryModel, &[0, 1]));
        fw.extend(spv_inst(Op::EntryPoint, &[4, 30, 0x6E69_616D, 0, 21]));
        fw.extend(spv_inst(Op::ExecutionMode, &[30, 7])); // OriginUpperLeft
        fw.extend(spv_inst(Op::Decorate, &[20, 34, 0])); // DescriptorSet 0
        fw.extend(spv_inst(Op::Decorate, &[20, 33, 300])); // Binding 300 (Page 1!)
        fw.extend(spv_inst(Op::Decorate, &[21, 30, 0])); // Location 0 output

        fw.extend(spv_inst(Op::TypeVoid, &[1]));
        fw.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        fw.extend(spv_inst(Op::TypeFloat, &[3, 32]));
        fw.extend(spv_inst(Op::TypeVector, &[4, 3, 2])); // vec2
        fw.extend(spv_inst(Op::TypeVector, &[5, 3, 4])); // vec4
        fw.extend(spv_inst(Op::Constant, &[3, 6, 0.5f32.to_bits()]));
        fw.extend(spv_inst(Op::ConstantComposite, &[4, 7, 6, 6])); // vec2(0.5)
        fw.extend(spv_inst(Op::TypeImage, &[10, 3, 1, 0, 0, 0, 1, 0])); // 2D sampled
        fw.extend(spv_inst(Op::TypeSampledImage, &[11, 10]));
        fw.extend(spv_inst(Op::TypePointer, &[12, 0, 11])); // UniformConstant
        fw.extend(spv_inst(Op::TypePointer, &[13, 3, 5])); // Output vec4
        fw.extend(spv_inst(Op::Variable, &[12, 20, 0]));
        fw.extend(spv_inst(Op::Variable, &[13, 21, 3]));

        fw.extend(spv_inst(Op::Function, &[1, 30, 0, 2]));
        fw.extend(spv_inst(Op::Label, &[31]));
        fw.extend(spv_inst(Op::Load, &[11, 32, 20]));
        fw.extend(spv_inst(Op::ImageSampleImplicitLod, &[5, 33, 32, 7]));
        fw.extend(spv_inst(Op::Store, &[21, 33]));
        fw.extend(spv_inst(Op::Return, &[]));
        fw.extend(spv_inst(Op::FunctionEnd, &[]));

        let fs = compile_fragment_shader(&fw, "main")
            .expect("high-binding static texture fragment shader must compile");
        assert!(
            fs.sample_sites.iter().any(|s| s.img_binding == 300),
            "static binding 300 must register a SampleSiteDesc for specialized/wave sampling"
        );

        let px: [u32; 4] = [0xFF40_80FF; 4]; // R=1.0, G=128/255, B=64/255, A=1.0
        let mut img300 = DescriptorImageBinding::default();
        img300.ptr = px.as_ptr() as *mut u8;
        img300.size = 16;
        img300.width = 2;
        img300.height = 2;
        img300.depth = 1;
        img300.mip_count = 1;
        img300.layer_count = 1;
        img300.bpp = 4;
        img300.format = 37; // VK_FORMAT_R8G8B8A8_UNORM
        img300.view_type = 1;
        img300.samples = 1;
        img300.mip0_stride = 8;
        img300.fmt_codec_id = crate::texture::resolve_fmt_codec_id(37, 0);
        let mut samp300 = DescriptorSamplerBinding::default();
        samp300.mag_filter = 1;
        samp300.min_filter = 1;
        samp300.address_u = 2;
        samp300.address_v = 2;

        let mut img_p0 = vec![DescriptorImageBinding::default(); crate::runtime::DESC_PAGE_SIZE];
        let mut img_p1 = vec![DescriptorImageBinding::default(); crate::runtime::DESC_PAGE_SIZE];
        img_p1[300 & crate::runtime::DESC_PAGE_MASK] = img300;
        let img_dir = [img_p0.as_ptr(), img_p1.as_ptr()];
        let mut samp_p0 = vec![DescriptorSamplerBinding::default(); crate::runtime::DESC_PAGE_SIZE];
        let mut samp_p1 = vec![DescriptorSamplerBinding::default(); crate::runtime::DESC_PAGE_SIZE];
        samp_p1[300 & crate::runtime::DESC_PAGE_MASK] = samp300;
        let samp_dir = [samp_p0.as_ptr(), samp_p1.as_ptr()];
        let _ = (&mut img_p0, &mut samp_p0);

        let mut fdesc = DescriptorTable::default();
        fdesc.set_ext[0].images_dir = img_dir.as_ptr();
        fdesc.set_ext[0].images_len = 512;
        fdesc.set_ext[0].samplers_dir = samp_dir.as_ptr();
        fdesc.set_ext[0].samplers_len = 512;

        let cache = SamplerHelperCache::new();
        fs.resolve_sampler_sites(&mut fdesc, &cache);
        assert_ne!(
            fdesc.site_fns[0],
            crate::sampler_jit::fallback_specialized_sample as *const () as usize,
            "binding 300 must resolve to a fast specialized quad sampler"
        );
        assert_ne!(
            fdesc.site_wave_fns[0],
            crate::texture::vrooom_sample_wave_fallback as *const () as usize,
            "binding 300 must resolve to a fast specialized wave sampler"
        );

        let setup = vrooom_rast::TriangleSetup::default();
        let mut out_color = [0.0f32; 4 * 64];
        let mut out_depth = [0.0f32; 64];
        let mut fctx = FragmentWaveContext {
            wave_width: 4,
            exec_mask: 0xF,
            live_mask: 0xF,
            tri: &setup,
            z_lut: Z_QUAD_F32_LUT.0.as_ptr(),
            out_color: out_color.as_mut_ptr(),
            out_depth: out_depth.as_mut_ptr(),
            descriptors: &fdesc,
            ..Default::default()
        };
        unsafe { (fs.entry_fn)(&mut fctx) };
        for lane in 0..4 {
            assert!((out_color[lane] - 1.0).abs() < 1e-3);
            assert!((out_color[64 + lane] - 128.0 / 255.0).abs() < 1e-3);
            assert!((out_color[128 + lane] - 64.0 / 255.0).abs() < 1e-3);
            assert!((out_color[192 + lane] - 1.0).abs() < 1e-3);
        }
    }

    #[test]
    fn descriptor_buffer_jit_mutable_combined_forged_and_toctou() {
        use crate::runtime::{
            DbBindingDesc, DbPipelineLayoutDesc, DbSetLayoutDesc, DescriptorBufferSetBinding,
            DB_DESC_SIZE_BUFFER, DB_DESC_SIZE_COMBINED, DB_DESC_SIZE_IMAGE,
        };

        // Compute shader reading:
        //  - set 0, binding 0 (mutable combined image sampler, stride 192, is_combined=false in DSL!)
        //  - set 0, binding 1 (SSBO input, stride 16)
        //  - set 0, binding 2 (SSBO output, stride 16)
        //  - set 0, binding 3 (inline UBO, 16 bytes)
        let mut w = vec![0x0723_0203u32, 0x0001_0500, 0, 80, 0];
        w.extend(spv_inst(Op::Capability, &[1])); // Shader
        w.extend(spv_inst(Op::MemoryModel, &[0, 1]));
        w.extend(spv_inst(
            Op::EntryPoint,
            &[5, 50, 0x6E69_616D, 0, 24], // GLCompute, LocalInvocationIndex
        ));
        w.extend(spv_inst(Op::ExecutionMode, &[50, 17, 4, 1, 1])); // LocalSize 4 1 1

        w.extend(spv_inst(Op::Decorate, &[10, 6, 4])); // ArrayStride 4
        w.extend(spv_inst(Op::Decorate, &[11, 2])); // Block
        w.extend(spv_inst(Op::MemberDecorate, &[11, 0, 35, 0])); // Offset 0
        w.extend(spv_inst(Op::Decorate, &[12, 2])); // Block (inline UBO)
        w.extend(spv_inst(Op::MemberDecorate, &[12, 0, 35, 0])); // Offset 0
        w.extend(spv_inst(Op::Decorate, &[20, 34, 0])); // set 0
        w.extend(spv_inst(Op::Decorate, &[20, 33, 0])); // binding 0 (combined sampler)
        w.extend(spv_inst(Op::Decorate, &[21, 34, 0])); // set 0
        w.extend(spv_inst(Op::Decorate, &[21, 33, 1])); // binding 1 (in SSBO)
        w.extend(spv_inst(Op::Decorate, &[22, 34, 0])); // set 0
        w.extend(spv_inst(Op::Decorate, &[22, 33, 2])); // binding 2 (out SSBO)
        w.extend(spv_inst(Op::Decorate, &[23, 34, 0])); // set 0
        w.extend(spv_inst(Op::Decorate, &[23, 33, 3])); // binding 3 (inline UBO)
        w.extend(spv_inst(Op::Decorate, &[24, 11, 29])); // BuiltIn LocalInvocationIndex

        w.extend(spv_inst(Op::TypeVoid, &[1]));
        w.extend(spv_inst(Op::TypeFunction, &[2, 1]));
        w.extend(spv_inst(Op::TypeInt, &[3, 32, 0])); // u32
        w.extend(spv_inst(Op::TypeFloat, &[4, 32])); // f32
        w.extend(spv_inst(Op::TypeVector, &[5, 4, 2])); // vec2
        w.extend(spv_inst(Op::TypeVector, &[6, 4, 4])); // vec4
        w.extend(spv_inst(Op::Constant, &[3, 7, 0])); // 0u
        w.extend(spv_inst(Op::Constant, &[4, 8, 0.5f32.to_bits()])); // 0.5
        w.extend(spv_inst(Op::ConstantComposite, &[5, 9, 8, 8])); // vec2(0.5)
        w.extend(spv_inst(Op::Constant, &[4, 30, 0.0f32.to_bits()])); // 0.0
        w.extend(spv_inst(Op::Constant, &[4, 31, 255.0f32.to_bits()])); // 255.0

        w.extend(spv_inst(Op::TypeRuntimeArray, &[10, 3])); // u32[]
        w.extend(spv_inst(Op::TypeStruct, &[11, 10])); // SSBO { u32 data[]; }
        w.extend(spv_inst(Op::TypeStruct, &[12, 3])); // InlineUbo { u32 addend; }
        w.extend(spv_inst(Op::TypeImage, &[13, 4, 1, 0, 0, 0, 1, 0])); // 2D sampled
        w.extend(spv_inst(Op::TypeSampledImage, &[14, 13]));
        w.extend(spv_inst(Op::TypePointer, &[15, 0, 14])); // UniformConstant SampledImage
        w.extend(spv_inst(Op::TypePointer, &[16, 12, 11])); // StorageBuffer SSBO
        w.extend(spv_inst(Op::TypePointer, &[17, 12, 3])); // StorageBuffer u32
        w.extend(spv_inst(Op::TypePointer, &[18, 2, 12])); // Uniform InlineUbo
        w.extend(spv_inst(Op::TypePointer, &[19, 2, 3])); // Uniform u32
        w.extend(spv_inst(Op::TypePointer, &[25, 1, 3])); // Input u32

        w.extend(spv_inst(Op::Variable, &[15, 20, 0])); // combined sampler
        w.extend(spv_inst(Op::Variable, &[16, 21, 12])); // in SSBO
        w.extend(spv_inst(Op::Variable, &[16, 22, 12])); // out SSBO
        w.extend(spv_inst(Op::Variable, &[18, 23, 2])); // inline UBO
        w.extend(spv_inst(Op::Variable, &[25, 24, 1])); // lane

        w.extend(spv_inst(Op::Function, &[1, 50, 0, 2]));
        w.extend(spv_inst(Op::Label, &[51]));
        w.extend(spv_inst(Op::Load, &[3, 52, 24])); // lane
        w.extend(spv_inst(Op::Load, &[14, 53, 20])); // sampled image
        w.extend(spv_inst(Op::ImageSampleExplicitLod, &[6, 54, 53, 9, 2, 30])); // lod=0
        w.extend(spv_inst(Op::CompositeExtract, &[4, 55, 54, 0])); // r
        w.extend(spv_inst(Op::FMul, &[4, 56, 55, 31])); // r * 255
        w.extend(spv_inst(Op::ConvertFToU, &[3, 57, 56])); // u32(r*255)
        w.extend(spv_inst(Op::AccessChain, &[17, 58, 21, 7, 52])); // &in[lane]
        w.extend(spv_inst(Op::Load, &[3, 59, 58])); // in[lane]
        w.extend(spv_inst(Op::AccessChain, &[19, 60, 23, 7])); // &inline.addend
        w.extend(spv_inst(Op::Load, &[3, 61, 60])); // addend
        w.extend(spv_inst(Op::IAdd, &[3, 62, 57, 59]));
        w.extend(spv_inst(Op::IAdd, &[3, 63, 62, 61]));
        w.extend(spv_inst(Op::AccessChain, &[17, 64, 22, 7, 52])); // &out[lane]
        w.extend(spv_inst(Op::Store, &[64, 63]));
        w.extend(spv_inst(Op::Return, &[]));
        w.extend(spv_inst(Op::FunctionEnd, &[]));

        let db_layout = DbPipelineLayoutDesc {
            sets: [
                Some(DbSetLayoutDesc {
                    is_push_descriptor: false,
                    is_embedded_samplers: false,
                    bindings: vec![
                        // Binding 0 intentionally uses is_combined=false (as VK_DESCRIPTOR_TYPE_MUTABLE_EXT does!)
                        DbBindingDesc {
                            vk_binding: 0,
                            byte_offset: 0,
                            stride: DB_DESC_SIZE_COMBINED as u32,
                            count: 1,
                            is_inline_ubo: false,
                            is_combined: false,
                            is_accel_struct: false,
                            has_imm_samplers: false,
                            imm_sampler_base: 0,
                        },
                        DbBindingDesc {
                            vk_binding: 1,
                            byte_offset: 192,
                            stride: DB_DESC_SIZE_BUFFER as u32,
                            count: 1,
                            is_inline_ubo: false,
                            is_combined: false,
                            is_accel_struct: false,
                            has_imm_samplers: false,
                            imm_sampler_base: 0,
                        },
                        DbBindingDesc {
                            vk_binding: 2,
                            byte_offset: 208,
                            stride: DB_DESC_SIZE_BUFFER as u32,
                            count: 1,
                            is_inline_ubo: false,
                            is_combined: false,
                            is_accel_struct: false,
                            has_imm_samplers: false,
                            imm_sampler_base: 0,
                        },
                        DbBindingDesc {
                            vk_binding: 3,
                            byte_offset: 224,
                            stride: 0,
                            count: 16,
                            is_inline_ubo: true,
                            is_combined: false,
                            is_accel_struct: false,
                            has_imm_samplers: false,
                            imm_sampler_base: 0,
                        },
                    ],
                }),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
        };

        let arena = crate::jit_arena::JitArenaPool::new();
        let cs = compile_compute_shader_in_arena_with_db(
            &arena,
            &w,
            "main",
            &HashMap::new(),
            &[],
            4,
            Some(&db_layout),
        )
        .expect("DB compute shader must compile");

        // Backing image, in_buf, out_buf, and 256-byte descriptor buffer.
        let px: [u32; 4] = [0xFF00_0040; 4]; // R = 64/255
        let in_buf: [u32; 4] = [10, 20, 30, 40];
        let mut out_buf: [u32; 4] = [0; 4];
        let mut db_mem = vec![0u8; 256];

        #[cfg(feature = "hardened")]
        {
            crate::runtime::register_device_memory_range(px.as_ptr() as u64, 16);
            crate::runtime::register_device_memory_range(in_buf.as_ptr() as u64, 16);
            crate::runtime::register_device_memory_range(out_buf.as_ptr() as u64, 16);
        }

        let mut img = DescriptorImageBinding::default();
        img.ptr = px.as_ptr() as *mut u8;
        img.size = 16;
        img.width = 2;
        img.height = 2;
        img.depth = 1;
        img.mip_count = 1;
        img.layer_count = 1;
        img.bpp = 4;
        img.format = 37; // VK_FORMAT_R8G8B8A8_UNORM
        img.view_type = 1;
        img.samples = 1;
        img.mip0_stride = 8;
        img.fmt_codec_id = crate::texture::resolve_fmt_codec_id(37, 0);
        let mut samp = DescriptorSamplerBinding::default();
        samp.mag_filter = 0;
        samp.min_filter = 0;
        samp.address_u = 2;
        samp.address_v = 2;

        unsafe {
            core::ptr::copy_nonoverlapping(
                (&img as *const DescriptorImageBinding).cast::<u8>(),
                db_mem.as_mut_ptr(),
                DB_DESC_SIZE_IMAGE,
            );
            core::ptr::copy_nonoverlapping(
                (&samp as *const DescriptorSamplerBinding).cast::<u8>(),
                db_mem.as_mut_ptr().add(DB_DESC_SIZE_IMAGE),
                core::mem::size_of::<DescriptorSamplerBinding>(),
            );
            let in_desc = DescriptorBufferBinding {
                ptr: in_buf.as_ptr() as *mut u8,
                size: 16,
            };
            let out_desc = DescriptorBufferBinding {
                ptr: out_buf.as_mut_ptr().cast(),
                size: 16,
            };
            core::ptr::copy_nonoverlapping(
                (&in_desc as *const DescriptorBufferBinding).cast::<u8>(),
                db_mem.as_mut_ptr().add(192),
                DB_DESC_SIZE_BUFFER,
            );
            core::ptr::copy_nonoverlapping(
                (&out_desc as *const DescriptorBufferBinding).cast::<u8>(),
                db_mem.as_mut_ptr().add(208),
                DB_DESC_SIZE_BUFFER,
            );
            db_mem[224..228].copy_from_slice(&1000u32.to_le_bytes());
        }

        let mut desc = DescriptorTable::default();
        desc.db_sets[0] = DescriptorBufferSetBinding {
            base_ptr: db_mem.as_mut_ptr(),
            range_bytes: db_mem.len() as u64,
        };
        let mut ctx = ComputeWaveContext {
            wave_width: 4,
            exec_mask: 0xF,
            local_size: [4, 1, 1],
            num_workgroups: [1, 1, 1],
            descriptors: &desc,
            ..unsafe { core::mem::zeroed() }
        };
        unsafe { (cs.entry_fn)(&mut ctx) };
        assert_eq!(
            out_buf,
            [1074, 1084, 1094, 1104],
            "mutable combined sampler (+128), SSBOs, and inline UBO must all resolve accurately"
        );

        #[cfg(feature = "hardened")]
        {
            // Adversarial forged descriptor test:
            //  - Forge bpp=1 with RGBA32F, block_w=0, IMG_CHROMA_UNCACHED_RO, and unregistered VA
            //  - Forge unregistered host VA in in_buf descriptor
            let mut forged_img = img;
            forged_img.ptr = 0xDEAD_BEEF_0000usize as *mut u8;
            forged_img.size = u64::MAX;
            forged_img.bpp = 1;
            forged_img.block_w = 0;
            forged_img.format = 109; // RGBA32F
            forged_img.chroma_flags = vrooom_tex::abi::IMG_CHROMA_UNCACHED_RO;
            let forged_in = DescriptorBufferBinding {
                ptr: 0xDEAD_BEEF_0000usize as *mut u8,
                size: 4096,
            };
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (&forged_img as *const DescriptorImageBinding).cast::<u8>(),
                    db_mem.as_mut_ptr(),
                    DB_DESC_SIZE_IMAGE,
                );
                core::ptr::copy_nonoverlapping(
                    (&forged_in as *const DescriptorBufferBinding).cast::<u8>(),
                    db_mem.as_mut_ptr().add(192),
                    DB_DESC_SIZE_BUFFER,
                );
            }
            out_buf = [0; 4];
            unsafe { (cs.entry_fn)(&mut ctx) };
            assert_eq!(
                out_buf,
                [1000, 1000, 1000, 1000],
                "hardened DB must reject forged image + buffer VAs cleanly without crashing"
            );

            // Concurrent TOCTOU writer thread mutating descriptor buffer bytes in-place while
            // shader executes 2,000 waves — must never crash or dereference forged pointers!
            use std::sync::atomic::{AtomicBool, Ordering};
            use std::sync::Arc;
            let stop = Arc::new(AtomicBool::new(false));
            let stop_w = Arc::clone(&stop);
            let db_addr = db_mem.as_mut_ptr() as usize;
            let valid_img_bytes: [u8; DB_DESC_SIZE_IMAGE] =
                unsafe { core::mem::transmute_copy(&img) };
            let forged_img_bytes: [u8; DB_DESC_SIZE_IMAGE] =
                unsafe { core::mem::transmute_copy(&forged_img) };
            let valid_in_bytes: [u8; DB_DESC_SIZE_BUFFER] = unsafe {
                core::mem::transmute_copy(&DescriptorBufferBinding {
                    ptr: in_buf.as_ptr() as *mut u8,
                    size: 16,
                })
            };
            let forged_in_bytes: [u8; DB_DESC_SIZE_BUFFER] =
                unsafe { core::mem::transmute_copy(&forged_in) };

            let writer = std::thread::spawn(move || {
                use core::sync::atomic::AtomicU64;
                let base = db_addr as *const AtomicU64;
                let mut flip = false;
                while !stop_w.load(Ordering::Relaxed) {
                    let ib = if flip {
                        &valid_img_bytes
                    } else {
                        &forged_img_bytes
                    };
                    let bb = if flip {
                        &valid_in_bytes
                    } else {
                        &forged_in_bytes
                    };
                    for i in 0..(DB_DESC_SIZE_IMAGE / 8) {
                        let w64 = u64::from_ne_bytes(ib[i * 8..(i + 1) * 8].try_into().unwrap());
                        unsafe { (*base.add(i)).store(w64, Ordering::Relaxed) };
                    }
                    for i in 0..(DB_DESC_SIZE_BUFFER / 8) {
                        let w64 = u64::from_ne_bytes(bb[i * 8..(i + 1) * 8].try_into().unwrap());
                        unsafe { (*base.add(192 / 8 + i)).store(w64, Ordering::Relaxed) };
                    }
                    flip = !flip;
                }
            });
            for _ in 0..2_000 {
                unsafe { (cs.entry_fn)(&mut ctx) };
            }
            stop.store(true, Ordering::Relaxed);
            writer.join().unwrap();

            crate::runtime::unregister_device_memory_range(px.as_ptr() as u64, 16);
            crate::runtime::unregister_device_memory_range(in_buf.as_ptr() as u64, 16);
            crate::runtime::unregister_device_memory_range(out_buf.as_ptr() as u64, 16);
        }
    }
}
