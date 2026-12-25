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

//! Pipeline caches, compute/graphics pipelines, pipeline binaries, executables, and device fault.

use crate::*;

#[inline]
pub(crate) fn fnv1a_update(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

pub(crate) fn hash_compute_pipeline_key(
    words: &[u32],
    entry_name: &str,
    spec_key: &[(u32, u64)],
    binding_remap: &[(u32, u32, u32)],
    subgroup_size: u32,
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    fnv1a_update(&mut h, b"COMP");
    fnv1a_update(&mut h, &subgroup_size.to_le_bytes());
    for &w in words {
        fnv1a_update(&mut h, &w.to_le_bytes());
    }
    fnv1a_update(&mut h, entry_name.as_bytes());
    for &(k, v) in spec_key {
        fnv1a_update(&mut h, &k.to_le_bytes());
        fnv1a_update(&mut h, &v.to_le_bytes());
    }
    for &(s, b, d) in binding_remap {
        fnv1a_update(&mut h, &s.to_le_bytes());
        fnv1a_update(&mut h, &b.to_le_bytes());
        fnv1a_update(&mut h, &d.to_le_bytes());
    }
    h
}

/// Resolve the compute subgroup size (`4 | 8 | 16 | 32 | 64`) from
/// `VkPipelineShaderStageCreateInfo` (`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`
/// and `ALLOW_VARYING_SUBGROUP_SIZE_BIT`). Returns `None` if an unsupported required size is
/// requested.
pub(crate) unsafe fn extract_compute_subgroup_size(
    stage: &sys::VkPipelineShaderStageCreateInfo,
) -> Option<u32> {
    let mut req: Option<u32> = None;
    walk_pnext(stage.pNext, |node| {
        if (*node).sType == sys::VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO
        {
            let r = &*(node as *const sys::VkPipelineShaderStageRequiredSubgroupSizeCreateInfo);
            req = Some(r.requiredSubgroupSize);
        }
    });
    if let Some(sz) = req {
        return matches!(sz, 4 | 8 | 16 | 32 | 64).then_some(sz);
    }
    if (stage.flags & sys::VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT) != 0 {
        // Optional env override for benchmarking varying-subgroup pipelines; default 4 keeps
        // zero-overhead native SIMD4 execution and satisfies REQUIRE_FULL_SUBGROUPS_BIT for all
        // multiples of minSubgroupSize (4).
        if (stage.flags & sys::VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT) == 0 {
            if let Ok(v) = std::env::var("VROOOM_VARYING_SUBGROUP_SIZE") {
                if let Ok(sz) = v.trim().parse::<u32>() {
                    if matches!(sz, 4 | 8 | 16 | 32 | 64) {
                        return Some(sz);
                    }
                }
            }
        }
        return Some(4);
    }
    Some(4)
}

/// Extract SPIR-V words for a pipeline shader stage, supporting both an explicit
/// `VkShaderModule` handle and a `VK_KHR_maintenance5` inline `VkShaderModuleCreateInfo`
/// chained in `st.pNext` when `st.module == VK_NULL_HANDLE`.
pub(crate) unsafe fn extract_stage_spirv_words(
    dev: &VrooomDevice,
    st: &sys::VkPipelineShaderStageCreateInfo,
) -> Option<(Option<GenHandle>, Vec<u32>)> {
    if !st.module.is_null() {
        let sm_h = GenHandle::from_raw_handle(st.module);
        if !sm_h.matches_kind(HandleKind::ShaderModule) {
            return None;
        }
        let sms = dev.pools.shader_modules.lock().unpoisoned();
        let sm = sms.get(sm_h.slot(), sm_h.generation())?;
        return Some((Some(sm_h), sm.words.clone()));
    }
    let mut inline_words: Option<Vec<u32>> = None;
    walk_pnext(st.pNext, |node| {
        if (*node).sType == sys::VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO {
            let ci = &*(node as *const sys::VkShaderModuleCreateInfo);
            if !ci.pCode.is_null()
                && ci.codeSize >= 4
                && ci.codeSize <= 64 * 1024 * 1024
                && (ci.codeSize % 4) == 0
            {
                let n = ci.codeSize / 4;
                if (ci.pCode as usize) % core::mem::align_of::<u32>() == 0 {
                    inline_words = Some(core::slice::from_raw_parts(ci.pCode, n).to_vec());
                } else {
                    let mut words = Vec::with_capacity(n);
                    let bytes = ci.pCode as *const u8;
                    for i in 0..n {
                        words.push(core::ptr::read_unaligned(bytes.add(i * 4) as *const u32));
                    }
                    inline_words = Some(words);
                }
            }
        }
    });
    inline_words.map(|w| (None, w))
}

pub(crate) unsafe fn extract_pipeline_create_flags2(
    flags: sys::VkPipelineCreateFlags,
    p_next: *const c_void,
) -> sys::VkPipelineCreateFlags2 {
    let mut out = flags as u64;
    walk_pnext(p_next, |node| {
        if (*node).sType == sys::VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO {
            let f2 = &*(node as *const sys::VkPipelineCreateFlags2CreateInfo);
            out = f2.flags;
        }
    });
    out
}


/// Extract a canonical uncompiled `GraphicsPipelineLibraryPart` from a
/// `VkGraphicsPipelineCreateInfo` (merging any referenced `VkPipelineLibraryCreateInfoKHR`
/// libraries), without running Cranelift. Used by both `vkCreateGraphicsPipelines` and
/// `vkGetPipelineKeyKHR`.
pub(crate) unsafe fn extract_graphics_part_uncompiled(
    dev: &VrooomDevice,
    ci: &sys::VkGraphicsPipelineCreateInfo,
    is_library: bool,
) -> Result<(GraphicsPipelineLibraryPart, [Option<GenHandle>; 3]), sys::VkResult> {
    let mut gpl_flags: sys::VkGraphicsPipelineLibraryFlagsEXT = 0;
    let mut lib_handles: Vec<GenHandle> = Vec::new();
    let mut color_att_locs_ci: Option<[u32; MAX_COLOR_ATTACHMENTS]> = None;

    walk_pnext(ci.pNext, |node| match (*node).sType {
        sys::VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT => {
            let gpl = &*(node as *const sys::VkGraphicsPipelineLibraryCreateInfoEXT);
            gpl_flags = gpl.flags;
        }
        sys::VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR => {
            let pl = &*(node as *const sys::VkPipelineLibraryCreateInfoKHR);
            if !pl.pLibraries.is_null() {
                for k in 0..pl.libraryCount as usize {
                    lib_handles.push(GenHandle::from_raw_handle(*pl.pLibraries.add(k)));
                }
            }
        }
        sys::VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO => {
            let info = &*(node as *const sys::VkRenderingAttachmentLocationInfo);
            let mut locs = [0u32, 1, 2, 3, 4, 5, 6, 7];
            if !info.pColorAttachmentLocations.is_null() {
                let cnt = (info.colorAttachmentCount as usize).min(MAX_COLOR_ATTACHMENTS);
                for k in 0..cnt {
                    locs[k] = *info.pColorAttachmentLocations.add(k);
                }
            }
            color_att_locs_ci = Some(locs);
        }
        _ => {}
    });

    let mut part = GraphicsPipelineLibraryPart::default();
    if !lib_handles.is_empty() {
        let pipes = dev.pools.pipelines.lock().unpoisoned();
        for lh in &lib_handles {
            if let Some(ps) = pipes.get(lh.slot(), lh.generation()) {
                if let Some(ref gl) = ps.graphics_library {
                    part.merge_from(gl);
                }
            }
        }
    }

    let own_flags = if is_library {
        if gpl_flags != 0 {
            gpl_flags
        } else if lib_handles.is_empty() {
            GPL_ALL_SUBSETS
        } else {
            0
        }
    } else if lib_handles.is_empty() {
        GPL_ALL_SUBSETS
    } else {
        GPL_ALL_SUBSETS & !part.flags
    };
    part.flags |= own_flags;

    if !ci.layout.is_null() {
        let pl_h = GenHandle::from_raw_handle(ci.layout);
        let pls = dev.pools.pipeline_layouts.lock().unpoisoned();
        if let Some(pl) = pls.get(pl_h.slot(), pl_h.generation()) {
            for &entry in &pl.binding_remap {
                if !part.binding_remap.contains(&entry) {
                    part.binding_remap.push(entry);
                }
            }
        }
    }

    // Dynamic states always accumulate across libraries and final pipeline.
    if !ci.pDynamicState.is_null() {
        let ds = &*ci.pDynamicState;
        if !ds.pDynamicStates.is_null() {
            for k in 0..ds.dynamicStateCount as usize {
                match *ds.pDynamicStates.add(k) {
                    sys::VK_DYNAMIC_STATE_VIEWPORT => part.dynamic_state_mask |= DYN_VIEWPORT,
                    sys::VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT => {
                        part.dynamic_state_mask |= DYN_VIEWPORT | DYN_VIEWPORT_WITH_COUNT
                    }
                    sys::VK_DYNAMIC_STATE_SCISSOR => part.dynamic_state_mask |= DYN_SCISSOR,
                    sys::VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT => {
                        part.dynamic_state_mask |= DYN_SCISSOR | DYN_SCISSOR_WITH_COUNT
                    }
                    sys::VK_DYNAMIC_STATE_LINE_WIDTH => part.dynamic_state_mask |= DYN_LINE_WIDTH,
                    sys::VK_DYNAMIC_STATE_DEPTH_BIAS => part.dynamic_state_mask |= DYN_DEPTH_BIAS,
                    sys::VK_DYNAMIC_STATE_BLEND_CONSTANTS => {
                        part.dynamic_state_mask |= DYN_BLEND_CONSTANTS
                    }
                    sys::VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK => {
                        part.dynamic_state_mask |= DYN_STENCIL_COMPARE_MASK
                    }
                    sys::VK_DYNAMIC_STATE_STENCIL_WRITE_MASK => {
                        part.dynamic_state_mask |= DYN_STENCIL_WRITE_MASK
                    }
                    sys::VK_DYNAMIC_STATE_STENCIL_REFERENCE => {
                        part.dynamic_state_mask |= DYN_STENCIL_REFERENCE
                    }
                    sys::VK_DYNAMIC_STATE_CULL_MODE => part.dynamic_state_mask |= DYN_CULL_MODE,
                    sys::VK_DYNAMIC_STATE_FRONT_FACE => part.dynamic_state_mask |= DYN_FRONT_FACE,
                    sys::VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY => {
                        part.dynamic_state_mask |= DYN_PRIMITIVE_TOPOLOGY
                    }
                    sys::VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE => {
                        part.dynamic_state_mask |= DYN_DEPTH_TEST_ENABLE
                    }
                    sys::VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE => {
                        part.dynamic_state_mask |= DYN_DEPTH_WRITE_ENABLE
                    }
                    sys::VK_DYNAMIC_STATE_DEPTH_COMPARE_OP => {
                        part.dynamic_state_mask |= DYN_DEPTH_COMPARE_OP
                    }
                    sys::VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE => {
                        part.dynamic_state_mask |= DYN_STENCIL_TEST_ENABLE
                    }
                    sys::VK_DYNAMIC_STATE_STENCIL_OP => part.dynamic_state_mask |= DYN_STENCIL_OP,
                    sys::VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE => {
                        part.dynamic_state_mask |= DYN_RASTERIZER_DISCARD_ENABLE
                    }
                    sys::VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE => {
                        part.dynamic_state_mask |= DYN_DEPTH_BIAS_ENABLE
                    }
                    sys::VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE => {
                        part.dynamic_state_mask |= DYN_PRIMITIVE_RESTART_ENABLE
                    }
                    sys::VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_EXT => {
                        part.dynamic_state_mask |= DYN_SAMPLE_LOCATIONS_EXT
                    }
                    sys::VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE => {
                        part.dynamic_state_mask |= DYN_VERTEX_INPUT_BINDING_STRIDE
                    }
                    sys::VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE => {
                        part.dynamic_state_mask |= DYN_DEPTH_BOUNDS_TEST_ENABLE
                    }
                    sys::VK_DYNAMIC_STATE_DEPTH_BOUNDS => {
                        part.dynamic_state_mask |= DYN_DEPTH_BOUNDS
                    }
                    sys::VK_DYNAMIC_STATE_LOGIC_OP_EXT => {
                        part.dynamic_state_mask |= DYN_LOGIC_OP_EXT
                    }
                    sys::VK_DYNAMIC_STATE_PATCH_CONTROL_POINTS_EXT => {
                        part.dynamic_state_mask |= DYN_PATCH_CONTROL_POINTS_EXT
                    }
                    sys::VK_DYNAMIC_STATE_VERTEX_INPUT_EXT => {
                        part.dynamic_state_mask |= DYN_VERTEX_INPUT_EXT
                    }
                    sys::VK_DYNAMIC_STATE_LINE_STIPPLE => {
                        part.dynamic_state_mask |= DYN_LINE_STIPPLE
                    }
                    sys::VK_DYNAMIC_STATE_LINE_STIPPLE_ENABLE_EXT => {
                        part.dynamic_state_mask |= DYN_LINE_STIPPLE_ENABLE_EXT
                    }
                    _ => {}
                }
            }
        }
    }

    let mut stage_sm_handles: [Option<GenHandle>; 3] = [None; 3];
    let has_pre_rast =
        (own_flags & sys::VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT) != 0;
    let has_fs = (own_flags & sys::VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT) != 0;
    let has_vi =
        (own_flags & sys::VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT) != 0;
    let has_fo =
        (own_flags & sys::VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT) != 0;

    if (has_pre_rast || has_fs) && !ci.pStages.is_null() {
        for s in 0..ci.stageCount as usize {
            let st = &*ci.pStages.add(s);
            if st.stage != sys::VK_SHADER_STAGE_VERTEX_BIT
                && st.stage != sys::VK_SHADER_STAGE_GEOMETRY_BIT
                && st.stage != sys::VK_SHADER_STAGE_FRAGMENT_BIT
            {
                return Err(sys::VK_ERROR_FEATURE_NOT_PRESENT);
            }
        }
        for s in 0..ci.stageCount as usize {
            let st = &*ci.pStages.add(s);
            let Some((sm_h_opt, words)) = extract_stage_spirv_words(dev, st) else {
                return Err(sys::VK_ERROR_INITIALIZATION_FAILED);
            };
            let entry_name = if st.pName.is_null() {
                "main".to_string()
            } else {
                CStr::from_ptr(st.pName)
                    .to_str()
                    .unwrap_or("main")
                    .to_string()
            };
            let spec_map = extract_spec_overrides(st.pSpecializationInfo);
            let mut spec_overrides: Vec<(u32, u64)> =
                spec_map.iter().map(|(&k, &v)| (k, v)).collect();
            spec_overrides.sort_unstable_by_key(|&(k, _)| k);
            let raw = RawStageDesc {
                words,
                entry_name,
                spec_overrides,
            };
            if st.stage == sys::VK_SHADER_STAGE_VERTEX_BIT && has_pre_rast {
                part.vs_raw = Some(raw);
                part.vs = None;
                stage_sm_handles[0] = sm_h_opt;
            } else if st.stage == sys::VK_SHADER_STAGE_GEOMETRY_BIT && has_pre_rast {
                part.gs_raw = Some(raw);
                part.gs = None;
                stage_sm_handles[1] = sm_h_opt;
            } else if st.stage == sys::VK_SHADER_STAGE_FRAGMENT_BIT && has_fs {
                part.fs_raw = Some(raw);
                part.fs = None;
                stage_sm_handles[2] = sm_h_opt;
            }
        }
    }

    if has_vi {
        part.vertex_bindings = [None; 16];
        part.vertex_attrs = [None; 16];
        part.vertex_attr_count = 0;
        if !ci.pVertexInputState.is_null() {
            let vi = &*ci.pVertexInputState;
            if !vi.pVertexBindingDescriptions.is_null() {
                for b in 0..vi.vertexBindingDescriptionCount as usize {
                    let d = &*vi.pVertexBindingDescriptions.add(b);
                    if (d.binding as usize) < 16 {
                        part.vertex_bindings[d.binding as usize] = Some(VertexBindingDesc {
                            binding: d.binding,
                            stride: d.stride,
                            input_rate: d.inputRate,
                            divisor: 1,
                        });
                    }
                }
            }
            if !vi.pVertexAttributeDescriptions.is_null() {
                for a in 0..(vi.vertexAttributeDescriptionCount as usize).min(16) {
                    let d = &*vi.pVertexAttributeDescriptions.add(a);
                    part.vertex_attrs[part.vertex_attr_count] = Some(VertexAttrDesc {
                        location: d.location,
                        binding: d.binding,
                        format: d.format,
                        offset: d.offset,
                    });
                    part.vertex_attr_count += 1;
                }
            }
            walk_pnext(vi.pNext, |node| {
                if (*node).sType
                    == sys::VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO
                {
                    let div =
                        &*(node as *const sys::VkPipelineVertexInputDivisorStateCreateInfo);
                    if !div.pVertexBindingDivisors.is_null() {
                        for k in 0..div.vertexBindingDivisorCount as usize {
                            let d = &*div.pVertexBindingDivisors.add(k);
                            if (d.binding as usize) < 16 {
                                if let Some(ref mut vb) = part.vertex_bindings[d.binding as usize] {
                                    vb.divisor = d.divisor;
                                }
                            }
                        }
                    }
                }
            });
        }
        if !ci.pInputAssemblyState.is_null() {
            let ia = &*ci.pInputAssemblyState;
            part.topology = ia.topology;
            part.primitive_restart_enable = ia.primitiveRestartEnable != 0;
        }
    }

    if has_pre_rast {
        part.pre_raster_view_index_from_device_index =
            (ci.flags & sys::VK_PIPELINE_CREATE_VIEW_INDEX_FROM_DEVICE_INDEX_BIT) != 0;
        if !ci.pRasterizationState.is_null() {
            let rs = &*ci.pRasterizationState;
            let mut pv_last = false;
            let mut rast_stream = 0u32;
            let mut l_mode = 0u32;
            let mut l_stip_en = false;
            let mut l_stip_fac = 1u32;
            let mut l_stip_pat = 0xFFFFu16;
            walk_pnext(rs.pNext, |node| {
                if (*node).sType
                    == sys::VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT
                {
                    let pv = &*(node
                        as *const sys::VkPipelineRasterizationProvokingVertexStateCreateInfoEXT);
                    pv_last =
                        pv.provokingVertexMode == sys::VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;
                } else if (*node).sType
                    == sys::VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_STREAM_CREATE_INFO_EXT
                {
                    let st = &*(node
                        as *const sys::VkPipelineRasterizationStateStreamCreateInfoEXT);
                    rast_stream = st.rasterizationStream;
                } else if (*node).sType
                    == sys::VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO
                {
                    let ls = &*(node as *const sys::VkPipelineRasterizationLineStateCreateInfo);
                    l_mode = ls.lineRasterizationMode as u32;
                    l_stip_en = ls.stippledLineEnable != 0;
                    l_stip_fac = ls.lineStippleFactor.max(1);
                    l_stip_pat = ls.lineStipplePattern;
                }
            });
            part.cull_mode = vk_cull_mode_to_rast(rs.cullMode);
            part.front_face = vk_front_face_to_rast(rs.frontFace);
            part.polygon_mode = rs.polygonMode;
            part.rasterizer_discard_enable = rs.rasterizerDiscardEnable != 0;
            part.depth_clamp_enable = rs.depthClampEnable != 0;
            part.depth_bias_enable = rs.depthBiasEnable != 0;
            part.depth_bias_constant = rs.depthBiasConstantFactor;
            part.depth_bias_clamp = rs.depthBiasClamp;
            part.depth_bias_slope = rs.depthBiasSlopeFactor;
            part.line_width = rs.lineWidth.max(1.0);
            part.line_rasterization_mode = l_mode;
            part.stippled_line_enable = l_stip_en;
            part.line_stipple_factor = l_stip_fac;
            part.line_stipple_pattern = l_stip_pat;
            part.provoking_vertex_last = pv_last;
            part.rasterization_stream = rast_stream;
        }
        let dyn_viewport = (part.dynamic_state_mask & DYN_VIEWPORT) != 0;
        let dyn_scissor = (part.dynamic_state_mask & DYN_SCISSOR) != 0;
        let rast_discard_static = part.rasterizer_discard_enable
            && (part.dynamic_state_mask & DYN_RASTERIZER_DISCARD_ENABLE) == 0;
        if !rast_discard_static && !ci.pViewportState.is_null() {
            let vps = &*ci.pViewportState;
            let mut neg_one = false;
            walk_pnext(vps.pNext, |node| {
                if (*node).sType
                    == sys::VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT
                {
                    let dcc =
                        &*(node as *const sys::VkPipelineViewportDepthClipControlCreateInfoEXT);
                    neg_one = dcc.negativeOneToOne != 0;
                }
            });
            part.negative_one_to_one = neg_one;
            let dyn_vp_cnt = (part.dynamic_state_mask & DYN_VIEWPORT_WITH_COUNT) != 0;
            let dyn_sc_cnt = (part.dynamic_state_mask & DYN_SCISSOR_WITH_COUNT) != 0;
            if !dyn_vp_cnt && vps.viewportCount > 0 {
                part.static_viewport_count = (vps.viewportCount as usize).min(MAX_VIEWPORTS) as u8;
            }
            if !dyn_sc_cnt && vps.scissorCount > 0 {
                part.static_scissor_count = (vps.scissorCount as usize).min(MAX_VIEWPORTS) as u8;
            }
            if !dyn_viewport && vps.viewportCount > 0 && !vps.pViewports.is_null() {
                let n = (vps.viewportCount as usize).min(MAX_VIEWPORTS);
                for k in 0..n {
                    let vp = &*vps.pViewports.add(k);
                    part.static_viewports[k] = Some(Viewport {
                        x: vp.x,
                        y: vp.y,
                        width: vp.width,
                        height: vp.height,
                        min_depth: vp.minDepth,
                        max_depth: vp.maxDepth,
                        negative_one_to_one: neg_one,
                    });
                }
            }
            if !dyn_scissor && vps.scissorCount > 0 && !vps.pScissors.is_null() {
                let n = (vps.scissorCount as usize).min(MAX_VIEWPORTS);
                for k in 0..n {
                    let sc = &*vps.pScissors.add(k);
                    part.static_scissors[k] = Some(PixelRect {
                        min_x: sc.offset.x,
                        min_y: sc.offset.y,
                        max_x: (sc.offset.x as i64 + sc.extent.width as i64)
                            .clamp(i32::MIN as i64, i32::MAX as i64)
                            as i32,
                        max_y: (sc.offset.y as i64 + sc.extent.height as i64)
                            .clamp(i32::MIN as i64, i32::MAX as i64)
                            as i32,
                    });
                }
            }
        }
    }

    let parse_multisample = |ms: &sys::VkPipelineMultisampleStateCreateInfo, dyn_sl: bool| {
        let rsamp = if ms.rasterizationSamples >= sys::VK_SAMPLE_COUNT_4_BIT {
            4u32
        } else {
            1u32
        };
        let smask = if !ms.pSampleMask.is_null() {
            *ms.pSampleMask
        } else {
            u32::MAX
        };
        let mut sl_enable = false;
        let mut sl_static = None;
        walk_pnext(ms.pNext, |node| {
            if (*node).sType
                == sys::VK_STRUCTURE_TYPE_PIPELINE_SAMPLE_LOCATIONS_STATE_CREATE_INFO_EXT
            {
                let psl = &*(node as *const sys::VkPipelineSampleLocationsStateCreateInfoEXT);
                sl_enable = psl.sampleLocationsEnable != 0;
                if sl_enable && !dyn_sl {
                    let sli = &psl.sampleLocationsInfo;
                    let n = sli.sampleLocationsPerPixel.clamp(1, 4) as u8;
                    if !sli.pSampleLocations.is_null() && sli.sampleLocationsCount > 0 {
                        let cnt = (sli.sampleLocationsCount as usize).min(4);
                        let mut coords = [(0.5f32, 0.5f32); 4];
                        for k in 0..cnt {
                            let loc = &*sli.pSampleLocations.add(k);
                            coords[k] = (loc.x, loc.y);
                        }
                        sl_static = Some(SampleLocations::from_f32(n, &coords[..cnt]));
                    }
                }
            }
        });
        (
            rsamp,
            ms.sampleShadingEnable != 0,
            ms.minSampleShading,
            smask,
            ms.alphaToCoverageEnable != 0,
            ms.alphaToOneEnable != 0,
            sl_enable,
            sl_static,
        )
    };
    let dyn_sl = (part.dynamic_state_mask & DYN_SAMPLE_LOCATIONS_EXT) != 0;
    let rast_discard_static = part.rasterizer_discard_enable
        && (part.dynamic_state_mask & DYN_RASTERIZER_DISCARD_ENABLE) == 0;

    if has_fs {
        part.frag_view_index_from_device_index =
            (ci.flags & sys::VK_PIPELINE_CREATE_VIEW_INDEX_FROM_DEVICE_INDEX_BIT) != 0;
        if !rast_discard_static && !ci.pDepthStencilState.is_null() {
            let dss = &*ci.pDepthStencilState;
            part.depth_test_enable = dss.depthTestEnable != 0;
            part.depth_write_enable = dss.depthWriteEnable != 0;
            part.depth_compare_op = dss.depthCompareOp;
            part.depth_bounds_test_enable = dss.depthBoundsTestEnable != 0;
            part.min_depth_bounds = dss.minDepthBounds;
            part.max_depth_bounds = dss.maxDepthBounds;
            part.stencil_test_enable = dss.stencilTestEnable != 0;
            part.stencil_front = StencilFaceState::from(&dss.front);
            part.stencil_back = StencilFaceState::from(&dss.back);
        }
        if !rast_discard_static && !ci.pMultisampleState.is_null() {
            let (rsamp, ss_en, min_ss, smask, _, _, sl_en, sl_st) =
                parse_multisample(&*ci.pMultisampleState, dyn_sl);
            part.has_fs_multisample = true;
            part.fs_rasterization_samples = rsamp;
            part.fs_sample_shading_enable = ss_en;
            part.fs_min_sample_shading = min_ss;
            part.fs_sample_mask = smask;
            part.fs_sample_locations_enable = sl_en;
            part.fs_static_sample_locations = sl_st;
        }
    }

    if has_fo {
        let dyn_blend_constants = (part.dynamic_state_mask & DYN_BLEND_CONSTANTS) != 0;
        part.blends = [ColorBlendState::default(); MAX_COLOR_ATTACHMENTS];
        part.color_blend_count = 0;
        part.logic_op_enable = false;
        part.logic_op = sys::VK_LOGIC_OP_COPY;
        part.static_blend_constants = if dyn_blend_constants {
            None
        } else {
            Some([0.0f32; 4])
        };
        if !rast_discard_static && !ci.pColorBlendState.is_null() {
            let cbs = &*ci.pColorBlendState;
            part.logic_op_enable = cbs.logicOpEnable != 0;
            part.logic_op = cbs.logicOp;
            if !dyn_blend_constants {
                part.static_blend_constants = Some(cbs.blendConstants);
            }
            if cbs.attachmentCount > 0 && !cbs.pAttachments.is_null() {
                part.color_blend_count =
                    (cbs.attachmentCount as usize).min(MAX_COLOR_ATTACHMENTS);
                for bi in 0..part.color_blend_count {
                    let att = &*cbs.pAttachments.add(bi);
                    part.blends[bi] = ColorBlendState {
                        enable: att.blendEnable != 0,
                        src_color: att.srcColorBlendFactor,
                        dst_color: att.dstColorBlendFactor,
                        color_op: att.colorBlendOp,
                        src_alpha: att.srcAlphaBlendFactor,
                        dst_alpha: att.dstAlphaBlendFactor,
                        alpha_op: att.alphaBlendOp,
                        write_mask: att.colorWriteMask,
                    };
                }
            }
        }
        if !rast_discard_static && !ci.pMultisampleState.is_null() {
            let (rsamp, ss_en, min_ss, smask, a2c, a2o, sl_en, sl_st) =
                parse_multisample(&*ci.pMultisampleState, dyn_sl);
            part.rasterization_samples = rsamp;
            part.sample_shading_enable = ss_en;
            part.min_sample_shading = min_ss;
            part.sample_mask = smask;
            part.alpha_to_coverage_enable = a2c;
            part.alpha_to_one_enable = a2o;
            part.sample_locations_enable = sl_en;
            part.static_sample_locations = sl_st;
        }
        if color_att_locs_ci.is_some() {
            part.color_attachment_locations = color_att_locs_ci;
        }
    } else if color_att_locs_ci.is_some() {
        part.color_attachment_locations = color_att_locs_ci;
    }

    Ok((part, stage_sm_handles))
}

/// Compute a deterministic 256-bit `VK_KHR_pipeline_binary` key for any
/// `VkPipelineCreateInfoKHR` (compute or graphics).
pub(crate) unsafe fn compute_pipeline_key_from_create_info(
    dev: &VrooomDevice,
    p_pipeline_create_info: *const sys::VkPipelineCreateInfoKHR,
) -> Option<[u8; 32]> {
    if p_pipeline_create_info.is_null() {
        return Some(pipeline_bin::GLOBAL_PIPELINE_BINARY_KEY);
    }
    let mut key_out: Option<[u8; 32]> = None;
    walk_pnext((*p_pipeline_create_info).pNext, |node| {
        if key_out.is_some() {
            return;
        }
        if (*node).sType == sys::VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO {
            let ci = &*(node as *const sys::VkComputePipelineCreateInfo);
            if let Some((_, words)) = extract_stage_spirv_words(dev, &ci.stage) {
                let entry_name = if ci.stage.pName.is_null() {
                    "main"
                } else {
                    CStr::from_ptr(ci.stage.pName).to_str().unwrap_or("main")
                };
                let spec_map = extract_spec_overrides(ci.stage.pSpecializationInfo);
                let mut spec_key: Vec<(u32, u64)> =
                    spec_map.iter().map(|(&k, &v)| (k, v)).collect();
                spec_key.sort_unstable_by_key(|&(k, _)| k);
                let binding_remap: Vec<(u32, u32, u32)> = {
                    let pl_h = GenHandle::from_raw_handle(ci.layout);
                    let pls = dev.pools.pipeline_layouts.lock().unpoisoned();
                    pls.get(pl_h.slot(), pl_h.generation())
                        .map(|pl| pl.binding_remap.clone())
                        .unwrap_or_default()
                };
                let subgroup_size = extract_compute_subgroup_size(&ci.stage).unwrap_or(4);
                let data = pipeline_bin::serialize_compute_binary(
                    &words,
                    entry_name,
                    &spec_key,
                    &binding_remap,
                    subgroup_size,
                );
                key_out = Some(pipeline_bin::hash_256(b"CMP", &data));
            }
        } else if (*node).sType == sys::VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO {
            let ci = &*(node as *const sys::VkGraphicsPipelineCreateInfo);
            let pipe_flags = extract_pipeline_create_flags2(ci.flags, ci.pNext);
            let is_lib = (pipe_flags & sys::VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR) != 0;
            if let Ok((part, _)) = extract_graphics_part_uncompiled(dev, ci, is_lib) {
                let data = pipeline_bin::serialize_graphics_binary(&part);
                key_out = Some(pipeline_bin::hash_256(b"GFX", &data));
            }
        }
    });
    key_out
}

/// Whether static `minDepthBounds`/`maxDepthBounds` belong in the pipeline cache key.
#[inline]
pub(crate) fn static_depth_bounds_affect_pipeline_key(
    depth_bounds_test_enable: sys::VkBool32,
    dyn_depth_bounds: bool,
    dyn_depth_bounds_test_enable: bool,
) -> bool {
    !dyn_depth_bounds && (dyn_depth_bounds_test_enable || depth_bounds_test_enable != 0)
}

pub(crate) unsafe fn hash_graphics_pipeline_key(
    dev: &VrooomDevice,
    ci: &sys::VkGraphicsPipelineCreateInfo,
    binding_remap: &[(u32, u32, u32)],
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    fnv1a_update(&mut h, b"GRFX");
    fnv1a_update(&mut h, &ci.subpass.to_le_bytes());
    if !ci.pStages.is_null() {
        for s in 0..ci.stageCount as usize {
            let st = &*ci.pStages.add(s);
            fnv1a_update(&mut h, &(st.stage as u32).to_le_bytes());
            if let Some((_, words)) = extract_stage_spirv_words(dev, st) {
                for &w in &words {
                    fnv1a_update(&mut h, &w.to_le_bytes());
                }
            }
            if !st.pName.is_null() {
                fnv1a_update(&mut h, CStr::from_ptr(st.pName).to_bytes());
            }
            let spec = extract_spec_overrides(st.pSpecializationInfo);
            let mut sk: Vec<(u32, u64)> = spec.iter().map(|(&k, &v)| (k, v)).collect();
            sk.sort_unstable_by_key(|&(k, _)| k);
            for (k, v) in sk {
                fnv1a_update(&mut h, &k.to_le_bytes());
                fnv1a_update(&mut h, &v.to_le_bytes());
            }
        }
    }
    let mut dyn_rast_discard = false;
    let mut dyn_depth_bounds = false;
    let mut dyn_depth_bounds_test_enable = false;
    if !ci.pDynamicState.is_null() && !(*ci.pDynamicState).pDynamicStates.is_null() {
        let ds = &*ci.pDynamicState;
        for i in 0..ds.dynamicStateCount as usize {
            let st = *ds.pDynamicStates.add(i);
            if st == sys::VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE {
                dyn_rast_discard = true;
            }
            if st == sys::VK_DYNAMIC_STATE_DEPTH_BOUNDS {
                dyn_depth_bounds = true;
            }
            if st == sys::VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE {
                dyn_depth_bounds_test_enable = true;
            }
            fnv1a_update(&mut h, &(st as u32).to_le_bytes());
        }
    }
    if !ci.pInputAssemblyState.is_null() {
        let ia = &*ci.pInputAssemblyState;
        fnv1a_update(&mut h, &(ia.topology as u32).to_le_bytes());
        fnv1a_update(&mut h, &ia.primitiveRestartEnable.to_le_bytes());
    }
    let mut rast_discard_static = false;
    if !ci.pRasterizationState.is_null() {
        let rs = &*ci.pRasterizationState;
        rast_discard_static = rs.rasterizerDiscardEnable != 0 && !dyn_rast_discard;
        fnv1a_update(&mut h, &(rs.polygonMode as u32).to_le_bytes());
        fnv1a_update(&mut h, &rs.cullMode.to_le_bytes());
        fnv1a_update(&mut h, &(rs.frontFace as u32).to_le_bytes());
        fnv1a_update(&mut h, &rs.rasterizerDiscardEnable.to_le_bytes());
    }
    if !rast_discard_static && !ci.pMultisampleState.is_null() {
        let ms = &*ci.pMultisampleState;
        fnv1a_update(&mut h, &(ms.rasterizationSamples as u32).to_le_bytes());
        fnv1a_update(&mut h, &ms.sampleShadingEnable.to_le_bytes());
    }
    if !rast_discard_static && !ci.pDepthStencilState.is_null() {
        let ds = &*ci.pDepthStencilState;
        fnv1a_update(&mut h, &ds.depthTestEnable.to_le_bytes());
        fnv1a_update(&mut h, &ds.depthWriteEnable.to_le_bytes());
        fnv1a_update(&mut h, &(ds.depthCompareOp as u32).to_le_bytes());
        fnv1a_update(&mut h, &ds.depthBoundsTestEnable.to_le_bytes());
        // Vulkan §28.8: min/maxDepthBounds are ignored when the test is statically
        // disabled, or when VK_DYNAMIC_STATE_DEPTH_BOUNDS supplies them at draw time.
        if static_depth_bounds_affect_pipeline_key(
            ds.depthBoundsTestEnable,
            dyn_depth_bounds,
            dyn_depth_bounds_test_enable,
        ) {
            fnv1a_update(&mut h, &ds.minDepthBounds.to_le_bytes());
            fnv1a_update(&mut h, &ds.maxDepthBounds.to_le_bytes());
        }
        fnv1a_update(&mut h, &ds.stencilTestEnable.to_le_bytes());
    }
    if !rast_discard_static && !ci.pColorBlendState.is_null() {
        let cb = &*ci.pColorBlendState;
        fnv1a_update(&mut h, &cb.logicOpEnable.to_le_bytes());
        fnv1a_update(&mut h, &cb.attachmentCount.to_le_bytes());
        if !cb.pAttachments.is_null() {
            for i in 0..cb.attachmentCount as usize {
                let a = &*cb.pAttachments.add(i);
                fnv1a_update(&mut h, &a.blendEnable.to_le_bytes());
                fnv1a_update(&mut h, &(a.srcColorBlendFactor as u32).to_le_bytes());
                fnv1a_update(&mut h, &(a.dstColorBlendFactor as u32).to_le_bytes());
                fnv1a_update(&mut h, &a.colorWriteMask.to_le_bytes());
            }
        }
    }
    for &(s, b, d) in binding_remap {
        fnv1a_update(&mut h, &s.to_le_bytes());
        fnv1a_update(&mut h, &b.to_le_bytes());
        fnv1a_update(&mut h, &d.to_le_bytes());
    }
    h
}

pub(crate) unsafe fn fill_pipeline_creation_feedback(
    p_next: *const c_void,
    cache_hit: bool,
    total_ns: u64,
    stage_ns: &[u64],
) {
    let flags = sys::VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT
        | if cache_hit {
            sys::VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT
        } else {
            0
        };
    walk_pnext(p_next, |node| {
        if (*node).sType == sys::VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO {
            let fb = &*(node as *const sys::VkPipelineCreationFeedbackCreateInfo);
            if !fb.pPipelineCreationFeedback.is_null() {
                (*fb.pPipelineCreationFeedback).flags = flags;
                (*fb.pPipelineCreationFeedback).duration = total_ns;
            }
            if !fb.pPipelineStageCreationFeedbacks.is_null() {
                for i in 0..fb.pipelineStageCreationFeedbackCount as usize {
                    let sfb = &mut *fb.pPipelineStageCreationFeedbacks.add(i);
                    sfb.flags = flags;
                    sfb.duration = stage_ns.get(i).copied().unwrap_or(total_ns);
                }
            }
        }
    });
}


impl VrooomDriver {
    pub(crate) unsafe fn create_pipeline_cache(
        device: sys::VkDevice,
        p_create_info: *const sys::VkPipelineCacheCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_pipeline_cache: *mut sys::VkPipelineCache,
    ) -> sys::VkResult {
        if device.is_null() || p_pipeline_cache.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let cache = PipelineCacheState::default();
        if !p_create_info.is_null() {
            let ci = &*p_create_info;
            let hdr_sz = core::mem::size_of::<sys::VkPipelineCacheHeaderVersionOne>();
            if ci.initialDataSize >= hdr_sz + 8 {
                if let Some(bytes) =
                    checked_raw_slice(ci.pInitialData as *const u8, ci.initialDataSize)
                {
                    let mut hdr = sys::VkPipelineCacheHeaderVersionOne::default();
                    core::ptr::copy_nonoverlapping(
                        bytes.as_ptr(),
                        (&mut hdr as *mut sys::VkPipelineCacheHeaderVersionOne) as *mut u8,
                        hdr_sz,
                    );
                    if hdr.headerSize == hdr_sz as u32
                        && hdr.headerVersion == sys::VK_PIPELINE_CACHE_HEADER_VERSION_ONE
                        && hdr.vendorID == VROOOM_VENDOR_ID
                        && hdr.deviceID == VROOOM_DEVICE_ID
                        && hdr.pipelineCacheUUID == *b"VROOOM-PIPE-0001"
                    {
                        let cnt =
                            u64::from_le_bytes(bytes[hdr_sz..hdr_sz + 8].try_into().unwrap());
                        let max_cnt = ((bytes.len() - hdr_sz - 8) / 8) as u64;
                        let n = cnt.min(max_cnt) as usize;
                        let mut keys = cache.keys.lock().unpoisoned();
                        for k in 0..n {
                            let off = hdr_sz + 8 + k * 8;
                            let h = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
                            keys.insert(h);
                        }
                    }
                }
            }
        }
        let dev = &*(device as *const VrooomDevice);
        let mut guard = dev.pools.pipeline_caches.lock().unpoisoned();
        let Some((slot, gen)) = guard.insert(Arc::new(cache)) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_pipeline_cache =
            GenHandle::pack(HandleKind::PipelineCache, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn destroy_pipeline_cache(
        device: sys::VkDevice,
        pipeline_cache: sys::VkPipelineCache,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || pipeline_cache.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(pipeline_cache);
        dev.pools
            .remove_object_name(sys::VK_OBJECT_TYPE_PIPELINE_CACHE, h.0);
        if h.matches_kind(HandleKind::PipelineCache) {
            let mut guard = dev.pools.pipeline_caches.lock().unpoisoned();
            guard.remove(h.slot(), h.generation());
        }
    }

    pub(crate) unsafe fn get_pipeline_cache_data(
        device: sys::VkDevice,
        pipeline_cache: sys::VkPipelineCache,
        p_data_size: *mut usize,
        p_data: *mut c_void,
    ) -> sys::VkResult {
        if device.is_null() || p_data_size.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let hdr = sys::VkPipelineCacheHeaderVersionOne {
            headerSize: core::mem::size_of::<sys::VkPipelineCacheHeaderVersionOne>() as u32,
            headerVersion: sys::VK_PIPELINE_CACHE_HEADER_VERSION_ONE,
            vendorID: VROOOM_VENDOR_ID,
            deviceID: VROOOM_DEVICE_ID,
            pipelineCacheUUID: *b"VROOOM-PIPE-0001",
        };
        let hdr_sz = core::mem::size_of::<sys::VkPipelineCacheHeaderVersionOne>();
        let dev = &*(device as *const VrooomDevice);
        let cache_arc = if !pipeline_cache.is_null() {
            let h = GenHandle::from_raw_handle(pipeline_cache);
            if h.matches_kind(HandleKind::PipelineCache) {
                dev.pools
                    .pipeline_caches
                    .lock()
                    .unpoisoned()
                    .get(h.slot(), h.generation())
                    .cloned()
            } else {
                None
            }
        } else {
            None
        };
        let mut sorted_keys: Vec<u64> = cache_arc
            .map(|c| c.keys.lock().unpoisoned().iter().copied().collect())
            .unwrap_or_default();
        sorted_keys.sort_unstable();
        let total_sz = hdr_sz + 8 + sorted_keys.len() * 8;
        if p_data.is_null() {
            *p_data_size = total_sz;
            return sys::VK_SUCCESS;
        }
        if *p_data_size < hdr_sz {
            *p_data_size = 0;
            return sys::VK_INCOMPLETE;
        }
        let Some(dst) = checked_raw_slice_mut(p_data as *mut u8, *p_data_size) else {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        };
        core::ptr::copy_nonoverlapping(
            (&hdr as *const sys::VkPipelineCacheHeaderVersionOne) as *const u8,
            dst.as_mut_ptr(),
            hdr_sz,
        );
        if *p_data_size < total_sz {
            if *p_data_size >= hdr_sz + 8 {
                let fit = (*p_data_size - hdr_sz - 8) / 8;
                dst[hdr_sz..hdr_sz + 8].copy_from_slice(&(fit as u64).to_le_bytes());
                for (k, &h) in sorted_keys.iter().take(fit).enumerate() {
                    let off = hdr_sz + 8 + k * 8;
                    dst[off..off + 8].copy_from_slice(&h.to_le_bytes());
                }
                *p_data_size = hdr_sz + 8 + fit * 8;
            } else {
                *p_data_size = hdr_sz;
            }
            return sys::VK_INCOMPLETE;
        }
        dst[hdr_sz..hdr_sz + 8].copy_from_slice(&(sorted_keys.len() as u64).to_le_bytes());
        for (k, &h) in sorted_keys.iter().enumerate() {
            let off = hdr_sz + 8 + k * 8;
            dst[off..off + 8].copy_from_slice(&h.to_le_bytes());
        }
        *p_data_size = total_sz;
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn merge_pipeline_caches(
        device: sys::VkDevice,
        dst_cache: sys::VkPipelineCache,
        src_cache_count: u32,
        p_src_caches: *const sys::VkPipelineCache,
    ) -> sys::VkResult {
        if device.is_null() || dst_cache.is_null() || p_src_caches.is_null() {
            return sys::VK_SUCCESS;
        }
        let dev = &*(device as *const VrooomDevice);
        let dst_h = GenHandle::from_raw_handle(dst_cache);
        if !dst_h.matches_kind(HandleKind::PipelineCache) {
            return sys::VK_SUCCESS;
        }
        let dst = {
            let g = dev.pools.pipeline_caches.lock().unpoisoned();
            g.get(dst_h.slot(), dst_h.generation()).cloned()
        };
        let Some(dst) = dst else {
            return sys::VK_SUCCESS;
        };
        for i in 0..src_cache_count as usize {
            let src_raw = *p_src_caches.add(i);
            if src_raw.is_null() || src_raw == dst_cache {
                continue;
            }
            let src_h = GenHandle::from_raw_handle(src_raw);
            if !src_h.matches_kind(HandleKind::PipelineCache) {
                continue;
            }
            let src = {
                let g = dev.pools.pipeline_caches.lock().unpoisoned();
                g.get(src_h.slot(), src_h.generation()).cloned()
            };
            if let Some(src) = src {
                let src_keys: Vec<u64> = src.keys.lock().unpoisoned().iter().copied().collect();
                dst.keys.lock().unpoisoned().extend(src_keys);
            }
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn create_compute_pipelines(
        device: sys::VkDevice,
        pipeline_cache: sys::VkPipelineCache,
        create_info_count: u32,
        p_create_infos: *const sys::VkComputePipelineCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_pipelines: *mut sys::VkPipeline,
    ) -> sys::VkResult {
        if device.is_null() || p_create_infos.is_null() || p_pipelines.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        for i in 0..create_info_count as usize {
            *p_pipelines.add(i) = core::ptr::null_mut();
        }
        let mut overall_res = sys::VK_SUCCESS;
        for i in 0..create_info_count as usize {
            let _trace_pipe = perfetto::scope_frame(
                perfetto::Category::Jit,
                perfetto::EventName::CompileComputePipeline,
            );
            let t_pipe = Instant::now();
            let ci = &*p_create_infos.add(i);
            let pipe_flags = extract_pipeline_create_flags2(ci.flags, ci.pNext);
            let mut bin_handles: Vec<GenHandle> = Vec::new();
            walk_pnext(ci.pNext, |node| {
                if (*node).sType == sys::VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR {
                    let bi = &*(node as *const sys::VkPipelineBinaryInfoKHR);
                    if !bi.pPipelineBinaries.is_null() {
                        for k in 0..bi.binaryCount as usize {
                            bin_handles.push(GenHandle::from_raw_handle(*bi.pPipelineBinaries.add(k)));
                        }
                    }
                }
            });

            let (
                sm_h_opt,
                words,
                entry_name,
                spec_key,
                spec_overrides,
                binding_remap,
                subgroup_size,
                from_binary,
            ) = if !bin_handles.is_empty() {
                let bh = bin_handles[0];
                let data = {
                    let bins = dev.pools.pipeline_binaries.lock().unpoisoned();
                    bins.get(bh.slot(), bh.generation()).map(|b| b.data.clone())
                };
                let Some(bytes) = data else {
                    return sys::VK_ERROR_INITIALIZATION_FAILED;
                };
                let Some((w, en, sk, remap, sg_sz)) =
                    pipeline_bin::deserialize_compute_binary(&bytes)
                else {
                    return sys::VK_ERROR_INITIALIZATION_FAILED;
                };
                let smap: HashMap<u32, u64> = sk.iter().copied().collect();
                (None, w, en, sk, smap, remap, sg_sz, true)
            } else {
                let Some(sg_sz) = extract_compute_subgroup_size(&ci.stage) else {
                    return sys::VK_ERROR_INITIALIZATION_FAILED;
                };
                let Some((sm_h_opt, words)) = extract_stage_spirv_words(dev, &ci.stage) else {
                    return sys::VK_ERROR_INITIALIZATION_FAILED;
                };
                let entry_name = if ci.stage.pName.is_null() {
                    "main".to_string()
                } else {
                    CStr::from_ptr(ci.stage.pName)
                        .to_str()
                        .unwrap_or("main")
                        .to_string()
                };
                let spec_overrides = extract_spec_overrides(ci.stage.pSpecializationInfo);
                let mut spec_key: Vec<(u32, u64)> =
                    spec_overrides.iter().map(|(&k, &v)| (k, v)).collect();
                spec_key.sort_unstable_by_key(|&(k, _)| k);
                let binding_remap: Vec<(u32, u32, u32)> = {
                    let pl_h = GenHandle::from_raw_handle(ci.layout);
                    let pls = dev.pools.pipeline_layouts.lock().unpoisoned();
                    pls.get(pl_h.slot(), pl_h.generation())
                        .map(|pl| pl.binding_remap.clone())
                        .unwrap_or_default()
                };
                (
                    sm_h_opt,
                    words,
                    entry_name,
                    spec_key,
                    spec_overrides,
                    binding_remap,
                    sg_sz,
                    false,
                )
            };

            let pipe_hash = hash_compute_pipeline_key(
                &words,
                &entry_name,
                &spec_key,
                &binding_remap,
                subgroup_size,
            );
            let cache_arc = if !pipeline_cache.is_null() {
                let ch = GenHandle::from_raw_handle(pipeline_cache);
                if ch.matches_kind(HandleKind::PipelineCache) {
                    dev.pools
                        .pipeline_caches
                        .lock()
                        .unpoisoned()
                        .get(ch.slot(), ch.generation())
                        .cloned()
                } else {
                    None
                }
            } else {
                None
            };
            let cache_hit = if !from_binary {
                cache_arc
                    .as_ref()
                    .is_some_and(|c| c.keys.lock().unpoisoned().contains(&pipe_hash))
            } else {
                false
            };
            let fail_on_compile =
                (pipe_flags & sys::VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) != 0;
            if fail_on_compile && !cache_hit && !from_binary {
                let ns = t_pipe.elapsed().as_nanos().max(1) as u64;
                fill_pipeline_creation_feedback(ci.pNext, false, ns, &[ns]);
                overall_res = sys::VK_PIPELINE_COMPILE_REQUIRED;
                if (pipe_flags & sys::VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT) != 0 {
                    return overall_res;
                }
                continue;
            }
            let cache_key = (
                entry_name.clone(),
                spec_key.clone(),
                binding_remap.clone(),
                subgroup_size,
            );
            let cached_cs = sm_h_opt.and_then(|sm_h| {
                let sms = dev.pools.shader_modules.lock().unpoisoned();
                sms.get(sm_h.slot(), sm_h.generation())
                    .and_then(|sm| sm.cs_cache.lock().unpoisoned().get(&cache_key).cloned())
            });
            let compiled = if let Some(c) = cached_cs {
                c
            } else {
                match compile_compute_shader_in_arena(
                    &dev.cp_shared.jit_arena,
                    &words,
                    &entry_name,
                    &spec_overrides,
                    &binding_remap,
                    subgroup_size,
                ) {
                    Ok(arc) => {
                        if let Some(sm_h) = sm_h_opt {
                            let sms = dev.pools.shader_modules.lock().unpoisoned();
                            if let Some(sm) = sms.get(sm_h.slot(), sm_h.generation()) {
                                sm.cs_cache
                                    .lock()
                                    .unpoisoned()
                                    .insert(cache_key, Arc::clone(&arc));
                            }
                        }
                        arc
                    }
                    Err(CompileError::OutOfMemory(msg)) => {
                        eprintln!("[vrooom] Cranelift compute shader OOM: {msg}");
                        return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                    }
                    Err(e) => {
                        eprintln!("[vrooom] Cranelift compute shader compile failed: {e:?}");
                        return sys::VK_ERROR_INITIALIZATION_FAILED;
                    }
                }
            };
            let capture_data = (pipe_flags & sys::VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR) != 0;
            let captured_bin = if capture_data || !dev.disable_pipeline_binary_internal_cache {
                let data = pipeline_bin::serialize_compute_binary(
                    &words,
                    &entry_name,
                    &spec_key,
                    &binding_remap,
                    subgroup_size,
                );
                let key = pipeline_bin::hash_256(b"CMP", &data);
                if !dev.disable_pipeline_binary_internal_cache {
                    let mut pbc = dev.pools.pipeline_binary_cache.lock().unpoisoned();
                    if pbc.len() >= 512 {
                        pbc.clear();
                    }
                    pbc.insert(key, data.clone());
                }
                if capture_data {
                    Some(PipelineBinaryState { key, data })
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(ref cache) = cache_arc {
                cache.keys.lock().unpoisoned().insert(pipe_hash);
            }
            let mut pipes = dev.pools.pipelines.lock().unpoisoned();
            let Some((slot, gen)) = pipes.insert(PipelineState {
                compute: Some(compiled),
                graphics: None,
                graphics_library: None,
                captured_binary: Mutex::new(captured_bin),
            }) else {
                return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
            };
            *p_pipelines.add(i) =
                GenHandle::pack(HandleKind::Pipeline, slot, gen).into_raw_handle();
            let ns = t_pipe.elapsed().as_nanos().max(1) as u64;
            fill_pipeline_creation_feedback(ci.pNext, cache_hit, ns, &[ns]);
        }
        overall_res
    }

    pub(crate) unsafe fn create_graphics_pipelines(
        device: sys::VkDevice,
        pipeline_cache: sys::VkPipelineCache,
        create_info_count: u32,
        p_create_infos: *const sys::VkGraphicsPipelineCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_pipelines: *mut sys::VkPipeline,
    ) -> sys::VkResult {
        if device.is_null() || p_create_infos.is_null() || p_pipelines.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        for i in 0..create_info_count as usize {
            *p_pipelines.add(i) = core::ptr::null_mut();
        }
        let pipe_t0 = if stats::enabled() {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut overall_res = sys::VK_SUCCESS;

        for i in 0..create_info_count as usize {
            let _trace_pipe = perfetto::scope_frame(
                perfetto::Category::Jit,
                perfetto::EventName::CompileGraphicsPipeline,
            );
            let t_one = Instant::now();
            let ci = &*p_create_infos.add(i);
            let pipe_flags = extract_pipeline_create_flags2(ci.flags, ci.pNext);
            let is_library = (pipe_flags & sys::VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR) != 0;

            let mut bin_handles: Vec<GenHandle> = Vec::new();
            walk_pnext(ci.pNext, |node| {
                if (*node).sType == sys::VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR {
                    let bi = &*(node as *const sys::VkPipelineBinaryInfoKHR);
                    if !bi.pPipelineBinaries.is_null() {
                        for k in 0..bi.binaryCount as usize {
                            bin_handles.push(GenHandle::from_raw_handle(*bi.pPipelineBinaries.add(k)));
                        }
                    }
                }
            });

            let from_binary = !bin_handles.is_empty();
            let (mut part, stage_sm_handles) = if from_binary {
                let bh = bin_handles[0];
                let data = {
                    let bins = dev.pools.pipeline_binaries.lock().unpoisoned();
                    bins.get(bh.slot(), bh.generation()).map(|b| b.data.clone())
                };
                let Some(bytes) = data else {
                    return sys::VK_ERROR_INITIALIZATION_FAILED;
                };
                let Some(p) = pipeline_bin::deserialize_graphics_binary(&bytes) else {
                    return sys::VK_ERROR_INITIALIZATION_FAILED;
                };
                (p, [None; 3])
            } else {
                match extract_graphics_part_uncompiled(dev, ci, is_library) {
                    Ok(v) => v,
                    Err(e) => return e,
                }
            };

            let pipe_hash = hash_graphics_pipeline_key(dev, ci, &part.binding_remap);
            let cache_arc = if !pipeline_cache.is_null() {
                let ch = GenHandle::from_raw_handle(pipeline_cache);
                if ch.matches_kind(HandleKind::PipelineCache) {
                    dev.pools
                        .pipeline_caches
                        .lock()
                        .unpoisoned()
                        .get(ch.slot(), ch.generation())
                        .cloned()
                } else {
                    None
                }
            } else {
                None
            };
            let cache_hit = if !from_binary {
                cache_arc
                    .as_ref()
                    .is_some_and(|c| c.keys.lock().unpoisoned().contains(&pipe_hash))
            } else {
                false
            };
            let fail_on_compile =
                (pipe_flags & sys::VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) != 0;
            if fail_on_compile && !cache_hit && !from_binary {
                let ns = t_one.elapsed().as_nanos().max(1) as u64;
                let stage_ns = vec![ns; ci.stageCount as usize];
                fill_pipeline_creation_feedback(ci.pNext, false, ns, &stage_ns);
                overall_res = sys::VK_PIPELINE_COMPILE_REQUIRED;
                if (pipe_flags & sys::VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT) != 0 {
                    return overall_res;
                }
                continue;
            }

            // Compile any uncompiled shader stage present in `part`.
            if part.vs.is_none() {
                if let Some(ref raw) = part.vs_raw {
                    let cache_key = (
                        raw.entry_name.clone(),
                        raw.spec_overrides.clone(),
                        part.binding_remap.clone(),
                    );
                    let cached = stage_sm_handles[0].and_then(|sm_h| {
                        let sms = dev.pools.shader_modules.lock().unpoisoned();
                        sms.get(sm_h.slot(), sm_h.generation())
                            .and_then(|sm| sm.vs_cache.lock().unpoisoned().get(&cache_key).cloned())
                    });
                    if let Some(c) = cached {
                        part.vs = Some(c);
                    } else {
                        let spec_map: HashMap<u32, u64> =
                            raw.spec_overrides.iter().copied().collect();
                        match compile_vertex_shader_in_arena(
                            &dev.cp_shared.jit_arena,
                            &raw.words,
                            &raw.entry_name,
                            &spec_map,
                            &part.binding_remap,
                        ) {
                            Ok(arc) => {
                                if let Some(sm_h) = stage_sm_handles[0] {
                                    let sms = dev.pools.shader_modules.lock().unpoisoned();
                                    if let Some(sm) = sms.get(sm_h.slot(), sm_h.generation()) {
                                        sm.vs_cache
                                            .lock()
                                            .unpoisoned()
                                            .insert(cache_key, Arc::clone(&arc));
                                    }
                                }
                                part.vs = Some(arc);
                            }
                            Err(CompileError::OutOfMemory(msg)) => {
                                eprintln!("[vrooom] Cranelift VS OOM: {msg}");
                                return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                            }
                            Err(e) => {
                                eprintln!("[vrooom] Cranelift VS compile failed: {e:?}");
                                return sys::VK_ERROR_INITIALIZATION_FAILED;
                            }
                        }
                    }
                }
            }
            if part.gs.is_none() {
                if let Some(ref raw) = part.gs_raw {
                    let cache_key = (
                        raw.entry_name.clone(),
                        raw.spec_overrides.clone(),
                        part.binding_remap.clone(),
                    );
                    let cached = stage_sm_handles[1].and_then(|sm_h| {
                        let sms = dev.pools.shader_modules.lock().unpoisoned();
                        sms.get(sm_h.slot(), sm_h.generation())
                            .and_then(|sm| sm.gs_cache.lock().unpoisoned().get(&cache_key).cloned())
                    });
                    if let Some(c) = cached {
                        part.gs = Some(c);
                    } else {
                        let spec_map: HashMap<u32, u64> =
                            raw.spec_overrides.iter().copied().collect();
                        match compile_geometry_shader_in_arena(
                            &dev.cp_shared.jit_arena,
                            &raw.words,
                            &raw.entry_name,
                            &spec_map,
                            &part.binding_remap,
                        ) {
                            Ok(arc) => {
                                if let Some(sm_h) = stage_sm_handles[1] {
                                    let sms = dev.pools.shader_modules.lock().unpoisoned();
                                    if let Some(sm) = sms.get(sm_h.slot(), sm_h.generation()) {
                                        sm.gs_cache
                                            .lock()
                                            .unpoisoned()
                                            .insert(cache_key, Arc::clone(&arc));
                                    }
                                }
                                part.gs = Some(arc);
                            }
                            Err(CompileError::OutOfMemory(msg)) => {
                                eprintln!("[vrooom] Cranelift GS OOM: {msg}");
                                return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                            }
                            Err(e) => {
                                eprintln!("[vrooom] Cranelift GS compile failed: {e:?}");
                                return sys::VK_ERROR_INITIALIZATION_FAILED;
                            }
                        }
                    }
                }
            }
            if part.fs.is_none() {
                if let Some(ref raw) = part.fs_raw {
                    let cache_key = (
                        raw.entry_name.clone(),
                        raw.spec_overrides.clone(),
                        part.binding_remap.clone(),
                    );
                    let cached = stage_sm_handles[2].and_then(|sm_h| {
                        let sms = dev.pools.shader_modules.lock().unpoisoned();
                        sms.get(sm_h.slot(), sm_h.generation())
                            .and_then(|sm| sm.fs_cache.lock().unpoisoned().get(&cache_key).cloned())
                    });
                    if let Some(c) = cached {
                        part.fs = Some(c);
                    } else {
                        let spec_map: HashMap<u32, u64> =
                            raw.spec_overrides.iter().copied().collect();
                        match compile_fragment_shader_in_arena(
                            &dev.cp_shared.jit_arena,
                            &raw.words,
                            &raw.entry_name,
                            &spec_map,
                            &part.binding_remap,
                        ) {
                            Ok(arc) => {
                                if let Some(sm_h) = stage_sm_handles[2] {
                                    let sms = dev.pools.shader_modules.lock().unpoisoned();
                                    if let Some(sm) = sms.get(sm_h.slot(), sm_h.generation()) {
                                        sm.fs_cache
                                            .lock()
                                            .unpoisoned()
                                            .insert(cache_key, Arc::clone(&arc));
                                    }
                                }
                                part.fs = Some(arc);
                            }
                            Err(CompileError::OutOfMemory(msg)) => {
                                eprintln!("[vrooom] Cranelift FS OOM: {msg}");
                                return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                            }
                            Err(e) => {
                                eprintln!("[vrooom] Cranelift FS compile failed: {e:?}");
                                return sys::VK_ERROR_INITIALIZATION_FAILED;
                            }
                        }
                    }
                }
            }

            let capture_data = (pipe_flags & sys::VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR) != 0;
            let captured_bin = if capture_data || !dev.disable_pipeline_binary_internal_cache {
                let data = pipeline_bin::serialize_graphics_binary(&part);
                let key = pipeline_bin::hash_256(b"GFX", &data);
                if !dev.disable_pipeline_binary_internal_cache {
                    let mut pbc = dev.pools.pipeline_binary_cache.lock().unpoisoned();
                    if pbc.len() >= 512 {
                        pbc.clear();
                    }
                    pbc.insert(key, data.clone());
                }
                if capture_data {
                    Some(PipelineBinaryState { key, data })
                } else {
                    None
                }
            } else {
                None
            };

            let pipe_state = if is_library {
                PipelineState {
                    compute: None,
                    graphics: None,
                    graphics_library: Some(Arc::new(part)),
                    captured_binary: Mutex::new(captured_bin),
                }
            } else {
                let Some(vs) = part.vs.clone() else {
                    eprintln!("[vrooom] Graphics pipeline missing vertex shader stage");
                    return sys::VK_ERROR_INITIALIZATION_FAILED;
                };
                let rasterization_samples = if (part.flags
                    & sys::VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT)
                    != 0
                {
                    part.rasterization_samples
                } else if part.has_fs_multisample {
                    part.fs_rasterization_samples
                } else {
                    1
                };
                let sample_shading_enable =
                    part.sample_shading_enable || part.fs_sample_shading_enable;
                let min_sample_shading = if part.fs_sample_shading_enable {
                    part.fs_min_sample_shading
                } else {
                    part.min_sample_shading
                };
                let sample_mask = if part.has_fs_multisample {
                    part.sample_mask & part.fs_sample_mask
                } else {
                    part.sample_mask
                };
                let sample_locations_enable =
                    part.sample_locations_enable || part.fs_sample_locations_enable;
                let static_sample_locations =
                    part.static_sample_locations.or(part.fs_static_sample_locations);
                let gfx_pipe = Arc::new(GraphicsPipelineState {
                    vs,
                    gs: part.gs.clone(),
                    fs: part.fs.clone(),
                    vertex_bindings: part.vertex_bindings,
                    vertex_attrs: part.vertex_attrs,
                    vertex_attr_count: part.vertex_attr_count,
                    cull_mode: part.cull_mode,
                    front_face: part.front_face,
                    polygon_mode: part.polygon_mode,
                    topology: part.topology,
                    primitive_restart_enable: part.primitive_restart_enable,
                    rasterizer_discard_enable: part.rasterizer_discard_enable,
                    depth_clamp_enable: part.depth_clamp_enable,
                    negative_one_to_one: part.negative_one_to_one,
                    depth_bias_enable: part.depth_bias_enable,
                    depth_bias_constant: part.depth_bias_constant,
                    depth_bias_clamp: part.depth_bias_clamp,
                    depth_bias_slope: part.depth_bias_slope,
                    line_width: part.line_width,
                    line_rasterization_mode: part.line_rasterization_mode,
                    stippled_line_enable: part.stippled_line_enable,
                    line_stipple_factor: part.line_stipple_factor,
                    line_stipple_pattern: part.line_stipple_pattern,
                    provoking_vertex_last: part.provoking_vertex_last,
                    rasterization_stream: part.rasterization_stream,
                    pre_raster_view_index_from_device_index: part
                        .pre_raster_view_index_from_device_index,
                    frag_view_index_from_device_index: part.frag_view_index_from_device_index,
                    dynamic_state_mask: part.dynamic_state_mask,
                    static_viewports: part.static_viewports,
                    static_viewport_count: part.static_viewport_count,
                    static_scissors: part.static_scissors,
                    static_scissor_count: part.static_scissor_count,
                    depth_test_enable: part.depth_test_enable,
                    depth_write_enable: part.depth_write_enable,
                    depth_compare_op: part.depth_compare_op,
                    depth_bounds_test_enable: part.depth_bounds_test_enable,
                    min_depth_bounds: part.min_depth_bounds,
                    max_depth_bounds: part.max_depth_bounds,
                    stencil_test_enable: part.stencil_test_enable,
                    stencil_front: part.stencil_front,
                    stencil_back: part.stencil_back,
                    color_blend_count: part.color_blend_count,
                    blends: part.blends,
                    color_attachment_locations: part.color_attachment_locations,
                    logic_op_enable: part.logic_op_enable,
                    logic_op: part.logic_op,
                    static_blend_constants: part.static_blend_constants,
                    rasterization_samples,
                    sample_shading_enable,
                    min_sample_shading,
                    sample_mask,
                    alpha_to_coverage_enable: part.alpha_to_coverage_enable,
                    alpha_to_one_enable: part.alpha_to_one_enable,
                    sample_locations_enable,
                    static_sample_locations,
                });
                PipelineState {
                    compute: None,
                    graphics: Some(gfx_pipe),
                    graphics_library: Some(Arc::new(part)),
                    captured_binary: Mutex::new(captured_bin),
                }
            };

            if let Some(ref cache) = cache_arc {
                cache.keys.lock().unpoisoned().insert(pipe_hash);
            }
            let mut pipes = dev.pools.pipelines.lock().unpoisoned();
            let Some((slot, gen)) = pipes.insert(pipe_state) else {
                stats::STATS.pool_errors.fetch_add(1, Ordering::Relaxed);
                stats::log_anomaly("pool", "pipelines pool exhausted!");
                return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
            };
            *p_pipelines.add(i) =
                GenHandle::pack(HandleKind::Pipeline, slot, gen).into_raw_handle();
            stats::STATS.pipe_creates.fetch_add(1, Ordering::Relaxed);
            let ns = t_one.elapsed().as_nanos().max(1) as u64;
            let stage_ns = vec![ns / (ci.stageCount.max(1) as u64).max(1); ci.stageCount as usize];
            fill_pipeline_creation_feedback(ci.pNext, cache_hit, ns, &stage_ns);
        }
        if let Some(t0) = pipe_t0 {
            stats::STATS
                .pipe_compile_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        overall_res
    }

    // ------------------------------------------------------------------------
    // Pipeline Binaries (`VK_KHR_pipeline_binary`) & Device Fault (`VK_KHR/EXT_device_fault`)
    // ------------------------------------------------------------------------

    pub(crate) unsafe fn get_pipeline_key_khr(
        device: sys::VkDevice,
        p_pipeline_create_info: *const sys::VkPipelineCreateInfoKHR,
        p_pipeline_key: *mut sys::VkPipelineBinaryKeyKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_pipeline_key.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let key = compute_pipeline_key_from_create_info(dev, p_pipeline_create_info)
            .unwrap_or(pipeline_bin::GLOBAL_PIPELINE_BINARY_KEY);
        (*p_pipeline_key).keySize = 32;
        (*p_pipeline_key).key = key;
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn create_pipeline_binaries_khr(
        device: sys::VkDevice,
        p_create_info: *const sys::VkPipelineBinaryCreateInfoKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_binaries: *mut sys::VkPipelineBinaryHandlesInfoKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_binaries.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let ci = &*p_create_info;
        let out = &mut *p_binaries;

        let mut blobs: Vec<PipelineBinaryState> = Vec::new();
        if !ci.pKeysAndDataInfo.is_null() {
            let kd = &*ci.pKeysAndDataInfo;
            if kd.binaryCount == 0 || kd.pPipelineBinaryKeys.is_null() || kd.pPipelineBinaryData.is_null() {
                out.pipelineBinaryCount = 0;
                return sys::VK_SUCCESS;
            }
            for k in 0..kd.binaryCount as usize {
                let bk = &*kd.pPipelineBinaryKeys.add(k);
                let bd = &*kd.pPipelineBinaryData.add(k);
                let data = if !bd.pData.is_null() && bd.dataSize > 0 {
                    const MAX_PIPE_BIN_BYTES: usize = 64 * 1024 * 1024;
                    if bd.dataSize > MAX_PIPE_BIN_BYTES {
                        return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                    }
                    let Some(s) = checked_raw_slice(bd.pData as *const u8, bd.dataSize) else {
                        return sys::VK_ERROR_INITIALIZATION_FAILED;
                    };
                    let mut v = Vec::new();
                    if v.try_reserve_exact(s.len()).is_err() {
                        return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                    }
                    v.extend_from_slice(s);
                    v
                } else {
                    Vec::new()
                };
                blobs.push(PipelineBinaryState { key: bk.key, data });
            }
        } else if !ci.pipeline.is_null() {
            let ph = GenHandle::from_raw_handle(ci.pipeline);
            let pipes = dev.pools.pipelines.lock().unpoisoned();
            let Some(ps) = pipes.get(ph.slot(), ph.generation()) else {
                out.pipelineBinaryCount = 0;
                return sys::VK_PIPELINE_BINARY_MISSING_KHR;
            };
            let cap = ps.captured_binary.lock().unpoisoned().clone();
            match cap {
                Some(b) => blobs.push(b),
                None => {
                    out.pipelineBinaryCount = 0;
                    return sys::VK_PIPELINE_BINARY_MISSING_KHR;
                }
            }
        } else if !ci.pPipelineCreateInfo.is_null() {
            if dev.disable_pipeline_binary_internal_cache {
                out.pipelineBinaryCount = 0;
                return sys::VK_PIPELINE_BINARY_MISSING_KHR;
            }
            let Some(key) = compute_pipeline_key_from_create_info(dev, ci.pPipelineCreateInfo)
            else {
                out.pipelineBinaryCount = 0;
                return sys::VK_PIPELINE_BINARY_MISSING_KHR;
            };
            let cached = dev
                .pools
                .pipeline_binary_cache
                .lock()
                .unpoisoned()
                .get(&key)
                .cloned();
            match cached {
                Some(data) => blobs.push(PipelineBinaryState { key, data }),
                None => {
                    out.pipelineBinaryCount = 0;
                    return sys::VK_PIPELINE_BINARY_MISSING_KHR;
                }
            }
        } else {
            out.pipelineBinaryCount = 0;
            return sys::VK_PIPELINE_BINARY_MISSING_KHR;
        }

        let total = blobs.len() as u32;
        if out.pPipelineBinaries.is_null() {
            out.pipelineBinaryCount = total;
            return sys::VK_SUCCESS;
        }
        let cap = out.pipelineBinaryCount;
        let n = cap.min(total);
        let mut pool = dev.pools.pipeline_binaries.lock().unpoisoned();
        for (i, blob) in blobs.into_iter().take(n as usize).enumerate() {
            let Some((slot, gen)) = pool.insert(blob) else {
                out.pipelineBinaryCount = i as u32;
                return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
            };
            *out.pPipelineBinaries.add(i) =
                GenHandle::pack(HandleKind::PipelineBinaryKHR, slot, gen).into_raw_handle();
        }
        out.pipelineBinaryCount = n;
        if n < total {
            sys::VK_INCOMPLETE
        } else {
            sys::VK_SUCCESS
        }
    }

    pub(crate) unsafe fn destroy_pipeline_binary_khr(
        device: sys::VkDevice,
        pipeline_binary: sys::VkPipelineBinaryKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || pipeline_binary.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(pipeline_binary);
        dev.pools
            .remove_object_name(sys::VK_OBJECT_TYPE_PIPELINE_BINARY_KHR, h.0);
        if h.matches_kind(HandleKind::PipelineBinaryKHR) {
            dev.pools
                .pipeline_binaries
                .lock()
                .unpoisoned()
                .remove(h.slot(), h.generation());
        }
    }

    pub(crate) unsafe fn get_pipeline_binary_data_khr(
        device: sys::VkDevice,
        p_info: *const sys::VkPipelineBinaryDataInfoKHR,
        p_pipeline_binary_key: *mut sys::VkPipelineBinaryKeyKHR,
        p_pipeline_binary_data_size: *mut usize,
        p_pipeline_binary_data: *mut c_void,
    ) -> sys::VkResult {
        if device.is_null() || p_info.is_null() || p_pipeline_binary_data_size.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let bh = GenHandle::from_raw_handle((*p_info).pipelineBinary);
        let pool = dev.pools.pipeline_binaries.lock().unpoisoned();
        let Some(bin) = pool.get(bh.slot(), bh.generation()) else {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        };
        if !p_pipeline_binary_key.is_null() {
            (*p_pipeline_binary_key).keySize = 32;
            (*p_pipeline_binary_key).key = bin.key;
        }
        let needed = bin.data.len();
        if p_pipeline_binary_data.is_null() {
            *p_pipeline_binary_data_size = needed;
            return sys::VK_SUCCESS;
        }
        if *p_pipeline_binary_data_size < needed {
            *p_pipeline_binary_data_size = needed;
            return sys::VK_ERROR_NOT_ENOUGH_SPACE_KHR;
        }
        if needed > 0 {
            core::ptr::copy_nonoverlapping(
                bin.data.as_ptr(),
                p_pipeline_binary_data as *mut u8,
                needed,
            );
        }
        *p_pipeline_binary_data_size = needed;
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn release_captured_pipeline_data_khr(
        device: sys::VkDevice,
        p_info: *const sys::VkReleaseCapturedPipelineDataInfoKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) -> sys::VkResult {
        if device.is_null() || p_info.is_null() {
            return sys::VK_SUCCESS;
        }
        let dev = &*(device as *const VrooomDevice);
        let ph = GenHandle::from_raw_handle((*p_info).pipeline);
        let pipes = dev.pools.pipelines.lock().unpoisoned();
        if let Some(ps) = pipes.get(ph.slot(), ph.generation()) {
            *ps.captured_binary.lock().unpoisoned() = None;
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn get_device_fault_reports_khr(
        _device: sys::VkDevice,
        timeout: u64,
        p_fault_counts: *mut u32,
        _p_fault_info: *mut sys::VkDeviceFaultInfoKHR,
    ) -> sys::VkResult {
        if !p_fault_counts.is_null() {
            *p_fault_counts = 0;
        }
        if timeout > 0 && timeout < u64::MAX {
            thread::sleep(Duration::from_nanos(timeout.min(10_000_000)));
        }
        sys::VK_TIMEOUT
    }

    pub(crate) unsafe fn get_device_fault_debug_info_khr(
        _device: sys::VkDevice,
        p_debug_info: *mut sys::VkDeviceFaultDebugInfoKHR,
    ) -> sys::VkResult {
        if !p_debug_info.is_null() {
            (*p_debug_info).vendorBinarySize = 0;
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn get_device_fault_info_ext(
        _device: sys::VkDevice,
        p_fault_counts: *mut sys::VkDeviceFaultCountsEXT,
        p_fault_info: *mut sys::VkDeviceFaultInfoEXT,
    ) -> sys::VkResult {
        if !p_fault_counts.is_null() {
            (*p_fault_counts).addressInfoCount = 0;
            (*p_fault_counts).vendorInfoCount = 0;
            (*p_fault_counts).vendorBinarySize = 0;
        }
        if !p_fault_info.is_null() {
            write_vk_string(&mut (*p_fault_info).description, "No device faults");
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn destroy_pipeline(
        device: sys::VkDevice,
        pipeline: sys::VkPipeline,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || pipeline.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(pipeline);
        dev.pools
            .remove_object_name(sys::VK_OBJECT_TYPE_PIPELINE, h.0);
        if h.matches_kind(HandleKind::Pipeline) {
            dev.pools
                .pipelines
                .lock()
                .unpoisoned()
                .remove(h.slot(), h.generation());
            dev.pools.pipeline_epoch.fetch_add(1, Ordering::Release);
        }
    }

    pub(crate) unsafe fn get_pipeline_executable_properties_khr(
        device: sys::VkDevice,
        p_pipeline_info: *const sys::VkPipelineInfoKHR,
        p_executable_count: *mut u32,
        p_properties: *mut sys::VkPipelineExecutablePropertiesKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_pipeline_info.is_null() || p_executable_count.is_null() {
            return sys::VK_SUCCESS;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle((*p_pipeline_info).pipeline);
        let execs = {
            let guard = dev.pools.pipelines.lock().unpoisoned();
            let Some(ps) = guard.get(h.slot(), h.generation()) else {
                *p_executable_count = 0;
                return sys::VK_SUCCESS;
            };
            collect_pipeline_executables(ps, dev.cp_shared.wave_width.lanes() as u32)
        };
        if p_properties.is_null() {
            *p_executable_count = execs.len() as u32;
            return sys::VK_SUCCESS;
        }
        let cap = *p_executable_count as usize;
        let n = cap.min(execs.len());
        for i in 0..n {
            let dst = &mut *p_properties.add(i);
            dst.stages = execs[i].stage;
            write_vk_string(&mut dst.name, execs[i].name);
            write_vk_string(&mut dst.description, execs[i].description);
            dst.subgroupSize = execs[i].subgroup_size;
        }
        *p_executable_count = n as u32;
        if cap < execs.len() {
            sys::VK_INCOMPLETE
        } else {
            sys::VK_SUCCESS
        }
    }

    pub(crate) unsafe fn get_pipeline_executable_statistics_khr(
        device: sys::VkDevice,
        p_executable_info: *const sys::VkPipelineExecutableInfoKHR,
        p_statistic_count: *mut u32,
        p_statistics: *mut sys::VkPipelineExecutableStatisticKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_executable_info.is_null() || p_statistic_count.is_null() {
            return sys::VK_SUCCESS;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_executable_info;
        let h = GenHandle::from_raw_handle(info.pipeline);
        let execs = {
            let guard = dev.pools.pipelines.lock().unpoisoned();
            let Some(ps) = guard.get(h.slot(), h.generation()) else {
                *p_statistic_count = 0;
                return sys::VK_SUCCESS;
            };
            collect_pipeline_executables(ps, dev.cp_shared.wave_width.lanes() as u32)
        };
        let Some(exec) = execs.get(info.executableIndex as usize) else {
            *p_statistic_count = 0;
            return sys::VK_SUCCESS;
        };
        if p_statistics.is_null() {
            *p_statistic_count = exec.stats.len() as u32;
            return sys::VK_SUCCESS;
        }
        let cap = *p_statistic_count as usize;
        let n = cap.min(exec.stats.len());
        for i in 0..n {
            let dst = &mut *p_statistics.add(i);
            let (name, desc, val) = exec.stats[i];
            write_vk_string(&mut dst.name, name);
            write_vk_string(&mut dst.description, desc);
            dst.format = sys::VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
            dst.value = sys::VkPipelineExecutableStatisticValueKHR { u64_: val };
        }
        *p_statistic_count = n as u32;
        if cap < exec.stats.len() {
            sys::VK_INCOMPLETE
        } else {
            sys::VK_SUCCESS
        }
    }

    pub(crate) unsafe fn get_pipeline_executable_internal_representations_khr(
        device: sys::VkDevice,
        p_executable_info: *const sys::VkPipelineExecutableInfoKHR,
        p_internal_representation_count: *mut u32,
        p_internal_representations: *mut sys::VkPipelineExecutableInternalRepresentationKHR,
    ) -> sys::VkResult {
        if device.is_null()
            || p_executable_info.is_null()
            || p_internal_representation_count.is_null()
        {
            return sys::VK_SUCCESS;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_executable_info;
        let h = GenHandle::from_raw_handle(info.pipeline);
        let execs = {
            let guard = dev.pools.pipelines.lock().unpoisoned();
            let Some(ps) = guard.get(h.slot(), h.generation()) else {
                *p_internal_representation_count = 0;
                return sys::VK_SUCCESS;
            };
            collect_pipeline_executables(ps, dev.cp_shared.wave_width.lanes() as u32)
        };
        let Some(exec) = execs.get(info.executableIndex as usize) else {
            *p_internal_representation_count = 0;
            return sys::VK_SUCCESS;
        };
        if p_internal_representations.is_null() {
            *p_internal_representation_count = 1;
            return sys::VK_SUCCESS;
        }
        if *p_internal_representation_count == 0 {
            return sys::VK_INCOMPLETE;
        }
        let dst = &mut *p_internal_representations;
        write_vk_string(&mut dst.name, "Cranelift JIT Kernel Summary");
        write_vk_string(
            &mut dst.description,
            "VROOOM Cranelift SIMD wave kernel metadata summary",
        );
        dst.isText = sys::VK_TRUE;
        let mut bytes = exec.summary.as_bytes().to_vec();
        bytes.push(0); // NUL-terminated text representation
        let mut result = sys::VK_SUCCESS;
        if dst.pData.is_null() {
            dst.dataSize = bytes.len();
        } else {
            let copy_len = dst.dataSize.min(bytes.len());
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.pData as *mut u8, copy_len);
            if copy_len < bytes.len() {
                if copy_len > 0 {
                    *(dst.pData as *mut u8).add(copy_len - 1) = 0;
                }
                result = sys::VK_INCOMPLETE;
            }
            dst.dataSize = copy_len;
        }
        *p_internal_representation_count = 1;
        result
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_depth_bounds_hash_only_when_values_are_used() {
        assert!(static_depth_bounds_affect_pipeline_key(sys::VK_TRUE, false, false));
        assert!(!static_depth_bounds_affect_pipeline_key(sys::VK_FALSE, false, false));
        assert!(!static_depth_bounds_affect_pipeline_key(sys::VK_TRUE, true, false));
        assert!(!static_depth_bounds_affect_pipeline_key(sys::VK_FALSE, true, true));
        // Enable is dynamic, bounds values are still static: they can become live at draw time.
        assert!(static_depth_bounds_affect_pipeline_key(sys::VK_FALSE, false, true));
    }
}
