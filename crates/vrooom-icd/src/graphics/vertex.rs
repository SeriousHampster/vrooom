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

//! Zero-alloc vertex input SOA gatherer, format decoders, and line stipple masking.

use super::*;

// ============================================================================
// Vertex Input SOA Gatherer (Zero-Alloc)
// ============================================================================

#[derive(Copy, Clone, Default)]
pub struct ResolvedVertexBuffer {
    pub ptr: *const u8,
    pub size: u64,
}

unsafe impl Send for ResolvedVertexBuffer {}
unsafe impl Sync for ResolvedVertexBuffer {}

#[cold]
#[inline(never)]
pub(super) fn apply_line_stipple_mask(
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    live_mask: u64,
    factor: u32,
    pattern: u16,
) -> u64 {
    let base_lane = (quad_base as usize) * 4;
    let fac = factor.max(1);
    let mut m = live_mask;
    let mut out = live_mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
        let px = (tile_px_x + (qx as i32) + ((tlane & 1) as i32)) as f32 + 0.5;
        let py = (tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32)) as f32 + 0.5;
        let s = (tri.point_min_x * px + tri.point_min_y * py + tri.point_inv_size).max(0.0);
        let bit = ((s as u32) / fac) & 15;
        if ((pattern >> bit) & 1) == 0 {
            out &= !(1u64 << lane);
        }
    }
    out
}

/// Gather vertex input attributes into SOA layout `in_attrs[(location * 4 + comp) * 64 + lane]`.
#[allow(dead_code)]
pub fn gather_vertex_inputs_soa(
    pipe: &GraphicsPipelineState,
    vbs: &[ResolvedVertexBuffer; 16],
    vertex_indices: &[i64; 64],
    lanes: usize,
    instance_idx: u32,
    in_attrs: &mut [f32; MAX_VARYING_SCALARS * 64],
) {
    gather_vertex_inputs_soa_descs(
        &pipe.vertex_bindings,
        &pipe.vertex_attrs,
        pipe.vertex_attr_count,
        vbs,
        vertex_indices,
        lanes,
        instance_idx,
        0,
        pipe.vs.input_loc_mask,
        pipe.vs.input_int_loc_mask,
        in_attrs,
    );
}

/// Fill any declared vertex shader input location that has no bound `VkVertexInputAttributeDescription`
/// with the Vulkan `VK_KHR_maintenance9` default `(0, 0, 0, 1)` value (`1.0` for float, `1u32` for int).
#[inline(always)]
pub(super) fn fill_unbound_vertex_attrs(
    vs_input_loc_mask: u32,
    vs_input_int_loc_mask: u32,
    bound_mask: u32,
    lanes: usize,
    in_attrs: &mut [f32; MAX_VARYING_SCALARS * 64],
) {
    let mut unbound = vs_input_loc_mask & !bound_mask;
    while unbound != 0 {
        let loc = unbound.trailing_zeros() as usize;
        unbound &= unbound - 1;
        let base_slot = loc * 4;
        if base_slot + 4 > MAX_VARYING_SCALARS {
            break;
        }
        let w_val = if ((vs_input_int_loc_mask >> loc) & 1) != 0 {
            f32::from_bits(1)
        } else {
            1.0
        };
        let s0 = base_slot * 64;
        let s1 = (base_slot + 1) * 64;
        let s2 = (base_slot + 2) * 64;
        let s3 = (base_slot + 3) * 64;
        in_attrs[s0..s0 + lanes].fill(0.0);
        in_attrs[s1..s1 + lanes].fill(0.0);
        in_attrs[s2..s2 + lanes].fill(0.0);
        in_attrs[s3..s3 + lanes].fill(w_val);
    }
}

/// Gather vertex input attributes using explicit binding/attribute descriptor tables
/// (supports static pipeline input, `VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE`,
/// `VK_EXT_vertex_input_dynamic_state`, and instanced `divisor` per Vulkan §22.2).
/// Gather vertex inputs into 64-lane SOA layout for `batch_insts` consecutive instances,
/// each with `vpi` vertices (`batch_insts * vpi <= 64`).
///
/// When `gather_per_vertex` is `true`, per-vertex attributes are decoded once for `base_vidxs[..vpi]`
/// and replicated across `rep_insts` slots (typically `max_batch`), allowing subsequent batches of
/// the same draw/shard to pass `gather_per_vertex = false` and update ONLY per-instance attributes!
#[allow(clippy::too_many_arguments)]
pub fn gather_vertex_inputs_soa_descs_multi_inst(
    vertex_bindings: &[Option<VertexBindingDesc>; 16],
    vertex_attrs: &[Option<VertexAttrDesc>; 16],
    vertex_attr_count: usize,
    vbs: &[ResolvedVertexBuffer; 16],
    base_vidxs: &[i64],
    vpi: usize,
    batch_insts: usize,
    rep_insts: usize,
    first_instance: u32,
    base_inst_off: u32,
    gather_per_vertex: bool,
    vs_input_loc_mask: u32,
    vs_input_int_loc_mask: u32,
    in_attrs: &mut [f32; MAX_VARYING_SCALARS * 64],
) {
    let mut bound_mask = 0u32;
    for attr_opt in &vertex_attrs[..vertex_attr_count] {
        let Some(attr) = *attr_opt else {
            continue;
        };
        let b_idx = attr.binding as usize;
        if b_idx >= 16 {
            continue;
        }
        let Some(b_desc) = vertex_bindings[b_idx] else {
            continue;
        };
        if attr.location < 32 {
            bound_mask |= 1u32 << attr.location;
        }
        let vb = vbs[b_idx];
        let base_slot = (attr.location as usize) * 4;
        if base_slot + 4 > MAX_VARYING_SCALARS {
            continue;
        }
        let s0 = base_slot * 64;
        let s1 = (base_slot + 1) * 64;
        let s2 = (base_slot + 2) * 64;
        let s3 = (base_slot + 3) * 64;

        if b_desc.input_rate == sys::VK_VERTEX_INPUT_RATE_INSTANCE {
            let stride = b_desc.stride as u64;
            let attr_off = attr.offset as u64;
            for bi in 0..batch_insts {
                let inst_off = (base_inst_off as u64) + (bi as u64);
                let eff_inst: u64 = if b_desc.divisor == 0 {
                    first_instance as u64
                } else if b_desc.divisor == 1 {
                    (first_instance as u64) + inst_off
                } else {
                    (first_instance as u64) + (inst_off / (b_desc.divisor as u64))
                };
                let byte_off = eff_inst.saturating_mul(stride).saturating_add(attr_off);
                let vals = decode_vertex_attr(vb, byte_off, attr.format);
                let lane_base = bi * vpi;
                let end = lane_base + vpi;
                in_attrs[s0 + lane_base..s0 + end].fill(vals[0]);
                in_attrs[s1 + lane_base..s1 + end].fill(vals[1]);
                in_attrs[s2 + lane_base..s2 + end].fill(vals[2]);
                in_attrs[s3 + lane_base..s3 + end].fill(vals[3]);
            }
            continue;
        }

        if !gather_per_vertex {
            continue;
        }

        let stride = b_desc.stride as u64;
        let attr_off = attr.offset as u64;
        for v in 0..vpi {
            let vidx = base_vidxs[v];
            let vals = if vidx < 0 {
                decode_vertex_attr(ResolvedVertexBuffer::default(), 0, attr.format)
            } else {
                let byte_off = (vidx as u64)
                    .saturating_mul(stride)
                    .saturating_add(attr_off);
                decode_vertex_attr(vb, byte_off, attr.format)
            };
            for bi in 0..rep_insts {
                let l = bi * vpi + v;
                in_attrs[s0 + l] = vals[0];
                in_attrs[s1 + l] = vals[1];
                in_attrs[s2 + l] = vals[2];
                in_attrs[s3 + l] = vals[3];
            }
        }
    }
    if gather_per_vertex && (vs_input_loc_mask & !bound_mask) != 0 {
        fill_unbound_vertex_attrs(
            vs_input_loc_mask,
            vs_input_int_loc_mask,
            bound_mask,
            (rep_insts * vpi).min(64),
            in_attrs,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gather_vertex_inputs_soa_descs(
    vertex_bindings: &[Option<VertexBindingDesc>; 16],
    vertex_attrs: &[Option<VertexAttrDesc>; 16],
    vertex_attr_count: usize,
    vbs: &[ResolvedVertexBuffer; 16],
    vertex_indices: &[i64; 64],
    lanes: usize,
    first_instance: u32,
    inst_offset: u32,
    vs_input_loc_mask: u32,
    vs_input_int_loc_mask: u32,
    in_attrs: &mut [f32; MAX_VARYING_SCALARS * 64],
) {
    let mut bound_mask = 0u32;
    for attr_opt in &vertex_attrs[..vertex_attr_count] {
        let Some(attr) = *attr_opt else {
            continue;
        };
        let b_idx = attr.binding as usize;
        if b_idx >= 16 {
            continue;
        }
        let Some(b_desc) = vertex_bindings[b_idx] else {
            continue;
        };
        if attr.location < 32 {
            bound_mask |= 1u32 << attr.location;
        }
        let vb = vbs[b_idx];
        let base_slot = (attr.location as usize) * 4;
        if base_slot + 4 > MAX_VARYING_SCALARS {
            continue;
        }

        // Hoist per-instance attribute decode ONCE outside the lane loop!
        if b_desc.input_rate == sys::VK_VERTEX_INPUT_RATE_INSTANCE {
            // Vulkan §22.2 (VK_KHR_vertex_attribute_divisor):
            // divisor == 0 -> firstInstance; divisor > 0 -> firstInstance + floor(instOffset / divisor).
            let eff_inst: u64 = if b_desc.divisor == 0 {
                first_instance as u64
            } else if b_desc.divisor == 1 {
                (first_instance as u64) + (inst_offset as u64)
            } else {
                (first_instance as u64) + ((inst_offset / b_desc.divisor) as u64)
            };
            let byte_off = eff_inst
                .saturating_mul(b_desc.stride as u64)
                .saturating_add(attr.offset as u64);
            let vals = decode_vertex_attr(vb, byte_off, attr.format);
            let s0 = base_slot * 64;
            let s1 = (base_slot + 1) * 64;
            let s2 = (base_slot + 2) * 64;
            let s3 = (base_slot + 3) * 64;
            in_attrs[s0..s0 + lanes].fill(vals[0]);
            in_attrs[s1..s1 + lanes].fill(vals[1]);
            in_attrs[s2..s2 + lanes].fill(vals[2]);
            in_attrs[s3..s3 + lanes].fill(vals[3]);
            continue;
        }

        let stride = b_desc.stride as u64;
        let attr_off = attr.offset as u64;
        let s0 = base_slot * 64;
        let s1 = (base_slot + 1) * 64;
        let s2 = (base_slot + 2) * 64;
        let s3 = (base_slot + 3) * 64;

        // Specialized tight loops for the 5 dominant vertex attribute formats (zero format branch/lane!)
        if !vb.ptr.is_null() {
            match attr.format {
                sys::VK_FORMAT_R32G32B32A32_SFLOAT => {
                    for lane in 0..lanes {
                        let vidx = vertex_indices[lane];
                        let off = if vidx >= 0 {
                            (vidx as u64)
                                .saturating_mul(stride)
                                .saturating_add(attr_off)
                        } else {
                            u64::MAX
                        };
                        if off.checked_add(16).is_some_and(|e| e <= vb.size) {
                            unsafe {
                                let p = vb.ptr.add(off as usize) as *const f32;
                                in_attrs[s0 + lane] = core::ptr::read_unaligned(p);
                                in_attrs[s1 + lane] = core::ptr::read_unaligned(p.add(1));
                                in_attrs[s2 + lane] = core::ptr::read_unaligned(p.add(2));
                                in_attrs[s3 + lane] = core::ptr::read_unaligned(p.add(3));
                            }
                        } else {
                            in_attrs[s0 + lane] = 0.0;
                            in_attrs[s1 + lane] = 0.0;
                            in_attrs[s2 + lane] = 0.0;
                            in_attrs[s3 + lane] = 0.0;
                        }
                    }
                    continue;
                }
                sys::VK_FORMAT_R32G32B32_SFLOAT => {
                    for lane in 0..lanes {
                        let vidx = vertex_indices[lane];
                        let off = if vidx >= 0 {
                            (vidx as u64)
                                .saturating_mul(stride)
                                .saturating_add(attr_off)
                        } else {
                            u64::MAX
                        };
                        if off.checked_add(12).is_some_and(|e| e <= vb.size) {
                            unsafe {
                                let p = vb.ptr.add(off as usize) as *const f32;
                                in_attrs[s0 + lane] = core::ptr::read_unaligned(p);
                                in_attrs[s1 + lane] = core::ptr::read_unaligned(p.add(1));
                                in_attrs[s2 + lane] = core::ptr::read_unaligned(p.add(2));
                                in_attrs[s3 + lane] = 1.0;
                            }
                        } else {
                            in_attrs[s0 + lane] = 0.0;
                            in_attrs[s1 + lane] = 0.0;
                            in_attrs[s2 + lane] = 0.0;
                            in_attrs[s3 + lane] = 1.0;
                        }
                    }
                    continue;
                }
                sys::VK_FORMAT_R32G32_SFLOAT => {
                    for lane in 0..lanes {
                        let vidx = vertex_indices[lane];
                        let off = if vidx >= 0 {
                            (vidx as u64)
                                .saturating_mul(stride)
                                .saturating_add(attr_off)
                        } else {
                            u64::MAX
                        };
                        if off.checked_add(8).is_some_and(|e| e <= vb.size) {
                            unsafe {
                                let p = vb.ptr.add(off as usize) as *const f32;
                                in_attrs[s0 + lane] = core::ptr::read_unaligned(p);
                                in_attrs[s1 + lane] = core::ptr::read_unaligned(p.add(1));
                                in_attrs[s2 + lane] = 0.0;
                                in_attrs[s3 + lane] = 1.0;
                            }
                        } else {
                            in_attrs[s0 + lane] = 0.0;
                            in_attrs[s1 + lane] = 0.0;
                            in_attrs[s2 + lane] = 0.0;
                            in_attrs[s3 + lane] = 1.0;
                        }
                    }
                    continue;
                }
                sys::VK_FORMAT_R32_SFLOAT => {
                    for lane in 0..lanes {
                        let vidx = vertex_indices[lane];
                        let off = if vidx >= 0 {
                            (vidx as u64)
                                .saturating_mul(stride)
                                .saturating_add(attr_off)
                        } else {
                            u64::MAX
                        };
                        if off.checked_add(4).is_some_and(|e| e <= vb.size) {
                            unsafe {
                                let p = vb.ptr.add(off as usize) as *const f32;
                                in_attrs[s0 + lane] = core::ptr::read_unaligned(p);
                                in_attrs[s1 + lane] = 0.0;
                                in_attrs[s2 + lane] = 0.0;
                                in_attrs[s3 + lane] = 1.0;
                            }
                        } else {
                            in_attrs[s0 + lane] = 0.0;
                            in_attrs[s1 + lane] = 0.0;
                            in_attrs[s2 + lane] = 0.0;
                            in_attrs[s3 + lane] = 1.0;
                        }
                    }
                    continue;
                }
                sys::VK_FORMAT_R8G8B8A8_UNORM => {
                    const INV255: f32 = 1.0 / 255.0;
                    for lane in 0..lanes {
                        let vidx = vertex_indices[lane];
                        let off = if vidx >= 0 {
                            (vidx as u64)
                                .saturating_mul(stride)
                                .saturating_add(attr_off)
                        } else {
                            u64::MAX
                        };
                        if off.checked_add(4).is_some_and(|e| e <= vb.size) {
                            let p = unsafe {
                                core::ptr::read_unaligned(vb.ptr.add(off as usize) as *const u32)
                            };
                            in_attrs[s0 + lane] = (p & 0xFF) as f32 * INV255;
                            in_attrs[s1 + lane] = ((p >> 8) & 0xFF) as f32 * INV255;
                            in_attrs[s2 + lane] = ((p >> 16) & 0xFF) as f32 * INV255;
                            in_attrs[s3 + lane] = (p >> 24) as f32 * INV255;
                        } else {
                            in_attrs[s0 + lane] = 0.0;
                            in_attrs[s1 + lane] = 0.0;
                            in_attrs[s2 + lane] = 0.0;
                            in_attrs[s3 + lane] = 0.0;
                        }
                    }
                    continue;
                }
                _ => {}
            }
        }

        for lane in 0..lanes {
            let vidx = vertex_indices[lane];
            let vals = if vidx < 0 {
                decode_vertex_attr(ResolvedVertexBuffer::default(), 0, attr.format)
            } else {
                let byte_off = (vidx as u64)
                    .saturating_mul(stride)
                    .saturating_add(attr_off);
                decode_vertex_attr(vb, byte_off, attr.format)
            };
            in_attrs[s0 + lane] = vals[0];
            in_attrs[s1 + lane] = vals[1];
            in_attrs[s2 + lane] = vals[2];
            in_attrs[s3 + lane] = vals[3];
        }
    }
    if (vs_input_loc_mask & !bound_mask) != 0 {
        fill_unbound_vertex_attrs(
            vs_input_loc_mask,
            vs_input_int_loc_mask,
            bound_mask,
            lanes,
            in_attrs,
        );
    }
}

#[inline]
pub(super) fn decode_snorm8(b: u8) -> f32 {
    ((b as i8) as f32 / 127.0).max(-1.0)
}

#[inline]
pub(super) fn decode_snorm16(v: u16) -> f32 {
    ((v as i16) as f32 / 32767.0).max(-1.0)
}

#[inline]
pub(super) fn sign_extend_10(v: u32) -> i32 {
    ((v << 22) as i32) >> 22
}

#[inline]
pub(super) fn sign_extend_2(v: u32) -> i32 {
    ((v << 30) as i32) >> 30
}

#[inline]
pub(super) fn decode_snorm10(v: u32) -> f32 {
    (sign_extend_10(v) as f32 / 511.0).max(-1.0)
}

#[inline]
pub(super) fn decode_snorm2(v: u32) -> f32 {
    (sign_extend_2(v) as f32).max(-1.0)
}

#[inline]
pub(super) fn decode_vertex_attr(
    vb: ResolvedVertexBuffer,
    off: u64,
    fmt: sys::VkFormat,
) -> [f32; 4] {
    let is_int = matches!(
        fmt,
        sys::VK_FORMAT_R8_UINT
            | sys::VK_FORMAT_R8_SINT
            | sys::VK_FORMAT_R8G8_UINT
            | sys::VK_FORMAT_R8G8_SINT
            | sys::VK_FORMAT_R8G8B8_UINT
            | sys::VK_FORMAT_R8G8B8_SINT
            | sys::VK_FORMAT_R8G8B8A8_UINT
            | sys::VK_FORMAT_R8G8B8A8_SINT
            | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32
            | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32
            | sys::VK_FORMAT_A2R10G10B10_UINT_PACK32
            | sys::VK_FORMAT_A2R10G10B10_SINT_PACK32
            | sys::VK_FORMAT_A2B10G10R10_UINT_PACK32
            | sys::VK_FORMAT_A2B10G10R10_SINT_PACK32
            | sys::VK_FORMAT_R16_UINT
            | sys::VK_FORMAT_R16_SINT
            | sys::VK_FORMAT_R16G16_UINT
            | sys::VK_FORMAT_R16G16_SINT
            | sys::VK_FORMAT_R16G16B16_UINT
            | sys::VK_FORMAT_R16G16B16_SINT
            | sys::VK_FORMAT_R16G16B16A16_UINT
            | sys::VK_FORMAT_R16G16B16A16_SINT
            | sys::VK_FORMAT_R32_UINT
            | sys::VK_FORMAT_R32_SINT
            | sys::VK_FORMAT_R32G32_UINT
            | sys::VK_FORMAT_R32G32_SINT
            | sys::VK_FORMAT_R32G32B32_UINT
            | sys::VK_FORMAT_R32G32B32_SINT
            | sys::VK_FORMAT_R32G32B32A32_UINT
            | sys::VK_FORMAT_R32G32B32A32_SINT
    );
    // Only missing components get the default alpha, even on a failed fetch.
    let mut out = [0.0; 4];
    if format_info(fmt).is_none_or(|info| info.component_count != 4) {
        out[3] = if is_int { f32::from_bits(1) } else { 1.0 };
    }
    if vb.ptr.is_null() || off > vb.size {
        return out;
    }
    let rem = vb.size - off;
    unsafe {
        match fmt {
            // 8-bit 1/2/3/4 components
            sys::VK_FORMAT_R8_UNORM
            | sys::VK_FORMAT_R8G8_UNORM
            | sys::VK_FORMAT_R8G8B8_UNORM
            | sys::VK_FORMAT_R8G8B8A8_UNORM
            | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32 => {
                let n = match fmt {
                    sys::VK_FORMAT_R8_UNORM => 1,
                    sys::VK_FORMAT_R8G8_UNORM => 2,
                    sys::VK_FORMAT_R8G8B8_UNORM => 3,
                    _ => 4,
                };
                if rem >= (n as u64) {
                    let p = vb.ptr.add(off as usize);
                    for c in 0..n {
                        out[c] = (*p.add(c)) as f32 * (1.0 / 255.0);
                    }
                }
            }
            sys::VK_FORMAT_B8G8R8A8_UNORM => {
                if rem >= 4 {
                    let p = vb.ptr.add(off as usize);
                    out[0] = (*p.add(2)) as f32 * (1.0 / 255.0);
                    out[1] = (*p.add(1)) as f32 * (1.0 / 255.0);
                    out[2] = (*p) as f32 * (1.0 / 255.0);
                    out[3] = (*p.add(3)) as f32 * (1.0 / 255.0);
                }
            }
            sys::VK_FORMAT_R8_SNORM
            | sys::VK_FORMAT_R8G8_SNORM
            | sys::VK_FORMAT_R8G8B8_SNORM
            | sys::VK_FORMAT_R8G8B8A8_SNORM
            | sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32 => {
                let n = match fmt {
                    sys::VK_FORMAT_R8_SNORM => 1,
                    sys::VK_FORMAT_R8G8_SNORM => 2,
                    sys::VK_FORMAT_R8G8B8_SNORM => 3,
                    _ => 4,
                };
                if rem >= (n as u64) {
                    let p = vb.ptr.add(off as usize);
                    for c in 0..n {
                        out[c] = decode_snorm8(*p.add(c));
                    }
                }
            }
            sys::VK_FORMAT_R8_USCALED
            | sys::VK_FORMAT_R8G8_USCALED
            | sys::VK_FORMAT_R8G8B8_USCALED
            | sys::VK_FORMAT_R8G8B8A8_USCALED => {
                let n = match fmt {
                    sys::VK_FORMAT_R8_USCALED => 1,
                    sys::VK_FORMAT_R8G8_USCALED => 2,
                    sys::VK_FORMAT_R8G8B8_USCALED => 3,
                    _ => 4,
                };
                if rem >= (n as u64) {
                    let p = vb.ptr.add(off as usize);
                    for c in 0..n {
                        out[c] = (*p.add(c)) as f32;
                    }
                }
            }
            sys::VK_FORMAT_R8_SSCALED
            | sys::VK_FORMAT_R8G8_SSCALED
            | sys::VK_FORMAT_R8G8B8_SSCALED
            | sys::VK_FORMAT_R8G8B8A8_SSCALED => {
                let n = match fmt {
                    sys::VK_FORMAT_R8_SSCALED => 1,
                    sys::VK_FORMAT_R8G8_SSCALED => 2,
                    sys::VK_FORMAT_R8G8B8_SSCALED => 3,
                    _ => 4,
                };
                if rem >= (n as u64) {
                    let p = vb.ptr.add(off as usize);
                    for c in 0..n {
                        out[c] = (*p.add(c) as i8) as f32;
                    }
                }
            }
            sys::VK_FORMAT_R8_UINT
            | sys::VK_FORMAT_R8G8_UINT
            | sys::VK_FORMAT_R8G8B8_UINT
            | sys::VK_FORMAT_R8G8B8A8_UINT
            | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32 => {
                let n = match fmt {
                    sys::VK_FORMAT_R8_UINT => 1,
                    sys::VK_FORMAT_R8G8_UINT => 2,
                    sys::VK_FORMAT_R8G8B8_UINT => 3,
                    _ => 4,
                };
                if rem >= (n as u64) {
                    let p = vb.ptr.add(off as usize);
                    for c in 0..n {
                        out[c] = f32::from_bits((*p.add(c)) as u32);
                    }
                }
            }
            sys::VK_FORMAT_R8_SINT
            | sys::VK_FORMAT_R8G8_SINT
            | sys::VK_FORMAT_R8G8B8_SINT
            | sys::VK_FORMAT_R8G8B8A8_SINT
            | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32 => {
                let n = match fmt {
                    sys::VK_FORMAT_R8_SINT => 1,
                    sys::VK_FORMAT_R8G8_SINT => 2,
                    sys::VK_FORMAT_R8G8B8_SINT => 3,
                    _ => 4,
                };
                if rem >= (n as u64) {
                    let p = vb.ptr.add(off as usize);
                    for c in 0..n {
                        out[c] = f32::from_bits((*p.add(c) as i8 as i32) as u32);
                    }
                }
            }
            // Packed 10/10/10/2 formats
            sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
                if rem >= 4 {
                    let v = core::ptr::read_unaligned(vb.ptr.add(off as usize) as *const u32);
                    out[0] = (v & 0x3FF) as f32 * (1.0 / 1023.0);
                    out[1] = ((v >> 10) & 0x3FF) as f32 * (1.0 / 1023.0);
                    out[2] = ((v >> 20) & 0x3FF) as f32 * (1.0 / 1023.0);
                    out[3] = ((v >> 30) & 0x3) as f32 * (1.0 / 3.0);
                }
            }
            sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 => {
                if rem >= 4 {
                    let v = core::ptr::read_unaligned(vb.ptr.add(off as usize) as *const u32);
                    out[0] = ((v >> 20) & 0x3FF) as f32 * (1.0 / 1023.0);
                    out[1] = ((v >> 10) & 0x3FF) as f32 * (1.0 / 1023.0);
                    out[2] = (v & 0x3FF) as f32 * (1.0 / 1023.0);
                    out[3] = ((v >> 30) & 0x3) as f32 * (1.0 / 3.0);
                }
            }
            sys::VK_FORMAT_A2B10G10R10_SNORM_PACK32 => {
                if rem >= 4 {
                    let v = core::ptr::read_unaligned(vb.ptr.add(off as usize) as *const u32);
                    out[0] = decode_snorm10(v & 0x3FF);
                    out[1] = decode_snorm10((v >> 10) & 0x3FF);
                    out[2] = decode_snorm10((v >> 20) & 0x3FF);
                    out[3] = decode_snorm2((v >> 30) & 0x3);
                }
            }
            sys::VK_FORMAT_A2R10G10B10_SNORM_PACK32 => {
                if rem >= 4 {
                    let v = core::ptr::read_unaligned(vb.ptr.add(off as usize) as *const u32);
                    out[0] = decode_snorm10((v >> 20) & 0x3FF);
                    out[1] = decode_snorm10((v >> 10) & 0x3FF);
                    out[2] = decode_snorm10(v & 0x3FF);
                    out[3] = decode_snorm2((v >> 30) & 0x3);
                }
            }
            sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 => {
                if rem >= 4 {
                    let v = core::ptr::read_unaligned(vb.ptr.add(off as usize) as *const u32);
                    out[0] = f32::from_bits(v & 0x3FF);
                    out[1] = f32::from_bits((v >> 10) & 0x3FF);
                    out[2] = f32::from_bits((v >> 20) & 0x3FF);
                    out[3] = f32::from_bits((v >> 30) & 0x3);
                }
            }
            sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 => {
                if rem >= 4 {
                    let v = core::ptr::read_unaligned(vb.ptr.add(off as usize) as *const u32);
                    out[0] = f32::from_bits((v >> 20) & 0x3FF);
                    out[1] = f32::from_bits((v >> 10) & 0x3FF);
                    out[2] = f32::from_bits(v & 0x3FF);
                    out[3] = f32::from_bits((v >> 30) & 0x3);
                }
            }
            sys::VK_FORMAT_A2B10G10R10_SINT_PACK32 => {
                if rem >= 4 {
                    let v = core::ptr::read_unaligned(vb.ptr.add(off as usize) as *const u32);
                    out[0] = f32::from_bits(sign_extend_10(v & 0x3FF) as u32);
                    out[1] = f32::from_bits(sign_extend_10((v >> 10) & 0x3FF) as u32);
                    out[2] = f32::from_bits(sign_extend_10((v >> 20) & 0x3FF) as u32);
                    out[3] = f32::from_bits(sign_extend_2((v >> 30) & 0x3) as u32);
                }
            }
            sys::VK_FORMAT_A2R10G10B10_SINT_PACK32 => {
                if rem >= 4 {
                    let v = core::ptr::read_unaligned(vb.ptr.add(off as usize) as *const u32);
                    out[0] = f32::from_bits(sign_extend_10((v >> 20) & 0x3FF) as u32);
                    out[1] = f32::from_bits(sign_extend_10((v >> 10) & 0x3FF) as u32);
                    out[2] = f32::from_bits(sign_extend_10(v & 0x3FF) as u32);
                    out[3] = f32::from_bits(sign_extend_2((v >> 30) & 0x3) as u32);
                }
            }
            // 16-bit 1/2/3/4 components
            sys::VK_FORMAT_R16_UNORM
            | sys::VK_FORMAT_R16G16_UNORM
            | sys::VK_FORMAT_R16G16B16_UNORM
            | sys::VK_FORMAT_R16G16B16A16_UNORM => {
                let n = match fmt {
                    sys::VK_FORMAT_R16_UNORM => 1,
                    sys::VK_FORMAT_R16G16_UNORM => 2,
                    sys::VK_FORMAT_R16G16B16_UNORM => 3,
                    _ => 4,
                };
                if rem >= (n as u64) * 2 {
                    let h = vb.ptr.add(off as usize) as *const u16;
                    for c in 0..n {
                        out[c] = core::ptr::read_unaligned(h.add(c)) as f32 * (1.0 / 65535.0);
                    }
                }
            }
            sys::VK_FORMAT_R16_SNORM
            | sys::VK_FORMAT_R16G16_SNORM
            | sys::VK_FORMAT_R16G16B16_SNORM
            | sys::VK_FORMAT_R16G16B16A16_SNORM => {
                let n = match fmt {
                    sys::VK_FORMAT_R16_SNORM => 1,
                    sys::VK_FORMAT_R16G16_SNORM => 2,
                    sys::VK_FORMAT_R16G16B16_SNORM => 3,
                    _ => 4,
                };
                if rem >= (n as u64) * 2 {
                    let h = vb.ptr.add(off as usize) as *const u16;
                    for c in 0..n {
                        out[c] = decode_snorm16(core::ptr::read_unaligned(h.add(c)));
                    }
                }
            }
            sys::VK_FORMAT_R16_USCALED
            | sys::VK_FORMAT_R16G16_USCALED
            | sys::VK_FORMAT_R16G16B16_USCALED
            | sys::VK_FORMAT_R16G16B16A16_USCALED => {
                let n = match fmt {
                    sys::VK_FORMAT_R16_USCALED => 1,
                    sys::VK_FORMAT_R16G16_USCALED => 2,
                    sys::VK_FORMAT_R16G16B16_USCALED => 3,
                    _ => 4,
                };
                if rem >= (n as u64) * 2 {
                    let h = vb.ptr.add(off as usize) as *const u16;
                    for c in 0..n {
                        out[c] = core::ptr::read_unaligned(h.add(c)) as f32;
                    }
                }
            }
            sys::VK_FORMAT_R16_SSCALED
            | sys::VK_FORMAT_R16G16_SSCALED
            | sys::VK_FORMAT_R16G16B16_SSCALED
            | sys::VK_FORMAT_R16G16B16A16_SSCALED => {
                let n = match fmt {
                    sys::VK_FORMAT_R16_SSCALED => 1,
                    sys::VK_FORMAT_R16G16_SSCALED => 2,
                    sys::VK_FORMAT_R16G16B16_SSCALED => 3,
                    _ => 4,
                };
                if rem >= (n as u64) * 2 {
                    let h = vb.ptr.add(off as usize) as *const i16;
                    for c in 0..n {
                        out[c] = core::ptr::read_unaligned(h.add(c)) as f32;
                    }
                }
            }
            sys::VK_FORMAT_R16_UINT
            | sys::VK_FORMAT_R16G16_UINT
            | sys::VK_FORMAT_R16G16B16_UINT
            | sys::VK_FORMAT_R16G16B16A16_UINT => {
                let n = match fmt {
                    sys::VK_FORMAT_R16_UINT => 1,
                    sys::VK_FORMAT_R16G16_UINT => 2,
                    sys::VK_FORMAT_R16G16B16_UINT => 3,
                    _ => 4,
                };
                if rem >= (n as u64) * 2 {
                    let h = vb.ptr.add(off as usize) as *const u16;
                    for c in 0..n {
                        out[c] = f32::from_bits(core::ptr::read_unaligned(h.add(c)) as u32);
                    }
                }
            }
            sys::VK_FORMAT_R16_SINT
            | sys::VK_FORMAT_R16G16_SINT
            | sys::VK_FORMAT_R16G16B16_SINT
            | sys::VK_FORMAT_R16G16B16A16_SINT => {
                let n = match fmt {
                    sys::VK_FORMAT_R16_SINT => 1,
                    sys::VK_FORMAT_R16G16_SINT => 2,
                    sys::VK_FORMAT_R16G16B16_SINT => 3,
                    _ => 4,
                };
                if rem >= (n as u64) * 2 {
                    let h = vb.ptr.add(off as usize) as *const i16;
                    for c in 0..n {
                        out[c] =
                            f32::from_bits((core::ptr::read_unaligned(h.add(c)) as i32) as u32);
                    }
                }
            }
            sys::VK_FORMAT_R16_SFLOAT
            | sys::VK_FORMAT_R16G16_SFLOAT
            | sys::VK_FORMAT_R16G16B16_SFLOAT
            | sys::VK_FORMAT_R16G16B16A16_SFLOAT => {
                let n = match fmt {
                    sys::VK_FORMAT_R16_SFLOAT => 1,
                    sys::VK_FORMAT_R16G16_SFLOAT => 2,
                    sys::VK_FORMAT_R16G16B16_SFLOAT => 3,
                    _ => 4,
                };
                if rem >= (n as u64) * 2 {
                    let h = vb.ptr.add(off as usize) as *const u16;
                    for c in 0..n {
                        out[c] = f16_to_f32_bits(core::ptr::read_unaligned(h.add(c)));
                    }
                }
            }
            // 32-bit 1/2/3/4 components
            sys::VK_FORMAT_R32_SFLOAT
            | sys::VK_FORMAT_R32G32_SFLOAT
            | sys::VK_FORMAT_R32G32B32_SFLOAT
            | sys::VK_FORMAT_R32G32B32A32_SFLOAT => {
                let n = match fmt {
                    sys::VK_FORMAT_R32_SFLOAT => 1,
                    sys::VK_FORMAT_R32G32_SFLOAT => 2,
                    sys::VK_FORMAT_R32G32B32_SFLOAT => 3,
                    _ => 4,
                };
                if rem >= (n as u64) * 4 {
                    let p = vb.ptr.add(off as usize) as *const f32;
                    for c in 0..n {
                        out[c] = core::ptr::read_unaligned(p.add(c));
                    }
                }
            }
            sys::VK_FORMAT_R32_SINT
            | sys::VK_FORMAT_R32_UINT
            | sys::VK_FORMAT_R32G32_SINT
            | sys::VK_FORMAT_R32G32_UINT
            | sys::VK_FORMAT_R32G32B32_SINT
            | sys::VK_FORMAT_R32G32B32_UINT
            | sys::VK_FORMAT_R32G32B32A32_SINT
            | sys::VK_FORMAT_R32G32B32A32_UINT => {
                let n = match fmt {
                    sys::VK_FORMAT_R32_SINT | sys::VK_FORMAT_R32_UINT => 1,
                    sys::VK_FORMAT_R32G32_SINT | sys::VK_FORMAT_R32G32_UINT => 2,
                    sys::VK_FORMAT_R32G32B32_SINT | sys::VK_FORMAT_R32G32B32_UINT => 3,
                    _ => 4,
                };
                if rem >= (n as u64) * 4 {
                    let p = vb.ptr.add(off as usize) as *const u32;
                    for c in 0..n {
                        out[c] = f32::from_bits(core::ptr::read_unaligned(p.add(c)));
                    }
                }
            }
            _ => {}
        }
    }
    out
}
