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

//! Direct-threaded command buffer executor (`execute_chunk_threaded`, `cp_cmd_*`)
//! and MSAA4 / raster-state conversion helpers.

use super::*;

// ============================================================================
// Direct-Threaded Command Buffer Executor (Limited Tail-Call Dispatch)
// ============================================================================

/// Concrete CP direct-threaded handler signature (3 register args: `rdi`, `rsi`, `edx` -> `rax`).
/// Hot leaf handlers tail-call the next handler up to `MAX_CP_TAIL_CHAIN` steps before returning
/// `next_pc` to the trampoline, guaranteeing zero stack overflow even if LLVM misses TCO.
type CpCmdFn = unsafe fn(&mut CpTokenSink<'_>, *const u8, u32) -> *const u8;

pub(super) const MAX_CP_TAIL_CHAIN: u32 = 16;

#[inline(always)]
pub(super) unsafe fn cp_tail_next(
    sink: &mut CpTokenSink<'_>,
    next_pc: *const u8,
    budget: u32,
) -> *const u8 {
    if budget > 0 {
        let next_hdr = &*(next_pc as *const TokenHeader);
        let next_fn: CpCmdFn = core::mem::transmute(next_hdr.handler.0);
        return next_fn(sink, next_pc, budget - 1);
    }
    next_pc
}

#[inline(always)]
pub(super) unsafe fn cp_next_pc(pc: *const u8) -> *const u8 {
    let hdr = &*(pc as *const TokenHeader);
    pc.add(hdr.byte_len as usize)
}

#[inline(always)]
pub(super) unsafe fn cp_read_pod<T: Copy>(pc: *const u8) -> T {
    core::ptr::read_unaligned(pc.add(core::mem::size_of::<TokenHeader>()) as *const T)
}

/// Borrow an inline POD payload directly inside the 8-byte aligned token slab (zero stack copy!).
#[inline(always)]
pub(super) unsafe fn cp_ref_pod<'a, T: Copy>(pc: *const u8) -> &'a T {
    const { assert!(core::mem::align_of::<T>() <= 8) };
    &*(pc.add(core::mem::size_of::<TokenHeader>()) as *const T)
}

/// Execute a `TokenChunk` via direct-threaded limited-tail-call handlers baked at record time.
/// Falls back transparently to `interpret_chunk` if the chunk was created without a dispatch table.
#[inline(never)]
pub(super) fn execute_chunk_threaded(chunk: &TokenChunk, sink: &mut CpTokenSink<'_>) -> u64 {
    if !chunk.has_dispatch_table() {
        return interpret_chunk(chunk, sink) as u64;
    }
    let mut total_tokens = 0u64;
    let slab_count = chunk.active_slab_count();
    for s in 0..slab_count {
        let mut pc = chunk.slab_ptr(s);
        while !pc.is_null() {
            let hdr = unsafe { &*(pc as *const TokenHeader) };
            let f: CpCmdFn = unsafe { core::mem::transmute(hdr.handler.0) };
            pc = unsafe { f(sink, pc, MAX_CP_TAIL_CHAIN) };
        }
        total_tokens += chunk.slab_token_count(s) as u64;
    }
    total_tokens
}

pub(super) unsafe fn cp_cmd_end_slab(
    _sink: &mut CpTokenSink<'_>,
    _pc: *const u8,
    _budget: u32,
) -> *const u8 {
    core::ptr::null()
}

pub(super) unsafe fn cp_cmd_nop(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    cp_tail_next(sink, next_pc, budget)
}

/// Cold/infrequent opcode fallback: reconstructs `TokenPacket` and delegates to `TokenSink::on_token`,
/// then returns `next_pc` to the trampoline.
pub(super) unsafe fn cp_cmd_cold(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    _budget: u32,
) -> *const u8 {
    let hdr = core::ptr::read_unaligned(pc as *const TokenHeader);
    let len = hdr.byte_len as usize;
    let hdr_sz = core::mem::size_of::<TokenHeader>();
    let payload_len = len.saturating_sub(hdr_sz);
    let payload = core::slice::from_raw_parts(pc.add(hdr_sz), payload_len);
    if let Some(op) = hdr.opcode_enum() {
        sink.on_token(
            op,
            TokenPacket {
                header: hdr,
                payload,
            },
        );
    }
    pc.add(len)
}

pub(super) unsafe fn cp_cmd_bind_pipeline(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdBindPipelinePayload>(pc);
    sink.exec_bind_pipeline(p);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_bind_descriptor_sets(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_ref_pod::<CmdBindDescriptorSetsPayload>(pc);
    sink.exec_bind_descriptor_sets(p);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_bind_descriptor_buffers(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_ref_pod::<CmdBindDescriptorBuffersPayload>(pc);
    sink.exec_bind_descriptor_buffers(p);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_descriptor_buffer_offsets(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_ref_pod::<CmdSetDescriptorBufferOffsetsPayload>(pc);
    sink.exec_set_descriptor_buffer_offsets(p);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_bind_descriptor_buffer_embedded_samplers(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_ref_pod::<CmdBindDescriptorBufferEmbeddedSamplersPayload>(pc);
    sink.exec_bind_descriptor_buffer_embedded_samplers(p);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_push_constants(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_ref_pod::<CmdPushConstantsPayload>(pc);
    sink.exec_push_constants(p);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_bind_vertex_buffers(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_ref_pod::<CmdBindVertexBuffersPayload>(pc);
    sink.exec_bind_vertex_buffers(p);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_bind_vertex_buffers2(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_ref_pod::<CmdBindVertexBuffers2Payload>(pc);
    sink.exec_bind_vertex_buffers2(p);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_bind_vertex_buffers3(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_ref_pod::<CmdBindVertexBuffers3Payload>(pc);
    sink.exec_bind_vertex_buffers3(p);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_bind_index_buffer(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdBindIndexBufferPayload>(pc);
    sink.exec_bind_index_buffer(p);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_bind_index_buffer3(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdBindIndexBuffer3Payload>(pc);
    sink.exec_bind_index_buffer3(p);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_viewport(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdSetViewportPayload>(pc);
    sink.exec_set_viewport(p);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_scissor(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdSetScissorPayload>(pc);
    sink.exec_set_scissor(p);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_cull_mode(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.state.dynamic_cull_mode = Some(vk_cull_mode_to_rast(raw));
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_front_face(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.state.dynamic_front_face = Some(vk_front_face_to_rast(raw));
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_blend_constants(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let bc = cp_read_pod::<[f32; 4]>(pc);
    sink.exec_set_blend_constants(bc);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_line_width(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let w = cp_read_pod::<f32>(pc);
    sink.state.dynamic_line_width = Some(w);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_line_stipple(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdSetLineStipplePayload>(pc);
    sink.exec_set_line_stipple(p);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_line_stipple_enable(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.exec_set_line_stipple_enable(raw);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_depth_bias(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdSetDepthBiasPayload>(pc);
    sink.state.dynamic_depth_bias = Some((p.constant_factor, p.clamp, p.slope_factor));
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_stencil_compare_mask(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdSetStencilFaceValPayload>(pc);
    sink.exec_set_stencil_compare_mask(p);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_stencil_write_mask(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdSetStencilFaceValPayload>(pc);
    sink.exec_set_stencil_write_mask(p);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_stencil_reference(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdSetStencilFaceValPayload>(pc);
    sink.exec_set_stencil_reference(p);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_primitive_topology(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.exec_set_primitive_topology(raw);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_depth_test_enable(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.exec_set_depth_test_enable(raw);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_depth_write_enable(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.exec_set_depth_write_enable(raw);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_sample_locations(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdSetSampleLocationsPayload>(pc);
    sink.exec_set_sample_locations(p);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_depth_compare_op(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.exec_set_depth_compare_op(raw);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_stencil_test_enable(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.exec_set_stencil_test_enable(raw);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_stencil_op(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdSetStencilOpPayload>(pc);
    sink.exec_set_stencil_op(p);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_rasterizer_discard_enable(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.state.dynamic_rasterizer_discard_enable = Some(raw != 0);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_depth_clamp_enable_ext(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.state.dynamic_depth_clamp_enable = Some(raw != 0);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_polygon_mode_ext(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.exec_set_polygon_mode_ext(raw);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_sample_mask_ext(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.exec_set_sample_mask_ext(raw);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_alpha_to_coverage_enable_ext(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.exec_set_alpha_to_coverage_enable_ext(raw);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_alpha_to_one_enable_ext(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.exec_set_alpha_to_one_enable_ext(raw);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_color_write_mask_ext(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdSetColorWriteMaskPayload>(pc);
    sink.exec_set_color_write_mask_ext(p);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_color_write_enable_ext(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdSetColorWriteEnablePayload>(pc);
    sink.exec_set_color_write_enable_ext(p);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_logic_op_enable_ext(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    sink.exec_set_logic_op_enable_ext(cp_read_pod(pc));
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_color_blend_enable_ext(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    sink.exec_set_color_blend_enable_ext(cp_read_pod(pc));
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_color_blend_equation_ext(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    sink.exec_set_color_blend_equation_ext(cp_ref_pod(pc));
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_depth_bias_enable(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.state.dynamic_depth_bias_enable = Some(raw != 0);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_primitive_restart_enable(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.state.dynamic_primitive_restart_enable = Some(raw != 0);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_logic_op(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.exec_set_logic_op(raw);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_depth_bounds_test_enable(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.exec_set_depth_bounds_test_enable(raw);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_depth_bounds(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdSetDepthBoundsPayload>(pc);
    sink.exec_set_depth_bounds(p.min_depth_bounds, p.max_depth_bounds);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_set_vertex_input(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_ref_pod::<CmdSetVertexInputPayload>(pc);
    sink.exec_set_vertex_input(p);
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_draw(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdDrawPayload>(pc);
    sink.execute_draw(
        false,
        p.vertex_count,
        p.instance_count,
        p.first_vertex,
        0,
        p.first_instance,
        0,
    );
    cp_tail_next(sink, next_pc, budget)
}

pub(super) unsafe fn cp_cmd_draw_indexed(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdDrawIndexedPayload>(pc);
    sink.execute_draw(
        true,
        p.index_count,
        p.instance_count,
        p.first_index,
        p.vertex_offset,
        p.first_instance,
        0,
    );
    cp_tail_next(sink, next_pc, budget)
}

// Heavy / pass-boundary handlers: execute and return `next_pc` to the trampoline (resets budget).

pub(super) unsafe fn cp_cmd_draw_indirect(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    _budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdDrawIndirectPayload>(pc);
    sink.execute_draw_indirect(false, p.buffer, p.offset, p.draw_count, p.stride);
    next_pc
}

pub(super) unsafe fn cp_cmd_draw_indexed_indirect(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    _budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdDrawIndirectPayload>(pc);
    sink.execute_draw_indirect(true, p.buffer, p.offset, p.draw_count, p.stride);
    next_pc
}

pub(super) unsafe fn cp_cmd_dispatch(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    _budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdDispatchPayload>(pc);
    sink.dispatch_compute_base([0, 0, 0], p);
    next_pc
}

pub(super) unsafe fn cp_cmd_dispatch_base(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    _budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdDispatchBasePayload>(pc);
    sink.dispatch_compute_base(
        [p.base_group_x, p.base_group_y, p.base_group_z],
        CmdDispatchPayload {
            group_count_x: p.group_count_x,
            group_count_y: p.group_count_y,
            group_count_z: p.group_count_z,
        },
    );
    next_pc
}

pub(super) unsafe fn cp_cmd_pipeline_barrier(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    _budget: u32,
) -> *const u8 {
    let hdr = &*(pc as *const TokenHeader);
    let next_pc = pc.add(hdr.byte_len as usize);
    let p = cp_read_pod::<CmdPipelineBarrierPayload>(pc);
    sink.exec_pipeline_barrier(false, hdr.flags, p);
    next_pc
}

pub(super) unsafe fn cp_cmd_pipeline_barrier2(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    _budget: u32,
) -> *const u8 {
    let hdr = &*(pc as *const TokenHeader);
    let next_pc = pc.add(hdr.byte_len as usize);
    let p = cp_read_pod::<CmdPipelineBarrierPayload>(pc);
    sink.exec_pipeline_barrier(true, hdr.flags, p);
    next_pc
}

pub(super) unsafe fn cp_cmd_begin_render_pass(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    _budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let prof_t0 = if crate::stats::profile_enabled() {
        Some(Instant::now())
    } else {
        None
    };
    let hdr = core::ptr::read_unaligned(pc as *const TokenHeader);
    let total_payload = (hdr.byte_len as usize).saturating_sub(core::mem::size_of::<TokenHeader>());
    let pod_sz = core::mem::size_of::<CmdBeginRenderPassPayload>();
    let p = cp_read_pod::<CmdBeginRenderPassPayload>(pc);
    let extra = if hdr.flags != 0 && total_payload > pod_sz {
        core::slice::from_raw_parts(
            pc.add(core::mem::size_of::<TokenHeader>() + pod_sz),
            total_payload - pod_sz,
        )
    } else {
        &[]
    };
    sink.begin_render_pass(p, extra);
    if let Some(t0) = prof_t0 {
        crate::stats::PROF
            .cp_begin_rp_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        crate::stats::PROF
            .cp_begin_rp_calls
            .fetch_add(1, Ordering::Relaxed);
    }
    next_pc
}

pub(super) unsafe fn cp_cmd_next_subpass(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    _budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    sink.advance_subpass();
    next_pc
}

pub(super) unsafe fn cp_cmd_begin_rendering(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    _budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let prof_t0 = if crate::stats::profile_enabled() {
        Some(Instant::now())
    } else {
        None
    };
    let p = cp_read_pod::<CmdBeginRenderingPayload>(pc);
    sink.begin_rendering(p);
    if let Some(t0) = prof_t0 {
        crate::stats::PROF
            .cp_begin_rp_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        crate::stats::PROF
            .cp_begin_rp_calls
            .fetch_add(1, Ordering::Relaxed);
    }
    next_pc
}

pub(super) unsafe fn cp_cmd_end_render_pass(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    _budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    sink.end_render_pass_or_rendering();
    next_pc
}

pub(super) unsafe fn cp_cmd_execute_commands(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    _budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdExecuteCommandsPayload>(pc);
    sink.exec_execute_commands(p);
    next_pc
}

pub(super) const fn build_cp_dispatch_table() -> [CmdFnPtr; CmdOpcode::COUNT] {
    let mut t = [CmdFnPtr(cp_cmd_cold as *const ()); CmdOpcode::COUNT];
    t[CmdOpcode::Nop as usize] = CmdFnPtr(cp_cmd_nop as *const ());
    t[CmdOpcode::SetPatchControlPointsEXT as usize] = CmdFnPtr(cp_cmd_nop as *const ());
    t[CmdOpcode::SetRenderingInputAttachmentIndices as usize] = CmdFnPtr(cp_cmd_nop as *const ());
    t[CmdOpcode::BindPipeline as usize] = CmdFnPtr(cp_cmd_bind_pipeline as *const ());
    t[CmdOpcode::BindDescriptorSets as usize] = CmdFnPtr(cp_cmd_bind_descriptor_sets as *const ());
    t[CmdOpcode::BindDescriptorBuffersEXT as usize] =
        CmdFnPtr(cp_cmd_bind_descriptor_buffers as *const ());
    t[CmdOpcode::SetDescriptorBufferOffsetsEXT as usize] =
        CmdFnPtr(cp_cmd_set_descriptor_buffer_offsets as *const ());
    t[CmdOpcode::SetDescriptorBufferOffsets2EXT as usize] =
        CmdFnPtr(cp_cmd_set_descriptor_buffer_offsets as *const ());
    t[CmdOpcode::BindDescriptorBufferEmbeddedSamplersEXT as usize] =
        CmdFnPtr(cp_cmd_bind_descriptor_buffer_embedded_samplers as *const ());
    t[CmdOpcode::BindDescriptorBufferEmbeddedSamplers2EXT as usize] =
        CmdFnPtr(cp_cmd_bind_descriptor_buffer_embedded_samplers as *const ());
    t[CmdOpcode::PushConstants as usize] = CmdFnPtr(cp_cmd_push_constants as *const ());
    t[CmdOpcode::BindVertexBuffers as usize] = CmdFnPtr(cp_cmd_bind_vertex_buffers as *const ());
    t[CmdOpcode::BindVertexBuffers2 as usize] = CmdFnPtr(cp_cmd_bind_vertex_buffers2 as *const ());
    t[CmdOpcode::BindVertexBuffers3KHR as usize] =
        CmdFnPtr(cp_cmd_bind_vertex_buffers3 as *const ());
    t[CmdOpcode::BindIndexBuffer as usize] = CmdFnPtr(cp_cmd_bind_index_buffer as *const ());
    t[CmdOpcode::BindIndexBuffer2 as usize] = CmdFnPtr(cp_cmd_bind_index_buffer as *const ());
    t[CmdOpcode::BindIndexBuffer3KHR as usize] = CmdFnPtr(cp_cmd_bind_index_buffer3 as *const ());
    t[CmdOpcode::SetViewport as usize] = CmdFnPtr(cp_cmd_set_viewport as *const ());
    t[CmdOpcode::SetScissor as usize] = CmdFnPtr(cp_cmd_set_scissor as *const ());
    t[CmdOpcode::SetCullMode as usize] = CmdFnPtr(cp_cmd_set_cull_mode as *const ());
    t[CmdOpcode::SetFrontFace as usize] = CmdFnPtr(cp_cmd_set_front_face as *const ());
    t[CmdOpcode::SetBlendConstants as usize] = CmdFnPtr(cp_cmd_set_blend_constants as *const ());
    t[CmdOpcode::SetLineWidth as usize] = CmdFnPtr(cp_cmd_set_line_width as *const ());
    t[CmdOpcode::SetLineStipple as usize] = CmdFnPtr(cp_cmd_set_line_stipple as *const ());
    t[CmdOpcode::SetLineStippleEnableEXT as usize] =
        CmdFnPtr(cp_cmd_set_line_stipple_enable as *const ());
    t[CmdOpcode::SetDepthBias as usize] = CmdFnPtr(cp_cmd_set_depth_bias as *const ());
    t[CmdOpcode::SetStencilCompareMask as usize] =
        CmdFnPtr(cp_cmd_set_stencil_compare_mask as *const ());
    t[CmdOpcode::SetStencilWriteMask as usize] =
        CmdFnPtr(cp_cmd_set_stencil_write_mask as *const ());
    t[CmdOpcode::SetStencilReference as usize] =
        CmdFnPtr(cp_cmd_set_stencil_reference as *const ());
    t[CmdOpcode::SetPrimitiveTopology as usize] =
        CmdFnPtr(cp_cmd_set_primitive_topology as *const ());
    t[CmdOpcode::SetDepthTestEnable as usize] = CmdFnPtr(cp_cmd_set_depth_test_enable as *const ());
    t[CmdOpcode::SetDepthWriteEnable as usize] =
        CmdFnPtr(cp_cmd_set_depth_write_enable as *const ());
    t[CmdOpcode::SetSampleLocationsEXT as usize] =
        CmdFnPtr(cp_cmd_set_sample_locations as *const ());
    t[CmdOpcode::SetDepthCompareOp as usize] = CmdFnPtr(cp_cmd_set_depth_compare_op as *const ());
    t[CmdOpcode::SetStencilTestEnable as usize] =
        CmdFnPtr(cp_cmd_set_stencil_test_enable as *const ());
    t[CmdOpcode::SetStencilOp as usize] = CmdFnPtr(cp_cmd_set_stencil_op as *const ());
    t[CmdOpcode::SetRasterizerDiscardEnable as usize] =
        CmdFnPtr(cp_cmd_set_rasterizer_discard_enable as *const ());
    t[CmdOpcode::SetDepthBiasEnable as usize] = CmdFnPtr(cp_cmd_set_depth_bias_enable as *const ());
    t[CmdOpcode::SetDepthClampEnableEXT as usize] =
        CmdFnPtr(cp_cmd_set_depth_clamp_enable_ext as *const ());
    t[CmdOpcode::SetPolygonModeEXT as usize] = CmdFnPtr(cp_cmd_set_polygon_mode_ext as *const ());
    t[CmdOpcode::SetSampleMaskEXT as usize] = CmdFnPtr(cp_cmd_set_sample_mask_ext as *const ());
    t[CmdOpcode::SetAlphaToCoverageEnableEXT as usize] =
        CmdFnPtr(cp_cmd_set_alpha_to_coverage_enable_ext as *const ());
    t[CmdOpcode::SetAlphaToOneEnableEXT as usize] =
        CmdFnPtr(cp_cmd_set_alpha_to_one_enable_ext as *const ());
    t[CmdOpcode::SetColorWriteMaskEXT as usize] =
        CmdFnPtr(cp_cmd_set_color_write_mask_ext as *const ());
    t[CmdOpcode::SetColorWriteEnableEXT as usize] =
        CmdFnPtr(cp_cmd_set_color_write_enable_ext as *const ());
    t[CmdOpcode::SetColorBlendEnableEXT as usize] =
        CmdFnPtr(cp_cmd_set_color_blend_enable_ext as *const ());
    t[CmdOpcode::SetColorBlendEquationEXT as usize] =
        CmdFnPtr(cp_cmd_set_color_blend_equation_ext as *const ());
    t[CmdOpcode::SetPrimitiveRestartEnable as usize] =
        CmdFnPtr(cp_cmd_set_primitive_restart_enable as *const ());
    t[CmdOpcode::SetLogicOpEnableEXT as usize] =
        CmdFnPtr(cp_cmd_set_logic_op_enable_ext as *const ());
    t[CmdOpcode::SetLogicOpEXT as usize] = CmdFnPtr(cp_cmd_set_logic_op as *const ());
    t[CmdOpcode::SetDepthBoundsTestEnable as usize] =
        CmdFnPtr(cp_cmd_set_depth_bounds_test_enable as *const ());
    t[CmdOpcode::SetDepthBounds as usize] = CmdFnPtr(cp_cmd_set_depth_bounds as *const ());
    t[CmdOpcode::SetVertexInputEXT as usize] = CmdFnPtr(cp_cmd_set_vertex_input as *const ());
    t[CmdOpcode::Draw as usize] = CmdFnPtr(cp_cmd_draw as *const ());
    t[CmdOpcode::DrawIndexed as usize] = CmdFnPtr(cp_cmd_draw_indexed as *const ());
    t[CmdOpcode::DrawIndirect as usize] = CmdFnPtr(cp_cmd_draw_indirect as *const ());
    t[CmdOpcode::DrawIndexedIndirect as usize] =
        CmdFnPtr(cp_cmd_draw_indexed_indirect as *const ());
    t[CmdOpcode::Dispatch as usize] = CmdFnPtr(cp_cmd_dispatch as *const ());
    t[CmdOpcode::DispatchBase as usize] = CmdFnPtr(cp_cmd_dispatch_base as *const ());
    t[CmdOpcode::PipelineBarrier as usize] = CmdFnPtr(cp_cmd_pipeline_barrier as *const ());
    t[CmdOpcode::PipelineBarrier2 as usize] = CmdFnPtr(cp_cmd_pipeline_barrier2 as *const ());
    t[CmdOpcode::BeginRenderPass as usize] = CmdFnPtr(cp_cmd_begin_render_pass as *const ());
    t[CmdOpcode::BeginRenderPass2 as usize] = CmdFnPtr(cp_cmd_begin_render_pass as *const ());
    t[CmdOpcode::NextSubpass as usize] = CmdFnPtr(cp_cmd_next_subpass as *const ());
    t[CmdOpcode::NextSubpass2 as usize] = CmdFnPtr(cp_cmd_next_subpass as *const ());
    t[CmdOpcode::BeginRendering as usize] = CmdFnPtr(cp_cmd_begin_rendering as *const ());
    t[CmdOpcode::EndRenderPass as usize] = CmdFnPtr(cp_cmd_end_render_pass as *const ());
    t[CmdOpcode::EndRenderPass2 as usize] = CmdFnPtr(cp_cmd_end_render_pass as *const ());
    t[CmdOpcode::EndRendering as usize] = CmdFnPtr(cp_cmd_end_render_pass as *const ());
    t[CmdOpcode::ExecuteCommands as usize] = CmdFnPtr(cp_cmd_execute_commands as *const ());
    t
}

/// Static compile-time handler table baked directly into `TokenHeader::handler` at CB record time.
pub static CP_DISPATCH_TABLE: [CmdFnPtr; CmdOpcode::COUNT] = build_cp_dispatch_table();

/// End-of-slab sentinel handler written automatically at the tail of every `TokenChunk` slab.
pub const CP_END_SLAB_FN: CmdFnPtr = CmdFnPtr(cp_cmd_end_slab as *const ());

pub fn vk_cull_mode_to_rast(mode: sys::VkCullModeFlags) -> CullMode {
    let front = (mode & sys::VK_CULL_MODE_FRONT_BIT) != 0;
    let back = (mode & sys::VK_CULL_MODE_BACK_BIT) != 0;
    match (front, back) {
        (false, false) => CullMode::None,
        (true, false) => CullMode::Front,
        (false, true) => CullMode::Back,
        (true, true) => CullMode::FrontAndBack,
    }
}

pub fn vk_front_face_to_rast(ff: sys::VkFrontFace) -> FrontFace {
    if ff == sys::VK_FRONT_FACE_CLOCKWISE {
        FrontFace::Clockwise
    } else {
        FrontFace::CounterClockwise
    }
}

/// Replicate single-sample packed pixels (`s0 -> s1, s2, s3`) in backing 4× MSAA memory for all
/// 8×8 tiles overlapping `area` where `packed_table` marks pixels as packed.
pub(super) unsafe fn replicate_packed_tiles_msaa4(
    att: &ActiveAttachment,
    area: PixelRect,
    packed_table: &MsaaPackedTable,
) {
    if att.ptr.is_null()
        || att.samples <= 1
        || att.sample_stride == 0
        || !matches!(att.bpp, 1 | 2 | 4 | 8)
    {
        return;
    }
    let bounds = area.intersect(PixelRect {
        min_x: 0,
        min_y: 0,
        max_x: att.width as i32,
        max_y: att.height as i32,
    });
    if bounds.is_empty() {
        return;
    }
    let (tx0, ty0, tx1, ty1) = bounds.tile_bounds();
    for ty in ty0..ty1 {
        for tx in tx0..tx1 {
            let p = packed_table.get(morton_tile_idx(tx as u32, ty as u32));
            if p != 0 {
                MsaaPackedTable::replicate_tile_msaa4(att, tx, ty, p);
            }
        }
    }
}

#[inline]
pub(super) fn offset_attachment_layer(att: &ActiveAttachment, layer: u32) -> ActiveAttachment {
    if att.ptr.is_null() || layer == 0 {
        return *att;
    }
    if layer >= att.layer_count || att.layer_stride == 0 {
        return ActiveAttachment::default();
    }
    let mut out = *att;
    out.ptr = unsafe { att.ptr.add((layer as usize) * (att.layer_stride as usize)) };
    out
}
