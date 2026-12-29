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

//! Binary pipeline serialization/deserialization and 256-bit key hashing for
//! `VK_KHR_pipeline_binary`.

use vrooom_rast::{CullMode, FrontFace, PixelRect, SampleLocations, Viewport};
use vrooom_vk::sys;

use crate::depth_stencil::StencilFaceState;
use crate::graphics::{
    ColorBlendState, GraphicsPipelineLibraryPart, RawStageDesc, VertexAttrDesc, VertexBindingDesc,
    MAX_COLOR_ATTACHMENTS,
};

/// Global key encoding target architecture and serialization format version so cached
/// binaries never silently mismatch across ISA/ABI/format upgrades.
pub const GLOBAL_PIPELINE_BINARY_KEY: [u8; 32] = if cfg!(target_arch = "aarch64") {
    *b"VROOOM-PIPEBIN-AARCH64-CL136-V09"
} else {
    *b"VROOOM-PIPEBIN-X86_64--CL136-V09"
};
pub(crate) const MAGIC_COMPUTE: &[u8; 8] = b"VROOMBC5";
pub(crate) const MAGIC_GRAPHICS: &[u8; 8] = b"VROOMBG8";

pub fn hash_256(tag: &[u8], payload: &[u8]) -> [u8; 32] {
    vrooom_jit::sha256_tagged(tag, payload)
}

struct BinWriter(Vec<u8>);

impl BinWriter {
    fn new(magic: &[u8; 8]) -> Self {
        let mut v = Vec::with_capacity(512);
        v.extend_from_slice(magic);
        Self(v)
    }
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn bool(&mut self, v: bool) {
        self.0.push(u8::from(v));
    }
    fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn i32(&mut self, v: i32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.u32(v.to_bits());
    }
    fn str(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.0.extend_from_slice(s.as_bytes());
    }
    fn stage(&mut self, st: &Option<RawStageDesc>) {
        match st {
            None => self.bool(false),
            Some(s) => {
                self.bool(true);
                self.str(&s.entry_name);
                self.u32(s.words.len() as u32);
                for &w in &s.words {
                    self.u32(w);
                }
                self.u32(s.spec_overrides.len() as u32);
                for &(k, v) in &s.spec_overrides {
                    self.u32(k);
                    self.u64(v);
                }
            }
        }
    }
    fn stencil(&mut self, s: &StencilFaceState) {
        self.u32(s.fail_op as u32);
        self.u32(s.pass_op as u32);
        self.u32(s.depth_fail_op as u32);
        self.u32(s.compare_op as u32);
        self.u32(s.compare_mask);
        self.u32(s.write_mask);
        self.u32(s.reference);
    }
    fn sample_locs(&mut self, sl: &Option<SampleLocations>) {
        match sl {
            None => self.bool(false),
            Some(s) => {
                self.bool(true);
                self.u8(s.count);
                for i in 0..4 {
                    self.f32(s.offsets_f32[i].0);
                    self.f32(s.offsets_f32[i].1);
                }
            }
        }
    }
    fn db_layout(&mut self, dl: Option<&vrooom_jit::DbPipelineLayoutDesc>) {
        match dl {
            None => self.bool(false),
            Some(d) => {
                self.bool(true);
                for set_opt in &d.sets {
                    match set_opt {
                        None => self.bool(false),
                        Some(ds) => {
                            self.bool(true);
                            self.bool(ds.is_push_descriptor);
                            self.bool(ds.is_embedded_samplers);
                            self.u32(ds.bindings.len() as u32);
                            for b in &ds.bindings {
                                self.u32(b.vk_binding);
                                self.u64(b.byte_offset);
                                self.u32(b.stride);
                                self.u32(b.count);
                                let flags = u8::from(b.is_inline_ubo)
                                    | (u8::from(b.is_combined) << 1)
                                    | (u8::from(b.is_accel_struct) << 2)
                                    | (u8::from(b.has_imm_samplers) << 3);
                                self.u8(flags);
                                self.u32(b.imm_sampler_base);
                            }
                        }
                    }
                }
            }
        }
    }
    fn db_imm_samplers(
        &mut self,
        samps: &[Option<std::sync::Arc<[vrooom_jit::DescriptorSamplerBinding]>>;
             vrooom_jit::MAX_DESCRIPTOR_SETS],
    ) {
        const SAMP_SZ: usize = core::mem::size_of::<vrooom_jit::DescriptorSamplerBinding>();
        for opt in samps {
            match opt {
                None => self.u32(0),
                Some(arr) => {
                    self.u32(arr.len() as u32);
                    for s in arr.iter() {
                        let bytes = unsafe {
                            core::slice::from_raw_parts(
                                (s as *const vrooom_jit::DescriptorSamplerBinding) as *const u8,
                                SAMP_SZ,
                            )
                        };
                        self.0.extend_from_slice(bytes);
                    }
                }
            }
        }
    }
}

struct BinReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(buf: &'a [u8], expected_magic: &[u8; 8]) -> Option<Self> {
        if buf.len() < 8 || &buf[0..8] != expected_magic {
            return None;
        }
        Some(Self { buf, pos: 8 })
    }
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        if end > self.buf.len() {
            return None;
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Some(s)
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }
    fn finish(self) -> Option<()> {
        (self.pos == self.buf.len()).then_some(())
    }
    fn bool(&mut self) -> Option<bool> {
        match self.u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
    fn u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.take(2)?.try_into().ok()?))
    }
    fn i32(&mut self) -> Option<i32> {
        Some(i32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn f32(&mut self) -> Option<f32> {
        Some(f32::from_bits(self.u32()?))
    }
    fn str(&mut self) -> Option<String> {
        let len = self.u32()? as usize;
        if len > self.remaining() {
            return None;
        }
        let bytes = self.take(len)?;
        Some(std::str::from_utf8(bytes).ok()?.to_owned())
    }
    fn stage(&mut self) -> Option<Option<RawStageDesc>> {
        if !self.bool()? {
            return Some(None);
        }
        let entry_name = self.str()?;
        let n_words = self.u32()? as usize;
        if n_words.checked_mul(4).is_none_or(|b| b > self.remaining()) {
            return None;
        }
        let mut words = Vec::with_capacity(n_words);
        for _ in 0..n_words {
            words.push(self.u32()?);
        }
        let n_spec = self.u32()? as usize;
        if n_spec.checked_mul(12).is_none_or(|b| b > self.remaining()) {
            return None;
        }
        let mut spec_overrides = Vec::with_capacity(n_spec);
        for _ in 0..n_spec {
            spec_overrides.push((self.u32()?, self.u64()?));
        }
        Some(Some(RawStageDesc {
            words,
            entry_name,
            spec_overrides,
        }))
    }
    fn stencil(&mut self) -> Option<StencilFaceState> {
        Some(StencilFaceState {
            fail_op: self.u32()? as sys::VkStencilOp,
            pass_op: self.u32()? as sys::VkStencilOp,
            depth_fail_op: self.u32()? as sys::VkStencilOp,
            compare_op: self.u32()? as sys::VkCompareOp,
            compare_mask: self.u32()?,
            write_mask: self.u32()?,
            reference: self.u32()?,
        })
    }
    fn sample_locs(&mut self) -> Option<Option<SampleLocations>> {
        if !self.bool()? {
            return Some(None);
        }
        let count = self.u8()?.clamp(1, 4);
        let mut coords = [(0.5f32, 0.5f32); 4];
        for c in &mut coords {
            *c = (self.f32()?, self.f32()?);
        }
        Some(Some(SampleLocations::from_f32(
            count,
            &coords[..count as usize],
        )))
    }
    fn db_layout(&mut self) -> Option<Option<std::sync::Arc<vrooom_jit::DbPipelineLayoutDesc>>> {
        if !self.bool()? {
            return Some(None);
        }
        let mut dl = vrooom_jit::DbPipelineLayoutDesc::default();
        for set_slot in &mut dl.sets {
            if !self.bool()? {
                *set_slot = None;
                continue;
            }
            let is_push_descriptor = self.bool()?;
            let is_embedded_samplers = self.bool()?;
            let nb = self.u32()? as usize;
            // Each binding encodes 25 bytes (u32 + u64 + u32 + u32 + u8 + u32).
            if nb.checked_mul(25).is_none_or(|b| b > self.remaining()) {
                return None;
            }
            let mut bindings = Vec::with_capacity(nb);
            let mut prev_vk_binding: Option<u32> = None;
            for _ in 0..nb {
                let vk_binding = self.u32()?;
                if prev_vk_binding.is_some_and(|prev| vk_binding <= prev) {
                    return None;
                }
                prev_vk_binding = Some(vk_binding);
                let byte_offset = self.u64()?;
                let stride = self.u32()?;
                let count = self.u32()?;
                let flags = self.u8()?;
                if (flags & !0x0F) != 0 {
                    return None;
                }
                let imm_sampler_base = self.u32()?;
                let is_inline_ubo = (flags & 1) != 0;
                if !byte_offset.is_multiple_of(vrooom_jit::DB_OFFSET_ALIGNMENT)
                    || !(stride as u64).is_multiple_of(8)
                {
                    return None;
                }
                if is_inline_ubo {
                    byte_offset.checked_add(count as u64)?;
                } else {
                    let span = (count as u64).checked_mul(stride as u64)?;
                    byte_offset.checked_add(span)?;
                }
                bindings.push(vrooom_jit::DbBindingDesc {
                    vk_binding,
                    byte_offset,
                    stride,
                    count,
                    is_inline_ubo,
                    is_combined: (flags & 2) != 0,
                    is_accel_struct: (flags & 4) != 0,
                    has_imm_samplers: (flags & 8) != 0,
                    imm_sampler_base,
                });
            }
            *set_slot = Some(vrooom_jit::DbSetLayoutDesc {
                is_push_descriptor,
                is_embedded_samplers,
                bindings,
            });
        }
        Some(Some(std::sync::Arc::new(dl)))
    }
    fn db_imm_samplers(
        &mut self,
    ) -> Option<
        [Option<std::sync::Arc<[vrooom_jit::DescriptorSamplerBinding]>>;
            vrooom_jit::MAX_DESCRIPTOR_SETS],
    > {
        const SAMP_SZ: usize = core::mem::size_of::<vrooom_jit::DescriptorSamplerBinding>();
        let mut out: [Option<std::sync::Arc<[vrooom_jit::DescriptorSamplerBinding]>>;
            vrooom_jit::MAX_DESCRIPTOR_SETS] = core::array::from_fn(|_| None);
        for slot in &mut out {
            let n = self.u32()? as usize;
            if n == 0 {
                continue;
            }
            if n.checked_mul(SAMP_SZ).is_none_or(|b| b > self.remaining()) {
                return None;
            }
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                let bytes = self.take(SAMP_SZ)?;
                let mut sb = vrooom_jit::DescriptorSamplerBinding::default();
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        bytes.as_ptr(),
                        (&mut sb as *mut vrooom_jit::DescriptorSamplerBinding) as *mut u8,
                        SAMP_SZ,
                    );
                }
                // Sanitize float fields so crafted pipeline binaries can never trigger NaN
                // clamp panics on sampler LOD or anisotropy bounds.
                sb.max_anisotropy = if sb.max_anisotropy.is_finite() {
                    sb.max_anisotropy.clamp(1.0, 16.0)
                } else {
                    1.0
                };
                if !sb.mip_lod_bias.is_finite() {
                    sb.mip_lod_bias = 0.0;
                }
                if !sb.min_lod.is_finite() {
                    sb.min_lod = 0.0;
                }
                if !sb.max_lod.is_finite() {
                    sb.max_lod = 1000.0;
                }
                if sb.max_lod < sb.min_lod {
                    sb.max_lod = sb.min_lod;
                }
                v.push(sb);
            }
            *slot = Some(std::sync::Arc::from(v));
        }
        Some(out)
    }
}

/// Cross-check that every non-embedded DB binding declaring `has_imm_samplers` has its
/// `[imm_sampler_base, imm_sampler_base + count)` slice inside `db_imm[set]`.
fn validate_db_layout_imm_samplers(
    db_layout: Option<&vrooom_jit::DbPipelineLayoutDesc>,
    db_imm: &[Option<std::sync::Arc<[vrooom_jit::DescriptorSamplerBinding]>>;
         vrooom_jit::MAX_DESCRIPTOR_SETS],
) -> bool {
    let Some(dl) = db_layout else {
        return true;
    };
    for (s, set_opt) in dl.sets.iter().enumerate() {
        let Some(set) = set_opt else {
            continue;
        };
        if set.is_embedded_samplers {
            continue;
        }
        let imm_len = db_imm[s].as_ref().map_or(0usize, |a| a.len());
        for b in &set.bindings {
            if b.has_imm_samplers {
                let end = (b.imm_sampler_base as usize).checked_add(b.count as usize);
                if end.is_none_or(|e| e > imm_len) {
                    return false;
                }
            }
        }
    }
    true
}

pub type ComputeBinaryData = (
    Vec<u32>,
    String,
    Vec<(u32, u64)>,
    Vec<(u32, u32, u32)>,
    u32,
    bool,
    Option<std::sync::Arc<vrooom_jit::DbPipelineLayoutDesc>>,
    [Option<std::sync::Arc<[vrooom_jit::DescriptorSamplerBinding]>>;
        vrooom_jit::MAX_DESCRIPTOR_SETS],
);

#[allow(clippy::too_many_arguments)]
pub fn serialize_compute_binary(
    words: &[u32],
    entry_name: &str,
    spec_key: &[(u32, u64)],
    binding_remap: &[(u32, u32, u32)],
    subgroup_size: u32,
    is_descriptor_buffer: bool,
    db_layout: Option<&vrooom_jit::DbPipelineLayoutDesc>,
    db_imm_samplers: &[Option<std::sync::Arc<[vrooom_jit::DescriptorSamplerBinding]>>;
         vrooom_jit::MAX_DESCRIPTOR_SETS],
) -> Vec<u8> {
    let mut w = BinWriter::new(MAGIC_COMPUTE);
    w.str(entry_name);
    w.u32(subgroup_size);
    w.u32(words.len() as u32);
    for &wd in words {
        w.u32(wd);
    }
    w.u32(spec_key.len() as u32);
    for &(k, v) in spec_key {
        w.u32(k);
        w.u64(v);
    }
    w.u32(binding_remap.len() as u32);
    for &(s, b, d) in binding_remap {
        w.u32(s);
        w.u32(b);
        w.u32(d);
    }
    w.bool(is_descriptor_buffer);
    w.db_layout(db_layout);
    w.db_imm_samplers(db_imm_samplers);
    w.0
}

pub fn deserialize_compute_binary(data: &[u8]) -> Option<ComputeBinaryData> {
    let mut r = BinReader::new(data, MAGIC_COMPUTE)?;
    let entry_name = r.str()?;
    let subgroup_size = r.u32()?;
    if !matches!(subgroup_size, 4 | 8 | 16 | 32 | 64) {
        return None;
    }
    let nw = r.u32()? as usize;
    if nw.checked_mul(4).is_none_or(|b| b > r.remaining()) {
        return None;
    }
    let mut words = Vec::with_capacity(nw);
    for _ in 0..nw {
        words.push(r.u32()?);
    }
    let ns = r.u32()? as usize;
    if ns.checked_mul(12).is_none_or(|b| b > r.remaining()) {
        return None;
    }
    let mut spec = Vec::with_capacity(ns);
    for _ in 0..ns {
        spec.push((r.u32()?, r.u64()?));
    }
    let nr = r.u32()? as usize;
    if nr.checked_mul(12).is_none_or(|b| b > r.remaining()) {
        return None;
    }
    let mut remap = Vec::with_capacity(nr);
    for _ in 0..nr {
        remap.push((r.u32()?, r.u32()?, r.u32()?));
    }
    let is_db = r.bool()?;
    let db_layout = r.db_layout()?;
    let db_imm = r.db_imm_samplers()?;
    r.finish()?;
    if !validate_db_layout_imm_samplers(db_layout.as_deref(), &db_imm) {
        return None;
    }
    Some((
        words,
        entry_name,
        spec,
        remap,
        subgroup_size,
        is_db,
        db_layout,
        db_imm,
    ))
}

pub fn serialize_graphics_binary(part: &GraphicsPipelineLibraryPart) -> Vec<u8> {
    let mut w = BinWriter::new(MAGIC_GRAPHICS);
    w.u32(part.flags);
    w.u32(part.binding_remap.len() as u32);
    for &(s, b, d) in &part.binding_remap {
        w.u32(s);
        w.u32(b);
        w.u32(d);
    }
    w.stage(&part.vs_raw);
    w.stage(&part.gs_raw);
    w.stage(&part.fs_raw);
    w.u8(match part.cull_mode {
        CullMode::None => 0,
        CullMode::Front => 1,
        CullMode::Back => 2,
        CullMode::FrontAndBack => 3,
    });
    w.u8(match part.front_face {
        FrontFace::CounterClockwise => 0,
        FrontFace::Clockwise => 1,
    });
    w.u32(part.polygon_mode as u32);
    w.bool(part.rasterizer_discard_enable);
    w.bool(part.depth_clamp_enable);
    w.bool(part.negative_one_to_one);
    w.bool(part.depth_bias_enable);
    w.f32(part.depth_bias_constant);
    w.f32(part.depth_bias_clamp);
    w.f32(part.depth_bias_slope);
    w.f32(part.line_width);
    w.u32(part.line_rasterization_mode);
    w.bool(part.stippled_line_enable);
    w.u32(part.line_stipple_factor);
    w.u16(part.line_stipple_pattern);
    w.bool(part.provoking_vertex_last);
    w.u32(part.rasterization_stream);
    w.u8(part.static_viewport_count);
    for vp_opt in &part.static_viewports {
        match vp_opt {
            None => w.bool(false),
            Some(vp) => {
                w.bool(true);
                w.f32(vp.x);
                w.f32(vp.y);
                w.f32(vp.width);
                w.f32(vp.height);
                w.f32(vp.min_depth);
                w.f32(vp.max_depth);
                w.bool(vp.negative_one_to_one);
            }
        }
    }
    w.u8(part.static_scissor_count);
    for sc_opt in &part.static_scissors {
        match sc_opt {
            None => w.bool(false),
            Some(sc) => {
                w.bool(true);
                w.i32(sc.min_x);
                w.i32(sc.min_y);
                w.i32(sc.max_x);
                w.i32(sc.max_y);
            }
        }
    }
    for b in &part.vertex_bindings {
        match b {
            None => w.bool(false),
            Some(vb) => {
                w.bool(true);
                w.u32(vb.binding);
                w.u32(vb.stride);
                w.u32(vb.input_rate as u32);
                w.u32(vb.divisor);
            }
        }
    }
    w.u32(part.vertex_attr_count as u32);
    for a in &part.vertex_attrs {
        match a {
            None => w.bool(false),
            Some(va) => {
                w.bool(true);
                w.u32(va.location);
                w.u32(va.binding);
                w.u32(va.format as u32);
                w.u32(va.offset);
            }
        }
    }
    w.u32(part.topology as u32);
    w.bool(part.primitive_restart_enable);
    w.bool(part.depth_test_enable);
    w.bool(part.depth_write_enable);
    w.u32(part.depth_compare_op as u32);
    w.bool(part.depth_bounds_test_enable);
    w.f32(part.min_depth_bounds);
    w.f32(part.max_depth_bounds);
    w.bool(part.stencil_test_enable);
    w.stencil(&part.stencil_front);
    w.stencil(&part.stencil_back);
    w.bool(part.has_fs_multisample);
    w.u32(part.fs_rasterization_samples);
    w.bool(part.fs_sample_shading_enable);
    w.f32(part.fs_min_sample_shading);
    w.u32(part.fs_sample_mask);
    w.bool(part.fs_sample_locations_enable);
    w.sample_locs(&part.fs_static_sample_locations);
    w.bool(part.pre_raster_view_index_from_device_index);
    w.bool(part.frag_view_index_from_device_index);
    w.u32(part.color_blend_count as u32);
    w.u8(part.color_write_disable);
    for bl in &part.blends {
        w.bool(bl.enable);
        w.u32(bl.src_color as u32);
        w.u32(bl.dst_color as u32);
        w.u32(bl.color_op as u32);
        w.u32(bl.src_alpha as u32);
        w.u32(bl.dst_alpha as u32);
        w.u32(bl.alpha_op as u32);
        w.u32(bl.write_mask);
    }
    match part.color_attachment_locations {
        None => w.bool(false),
        Some(locs) => {
            w.bool(true);
            for l in locs {
                w.u32(l);
            }
        }
    }
    w.bool(part.logic_op_enable);
    w.u32(part.logic_op as u32);
    match part.static_blend_constants {
        None => w.bool(false),
        Some(bc) => {
            w.bool(true);
            for c in bc {
                w.f32(c);
            }
        }
    }
    w.u32(part.rasterization_samples);
    w.bool(part.sample_shading_enable);
    w.f32(part.min_sample_shading);
    w.u32(part.sample_mask);
    w.bool(part.alpha_to_coverage_enable);
    w.bool(part.alpha_to_one_enable);
    w.bool(part.sample_locations_enable);
    w.sample_locs(&part.static_sample_locations);
    w.u64(part.dynamic_state_mask);
    w.bool(part.is_descriptor_buffer);
    w.db_layout(part.db_layout.as_deref());
    w.db_imm_samplers(&part.db_immutable_samplers);
    w.0
}

pub fn deserialize_graphics_binary(data: &[u8]) -> Option<GraphicsPipelineLibraryPart> {
    let mut r = BinReader::new(data, MAGIC_GRAPHICS)?;
    let mut part = GraphicsPipelineLibraryPart::default();
    part.flags = r.u32()?;
    let nr = r.u32()? as usize;
    if nr.checked_mul(12).is_none_or(|b| b > r.remaining()) {
        return None;
    }
    part.binding_remap.reserve(nr);
    for _ in 0..nr {
        part.binding_remap.push((r.u32()?, r.u32()?, r.u32()?));
    }
    part.vs_raw = r.stage()?;
    part.gs_raw = r.stage()?;
    part.fs_raw = r.stage()?;
    part.cull_mode = match r.u8()? {
        1 => CullMode::Front,
        2 => CullMode::Back,
        3 => CullMode::FrontAndBack,
        _ => CullMode::None,
    };
    part.front_face = match r.u8()? {
        1 => FrontFace::Clockwise,
        _ => FrontFace::CounterClockwise,
    };
    part.polygon_mode = r.u32()? as sys::VkPolygonMode;
    part.rasterizer_discard_enable = r.bool()?;
    part.depth_clamp_enable = r.bool()?;
    part.negative_one_to_one = r.bool()?;
    part.depth_bias_enable = r.bool()?;
    part.depth_bias_constant = r.f32()?;
    part.depth_bias_clamp = r.f32()?;
    part.depth_bias_slope = r.f32()?;
    part.line_width = r.f32()?;
    part.line_rasterization_mode = r.u32()?;
    part.stippled_line_enable = r.bool()?;
    part.line_stipple_factor = r.u32()?;
    part.line_stipple_pattern = r.u16()?;
    part.provoking_vertex_last = r.bool()?;
    part.rasterization_stream = r.u32()?;
    part.static_viewport_count = r.u8()?.clamp(1, crate::graphics::MAX_VIEWPORTS as u8);
    for slot in &mut part.static_viewports {
        *slot = if r.bool()? {
            Some(Viewport {
                x: r.f32()?,
                y: r.f32()?,
                width: r.f32()?,
                height: r.f32()?,
                min_depth: r.f32()?,
                max_depth: r.f32()?,
                negative_one_to_one: r.bool()?,
            })
        } else {
            None
        };
    }
    part.static_scissor_count = r.u8()?.clamp(1, crate::graphics::MAX_VIEWPORTS as u8);
    for slot in &mut part.static_scissors {
        *slot = if r.bool()? {
            Some(PixelRect {
                min_x: r.i32()?,
                min_y: r.i32()?,
                max_x: r.i32()?,
                max_y: r.i32()?,
            })
        } else {
            None
        };
    }
    for slot in &mut part.vertex_bindings {
        *slot = if r.bool()? {
            Some(VertexBindingDesc {
                binding: r.u32()?,
                stride: r.u32()?,
                input_rate: r.u32()? as sys::VkVertexInputRate,
                divisor: r.u32()?,
            })
        } else {
            None
        };
    }
    part.vertex_attr_count = (r.u32()? as usize).min(16);
    for slot in &mut part.vertex_attrs {
        *slot = if r.bool()? {
            Some(VertexAttrDesc {
                location: r.u32()?,
                binding: r.u32()?,
                format: r.u32()? as sys::VkFormat,
                offset: r.u32()?,
            })
        } else {
            None
        };
    }
    part.topology = r.u32()? as sys::VkPrimitiveTopology;
    part.primitive_restart_enable = r.bool()?;
    part.depth_test_enable = r.bool()?;
    part.depth_write_enable = r.bool()?;
    part.depth_compare_op = r.u32()? as sys::VkCompareOp;
    part.depth_bounds_test_enable = r.bool()?;
    part.min_depth_bounds = r.f32()?;
    part.max_depth_bounds = r.f32()?;
    part.stencil_test_enable = r.bool()?;
    part.stencil_front = r.stencil()?;
    part.stencil_back = r.stencil()?;
    part.has_fs_multisample = r.bool()?;
    part.fs_rasterization_samples = match r.u32()? {
        4 => 4,
        _ => 1,
    };
    part.fs_sample_shading_enable = r.bool()?;
    part.fs_min_sample_shading = r.f32()?;
    part.fs_sample_mask = r.u32()?;
    part.fs_sample_locations_enable = r.bool()?;
    part.fs_static_sample_locations = r.sample_locs()?;
    part.pre_raster_view_index_from_device_index = r.bool()?;
    part.frag_view_index_from_device_index = r.bool()?;
    part.color_blend_count = (r.u32()? as usize).min(MAX_COLOR_ATTACHMENTS);
    part.color_write_disable = r.u8()?;
    for bl in &mut part.blends {
        *bl = ColorBlendState {
            enable: r.bool()?,
            src_color: r.u32()? as sys::VkBlendFactor,
            dst_color: r.u32()? as sys::VkBlendFactor,
            color_op: r.u32()? as sys::VkBlendOp,
            src_alpha: r.u32()? as sys::VkBlendFactor,
            dst_alpha: r.u32()? as sys::VkBlendFactor,
            alpha_op: r.u32()? as sys::VkBlendOp,
            write_mask: r.u32()?,
        };
    }
    part.color_attachment_locations = if r.bool()? {
        let mut locs = [0u32; MAX_COLOR_ATTACHMENTS];
        for l in &mut locs {
            *l = r.u32()?;
        }
        Some(locs)
    } else {
        None
    };
    part.logic_op_enable = r.bool()?;
    part.logic_op = r.u32()? as sys::VkLogicOp;
    part.static_blend_constants = if r.bool()? {
        Some([r.f32()?, r.f32()?, r.f32()?, r.f32()?])
    } else {
        None
    };
    part.rasterization_samples = match r.u32()? {
        4 => 4,
        _ => 1,
    };
    part.sample_shading_enable = r.bool()?;
    part.min_sample_shading = r.f32()?;
    part.sample_mask = r.u32()?;
    part.alpha_to_coverage_enable = r.bool()?;
    part.alpha_to_one_enable = r.bool()?;
    part.sample_locations_enable = r.bool()?;
    part.static_sample_locations = r.sample_locs()?;
    part.dynamic_state_mask = r.u64()?;
    part.is_descriptor_buffer = r.bool()?;
    part.db_layout = r.db_layout()?;
    part.db_immutable_samplers = r.db_imm_samplers()?;
    r.finish()?;
    if !validate_db_layout_imm_samplers(part.db_layout.as_deref(), &part.db_immutable_samplers) {
        return None;
    }
    Some(part)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipeline_binary_rejects_crafted_huge_counts_and_trailing_bytes() {
        // Crafted short compute binary header with u32::MAX spirv word count must return None
        // immediately without attempting a multi-gigabyte Vec::with_capacity allocation!
        let mut crafted = Vec::new();
        crafted.extend_from_slice(MAGIC_COMPUTE);
        crafted.extend_from_slice(&u32::MAX.to_le_bytes()); // huge spirv word count
        crafted.extend_from_slice(&0u32.to_le_bytes());
        assert!(deserialize_compute_binary(&crafted).is_none());

        // Round-trip graphics partial binary preserves rasterization_stream and rejects trailing garbage.
        let mut part = GraphicsPipelineLibraryPart::default();
        part.rasterization_stream = 2;
        part.rasterization_samples = 4;
        part.depth_bounds_test_enable = true;
        part.min_depth_bounds = 0.2;
        part.max_depth_bounds = 0.8;
        part.pre_raster_view_index_from_device_index = true;
        part.frag_view_index_from_device_index = true;
        let encoded = serialize_graphics_binary(&part);
        let decoded = deserialize_graphics_binary(&encoded).expect("valid graphics binary");
        assert_eq!(decoded.rasterization_stream, 2);
        assert_eq!(decoded.rasterization_samples, 4);
        assert!(decoded.depth_bounds_test_enable);
        assert_eq!(decoded.min_depth_bounds, 0.2);
        assert_eq!(decoded.max_depth_bounds, 0.8);
        assert!(decoded.pre_raster_view_index_from_device_index);
        assert!(decoded.frag_view_index_from_device_index);

        let mut with_trailing = encoded.clone();
        with_trailing.push(0xAA);
        assert!(
            deserialize_graphics_binary(&with_trailing).is_none(),
            "trailing garbage bytes must be rejected"
        );
    }

    #[test]
    fn dynamic_state_mask_bit_meanings_and_high_bits_round_trip() {
        use crate::graphics::*;
        // Snapshot: widening the mask must not renumber any existing state.
        let bits: [u64; 40] = [
            DYN_VIEWPORT,
            DYN_SCISSOR,
            DYN_LINE_WIDTH,
            DYN_DEPTH_BIAS,
            DYN_BLEND_CONSTANTS,
            DYN_STENCIL_COMPARE_MASK,
            DYN_STENCIL_WRITE_MASK,
            DYN_STENCIL_REFERENCE,
            DYN_CULL_MODE,
            DYN_FRONT_FACE,
            DYN_PRIMITIVE_TOPOLOGY,
            DYN_DEPTH_TEST_ENABLE,
            DYN_DEPTH_WRITE_ENABLE,
            DYN_DEPTH_COMPARE_OP,
            DYN_STENCIL_TEST_ENABLE,
            DYN_STENCIL_OP,
            DYN_RASTERIZER_DISCARD_ENABLE,
            DYN_DEPTH_BIAS_ENABLE,
            DYN_PRIMITIVE_RESTART_ENABLE,
            DYN_SAMPLE_LOCATIONS_EXT,
            DYN_VERTEX_INPUT_BINDING_STRIDE,
            DYN_DEPTH_BOUNDS_TEST_ENABLE,
            DYN_DEPTH_BOUNDS,
            DYN_LOGIC_OP_EXT,
            DYN_PATCH_CONTROL_POINTS_EXT,
            DYN_VERTEX_INPUT_EXT,
            DYN_LINE_STIPPLE,
            DYN_LINE_STIPPLE_ENABLE_EXT,
            DYN_VIEWPORT_WITH_COUNT,
            DYN_SCISSOR_WITH_COUNT,
            DYN_DEPTH_CLAMP_ENABLE_EXT,
            DYN_POLYGON_MODE_EXT,
            DYN_COLOR_WRITE_MASK_EXT,
            DYN_SAMPLE_MASK_EXT,
            DYN_ALPHA_TO_COVERAGE_ENABLE_EXT,
            DYN_ALPHA_TO_ONE_ENABLE_EXT,
            DYN_COLOR_WRITE_ENABLE_EXT,
            DYN_LOGIC_OP_ENABLE_EXT,
            DYN_COLOR_BLEND_ENABLE_EXT,
            DYN_COLOR_BLEND_EQUATION_EXT,
        ];
        for (i, bit) in bits.iter().enumerate() {
            assert_eq!(*bit, 1u64 << i, "bit {i} renumbered");
        }
        // Bits above 31 (reserved for the next dynamic states) survive the
        // pipeline-binary round trip instead of truncating to u32.
        let mut part = GraphicsPipelineLibraryPart::default();
        part.dynamic_state_mask =
            DYN_POLYGON_MODE_EXT | DYN_COLOR_WRITE_MASK_EXT | (1u64 << 33) | (1u64 << 63);
        part.color_write_disable = 0x82;
        let encoded = serialize_graphics_binary(&part);
        let decoded = deserialize_graphics_binary(&encoded).expect("valid graphics binary");
        assert_eq!(decoded.dynamic_state_mask, part.dynamic_state_mask);
        assert_eq!(decoded.color_write_disable, part.color_write_disable);
        // Linking a fragment-output library carries the disable bits over.
        part.flags = sys::VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT;
        let mut linked = GraphicsPipelineLibraryPart::default();
        linked.merge_from(&part);
        assert_eq!(linked.color_write_disable, part.color_write_disable);
    }
}
