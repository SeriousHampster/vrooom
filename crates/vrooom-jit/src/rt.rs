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

//! Software Ray Tracing Acceleration Structures (`VK_KHR_acceleration_structure`) and
//! Ray Query (`VK_KHR_ray_query`) BVH2 Builder, Serializer, and Traversal Engine.
//!
//! # Architecture
//! - **Self-Contained Flat Binary BVH**: Built directly inside the application's `VkBuffer`
//!   memory (`VkDeviceAddress == host virtual pointer`), so `vkGetAccelerationStructureDeviceAddressKHR`,
//!   `OpConvertUToAccelerationStructureKHR`, `vkCmdCopyAccelerationStructureKHR`, and TLAS->BLAS
//!   references require zero side-table lookups during traversal.
//! - **Cache-Line-Paired 32-Byte BVH2 Nodes**: Sibling pairs `(left, left + 1)` share a single
//!   64-byte cache line; binned SAH (8 bins across X/Y/Z) builds high-quality trees in O(N log N).
//! - **Fast Opaque Path + Full Resumable Candidate Path**: Opaque-only rays (e.g. `vkQuake`
//!   `r_rtshadows`) traverse in registers with zero stack spills; non-opaque triangles and
//!   procedural AABBs cleanly pause/resume `OpRayQueryProceedKHR` per SIMD lane.
//!
//! ## Sections
//! - Constants, ABI structs (`AsHeader`, `BvhNode`, `BlasPrim`, `TlasInst`, `RayQueryLane`)
//! - `calc_build_sizes` / `build_blas_ext` / `build_tlas_ext`: binned-SAH BVH2 builders
//! - `copy_as_bounded` / `serialize_as_bounded` / `deserialize_as_ext`: AS copy & serialization
//! - `traverse_opaque_only` / `proceed_lane`: single-ray and candidate-yielding BVH2 traversal
//! - `vrooom_ray_query_*_quad`: 4-lane SIMD JIT runtime entrypoints & unit tests

use core::mem::size_of;

use crate::f16_to_f32_bits;

// ============================================================================
// Constants & Flag Bits (matching Vulkan / SPIR-V exact values)
// ============================================================================

pub const AS_MAGIC_BLAS: u32 = 0x5642_4C53; // "VBLS"
pub const AS_MAGIC_TLAS: u32 = 0x5654_4C53; // "VTLS"
pub const AS_FORMAT_VERSION: u32 = 1;

/// Fixed 16-byte driver & compatibility UUIDs for `VK_KHR_acceleration_structure` serialization.
pub const VROOOM_AS_DRIVER_UUID: [u8; 16] = [
    0x56, 0x52, 0x4F, 0x4F, 0x4F, 0x4D, 0x2D, 0x41, // "VROOOM-A"
    0x53, 0x2D, 0x44, 0x52, 0x56, 0x2D, 0x56, 0x31, // "S-DRV-V1"
];
pub const VROOOM_AS_COMPAT_UUID: [u8; 16] = [
    0x56, 0x52, 0x4F, 0x4F, 0x4F, 0x4D, 0x2D, 0x42, // "VROOOM-B"
    0x56, 0x48, 0x32, 0x2D, 0x56, 0x30, 0x30, 0x31, // "VH2-V001"
];

/// Serialized header: driverUUID(16) + compatUUID(16) + serializedSize(8) + deserializedSize(8) + blasCount(8).
pub const AS_SERIALIZED_HEADER_BYTES: usize = 56;

// SPIR-V / Vulkan RayFlags bits
pub const RAY_FLAG_NONE: u32 = 0x0000;
pub const RAY_FLAG_OPAQUE: u32 = 0x0001;
pub const RAY_FLAG_NO_OPAQUE: u32 = 0x0002;
pub const RAY_FLAG_TERMINATE_ON_FIRST_HIT: u32 = 0x0004;
pub const RAY_FLAG_SKIP_CLOSEST_HIT: u32 = 0x0008;
pub const RAY_FLAG_CULL_BACK_FACING: u32 = 0x0010;
pub const RAY_FLAG_CULL_FRONT_FACING: u32 = 0x0020;
pub const RAY_FLAG_CULL_OPAQUE: u32 = 0x0040;
pub const RAY_FLAG_CULL_NON_OPAQUE: u32 = 0x0080;
pub const RAY_FLAG_SKIP_TRIANGLES: u32 = 0x0100;
pub const RAY_FLAG_SKIP_AABBS: u32 = 0x0200;

// VkGeometryInstanceFlagBitsKHR
pub const INST_FLAG_TRIANGLE_FACING_CULL_DISABLE: u32 = 0x01;
pub const INST_FLAG_TRIANGLE_FLIP_FACING: u32 = 0x02;
pub const INST_FLAG_FORCE_OPAQUE: u32 = 0x04;
pub const INST_FLAG_FORCE_NO_OPAQUE: u32 = 0x08;

// VkGeometryFlagBitsKHR
pub const GEOM_FLAG_OPAQUE: u32 = 0x01;
pub const GEOM_FLAG_NO_DUPLICATE_ANY_HIT: u32 = 0x02;

// Internal primitive flags stored in BlasPrim
pub const PRIM_FLAG_OPAQUE: u32 = 1 << 0;
pub const PRIM_FLAG_NO_DUPLICATE_ANY_HIT: u32 = 1 << 1;
pub const PRIM_FLAG_AABB: u32 = 1 << 2;

// SPIR-V RayQuery intersection types
pub const CANDIDATE_TRIANGLE: u32 = 0;
pub const CANDIDATE_AABB: u32 = 1;
pub const COMMITTED_NONE: u32 = 0;
pub const COMMITTED_TRIANGLE: u32 = 1;
pub const COMMITTED_GENERATED: u32 = 2;

// Property selector tags for `vrooom_ray_query_get_quad`
pub const RQ_PROP_RAY_T_MIN: u32 = 0;
pub const RQ_PROP_RAY_FLAGS: u32 = 1;
pub const RQ_PROP_WORLD_RAY_ORIGIN: u32 = 2;
pub const RQ_PROP_WORLD_RAY_DIRECTION: u32 = 3;
pub const RQ_PROP_INTERSECTION_TYPE: u32 = 4;
pub const RQ_PROP_INTERSECTION_T: u32 = 5;
pub const RQ_PROP_INSTANCE_CUSTOM_INDEX: u32 = 6;
pub const RQ_PROP_INSTANCE_ID: u32 = 7;
pub const RQ_PROP_INSTANCE_SBT_OFFSET: u32 = 8;
pub const RQ_PROP_GEOMETRY_INDEX: u32 = 9;
pub const RQ_PROP_PRIMITIVE_INDEX: u32 = 10;
pub const RQ_PROP_BARYCENTRICS: u32 = 11;
pub const RQ_PROP_FRONT_FACE: u32 = 12;
pub const RQ_PROP_CANDIDATE_AABB_OPAQUE: u32 = 13;
pub const RQ_PROP_OBJECT_RAY_ORIGIN: u32 = 14;
pub const RQ_PROP_OBJECT_RAY_DIRECTION: u32 = 15;
pub const RQ_PROP_OBJECT_TO_WORLD: u32 = 16;
pub const RQ_PROP_WORLD_TO_OBJECT: u32 = 17;
pub const RQ_PROP_TRIANGLE_VERTICES: u32 = 18;

const BVH_STACK_CAP: usize = 64;

// ============================================================================
// Flat Binary BVH Structures (Directly Embedded in VkBuffer Memory)
// ============================================================================

/// 64-byte header at offset 0 of every BLAS or TLAS backing buffer slice.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, Default)]
pub struct AsHeader {
    pub magic: u32,
    pub build_flags: u32,
    pub node_count: u32,
    pub prim_count: u32,
    pub nodes_offset: u32,
    pub prims_offset: u32,
    pub used_bytes: u64,
    pub root_min: [f32; 3],
    pub geom_count: u32,
    pub root_max: [f32; 3],
    pub version: u32,
}

const _: () = assert!(size_of::<AsHeader>() == 64);

/// Compact 32-byte BVH2 node (sibling pairs fit inside one 64-byte cache line).
#[repr(C, align(32))]
#[derive(Copy, Clone, Debug, Default)]
pub struct BvhNode {
    pub min_x: f32,
    pub min_y: f32,
    pub min_z: f32,
    /// If `count == 0`: left child node index (`right = left_or_first + 1`).
    /// If `count > 0`: first primitive index in `prims[left_or_first .. left_or_first + count]`.
    pub left_or_first: u32,
    pub max_x: f32,
    pub max_y: f32,
    pub max_z: f32,
    /// `0` for internal nodes; `> 0` for leaf primitive count.
    pub count: u32,
}

const _: () = assert!(size_of::<BvhNode>() == 32);

/// 48-byte BLAS leaf primitive (either a triangle with exact vertices or an AABB).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct BlasPrim {
    /// Triangle: `v0`. AABB: `min(x, y, z)`.
    pub v0: [f32; 3],
    pub geometry_index: u32,
    /// Triangle: `v1`. AABB: `max(x, y, z)`.
    pub v1: [f32; 3],
    pub primitive_index: u32,
    /// Triangle: `v2`. AABB: `[0.0; 3]`.
    pub v2: [f32; 3],
    pub flags: u32,
}

const _: () = assert!(size_of::<BlasPrim>() == 48);

/// 128-byte cache-line-aligned TLAS instance with precomputed inverse transform.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, Default)]
pub struct TlasInst {
    /// Row-major 3×4 object-to-world transform (`VkTransformMatrixKHR`).
    pub obj_to_world: [[f32; 4]; 3],
    /// Row-major 3×4 inverse world-to-object transform.
    pub world_to_obj: [[f32; 4]; 3],
    /// Host pointer (`VkDeviceAddress`) to the referenced BLAS `AsHeader`.
    pub blas_ptr: u64,
    /// Original instance index (`0..instanceCount`) for `OpRayQueryGetIntersectionInstanceIdKHR`.
    pub instance_id: u32,
    /// Lower 24 bits: `instanceCustomIndex`, upper 8 bits: `mask`.
    pub custom_index_and_mask: u32,
    /// Lower 24 bits: `instanceShaderBindingTableRecordOffset`, upper 8 bits: `flags`.
    pub sbt_offset_and_flags: u32,
    /// Bit 0: `1` if `det(obj_to_world[0..3][0..3]) < 0.0` (flips triangle winding).
    pub extra_flags: u32,
    pub _pad: [u32; 2],
}

const _: () = assert!(size_of::<TlasInst>() == 128);

/// Exact C layout of `VkAccelerationStructureInstanceKHR` (64 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct VkAsInstanceRaw {
    pub transform: [[f32; 4]; 3],
    pub custom_index_and_mask: u32,
    pub sbt_offset_and_flags: u32,
    pub acceleration_structure_reference: u64,
}

const _: () = assert!(size_of::<VkAsInstanceRaw>() == 64);

#[inline]
pub const fn align_up_u64(v: u64, align: u64) -> u64 {
    if align <= 1 {
        return v;
    }
    v.saturating_add(align - 1) & !(align - 1)
}

/// Compute exact conservative buffer & scratch sizes for `vkGetAccelerationStructureBuildSizesKHR`.
/// Returns `(acceleration_structure_size, build_scratch_size, update_scratch_size)`.
pub fn calc_build_sizes(is_tlas: bool, total_max_primitives: u64) -> (u64, u64, u64) {
    let p = total_max_primitives;
    let max_nodes = if p == 0 { 0 } else { p.saturating_mul(2).saturating_add(2) };
    let nodes_bytes = align_up_u64(max_nodes.saturating_mul(size_of::<BvhNode>() as u64), 64);
    let prim_stride = if is_tlas {
        size_of::<TlasInst>() as u64
    } else {
        size_of::<BlasPrim>() as u64
    };
    let prims_bytes = align_up_u64(p.saturating_mul(prim_stride), 64);
    let as_size = align_up_u64(
        (size_of::<AsHeader>() as u64)
            .saturating_add(nodes_bytes)
            .saturating_add(prims_bytes),
        256,
    );
    // Modest scratch requirement aligned to 256 bytes (keeps vkQuake & CTS scratch buffers lean).
    let scratch = align_up_u64(p.saturating_mul(16).max(256), 256);
    (as_size, scratch, scratch)
}

// ============================================================================
// Geometry Input Descriptors (Decoupled from vrooom-vk sys types)
// ============================================================================

#[derive(Clone, Debug)]
pub enum BlasGeomInput {
    Triangles {
        geometry_index: u32,
        geometry_flags: u32,
        vertex_format: u32,
        vertex_data: u64,
        vertex_stride: u64,
        max_vertex: u32,
        index_type: u32, // 0=U16, 1=U32, 1000165000=NONE_KHR, 1000265000=U8_KHR
        index_data: u64,
        transform_data: u64,
        primitive_count: u32,
        primitive_offset: u32,
        first_vertex: u32,
        transform_offset: u32,
    },
    Aabbs {
        geometry_index: u32,
        geometry_flags: u32,
        data: u64,
        stride: u64,
        primitive_count: u32,
        primitive_offset: u32,
    },
}

#[derive(Clone, Debug)]
pub struct TlasGeomInput {
    pub data: u64,
    pub array_of_pointers: bool,
    pub primitive_count: u32,
    pub primitive_offset: u32,
}

// ============================================================================
// Math & Vertex Decoding Helpers
// ============================================================================

#[inline(always)]
fn v3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline(always)]
fn v3_min(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])]
}

#[inline(always)]
fn v3_max(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])]
}

#[inline(always)]
fn xform_point(m: &[[f32; 4]; 3], p: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

#[inline(always)]
fn xform_dir(m: &[[f32; 4]; 3], d: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * d[0] + m[0][1] * d[1] + m[0][2] * d[2],
        m[1][0] * d[0] + m[1][1] * d[1] + m[1][2] * d[2],
        m[2][0] * d[0] + m[2][1] * d[1] + m[2][2] * d[2],
    ]
}

/// Invert a row-major 3×4 affine matrix. Returns `None` if singular or non-finite.
fn invert_affine_3x4(m: &[[f32; 4]; 3]) -> Option<([[f32; 4]; 3], f32)> {
    let a = m[0][0] as f64;
    let b = m[0][1] as f64;
    let c = m[0][2] as f64;
    let tx = m[0][3] as f64;
    let d = m[1][0] as f64;
    let e = m[1][1] as f64;
    let f = m[1][2] as f64;
    let ty = m[1][3] as f64;
    let g = m[2][0] as f64;
    let h = m[2][1] as f64;
    let i = m[2][2] as f64;
    let tz = m[2][3] as f64;

    let c00 = e * i - f * h;
    let c01 = -(d * i - f * g);
    let c02 = d * h - e * g;
    let c10 = -(b * i - c * h);
    let c11 = a * i - c * g;
    let c12 = -(a * h - b * g);
    let c20 = b * f - c * e;
    let c21 = -(a * f - c * d);
    let c22 = a * e - b * d;

    let det = a * c00 + b * c01 + c * c02;
    if det.abs() < 1e-30 || !det.is_finite() {
        return None;
    }
    let inv = 1.0 / det;
    let r00 = c00 * inv;
    let r01 = c10 * inv;
    let r02 = c20 * inv;
    let r10 = c01 * inv;
    let r11 = c11 * inv;
    let r12 = c21 * inv;
    let r20 = c02 * inv;
    let r21 = c12 * inv;
    let r22 = c22 * inv;

    let itx = -(r00 * tx + r01 * ty + r02 * tz);
    let ity = -(r10 * tx + r11 * ty + r12 * tz);
    let itz = -(r20 * tx + r21 * ty + r22 * tz);

    let out = [
        [r00 as f32, r01 as f32, r02 as f32, itx as f32],
        [r10 as f32, r11 as f32, r12 as f32, ity as f32],
        [r20 as f32, r21 as f32, r22 as f32, itz as f32],
    ];
    if !out.iter().all(|row| row.iter().all(|v| v.is_finite())) {
        return None;
    }
    Some((out, det as f32))
}

#[inline]
fn snorm16(v: i16) -> f32 {
    (v as f32 / 32767.0).max(-1.0)
}

#[inline]
fn unorm16(v: u16) -> f32 {
    v as f32 / 65535.0
}

#[inline]
fn snorm8(v: i8) -> f32 {
    (v as f32 / 127.0).max(-1.0)
}

#[inline]
fn unorm8(v: u8) -> f32 {
    v as f32 / 255.0
}

/// Returns `true` if `format` is supported as an acceleration structure triangle vertex format.
pub const fn is_supported_as_vertex_format(format: u32) -> bool {
    matches!(
        format,
        106 // VK_FORMAT_R32G32B32_SFLOAT
        | 103 // VK_FORMAT_R32G32_SFLOAT
        | 109 // VK_FORMAT_R32G32B32A32_SFLOAT
        | 97  // VK_FORMAT_R16G16B16A16_SFLOAT
        | 83  // VK_FORMAT_R16G16_SFLOAT
        | 92  // VK_FORMAT_R16G16B16A16_SNORM
        | 78  // VK_FORMAT_R16G16_SNORM
        | 91  // VK_FORMAT_R16G16B16A16_UNORM
        | 77  // VK_FORMAT_R16G16_UNORM
        | 16  // VK_FORMAT_R8G8_UNORM
        | 17  // VK_FORMAT_R8G8_SNORM
        | 37  // VK_FORMAT_R8G8B8A8_UNORM
        | 38  // VK_FORMAT_R8G8B8A8_SNORM
        | 64  // VK_FORMAT_A2B10G10R10_UNORM_PACK32
    )
}

#[inline]
unsafe fn read_vertex_pos(ptr: *const u8, format: u32) -> [f32; 3] {
    match format {
        106 | 109 => {
            // R32G32B32_SFLOAT / R32G32B32A32_SFLOAT
            let x = core::ptr::read_unaligned(ptr as *const f32);
            let y = core::ptr::read_unaligned(ptr.add(4) as *const f32);
            let z = core::ptr::read_unaligned(ptr.add(8) as *const f32);
            [x, y, z]
        }
        103 => {
            // R32G32_SFLOAT
            let x = core::ptr::read_unaligned(ptr as *const f32);
            let y = core::ptr::read_unaligned(ptr.add(4) as *const f32);
            [x, y, 0.0]
        }
        97 => {
            // R16G16B16A16_SFLOAT
            let x = f16_to_f32_bits(core::ptr::read_unaligned(ptr as *const u16));
            let y = f16_to_f32_bits(core::ptr::read_unaligned(ptr.add(2) as *const u16));
            let z = f16_to_f32_bits(core::ptr::read_unaligned(ptr.add(4) as *const u16));
            [x, y, z]
        }
        83 => {
            // R16G16_SFLOAT
            let x = f16_to_f32_bits(core::ptr::read_unaligned(ptr as *const u16));
            let y = f16_to_f32_bits(core::ptr::read_unaligned(ptr.add(2) as *const u16));
            [x, y, 0.0]
        }
        92 => {
            // R16G16B16A16_SNORM
            [
                snorm16(core::ptr::read_unaligned(ptr as *const i16)),
                snorm16(core::ptr::read_unaligned(ptr.add(2) as *const i16)),
                snorm16(core::ptr::read_unaligned(ptr.add(4) as *const i16)),
            ]
        }
        78 => {
            // R16G16_SNORM
            [
                snorm16(core::ptr::read_unaligned(ptr as *const i16)),
                snorm16(core::ptr::read_unaligned(ptr.add(2) as *const i16)),
                0.0,
            ]
        }
        91 => {
            // R16G16B16A16_UNORM
            [
                unorm16(core::ptr::read_unaligned(ptr as *const u16)),
                unorm16(core::ptr::read_unaligned(ptr.add(2) as *const u16)),
                unorm16(core::ptr::read_unaligned(ptr.add(4) as *const u16)),
            ]
        }
        77 => {
            // R16G16_UNORM
            [
                unorm16(core::ptr::read_unaligned(ptr as *const u16)),
                unorm16(core::ptr::read_unaligned(ptr.add(2) as *const u16)),
                0.0,
            ]
        }
        16 => [unorm8(*ptr), unorm8(*ptr.add(1)), 0.0],
        17 => [snorm8(*ptr as i8), snorm8(*ptr.add(1) as i8), 0.0],
        37 => [unorm8(*ptr), unorm8(*ptr.add(1)), unorm8(*ptr.add(2))],
        38 => [
            snorm8(*ptr as i8),
            snorm8(*ptr.add(1) as i8),
            snorm8(*ptr.add(2) as i8),
        ],
        64 => {
            // A2B10G10R10_UNORM_PACK32
            let w = core::ptr::read_unaligned(ptr as *const u32);
            [
                ((w & 0x3FF) as f32) / 1023.0,
                (((w >> 10) & 0x3FF) as f32) / 1023.0,
                (((w >> 20) & 0x3FF) as f32) / 1023.0,
            ]
        }
        _ => {
            let x = core::ptr::read_unaligned(ptr as *const f32);
            let y = core::ptr::read_unaligned(ptr.add(4) as *const f32);
            let z = core::ptr::read_unaligned(ptr.add(8) as *const f32);
            [x, y, z]
        }
    }
}

// ============================================================================
// Binned-SAH BVH2 Builder
// ============================================================================

#[derive(Copy, Clone)]
struct BuildPrimMeta {
    bmin: [f32; 3],
    bmax: [f32; 3],
    centroid: [f32; 3],
    orig_idx: u32,
}

#[derive(Copy, Clone)]
struct Aabb {
    bmin: [f32; 3],
    bmax: [f32; 3],
}

impl Aabb {
    #[inline]
    fn empty() -> Self {
        Self {
            bmin: [f32::INFINITY; 3],
            bmax: [f32::NEG_INFINITY; 3],
        }
    }

    #[inline]
    fn grow_point(&mut self, p: [f32; 3]) {
        self.bmin = v3_min(self.bmin, p);
        self.bmax = v3_max(self.bmax, p);
    }

    #[inline]
    fn grow_aabb(&mut self, bmin: [f32; 3], bmax: [f32; 3]) {
        self.bmin = v3_min(self.bmin, bmin);
        self.bmax = v3_max(self.bmax, bmax);
    }

    #[inline]
    fn half_area(&self) -> f32 {
        let e0 = (self.bmax[0] - self.bmin[0]).max(0.0);
        let e1 = (self.bmax[1] - self.bmin[1]).max(0.0);
        let e2 = (self.bmax[2] - self.bmin[2]).max(0.0);
        e0 * e1 + e1 * e2 + e2 * e0
    }
}

const SAH_BINS: usize = 8;

/// Build a BVH2 over `metas`, reordering `metas` in-place so each leaf references a contiguous
/// slice `metas[first .. first + count]`. Returns `(nodes, root_min, root_max)`.
fn build_bvh2(metas: &mut [BuildPrimMeta]) -> (Vec<BvhNode>, [f32; 3], [f32; 3]) {
    let n = metas.len();
    if n == 0 {
        return (Vec::new(), [0.0; 3], [0.0; 3]);
    }
    let mut nodes: Vec<BvhNode> = Vec::with_capacity(n * 2 + 2);
    let mut root_box = Aabb::empty();
    for m in metas.iter() {
        root_box.grow_aabb(m.bmin, m.bmax);
    }
    // Root at index 0; dummy slot at index 1 so every sibling pair `(2k, 2k+1)` shares 1 cache line.
    nodes.push(BvhNode {
        min_x: root_box.bmin[0],
        min_y: root_box.bmin[1],
        min_z: root_box.bmin[2],
        left_or_first: 0,
        max_x: root_box.bmax[0],
        max_y: root_box.bmax[1],
        max_z: root_box.bmax[2],
        count: n as u32,
    });
    nodes.push(BvhNode::default());

    // Fixed-size iterative DFS stack avoids both recursion overflow and heap allocation.
    let mut work: [(usize, usize, usize, u32); BVH_STACK_CAP * 2] =
        [(0, 0, 0, 0); BVH_STACK_CAP * 2];
    let mut sp = 1usize;
    work[0] = (0, 0, n, 0);

    while sp > 0 {
        sp -= 1;
        let (node_idx, first, count, depth) = work[sp];
        if count <= 2 || depth >= (BVH_STACK_CAP as u32 - 2) {
            continue;
        }
        let slice = &mut metas[first..first + count];
        let mut cbox = Aabb::empty();
        for m in slice.iter() {
            cbox.grow_point(m.centroid);
        }

        // Binned SAH across all 3 axes.
        let parent_area = {
            let nd = &nodes[node_idx];
            Aabb {
                bmin: [nd.min_x, nd.min_y, nd.min_z],
                bmax: [nd.max_x, nd.max_y, nd.max_z],
            }
            .half_area()
        };
        let leaf_cost = (count as f32) * parent_area;

        let mut best_axis = 0usize;
        let mut best_pos = 0.0f32;
        let mut best_cost = f32::INFINITY;

        for axis in 0..3usize {
            let cmin = cbox.bmin[axis];
            let cmax = cbox.bmax[axis];
            let extent = cmax - cmin;
            if extent <= 1e-7 || !extent.is_finite() {
                continue;
            }
            let scale = (SAH_BINS as f32) / extent;
            let mut bin_bounds = [Aabb::empty(); SAH_BINS];
            let mut bin_counts = [0u32; SAH_BINS];
            for m in slice.iter() {
                let b = (((m.centroid[axis] - cmin) * scale) as isize)
                    .clamp(0, (SAH_BINS - 1) as isize) as usize;
                bin_counts[b] += 1;
                bin_bounds[b].grow_aabb(m.bmin, m.bmax);
            }

            let mut left_area = [0.0f32; SAH_BINS - 1];
            let mut left_count = [0u32; SAH_BINS - 1];
            let mut lbox = Aabb::empty();
            let mut lsum = 0u32;
            for i in 0..(SAH_BINS - 1) {
                lsum += bin_counts[i];
                left_count[i] = lsum;
                lbox.grow_aabb(bin_bounds[i].bmin, bin_bounds[i].bmax);
                left_area[i] = lbox.half_area();
            }

            let mut rbox = Aabb::empty();
            let mut rsum = 0u32;
            for i in (0..(SAH_BINS - 1)).rev() {
                rsum += bin_counts[i + 1];
                rbox.grow_aabb(bin_bounds[i + 1].bmin, bin_bounds[i + 1].bmax);
                if left_count[i] > 0 && rsum > 0 {
                    let cost = (left_count[i] as f32) * left_area[i]
                        + (rsum as f32) * rbox.half_area();
                    if cost < best_cost {
                        best_cost = cost;
                        best_axis = axis;
                        best_pos = cmin + ((i + 1) as f32) * (extent / (SAH_BINS as f32));
                    }
                }
            }
        }

        let mid_local = if best_cost.is_finite() && (best_cost < leaf_cost || count > 8) {
            // Partition in-place around `best_pos`.
            let mut i = 0usize;
            let mut j = count;
            while i < j {
                if slice[i].centroid[best_axis] < best_pos {
                    i += 1;
                } else {
                    j -= 1;
                    slice.swap(i, j);
                }
            }
            if i == 0 || i == count {
                count / 2
            } else {
                i
            }
        } else if count > 4 {
            // Fallback median split on largest centroid extent (or plain midpoint).
            count / 2
        } else {
            continue;
        };

        let left_count = mid_local;
        let right_count = count - mid_local;
        if left_count == 0 || right_count == 0 {
            continue;
        }

        let mut lbox = Aabb::empty();
        for m in &slice[..left_count] {
            lbox.grow_aabb(m.bmin, m.bmax);
        }
        let mut rbox = Aabb::empty();
        for m in &slice[left_count..] {
            rbox.grow_aabb(m.bmin, m.bmax);
        }

        let left_idx = nodes.len();
        nodes.push(BvhNode {
            min_x: lbox.bmin[0],
            min_y: lbox.bmin[1],
            min_z: lbox.bmin[2],
            left_or_first: first as u32,
            max_x: lbox.bmax[0],
            max_y: lbox.bmax[1],
            max_z: lbox.bmax[2],
            count: left_count as u32,
        });
        nodes.push(BvhNode {
            min_x: rbox.bmin[0],
            min_y: rbox.bmin[1],
            min_z: rbox.bmin[2],
            left_or_first: (first + left_count) as u32,
            max_x: rbox.bmax[0],
            max_y: rbox.bmax[1],
            max_z: rbox.bmax[2],
            count: right_count as u32,
        });

        nodes[node_idx].left_or_first = left_idx as u32;
        nodes[node_idx].count = 0;

        if sp + 2 <= work.len() {
            work[sp] = (left_idx + 1, first + left_count, right_count, depth + 1);
            work[sp + 1] = (left_idx, first, left_count, depth + 1);
            sp += 2;
        }
    }

    (nodes, root_box.bmin, root_box.bmax)
}

// ============================================================================
// BLAS & TLAS Construction (Flat Binary Write into VkBuffer)
// ============================================================================

/// Build a BLAS from `geoms` and write its flat self-contained BVH directly into `dst_ptr[..dst_size]`.
///
/// # Safety
/// `dst_ptr` must be valid for writes of `dst_size` bytes, and all geometry input pointers
/// (`vertex_data`, `index_data`, `transform_data`, AABB `data`) must be valid readable host memory.
pub unsafe fn build_blas(
    dst_ptr: *mut u8,
    dst_size: u64,
    build_flags: u32,
    geoms: &[BlasGeomInput],
) {
    build_blas_ext(dst_ptr, dst_size, build_flags, geoms, true);
}

/// Build a BLAS from `geoms` and write its flat self-contained BVH directly into `dst_ptr[..dst_size]`.
/// When `is_host == false` (device `vkCmdBuildAccelerationStructuresKHR`), all input buffer
/// addresses are validated against registered device memory ranges under `--features hardened`.
pub unsafe fn build_blas_ext(
    dst_ptr: *mut u8,
    dst_size: u64,
    build_flags: u32,
    geoms: &[BlasGeomInput],
    is_host: bool,
) {
    if dst_ptr.is_null() || (dst_size as usize) < size_of::<AsHeader>() {
        return;
    }
    let check_addr = |addr: u64, sz: u64| -> bool {
        is_host || crate::runtime::validate_device_addr_range(addr, sz)
    };

    let mut raw_prims: Vec<BlasPrim> = Vec::new();
    let mut metas: Vec<BuildPrimMeta> = Vec::new();

    for geom in geoms {
        match *geom {
            BlasGeomInput::Triangles {
                geometry_index,
                geometry_flags,
                vertex_format,
                vertex_data,
                vertex_stride,
                max_vertex,
                index_type,
                index_data,
                transform_data,
                primitive_count,
                primitive_offset,
                first_vertex,
                transform_offset,
            } => {
                if primitive_count == 0 || vertex_data == 0 {
                    continue;
                }
                let stride = vertex_stride as usize;
                let vert_elem_bytes: u64 = 16; // conservative upper bound for read_vertex_pos
                let xform: Option<[[f32; 4]; 3]> = if transform_data != 0 {
                    let Some(t_addr) = transform_data.checked_add(transform_offset as u64) else {
                        continue;
                    };
                    if !check_addr(t_addr, 48) {
                        continue;
                    }
                    let tp = t_addr as *const [[f32; 4]; 3];
                    Some(core::ptr::read_unaligned(tp))
                } else {
                    None
                };
                let mut pflags = 0u32;
                if (geometry_flags & GEOM_FLAG_OPAQUE) != 0 {
                    pflags |= PRIM_FLAG_OPAQUE;
                }
                if (geometry_flags & GEOM_FLAG_NO_DUPLICATE_ANY_HIT) != 0 {
                    pflags |= PRIM_FLAG_NO_DUPLICATE_ANY_HIT;
                }

                // VkIndexType: UINT16 = 0, UINT32 = 1, NONE_KHR = 1000165000, UINT8 = 1000265000
                let has_indices = index_data != 0 && index_type != 1000165000;
                let idx_elem_bytes: u64 = match index_type {
                    0 => 2,
                    1000265000 => 1,
                    _ => 4,
                };
                if has_indices {
                    let Some(idx_bytes) = (primitive_count as u64)
                        .checked_mul(3)
                        .and_then(|n| n.checked_mul(idx_elem_bytes))
                    else {
                        continue;
                    };
                    let Some(i_addr) = index_data.checked_add(primitive_offset as u64) else {
                        continue;
                    };
                    if !check_addr(i_addr, idx_bytes) {
                        continue;
                    }
                }
                let vbase_addr = if !has_indices {
                    let Some(va) = vertex_data.checked_add(primitive_offset as u64) else {
                        continue;
                    };
                    va
                } else {
                    vertex_data
                };
                let ibase = if has_indices {
                    (index_data as *const u8).add(primitive_offset as usize)
                } else {
                    core::ptr::null()
                };
                let vbase_unindexed = vbase_addr as *const u8;
                // Validate full declared vertex span `[0 ..= max_vertex]` when building on device.
                let v_span_bytes = (max_vertex as u64)
                    .saturating_mul(stride as u64)
                    .saturating_add(vert_elem_bytes);
                let bulk_verts_ok = !is_host && check_addr(vbase_addr, v_span_bytes);

                const MAX_AS_PRIMS: u32 = 1 << 24;
                let prim_count = primitive_count.min(MAX_AS_PRIMS);
                let cap_prims = prim_count as usize;
                if raw_prims.try_reserve(cap_prims).is_err()
                    || metas.try_reserve(cap_prims).is_err()
                {
                    continue;
                }

                for prim_idx in 0..prim_count {
                    let (i0, i1, i2) = if has_indices {
                        let base_i = (prim_idx as usize) * 3;
                        let (r0, r1, r2) = match index_type {
                            0 => {
                                // VK_INDEX_TYPE_UINT16
                                let p = ibase.add(base_i * 2) as *const u16;
                                (
                                    core::ptr::read_unaligned(p) as u32,
                                    core::ptr::read_unaligned(p.add(1)) as u32,
                                    core::ptr::read_unaligned(p.add(2)) as u32,
                                )
                            }
                            1 => {
                                // VK_INDEX_TYPE_UINT32
                                let p = ibase.add(base_i * 4) as *const u32;
                                (
                                    core::ptr::read_unaligned(p),
                                    core::ptr::read_unaligned(p.add(1)),
                                    core::ptr::read_unaligned(p.add(2)),
                                )
                            }
                            1000265000 => {
                                // VK_INDEX_TYPE_UINT8
                                let p = ibase.add(base_i);
                                ((*p) as u32, (*p.add(1)) as u32, (*p.add(2)) as u32)
                            }
                            _ => {
                                let p = ibase.add(base_i * 4) as *const u32;
                                (
                                    core::ptr::read_unaligned(p),
                                    core::ptr::read_unaligned(p.add(1)),
                                    core::ptr::read_unaligned(p.add(2)),
                                )
                            }
                        };
                        let (Some(a0), Some(a1), Some(a2)) = (
                            r0.checked_add(first_vertex),
                            r1.checked_add(first_vertex),
                            r2.checked_add(first_vertex),
                        ) else {
                            continue;
                        };
                        (a0, a1, a2)
                    } else {
                        let Some(b) = prim_idx
                            .checked_mul(3)
                            .and_then(|v| v.checked_add(first_vertex))
                        else {
                            continue;
                        };
                        let (Some(b1), Some(b2)) = (b.checked_add(1), b.checked_add(2)) else {
                            continue;
                        };
                        (b, b1, b2)
                    };

                    if i0 > max_vertex || i1 > max_vertex || i2 > max_vertex {
                        continue;
                    }
                    let (Some(o0), Some(o1), Some(o2)) = (
                        (i0 as u64).checked_mul(stride as u64),
                        (i1 as u64).checked_mul(stride as u64),
                        (i2 as u64).checked_mul(stride as u64),
                    ) else {
                        continue;
                    };
                    if !is_host && !bulk_verts_ok {
                        let (Some(a0), Some(a1), Some(a2)) = (
                            vbase_addr.checked_add(o0),
                            vbase_addr.checked_add(o1),
                            vbase_addr.checked_add(o2),
                        ) else {
                            continue;
                        };
                        if !check_addr(a0, vert_elem_bytes)
                            || !check_addr(a1, vert_elem_bytes)
                            || !check_addr(a2, vert_elem_bytes)
                        {
                            continue;
                        }
                    }

                    let mut p0 = read_vertex_pos(vbase_unindexed.add(o0 as usize), vertex_format);
                    let mut p1 = read_vertex_pos(vbase_unindexed.add(o1 as usize), vertex_format);
                    let mut p2 = read_vertex_pos(vbase_unindexed.add(o2 as usize), vertex_format);

                    // Vulkan spec §38.2.1: NaN in any vertex position marks the triangle inactive.
                    if p0[0].is_nan()
                        || p0[1].is_nan()
                        || p0[2].is_nan()
                        || p1[0].is_nan()
                        || p1[1].is_nan()
                        || p1[2].is_nan()
                        || p2[0].is_nan()
                        || p2[1].is_nan()
                        || p2[2].is_nan()
                    {
                        continue;
                    }

                    if let Some(ref m) = xform {
                        p0 = xform_point(m, p0);
                        p1 = xform_point(m, p1);
                        p2 = xform_point(m, p2);
                        if !p0.iter().all(|v| v.is_finite())
                            || !p1.iter().all(|v| v.is_finite())
                            || !p2.iter().all(|v| v.is_finite())
                        {
                            continue;
                        }
                    }

                    let bmin = v3_min(v3_min(p0, p1), p2);
                    let bmax = v3_max(v3_max(p0, p1), p2);
                    let centroid = [
                        (bmin[0] + bmax[0]) * 0.5,
                        (bmin[1] + bmax[1]) * 0.5,
                        (bmin[2] + bmax[2]) * 0.5,
                    ];

                    let orig_idx = raw_prims.len() as u32;
                    raw_prims.push(BlasPrim {
                        v0: p0,
                        geometry_index,
                        v1: p1,
                        primitive_index: prim_idx,
                        v2: p2,
                        flags: pflags,
                    });
                    metas.push(BuildPrimMeta {
                        bmin,
                        bmax,
                        centroid,
                        orig_idx,
                    });
                }
            }
            BlasGeomInput::Aabbs {
                geometry_index,
                geometry_flags,
                data,
                stride,
                primitive_count,
                primitive_offset,
            } => {
                if primitive_count == 0 || data == 0 {
                    continue;
                }
                let Some(aabb_base_addr) = data.checked_add(primitive_offset as u64) else {
                    continue;
                };
                let step = (stride as usize).max(24);
                let Some(aabb_span) = (primitive_count as u64)
                    .checked_sub(1)
                    .and_then(|n| n.checked_mul(step as u64))
                    .and_then(|b| b.checked_add(24))
                else {
                    continue;
                };
                if !check_addr(aabb_base_addr, aabb_span) {
                    continue;
                }
                let base = aabb_base_addr as *const u8;
                let mut pflags = PRIM_FLAG_AABB;
                if (geometry_flags & GEOM_FLAG_OPAQUE) != 0 {
                    pflags |= PRIM_FLAG_OPAQUE;
                }
                if (geometry_flags & GEOM_FLAG_NO_DUPLICATE_ANY_HIT) != 0 {
                    pflags |= PRIM_FLAG_NO_DUPLICATE_ANY_HIT;
                }

                const MAX_AS_PRIMS: u32 = 1 << 24;
                let prim_count = primitive_count.min(MAX_AS_PRIMS);
                let cap_prims = prim_count as usize;
                if raw_prims.try_reserve(cap_prims).is_err()
                    || metas.try_reserve(cap_prims).is_err()
                {
                    continue;
                }

                for prim_idx in 0..prim_count {
                    let p = base.add((prim_idx as usize) * step) as *const f32;
                    let bmin = [
                        core::ptr::read_unaligned(p),
                        core::ptr::read_unaligned(p.add(1)),
                        core::ptr::read_unaligned(p.add(2)),
                    ];
                    let bmax = [
                        core::ptr::read_unaligned(p.add(3)),
                        core::ptr::read_unaligned(p.add(4)),
                        core::ptr::read_unaligned(p.add(5)),
                    ];
                    // Vulkan spec §38.2.2: NaN or inverted bounds mark the AABB inactive.
                    if !bmin[0].is_finite()
                        || !bmin[1].is_finite()
                        || !bmin[2].is_finite()
                        || !bmax[0].is_finite()
                        || !bmax[1].is_finite()
                        || !bmax[2].is_finite()
                        || bmin[0] > bmax[0]
                        || bmin[1] > bmax[1]
                        || bmin[2] > bmax[2]
                    {
                        continue;
                    }
                    let centroid = [
                        (bmin[0] + bmax[0]) * 0.5,
                        (bmin[1] + bmax[1]) * 0.5,
                        (bmin[2] + bmax[2]) * 0.5,
                    ];
                    let orig_idx = raw_prims.len() as u32;
                    raw_prims.push(BlasPrim {
                        v0: bmin,
                        geometry_index,
                        v1: bmax,
                        primitive_index: prim_idx,
                        v2: [0.0; 3],
                        flags: pflags,
                    });
                    metas.push(BuildPrimMeta {
                        bmin,
                        bmax,
                        centroid,
                        orig_idx,
                    });
                }
            }
        }
    }

    let (nodes, root_min, root_max) = build_bvh2(&mut metas);
    let node_count = nodes.len() as u32;
    let prim_count = metas.len() as u32;

    let nodes_offset = size_of::<AsHeader>() as u64;
    let nodes_bytes = align_up_u64((nodes.len() * size_of::<BvhNode>()) as u64, 64);
    let prims_offset = nodes_offset + nodes_bytes;
    let prims_bytes = align_up_u64((metas.len() * size_of::<BlasPrim>()) as u64, 64);
    let used_bytes = align_up_u64(prims_offset + prims_bytes, 64);

    if used_bytes > dst_size {
        // Fallback: write empty valid header so we never overrun app buffer.
        let hdr = AsHeader {
            magic: AS_MAGIC_BLAS,
            build_flags,
            node_count: 0,
            prim_count: 0,
            nodes_offset: nodes_offset as u32,
            prims_offset: nodes_offset as u32,
            used_bytes: size_of::<AsHeader>() as u64,
            root_min: [0.0; 3],
            geom_count: geoms.len() as u32,
            root_max: [0.0; 3],
            version: AS_FORMAT_VERSION,
        };
        core::ptr::write_unaligned(dst_ptr as *mut AsHeader, hdr);
        return;
    }

    let hdr = AsHeader {
        magic: AS_MAGIC_BLAS,
        build_flags,
        node_count,
        prim_count,
        nodes_offset: nodes_offset as u32,
        prims_offset: prims_offset as u32,
        used_bytes,
        root_min,
        geom_count: geoms.len() as u32,
        root_max,
        version: AS_FORMAT_VERSION,
    };
    core::ptr::write_unaligned(dst_ptr as *mut AsHeader, hdr);

    if !nodes.is_empty() {
        core::ptr::copy_nonoverlapping(
            nodes.as_ptr() as *const u8,
            dst_ptr.add(nodes_offset as usize),
            nodes.len() * size_of::<BvhNode>(),
        );
    }
    let dst_prims = dst_ptr.add(prims_offset as usize) as *mut BlasPrim;
    for (i, m) in metas.iter().enumerate() {
        core::ptr::write_unaligned(dst_prims.add(i), raw_prims[m.orig_idx as usize]);
    }
}

/// Build a TLAS from `inst_geoms` and write its flat self-contained BVH directly into `dst_ptr[..dst_size]`.
///
/// # Safety
/// `dst_ptr` must be valid for writes of `dst_size` bytes, and all instance data and referenced
/// BLAS addresses must be valid readable host memory.
pub unsafe fn build_tlas(
    dst_ptr: *mut u8,
    dst_size: u64,
    build_flags: u32,
    inst_geoms: &[TlasGeomInput],
) {
    build_tlas_ext(dst_ptr, dst_size, build_flags, inst_geoms, true);
}

/// Build a TLAS from `inst_geoms` and write its flat self-contained BVH directly into `dst_ptr[..dst_size]`.
/// When `is_host == false` (device build), instance buffer addresses and referenced BLAS pointers
/// are validated against registered ranges under `--features hardened`.
pub unsafe fn build_tlas_ext(
    dst_ptr: *mut u8,
    dst_size: u64,
    build_flags: u32,
    inst_geoms: &[TlasGeomInput],
    is_host: bool,
) {
    if dst_ptr.is_null() || (dst_size as usize) < size_of::<AsHeader>() {
        return;
    }
    let check_addr = |addr: u64, sz: u64| -> bool {
        is_host || crate::runtime::validate_device_addr_range(addr, sz)
    };

    let mut raw_insts: Vec<TlasInst> = Vec::new();
    let mut metas: Vec<BuildPrimMeta> = Vec::new();
    let mut global_inst_id = 0u32;

    for geom in inst_geoms {
        if geom.primitive_count == 0 || geom.data == 0 {
            continue;
        }
        let Some(base_addr) = geom.data.checked_add(geom.primitive_offset as u64) else {
            continue;
        };
        let entry_sz = if geom.array_of_pointers {
            8u64
        } else {
            size_of::<VkAsInstanceRaw>() as u64
        };
        let Some(span) = (geom.primitive_count as u64).checked_mul(entry_sz) else {
            continue;
        };
        if !check_addr(base_addr, span) {
            continue;
        }
        let base = base_addr as *const u8;
        const MAX_AS_PRIMS: u32 = 1 << 24;
        let prim_count = geom.primitive_count.min(MAX_AS_PRIMS);
        let cap = prim_count as usize;
        if raw_insts.try_reserve(cap).is_err() || metas.try_reserve(cap).is_err() {
            continue;
        }

        for idx in 0..prim_count {
            let inst_id = global_inst_id;
            global_inst_id += 1;

            let raw = if geom.array_of_pointers {
                let ptr_loc = base.add((idx as usize) * 8) as *const u64;
                let inst_addr = core::ptr::read_unaligned(ptr_loc);
                if inst_addr == 0 || !check_addr(inst_addr, size_of::<VkAsInstanceRaw>() as u64) {
                    continue;
                }
                core::ptr::read_unaligned(inst_addr as *const VkAsInstanceRaw)
            } else {
                let p = base.add((idx as usize) * size_of::<VkAsInstanceRaw>())
                    as *const VkAsInstanceRaw;
                core::ptr::read_unaligned(p)
            };

            // Inactive instance: NULL BLAS reference or mask == 0 or empty BLAS.
            let blas_ptr = raw.acceleration_structure_reference;
            if blas_ptr == 0 || (raw.custom_index_and_mask >> 24) == 0 {
                continue;
            }
            if !is_host {
                let Some(blas_sz) = crate::runtime::validate_as_ptr(blas_ptr) else {
                    continue;
                };
                if (blas_sz as usize) < size_of::<AsHeader>() {
                    continue;
                }
            }
            let blas_hdr = core::ptr::read_unaligned(blas_ptr as *const AsHeader);
            if blas_hdr.magic != AS_MAGIC_BLAS || blas_hdr.prim_count == 0 || blas_hdr.node_count == 0
            {
                continue;
            }

            let Some((world_to_obj, det)) = invert_affine_3x4(&raw.transform) else {
                continue;
            };
            // Transform the 8 corners of the BLAS root AABB into world space.
            let b0 = blas_hdr.root_min;
            let b1 = blas_hdr.root_max;
            let mut wbox = Aabb::empty();
            let mut corners_ok = true;
            for corner in 0..8u32 {
                let cx = if (corner & 1) == 0 { b0[0] } else { b1[0] };
                let cy = if (corner & 2) == 0 { b0[1] } else { b1[1] };
                let cz = if (corner & 4) == 0 { b0[2] } else { b1[2] };
                let p = xform_point(&raw.transform, [cx, cy, cz]);
                if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                    corners_ok = false;
                    break;
                }
                wbox.grow_point(p);
            }
            if !corners_ok {
                continue;
            }
            let centroid = [
                (wbox.bmin[0] + wbox.bmax[0]) * 0.5,
                (wbox.bmin[1] + wbox.bmax[1]) * 0.5,
                (wbox.bmin[2] + wbox.bmax[2]) * 0.5,
            ];

            let orig_idx = raw_insts.len() as u32;
            raw_insts.push(TlasInst {
                obj_to_world: raw.transform,
                world_to_obj,
                blas_ptr,
                instance_id: inst_id,
                custom_index_and_mask: raw.custom_index_and_mask,
                sbt_offset_and_flags: raw.sbt_offset_and_flags,
                extra_flags: u32::from(det < 0.0),
                _pad: [0; 2],
            });
            metas.push(BuildPrimMeta {
                bmin: wbox.bmin,
                bmax: wbox.bmax,
                centroid,
                orig_idx,
            });
        }
    }

    let (nodes, root_min, root_max) = build_bvh2(&mut metas);
    let node_count = nodes.len() as u32;
    let prim_count = metas.len() as u32;

    let nodes_offset = size_of::<AsHeader>() as u64;
    let nodes_bytes = align_up_u64((nodes.len() * size_of::<BvhNode>()) as u64, 64);
    let prims_offset = nodes_offset + nodes_bytes;
    let prims_bytes = align_up_u64((metas.len() * size_of::<TlasInst>()) as u64, 64);
    let used_bytes = align_up_u64(prims_offset + prims_bytes, 64);

    if used_bytes > dst_size {
        let hdr = AsHeader {
            magic: AS_MAGIC_TLAS,
            build_flags,
            node_count: 0,
            prim_count: 0,
            nodes_offset: nodes_offset as u32,
            prims_offset: nodes_offset as u32,
            used_bytes: size_of::<AsHeader>() as u64,
            root_min: [0.0; 3],
            geom_count: inst_geoms.len() as u32,
            root_max: [0.0; 3],
            version: AS_FORMAT_VERSION,
        };
        core::ptr::write_unaligned(dst_ptr as *mut AsHeader, hdr);
        return;
    }

    let hdr = AsHeader {
        magic: AS_MAGIC_TLAS,
        build_flags,
        node_count,
        prim_count,
        nodes_offset: nodes_offset as u32,
        prims_offset: prims_offset as u32,
        used_bytes,
        root_min,
        geom_count: inst_geoms.len() as u32,
        root_max,
        version: AS_FORMAT_VERSION,
    };
    core::ptr::write_unaligned(dst_ptr as *mut AsHeader, hdr);

    if !nodes.is_empty() {
        core::ptr::copy_nonoverlapping(
            nodes.as_ptr() as *const u8,
            dst_ptr.add(nodes_offset as usize),
            nodes.len() * size_of::<BvhNode>(),
        );
    }
    let dst_insts = dst_ptr.add(prims_offset as usize) as *mut TlasInst;
    for (i, m) in metas.iter().enumerate() {
        core::ptr::write_unaligned(dst_insts.add(i), raw_insts[m.orig_idx as usize]);
    }
}

// ============================================================================
// Copy, Compaction, Serialization & Query Helpers
// ============================================================================

/// Read compacted byte size of a built AS, bounded to `max_bytes` of valid AS storage.
/// Returns `0` if `as_ptr` is null, unregistered (under `--features hardened`), or smaller
/// than `size_of::<AsHeader>()`.
pub unsafe fn query_compacted_size_bounded(as_ptr: *const u8, max_bytes: u64) -> u64 {
    let hdr_sz = size_of::<AsHeader>() as u64;
    if as_ptr.is_null() || max_bytes < hdr_sz {
        return 0;
    }
    #[cfg(feature = "hardened")]
    let max_bytes = {
        let Some(reg_sz) = crate::runtime::validate_as_ptr(as_ptr as u64) else {
            return 0;
        };
        let eff = max_bytes.min(reg_sz);
        if eff < hdr_sz {
            return 0;
        }
        eff
    };
    let hdr = core::ptr::read_unaligned(as_ptr as *const AsHeader);
    if hdr.magic == AS_MAGIC_BLAS || hdr.magic == AS_MAGIC_TLAS {
        hdr.used_bytes.max(hdr_sz).min(max_bytes)
    } else {
        hdr_sz.min(max_bytes)
    }
}

/// Read compacted byte size of a built AS.
pub unsafe fn query_compacted_size(as_ptr: *const u8) -> u64 {
    query_compacted_size_bounded(as_ptr, u64::MAX)
}

/// Collect all active (non-zero) BLAS pointers referenced by a TLAS in instance order
/// (preserving duplicates so serialized header handleCount matches per-instance BLAS addresses).
unsafe fn collect_tlas_blas_handles(as_ptr: *const u8, max_bytes: u64, hdr: &AsHeader) -> Vec<u64> {
    let mut handles: Vec<u64> = Vec::new();
    if hdr.magic != AS_MAGIC_TLAS || hdr.prim_count == 0 || hdr.prim_count > (1 << 24) {
        return handles;
    }
    let inst_end = (hdr.prims_offset as u64)
        .saturating_add((hdr.prim_count as u64).saturating_mul(size_of::<TlasInst>() as u64));
    if inst_end > max_bytes {
        return handles;
    }
    let count = hdr.prim_count as usize;
    if handles.try_reserve(count.min(4096)).is_err() {
        return handles;
    }
    let insts = as_ptr.add(hdr.prims_offset as usize) as *const TlasInst;
    for i in 0..count {
        let inst = core::ptr::read_unaligned(insts.add(i));
        if inst.blas_ptr != 0 {
            if handles.len() == handles.capacity() && handles.try_reserve(1024).is_err() {
                break;
            }
            handles.push(inst.blas_ptr);
        }
    }
    handles
}

/// Read serialized byte size of a built AS (including 56-byte Vulkan header + TLAS handle list),
/// bounded to `src_size` bytes of valid AS storage.
pub unsafe fn query_serialization_size_bounded(as_ptr: *const u8, src_size: u64) -> u64 {
    let hdr_sz = size_of::<AsHeader>() as u64;
    if as_ptr.is_null() || src_size < hdr_sz {
        return AS_SERIALIZED_HEADER_BYTES as u64;
    }
    #[cfg(feature = "hardened")]
    let src_size = {
        let Some(reg_sz) = crate::runtime::validate_as_ptr(as_ptr as u64) else {
            return AS_SERIALIZED_HEADER_BYTES as u64;
        };
        let eff = src_size.min(reg_sz);
        if eff < hdr_sz {
            return AS_SERIALIZED_HEADER_BYTES as u64;
        }
        eff
    };
    let hdr = core::ptr::read_unaligned(as_ptr as *const AsHeader);
    if hdr.version != AS_FORMAT_VERSION
        || (hdr.magic != AS_MAGIC_BLAS && hdr.magic != AS_MAGIC_TLAS)
    {
        return AS_SERIALIZED_HEADER_BYTES as u64;
    }
    let body = hdr.used_bytes.max(hdr_sz).min(src_size);
    let blas_handles = collect_tlas_blas_handles(as_ptr, src_size, &hdr).len() as u64;
    (AS_SERIALIZED_HEADER_BYTES as u64)
        .saturating_add(blas_handles.saturating_mul(8))
        .saturating_add(body)
}

pub unsafe fn query_serialization_size(as_ptr: *const u8) -> u64 {
    query_serialization_size_bounded(as_ptr, u64::MAX)
}

/// Number of bottom-level AS pointers referenced by a TLAS (`0` for a BLAS).
pub unsafe fn query_serialization_blas_pointers_bounded(as_ptr: *const u8, src_size: u64) -> u64 {
    let hdr_sz = size_of::<AsHeader>() as u64;
    if as_ptr.is_null() || src_size < hdr_sz {
        return 0;
    }
    #[cfg(feature = "hardened")]
    let src_size = {
        let Some(reg_sz) = crate::runtime::validate_as_ptr(as_ptr as u64) else {
            return 0;
        };
        let eff = src_size.min(reg_sz);
        if eff < hdr_sz {
            return 0;
        }
        eff
    };
    let hdr = core::ptr::read_unaligned(as_ptr as *const AsHeader);
    if hdr.version != AS_FORMAT_VERSION {
        return 0;
    }
    collect_tlas_blas_handles(as_ptr, src_size, &hdr).len() as u64
}

pub unsafe fn query_serialization_blas_pointers(as_ptr: *const u8) -> u64 {
    query_serialization_blas_pointers_bounded(as_ptr, u64::MAX)
}

/// Copy (`CLONE` or `COMPACT`) an acceleration structure with explicit source & dest bounds.
pub unsafe fn copy_as_bounded(src_ptr: *const u8, src_size: u64, dst_ptr: *mut u8, dst_size: u64) {
    let hdr_sz = size_of::<AsHeader>() as u64;
    if src_ptr.is_null()
        || dst_ptr.is_null()
        || src_ptr == dst_ptr
        || src_size < hdr_sz
        || dst_size < hdr_sz
    {
        return;
    }
    #[cfg(feature = "hardened")]
    let dst_size = {
        let Some(reg_sz) = crate::runtime::validate_as_ptr(dst_ptr as u64) else {
            return;
        };
        let eff = dst_size.min(reg_sz);
        if eff < hdr_sz {
            return;
        }
        eff
    };
    let bytes = query_compacted_size_bounded(src_ptr, src_size).min(dst_size) as usize;
    if bytes > 0 {
        core::ptr::copy(src_ptr, dst_ptr, bytes);
    }
}

pub unsafe fn copy_as(src_ptr: *const u8, dst_ptr: *mut u8, dst_size: u64) {
    copy_as_bounded(src_ptr, dst_size, dst_ptr, dst_size);
}

/// Serialize an acceleration structure to raw memory (per Vulkan `VK_KHR_acceleration_structure` §38.7.2),
/// clamping reads to `src_size` and writes to `dst_max_bytes`.
pub unsafe fn serialize_as_bounded(
    src_ptr: *const u8,
    src_size: u64,
    dst_ptr: *mut u8,
    dst_max_bytes: u64,
) {
    let hdr_sz = size_of::<AsHeader>() as u64;
    if src_ptr.is_null()
        || dst_ptr.is_null()
        || src_size < hdr_sz
        || dst_max_bytes < AS_SERIALIZED_HEADER_BYTES as u64
    {
        return;
    }
    #[cfg(feature = "hardened")]
    let src_size = {
        let Some(reg_sz) = crate::runtime::validate_as_ptr(src_ptr as u64) else {
            return;
        };
        let eff = src_size.min(reg_sz);
        if eff < hdr_sz {
            return;
        }
        eff
    };
    let hdr = core::ptr::read_unaligned(src_ptr as *const AsHeader);
    let body_size = hdr.used_bytes.max(hdr_sz).min(src_size);
    let blas_handles = collect_tlas_blas_handles(src_ptr, src_size, &hdr);
    let blas_count = blas_handles.len() as u64;
    let Some(total_size) = (AS_SERIALIZED_HEADER_BYTES as u64)
        .checked_add(blas_count.saturating_mul(8))
        .and_then(|v| v.checked_add(body_size))
    else {
        return;
    };
    if total_size > dst_max_bytes {
        return;
    }
    // Reject overlapping source and destination spans before writing the serialized header
    // (per Vulkan `VK_KHR_acceleration_structure` §38.7.2, source and destination memory must
    // not overlap; prevents header clobbering and `copy_nonoverlapping` UB).
    let src_addr = src_ptr as usize;
    let dst_addr = dst_ptr as usize;
    if src_addr < dst_addr.saturating_add(total_size as usize)
        && dst_addr < src_addr.saturating_add(body_size as usize)
    {
        return;
    }

    core::ptr::copy_nonoverlapping(VROOOM_AS_DRIVER_UUID.as_ptr(), dst_ptr, 16);
    core::ptr::copy_nonoverlapping(VROOOM_AS_COMPAT_UUID.as_ptr(), dst_ptr.add(16), 16);
    core::ptr::write_unaligned(dst_ptr.add(32) as *mut u64, total_size);
    core::ptr::write_unaligned(dst_ptr.add(40) as *mut u64, body_size);
    core::ptr::write_unaligned(dst_ptr.add(48) as *mut u64, blas_count);

    let mut cur = dst_ptr.add(AS_SERIALIZED_HEADER_BYTES);
    for &h in &blas_handles {
        core::ptr::write_unaligned(cur as *mut u64, h);
        cur = cur.add(8);
    }
    core::ptr::copy_nonoverlapping(src_ptr, cur, body_size as usize);
    if hdr.magic == AS_MAGIC_TLAS && hdr.prim_count > 0 {
        let inst_end = (hdr.prims_offset as u64)
            .saturating_add((hdr.prim_count as u64).saturating_mul(size_of::<TlasInst>() as u64));
        if inst_end <= body_size {
            let dst_insts = cur.add(hdr.prims_offset as usize) as *mut TlasInst;
            let mut slot = 0u64;
            for i in 0..hdr.prim_count as usize {
                let mut inst = core::ptr::read_unaligned(dst_insts.add(i));
                inst.blas_ptr = if inst.blas_ptr == 0 {
                    u64::MAX
                } else {
                    let idx = slot;
                    slot += 1;
                    idx
                };
                core::ptr::write_unaligned(dst_insts.add(i), inst);
            }
        }
    }
}

pub unsafe fn serialize_as(src_ptr: *const u8, dst_ptr: *mut u8) {
    serialize_as_bounded(src_ptr, u64::MAX, dst_ptr, u64::MAX);
}

/// Deserialize an acceleration structure from raw memory back into `dst_ptr[..dst_size]`,
/// remapping TLAS instance BLAS pointers from the (possibly updated) header handle table.
/// When `is_host == false` (device copy), validates the full serialized span `[src_ptr .. +total]`
/// against registered device memory before dereferencing the handle table or AS body.
pub unsafe fn deserialize_as_ext(
    src_ptr: *const u8,
    dst_ptr: *mut u8,
    dst_size: u64,
    is_host: bool,
) {
    if src_ptr.is_null() || dst_ptr.is_null() || (dst_size as usize) < size_of::<AsHeader>() {
        return;
    }
    if !is_host
        && !crate::runtime::validate_device_addr_range(
            src_ptr as u64,
            AS_SERIALIZED_HEADER_BYTES as u64,
        )
    {
        return;
    }
    if !is_version_compatible(src_ptr) {
        return;
    }
    let total_size = core::ptr::read_unaligned(src_ptr.add(32) as *const u64);
    let body_size = core::ptr::read_unaligned(src_ptr.add(40) as *const u64);
    let blas_count = core::ptr::read_unaligned(src_ptr.add(48) as *const u64);
    if body_size < size_of::<AsHeader>() as u64 || blas_count > (1u64 << 24) {
        return;
    }
    let Some(table_bytes) = blas_count.checked_mul(8) else {
        return;
    };
    let Some(body_off_u64) = (AS_SERIALIZED_HEADER_BYTES as u64).checked_add(table_bytes) else {
        return;
    };
    let Some(req_total) = body_off_u64.checked_add(body_size) else {
        return;
    };
    if req_total > total_size {
        return;
    }
    let copy_len = body_size.min(dst_size);
    let Some(read_end) = body_off_u64.checked_add(copy_len) else {
        return;
    };
    if !is_host && !crate::runtime::validate_device_addr_range(src_ptr as u64, read_end) {
        return;
    }
    let body_src = src_ptr.add(body_off_u64 as usize);
    let hdr = core::ptr::read_unaligned(body_src as *const AsHeader);
    if hdr.magic != AS_MAGIC_BLAS && hdr.magic != AS_MAGIC_TLAS {
        return;
    }
    let copy_len = copy_len as usize;
    if hdr.magic == AS_MAGIC_BLAS && hdr.prim_count > 0 {
        let prims_off = hdr.prims_offset as usize;
        let prim_end = prims_off
            .saturating_add((hdr.prim_count as usize).saturating_mul(size_of::<BlasPrim>()));
        if prims_off < size_of::<AsHeader>() || prim_end > copy_len {
            return;
        }
    }
    let blas_handles: Vec<u64> = if hdr.magic == AS_MAGIC_TLAS && hdr.prim_count > 0 {
        let prims_off = hdr.prims_offset as usize;
        let inst_end = prims_off
            .saturating_add((hdr.prim_count as usize).saturating_mul(size_of::<TlasInst>()));
        if prims_off < size_of::<AsHeader>() || inst_end > copy_len {
            // Reject truncated or header-overlapping TLAS before copying so unsanitized
            // `TlasInst.blas_ptr` bytes can never be left behind or corrupt `AsHeader`.
            return;
        }
        // Snapshot the serialized BLAS handle table BEFORE `core::ptr::copy` so overlapping
        // `src_ptr` / `dst_ptr` buffers cannot overwrite the handle table before remapping.
        let mut handles = Vec::new();
        let cnt = blas_count as usize;
        if cnt > 0 {
            if handles.try_reserve_exact(cnt).is_err() {
                return;
            }
            let handles_ptr = src_ptr.add(AS_SERIALIZED_HEADER_BYTES) as *const u64;
            for i in 0..cnt {
                handles.push(core::ptr::read_unaligned(handles_ptr.add(i)));
            }
        }
        handles
    } else {
        Vec::new()
    };
    core::ptr::copy(body_src, dst_ptr, copy_len);
    if hdr.magic == AS_MAGIC_TLAS && hdr.prim_count > 0 {
        let dst_insts = dst_ptr.add(hdr.prims_offset as usize) as *mut TlasInst;
        for i in 0..hdr.prim_count as usize {
            let mut inst = core::ptr::read_unaligned(dst_insts.add(i));
            if let Some(&mapped) = usize::try_from(inst.blas_ptr)
                .ok()
                .and_then(|idx| blas_handles.get(idx))
            {
                inst.blas_ptr = mapped;
            } else {
                // Always clear out-of-range/sentinel handle indices so crafted serialized
                // blobs can never smuggle raw host addresses into `blas_ptr`.
                inst.blas_ptr = 0;
            }
            core::ptr::write_unaligned(dst_insts.add(i), inst);
        }
    }
    finalize_as_aabb_flag(dst_ptr, copy_len as u64);
}

pub unsafe fn deserialize_as(src_ptr: *const u8, dst_ptr: *mut u8, dst_size: u64) {
    deserialize_as_ext(src_ptr, dst_ptr, dst_size, true);
}

/// Check compatibility of a serialized 32-byte UUID header (`driverUUID[16] || compatUUID[16]`).
pub unsafe fn is_version_compatible(version_data: *const u8) -> bool {
    if version_data.is_null() {
        return false;
    }
    let slice = core::slice::from_raw_parts(version_data, 32);
    slice[0..16] == VROOOM_AS_DRIVER_UUID && slice[16..32] == VROOOM_AS_COMPAT_UUID
}

// ============================================================================
// Per-Lane RayQuery State & Traversal Engine
// ============================================================================

/// Per-lane ray query state stored inside Cranelift stack slots (or coroutine spill frame).
/// 4 lanes (`[RayQueryLane; 4]`) form one SIMD quad.
#[repr(C, align(16))]
#[derive(Copy, Clone)]
pub struct RayQueryLane {
    // Ray parameters
    pub tlas_ptr: u64,
    pub world_origin: [f32; 3],
    pub t_min: f32,
    pub world_dir: [f32; 3],
    pub t_max: f32,
    pub ray_flags: u32,
    pub cull_mask: u32,
    /// Bit 0: initialized, Bit 1: finished/terminated, Bit 2: inside BLAS traversal.
    pub state_flags: u32,
    pub _pad0: u32,

    // Committed intersection
    pub comm_type: u32,
    pub comm_t: f32,
    pub comm_bary: [f32; 2],
    pub comm_inst_ptr: u64,
    pub comm_geom_idx: u32,
    pub comm_prim_idx: u32,
    pub comm_front_face: u32,
    pub _pad1: u32,
    pub comm_obj_origin: [f32; 3],
    pub _pad2: u32,
    pub comm_obj_dir: [f32; 3],
    pub _pad3: u32,
    pub comm_tri_v0: [f32; 3],
    pub _pad4: u32,
    pub comm_tri_v1: [f32; 3],
    pub _pad5: u32,
    pub comm_tri_v2: [f32; 3],
    pub _pad6: u32,

    // Candidate intersection
    pub cand_type: u32,
    pub cand_t: f32,
    pub cand_bary: [f32; 2],
    pub cand_inst_ptr: u64,
    pub cand_geom_idx: u32,
    pub cand_prim_idx: u32,
    pub cand_front_face: u32,
    pub cand_aabb_opaque: u32,
    pub cand_obj_origin: [f32; 3],
    pub _pad7: u32,
    pub cand_obj_dir: [f32; 3],
    pub _pad8: u32,
    pub cand_tri_v0: [f32; 3],
    pub _pad9: u32,
    pub cand_tri_v1: [f32; 3],
    pub _pad10: u32,
    pub cand_tri_v2: [f32; 3],
    pub _pad11: u32,

    // Resumable traversal state (only touched when yielding non-opaque/AABB candidates)
    pub cur_inst_ptr: u64,
    pub cur_blas_ptr: u64,
    pub cur_obj_origin: [f32; 3],
    pub cur_tlas_inst_cursor: u32,
    pub cur_obj_dir: [f32; 3],
    pub cur_tlas_inst_end: u32,
    pub cur_blas_prim_cursor: u32,
    pub cur_blas_prim_end: u32,
    pub tlas_sp: i32,
    pub blas_sp: i32,
    pub tlas_stack: [u32; BVH_STACK_CAP],
    pub blas_stack: [u32; BVH_STACK_CAP],
}

/// Byte size of one 4-lane SIMD quad of `RayQueryLane` states.
pub const RAY_QUERY_QUAD_BYTES: usize = size_of::<RayQueryLane>() * 4;

const RQ_STATE_INIT: u32 = 1 << 0;
const RQ_STATE_DONE: u32 = 1 << 1;
const RQ_STATE_IN_BLAS: u32 = 1 << 2;

/// Compact 3-arg init payload written on stack by JIT before `vrooom_ray_query_init_quad`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Default)]
pub struct RayQueryInitArgs {
    pub tlas: [u64; 4],
    pub ray_flags: [u32; 4],
    pub cull_mask: [u32; 4],
    pub origin_x: [f32; 4],
    pub origin_y: [f32; 4],
    pub origin_z: [f32; 4],
    pub t_min: [f32; 4],
    pub dir_x: [f32; 4],
    pub dir_y: [f32; 4],
    pub dir_z: [f32; 4],
    pub t_max: [f32; 4],
}

#[inline(always)]
fn safe_inv_dir(d: [f32; 3]) -> [f32; 3] {
    // True IEEE reciprocal: `±0.0` (or subnormal underflow) yields `±Inf` which `intersect_aabb`
    // handles with exact axis-aligned containment checks (zero false misses on AABB faces).
    [1.0 / d[0], 1.0 / d[1], 1.0 / d[2]]
}

/// Watertight IEEE-754 slab ray-AABB intersection (Ize 2013 `tmax` ULP guard + exact zero-dir
/// axis containment). Returns `t_entry` if hit within `[t_min, t_max]`, else `f32::INFINITY`.
#[inline(always)]
fn intersect_aabb(
    bmin: [f32; 3],
    bmax: [f32; 3],
    orig: [f32; 3],
    inv_dir: [f32; 3],
    t_min: f32,
    t_max: f32,
) -> f32 {
    if !t_min.is_finite() || t_max.is_nan() || t_min > t_max {
        return f32::INFINITY;
    }
    let mut tmin = t_min;
    let mut tmax = t_max;

    for a in 0..3 {
        let id = inv_dir[a];
        if id.is_finite() {
            let t0 = (bmin[a] - orig[a]) * id;
            let t1 = (bmax[a] - orig[a]) * id;
            tmin = tmin.max(t0.min(t1));
            tmax = tmax.min(t0.max(t1));
        } else if orig[a] < bmin[a] || orig[a] > bmax[a] {
            return f32::INFINITY;
        }
    }

    // Ize (2013) watertight rounding multiplier (1 + 3*ulp for IEEE f32) prevents grazing-edge
    // false misses between adjacent BVH child boxes.
    let tmax_pad = if tmax >= 0.0 {
        tmax * 1.0000003576278687_f32
    } else {
        tmax
    };
    if tmax_pad >= tmin {
        tmin
    } else {
        f32::INFINITY
    }
}

/// Precomputed ray projection & shear parameters for Woop–Benthin–Wald (2013) watertight
/// ray-triangle intersection (computed once per BLAS instance).
#[derive(Copy, Clone)]
struct WbwRay {
    kx: usize,
    ky: usize,
    kz: usize,
    sx: f32,
    sy: f32,
    sz: f32,
    valid: bool,
}

#[inline(always)]
fn prepare_wbw_ray(dir: [f32; 3]) -> WbwRay {
    let ax = dir[0].abs();
    let ay = dir[1].abs();
    let az = dir[2].abs();
    let kz = if ax >= ay && ax >= az {
        0
    } else if ay >= az {
        1
    } else {
        2
    };
    let dmax = dir[kz];
    if dmax == 0.0 || !dmax.is_finite() {
        return WbwRay {
            kx: 0,
            ky: 1,
            kz: 2,
            sx: 0.0,
            sy: 0.0,
            sz: 0.0,
            valid: false,
        };
    }
    let mut kx = (kz + 1) % 3;
    let mut ky = (kx + 1) % 3;
    if dmax < 0.0 {
        core::mem::swap(&mut kx, &mut ky);
    }
    let sz = 1.0 / dmax;
    let sx = dir[kx] * sz;
    let sy = dir[ky] * sz;
    WbwRay {
        kx,
        ky,
        kz,
        sx,
        sy,
        sz,
        valid: true,
    }
}

/// Woop–Benthin–Wald (2013) watertight ray-triangle test with exact `f64` tie-breaking.
/// Returns `Some((t, u, v, front_face))` on hit within `[t_min, t_max]` (or `[t_min, t_max)`
/// once a prior intersection has been committed so shared edges/vertices never double-hit).
#[inline(always)]
fn intersect_triangle(
    prim: &BlasPrim,
    orig: [f32; 3],
    wbw: WbwRay,
    t_min: f32,
    t_max: f32,
    has_committed: bool,
    ray_flags: u32,
    inst_flags: u32,
    inst_neg_det: bool,
) -> Option<(f32, f32, f32, bool)> {
    if !wbw.valid {
        return None;
    }
    let a = v3_sub(prim.v0, orig);
    let b = v3_sub(prim.v1, orig);
    let c = v3_sub(prim.v2, orig);

    let az = a[wbw.kz];
    let bz = b[wbw.kz];
    let cz = c[wbw.kz];

    let ax = a[wbw.kx] - wbw.sx * az;
    let ay = a[wbw.ky] - wbw.sy * az;
    let bx = b[wbw.kx] - wbw.sx * bz;
    let by = b[wbw.ky] - wbw.sy * bz;
    let cx = c[wbw.kx] - wbw.sx * cz;
    let cy = c[wbw.ky] - wbw.sy * cz;

    let u_f32 = cx * by - cy * bx;
    let v_f32 = ax * cy - ay * cx;
    let w_f32 = bx * ay - by * ax;

    let (u64, v64, w64) = if u_f32 == 0.0
        || v_f32 == 0.0
        || w_f32 == 0.0
        || !u_f32.is_finite()
        || !v_f32.is_finite()
        || !w_f32.is_finite()
    {
        (
            (cx as f64) * (by as f64) - (cy as f64) * (bx as f64),
            (ax as f64) * (cy as f64) - (ay as f64) * (cx as f64),
            (bx as f64) * (ay as f64) - (by as f64) * (ax as f64),
        )
    } else {
        (u_f32 as f64, v_f32 as f64, w_f32 as f64)
    };

    if (u64 < 0.0 || v64 < 0.0 || w64 < 0.0) && (u64 > 0.0 || v64 > 0.0 || w64 > 0.0) {
        return None;
    }

    let det = u64 + v64 + w64;
    if det == 0.0 || !det.is_finite() {
        return None;
    }

    // Vulkan §38.4.2: triangle facing is defined in object space (with BLAS `transformData`
    // already baked in). TLAS instance transforms do NOT flip triangle facing unless
    // `VK_GEOMETRY_INSTANCE_TRIANGLE_FLIP_FACING_BIT_KHR` is explicitly set.
    let _ = inst_neg_det;
    let front_face = (det > 0.0) ^ ((inst_flags & INST_FLAG_TRIANGLE_FLIP_FACING) != 0);
    if (inst_flags & INST_FLAG_TRIANGLE_FACING_CULL_DISABLE) == 0 {
        if front_face && (ray_flags & RAY_FLAG_CULL_FRONT_FACING) != 0 {
            return None;
        }
        if !front_face && (ray_flags & RAY_FLAG_CULL_BACK_FACING) != 0 {
            return None;
        }
    }

    let inv_det = 1.0 / det;
    let t = (((u64 * (az as f64) + v64 * (bz as f64) + w64 * (cz as f64)) * (wbw.sz as f64))
        * inv_det) as f32;
    let t_ok = if has_committed {
        t >= t_min && t < t_max
    } else {
        t >= t_min && t <= t_max
    };
    if !t_ok {
        return None;
    }

    let u = (v64 * inv_det) as f32;
    let v = (w64 * inv_det) as f32;
    Some((t, u, v, front_face))
}

/// Resolve effective opacity of a primitive given geometry, instance, and ray flags.
#[inline(always)]
fn resolve_opaque(prim_flags: u32, inst_flags: u32, ray_flags: u32) -> bool {
    if (ray_flags & RAY_FLAG_OPAQUE) != 0 {
        true
    } else if (ray_flags & RAY_FLAG_NO_OPAQUE) != 0 {
        false
    } else if (inst_flags & INST_FLAG_FORCE_OPAQUE) != 0 {
        true
    } else if (inst_flags & INST_FLAG_FORCE_NO_OPAQUE) != 0 {
        false
    } else {
        (prim_flags & PRIM_FLAG_OPAQUE) != 0
    }
}

/// Fast register-local traversal for rays guaranteed never to yield a candidate
/// (`RAY_FLAG_OPAQUE` or `RAY_FLAG_CULL_NON_OPAQUE` AND `RAY_FLAG_SKIP_AABBS` — or triangles-only).
/// Actually: even simpler — runs whenever `(ray_flags & (RAY_FLAG_OPAQUE | RAY_FLAG_CULL_NON_OPAQUE)) != 0`
/// and no AABB primitive is encountered; if an AABB is encountered on a non-SkipAABBs ray,
/// caller uses the general resumable path!
#[cfg(feature = "hardened")]
const MAX_BVH_STEPS: u32 = 65536;

#[inline]
unsafe fn traverse_opaque_only(lane: &mut RayQueryLane) -> bool {
    let tlas_ptr = lane.tlas_ptr as *const u8;
    if tlas_ptr.is_null() {
        lane.state_flags |= RQ_STATE_DONE;
        return true;
    }
    #[cfg(feature = "hardened")]
    let Some(tlas_reg_size) = crate::runtime::validate_as_ptr(tlas_ptr as u64) else {
        lane.state_flags |= RQ_STATE_DONE;
        return true;
    };
    #[cfg(feature = "hardened")]
    if (tlas_reg_size as usize) < size_of::<AsHeader>() {
        lane.state_flags |= RQ_STATE_DONE;
        return true;
    }
    let tlas_hdr = core::ptr::read_unaligned(tlas_ptr as *const AsHeader);
    if tlas_hdr.magic != AS_MAGIC_TLAS || tlas_hdr.node_count == 0 || tlas_hdr.prim_count == 0 {
        lane.state_flags |= RQ_STATE_DONE;
        return true;
    }
    #[cfg(feature = "hardened")]
    {
        let nodes_end = (tlas_hdr.nodes_offset as u64)
            .saturating_add((tlas_hdr.node_count as u64).saturating_mul(size_of::<BvhNode>() as u64));
        let prims_end = (tlas_hdr.prims_offset as u64)
            .saturating_add((tlas_hdr.prim_count as u64).saturating_mul(size_of::<TlasInst>() as u64));
        if nodes_end > tlas_reg_size || prims_end > tlas_reg_size {
            lane.state_flags |= RQ_STATE_DONE;
            return true;
        }
    }
    let tlas_nodes = tlas_ptr.add(tlas_hdr.nodes_offset as usize) as *const BvhNode;
    let tlas_insts = tlas_ptr.add(tlas_hdr.prims_offset as usize) as *const TlasInst;

    let orig = lane.world_origin;
    let dir = lane.world_dir;
    let inv_dir = safe_inv_dir(dir);
    let t_min = lane.t_min;
    let mut t_max = lane.comm_t;
    let ray_flags = lane.ray_flags;
    let cull_mask = lane.cull_mask;
    let terminate_first = (ray_flags & RAY_FLAG_TERMINATE_ON_FIRST_HIT) != 0;
    let skip_tris = (ray_flags & RAY_FLAG_SKIP_TRIANGLES) != 0;
    let skip_aabbs = (ray_flags & RAY_FLAG_SKIP_AABBS) != 0;

    if skip_tris {
        if !skip_aabbs {
            return false;
        }
        lane.state_flags |= RQ_STATE_DONE;
        return true;
    }

    let root = core::ptr::read_unaligned(tlas_nodes);
    if intersect_aabb(
        [root.min_x, root.min_y, root.min_z],
        [root.max_x, root.max_y, root.max_z],
        orig,
        inv_dir,
        t_min,
        t_max,
    ) == f32::INFINITY
    {
        lane.state_flags |= RQ_STATE_DONE;
        return true;
    }

    struct OpaqueHit {
        t: f32,
        bary: [f32; 2],
        inst_ptr: u64,
        geom_idx: u32,
        prim_idx: u32,
        front_face: u32,
        obj_origin: [f32; 3],
        obj_dir: [f32; 3],
        v0: [f32; 3],
        v1: [f32; 3],
        v2: [f32; 3],
    }
    let mut best: Option<OpaqueHit> = None;

    let mut t_stack = [0u32; BVH_STACK_CAP];
    let mut t_sp = 0usize;
    let mut cur_t = 0u32;

    let mut b_stack = [0u32; BVH_STACK_CAP];

    #[cfg(feature = "hardened")]
    let mut bvh_steps = 0u32;

    'tlas_loop: loop {
        #[cfg(feature = "hardened")]
        {
            bvh_steps += 1;
            if bvh_steps > MAX_BVH_STEPS || cur_t >= tlas_hdr.node_count {
                break 'tlas_loop;
            }
        }
        let tn = core::ptr::read_unaligned(tlas_nodes.add(cur_t as usize));
        if tn.count == 0 {
            let l_idx = tn.left_or_first;
            let r_idx = l_idx.wrapping_add(1);
            #[cfg(feature = "hardened")]
            if l_idx >= tlas_hdr.node_count || r_idx >= tlas_hdr.node_count {
                if t_sp == 0 {
                    break 'tlas_loop;
                }
                t_sp -= 1;
                cur_t = t_stack[t_sp];
                continue;
            }
            let ln = core::ptr::read_unaligned(tlas_nodes.add(l_idx as usize));
            let rn = core::ptr::read_unaligned(tlas_nodes.add(r_idx as usize));
            let dl = intersect_aabb(
                [ln.min_x, ln.min_y, ln.min_z],
                [ln.max_x, ln.max_y, ln.max_z],
                orig,
                inv_dir,
                t_min,
                t_max,
            );
            let dr = intersect_aabb(
                [rn.min_x, rn.min_y, rn.min_z],
                [rn.max_x, rn.max_y, rn.max_z],
                orig,
                inv_dir,
                t_min,
                t_max,
            );
            let (near_d, near_i, far_d, far_i) = if dl <= dr {
                (dl, l_idx, dr, r_idx)
            } else {
                (dr, r_idx, dl, l_idx)
            };
            if near_d == f32::INFINITY {
                if t_sp == 0 {
                    break 'tlas_loop;
                }
                t_sp -= 1;
                cur_t = t_stack[t_sp];
            } else {
                cur_t = near_i;
                if far_d < f32::INFINITY && t_sp < BVH_STACK_CAP {
                    t_stack[t_sp] = far_i;
                    t_sp += 1;
                }
            }
            continue;
        }

        // TLAS leaf: iterate instances.
        let first_i = tn.left_or_first as usize;
        let end_i = first_i.saturating_add(tn.count as usize).min(tlas_hdr.prim_count as usize);
        for ii in first_i..end_i {
            #[cfg(feature = "hardened")]
            {
                bvh_steps += 1;
                if bvh_steps > MAX_BVH_STEPS {
                    break 'tlas_loop;
                }
            }
            let inst = core::ptr::read_unaligned(tlas_insts.add(ii));
            let inst_mask = inst.custom_index_and_mask >> 24;
            if (inst_mask & cull_mask) == 0 {
                continue;
            }
            let inst_flags = inst.sbt_offset_and_flags >> 24;
            let inst_neg_det = (inst.extra_flags & 1) != 0;
            let blas_ptr = inst.blas_ptr as *const u8;
            if blas_ptr.is_null() {
                continue;
            }
            #[cfg(feature = "hardened")]
            let Some(blas_reg_size) = crate::runtime::validate_as_ptr(blas_ptr as u64) else {
                continue;
            };
            #[cfg(feature = "hardened")]
            if (blas_reg_size as usize) < size_of::<AsHeader>() {
                continue;
            }
            let blas_hdr = core::ptr::read_unaligned(blas_ptr as *const AsHeader);
            if blas_hdr.magic != AS_MAGIC_BLAS || blas_hdr.node_count == 0 {
                continue;
            }
            // If an in-place BLAS rebuild added AABBs without rebuilding the TLAS, bail cleanly
            // to the general resumable traversal without mutating `lane`.
            if !skip_aabbs && (blas_hdr.build_flags & AS_INTERNAL_FLAG_HAS_AABBS) != 0 {
                return false;
            }
            #[cfg(feature = "hardened")]
            {
                let b_nodes_end = (blas_hdr.nodes_offset as u64).saturating_add(
                    (blas_hdr.node_count as u64).saturating_mul(size_of::<BvhNode>() as u64),
                );
                let b_prims_end = (blas_hdr.prims_offset as u64).saturating_add(
                    (blas_hdr.prim_count as u64).saturating_mul(size_of::<BlasPrim>() as u64),
                );
                if b_nodes_end > blas_reg_size || b_prims_end > blas_reg_size {
                    continue;
                }
            }

            let obj_orig = xform_point(&inst.world_to_obj, orig);
            let obj_dir = xform_dir(&inst.world_to_obj, dir);
            let obj_inv_dir = safe_inv_dir(obj_dir);
            let obj_wbw = prepare_wbw_ray(obj_dir);

            let b_nodes = blas_ptr.add(blas_hdr.nodes_offset as usize) as *const BvhNode;
            let b_prims = blas_ptr.add(blas_hdr.prims_offset as usize) as *const BlasPrim;

            let broot = core::ptr::read_unaligned(b_nodes);
            if intersect_aabb(
                [broot.min_x, broot.min_y, broot.min_z],
                [broot.max_x, broot.max_y, broot.max_z],
                obj_orig,
                obj_inv_dir,
                t_min,
                t_max,
            ) == f32::INFINITY
            {
                continue;
            }

            let mut b_sp = 0usize;
            let mut cur_b = 0u32;
            loop {
                #[cfg(feature = "hardened")]
                {
                    bvh_steps += 1;
                    if bvh_steps > MAX_BVH_STEPS || cur_b >= blas_hdr.node_count {
                        break;
                    }
                }
                let bn = core::ptr::read_unaligned(b_nodes.add(cur_b as usize));
                if bn.count == 0 {
                    let l_idx = bn.left_or_first;
                    let r_idx = l_idx.wrapping_add(1);
                    #[cfg(feature = "hardened")]
                    if l_idx >= blas_hdr.node_count || r_idx >= blas_hdr.node_count {
                        if b_sp == 0 {
                            break;
                        }
                        b_sp -= 1;
                        cur_b = b_stack[b_sp];
                        continue;
                    }
                    let ln = core::ptr::read_unaligned(b_nodes.add(l_idx as usize));
                    let rn = core::ptr::read_unaligned(b_nodes.add(r_idx as usize));
                    let dl = intersect_aabb(
                        [ln.min_x, ln.min_y, ln.min_z],
                        [ln.max_x, ln.max_y, ln.max_z],
                        obj_orig,
                        obj_inv_dir,
                        t_min,
                        t_max,
                    );
                    let dr = intersect_aabb(
                        [rn.min_x, rn.min_y, rn.min_z],
                        [rn.max_x, rn.max_y, rn.max_z],
                        obj_orig,
                        obj_inv_dir,
                        t_min,
                        t_max,
                    );
                    let (near_d, near_i, far_d, far_i) = if dl <= dr {
                        (dl, l_idx, dr, r_idx)
                    } else {
                        (dr, r_idx, dl, l_idx)
                    };
                    if near_d == f32::INFINITY {
                        if b_sp == 0 {
                            break;
                        }
                        b_sp -= 1;
                        cur_b = b_stack[b_sp];
                    } else {
                        cur_b = near_i;
                        if far_d < f32::INFINITY && b_sp < BVH_STACK_CAP {
                            b_stack[b_sp] = far_i;
                            b_sp += 1;
                        }
                    }
                    continue;
                }

                let p0 = bn.left_or_first as usize;
                let p1 = p0.saturating_add(bn.count as usize).min(blas_hdr.prim_count as usize);
                for pi in p0..p1 {
                    #[cfg(feature = "hardened")]
                    {
                        bvh_steps += 1;
                        if bvh_steps > MAX_BVH_STEPS {
                            break 'tlas_loop;
                        }
                    }
                    let prim = core::ptr::read_unaligned(b_prims.add(pi));
                    if (prim.flags & PRIM_FLAG_AABB) != 0 {
                        if !skip_aabbs {
                            return false;
                        }
                        continue;
                    }
                    let opaque = resolve_opaque(prim.flags, inst_flags, ray_flags);
                    if opaque && (ray_flags & RAY_FLAG_CULL_OPAQUE) != 0 {
                        continue;
                    }
                    if !opaque && (ray_flags & RAY_FLAG_CULL_NON_OPAQUE) != 0 {
                        continue;
                    }
                    if let Some((t, u, v, front_face)) = intersect_triangle(
                        &prim,
                        obj_orig,
                        obj_wbw,
                        t_min,
                        t_max,
                        best.is_some() || lane.comm_type != COMMITTED_NONE,
                        ray_flags,
                        inst_flags,
                        inst_neg_det,
                    ) {
                        t_max = t;
                        best = Some(OpaqueHit {
                            t,
                            bary: [u, v],
                            inst_ptr: tlas_insts.add(ii) as u64,
                            geom_idx: prim.geometry_index,
                            prim_idx: prim.primitive_index,
                            front_face: u32::from(front_face),
                            obj_origin: obj_orig,
                            obj_dir,
                            v0: prim.v0,
                            v1: prim.v1,
                            v2: prim.v2,
                        });
                        if terminate_first {
                            break 'tlas_loop;
                        }
                    }
                }

                if b_sp == 0 {
                    break;
                }
                b_sp -= 1;
                cur_b = b_stack[b_sp];
            }
        }

        if t_sp == 0 {
            break 'tlas_loop;
        }
        t_sp -= 1;
        cur_t = t_stack[t_sp];
    }

    if let Some(h) = best {
        lane.comm_type = COMMITTED_TRIANGLE;
        lane.comm_t = h.t;
        lane.comm_bary = h.bary;
        lane.comm_inst_ptr = h.inst_ptr;
        lane.comm_geom_idx = h.geom_idx;
        lane.comm_prim_idx = h.prim_idx;
        lane.comm_front_face = h.front_face;
        lane.comm_obj_origin = h.obj_origin;
        lane.comm_obj_dir = h.obj_dir;
        lane.comm_tri_v0 = h.v0;
        lane.comm_tri_v1 = h.v1;
        lane.comm_tri_v2 = h.v2;
    }
    lane.state_flags |= RQ_STATE_DONE;
    true
}

/// General resumable traversal supporting non-opaque triangles, procedural AABBs,
/// `OpRayQueryConfirmIntersectionKHR`, `OpRayQueryGenerateIntersectionKHR`, and
/// `OpRayQueryTerminateKHR`. Returns `true` if a candidate intersection was yielded.
unsafe fn proceed_lane(lane: &mut RayQueryLane) -> bool {
    if (lane.state_flags & RQ_STATE_INIT) == 0 || (lane.state_flags & RQ_STATE_DONE) != 0 {
        return false;
    }

    // Ultra-fast opaque-only path (100% of vkQuake shadow & debug rays!).
    if (lane.state_flags & RQ_STATE_IN_BLAS) == 0
        && lane.tlas_sp == 1
        && lane.tlas_stack[0] == 0
        && (lane.ray_flags & (RAY_FLAG_OPAQUE | RAY_FLAG_CULL_NON_OPAQUE)) != 0
        && (lane.ray_flags & RAY_FLAG_SKIP_AABBS) != 0
    {
        if traverse_opaque_only(lane) {
            return false;
        }
    }
    // Also detect the common `gl_RayFlagsOpaqueEXT` (without explicit `SkipAABBs`) when the TLAS
    // is built with triangles-only — check first by trying fast path ONLY if `SkipAABBs` OR if we
    // check `RAY_FLAG_OPAQUE`? Wait: an AABB with `RAY_FLAG_OPAQUE` STILL yields a candidate AABB
    // (with `CandidateAABBOpaque == true`)! So we ONLY use `traverse_opaque_only` when either
    // `RAY_FLAG_SKIP_AABBS` is set OR no AABB exists! We can tag `AsHeader.build_flags` bit 31
    // (`HAS_AABBS`) at build time! Let's check: for TLAS, propagate `HAS_AABBS` from referenced BLASes!
    let tlas_ptr = lane.tlas_ptr as *const u8;
    if tlas_ptr.is_null() {
        lane.state_flags |= RQ_STATE_DONE;
        return false;
    }
    #[cfg(feature = "hardened")]
    let Some(tlas_reg_size) = crate::runtime::validate_as_ptr(tlas_ptr as u64) else {
        lane.state_flags |= RQ_STATE_DONE;
        return false;
    };
    #[cfg(feature = "hardened")]
    if (tlas_reg_size as usize) < size_of::<AsHeader>() {
        lane.state_flags |= RQ_STATE_DONE;
        return false;
    }
    let tlas_hdr = core::ptr::read_unaligned(tlas_ptr as *const AsHeader);
    if tlas_hdr.magic != AS_MAGIC_TLAS || tlas_hdr.node_count == 0 || tlas_hdr.prim_count == 0 {
        lane.state_flags |= RQ_STATE_DONE;
        return false;
    }
    #[cfg(feature = "hardened")]
    {
        let nodes_end = (tlas_hdr.nodes_offset as u64)
            .saturating_add((tlas_hdr.node_count as u64).saturating_mul(size_of::<BvhNode>() as u64));
        let prims_end = (tlas_hdr.prims_offset as u64)
            .saturating_add((tlas_hdr.prim_count as u64).saturating_mul(size_of::<TlasInst>() as u64));
        if nodes_end > tlas_reg_size || prims_end > tlas_reg_size {
            lane.state_flags |= RQ_STATE_DONE;
            return false;
        }
    }

    if (lane.state_flags & RQ_STATE_IN_BLAS) == 0
        && lane.tlas_sp == 1
        && lane.tlas_stack[0] == 0
        && (lane.ray_flags & (RAY_FLAG_OPAQUE | RAY_FLAG_CULL_NON_OPAQUE)) != 0
        && (tlas_hdr.build_flags & AS_INTERNAL_FLAG_HAS_AABBS) == 0
    {
        if traverse_opaque_only(lane) {
            return false;
        }
    }

    let tlas_nodes = tlas_ptr.add(tlas_hdr.nodes_offset as usize) as *const BvhNode;
    let tlas_insts = tlas_ptr.add(tlas_hdr.prims_offset as usize) as *const TlasInst;

    let orig = lane.world_origin;
    let dir = lane.world_dir;
    let inv_dir = safe_inv_dir(dir);
    let t_min = lane.t_min;
    let ray_flags = lane.ray_flags;
    let cull_mask = lane.cull_mask;
    let terminate_first = (ray_flags & RAY_FLAG_TERMINATE_ON_FIRST_HIT) != 0;
    let skip_tris = (ray_flags & RAY_FLAG_SKIP_TRIANGLES) != 0;
    let skip_aabbs = (ray_flags & RAY_FLAG_SKIP_AABBS) != 0;

    #[cfg(feature = "hardened")]
    let mut bvh_steps = 0u32;

    loop {
        #[cfg(feature = "hardened")]
        {
            bvh_steps += 1;
            if bvh_steps > MAX_BVH_STEPS {
                lane.state_flags |= RQ_STATE_DONE;
                return false;
            }
        }
        // 1. If currently inside a BLAS, finish remaining primitives in current leaf & BLAS stack.
        if (lane.state_flags & RQ_STATE_IN_BLAS) != 0 {
            let inst_lo = tlas_insts as u64;
            let inst_hi = inst_lo
                .saturating_add((tlas_hdr.prim_count as u64).saturating_mul(size_of::<TlasInst>() as u64));
            if lane.cur_inst_ptr < inst_lo
                || lane.cur_inst_ptr.saturating_add(size_of::<TlasInst>() as u64) > inst_hi
            {
                lane.state_flags &= !RQ_STATE_IN_BLAS;
                continue;
            }
            let inst = core::ptr::read_unaligned(lane.cur_inst_ptr as *const TlasInst);
            let inst_flags = inst.sbt_offset_and_flags >> 24;
            let inst_neg_det = (inst.extra_flags & 1) != 0;
            let blas_ptr = lane.cur_blas_ptr as *const u8;
            #[cfg(feature = "hardened")]
            let Some(blas_reg_size) = crate::runtime::validate_as_ptr(blas_ptr as u64) else {
                lane.state_flags &= !RQ_STATE_IN_BLAS;
                continue;
            };
            #[cfg(feature = "hardened")]
            if (blas_reg_size as usize) < size_of::<AsHeader>() {
                lane.state_flags &= !RQ_STATE_IN_BLAS;
                continue;
            }
            let blas_hdr = core::ptr::read_unaligned(blas_ptr as *const AsHeader);
            #[cfg(feature = "hardened")]
            {
                let b_nodes_end = (blas_hdr.nodes_offset as u64).saturating_add(
                    (blas_hdr.node_count as u64).saturating_mul(size_of::<BvhNode>() as u64),
                );
                let b_prims_end = (blas_hdr.prims_offset as u64).saturating_add(
                    (blas_hdr.prim_count as u64).saturating_mul(size_of::<BlasPrim>() as u64),
                );
                if blas_hdr.magic != AS_MAGIC_BLAS
                    || b_nodes_end > blas_reg_size
                    || b_prims_end > blas_reg_size
                {
                    lane.state_flags &= !RQ_STATE_IN_BLAS;
                    continue;
                }
            }
            let b_nodes = blas_ptr.add(blas_hdr.nodes_offset as usize) as *const BvhNode;
            let b_prims = blas_ptr.add(blas_hdr.prims_offset as usize) as *const BlasPrim;
            // Re-clamp resumed leaf cursors against the freshly read `blas_hdr.prim_count`
            // so a concurrent mutation to the BLAS header cannot cause OOB primitive reads.
            lane.cur_blas_prim_end = lane.cur_blas_prim_end.min(blas_hdr.prim_count);
            lane.cur_blas_prim_cursor = lane.cur_blas_prim_cursor.min(lane.cur_blas_prim_end);
            let obj_orig = lane.cur_obj_origin;
            let obj_dir = lane.cur_obj_dir;
            let obj_inv_dir = safe_inv_dir(obj_dir);
            let obj_wbw = prepare_wbw_ray(obj_dir);

            loop {
                #[cfg(feature = "hardened")]
                {
                    bvh_steps += 1;
                    if bvh_steps > MAX_BVH_STEPS {
                        lane.state_flags |= RQ_STATE_DONE;
                        return false;
                    }
                }
                // Drain current BLAS leaf primitives first.
                while lane.cur_blas_prim_cursor < lane.cur_blas_prim_end {
                    #[cfg(feature = "hardened")]
                    {
                        bvh_steps += 1;
                        if bvh_steps > MAX_BVH_STEPS {
                            lane.state_flags |= RQ_STATE_DONE;
                            return false;
                        }
                    }
                    let pi = lane.cur_blas_prim_cursor as usize;
                    lane.cur_blas_prim_cursor += 1;
                    let prim = core::ptr::read_unaligned(b_prims.add(pi));
                    let is_aabb = (prim.flags & PRIM_FLAG_AABB) != 0;

                    if is_aabb {
                        if skip_aabbs {
                            continue;
                        }
                        let opaque = resolve_opaque(prim.flags, inst_flags, ray_flags);
                        if opaque && (ray_flags & RAY_FLAG_CULL_OPAQUE) != 0 {
                            continue;
                        }
                        if !opaque && (ray_flags & RAY_FLAG_CULL_NON_OPAQUE) != 0 {
                            continue;
                        }
                        let thit = intersect_aabb(
                            prim.v0,
                            prim.v1,
                            obj_orig,
                            obj_inv_dir,
                            t_min,
                            lane.comm_t,
                        );
                        if thit < f32::INFINITY {
                            lane.cand_type = CANDIDATE_AABB;
                            lane.cand_t = thit;
                            lane.cand_bary = [0.0, 0.0];
                            lane.cand_inst_ptr = lane.cur_inst_ptr;
                            lane.cand_geom_idx = prim.geometry_index;
                            lane.cand_prim_idx = prim.primitive_index;
                            lane.cand_front_face = 0;
                            lane.cand_aabb_opaque = u32::from(opaque);
                            lane.cand_obj_origin = obj_orig;
                            lane.cand_obj_dir = obj_dir;
                            return true;
                        }
                    } else {
                        if skip_tris {
                            continue;
                        }
                        let opaque = resolve_opaque(prim.flags, inst_flags, ray_flags);
                        if opaque && (ray_flags & RAY_FLAG_CULL_OPAQUE) != 0 {
                            continue;
                        }
                        if !opaque && (ray_flags & RAY_FLAG_CULL_NON_OPAQUE) != 0 {
                            continue;
                        }
                        if let Some((t, u, v, front_face)) = intersect_triangle(
                            &prim,
                            obj_orig,
                            obj_wbw,
                            t_min,
                            lane.comm_t,
                            lane.comm_type != COMMITTED_NONE,
                            ray_flags,
                            inst_flags,
                            inst_neg_det,
                        ) {
                            if opaque {
                                lane.comm_type = COMMITTED_TRIANGLE;
                                lane.comm_t = t;
                                lane.comm_bary = [u, v];
                                lane.comm_inst_ptr = lane.cur_inst_ptr;
                                lane.comm_geom_idx = prim.geometry_index;
                                lane.comm_prim_idx = prim.primitive_index;
                                lane.comm_front_face = u32::from(front_face);
                                lane.comm_obj_origin = obj_orig;
                                lane.comm_obj_dir = obj_dir;
                                lane.comm_tri_v0 = prim.v0;
                                lane.comm_tri_v1 = prim.v1;
                                lane.comm_tri_v2 = prim.v2;
                                if terminate_first {
                                    lane.state_flags |= RQ_STATE_DONE;
                                    return false;
                                }
                            } else {
                                lane.cand_type = CANDIDATE_TRIANGLE;
                                lane.cand_t = t;
                                lane.cand_bary = [u, v];
                                lane.cand_inst_ptr = lane.cur_inst_ptr;
                                lane.cand_geom_idx = prim.geometry_index;
                                lane.cand_prim_idx = prim.primitive_index;
                                lane.cand_front_face = u32::from(front_face);
                                lane.cand_aabb_opaque = 0;
                                lane.cand_obj_origin = obj_orig;
                                lane.cand_obj_dir = obj_dir;
                                lane.cand_tri_v0 = prim.v0;
                                lane.cand_tri_v1 = prim.v1;
                                lane.cand_tri_v2 = prim.v2;
                                return true;
                            }
                        }
                    }
                }

                // Pop next BLAS node.
                if lane.blas_sp <= 0 {
                    lane.state_flags &= !RQ_STATE_IN_BLAS;
                    break;
                }
                lane.blas_sp -= 1;
                let cur_b = lane.blas_stack[lane.blas_sp as usize];
                #[cfg(feature = "hardened")]
                if cur_b >= blas_hdr.node_count {
                    continue;
                }
                let bn = core::ptr::read_unaligned(b_nodes.add(cur_b as usize));
                if intersect_aabb(
                    [bn.min_x, bn.min_y, bn.min_z],
                    [bn.max_x, bn.max_y, bn.max_z],
                    obj_orig,
                    obj_inv_dir,
                    t_min,
                    lane.comm_t,
                ) == f32::INFINITY
                {
                    continue;
                }
                if bn.count == 0 {
                    let l_idx = bn.left_or_first;
                    let r_idx = l_idx.wrapping_add(1);
                    #[cfg(feature = "hardened")]
                    if l_idx >= blas_hdr.node_count || r_idx >= blas_hdr.node_count {
                        continue;
                    }
                    let ln = core::ptr::read_unaligned(b_nodes.add(l_idx as usize));
                    let rn = core::ptr::read_unaligned(b_nodes.add(r_idx as usize));
                    let dl = intersect_aabb(
                        [ln.min_x, ln.min_y, ln.min_z],
                        [ln.max_x, ln.max_y, ln.max_z],
                        obj_orig,
                        obj_inv_dir,
                        t_min,
                        lane.comm_t,
                    );
                    let dr = intersect_aabb(
                        [rn.min_x, rn.min_y, rn.min_z],
                        [rn.max_x, rn.max_y, rn.max_z],
                        obj_orig,
                        obj_inv_dir,
                        t_min,
                        lane.comm_t,
                    );
                    let (near_d, near_i, far_d, far_i) = if dl <= dr {
                        (dl, l_idx, dr, r_idx)
                    } else {
                        (dr, r_idx, dl, l_idx)
                    };
                    if far_d < f32::INFINITY && (lane.blas_sp as usize) < BVH_STACK_CAP {
                        lane.blas_stack[lane.blas_sp as usize] = far_i;
                        lane.blas_sp += 1;
                    }
                    if near_d < f32::INFINITY && (lane.blas_sp as usize) < BVH_STACK_CAP {
                        lane.blas_stack[lane.blas_sp as usize] = near_i;
                        lane.blas_sp += 1;
                    }
                } else {
                    lane.cur_blas_prim_cursor = bn.left_or_first.min(blas_hdr.prim_count);
                    lane.cur_blas_prim_end = bn
                        .left_or_first
                        .saturating_add(bn.count)
                        .min(blas_hdr.prim_count);
                }
            }
        }

        // 2. Advance through current TLAS leaf instances (re-clamping resumed cursors against
        //    the freshly read `tlas_hdr.prim_count` to prevent TOCTOU OOB reads).
        lane.cur_tlas_inst_end = lane.cur_tlas_inst_end.min(tlas_hdr.prim_count);
        lane.cur_tlas_inst_cursor = lane.cur_tlas_inst_cursor.min(lane.cur_tlas_inst_end);
        while lane.cur_tlas_inst_cursor < lane.cur_tlas_inst_end {
            #[cfg(feature = "hardened")]
            {
                bvh_steps += 1;
                if bvh_steps > MAX_BVH_STEPS {
                    lane.state_flags |= RQ_STATE_DONE;
                    return false;
                }
            }
            let ii = lane.cur_tlas_inst_cursor as usize;
            lane.cur_tlas_inst_cursor += 1;
            let inst_raw_ptr = tlas_insts.add(ii);
            let inst = core::ptr::read_unaligned(inst_raw_ptr);
            let inst_mask = inst.custom_index_and_mask >> 24;
            if (inst_mask & cull_mask) == 0 {
                continue;
            }
            let blas_ptr = inst.blas_ptr as *const u8;
            if blas_ptr.is_null() {
                continue;
            }
            #[cfg(feature = "hardened")]
            let Some(blas_reg_size) = crate::runtime::validate_as_ptr(blas_ptr as u64) else {
                continue;
            };
            #[cfg(feature = "hardened")]
            if (blas_reg_size as usize) < size_of::<AsHeader>() {
                continue;
            }
            let blas_hdr = core::ptr::read_unaligned(blas_ptr as *const AsHeader);
            if blas_hdr.magic != AS_MAGIC_BLAS || blas_hdr.node_count == 0 {
                continue;
            }
            #[cfg(feature = "hardened")]
            {
                let b_nodes_end = (blas_hdr.nodes_offset as u64).saturating_add(
                    (blas_hdr.node_count as u64).saturating_mul(size_of::<BvhNode>() as u64),
                );
                let b_prims_end = (blas_hdr.prims_offset as u64).saturating_add(
                    (blas_hdr.prim_count as u64).saturating_mul(size_of::<BlasPrim>() as u64),
                );
                if b_nodes_end > blas_reg_size || b_prims_end > blas_reg_size {
                    continue;
                }
            }
            let obj_orig = xform_point(&inst.world_to_obj, orig);
            let obj_dir = xform_dir(&inst.world_to_obj, dir);
            let obj_inv_dir = safe_inv_dir(obj_dir);
            let broot = core::ptr::read_unaligned(
                blas_ptr.add(blas_hdr.nodes_offset as usize) as *const BvhNode,
            );
            if intersect_aabb(
                [broot.min_x, broot.min_y, broot.min_z],
                [broot.max_x, broot.max_y, broot.max_z],
                obj_orig,
                obj_inv_dir,
                t_min,
                lane.comm_t,
            ) == f32::INFINITY
            {
                continue;
            }
            lane.cur_inst_ptr = inst_raw_ptr as u64;
            lane.cur_blas_ptr = inst.blas_ptr;
            lane.cur_obj_origin = obj_orig;
            lane.cur_obj_dir = obj_dir;
            lane.cur_blas_prim_cursor = 0;
            lane.cur_blas_prim_end = 0;
            lane.blas_stack[0] = 0;
            lane.blas_sp = 1;
            lane.state_flags |= RQ_STATE_IN_BLAS;
            break;
        }
        if (lane.state_flags & RQ_STATE_IN_BLAS) != 0 {
            continue;
        }

        // 3. Pop next TLAS node.
        if lane.tlas_sp <= 0 {
            lane.state_flags |= RQ_STATE_DONE;
            return false;
        }
        lane.tlas_sp -= 1;
        let cur_t = lane.tlas_stack[lane.tlas_sp as usize];
        #[cfg(feature = "hardened")]
        if cur_t >= tlas_hdr.node_count {
            continue;
        }
        let tn = core::ptr::read_unaligned(tlas_nodes.add(cur_t as usize));
        if intersect_aabb(
            [tn.min_x, tn.min_y, tn.min_z],
            [tn.max_x, tn.max_y, tn.max_z],
            orig,
            inv_dir,
            t_min,
            lane.comm_t,
        ) == f32::INFINITY
        {
            continue;
        }
        if tn.count == 0 {
            let l_idx = tn.left_or_first;
            let r_idx = l_idx.wrapping_add(1);
            #[cfg(feature = "hardened")]
            if l_idx >= tlas_hdr.node_count || r_idx >= tlas_hdr.node_count {
                continue;
            }
            let ln = core::ptr::read_unaligned(tlas_nodes.add(l_idx as usize));
            let rn = core::ptr::read_unaligned(tlas_nodes.add(r_idx as usize));
            let dl = intersect_aabb(
                [ln.min_x, ln.min_y, ln.min_z],
                [ln.max_x, ln.max_y, ln.max_z],
                orig,
                inv_dir,
                t_min,
                lane.comm_t,
            );
            let dr = intersect_aabb(
                [rn.min_x, rn.min_y, rn.min_z],
                [rn.max_x, rn.max_y, rn.max_z],
                orig,
                inv_dir,
                t_min,
                lane.comm_t,
            );
            let (near_d, near_i, far_d, far_i) = if dl <= dr {
                (dl, l_idx, dr, r_idx)
            } else {
                (dr, r_idx, dl, l_idx)
            };
            if far_d < f32::INFINITY && (lane.tlas_sp as usize) < BVH_STACK_CAP {
                lane.tlas_stack[lane.tlas_sp as usize] = far_i;
                lane.tlas_sp += 1;
            }
            if near_d < f32::INFINITY && (lane.tlas_sp as usize) < BVH_STACK_CAP {
                lane.tlas_stack[lane.tlas_sp as usize] = near_i;
                lane.tlas_sp += 1;
            }
        } else {
            lane.cur_tlas_inst_cursor = tn.left_or_first.min(tlas_hdr.prim_count);
            lane.cur_tlas_inst_end = tn
                .left_or_first
                .saturating_add(tn.count)
                .min(tlas_hdr.prim_count);
        }
    }
}

/// Internal bit set on `AsHeader.build_flags` when a BLAS or TLAS contains any AABB primitives.
pub const AS_INTERNAL_FLAG_HAS_AABBS: u32 = 1 << 31;

/// Propagate `AS_INTERNAL_FLAG_HAS_AABBS` onto `dst_ptr` after building BLAS/TLAS.
pub unsafe fn finalize_as_aabb_flag(dst_ptr: *mut u8, dst_size: u64) {
    if dst_ptr.is_null() || (dst_size as usize) < size_of::<AsHeader>() {
        return;
    }
    #[cfg(feature = "hardened")]
    let eff_size = {
        let Some(reg_size) = crate::runtime::validate_as_ptr(dst_ptr as u64) else {
            return;
        };
        dst_size.min(reg_size)
    };
    #[cfg(not(feature = "hardened"))]
    let eff_size = dst_size;
    if (eff_size as usize) < size_of::<AsHeader>() {
        return;
    }
    let mut hdr = core::ptr::read_unaligned(dst_ptr as *const AsHeader);
    if hdr.magic == AS_MAGIC_BLAS {
        let mut has_aabb = false;
        if hdr.prim_count > 0 {
            let prims_off = hdr.prims_offset as u64;
            let Some(prims_bytes) = (hdr.prim_count as u64).checked_mul(size_of::<BlasPrim>() as u64)
            else {
                return;
            };
            let Some(prims_end) = prims_off.checked_add(prims_bytes) else {
                return;
            };
            if (prims_off as usize) < size_of::<AsHeader>() || prims_end > eff_size {
                return;
            }
            let prims = dst_ptr.add(hdr.prims_offset as usize) as *const BlasPrim;
            for i in 0..hdr.prim_count as usize {
                let prim = core::ptr::read_unaligned(prims.add(i));
                if (prim.flags & PRIM_FLAG_AABB) != 0 {
                    has_aabb = true;
                    break;
                }
            }
        }
        if has_aabb {
            hdr.build_flags |= AS_INTERNAL_FLAG_HAS_AABBS;
        } else {
            hdr.build_flags &= !AS_INTERNAL_FLAG_HAS_AABBS;
        }
        core::ptr::write_unaligned(dst_ptr as *mut AsHeader, hdr);
    } else if hdr.magic == AS_MAGIC_TLAS {
        let mut has_aabb = false;
        if hdr.prim_count > 0 {
            let insts_off = hdr.prims_offset as u64;
            let Some(insts_bytes) = (hdr.prim_count as u64).checked_mul(size_of::<TlasInst>() as u64)
            else {
                return;
            };
            let Some(insts_end) = insts_off.checked_add(insts_bytes) else {
                return;
            };
            if (insts_off as usize) < size_of::<AsHeader>() || insts_end > eff_size {
                return;
            }
            let insts = dst_ptr.add(hdr.prims_offset as usize) as *const TlasInst;
            for i in 0..hdr.prim_count as usize {
                let inst = core::ptr::read_unaligned(insts.add(i));
                let bp = inst.blas_ptr as *const AsHeader;
                if bp.is_null() {
                    continue;
                }
                #[cfg(feature = "hardened")]
                let Some(b_sz) = crate::runtime::validate_as_ptr(bp as u64) else {
                    continue;
                };
                #[cfg(feature = "hardened")]
                if (b_sz as usize) < size_of::<AsHeader>() {
                    continue;
                }
                let bhdr = core::ptr::read_unaligned(bp);
                if bhdr.magic == AS_MAGIC_BLAS
                    && (bhdr.build_flags & AS_INTERNAL_FLAG_HAS_AABBS) != 0
                {
                    has_aabb = true;
                    break;
                }
            }
        }
        if has_aabb {
            hdr.build_flags |= AS_INTERNAL_FLAG_HAS_AABBS;
        } else {
            hdr.build_flags &= !AS_INTERNAL_FLAG_HAS_AABBS;
        }
        core::ptr::write_unaligned(dst_ptr as *mut AsHeader, hdr);
    }
}

// ============================================================================
// JIT-Callable FFI Helpers (4-Lane SIMD Quad)
// ============================================================================

/// Fast header-only zero-initialization for `count` 4-lane `rayQueryEXT` elements so uninitialized
/// or inactive SIMD lanes never contain garbage stack pointers or `RQ_STATE_INIT` bits.
#[no_mangle]
pub unsafe extern "C" fn vrooom_ray_query_zero_quad(rq_ptr: *mut u8, count: u32) {
    if rq_ptr.is_null() || count == 0 {
        return;
    }
    let lanes = rq_ptr as *mut RayQueryLane;
    let total_lanes = (count as usize) * 4;
    for l in 0..total_lanes {
        let lane = &mut *lanes.add(l);
        lane.tlas_ptr = 0;
        lane.state_flags = 0;
        lane.comm_type = COMMITTED_NONE;
        lane.comm_t = 0.0;
        lane.comm_inst_ptr = 0;
        lane.cand_type = CANDIDATE_TRIANGLE;
        lane.cand_t = 0.0;
        lane.cand_inst_ptr = 0;
    }
}

#[no_mangle]
pub unsafe extern "C" fn vrooom_ray_query_init_quad(
    rq_ptr: *mut u8,
    args_ptr: *const RayQueryInitArgs,
    exec_mask: u32,
) {
    if rq_ptr.is_null() || args_ptr.is_null() {
        return;
    }
    let lanes = rq_ptr as *mut RayQueryLane;
    let args = &*args_ptr;
    for l in 0..4usize {
        if ((exec_mask >> l) & 1) == 0 {
            continue;
        }
        let lane = &mut *lanes.add(l);
        let t_min = args.t_min[l];
        let t_max = args.t_max[l];
        let ox = args.origin_x[l];
        let oy = args.origin_y[l];
        let oz = args.origin_z[l];
        let dx = args.dir_x[l];
        let dy = args.dir_y[l];
        let dz = args.dir_z[l];
        let valid_ray = t_min >= 0.0
            && t_max >= t_min
            && ox.is_finite()
            && oy.is_finite()
            && oz.is_finite()
            && dx.is_finite()
            && dy.is_finite()
            && dz.is_finite();

        lane.tlas_ptr = args.tlas[l];
        lane.world_origin = [ox, oy, oz];
        lane.t_min = t_min;
        lane.world_dir = [dx, dy, dz];
        lane.t_max = t_max;
        lane.ray_flags = args.ray_flags[l];
        lane.cull_mask = args.cull_mask[l] & 0xFF;
        lane.state_flags = if valid_ray && lane.tlas_ptr != 0 {
            RQ_STATE_INIT
        } else {
            RQ_STATE_INIT | RQ_STATE_DONE
        };

        lane.comm_type = COMMITTED_NONE;
        lane.comm_t = t_max;
        lane.comm_bary = [0.0, 0.0];
        lane.comm_inst_ptr = 0;
        lane.comm_geom_idx = 0;
        lane.comm_prim_idx = 0;
        lane.comm_front_face = 0;
        lane.comm_obj_origin = [ox, oy, oz];
        lane.comm_obj_dir = [dx, dy, dz];
        lane.comm_tri_v0 = [0.0; 3];
        lane.comm_tri_v1 = [0.0; 3];
        lane.comm_tri_v2 = [0.0; 3];

        lane.cand_type = CANDIDATE_TRIANGLE;
        lane.cand_t = t_max;
        lane.cand_bary = [0.0, 0.0];
        lane.cand_inst_ptr = 0;
        lane.cand_geom_idx = 0;
        lane.cand_prim_idx = 0;
        lane.cand_front_face = 0;
        lane.cand_aabb_opaque = 0;
        lane.cand_obj_origin = [ox, oy, oz];
        lane.cand_obj_dir = [dx, dy, dz];
        lane.cand_tri_v0 = [0.0; 3];
        lane.cand_tri_v1 = [0.0; 3];
        lane.cand_tri_v2 = [0.0; 3];

        lane.cur_inst_ptr = 0;
        lane.cur_blas_ptr = 0;
        lane.cur_tlas_inst_cursor = 0;
        lane.cur_tlas_inst_end = 0;
        lane.cur_blas_prim_cursor = 0;
        lane.cur_blas_prim_end = 0;
        lane.tlas_stack[0] = 0;
        lane.tlas_sp = 1;
        lane.blas_sp = 0;
    }
}

/// Advance traversal for active lanes; returns 4-bit mask where bit `l` is `1` iff lane `l`
/// yielded a candidate intersection (`rayQueryProceedEXT` returned `true`).
#[no_mangle]
pub unsafe extern "C" fn vrooom_ray_query_proceed_quad(rq_ptr: *mut u8, exec_mask: u32) -> u32 {
    if rq_ptr.is_null() {
        return 0;
    }
    let lanes = rq_ptr as *mut RayQueryLane;
    let mut out_mask = 0u32;
    for l in 0..4usize {
        if ((exec_mask >> l) & 1) == 0 {
            continue;
        }
        let lane = &mut *lanes.add(l);
        if proceed_lane(lane) {
            out_mask |= 1u32 << l;
        }
    }
    out_mask
}

#[no_mangle]
pub unsafe extern "C" fn vrooom_ray_query_terminate_quad(rq_ptr: *mut u8, exec_mask: u32) {
    if rq_ptr.is_null() {
        return;
    }
    let lanes = rq_ptr as *mut RayQueryLane;
    for l in 0..4usize {
        if ((exec_mask >> l) & 1) == 0 {
            continue;
        }
        let lane = &mut *lanes.add(l);
        lane.state_flags |= RQ_STATE_DONE;
    }
}

#[no_mangle]
pub unsafe extern "C" fn vrooom_ray_query_confirm_quad(rq_ptr: *mut u8, exec_mask: u32) {
    if rq_ptr.is_null() {
        return;
    }
    let lanes = rq_ptr as *mut RayQueryLane;
    for l in 0..4usize {
        if ((exec_mask >> l) & 1) == 0 {
            continue;
        }
        let lane = &mut *lanes.add(l);
        if lane.cand_type == CANDIDATE_TRIANGLE && lane.cand_inst_ptr != 0 {
            lane.comm_type = COMMITTED_TRIANGLE;
            lane.comm_t = lane.cand_t;
            lane.comm_bary = lane.cand_bary;
            lane.comm_inst_ptr = lane.cand_inst_ptr;
            lane.comm_geom_idx = lane.cand_geom_idx;
            lane.comm_prim_idx = lane.cand_prim_idx;
            lane.comm_front_face = lane.cand_front_face;
            lane.comm_obj_origin = lane.cand_obj_origin;
            lane.comm_obj_dir = lane.cand_obj_dir;
            lane.comm_tri_v0 = lane.cand_tri_v0;
            lane.comm_tri_v1 = lane.cand_tri_v1;
            lane.comm_tri_v2 = lane.cand_tri_v2;
            if (lane.ray_flags & RAY_FLAG_TERMINATE_ON_FIRST_HIT) != 0 {
                lane.state_flags |= RQ_STATE_DONE;
            }
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn vrooom_ray_query_generate_quad(
    rq_ptr: *mut u8,
    hit_t4: *const f32,
    exec_mask: u32,
) {
    if rq_ptr.is_null() || hit_t4.is_null() {
        return;
    }
    let lanes = rq_ptr as *mut RayQueryLane;
    for l in 0..4usize {
        if ((exec_mask >> l) & 1) == 0 {
            continue;
        }
        let lane = &mut *lanes.add(l);
        let hit_t = *hit_t4.add(l);
        if lane.cand_type == CANDIDATE_AABB
            && lane.cand_inst_ptr != 0
            && hit_t >= lane.t_min
            && hit_t <= lane.comm_t
        {
            lane.comm_type = COMMITTED_GENERATED;
            lane.comm_t = hit_t;
            lane.comm_bary = [0.0, 0.0];
            lane.comm_inst_ptr = lane.cand_inst_ptr;
            lane.comm_geom_idx = lane.cand_geom_idx;
            lane.comm_prim_idx = lane.cand_prim_idx;
            lane.comm_front_face = 0;
            lane.comm_obj_origin = lane.cand_obj_origin;
            lane.comm_obj_dir = lane.cand_obj_dir;
            if (lane.ray_flags & RAY_FLAG_TERMINATE_ON_FIRST_HIT) != 0 {
                lane.state_flags |= RQ_STATE_DONE;
            }
        }
    }
}

/// Unified 4-lane getter writing SOA `[f32/u32; 4]` components sequentially into `out_ptr`.
///
/// Component count written (`comp * 16` bytes):
/// - Scalar (`TMin`, `RayFlags`, `Type`, `T`, `CustomIndex`, `InstanceId`, `SbtOffset`,
///   `GeomIndex`, `PrimIndex`, `FrontFace`, `CandAabbOpaque`): 1×16 B (`[lane0..3]`).
/// - `vec2` (`Bary`): 2×16 B (`u[4], v[4]`).
/// - `vec3` (`WorldOrigin`, `WorldDir`, `ObjOrigin`, `ObjDir`): 3×16 B (`x[4], y[4], z[4]`).
/// - `vec3[3]` (`TriVerts`): 9×16 B (`v0.xyz, v1.xyz, v2.xyz`).
/// - `mat4x3` (`ObjToWorld`, `WorldToObject`): 12×16 B (4 columns × 3 rows in SPIR-V column-major!).
#[no_mangle]
pub unsafe extern "C" fn vrooom_ray_query_get_quad(
    rq_ptr: *const u8,
    prop: u32,
    committed4: *const u32,
    out_ptr: *mut u8,
    exec_mask: u32,
) {
    if rq_ptr.is_null() || out_ptr.is_null() {
        return;
    }
    let lanes = rq_ptr as *const RayQueryLane;
    let out_u32 = out_ptr as *mut u32;
    let out_f32 = out_ptr as *mut f32;

    for l in 0..4usize {
        let lane = &*lanes.add(l);
        let active = ((exec_mask >> l) & 1) != 0 && (lane.state_flags & RQ_STATE_INIT) != 0;
        if !active {
            match prop {
                RQ_PROP_WORLD_RAY_ORIGIN
                | RQ_PROP_WORLD_RAY_DIRECTION
                | RQ_PROP_OBJECT_RAY_ORIGIN
                | RQ_PROP_OBJECT_RAY_DIRECTION => {
                    *out_u32.add(l) = 0;
                    *out_u32.add(4 + l) = 0;
                    *out_u32.add(8 + l) = 0;
                }
                RQ_PROP_BARYCENTRICS => {
                    *out_u32.add(l) = 0;
                    *out_u32.add(4 + l) = 0;
                }
                RQ_PROP_OBJECT_TO_WORLD | RQ_PROP_WORLD_TO_OBJECT => {
                    for c in 0..12usize {
                        *out_u32.add(c * 4 + l) = 0;
                    }
                }
                RQ_PROP_TRIANGLE_VERTICES => {
                    for c in 0..9usize {
                        *out_u32.add(c * 4 + l) = 0;
                    }
                }
                _ => {
                    *out_u32.add(l) = 0;
                }
            }
            continue;
        }
        let comm = if committed4.is_null() {
            false
        } else {
            *committed4.add(l) != 0
        };
        let inst_raw = if comm {
            lane.comm_inst_ptr
        } else {
            lane.cand_inst_ptr
        };
        let inst_opt: Option<TlasInst> = if inst_raw == 0 {
            None
        } else {
            #[cfg(feature = "hardened")]
            let valid = crate::runtime::validate_device_addr_range(
                inst_raw,
                size_of::<TlasInst>() as u64,
            );
            #[cfg(not(feature = "hardened"))]
            let valid = true;
            if valid {
                Some(core::ptr::read_unaligned(inst_raw as *const TlasInst))
            } else {
                None
            }
        };

        match prop {
            RQ_PROP_RAY_T_MIN => {
                *out_f32.add(l) = lane.t_min;
            }
            RQ_PROP_RAY_FLAGS => {
                *out_u32.add(l) = lane.ray_flags;
            }
            RQ_PROP_WORLD_RAY_ORIGIN => {
                *out_f32.add(l) = lane.world_origin[0];
                *out_f32.add(4 + l) = lane.world_origin[1];
                *out_f32.add(8 + l) = lane.world_origin[2];
            }
            RQ_PROP_WORLD_RAY_DIRECTION => {
                *out_f32.add(l) = lane.world_dir[0];
                *out_f32.add(4 + l) = lane.world_dir[1];
                *out_f32.add(8 + l) = lane.world_dir[2];
            }
            RQ_PROP_INTERSECTION_TYPE => {
                *out_u32.add(l) = if comm { lane.comm_type } else { lane.cand_type };
            }
            RQ_PROP_INTERSECTION_T => {
                *out_f32.add(l) = if comm { lane.comm_t } else { lane.cand_t };
            }
            RQ_PROP_INSTANCE_CUSTOM_INDEX => {
                *out_u32.add(l) = inst_opt.map_or(0, |inst| inst.custom_index_and_mask & 0x00FF_FFFF);
            }
            RQ_PROP_INSTANCE_ID => {
                *out_u32.add(l) = inst_opt.map_or(0, |inst| inst.instance_id);
            }
            RQ_PROP_INSTANCE_SBT_OFFSET => {
                *out_u32.add(l) = inst_opt.map_or(0, |inst| inst.sbt_offset_and_flags & 0x00FF_FFFF);
            }
            RQ_PROP_GEOMETRY_INDEX => {
                *out_u32.add(l) = if comm {
                    lane.comm_geom_idx
                } else {
                    lane.cand_geom_idx
                };
            }
            RQ_PROP_PRIMITIVE_INDEX => {
                *out_u32.add(l) = if comm {
                    lane.comm_prim_idx
                } else {
                    lane.cand_prim_idx
                };
            }
            RQ_PROP_BARYCENTRICS => {
                let b = if comm { lane.comm_bary } else { lane.cand_bary };
                *out_f32.add(l) = b[0];
                *out_f32.add(4 + l) = b[1];
            }
            RQ_PROP_FRONT_FACE => {
                let ff = if comm {
                    lane.comm_front_face
                } else {
                    lane.cand_front_face
                };
                *out_u32.add(l) = if ff != 0 { u32::MAX } else { 0 };
            }
            RQ_PROP_CANDIDATE_AABB_OPAQUE => {
                *out_u32.add(l) = if lane.cand_aabb_opaque != 0 {
                    u32::MAX
                } else {
                    0
                };
            }
            RQ_PROP_OBJECT_RAY_ORIGIN => {
                let o = if comm {
                    lane.comm_obj_origin
                } else {
                    lane.cand_obj_origin
                };
                *out_f32.add(l) = o[0];
                *out_f32.add(4 + l) = o[1];
                *out_f32.add(8 + l) = o[2];
            }
            RQ_PROP_OBJECT_RAY_DIRECTION => {
                let d = if comm {
                    lane.comm_obj_dir
                } else {
                    lane.cand_obj_dir
                };
                *out_f32.add(l) = d[0];
                *out_f32.add(4 + l) = d[1];
                *out_f32.add(8 + l) = d[2];
            }
            RQ_PROP_OBJECT_TO_WORLD | RQ_PROP_WORLD_TO_OBJECT => {
                // GLSL `mat4x3` = 4 columns of `vec3` (row-major 3×4 matrix `m[row][col]`!).
                let m = match inst_opt {
                    None => [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                    ],
                    Some(inst) if prop == RQ_PROP_OBJECT_TO_WORLD => inst.obj_to_world,
                    Some(inst) => inst.world_to_obj,
                };
                for col in 0..4usize {
                    for row in 0..3usize {
                        *out_f32.add((col * 3 + row) * 4 + l) = m[row][col];
                    }
                }
            }
            RQ_PROP_TRIANGLE_VERTICES => {
                let (v0, v1, v2) = if comm {
                    (lane.comm_tri_v0, lane.comm_tri_v1, lane.comm_tri_v2)
                } else {
                    (lane.cand_tri_v0, lane.cand_tri_v1, lane.cand_tri_v2)
                };
                *out_f32.add(l) = v0[0];
                *out_f32.add(4 + l) = v0[1];
                *out_f32.add(8 + l) = v0[2];
                *out_f32.add(12 + l) = v1[0];
                *out_f32.add(16 + l) = v1[1];
                *out_f32.add(20 + l) = v1[2];
                *out_f32.add(24 + l) = v2[0];
                *out_f32.add(28 + l) = v2[1];
                *out_f32.add(32 + l) = v2[2];
            }
            _ => {}
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bvh2_blas_tlas_opaque_nonopaque_aabb_and_serialize() {
        // Two triangles at z=0 (opaque) and z=1 (non-opaque), plus one AABB at z=2.
        let verts: [[f32; 3]; 6] = [
            // Tri 0 (CCW facing +Z -> front face for ray going -Z):
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            // Tri 1 (same winding, at z=1.0):
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.0, 0.0, 1.0],
        ];
        let aabbs: [f32; 6] = [0.0, 0.0, 1.8, 1.0, 1.0, 2.2];

        let (blas_sz, _, _) = calc_build_sizes(false, 3);
        let mut blas_buf = vec![0u8; blas_sz as usize];
        let geoms = [
            BlasGeomInput::Triangles {
                geometry_index: 0,
                geometry_flags: GEOM_FLAG_OPAQUE,
                vertex_format: 106,
                vertex_data: verts.as_ptr() as u64,
                vertex_stride: 12,
                max_vertex: 6,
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
                max_vertex: 6,
                index_type: 1000165000,
                index_data: 0,
                transform_data: 0,
                primitive_count: 1,
                primitive_offset: 0,
                first_vertex: 3,
                transform_offset: 0,
            },
            BlasGeomInput::Aabbs {
                geometry_index: 2,
                geometry_flags: GEOM_FLAG_OPAQUE,
                data: aabbs.as_ptr() as u64,
                stride: 24,
                primitive_count: 1,
                primitive_offset: 0,
            },
        ];
        crate::runtime::register_as_range(blas_buf.as_ptr() as u64, blas_sz);
        unsafe {
            build_blas(blas_buf.as_mut_ptr(), blas_sz, 0, &geoms);
            finalize_as_aabb_flag(blas_buf.as_mut_ptr(), blas_sz);
        }

        // Translate instance by (+10, 0, 0).
        let raw_inst = VkAsInstanceRaw {
            transform: [
                [1.0, 0.0, 0.0, 10.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            custom_index_and_mask: 42 | (0xFF << 24),
            sbt_offset_and_flags: 7,
            acceleration_structure_reference: blas_buf.as_ptr() as u64,
        };
        let (tlas_sz, _, _) = calc_build_sizes(true, 1);
        let mut tlas_buf = vec![0u8; tlas_sz as usize];
        crate::runtime::register_as_range(tlas_buf.as_ptr() as u64, tlas_sz);
        let tgeoms = [TlasGeomInput {
            data: (&raw_inst as *const VkAsInstanceRaw) as u64,
            array_of_pointers: false,
            primitive_count: 1,
            primitive_offset: 0,
        }];
        crate::runtime::register_as_range(tlas_buf.as_ptr() as u64, tlas_sz);
        unsafe {
            build_tlas(tlas_buf.as_mut_ptr(), tlas_sz, 0, &tgeoms);
            finalize_as_aabb_flag(tlas_buf.as_mut_ptr(), tlas_sz);
        }

        // Test serialize/deserialize roundtrip.
        let ser_sz = unsafe { query_serialization_size(tlas_buf.as_ptr()) } as usize;
        let mut ser_buf = vec![0u8; ser_sz];
        let mut deser_buf = vec![0u8; tlas_sz as usize];
        unsafe {
            serialize_as(tlas_buf.as_ptr(), ser_buf.as_mut_ptr());
            assert!(is_version_compatible(ser_buf.as_ptr()));
            deserialize_as(ser_buf.as_ptr(), deser_buf.as_mut_ptr(), tlas_sz);
        }
        crate::runtime::unregister_as_range(tlas_buf.as_ptr() as u64);
        crate::runtime::register_as_range(deser_buf.as_ptr() as u64, tlas_sz);
        crate::runtime::register_device_memory_range(deser_buf.as_ptr() as u64, tlas_sz);

        // Shoot 4 lanes along -Z from (10.2, 0.8, 3.0) toward (10.2, 0.8, 0.0).
        let mut rq_mem = vec![0u8; RAY_QUERY_QUAD_BYTES];
        let args = RayQueryInitArgs {
            tlas: [deser_buf.as_ptr() as u64; 4],
            ray_flags: [
                RAY_FLAG_NONE,                          // lane 0: hits AABB(2.0), non-opaque tri(1.0), opaque tri(0.0)
                RAY_FLAG_OPAQUE | RAY_FLAG_SKIP_AABBS,  // lane 1: forces non-opaque tri opaque -> hits t=2.0 (z=1.0)
                RAY_FLAG_CULL_FRONT_FACING | RAY_FLAG_SKIP_AABBS, // lane 2: front-face culled -> miss!
                RAY_FLAG_NONE,                          // lane 3: masked out by exec_mask
            ],
            cull_mask: [0xFF; 4],
            origin_x: [10.2; 4],
            origin_y: [0.8; 4],
            origin_z: [3.0; 4],
            t_min: [0.001; 4],
            dir_x: [0.0; 4],
            dir_y: [0.0; 4],
            dir_z: [-1.0; 4],
            t_max: [10.0; 4],
        };
        unsafe {
            vrooom_ray_query_init_quad(rq_mem.as_mut_ptr(), &args, 0b0111);
            let mut saw_aabb = false;
            let mut saw_nonopaque = false;
            for _ in 0..8 {
                let m = vrooom_ray_query_proceed_quad(rq_mem.as_mut_ptr(), 0b0111);
                if m == 0 {
                    break;
                }
                // Only lane 0 should yield candidates!
                assert_eq!(m, 0b0001);
                let mut ctype = [0u32; 4];
                let comm_f = [0u32; 4];
                vrooom_ray_query_get_quad(
                    rq_mem.as_ptr(),
                    RQ_PROP_INTERSECTION_TYPE,
                    comm_f.as_ptr(),
                    ctype.as_mut_ptr() as *mut u8,
                    0b0111,
                );
                if ctype[0] == CANDIDATE_AABB {
                    saw_aabb = true;
                    // Reject procedural AABB (don't call generate) so traversal continues!
                } else if ctype[0] == CANDIDATE_TRIANGLE {
                    saw_nonopaque = true;
                    // Reject non-opaque tri so opaque tri at z=0.0 (t=3.0) wins!
                }
            }
            assert!(saw_aabb);
            assert!(saw_nonopaque);

            let comm_t = [1u32; 4];
            let mut hit_type = [0u32; 4];
            let mut hit_t = [0.0f32; 4];
            let mut custom_idx = [0u32; 4];
            let mut front_face = [0u32; 4];
            vrooom_ray_query_get_quad(
                rq_mem.as_ptr(),
                RQ_PROP_INTERSECTION_TYPE,
                comm_t.as_ptr(),
                hit_type.as_mut_ptr() as *mut u8,
                0b0111,
            );
            vrooom_ray_query_get_quad(
                rq_mem.as_ptr(),
                RQ_PROP_INTERSECTION_T,
                comm_t.as_ptr(),
                hit_t.as_mut_ptr() as *mut u8,
                0b0111,
            );
            vrooom_ray_query_get_quad(
                rq_mem.as_ptr(),
                RQ_PROP_INSTANCE_CUSTOM_INDEX,
                comm_t.as_ptr(),
                custom_idx.as_mut_ptr() as *mut u8,
                0b0111,
            );
            vrooom_ray_query_get_quad(
                rq_mem.as_ptr(),
                RQ_PROP_FRONT_FACE,
                comm_t.as_ptr(),
                front_face.as_mut_ptr() as *mut u8,
                0b0111,
            );

            // Lane 0: opaque triangle at z=0.0 -> t=3.0, custom_index=42, front_face=true!
            assert_eq!(hit_type[0], COMMITTED_TRIANGLE);
            assert!((hit_t[0] - 3.0).abs() < 1e-4);
            assert_eq!(custom_idx[0], 42);
            assert_eq!(front_face[0], u32::MAX);

            // Lane 1: RAY_FLAG_OPAQUE hits z=1.0 -> t=2.0!
            assert_eq!(hit_type[1], COMMITTED_TRIANGLE);
            assert!((hit_t[1] - 2.0).abs() < 1e-4);

            // Lane 2: front-face culled -> COMMITTED_NONE, t=t_max (10.0)!
            assert_eq!(hit_type[2], COMMITTED_NONE);
            assert!((hit_t[2] - 10.0).abs() < 1e-4);
        }
        crate::runtime::unregister_as_range(blas_buf.as_ptr() as u64);
        crate::runtime::unregister_as_range(deser_buf.as_ptr() as u64);
        crate::runtime::unregister_device_memory_range(deser_buf.as_ptr() as u64, tlas_sz);
    }

    #[test]
    fn rt_hardening_calc_sizes_no_wrap_and_deserialize_clears_bogus_blas_ptr() {
        // C1/C2/S5: calc_build_sizes must never wrap align_up_u64(u64::MAX, 64) to 0.
        let (as_sz, s1, s2) = calc_build_sizes(true, u64::MAX);
        assert!(as_sz > 0 && s1 > 0 && s2 > 0);

        // max_vertex == 0 must reject indices > 0 cleanly (using valid R32G32B32_SFLOAT = 106).
        let verts = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let (blas_sz, _, _) = calc_build_sizes(false, 1);
        let mut empty_blas_buf = vec![0u8; blas_sz as usize];
        let rejected_geoms = [BlasGeomInput::Triangles {
            geometry_index: 0,
            geometry_flags: GEOM_FLAG_OPAQUE,
            vertex_format: 106, // VK_FORMAT_R32G32B32_SFLOAT
            vertex_data: verts.as_ptr() as u64,
            vertex_stride: 12,
            max_vertex: 0,
            index_type: 1000165000, // VK_INDEX_TYPE_NONE_KHR
            index_data: 0,
            transform_data: 0,
            primitive_count: 1,
            primitive_offset: 0,
            first_vertex: 0,
            transform_offset: 0,
        }];
        unsafe {
            build_blas(empty_blas_buf.as_mut_ptr(), blas_sz, 0, &rejected_geoms);
            let hdr = core::ptr::read_unaligned(empty_blas_buf.as_ptr() as *const AsHeader);
            assert_eq!(hdr.prim_count, 0, "max_vertex==0 must reject vertices 1 and 2");
        }

        // Build a valid non-empty BLAS so the TLAS actually contains 1 live instance
        // (build_tlas skips empty BLASes, which would produce blas_count==0 / prim_count==0).
        let mut blas_buf = vec![0u8; blas_sz as usize];
        let valid_geoms = [BlasGeomInput::Triangles {
            geometry_index: 0,
            geometry_flags: GEOM_FLAG_OPAQUE,
            vertex_format: 106, // VK_FORMAT_R32G32B32_SFLOAT
            vertex_data: verts.as_ptr() as u64,
            vertex_stride: 12,
            max_vertex: 2,
            index_type: 1000165000, // VK_INDEX_TYPE_NONE_KHR
            index_data: 0,
            transform_data: 0,
            primitive_count: 1,
            primitive_offset: 0,
            first_vertex: 0,
            transform_offset: 0,
        }];
        unsafe {
            build_blas(blas_buf.as_mut_ptr(), blas_sz, 0, &valid_geoms);
            let hdr = core::ptr::read_unaligned(blas_buf.as_ptr() as *const AsHeader);
            assert_eq!(hdr.prim_count, 1, "valid BLAS must contain 1 triangle");
        }

        // deserialize_as_ext must zero out-of-range blas_ptr (not only u64::MAX).
        let (tlas_sz, _, _) = calc_build_sizes(true, 1);
        let mut tlas_buf = vec![0u8; tlas_sz as usize];
        let raw_inst = VkAsInstanceRaw {
            transform: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            custom_index_and_mask: 0xFF << 24,
            sbt_offset_and_flags: 0,
            acceleration_structure_reference: blas_buf.as_ptr() as u64,
        };
        let tgeoms = [TlasGeomInput {
            data: (&raw_inst as *const VkAsInstanceRaw) as u64,
            array_of_pointers: false,
            primitive_count: 1,
            primitive_offset: 0,
        }];
        crate::runtime::register_as_range(tlas_buf.as_ptr() as u64, tlas_sz);
        unsafe {
            build_tlas(tlas_buf.as_mut_ptr(), tlas_sz, 0, &tgeoms);
            let tlas_hdr = core::ptr::read_unaligned(tlas_buf.as_ptr() as *const AsHeader);
            assert_eq!(tlas_hdr.prim_count, 1, "TLAS must contain 1 live instance");
            assert_eq!(query_serialization_blas_pointers(tlas_buf.as_ptr()), 1);

            let ser_sz = query_serialization_size(tlas_buf.as_ptr()) as usize;
            let mut ser_buf = vec![0u8; ser_sz];
            serialize_as(tlas_buf.as_ptr(), ser_buf.as_mut_ptr());

            // Verify uncorrupted deserialization restores the BLAS pointer.
            let body_off = AS_SERIALIZED_HEADER_BYTES + 8;
            assert!(body_off + size_of::<AsHeader>() <= ser_buf.len());
            let hdr = core::ptr::read_unaligned(ser_buf.as_ptr().add(body_off) as *const AsHeader);
            assert_eq!(hdr.magic, AS_MAGIC_TLAS);
            assert_eq!(hdr.prim_count, 1);
            let inst_off = body_off + hdr.prims_offset as usize;
            assert!(inst_off + size_of::<TlasInst>() <= ser_buf.len());

            let mut deser_ok = vec![0u8; tlas_sz as usize];
            deserialize_as(ser_buf.as_ptr(), deser_ok.as_mut_ptr(), tlas_sz);
            let ok_inst = core::ptr::read_unaligned(
                deser_ok.as_ptr().add(hdr.prims_offset as usize) as *const TlasInst,
            );
            assert_eq!(ok_inst.blas_ptr, blas_buf.as_ptr() as u64);

            // Forge an out-of-range handle index (>= blas_count=1) inside the serialized TLAS body.
            let mut forged =
                core::ptr::read_unaligned(ser_buf.as_ptr().add(inst_off) as *const TlasInst);
            forged.blas_ptr = 0x0000_7FFF_1234_5678;
            core::ptr::write_unaligned(ser_buf.as_mut_ptr().add(inst_off) as *mut TlasInst, forged);

            let mut deser = vec![0u8; tlas_sz as usize];
            deserialize_as(ser_buf.as_ptr(), deser.as_mut_ptr(), tlas_sz);
            let out_inst = core::ptr::read_unaligned(
                deser.as_ptr().add(hdr.prims_offset as usize) as *const TlasInst,
            );
            assert_eq!(out_inst.blas_ptr, 0, "forged out-of-range blas_ptr must be zeroed");

            // Truncated dst_size must fail BEFORE copying raw TLAS bytes into dst_ptr.
            let trunc_sz = (hdr.prims_offset as usize + size_of::<TlasInst>() - 4) as u64;
            let mut deser_trunc = vec![0u8; trunc_sz as usize];
            deserialize_as(ser_buf.as_ptr(), deser_trunc.as_mut_ptr(), trunc_sz);
            assert!(
                deser_trunc.iter().all(|&b| b == 0),
                "truncated deserialize_as must leave dst buffer untouched"
            );

            // Overlapping in-place deserialize (`dst_ptr == src_ptr`) must snapshot the BLAS
            // handle table before `core::ptr::copy` so valid handles remap cleanly.
            let mut ser_valid = vec![0u8; ser_sz];
            serialize_as_bounded(
                tlas_buf.as_ptr(),
                tlas_sz,
                ser_valid.as_mut_ptr(),
                ser_sz as u64,
            );
            deserialize_as(ser_valid.as_ptr(), ser_valid.as_mut_ptr(), ser_sz as u64);
            let out_inplace = core::ptr::read_unaligned(
                ser_valid.as_ptr().add(hdr.prims_offset as usize) as *const TlasInst,
            );
            assert_eq!(
                out_inplace.blas_ptr,
                blas_buf.as_ptr() as u64,
                "overlapping in-place deserialize_as must preserve BLAS handle remapping"
            );

            // Crafted TLAS with `prims_offset < size_of::<AsHeader>()` must be rejected
            // without corrupting the destination buffer.
            let mut ser_bad_off = vec![0u8; ser_sz];
            serialize_as_bounded(
                tlas_buf.as_ptr(),
                tlas_sz,
                ser_bad_off.as_mut_ptr(),
                ser_sz as u64,
            );
            let mut bad_hdr =
                core::ptr::read_unaligned(ser_bad_off.as_ptr().add(body_off) as *const AsHeader);
            bad_hdr.prims_offset = 0;
            core::ptr::write_unaligned(ser_bad_off.as_mut_ptr().add(body_off) as *mut AsHeader, bad_hdr);
            let mut deser_bad_off = vec![0u8; tlas_sz as usize];
            deserialize_as(ser_bad_off.as_ptr(), deser_bad_off.as_mut_ptr(), tlas_sz);
            assert!(
                deser_bad_off.iter().all(|&b| b == 0),
                "prims_offset < size_of::<AsHeader>() must be rejected before copy"
            );

            // finalize_as_aabb_flag must enforce dst_size in all builds (default + hardened).
            let mut tiny = [0xA5u8; 16];
            finalize_as_aabb_flag(tiny.as_mut_ptr(), tiny.len() as u64);
            assert!(tiny.iter().all(|&b| b == 0xA5));
        }
        crate::runtime::unregister_as_range(tlas_buf.as_ptr() as u64);
    }

    #[cfg(feature = "hardened")]
    #[test]
    fn hardened_rejects_unregistered_as_ptr() {
        let mut rq_mem = vec![0u8; RAY_QUERY_QUAD_BYTES];
        let args = RayQueryInitArgs {
            tlas: [0xDEAD_BEEF_0000u64; 4],
            ray_flags: [RAY_FLAG_OPAQUE | RAY_FLAG_SKIP_AABBS, RAY_FLAG_NONE, 0, 0],
            cull_mask: [0xFF; 4],
            origin_x: [0.0; 4],
            origin_y: [0.0; 4],
            origin_z: [1.0; 4],
            t_min: [0.001; 4],
            dir_x: [0.0; 4],
            dir_y: [0.0; 4],
            dir_z: [-1.0; 4],
            t_max: [10.0; 4],
        };
        unsafe {
            vrooom_ray_query_init_quad(rq_mem.as_mut_ptr(), &args, 0b0011);
            let m = vrooom_ray_query_proceed_quad(rq_mem.as_mut_ptr(), 0b0011);
            assert_eq!(m, 0);
        }
    }

    #[test]
    fn invert_singular_transform_and_watertight_aabb_zero_dir() {
        // Singular 3x4 transform (zero determinant) must return None instead of Inf/NaN.
        let singular = [[0.0f32; 4]; 3];
        assert!(invert_affine_3x4(&singular).is_none());

        // Axis-aligned ray with +0.0 and -0.0 components hitting an AABB face must succeed.
        let bmin = [0.0, 0.0, 1.0];
        let bmax = [2.0, 2.0, 3.0];
        let inv_pos = safe_inv_dir([0.0, -0.0, 1.0]);
        let t_hit = intersect_aabb(bmin, bmax, [0.0, 2.0, 0.0], inv_pos, 0.0, 10.0);
        assert!((t_hit - 1.0).abs() < 1e-5, "expected face hit at t=1.0, got {t_hit}");

        // Axis-aligned ray outside X slab must miss cleanly.
        let t_miss = intersect_aabb(bmin, bmax, [-0.01, 1.0, 0.0], inv_pos, 0.0, 10.0);
        assert_eq!(t_miss, f32::INFINITY);

        // Ray with t_max == +Inf must still intersect AABB cleanly.
        let t_inf = intersect_aabb(bmin, bmax, [0.5, 1.0, 0.0], inv_pos, 0.0, f32::INFINITY);
        assert!((t_inf - 1.0).abs() < 1e-5, "expected +Inf t_max hit at t=1.0, got {t_inf}");
    }

    #[test]
    fn opaque_fastpath_bails_when_blas_rebuilt_in_place_with_aabbs() {
        let verts: [[f32; 3]; 3] = [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let aabbs: [[f32; 6]; 1] = [[-1.0, -1.0, -0.5, 1.0, 1.0, 0.5]];
        let (blas_sz, _, _) = calc_build_sizes(false, 2);
        let (tlas_sz, _, _) = calc_build_sizes(true, 1);
        let mut blas_buf = vec![0u8; blas_sz as usize];
        let mut tlas_buf = vec![0u8; tlas_sz as usize];

        // 1. Build triangle-only BLAS + TLAS (so TLAS AS_INTERNAL_FLAG_HAS_AABBS == 0).
        let tri_geoms = [BlasGeomInput::Triangles {
            geometry_index: 0,
            geometry_flags: GEOM_FLAG_OPAQUE,
            vertex_format: 106,
            vertex_data: verts.as_ptr() as u64,
            vertex_stride: 12,
            max_vertex: 2,
            index_type: 1000165000,
            index_data: 0,
            transform_data: 0,
            primitive_count: 1,
            primitive_offset: 0,
            first_vertex: 0,
            transform_offset: 0,
        }];
        crate::runtime::register_as_range(blas_buf.as_ptr() as u64, blas_sz);
        crate::runtime::register_as_range(tlas_buf.as_ptr() as u64, tlas_sz);
        let raw_inst = VkAsInstanceRaw {
            transform: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            custom_index_and_mask: 0xFF << 24,
            sbt_offset_and_flags: 0,
            acceleration_structure_reference: blas_buf.as_ptr() as u64,
        };
        let tgeoms = [TlasGeomInput {
            data: (&raw_inst as *const VkAsInstanceRaw) as u64,
            array_of_pointers: false,
            primitive_count: 1,
            primitive_offset: 0,
        }];
        unsafe {
            build_blas(blas_buf.as_mut_ptr(), blas_sz, 0, &tri_geoms);
            finalize_as_aabb_flag(blas_buf.as_mut_ptr(), blas_sz);
            build_tlas(tlas_buf.as_mut_ptr(), tlas_sz, 0, &tgeoms);
            finalize_as_aabb_flag(tlas_buf.as_mut_ptr(), tlas_sz);

            // 2. Rebuild the BLAS in place with an AABB geometry without rebuilding the TLAS.
            let aabb_geoms = [BlasGeomInput::Aabbs {
                geometry_index: 0,
                geometry_flags: GEOM_FLAG_OPAQUE,
                data: aabbs.as_ptr() as u64,
                stride: 24,
                primitive_count: 1,
                primitive_offset: 0,
            }];
            build_blas(blas_buf.as_mut_ptr(), blas_sz, 0, &aabb_geoms);
            finalize_as_aabb_flag(blas_buf.as_mut_ptr(), blas_sz);

            // 3. RAY_FLAG_OPAQUE (without SKIP_AABBS) must bail out of traverse_opaque_only
            //    and yield the procedural AABB candidate.
            let mut rq_mem = vec![0u8; RAY_QUERY_QUAD_BYTES];
            let args = RayQueryInitArgs {
                tlas: [tlas_buf.as_ptr() as u64; 4],
                ray_flags: [RAY_FLAG_OPAQUE; 4],
                cull_mask: [0xFF; 4],
                origin_x: [0.0; 4],
                origin_y: [0.0; 4],
                origin_z: [2.0; 4],
                t_min: [0.001; 4],
                dir_x: [0.0; 4],
                dir_y: [0.0; 4],
                dir_z: [-1.0; 4],
                t_max: [10.0; 4],
            };
            vrooom_ray_query_init_quad(rq_mem.as_mut_ptr(), &args, 0b0001);
            let proceed = vrooom_ray_query_proceed_quad(rq_mem.as_mut_ptr(), 0b0001);
            assert_eq!(proceed & 1, 1, "expected procedural AABB candidate after bailout");
            let lane = &*(rq_mem.as_ptr() as *const RayQueryLane);
            assert_eq!(lane.cand_type, CANDIDATE_AABB);
        }
        crate::runtime::unregister_as_range(tlas_buf.as_ptr() as u64);
        crate::runtime::unregister_as_range(blas_buf.as_ptr() as u64);
    }

    #[test]
    fn finalize_as_aabb_flag_zero_prims_huge_offset_safe() {
        for magic in [AS_MAGIC_BLAS, AS_MAGIC_TLAS] {
            let mut hdr = AsHeader {
                magic,
                version: AS_FORMAT_VERSION,
                build_flags: AS_INTERNAL_FLAG_HAS_AABBS,
                prim_count: 0,
                prims_offset: 0x7FFF_0000,
                used_bytes: size_of::<AsHeader>() as u64,
                ..AsHeader::default()
            };
            let addr = (&mut hdr as *mut AsHeader) as u64;
            let sz = size_of::<AsHeader>() as u64;
            crate::runtime::register_as_range(addr, sz);
            unsafe {
                finalize_as_aabb_flag(addr as *mut u8, sz);
            }
            crate::runtime::unregister_as_range(addr);
            assert_eq!(
                hdr.build_flags & AS_INTERNAL_FLAG_HAS_AABBS,
                0,
                "zero-prim AS with huge prims_offset must safely clear HAS_AABBS"
            );
        }
    }

    #[test]
    fn query_compacted_size_bounded_handles_short_and_valid_buffers() {
        let short_buf = [0u8; 4];
        unsafe {
            assert_eq!(query_compacted_size_bounded(core::ptr::null(), 4096), 0);
            assert_eq!(
                query_compacted_size_bounded(short_buf.as_ptr(), short_buf.len() as u64),
                0
            );
        }

        let hdr = AsHeader {
            magic: AS_MAGIC_BLAS,
            version: AS_FORMAT_VERSION,
            used_bytes: 512,
            ..AsHeader::default()
        };
        let ptr = (&hdr as *const AsHeader) as *const u8;
        let hdr_sz = size_of::<AsHeader>() as u64;
        // Unregistered pointer under hardened must fail closed (0 / header-only).
        #[cfg(feature = "hardened")]
        unsafe {
            assert_eq!(query_compacted_size_bounded(ptr, 1024), 0);
            assert_eq!(
                query_serialization_size_bounded(ptr, 1024),
                AS_SERIALIZED_HEADER_BYTES as u64
            );
            assert_eq!(query_serialization_blas_pointers_bounded(ptr, 1024), 0);
            let mut dst = [0xCCu8; 256];
            copy_as_bounded(ptr, 1024, dst.as_mut_ptr(), 256);
            assert!(dst.iter().all(|&b| b == 0xCC));
        }
        crate::runtime::register_as_range(ptr as u64, 1024);
        unsafe {
            assert_eq!(query_compacted_size_bounded(ptr, 1024), 512);
            assert_eq!(query_compacted_size_bounded(ptr, hdr_sz), hdr_sz);
            assert_eq!(query_compacted_size_bounded(ptr, hdr_sz - 1), 0);
            assert_eq!(query_compacted_size_bounded(ptr, u64::MAX), 512);
        }
        crate::runtime::unregister_as_range(ptr as u64);

        // `used_bytes < hdr_sz` clamps up to `hdr_sz`; `reg_sz < max_bytes` clamps down to `reg_sz`.
        let small_used = AsHeader {
            magic: AS_MAGIC_BLAS,
            version: AS_FORMAT_VERSION,
            used_bytes: 4,
            ..AsHeader::default()
        };
        let sp = (&small_used as *const AsHeader) as *const u8;
        crate::runtime::register_as_range(sp as u64, hdr_sz);
        unsafe {
            assert_eq!(query_compacted_size_bounded(sp, 4096), hdr_sz);
        }
        crate::runtime::unregister_as_range(sp as u64);

        #[cfg(feature = "hardened")]
        {
            // Independently verify `reg_sz < max_bytes` clamps down to `reg_sz` (when `used_bytes > reg_sz`).
            let reg_clamp = hdr_sz + 16;
            crate::runtime::register_as_range(ptr as u64, reg_clamp);
            unsafe {
                assert_eq!(query_compacted_size_bounded(ptr, 4096), reg_clamp);
            }
            crate::runtime::unregister_as_range(ptr as u64);
        }

        // Overlapping `src_ptr`/`dst_ptr` in `serialize_as_bounded` must be a safe no-op.
        let mut overlap_buf = vec![0x33u8; 512];
        unsafe {
            core::ptr::write_unaligned(overlap_buf.as_mut_ptr() as *mut AsHeader, hdr);
        }
        let snap = overlap_buf.clone();
        crate::runtime::register_as_range(overlap_buf.as_ptr() as u64, 512);
        unsafe {
            serialize_as_bounded(
                overlap_buf.as_ptr(),
                512,
                overlap_buf.as_mut_ptr(),
                512,
            );
        }
        crate::runtime::unregister_as_range(overlap_buf.as_ptr() as u64);
        assert_eq!(
            overlap_buf, snap,
            "overlapping serialize_as_bounded must not clobber source header"
        );

        // Unregistered dst_ptr in copy_as_bounded must be rejected under hardened.
        #[cfg(feature = "hardened")]
        {
            let src = vec![0u8; 256];
            let mut dst = vec![0x5Au8; 256];
            unsafe {
                core::ptr::write_unaligned(src.as_ptr() as *mut AsHeader, hdr);
            }
            crate::runtime::register_as_range(src.as_ptr() as u64, 256);
            unsafe {
                copy_as_bounded(src.as_ptr(), 256, dst.as_mut_ptr(), 256);
            }
            crate::runtime::unregister_as_range(src.as_ptr() as u64);
            assert!(
                dst.iter().all(|&b| b == 0x5A),
                "unregistered copy_as_bounded dst must not be written"
            );
        }
    }
}
