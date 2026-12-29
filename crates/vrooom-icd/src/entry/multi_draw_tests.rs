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

//! Unit tests for `VK_EXT_multi_draw`: what is advertised, and how `cmd_record.rs` turns a
//! draw array into tokens. The invalid usage tested here must stay harmless in this driver;
//! `tests/multi_draw_smoke.c` keeps to valid usage because it also runs on other drivers.

use super::*;
use vrooom_cmd::{interpret_chunk, TokenPacket, TokenSink};

const FIRST_INSTANCE: u32 = 3;
const INFO: u32 = 8;
const INDEXED_INFO: u32 = 12;

/// Bytes that end at an unmapped page, so that reading past the last one faults.
struct Guarded {
    map: *mut libc::c_void,
    map_len: usize,
    data: *const u8,
}

impl Guarded {
    fn new(bytes: &[u8]) -> Self {
        unsafe {
            let page = libc::sysconf(libc::_SC_PAGESIZE) as usize;
            let used = bytes.len().next_multiple_of(page);
            let map_len = used + page;
            let map = libc::mmap(
                core::ptr::null_mut(),
                map_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            assert_ne!(map, libc::MAP_FAILED);
            let guard = map.cast::<u8>().add(used);
            assert_eq!(libc::mprotect(guard.cast(), page, libc::PROT_NONE), 0);
            let data = guard.sub(bytes.len());
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), data, bytes.len());
            Self { map, map_len, data }
        }
    }
}

impl Drop for Guarded {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.map, self.map_len) };
    }
}

fn nth(i: u32) -> CmdMultiDrawEntry {
    CmdMultiDrawEntry {
        first: 1000 + i,
        count: 1 + i % 7,
        vertex_offset: -5 - i as i32,
    }
}

/// `count` info structs of `info_size` bytes, `stride` apart, ending at an unmapped page.
fn infos(count: u32, stride: u32, info_size: u32) -> Guarded {
    let (stride, info_size) = (stride as usize, info_size as usize);
    let mut bytes = vec![0xee; (count as usize - 1) * stride + info_size];
    for i in 0..count {
        let e = nth(i);
        let info = [e.first, e.count, e.vertex_offset as u32].map(u32::to_ne_bytes);
        bytes[i as usize * stride..][..info_size].copy_from_slice(&info.concat()[..info_size]);
    }
    Guarded::new(&bytes)
}

#[derive(Default)]
struct Recorded {
    /// `(first_draw_index, draw_count)` of each token.
    tokens: Vec<(u32, u32)>,
    draws: Vec<(u32, CmdMultiDrawEntry)>,
    indexed: bool,
}

impl TokenSink for Recorded {
    fn on_token(&mut self, opcode: CmdOpcode, packet: TokenPacket<'_>) {
        assert_eq!(opcode == CmdOpcode::DrawMultiIndexedEXT, self.indexed);
        assert!(self.indexed || opcode == CmdOpcode::DrawMultiEXT);
        let p: CmdDrawMultiPayload = unsafe { packet.read_pod().unwrap() };
        assert_eq!((p.instance_count, p.first_instance), (2, FIRST_INSTANCE));
        self.tokens.push((p.first_draw_index, p.draw_count));
        let tail = &packet.payload[core::mem::size_of::<CmdDrawMultiPayload>()..];
        self.draws.extend(p.entries(tail));
    }
}

fn command_buffer() -> VrooomCommandBuffer {
    VrooomCommandBuffer {
        header: DispatchableHeader::new(),
        device: core::ptr::null_mut(),
        pool_handle: GenHandle(0),
        level: sys::VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        recording: true,
        last_submit_seq: core::sync::atomic::AtomicU64::new(0),
        tokens: TokenChunk::new_with_dispatch(
            &crate::device::CP_DISPATCH_TABLE,
            crate::device::CP_END_SLAB_FN,
        ),
        as_jobs: Vec::new(),
        kept_push_layouts: Vec::new(),
        secondary_snapshot: None,
        kept_secondaries: Vec::new(),
    }
}

fn record(draw_count: u32, infos: *const u8, instances: u32, stride: u32) -> Recorded {
    let mut cb = command_buffer();
    unsafe {
        VrooomDriver::cmd_draw_multi_ext(
            core::ptr::from_mut(&mut cb).cast(),
            draw_count,
            infos.cast(),
            instances,
            FIRST_INSTANCE,
            stride,
        );
    }
    let mut out = Recorded::default();
    interpret_chunk(&cb.tokens, &mut out);
    assert!(!cb.tokens.oom_or_overflow);
    out
}

fn record_indexed(
    draw_count: u32,
    infos: *const u8,
    instances: u32,
    stride: u32,
    vertex_offset: Option<&i32>,
) -> Recorded {
    let mut cb = command_buffer();
    unsafe {
        VrooomDriver::cmd_draw_multi_indexed_ext(
            core::ptr::from_mut(&mut cb).cast(),
            draw_count,
            infos.cast(),
            instances,
            FIRST_INSTANCE,
            stride,
            vertex_offset.map_or(core::ptr::null(), core::ptr::from_ref),
        );
    }
    let mut out = Recorded {
        indexed: true,
        ..Default::default()
    };
    interpret_chunk(&cb.tokens, &mut out);
    assert!(!cb.tokens.oom_or_overflow);
    out
}

/// The draws of an `infos` array, with every `vertex_offset` replaced by `shared` if given.
fn expected(count: u32, shared: Option<i32>) -> Vec<(u32, CmdMultiDrawEntry)> {
    (0..count)
        .map(|i| {
            let mut e = nth(i);
            e.vertex_offset = shared.unwrap_or(e.vertex_offset);
            (i, e)
        })
        .collect()
}

#[test]
fn advertised_with_the_limit_the_recorder_applies() {
    assert!(DEVICE_EXTENSIONS.contains(&"VK_EXT_multi_draw"));

    let mut feat: sys::VkPhysicalDeviceMultiDrawFeaturesEXT = unsafe { core::mem::zeroed() };
    feat.sType = sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT;
    let end = unsafe { fill_feature_struct_node(core::ptr::from_mut(&mut feat).cast()) };
    assert!(end.is_some());
    assert_eq!(feat.multiDraw, sys::VK_TRUE);

    let mut pd = VrooomPhysicalDevice {
        header: DispatchableHeader::new(),
        instance: core::ptr::null_mut(),
        wave_width: WaveWidth::from_env(),
        device_type: sys::VK_PHYSICAL_DEVICE_TYPE_CPU,
    };
    let mut multi: sys::VkPhysicalDeviceMultiDrawPropertiesEXT = unsafe { core::mem::zeroed() };
    multi.sType = sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_PROPERTIES_EXT;
    let mut props: sys::VkPhysicalDeviceProperties2 = unsafe { core::mem::zeroed() };
    props.sType = sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props.pNext = core::ptr::from_mut(&mut multi).cast();
    unsafe {
        VrooomDriver::get_physical_device_properties2(
            core::ptr::from_mut(&mut pd).cast(),
            &mut props,
        );
    }
    // The compat layer repeats this number in C; tests/feature_coherence_smoke.c compares them.
    assert_eq!(multi.maxMultiDrawCount, 2048);
    assert_eq!(multi.maxMultiDrawCount, MAX_MULTI_DRAW_COUNT);
}

#[test]
fn entry_points_need_the_extension() {
    let mut dev = VrooomDevice::create(core::ptr::null());
    let found = |dev: &mut VrooomDevice| {
        [c"vkCmdDrawMultiEXT", c"vkCmdDrawMultiIndexedEXT"].map(|name| {
            let dev = core::ptr::from_mut(dev).cast();
            unsafe { VrooomDriver::get_device_proc_addr(dev, name.as_ptr()) }.is_some()
        })
    };
    assert_eq!(found(&mut dev), [false; 2]);
    dev.enabled_extensions
        .insert("VK_EXT_multi_draw".to_owned());
    assert_eq!(found(&mut dev), [true; 2]);
}

#[test]
fn splits_into_tokens_of_1024_draws() {
    for (count, tokens) in [
        (1, &[(0, 1)][..]),
        (1023, &[(0, 1023)]),
        (1024, &[(0, 1024)]),
        (1025, &[(0, 1024), (1024, 1)]),
        (2048, &[(0, 1024), (1024, 1024)]),
    ] {
        let array = infos(count, INFO, INFO);
        let got = record(count, array.data, 2, INFO);
        assert_eq!(got.tokens, tokens);
        assert_eq!(got.draws, expected(count, Some(0)));

        let array = infos(count, INDEXED_INFO, INDEXED_INFO);
        let got = record_indexed(count, array.data, 2, INDEXED_INFO, None);
        assert_eq!(got.tokens, tokens);
        assert_eq!(got.draws, expected(count, None));
    }
}

/// `drawCount` above the limit (VUID 04934 and 04939) must not record without bound.
#[test]
fn draw_count_is_cut_to_the_limit() {
    let array = infos(MAX_MULTI_DRAW_COUNT + 1, INFO, INFO);
    let got = record(MAX_MULTI_DRAW_COUNT + 1, array.data, 2, INFO);
    assert_eq!(got.tokens, [(0, 1024), (1024, 1024)]);
    assert_eq!(got.draws, expected(MAX_MULTI_DRAW_COUNT, Some(0)));

    // A zero stride never leaves the array, so nothing else would stop this loop.
    let one = infos(1, INDEXED_INFO, INDEXED_INFO);
    let got = record_indexed(10_000, one.data, 2, 0, None);
    assert_eq!(got.tokens, [(0, 1024), (1024, 1024)]);
}

#[test]
fn zero_instances_or_draws_record_nothing() {
    let array = infos(5, INDEXED_INFO, INDEXED_INFO);
    for (draws, instances) in [(5, 0), (0, 2), (0, 0)] {
        let got = record(draws, array.data, instances, INDEXED_INFO);
        assert!(
            got.tokens.is_empty(),
            "{draws} draws, {instances} instances"
        );
        let got = record_indexed(draws, array.data, instances, INDEXED_INFO, None);
        assert!(
            got.tokens.is_empty(),
            "{draws} draws, {instances} instances"
        );
    }
}

#[test]
fn null_arrays_and_command_buffers_are_ignored() {
    let null = core::ptr::null();
    assert!(record(3, null, 2, INFO).tokens.is_empty());
    assert!(record_indexed(3, null, 2, INDEXED_INFO, Some(&1))
        .tokens
        .is_empty());
    let array = infos(1, INFO, INFO);
    unsafe {
        let cb = core::ptr::null_mut();
        VrooomDriver::cmd_draw_multi_ext(cb, 1, array.data.cast(), 1, 0, INFO);
    }
}

/// A stride of 0 or one that is no multiple of 4 is invalid for several draws (VUID 09628 and
/// 09629). An odd stride also misaligns the structs.
#[test]
fn any_stride_is_read_as_bytes() {
    for stride in [9, 13, 20] {
        let array = infos(5, stride, INFO);
        let got = record(5, array.data, 2, stride);
        assert_eq!(got.draws, expected(5, Some(0)), "stride {stride}");
    }
    for stride in [13, 20] {
        let array = infos(5, stride, INDEXED_INFO);
        let got = record_indexed(5, array.data, 2, stride, None);
        assert_eq!(got.draws, expected(5, None), "stride {stride}");
    }
    let one = infos(1, INFO, INFO);
    let got = record(1500, one.data, 2, 0);
    assert_eq!(got.tokens, [(0, 1024), (1024, 476)]);
    let first = CmdMultiDrawEntry {
        vertex_offset: 0,
        ..nth(0)
    };
    assert!(got.draws.iter().map(|d| d.1).eq([first; 1500]));
}

/// The second array is packed without the `vertexOffset` member (invalid, VUID 09629): reading
/// that member of the last element would fault.
#[test]
fn shared_vertex_offset_replaces_the_elements_own() {
    for stride in [INDEXED_INFO, INFO] {
        let array = infos(1500, stride, stride);
        let got = record_indexed(1500, array.data, 2, stride, Some(&-77));
        assert_eq!(got.draws, expected(1500, Some(-77)), "stride {stride}");
    }
}

#[test]
fn span_rejects_arrays_no_allocation_can_hold() {
    assert_eq!(multi_draw_span(0, 8, 8), Some(8));
    assert_eq!(multi_draw_span(1, u32::MAX, 12), Some(12));
    assert_eq!(multi_draw_span(3, 20, 12), Some(52));
    assert_eq!(multi_draw_span(u32::MAX, 0, 8), Some(8));
    assert_eq!(multi_draw_span(u32::MAX, u32::MAX, 8), None);
    // The largest span the recorder can ask for (fits only on 64-bit targets).
    let max = usize::try_from(u64::from(MAX_MULTI_DRAW_COUNT - 1) * u64::from(u32::MAX) + 12).ok();
    assert_eq!(multi_draw_span(MAX_MULTI_DRAW_COUNT, u32::MAX, 12), max);
}
