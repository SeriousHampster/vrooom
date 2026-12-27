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

//! Optional zero-dependency Perfetto tracing (`--features perfetto`):
//! - Lock-free `.pftrace` binary trace file writer (`VROOOM_TRACE_FILE`)
//! - Live system `traced` producer IPC + SharedMemoryABI v1 client (`track_event` and
//!   `gpu.renderstages` data sources on Android, ChromeOS, and Linux)
//! - Android `atrace` (`ATRACE_TAG_GRAPHICS`) bridge
//!
//! When compiled without `--features perfetto`, every entry point collapses to a
//! zero-sized no-op with zero runtime cost.
//!
//! ## Sections
//! - Public tracing API (`Scope`, `Category`, `scope_frame`, `scope_tile`, `scope_all`, `record_span`,
//!   `begin_debug_label`, `flush_current_thread`)
//! - Zero-dependency protobuf wire encoder & `.pftrace` standalone ring/file writer
//! - `GpuRenderStageEvent` / `TrackDescriptor` interning & ELF `.fini_array` safe flush
//! - Unix `traced` producer IPC client (`SharedMemoryABI` v1) & Android `atrace` bridge
//!
//! When compiled with `--features perfetto`:
//! - `VROOOM_TRACE_FILE=/path/to/trace.pftrace` enables standalone `.pftrace` recording.
//! - `VROOOM_TRACE_LEVEL=off|frame|tile|all` (aliases `0`/`coarse`/`verbose`) controls trace
//!   granularity (default: `tile`; also caps `track_event` system sessions if explicitly set):
//!   - `off`: disables tracing.
//!   - `frame`: API submits, presents, shader compiles, render passes, clears, resolves,
//!     compute dispatches, barriers, and native `GpuRenderStageEvent` tracks.
//!   - `tile`: adds per-worker `SuperTile`, `ParGeom`, `TransferBand`, `ComputeWG`, and CP `Draw` spans.
//!   - `all`: adds worker spin/sleep spans.
//! - `VROOOM_TRACE_MAX_MB=<N>` caps standalone `.pftrace` output size (default: `256` MiB).
//! - `VROOOM_PERFETTO_SYSTEM=1|0` controls automatic connection to the system Perfetto
//!   `traced` daemon (default: `1` on Unix; honors `PERFETTO_PRODUCER_SOCK_NAME`, then
//!   `/dev/socket/traced_producer` on Android, `/run/perfetto/traced-producer.sock` on
//!   ChromeOS/Linux, or `/tmp/perfetto-producer`).
//! - Hot-path recording pushes 40-byte POD records into a thread-local buffer with zero
//!   locks, zero allocations, and zero protobuf encoding; a dedicated `VROOOM-Trace`
//!   coordinator thread encodes standard Perfetto `TracePacket` protobufs and dispatches
//!   them to the file sink and/or `traced` SharedMemoryBuffer.

/// Static trace categories (interned once at sequence start).
#[allow(dead_code)]
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Category {
    Api = 1,
    Cp = 2,
    Worker = 3,
    Gpu = 4,
    Jit = 5,
}

/// Static trace event / span names (interned once at sequence start -> zero string allocs).
#[allow(dead_code)]
#[repr(u16)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum EventName {
    QueueSubmit = 1,
    QueuePresent = 2,
    PresentSemWait = 3,
    PresentWsi = 4,
    FenceWait = 5,
    DeviceWaitIdle = 6,
    CompileGraphicsPipeline = 7,
    CompileComputePipeline = 8,
    SubmitExec = 9,
    BeginRenderPass = 10,
    BeginRendering = 11,
    EndRenderPass = 12,
    Draw = 13,
    ParGeomDispatch = 14,
    WaitBarrier = 15,
    WaitEndRp = 16,
    ResolveSubpass = 17,
    FastClearResolve = 18,
    ClearAttachments = 19,
    ComputeDispatch = 20,
    TransferCmd = 21,
    SuperTile = 22,
    ComputeWg = 23,
    ParGeomShard = 24,
    TransferBand = 25,
    WorkerSleep = 26,
    FlushScreenCache = 27,
    CopyImageBuffer = 28,
    BlitImage = 29,
}

/// Native Perfetto `GpuRenderStageEvent` stages (`gpu.renderstages`).
#[allow(dead_code)]
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GpuStage {
    RenderPass = 1,
    Compute = 2,
    Clear = 3,
    Resolve = 4,
    Transfer = 5,
}

/// Hardware queue IDs for `GpuRenderStageEvent`.
#[allow(dead_code)]
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GpuQueue {
    Graphics = 1,
    Compute = 2,
    Transfer = 3,
}

/// Counter tracks emitted in the Perfetto trace.
#[allow(dead_code)]
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CounterKind {
    FreeBinBlocks = 1,
    FreeTriSlots = 2,
    ActiveWorkers = 3,
    DrawsInRp = 4,
}

/// Trace verbosity level (`VROOOM_TRACE_LEVEL`).
#[allow(dead_code)]
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TraceLevel {
    Off = 0,
    Frame = 1,
    Tile = 2,
    All = 3,
}

#[cfg(not(feature = "perfetto"))]
#[allow(dead_code)]
mod imp {
    use super::*;

    pub struct Scope;

    #[inline(always)]
    pub fn init() {}
    #[inline(always)]
    pub fn register_thread(_name: &str, _rank: i32) {}
    #[inline(always)]
    pub fn enabled() -> bool {
        false
    }
    #[inline(always)]
    pub fn level_enabled(_lvl: TraceLevel) -> bool {
        false
    }
    #[inline(always)]
    pub fn gpu_stages_enabled() -> bool {
        false
    }
    #[inline(always)]
    pub fn now_ns() -> u64 {
        0
    }
    #[inline(always)]
    pub fn next_flow_id() -> u64 {
        0
    }
    #[inline(always)]
    pub fn scope_frame(_cat: Category, _name: EventName) -> Scope {
        Scope
    }
    #[inline(always)]
    pub fn scope_frame_args(_cat: Category, _name: EventName, _a0: u64, _a1: u64) -> Scope {
        Scope
    }
    #[inline(always)]
    pub fn scope_frame_flow(
        _cat: Category,
        _name: EventName,
        _flow_id: u64,
        _terminating: bool,
    ) -> Scope {
        Scope
    }
    #[inline(always)]
    pub fn scope_tile(_cat: Category, _name: EventName, _a0: u64, _a1: u64) -> Scope {
        Scope
    }
    #[inline(always)]
    pub fn scope_all(_cat: Category, _name: EventName) -> Scope {
        Scope
    }
    #[inline(always)]
    pub fn record_span(
        _lvl: TraceLevel,
        _cat: Category,
        _name: EventName,
        _start_ns: u64,
        _end_ns: u64,
        _a0: u64,
        _a1: u64,
    ) {
    }
    #[inline(always)]
    pub fn record_gpu_stage(
        _queue: GpuQueue,
        _stage: GpuStage,
        _start_ns: u64,
        _end_ns: u64,
        _context: u64,
        _submission_id: u32,
        _rp_handle: u64,
    ) {
    }
    #[inline(always)]
    pub fn record_counter(_kind: CounterKind, _value: i64) {}
    #[inline(always)]
    pub fn begin_debug_label(_cat: Category, _name: &str) {}
    #[inline(always)]
    pub fn end_debug_label(_cat: Category) {}
    #[inline(always)]
    pub fn insert_debug_label(_cat: Category, _name: &str) {}
    #[inline(always)]
    pub fn record_object_name(_object_type: u32, _handle: u64, _name: &str) {}
    #[inline(always)]
    pub fn refresh_atrace() {}
    #[inline(always)]
    pub fn flush_current_thread() {}
    #[inline(always)]
    pub fn maybe_flush_tls() {}
    #[inline(always)]
    pub fn sync_writer() {}
}

#[cfg(feature = "perfetto")]
mod pb {
    /// Minimal zero-dependency Protobuf wire encoder.
    pub struct PbBuf {
        buf: Vec<u8>,
    }

    impl PbBuf {
        #[inline]
        pub fn with_capacity(cap: usize) -> Self {
            Self {
                buf: Vec::with_capacity(cap),
            }
        }

        #[inline]
        pub fn clear(&mut self) {
            self.buf.clear();
        }

        #[inline]
        pub fn as_slice(&self) -> &[u8] {
            &self.buf
        }

        #[inline]
        pub fn extend_raw(&mut self, raw: &[u8]) {
            self.buf.extend_from_slice(raw);
        }

        #[inline]
        pub fn write_varint(&mut self, mut v: u64) {
            while v >= 0x80 {
                self.buf.push((v as u8) | 0x80);
                v >>= 7;
            }
            self.buf.push(v as u8);
        }

        #[inline]
        pub fn write_tag(&mut self, field: u32, wire_type: u32) {
            self.write_varint(((field as u64) << 3) | (wire_type as u64));
        }

        #[inline]
        pub fn write_uint64(&mut self, field: u32, v: u64) {
            self.write_tag(field, 0);
            self.write_varint(v);
        }

        #[inline]
        pub fn write_uint32(&mut self, field: u32, v: u32) {
            self.write_tag(field, 0);
            self.write_varint(v as u64);
        }

        #[inline]
        pub fn write_int64(&mut self, field: u32, v: i64) {
            self.write_tag(field, 0);
            self.write_varint(v as u64);
        }

        #[inline]
        pub fn write_int32(&mut self, field: u32, v: i32) {
            self.write_tag(field, 0);
            self.write_varint(v as i64 as u64);
        }

        #[inline]
        pub fn write_fixed64(&mut self, field: u32, v: u64) {
            self.write_tag(field, 1);
            self.buf.extend_from_slice(&v.to_le_bytes());
        }

        #[inline]
        pub fn write_bytes(&mut self, field: u32, data: &[u8]) {
            self.write_tag(field, 2);
            self.write_varint(data.len() as u64);
            self.buf.extend_from_slice(data);
        }

        #[inline]
        pub fn write_str(&mut self, field: u32, s: &str) {
            self.write_bytes(field, s.as_bytes());
        }

        #[inline]
        pub fn write_msg<F: FnOnce(&mut PbBuf)>(&mut self, field: u32, f: F) {
            let mut sub = PbBuf::with_capacity(64);
            f(&mut sub);
            self.write_bytes(field, sub.as_slice());
        }
    }

    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    pub enum WireType {
        Varint,
        Fixed64,
        Len,
        Fixed32,
        Unknown(u32),
    }

    /// Minimal zero-dependency Protobuf wire decoder.
    pub struct PbReader<'a> {
        data: &'a [u8],
        pos: usize,
    }

    impl<'a> PbReader<'a> {
        #[inline]
        pub fn new(data: &'a [u8]) -> Self {
            Self { data, pos: 0 }
        }

        #[inline]
        pub fn read_varint(&mut self) -> Option<u64> {
            let mut result = 0u64;
            let mut shift = 0u32;
            while self.pos < self.data.len() {
                let b = self.data[self.pos];
                self.pos += 1;
                result |= ((b & 0x7F) as u64) << shift;
                if (b & 0x80) == 0 {
                    return Some(result);
                }
                shift += 7;
                if shift >= 64 {
                    return None;
                }
            }
            None
        }

        #[inline]
        pub fn next_tag(&mut self) -> Option<(u32, WireType)> {
            if self.pos >= self.data.len() {
                return None;
            }
            let tag = self.read_varint()?;
            let field = (tag >> 3) as u32;
            let wt = match (tag & 7) as u32 {
                0 => WireType::Varint,
                1 => WireType::Fixed64,
                2 => WireType::Len,
                5 => WireType::Fixed32,
                x => WireType::Unknown(x),
            };
            Some((field, wt))
        }

        #[inline]
        pub fn read_bytes(&mut self) -> Option<&'a [u8]> {
            let len = self.read_varint()? as usize;
            let end = self.pos.checked_add(len)?;
            if end > self.data.len() {
                return None;
            }
            let slice = &self.data[self.pos..end];
            self.pos = end;
            Some(slice)
        }

        #[inline]
        pub fn read_str(&mut self) -> Option<&'a str> {
            core::str::from_utf8(self.read_bytes()?).ok()
        }

        #[inline]
        pub fn skip(&mut self, wt: WireType) -> bool {
            match wt {
                WireType::Varint => self.read_varint().is_some(),
                WireType::Fixed64 => {
                    if let Some(end) = self.pos.checked_add(8) {
                        if end <= self.data.len() {
                            self.pos = end;
                            return true;
                        }
                    }
                    false
                }
                WireType::Len => self.read_bytes().is_some(),
                WireType::Fixed32 => {
                    if let Some(end) = self.pos.checked_add(4) {
                        if end <= self.data.len() {
                            self.pos = end;
                            return true;
                        }
                    }
                    false
                }
                WireType::Unknown(_) => false,
            }
        }
    }
}

#[cfg(all(feature = "perfetto", unix))]
#[path = "perfetto_ipc.rs"]
mod ipc;

#[cfg(all(feature = "perfetto", unix))]
pub(crate) fn fuzz_probe_ipc_bytes(data: &[u8]) {
    ipc::fuzz_probe_ipc_bytes(data);
}

#[cfg(feature = "perfetto")]
mod imp {
    use super::pb::PbBuf;
    use super::*;
    use core::cell::RefCell;
    use core::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
    use std::collections::VecDeque;
    use std::fs::File;
    use std::io::{BufWriter, Write};
    use std::sync::{mpsc, Mutex, OnceLock};
    use std::thread;

    #[cfg(unix)]
    use super::ipc::{default_producer_socket_path, DataSourceKind, IpcEvent, TracedClient};
    #[cfg(unix)]
    use std::os::unix::io::RawFd;

    const TRUSTED_SEQ_ID: u32 = 1;
    const CLOCK_REALTIME: u32 = 1;
    const CLOCK_MONOTONIC: u32 = 3;
    const CLOCK_BOOTTIME: u32 = 6;
    const SEQ_INCREMENTAL_STATE_CLEARED: u32 = 1;
    const SEQ_NEEDS_INCREMENTAL_STATE: u32 = 2;

    const COUNTER_UUID_OFFSET: u64 = 100;
    const THREAD_UUID_OFFSET: u64 = 1000;

    // Interned GpuRenderStageSpecification IIDs:
    //   1..=3   => HW queues (Graphics, Compute, Transfer)
    //   10..=14 => Render stages (RenderPass, Compute, Clear, Resolve, Transfer)
    const GPU_QUEUE_IID_BASE: u64 = 1;
    const GPU_STAGE_IID_BASE: u64 = 10;

    // Interned DebugAnnotationName IIDs:
    const DBG_ARG0_IID: u64 = 1;
    const DBG_ARG1_IID: u64 = 2;
    const DBG_ST_X_IID: u64 = 3;
    const DBG_ST_Y_IID: u64 = 4;
    const DBG_BLOCKS_IID: u64 = 5;
    const DBG_WAVES_IID: u64 = 6;
    const DBG_TRIS_IID: u64 = 7;
    const DBG_DRAWS_IID: u64 = 8;
    const DBG_WGS_IID: u64 = 9;

    const TLS_CHUNK_CAP: usize = 4096;
    const MAX_KNOWN_THREADS: usize = 4096;

    static INITIALIZED: OnceLock<()> = OnceLock::new();
    static UUID_BASE: OnceLock<u64> = OnceLock::new();
    static ENABLED: AtomicBool = AtomicBool::new(false);
    static LEVEL: AtomicU8 = AtomicU8::new(0);
    static GPU_STAGES_ACTIVE: AtomicBool = AtomicBool::new(false);
    static FLUSH_EPOCH: AtomicU64 = AtomicU64::new(0);
    static NEXT_THREAD_SEQ: AtomicU64 = AtomicU64::new(0);
    static NEXT_FLOW_SEQ: AtomicU64 = AtomicU64::new(1);
    static NEXT_GPU_EVENT_ID: AtomicU64 = AtomicU64::new(1);
    static WRITER_JOIN: OnceLock<Mutex<Option<thread::JoinHandle<()>>>> = OnceLock::new();

    #[inline]
    fn uuid_base() -> u64 {
        *UUID_BASE.get_or_init(|| {
            let pid = current_pid() as u64;
            let t = now_ns();
            // Globally unique 64-bit base per process instance so concurrent
            // VROOOM processes in a system-wide `traced` session never collide.
            let salt = ((pid & 0xFFFF_FFFF) << 24) ^ ((t & 0x00FF_FFFF) << 40);
            (salt & 0xFFFF_FFFF_FFFF_0000) | 0x0056_0000_0000_0000
        })
    }

    #[inline]
    fn process_track_uuid() -> u64 {
        uuid_base() + 1
    }

    #[inline]
    fn counter_track_uuid(cid: u64) -> u64 {
        uuid_base() + COUNTER_UUID_OFFSET + cid
    }

    #[inline]
    fn alloc_thread_track_uuid() -> u64 {
        uuid_base() + THREAD_UUID_OFFSET + NEXT_THREAD_SEQ.fetch_add(1, Ordering::Relaxed)
    }

    fn process_name() -> String {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        if let Ok(s) = std::fs::read_to_string("/proc/self/comm") {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
        "VROOOM".to_string()
    }

    #[repr(u8)]
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    enum RecKind {
        SliceBegin = 1,
        SliceEnd = 2,
        SliceComplete = 3,
        Counter = 4,
        GpuStage = 5,
    }

    /// Compact 40-byte POD trace record stored in thread-local buffers (zero allocs/locks).
    #[repr(C)]
    #[derive(Copy, Clone)]
    struct RawRecord {
        ts_ns: u64,
        track_uuid: u64,
        a0: u64,
        a1: u64,
        aux: u64, // end_ns (SliceComplete / GpuStage), flow_id (SliceBegin), or rp_handle
        name: u16,
        cat: u8,
        kind: u8,
        flags: u32, // bit0=terminating_flow, bit1=has_flow, or (submission_id) for GpuStage
    }

    #[derive(Clone)]
    struct ThreadInfo {
        track_uuid: u64,
        tid: i64,
        rank: i32,
        name: String,
    }

    struct DynamicEventRec {
        ts_ns: u64,
        track_uuid: u64,
        cat: Category,
        /// Perfetto TrackEvent::Type: 1 = TYPE_SLICE_BEGIN, 2 = TYPE_SLICE_END, 3 = TYPE_INSTANT.
        event_type: u32,
        name: String,
    }

    enum WriterMsg {
        RegisterThread(ThreadInfo),
        Chunk(Vec<RawRecord>),
        DynamicEvent(DynamicEventRec),
        Sync(mpsc::SyncSender<()>),
        Shutdown,
    }

    // ------------------------------------------------------------------------
    // Self-pipe message queue for unified poll() of TLS chunks + traced socket
    // ------------------------------------------------------------------------

    #[cfg(unix)]
    struct MsgQueue {
        queue: Mutex<VecDeque<WriterMsg>>,
        wake_w: core::sync::atomic::AtomicI32,
        wake_pending: AtomicBool,
    }

    #[cfg(unix)]
    static MSG_QUEUE: OnceLock<MsgQueue> = OnceLock::new();
    static WRITER_ALIVE: AtomicBool = AtomicBool::new(false);
    static SHUTDOWN_DONE: AtomicBool = AtomicBool::new(false);

    const MAX_MSG_QUEUE: usize = 4096;

    #[cfg(unix)]
    fn create_wake_pipe() -> Option<(RawFd, RawFd)> {
        // Use a non-blocking CLOEXEC AF_UNIX datagram socketpair so wake writes can pass
        // `MSG_NOSIGNAL` and never trigger fatal `SIGPIPE` if the reader side has closed.
        let mut fds = [-1 as RawFd; 2];
        #[cfg(any(target_os = "linux", target_os = "android"))]
        let rc = unsafe {
            libc::socketpair(
                libc::AF_UNIX,
                libc::SOCK_DGRAM | libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC,
                0,
                fds.as_mut_ptr(),
            )
        };
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        let rc = unsafe {
            let r = libc::socketpair(libc::AF_UNIX, libc::SOCK_DGRAM, 0, fds.as_mut_ptr());
            if r == 0 {
                for fd in fds {
                    let fl = libc::fcntl(fd, libc::F_GETFL);
                    if fl >= 0 {
                        libc::fcntl(fd, libc::F_SETFL, fl | libc::O_NONBLOCK);
                    }
                    libc::fcntl(fd, libc::FD_CLOEXEC, 1);
                }
            }
            r
        };
        if rc == 0 {
            Some((fds[0], fds[1]))
        } else {
            None
        }
    }

    #[cfg(unix)]
    #[inline]
    fn send_msg(msg: WriterMsg) -> bool {
        if !WRITER_ALIVE.load(Ordering::Acquire) {
            return false;
        }
        let Some(q) = MSG_QUEUE.get() else {
            return false;
        };
        if let Ok(mut g) = q.queue.lock() {
            if !WRITER_ALIVE.load(Ordering::Acquire) {
                return false;
            }
            if matches!(msg, WriterMsg::Chunk(_) | WriterMsg::DynamicEvent(_))
                && g.len() >= MAX_MSG_QUEUE
            {
                return false;
            }
            g.push_back(msg);
            // Send the non-blocking wake byte while holding `q.queue` so `atexit_shutdown`
            // / spawn-failure cleanup cannot close and reuse `wake_w` concurrently.
            core::sync::atomic::fence(Ordering::SeqCst);
            if !q.wake_pending.swap(true, Ordering::SeqCst) {
                let fd = q.wake_w.load(Ordering::Acquire);
                if fd >= 0 {
                    let b = 1u8;
                    #[cfg(any(target_os = "linux", target_os = "android"))]
                    let flags = libc::MSG_NOSIGNAL | libc::MSG_DONTWAIT;
                    #[cfg(not(any(target_os = "linux", target_os = "android")))]
                    let flags = libc::MSG_DONTWAIT;
                    unsafe {
                        let _ = libc::send(fd, &b as *const u8 as *const libc::c_void, 1, flags);
                    }
                }
            }
            true
        } else {
            false
        }
    }

    #[cfg(unix)]
    fn drain_wake_pipe(wake_r: RawFd) {
        let mut buf = [0u8; 64];
        loop {
            let n = unsafe {
                libc::recv(
                    wake_r,
                    buf.as_mut_ptr() as *mut libc::c_void,
                    buf.len(),
                    libc::MSG_DONTWAIT,
                )
            };
            if n <= 0 {
                break;
            }
        }
        if let Some(q) = MSG_QUEUE.get() {
            q.wake_pending.store(false, Ordering::SeqCst);
        }
        core::sync::atomic::fence(Ordering::SeqCst);
    }

    #[cfg(unix)]
    fn pop_all_msgs(out: &mut Vec<WriterMsg>) {
        let Some(q) = MSG_QUEUE.get() else {
            return;
        };
        if let Ok(mut g) = q.queue.lock() {
            out.extend(g.drain(..));
        }
    }

    #[cfg(not(unix))]
    static WRITER_TX: OnceLock<Mutex<Option<mpsc::Sender<WriterMsg>>>> = OnceLock::new();

    #[cfg(not(unix))]
    #[inline]
    fn send_msg(msg: WriterMsg) -> bool {
        if let Some(m) = WRITER_TX.get() {
            if let Ok(g) = m.lock() {
                if let Some(ref tx) = *g {
                    return tx.send(msg).is_ok();
                }
            }
        }
        false
    }

    // ------------------------------------------------------------------------
    // Clock & thread helpers
    // ------------------------------------------------------------------------

    #[inline(always)]
    fn clock_ns(clock_id: libc::clockid_t) -> u64 {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        let rc = unsafe { libc::clock_gettime(clock_id, &mut ts) };
        if rc != 0 || ts.tv_sec < 0 || ts.tv_nsec < 0 {
            return 0;
        }
        (ts.tv_sec as u64)
            .saturating_mul(1_000_000_000)
            .saturating_add(ts.tv_nsec as u64)
    }

    #[inline(always)]
    pub fn now_ns() -> u64 {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            clock_ns(libc::CLOCK_BOOTTIME)
        }
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        {
            clock_ns(libc::CLOCK_MONOTONIC)
        }
    }

    #[inline]
    fn current_tid() -> i64 {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        unsafe {
            libc::syscall(libc::SYS_gettid) as i64
        }
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        {
            0
        }
    }

    #[inline]
    fn current_pid() -> i32 {
        unsafe { libc::getpid() as i32 }
    }

    // ------------------------------------------------------------------------
    // Android ATrace (`ATRACE_TAG_GRAPHICS = 1 << 1`) zero-dependency bridge
    // ------------------------------------------------------------------------

    #[cfg(target_os = "android")]
    mod atrace {
        use core::sync::atomic::{AtomicBool, Ordering};
        use std::ffi::CString;
        use std::sync::RwLock;

        const ATRACE_TAG_GRAPHICS: u64 = 1 << 1;
        static ATRACE_ACTIVE: AtomicBool = AtomicBool::new(false);
        // -2 = uninitialized, -1 = closed / unavailable, >= 0 = open trace_marker FD.
        // Protected by RwLock so `shutdown()` cannot close the FD while `begin()`/`end()`
        // are executing `libc::write(fd, ...)` on another thread.
        static MARKER_FD: RwLock<i32> = RwLock::new(-2);

        extern "C" {
            fn __system_property_get(
                name: *const libc::c_char,
                value: *mut libc::c_char,
            ) -> libc::c_int;
        }

        fn ensure_marker_fd() -> bool {
            {
                let g = MARKER_FD.read().unwrap_or_else(|e| e.into_inner());
                if *g != -2 {
                    return *g >= 0;
                }
            }
            let mut g = MARKER_FD.write().unwrap_or_else(|e| e.into_inner());
            if *g != -2 {
                return *g >= 0;
            }
            for path in [
                "/sys/kernel/tracing/trace_marker",
                "/sys/kernel/debug/tracing/trace_marker",
            ] {
                if let Ok(cpath) = CString::new(path) {
                    let fd =
                        unsafe { libc::open(cpath.as_ptr(), libc::O_WRONLY | libc::O_CLOEXEC) };
                    if fd >= 0 {
                        *g = fd;
                        return true;
                    }
                }
            }
            *g = -1;
            false
        }

        pub fn refresh() {
            let mut buf = [0u8; 92];
            let prop = b"debug.atrace.tags.enableflags\0";
            let len = unsafe {
                __system_property_get(
                    prop.as_ptr() as *const libc::c_char,
                    buf.as_mut_ptr() as *mut libc::c_char,
                )
            };
            let active = if len > 0 {
                let s = core::str::from_utf8(&buf[..len as usize]).unwrap_or("");
                let s = s.trim();
                let val = if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
                    u64::from_str_radix(hex, 16).unwrap_or(0)
                } else {
                    s.parse::<u64>().unwrap_or(0)
                };
                (val & ATRACE_TAG_GRAPHICS) != 0 && ensure_marker_fd()
            } else {
                false
            };
            ATRACE_ACTIVE.store(active, Ordering::Release);
        }

        #[inline(always)]
        pub fn is_active() -> bool {
            ATRACE_ACTIVE.load(Ordering::Acquire)
        }

        pub fn shutdown() {
            ATRACE_ACTIVE.store(false, Ordering::Release);
            let mut g = MARKER_FD.write().unwrap_or_else(|e| e.into_inner());
            let fd = core::mem::replace(&mut *g, -1);
            if fd >= 0 {
                unsafe {
                    libc::close(fd);
                }
            }
        }

        #[inline]
        pub fn begin(name: &str) {
            if !is_active() {
                return;
            }
            let pid = unsafe { libc::getpid() };
            let mut line = [0u8; 128];
            let mut w = &mut line[..];
            use std::io::Write;
            if write!(w, "B|{}|VROOOM:", pid).is_err() {
                return;
            }
            let avail = w.len();
            let mut n = name.len().min(avail);
            while n > 0 && !name.is_char_boundary(n) {
                n -= 1;
            }
            let _ = w.write_all(&name.as_bytes()[..n]);
            let written = 128 - w.len();
            let g = MARKER_FD.read().unwrap_or_else(|e| e.into_inner());
            if *g >= 0 {
                unsafe {
                    let _ = libc::write(*g, line.as_ptr() as *const libc::c_void, written);
                }
            }
        }

        #[inline]
        pub fn end() {
            if !is_active() {
                return;
            }
            let pid = unsafe { libc::getpid() };
            let mut line = [0u8; 32];
            let mut w = &mut line[..];
            use std::io::Write;
            if write!(w, "E|{}", pid).is_ok() {
                let written = 32 - w.len();
                let g = MARKER_FD.read().unwrap_or_else(|e| e.into_inner());
                if *g >= 0 {
                    unsafe {
                        let _ = libc::write(*g, line.as_ptr() as *const libc::c_void, written);
                    }
                }
            }
        }
    }

    #[cfg(not(target_os = "android"))]
    mod atrace {
        #[inline(always)]
        pub fn refresh() {}
        #[inline(always)]
        pub fn is_active() -> bool {
            false
        }
        #[inline(always)]
        pub fn begin(_name: &str) {}
        #[inline(always)]
        pub fn end() {}
        #[inline(always)]
        pub fn shutdown() {}
    }

    // ------------------------------------------------------------------------
    // Thread-local lock-free record buffer
    // ------------------------------------------------------------------------

    struct TlsState {
        track_uuid: u64,
        registered: bool,
        last_flush_epoch: u64,
        buf: Vec<RawRecord>,
    }

    impl TlsState {
        fn new() -> Self {
            Self {
                track_uuid: alloc_thread_track_uuid(),
                registered: false,
                last_flush_epoch: FLUSH_EPOCH.load(Ordering::Relaxed),
                buf: Vec::new(),
            }
        }

        fn ensure_registered(&mut self, custom_name: Option<(&str, i32)>) {
            if self.registered && custom_name.is_none() {
                return;
            }
            self.registered = true;
            let (name, rank) = match custom_name {
                Some((n, r)) => (n.to_string(), r),
                None => {
                    let tid = current_tid();
                    let cur = thread::current();
                    let n = cur
                        .name()
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| format!("App-{tid}"));
                    let r = if n == "vrooom-cp" {
                        1
                    } else if let Some(rest) = n.strip_prefix("vrooom-w") {
                        10 + rest.parse::<i32>().unwrap_or(0)
                    } else {
                        0
                    };
                    (n, r)
                }
            };
            send_msg(WriterMsg::RegisterThread(ThreadInfo {
                track_uuid: self.track_uuid,
                tid: current_tid(),
                rank,
                name,
            }));
        }

        #[inline]
        fn push(&mut self, rec: RawRecord) {
            if !self.registered {
                self.ensure_registered(None);
            }
            if self.buf.capacity() == 0 {
                self.buf.reserve(TLS_CHUNK_CAP);
            }
            self.buf.push(rec);
            let cur_epoch = FLUSH_EPOCH.load(Ordering::Relaxed);
            if self.buf.len() >= TLS_CHUNK_CAP || cur_epoch != self.last_flush_epoch {
                self.last_flush_epoch = cur_epoch;
                self.flush();
            }
        }

        #[inline]
        fn maybe_flush(&mut self) {
            let cur_epoch = FLUSH_EPOCH.load(Ordering::Relaxed);
            if cur_epoch != self.last_flush_epoch {
                self.last_flush_epoch = cur_epoch;
                self.flush();
            }
        }

        fn flush(&mut self) {
            if self.buf.is_empty() {
                return;
            }
            let chunk = core::mem::replace(&mut self.buf, Vec::with_capacity(TLS_CHUNK_CAP));
            send_msg(WriterMsg::Chunk(chunk));
        }
    }

    impl Drop for TlsState {
        fn drop(&mut self) {
            if !self.buf.is_empty() {
                let chunk = core::mem::take(&mut self.buf);
                send_msg(WriterMsg::Chunk(chunk));
            }
        }
    }

    thread_local! {
        // Drop-free const-initialized flag so `.fini_array` during `dlclose()` never lazily
        // initializes `TLS` (which registers `__cxa_thread_atexit_impl` pointing into the
        // DSO being unmapped).
        static TLS_INIT: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
        static TLS: RefCell<TlsState> = {
            TLS_INIT.with(|f| f.set(true));
            RefCell::new(TlsState::new())
        };
    }

    // ------------------------------------------------------------------------
    // TracePacket protobuf encoding (shared by file sink and traced SMB sink)
    // ------------------------------------------------------------------------

    fn event_name_str(n: u16) -> &'static str {
        match n {
            1 => "vkQueueSubmit",
            2 => "vkQueuePresentKHR",
            3 => "PresentSemWait",
            4 => "PresentWSI",
            5 => "vkWaitForFences",
            6 => "vkDeviceWaitIdle",
            7 => "CompileGraphicsPipeline",
            8 => "CompileComputePipeline",
            9 => "CP::SubmitExec",
            10 => "CP::BeginRenderPass",
            11 => "CP::BeginRendering",
            12 => "CP::EndRenderPass",
            13 => "CP::Draw",
            14 => "CP::ParGeomDispatch",
            15 => "CP::WaitBarrier",
            16 => "CP::WaitEndRP",
            17 => "CP::ResolveSubpass",
            18 => "CP::FastClearResolve",
            19 => "CP::ClearAttachments",
            20 => "CP::ComputeDispatch",
            21 => "CP::Transfer",
            22 => "SuperTile",
            23 => "ComputeWG",
            24 => "ParGeomShard",
            25 => "TransferBand",
            26 => "WorkerSleep",
            27 => "FlushScreenCache",
            28 => "CopyImageBuffer",
            29 => "BlitImage",
            _ => "Unknown",
        }
    }

    #[inline]
    fn record_min_level(rec: &RawRecord) -> TraceLevel {
        match rec.kind {
            x if x == RecKind::Counter as u8 || x == RecKind::GpuStage as u8 => TraceLevel::Frame,
            x if x == RecKind::SliceEnd as u8 => TraceLevel::Frame,
            _ => match rec.name {
                26 => TraceLevel::All,                      // WorkerSleep
                13 | 22 | 23 | 24 | 25 => TraceLevel::Tile, // Draw, SuperTile, ComputeWG, ParGeomShard, TransferBand
                _ => TraceLevel::Frame,
            },
        }
    }

    fn write_file_packet<W: Write>(
        w: &mut W,
        pkt: &PbBuf,
        written_bytes: &mut u64,
        max_bytes: u64,
    ) {
        if *written_bytes >= max_bytes {
            return;
        }
        let data = pkt.as_slice();
        let mut hdr = PbBuf::with_capacity(16);
        hdr.write_tag(1, 2); // Trace.packet = 1
        hdr.write_varint(data.len() as u64);
        if w.write_all(hdr.as_slice()).is_ok() && w.write_all(data).is_ok() {
            *written_bytes =
                written_bytes.saturating_add((hdr.as_slice().len() + data.len()) as u64);
        }
    }

    fn build_clock_snapshot(pkt: &mut PbBuf, trusted_seq_id: Option<u32>) {
        let rt = clock_ns(libc::CLOCK_REALTIME);
        let mono = clock_ns(libc::CLOCK_MONOTONIC);
        let boot = now_ns();
        pkt.clear();
        pkt.write_uint64(8, boot);
        pkt.write_uint32(58, CLOCK_BOOTTIME);
        if let Some(seq) = trusted_seq_id {
            pkt.write_uint32(10, seq);
        }
        pkt.write_msg(6, |cs| {
            cs.write_msg(1, |c| {
                c.write_uint32(1, CLOCK_REALTIME);
                c.write_uint64(2, rt);
            });
            cs.write_msg(1, |c| {
                c.write_uint32(1, CLOCK_MONOTONIC);
                c.write_uint64(2, mono);
            });
            cs.write_msg(1, |c| {
                c.write_uint32(1, CLOCK_BOOTTIME);
                c.write_uint64(2, boot);
            });
            cs.write_uint32(2, CLOCK_BOOTTIME);
        });
    }

    fn build_process_descriptor(
        pkt: &mut PbBuf,
        pid: i32,
        proc_name: &str,
        trusted_seq_id: Option<u32>,
    ) {
        pkt.clear();
        if let Some(seq) = trusted_seq_id {
            pkt.write_uint32(10, seq);
        }
        pkt.write_msg(60, |td| {
            td.write_uint64(1, process_track_uuid());
            td.write_msg(3, |pd| {
                pd.write_int32(1, pid);
                pd.write_str(6, proc_name);
            });
            td.write_uint32(11, 3); // ChildTracksOrdering::EXPLICIT
        });
    }

    fn build_counter_descriptor(
        pkt: &mut PbBuf,
        cid: u64,
        name: &str,
        unit: u32,
        rank: i32,
        trusted_seq_id: Option<u32>,
    ) {
        pkt.clear();
        if let Some(seq) = trusted_seq_id {
            pkt.write_uint32(10, seq);
        }
        pkt.write_msg(60, |td| {
            td.write_uint64(1, counter_track_uuid(cid));
            td.write_str(2, name);
            td.write_uint64(5, process_track_uuid());
            td.write_msg(8, |cd| {
                cd.write_uint32(3, unit);
            });
            td.write_int32(12, rank);
        });
    }

    fn build_thread_descriptor(
        pkt: &mut PbBuf,
        pid: i32,
        info: &ThreadInfo,
        trusted_seq_id: Option<u32>,
    ) {
        pkt.clear();
        if let Some(seq) = trusted_seq_id {
            pkt.write_uint32(10, seq);
        }
        pkt.write_msg(60, |td| {
            td.write_uint64(1, info.track_uuid);
            td.write_str(2, &info.name);
            td.write_uint64(5, process_track_uuid());
            td.write_msg(4, |thd| {
                thd.write_int32(1, pid);
                thd.write_int64(2, info.tid);
                thd.write_str(5, &info.name);
            });
            td.write_int32(12, info.rank);
        });
    }

    fn build_interned_data(
        pkt: &mut PbBuf,
        pid: i32,
        include_track_event: bool,
        include_gpu_stages: bool,
        trusted_seq_id: Option<u32>,
    ) {
        pkt.clear();
        pkt.write_uint64(8, now_ns());
        pkt.write_uint32(58, CLOCK_BOOTTIME);
        if let Some(seq) = trusted_seq_id {
            pkt.write_uint32(10, seq);
        }
        pkt.write_uint32(13, SEQ_INCREMENTAL_STATE_CLEARED);
        pkt.write_msg(12, |id| {
            if include_track_event {
                for (iid, name) in [
                    (Category::Api as u64, "vrooom.api"),
                    (Category::Cp as u64, "vrooom.cp"),
                    (Category::Worker as u64, "vrooom.worker"),
                    (Category::Gpu as u64, "vrooom.gpu"),
                    (Category::Jit as u64, "vrooom.jit"),
                ] {
                    id.write_msg(1, |ec| {
                        ec.write_uint64(1, iid);
                        ec.write_str(2, name);
                    });
                }
                for iid in 1..=29u16 {
                    id.write_msg(2, |en| {
                        en.write_uint64(1, iid as u64);
                        en.write_str(2, event_name_str(iid));
                    });
                }
                for (iid, name) in [
                    (DBG_ARG0_IID, "arg0"),
                    (DBG_ARG1_IID, "arg1"),
                    (DBG_ST_X_IID, "st_x"),
                    (DBG_ST_Y_IID, "st_y"),
                    (DBG_BLOCKS_IID, "blocks"),
                    (DBG_WAVES_IID, "waves"),
                    (DBG_TRIS_IID, "tris"),
                    (DBG_DRAWS_IID, "draws"),
                    (DBG_WGS_IID, "workgroups"),
                ] {
                    id.write_msg(3, |dn| {
                        dn.write_uint64(1, iid);
                        dn.write_str(2, name);
                    });
                }
            }
            if include_gpu_stages {
                id.write_msg(23, |gc| {
                    gc.write_uint64(1, 1);
                    gc.write_int32(2, pid);
                    gc.write_uint32(3, 2); // Api::VULKAN
                });
                for (iid, name, desc, cat) in [
                    (
                        GPU_QUEUE_IID_BASE + 0,
                        "VROOOM Graphics",
                        "Super-tile raster/FS/ROP",
                        1u32,
                    ),
                    (
                        GPU_QUEUE_IID_BASE + 1,
                        "VROOOM Compute",
                        "Wide-wave compute queue",
                        2u32,
                    ),
                    (
                        GPU_QUEUE_IID_BASE + 2,
                        "VROOOM Transfer",
                        "Clear/Resolve/Copy/Blit",
                        0u32,
                    ),
                    (
                        GPU_STAGE_IID_BASE + 0,
                        "RenderPass",
                        "Graphics render pass",
                        1u32,
                    ),
                    (GPU_STAGE_IID_BASE + 1, "Compute", "Compute dispatch", 2u32),
                    (
                        GPU_STAGE_IID_BASE + 2,
                        "Clear",
                        "Attachment / image clear",
                        1u32,
                    ),
                    (
                        GPU_STAGE_IID_BASE + 3,
                        "Resolve",
                        "MSAA / fast-clear resolve",
                        1u32,
                    ),
                    (
                        GPU_STAGE_IID_BASE + 4,
                        "Transfer",
                        "Image/buffer copy or blit",
                        0u32,
                    ),
                ] {
                    id.write_msg(24, |gs| {
                        gs.write_uint64(1, iid);
                        gs.write_str(2, name);
                        gs.write_str(3, desc);
                        gs.write_uint32(4, cat);
                    });
                }
            }
        });
    }

    fn emit_debug_annotations(te: &mut PbBuf, rec: &RawRecord) {
        if rec.a0 == 0 && rec.a1 == 0 {
            return;
        }
        match rec.name {
            22 => {
                let st_x = rec.a0 >> 32;
                let st_y = rec.a0 & 0xFFFF_FFFF;
                let blocks = rec.a1 >> 32;
                let waves = rec.a1 & 0xFFFF_FFFF;
                te.write_msg(4, |da| {
                    da.write_uint64(1, DBG_ST_X_IID);
                    da.write_uint64(3, st_x);
                });
                te.write_msg(4, |da| {
                    da.write_uint64(1, DBG_ST_Y_IID);
                    da.write_uint64(3, st_y);
                });
                te.write_msg(4, |da| {
                    da.write_uint64(1, DBG_BLOCKS_IID);
                    da.write_uint64(3, blocks);
                });
                te.write_msg(4, |da| {
                    da.write_uint64(1, DBG_WAVES_IID);
                    da.write_uint64(3, waves);
                });
            }
            13 | 14 | 24 => {
                if rec.a0 != 0 {
                    te.write_msg(4, |da| {
                        da.write_uint64(1, DBG_TRIS_IID);
                        da.write_uint64(3, rec.a0);
                    });
                }
                if rec.a1 != 0 {
                    te.write_msg(4, |da| {
                        da.write_uint64(1, DBG_ARG1_IID);
                        da.write_uint64(3, rec.a1);
                    });
                }
            }
            20 | 23 => {
                if rec.a0 != 0 {
                    te.write_msg(4, |da| {
                        da.write_uint64(1, DBG_WGS_IID);
                        da.write_uint64(3, rec.a0);
                    });
                }
            }
            12 => {
                if rec.a0 != 0 {
                    te.write_msg(4, |da| {
                        da.write_uint64(1, DBG_DRAWS_IID);
                        da.write_uint64(3, rec.a0);
                    });
                }
            }
            _ => {
                if rec.a0 != 0 {
                    te.write_msg(4, |da| {
                        da.write_uint64(1, DBG_ARG0_IID);
                        da.write_uint64(3, rec.a0);
                    });
                }
                if rec.a1 != 0 {
                    te.write_msg(4, |da| {
                        da.write_uint64(1, DBG_ARG1_IID);
                        da.write_uint64(3, rec.a1);
                    });
                }
            }
        }
    }

    /// Encode one `RawRecord` into 1 (or 2 for `SliceComplete`) `TracePacket`s,
    /// calling `emit(pkt)` for each packet.
    fn encode_record_packets<F: FnMut(&PbBuf)>(
        pkt: &mut PbBuf,
        rec: &RawRecord,
        trusted_seq_id: Option<u32>,
        mut emit: F,
    ) {
        match rec.kind {
            x if x == RecKind::SliceBegin as u8 => {
                pkt.clear();
                pkt.write_uint64(8, rec.ts_ns);
                pkt.write_uint32(58, CLOCK_BOOTTIME);
                if let Some(seq) = trusted_seq_id {
                    pkt.write_uint32(10, seq);
                }
                pkt.write_uint32(13, SEQ_NEEDS_INCREMENTAL_STATE);
                pkt.write_msg(11, |te| {
                    te.write_uint64(3, rec.cat as u64);
                    te.write_uint32(9, 1); // TYPE_SLICE_BEGIN
                    te.write_uint64(10, rec.name as u64);
                    te.write_uint64(11, rec.track_uuid);
                    if (rec.flags & 2) != 0 && rec.aux != 0 {
                        if (rec.flags & 1) != 0 {
                            te.write_fixed64(48, rec.aux);
                        } else {
                            te.write_fixed64(47, rec.aux);
                        }
                    }
                    emit_debug_annotations(te, rec);
                });
                emit(pkt);
            }
            x if x == RecKind::SliceEnd as u8 => {
                pkt.clear();
                pkt.write_uint64(8, rec.ts_ns);
                pkt.write_uint32(58, CLOCK_BOOTTIME);
                if let Some(seq) = trusted_seq_id {
                    pkt.write_uint32(10, seq);
                }
                pkt.write_uint32(13, SEQ_NEEDS_INCREMENTAL_STATE);
                pkt.write_msg(11, |te| {
                    te.write_uint32(9, 2); // TYPE_SLICE_END
                    te.write_uint64(11, rec.track_uuid);
                });
                emit(pkt);
            }
            x if x == RecKind::SliceComplete as u8 => {
                pkt.clear();
                pkt.write_uint64(8, rec.ts_ns);
                pkt.write_uint32(58, CLOCK_BOOTTIME);
                if let Some(seq) = trusted_seq_id {
                    pkt.write_uint32(10, seq);
                }
                pkt.write_uint32(13, SEQ_NEEDS_INCREMENTAL_STATE);
                pkt.write_msg(11, |te| {
                    te.write_uint64(3, rec.cat as u64);
                    te.write_uint32(9, 1);
                    te.write_uint64(10, rec.name as u64);
                    te.write_uint64(11, rec.track_uuid);
                    emit_debug_annotations(te, rec);
                });
                emit(pkt);

                pkt.clear();
                pkt.write_uint64(8, rec.aux.max(rec.ts_ns));
                pkt.write_uint32(58, CLOCK_BOOTTIME);
                if let Some(seq) = trusted_seq_id {
                    pkt.write_uint32(10, seq);
                }
                pkt.write_uint32(13, SEQ_NEEDS_INCREMENTAL_STATE);
                pkt.write_msg(11, |te| {
                    te.write_uint32(9, 2);
                    te.write_uint64(11, rec.track_uuid);
                });
                emit(pkt);
            }
            x if x == RecKind::Counter as u8 => {
                pkt.clear();
                pkt.write_uint64(8, rec.ts_ns);
                pkt.write_uint32(58, CLOCK_BOOTTIME);
                if let Some(seq) = trusted_seq_id {
                    pkt.write_uint32(10, seq);
                }
                pkt.write_uint32(13, SEQ_NEEDS_INCREMENTAL_STATE);
                pkt.write_msg(11, |te| {
                    te.write_uint32(9, 4); // TYPE_COUNTER
                    te.write_uint64(11, counter_track_uuid(rec.cat as u64));
                    te.write_int64(30, rec.a0 as i64);
                });
                emit(pkt);
            }
            x if x == RecKind::GpuStage as u8 => {
                let dur = rec.aux.saturating_sub(rec.ts_ns);
                let ev_id = NEXT_GPU_EVENT_ID.fetch_add(1, Ordering::Relaxed);
                let queue_iid = GPU_QUEUE_IID_BASE + (rec.cat as u64).saturating_sub(1);
                let stage_iid = GPU_STAGE_IID_BASE + (rec.name as u64).saturating_sub(1);
                pkt.clear();
                pkt.write_uint64(8, rec.ts_ns);
                pkt.write_uint32(58, CLOCK_BOOTTIME);
                if let Some(seq) = trusted_seq_id {
                    pkt.write_uint32(10, seq);
                }
                pkt.write_uint32(13, SEQ_NEEDS_INCREMENTAL_STATE);
                pkt.write_msg(53, |ge| {
                    ge.write_uint64(1, ev_id);
                    ge.write_uint64(2, dur);
                    ge.write_uint64(5, if rec.a0 != 0 { rec.a0 } else { 1 });
                    if rec.a1 != 0 {
                        ge.write_uint64(9, rec.a1);
                    }
                    if rec.flags != 0 {
                        ge.write_uint32(10, rec.flags);
                    }
                    ge.write_int32(11, 0);
                    ge.write_uint64(13, queue_iid);
                    ge.write_uint64(14, stage_iid);
                });
                emit(pkt);
            }
            _ => {}
        }
    }

    /// Encode a dynamic-string `TrackEvent` (`VK_EXT_debug_utils` label or object name)
    /// using Perfetto's inline `TrackEvent.name` (field 23).
    fn encode_dynamic_event_packet(
        pkt: &mut PbBuf,
        ev: &DynamicEventRec,
        trusted_seq_id: Option<u32>,
    ) {
        pkt.clear();
        pkt.write_uint64(8, ev.ts_ns);
        pkt.write_uint32(58, CLOCK_BOOTTIME);
        if let Some(seq) = trusted_seq_id {
            pkt.write_uint32(10, seq);
        }
        pkt.write_uint32(13, SEQ_NEEDS_INCREMENTAL_STATE);
        pkt.write_msg(11, |te| {
            if ev.event_type != 2 {
                te.write_uint64(3, ev.cat as u64);
                te.write_str(23, &ev.name);
            }
            te.write_uint32(9, ev.event_type);
            te.write_uint64(11, ev.track_uuid);
        });
    }

    const COUNTERS: &[(u64, &str, u32, i32)] = &[
        (CounterKind::FreeBinBlocks as u64, "FreeBinBlocks", 2, 900),
        (CounterKind::FreeTriSlots as u64, "FreeTriSlots", 2, 901),
        (CounterKind::ActiveWorkers as u64, "ActiveWorkers", 2, 902),
        (CounterKind::DrawsInRp as u64, "DrawsInRP", 2, 903),
    ];

    struct FileSink {
        path: String,
        writer: BufWriter<File>,
        level: TraceLevel,
        written_bytes: u64,
        max_bytes: u64,
    }

    impl FileSink {
        fn open(
            path: String,
            level: TraceLevel,
            max_bytes: u64,
            pid: i32,
            proc_name: &str,
        ) -> Option<Self> {
            let file = match File::create(&path) {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("[vrooom-perfetto] failed to create '{path}': {e}");
                    return None;
                }
            };
            let mut sink = Self {
                path,
                writer: BufWriter::with_capacity(256 * 1024, file),
                level,
                written_bytes: 0,
                max_bytes,
            };
            let mut pkt = PbBuf::with_capacity(512);
            build_clock_snapshot(&mut pkt, Some(TRUSTED_SEQ_ID));
            sink.write(&pkt);
            build_process_descriptor(&mut pkt, pid, proc_name, Some(TRUSTED_SEQ_ID));
            sink.write(&pkt);
            for &(cid, name, unit, rank) in COUNTERS {
                build_counter_descriptor(&mut pkt, cid, name, unit, rank, Some(TRUSTED_SEQ_ID));
                sink.write(&pkt);
            }
            build_interned_data(&mut pkt, pid, true, true, Some(TRUSTED_SEQ_ID));
            sink.write(&pkt);
            Some(sink)
        }

        #[inline]
        fn write(&mut self, pkt: &PbBuf) {
            write_file_packet(
                &mut self.writer,
                pkt,
                &mut self.written_bytes,
                self.max_bytes,
            );
        }

        fn flush(&mut self) {
            let _ = self.writer.flush();
        }
    }

    impl Drop for FileSink {
        fn drop(&mut self) {
            let _ = self.writer.flush();
            eprintln!(
                "[vrooom-perfetto] wrote {:.2} MiB to {}",
                self.written_bytes as f64 / (1024.0 * 1024.0),
                self.path
            );
        }
    }

    fn update_global_enable_flags(
        file_level: TraceLevel,
        traced_level: TraceLevel,
        traced_gpu: bool,
    ) {
        let eff_level = file_level.max(traced_level);
        let gpu_on = file_level >= TraceLevel::Frame || traced_gpu;
        let any_on = eff_level > TraceLevel::Off || gpu_on;
        LEVEL.store(eff_level as u8, Ordering::Release);
        GPU_STAGES_ACTIVE.store(gpu_on, Ordering::Release);
        ENABLED.store(any_on, Ordering::Release);
    }

    #[cfg(unix)]
    fn emit_instance_preamble(
        traced: &mut TracedClient,
        instance_id: u64,
        kind: DataSourceKind,
        pid: i32,
        proc_name: &str,
        known_threads: &[ThreadInfo],
        pkt: &mut PbBuf,
    ) {
        match kind {
            DataSourceKind::TrackEvent => {
                build_process_descriptor(pkt, pid, proc_name, None);
                traced.write_packet_to_instance(instance_id, pkt);
                for &(cid, name, unit, rank) in COUNTERS {
                    build_counter_descriptor(pkt, cid, name, unit, rank, None);
                    traced.write_packet_to_instance(instance_id, pkt);
                }
                for th in known_threads {
                    build_thread_descriptor(pkt, pid, th, None);
                    traced.write_packet_to_instance(instance_id, pkt);
                }
                build_interned_data(pkt, pid, true, false, None);
                traced.write_packet_to_instance(instance_id, pkt);
            }
            DataSourceKind::GpuRenderStages => {
                build_interned_data(pkt, pid, false, true, None);
                traced.write_packet_to_instance(instance_id, pkt);
            }
        }
    }

    #[cfg(unix)]
    struct WriterAliveGuard {
        wake_r: RawFd,
    }

    #[cfg(unix)]
    impl Drop for WriterAliveGuard {
        fn drop(&mut self) {
            // Clear `WRITER_ALIVE` while holding `MSG_QUEUE.queue` so `sync_writer` cannot
            // enqueue a `Sync` waiter after we drain the queue and deadlock forever.
            if let Some(q) = MSG_QUEUE.get() {
                if let Ok(mut g) = q.queue.lock() {
                    WRITER_ALIVE.store(false, Ordering::Release);
                    g.clear();
                } else {
                    WRITER_ALIVE.store(false, Ordering::Release);
                }
            } else {
                WRITER_ALIVE.store(false, Ordering::Release);
            }
            update_global_enable_flags(TraceLevel::Off, TraceLevel::Off, false);
            unsafe {
                libc::close(self.wake_r);
            }
        }
    }

    #[cfg(unix)]
    fn coordinator_loop_unix(
        wake_r: RawFd,
        file_cfg: Option<(String, TraceLevel, u64)>,
        enable_system_traced: bool,
        env_level_cap: Option<TraceLevel>,
    ) {
        let _alive_guard = WriterAliveGuard { wake_r };
        let pid = current_pid();
        let proc_name = process_name();
        let mut file_sink = file_cfg.and_then(|(path, lvl, max_bytes)| {
            FileSink::open(path, lvl, max_bytes, pid, &proc_name)
        });
        let file_level = file_sink
            .as_ref()
            .map(|f| f.level)
            .unwrap_or(TraceLevel::Off);

        let mut traced = if enable_system_traced {
            let mut client = TracedClient::new(default_producer_socket_path(), env_level_cap);
            client.maybe_connect(now_ns());
            Some(client)
        } else {
            None
        };

        update_global_enable_flags(file_level, TraceLevel::Off, false);

        let mut known_threads: Vec<ThreadInfo> = Vec::new();
        let mut pkt = PbBuf::with_capacity(512);
        let mut msgs: Vec<WriterMsg> = Vec::with_capacity(32);
        let mut ipc_events: Vec<IpcEvent> = Vec::with_capacity(8);

        let process_msgs = |msgs: &mut Vec<WriterMsg>,
                            file_sink: &mut Option<FileSink>,
                            traced: &mut Option<TracedClient>,
                            known_threads: &mut Vec<ThreadInfo>,
                            pkt: &mut PbBuf|
         -> bool {
            for msg in msgs.drain(..) {
                match msg {
                    WriterMsg::RegisterThread(info) => {
                        if let Some(existing) = known_threads
                            .iter_mut()
                            .find(|t| t.track_uuid == info.track_uuid)
                        {
                            *existing = info.clone();
                        } else if known_threads.len() < MAX_KNOWN_THREADS {
                            known_threads.push(info.clone());
                        }
                        if let Some(ref mut fs) = file_sink {
                            build_thread_descriptor(pkt, pid, &info, Some(TRUSTED_SEQ_ID));
                            fs.write(pkt);
                        }
                        if let Some(ref mut tc) = traced {
                            if tc.effective_track_event_level() > TraceLevel::Off {
                                build_thread_descriptor(pkt, pid, &info, None);
                                tc.write_packet_to_kind(
                                    DataSourceKind::TrackEvent,
                                    TraceLevel::Frame,
                                    pkt,
                                );
                                tc.commit_pending(None);
                            }
                        }
                    }
                    WriterMsg::Chunk(chunk) => {
                        if let Some(ref mut fs) = file_sink {
                            if fs.written_bytes < fs.max_bytes {
                                for rec in &chunk {
                                    if record_min_level(rec) <= fs.level {
                                        encode_record_packets(
                                            pkt,
                                            rec,
                                            Some(TRUSTED_SEQ_ID),
                                            |p| {
                                                fs.write(p);
                                            },
                                        );
                                    }
                                }
                            }
                        }
                        if let Some(ref mut tc) = traced {
                            if tc.has_active_instances() {
                                let needing = tc.take_instances_needing_preamble();
                                for (iid, kind) in needing {
                                    emit_instance_preamble(
                                        tc,
                                        iid,
                                        kind,
                                        pid,
                                        &proc_name,
                                        known_threads,
                                        pkt,
                                    );
                                }
                                let te_active = tc.effective_track_event_level() > TraceLevel::Off;
                                let gpu_active = tc.has_gpu_renderstages();
                                for rec in &chunk {
                                    if rec.kind == RecKind::GpuStage as u8 {
                                        if gpu_active {
                                            encode_record_packets(pkt, rec, None, |p| {
                                                tc.write_packet_to_kind(
                                                    DataSourceKind::GpuRenderStages,
                                                    TraceLevel::Frame,
                                                    p,
                                                );
                                            });
                                        }
                                    } else if te_active {
                                        let min_lvl = record_min_level(rec);
                                        encode_record_packets(pkt, rec, None, |p| {
                                            tc.write_packet_to_kind(
                                                DataSourceKind::TrackEvent,
                                                min_lvl,
                                                p,
                                            );
                                        });
                                    }
                                }
                                tc.commit_pending(None);
                            }
                        }
                    }
                    WriterMsg::DynamicEvent(ev) => {
                        if let Some(ref mut fs) = file_sink {
                            if fs.written_bytes < fs.max_bytes && TraceLevel::Frame <= fs.level {
                                encode_dynamic_event_packet(pkt, &ev, Some(TRUSTED_SEQ_ID));
                                fs.write(pkt);
                            }
                        }
                        if let Some(ref mut tc) = traced {
                            if tc.has_active_instances() {
                                let needing = tc.take_instances_needing_preamble();
                                for (iid, kind) in needing {
                                    emit_instance_preamble(
                                        tc,
                                        iid,
                                        kind,
                                        pid,
                                        &proc_name,
                                        known_threads,
                                        pkt,
                                    );
                                }
                                if tc.effective_track_event_level() > TraceLevel::Off {
                                    encode_dynamic_event_packet(pkt, &ev, None);
                                    tc.write_packet_to_kind(
                                        DataSourceKind::TrackEvent,
                                        TraceLevel::Frame,
                                        pkt,
                                    );
                                    tc.commit_pending(None);
                                }
                            }
                        }
                    }
                    WriterMsg::Sync(ack) => {
                        if let Some(ref mut fs) = file_sink {
                            fs.flush();
                        }
                        if let Some(ref mut tc) = traced {
                            tc.flush_and_commit(&[], None);
                        }
                        let _ = ack.send(());
                    }
                    WriterMsg::Shutdown => {
                        if let Some(ref mut fs) = file_sink {
                            fs.flush();
                        }
                        if let Some(ref mut tc) = traced {
                            tc.flush_and_commit(&[], None);
                            tc.disconnect();
                        }
                        return true;
                    }
                }
            }
            false
        };

        loop {
            // Drain the wake pipe and clear `wake_pending` with SeqCst BEFORE the final
            // queue check (Dekker protocol paired with `send_msg`) so a producer pushing a
            // Flush/Sync/Shutdown message can never have its wake byte lost before `poll()`.
            drain_wake_pipe(wake_r);
            pop_all_msgs(&mut msgs);
            if !msgs.is_empty() {
                if process_msgs(
                    &mut msgs,
                    &mut file_sink,
                    &mut traced,
                    &mut known_threads,
                    &mut pkt,
                ) {
                    break;
                }
                continue;
            }

            let mut pfds = [
                libc::pollfd {
                    fd: wake_r,
                    events: libc::POLLIN,
                    revents: 0,
                },
                libc::pollfd {
                    fd: traced.as_ref().map(|t| t.poll_fd()).unwrap_or(-1),
                    events: libc::POLLIN,
                    revents: 0,
                },
            ];
            let nfds: libc::nfds_t = if pfds[1].fd >= 0 { 2 } else { 1 };
            let timeout_ms: libc::c_int = match traced {
                Some(ref tc) if tc.has_dirty_chunks() => 50,
                Some(ref tc) if !tc.is_connected() => 1000,
                _ => -1,
            };

            let rc = unsafe { libc::poll(pfds.as_mut_ptr(), nfds, timeout_ms) };
            if rc < 0 {
                let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                if err == libc::EINTR {
                    continue;
                }
                break;
            }

            if (pfds[0].revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL)) != 0
                && (pfds[0].revents & libc::POLLIN) == 0
            {
                break;
            }
            if (pfds[0].revents & libc::POLLIN) != 0 {
                drain_wake_pipe(wake_r);
            }

            if nfds == 2 && (pfds[1].revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR)) != 0
            {
                ipc_events.clear();
                if let Some(ref mut tc) = traced {
                    tc.on_socket_readable(&mut ipc_events);
                }
                for ev in ipc_events.drain(..) {
                    match ev {
                        IpcEvent::StateChanged => {
                            if let Some(ref tc) = traced {
                                update_global_enable_flags(
                                    file_level,
                                    tc.effective_track_event_level(),
                                    tc.has_gpu_renderstages(),
                                );
                            }
                        }
                        IpcEvent::EmitPreamble(ids) => {
                            if let Some(ref mut tc) = traced {
                                for iid in ids {
                                    if let Some(kind) = tc.instance_kind(iid) {
                                        emit_instance_preamble(
                                            tc,
                                            iid,
                                            kind,
                                            pid,
                                            &proc_name,
                                            &known_threads,
                                            &mut pkt,
                                        );
                                    }
                                }
                                let _ = tc.take_instances_needing_preamble();
                                tc.commit_pending(None);
                            }
                        }
                        IpcEvent::FlushRequested {
                            request_id,
                            instance_ids,
                        } => {
                            // Signal active worker/CP/app threads to flush TLS chunks,
                            // drain any queued chunks into file + SMB, then flush SMB & ack.
                            FLUSH_EPOCH.fetch_add(1, Ordering::AcqRel);
                            pop_all_msgs(&mut msgs);
                            if !msgs.is_empty()
                                && process_msgs(
                                    &mut msgs,
                                    &mut file_sink,
                                    &mut traced,
                                    &mut known_threads,
                                    &mut pkt,
                                )
                            {
                                return;
                            }
                            if let Some(ref mut tc) = traced {
                                tc.flush_and_commit(&instance_ids, Some(request_id));
                            }
                        }
                    }
                }
            }

            if rc == 0 {
                if let Some(ref mut tc) = traced {
                    if !tc.is_connected() {
                        tc.maybe_connect(now_ns());
                    } else if tc.has_dirty_chunks() {
                        tc.flush_and_commit(&[], None);
                    }
                }
            }
        }
    }

    #[cfg(not(unix))]
    fn coordinator_loop_file_only(
        path: String,
        level: TraceLevel,
        max_bytes: u64,
        rx: mpsc::Receiver<WriterMsg>,
    ) {
        let pid = current_pid();
        let proc_name = process_name();
        let Some(mut sink) = FileSink::open(path, level, max_bytes, pid, &proc_name) else {
            WRITER_ALIVE.store(false, Ordering::Release);
            update_global_enable_flags(TraceLevel::Off, TraceLevel::Off, false);
            return;
        };
        let mut pkt = PbBuf::with_capacity(512);
        while let Ok(msg) = rx.recv() {
            match msg {
                WriterMsg::RegisterThread(info) => {
                    build_thread_descriptor(&mut pkt, pid, &info, Some(TRUSTED_SEQ_ID));
                    sink.write(&pkt);
                }
                WriterMsg::Chunk(chunk) => {
                    for rec in &chunk {
                        encode_record_packets(&mut pkt, rec, Some(TRUSTED_SEQ_ID), |p| {
                            sink.write(p);
                        });
                    }
                }
                WriterMsg::DynamicEvent(rec) => {
                    encode_dynamic_event_packet(&mut pkt, &rec, Some(TRUSTED_SEQ_ID));
                    sink.write(&pkt);
                }
                WriterMsg::Sync(ack) => {
                    sink.flush();
                    let _ = ack.send(());
                }
                WriterMsg::Shutdown => {
                    sink.flush();
                    break;
                }
            }
        }
        WRITER_ALIVE.store(false, Ordering::Release);
        update_global_enable_flags(TraceLevel::Off, TraceLevel::Off, false);
    }

    extern "C" fn atexit_shutdown() {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if SHUTDOWN_DONE.swap(true, Ordering::AcqRel) {
                return;
            }
            flush_current_thread();
            send_msg(WriterMsg::Shutdown);
            if let Some(jm) = WRITER_JOIN.get() {
                if let Ok(mut g) = jm.lock() {
                    if let Some(jh) = g.take() {
                        let _ = jh.join();
                    }
                }
            }
            atrace::shutdown();
            #[cfg(unix)]
            if let Some(q) = MSG_QUEUE.get() {
                if let Ok(_g) = q.queue.lock() {
                    WRITER_ALIVE.store(false, Ordering::Release);
                    let fd = q.wake_w.swap(-1, Ordering::AcqRel);
                    if fd >= 0 {
                        unsafe {
                            libc::close(fd);
                        }
                    }
                }
            }
        }));
    }

    // Use ELF `.fini_array` on Linux/Android so shutdown runs cleanly on BOTH `dlclose`
    // (when the Vulkan loader unloads `libvulkan_vrooom.so`) and normal process exit,
    // avoiding dangling `libc::atexit` callbacks after `dlclose`.
    #[used]
    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[link_section = ".fini_array"]
    static VROOOM_PERFETTO_FINI: extern "C" fn() = atexit_shutdown;

    fn parse_env_trace_level() -> Option<TraceLevel> {
        let raw = std::env::var("VROOOM_TRACE_LEVEL").ok()?;
        let s = raw.trim().to_ascii_lowercase();
        if s.is_empty() {
            return None;
        }
        Some(match s.as_str() {
            "frame" | "coarse" => TraceLevel::Frame,
            "all" | "verbose" => TraceLevel::All,
            "off" | "0" => TraceLevel::Off,
            _ => TraceLevel::Tile,
        })
    }

    fn system_traced_enabled_by_env() -> bool {
        match std::env::var("VROOOM_PERFETTO_SYSTEM") {
            Ok(v) => !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off" | "no"
            ),
            Err(_) => true,
        }
    }

    // ------------------------------------------------------------------------
    // Public API (feature = "perfetto")
    // ------------------------------------------------------------------------

    pub fn init() {
        INITIALIZED.get_or_init(|| {
            let _ = uuid_base();
            atrace::refresh();

            let env_lvl = parse_env_trace_level();
            let file_path = std::env::var("VROOOM_TRACE_FILE")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());

            let file_cfg = file_path.and_then(|path| {
                let lvl = env_lvl.unwrap_or(TraceLevel::Tile);
                if lvl == TraceLevel::Off {
                    return None;
                }
                let max_mb = std::env::var("VROOOM_TRACE_MAX_MB")
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok())
                    .unwrap_or(256)
                    .clamp(1, 4096);
                Some((path, lvl, max_mb * 1024 * 1024))
            });

            #[cfg(unix)]
            {
                let enable_sys = system_traced_enabled_by_env();
                if file_cfg.is_none() && !enable_sys {
                    return;
                }
                let Some((wake_r, wake_w)) = create_wake_pipe() else {
                    return;
                };
                let _ = MSG_QUEUE.set(MsgQueue {
                    queue: Mutex::new(VecDeque::with_capacity(64)),
                    wake_w: core::sync::atomic::AtomicI32::new(wake_w),
                    wake_pending: AtomicBool::new(false),
                });
                if let Some((_, lvl, _)) = file_cfg {
                    update_global_enable_flags(lvl, TraceLevel::Off, false);
                }
                WRITER_ALIVE.store(true, Ordering::Release);
                let handle = thread::Builder::new()
                    .name("VROOOM-Trace".into())
                    .spawn(move || coordinator_loop_unix(wake_r, file_cfg, enable_sys, env_lvl))
                    .ok();
                if handle.is_none() {
                    update_global_enable_flags(TraceLevel::Off, TraceLevel::Off, false);
                    unsafe {
                        libc::close(wake_r);
                    }
                    if let Some(q) = MSG_QUEUE.get() {
                        if let Ok(mut g) = q.queue.lock() {
                            WRITER_ALIVE.store(false, Ordering::Release);
                            g.clear();
                            let fd = q.wake_w.swap(-1, Ordering::AcqRel);
                            if fd >= 0 {
                                unsafe {
                                    libc::close(fd);
                                }
                            }
                        }
                    } else {
                        WRITER_ALIVE.store(false, Ordering::Release);
                    }
                }
                let _ = WRITER_JOIN.set(Mutex::new(handle));
                #[cfg(not(any(target_os = "linux", target_os = "android")))]
                unsafe {
                    libc::atexit(atexit_shutdown);
                }
            }

            #[cfg(not(unix))]
            {
                let Some((path, lvl, max_bytes)) = file_cfg else {
                    return;
                };
                let (tx, rx) = mpsc::channel::<WriterMsg>();
                let _ = WRITER_TX.set(Mutex::new(Some(tx)));
                update_global_enable_flags(lvl, TraceLevel::Off, false);
                WRITER_ALIVE.store(true, Ordering::Release);
                let handle = thread::Builder::new()
                    .name("VROOOM-Trace".into())
                    .spawn(move || coordinator_loop_file_only(path, lvl, max_bytes, rx))
                    .ok();
                if handle.is_none() {
                    WRITER_ALIVE.store(false, Ordering::Release);
                    update_global_enable_flags(TraceLevel::Off, TraceLevel::Off, false);
                }
                let _ = WRITER_JOIN.set(Mutex::new(handle));
                unsafe {
                    libc::atexit(atexit_shutdown);
                }
            }
        });
    }

    #[allow(dead_code)]
    pub fn register_thread(name: &str, rank: i32) {
        if INITIALIZED.get().is_none() {
            return;
        }
        let _ = TLS.try_with(|c| {
            c.borrow_mut().ensure_registered(Some((name, rank)));
        });
    }

    #[inline(always)]
    pub fn enabled() -> bool {
        ENABLED.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub fn level_enabled(lvl: TraceLevel) -> bool {
        LEVEL.load(Ordering::Relaxed) >= lvl as u8
    }

    #[inline(always)]
    pub fn gpu_stages_enabled() -> bool {
        GPU_STAGES_ACTIVE.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub fn next_flow_id() -> u64 {
        (uuid_base() ^ 0x464C_0000_0000_0000)
            .wrapping_add(NEXT_FLOW_SEQ.fetch_add(1, Ordering::Relaxed))
    }

    #[inline(always)]
    pub fn refresh_atrace() {
        atrace::refresh();
    }

    pub fn flush_current_thread() {
        if !enabled() || !TLS_INIT.with(|f| f.get()) {
            return;
        }
        let _ = TLS.try_with(|c| c.borrow_mut().flush());
    }

    #[inline(always)]
    pub fn maybe_flush_tls() {
        if !enabled() || !TLS_INIT.with(|f| f.get()) {
            return;
        }
        let _ = TLS.try_with(|c| c.borrow_mut().maybe_flush());
    }

    pub fn sync_writer() {
        flush_current_thread();
        if !enabled() || !WRITER_ALIVE.load(Ordering::Acquire) {
            return;
        }
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        if send_msg(WriterMsg::Sync(ack_tx)) {
            let _ = ack_rx.recv();
        }
    }

    /// RAII slice guard (emits `SliceBegin` on creation, `SliceEnd` on drop).
    pub struct Scope {
        active: bool,
        atrace_active: bool,
    }

    impl Drop for Scope {
        #[inline(always)]
        fn drop(&mut self) {
            if self.atrace_active {
                atrace::end();
            }
            if self.active {
                let ts = now_ns();
                let _ = TLS.try_with(|c| {
                    let mut st = c.borrow_mut();
                    let uuid = st.track_uuid;
                    st.push(RawRecord {
                        ts_ns: ts,
                        track_uuid: uuid,
                        a0: 0,
                        a1: 0,
                        aux: 0,
                        name: 0,
                        cat: 0,
                        kind: RecKind::SliceEnd as u8,
                        flags: 0,
                    });
                });
            }
        }
    }

    #[inline(always)]
    fn push_begin(cat: Category, name: EventName, a0: u64, a1: u64, flow_id: u64, flags: u32) {
        let ts = now_ns();
        let _ = TLS.try_with(|c| {
            let mut st = c.borrow_mut();
            let uuid = st.track_uuid;
            st.push(RawRecord {
                ts_ns: ts,
                track_uuid: uuid,
                a0,
                a1,
                aux: flow_id,
                name: name as u16,
                cat: cat as u8,
                kind: RecKind::SliceBegin as u8,
                flags,
            });
        });
    }

    #[inline(always)]
    pub fn scope_frame(cat: Category, name: EventName) -> Scope {
        let at = atrace::is_active();
        if at {
            atrace::begin(event_name_str(name as u16));
        }
        let pf = level_enabled(TraceLevel::Frame);
        if pf {
            push_begin(cat, name, 0, 0, 0, 0);
        }
        Scope {
            active: pf,
            atrace_active: at,
        }
    }

    #[inline(always)]
    pub fn scope_frame_args(cat: Category, name: EventName, a0: u64, a1: u64) -> Scope {
        let at = atrace::is_active();
        if at {
            atrace::begin(event_name_str(name as u16));
        }
        let pf = level_enabled(TraceLevel::Frame);
        if pf {
            push_begin(cat, name, a0, a1, 0, 0);
        }
        Scope {
            active: pf,
            atrace_active: at,
        }
    }

    #[inline(always)]
    pub fn scope_frame_flow(
        cat: Category,
        name: EventName,
        flow_id: u64,
        terminating: bool,
    ) -> Scope {
        let at = atrace::is_active();
        if at {
            atrace::begin(event_name_str(name as u16));
        }
        let pf = level_enabled(TraceLevel::Frame);
        if pf {
            let flags = if flow_id != 0 {
                2 | if terminating { 1 } else { 0 }
            } else {
                0
            };
            push_begin(cat, name, 0, 0, flow_id, flags);
        }
        Scope {
            active: pf,
            atrace_active: at,
        }
    }

    #[inline(always)]
    pub fn scope_tile(cat: Category, name: EventName, a0: u64, a1: u64) -> Scope {
        let pf = level_enabled(TraceLevel::Tile);
        if pf {
            push_begin(cat, name, a0, a1, 0, 0);
        }
        Scope {
            active: pf,
            atrace_active: false,
        }
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub fn scope_all(cat: Category, name: EventName) -> Scope {
        let pf = level_enabled(TraceLevel::All);
        if pf {
            push_begin(cat, name, 0, 0, 0, 0);
        }
        Scope {
            active: pf,
            atrace_active: false,
        }
    }

    #[inline(always)]
    pub fn record_span(
        lvl: TraceLevel,
        cat: Category,
        name: EventName,
        start_ns: u64,
        end_ns: u64,
        a0: u64,
        a1: u64,
    ) {
        if !level_enabled(lvl) {
            return;
        }
        let _ = TLS.try_with(|c| {
            let mut st = c.borrow_mut();
            let uuid = st.track_uuid;
            st.push(RawRecord {
                ts_ns: start_ns,
                track_uuid: uuid,
                a0,
                a1,
                aux: end_ns,
                name: name as u16,
                cat: cat as u8,
                kind: RecKind::SliceComplete as u8,
                flags: 0,
            });
        });
    }

    #[inline(always)]
    pub fn record_gpu_stage(
        queue: GpuQueue,
        stage: GpuStage,
        start_ns: u64,
        end_ns: u64,
        context: u64,
        submission_id: u32,
        rp_handle: u64,
    ) {
        if !gpu_stages_enabled() {
            return;
        }
        let _ = TLS.try_with(|c| {
            let mut st = c.borrow_mut();
            let uuid = st.track_uuid;
            st.push(RawRecord {
                ts_ns: start_ns,
                track_uuid: uuid,
                a0: context,
                a1: rp_handle,
                aux: end_ns,
                name: stage as u16,
                cat: queue as u8,
                kind: RecKind::GpuStage as u8,
                flags: submission_id,
            });
        });
    }

    #[inline(always)]
    pub fn record_counter(kind: CounterKind, value: i64) {
        if !level_enabled(TraceLevel::Frame) {
            return;
        }
        let ts = now_ns();
        let _ = TLS.try_with(|c| {
            let mut st = c.borrow_mut();
            let uuid = st.track_uuid;
            st.push(RawRecord {
                ts_ns: ts,
                track_uuid: uuid,
                a0: value as u64,
                a1: 0,
                aux: 0,
                name: 0,
                cat: kind as u8,
                kind: RecKind::Counter as u8,
                flags: 0,
            });
        });
    }

    fn truncate_label(name: &str) -> String {
        let mut n = name.len().min(128);
        while n > 0 && !name.is_char_boundary(n) {
            n -= 1;
        }
        name[..n].to_string()
    }

    fn emit_dynamic_event(cat: Category, event_type: u32, name: String) {
        let ts = now_ns();
        let mut uuid = 0u64;
        let _ = TLS.try_with(|c| {
            let mut st = c.borrow_mut();
            st.ensure_registered(None);
            uuid = st.track_uuid;
            // Flush preceding TLS records so the dynamic event stays strictly ordered on this track.
            st.flush();
        });
        if uuid == 0 {
            uuid = process_track_uuid();
        }
        send_msg(WriterMsg::DynamicEvent(DynamicEventRec {
            ts_ns: ts,
            track_uuid: uuid,
            cat,
            event_type,
            name,
        }));
    }

    /// Emit a `VK_EXT_debug_utils` begin-label slice (`vkCmdBeginDebugUtilsLabelEXT` /
    /// `vkQueueBeginDebugUtilsLabelEXT`) on the current thread's Perfetto track and ATrace.
    #[inline]
    pub fn begin_debug_label(cat: Category, name: &str) {
        let label = if name.is_empty() { "DebugLabel" } else { name };
        if atrace::is_active() {
            atrace::begin(label);
        }
        if level_enabled(TraceLevel::Frame) {
            emit_dynamic_event(cat, 1, truncate_label(label));
        }
    }

    /// Emit a `VK_EXT_debug_utils` end-label slice (`vkCmdEndDebugUtilsLabelEXT` /
    /// `vkQueueEndDebugUtilsLabelEXT`).
    #[inline]
    pub fn end_debug_label(cat: Category) {
        if atrace::is_active() {
            atrace::end();
        }
        if level_enabled(TraceLevel::Frame) {
            emit_dynamic_event(cat, 2, String::new());
        }
    }

    /// Emit a `VK_EXT_debug_utils` instant marker (`vkCmdInsertDebugUtilsLabelEXT` /
    /// `vkQueueInsertDebugUtilsLabelEXT`).
    #[inline]
    pub fn insert_debug_label(cat: Category, name: &str) {
        let label = if name.is_empty() { "DebugMarker" } else { name };
        if level_enabled(TraceLevel::Frame) {
            emit_dynamic_event(cat, 3, truncate_label(label));
        }
    }

    /// Emit an instant `TrackEvent` recording a `vkSetDebugUtilsObjectNameEXT` assignment.
    #[inline]
    pub fn record_object_name(object_type: u32, handle: u64, name: &str) {
        if name.is_empty() || !level_enabled(TraceLevel::Frame) {
            return;
        }
        // Cap `name` before formatting so arbitrarily huge `pObjectName` strings never allocate.
        let mut n = name.len().min(96);
        while n > 0 && !name.is_char_boundary(n) {
            n -= 1;
        }
        let label = truncate_label(&format!(
            "VkObj({object_type:#x}:{handle:#x})={}",
            &name[..n]
        ));
        emit_dynamic_event(Category::Api, 3, label);
    }

    #[cfg(test)]
    pub(crate) fn verify_dynamic_debug_label_encoding_for_test() {
        use super::pb::{PbReader, WireType};
        let mut pkt = PbBuf::with_capacity(128);
        let track = uuid_base() + THREAD_UUID_OFFSET + 77;
        for (ev_type, label) in [(1u32, "ShadowPass"), (3u32, "DrawHero"), (2u32, "")] {
            let rec = DynamicEventRec {
                ts_ns: 123_456,
                track_uuid: track,
                cat: Category::Cp,
                event_type: ev_type,
                name: label.to_string(),
            };
            encode_dynamic_event_packet(&mut pkt, &rec, Some(TRUSTED_SEQ_ID));
            let mut r = PbReader::new(pkt.as_slice());
            let mut saw_te = false;
            while let Some((f, wt)) = r.next_tag() {
                if f == 11 && wt == WireType::Len {
                    saw_te = true;
                    let mut tr = PbReader::new(r.read_bytes().unwrap());
                    let mut got_type = 0u32;
                    let mut got_name = String::new();
                    let mut got_uuid = 0u64;
                    while let Some((tf, twt)) = tr.next_tag() {
                        match (tf, twt) {
                            (9, WireType::Varint) => got_type = tr.read_varint().unwrap() as u32,
                            (11, WireType::Varint) => got_uuid = tr.read_varint().unwrap(),
                            (23, WireType::Len) => got_name = tr.read_str().unwrap().to_string(),
                            _ => assert!(tr.skip(twt)),
                        }
                    }
                    assert_eq!(got_type, ev_type);
                    assert_eq!(got_uuid, track);
                    assert_eq!(got_name, label);
                } else {
                    assert!(r.skip(wt));
                }
            }
            assert!(saw_te, "missing TrackEvent field 11 for type={ev_type}");
        }
    }

    #[cfg(test)]
    pub(crate) fn write_synthetic_trace_for_test(path: &str) -> std::io::Result<u64> {
        let pid = current_pid();
        let proc_name = "VROOOM-Test";
        let mut sink = FileSink::open(
            path.to_string(),
            TraceLevel::All,
            4 * 1024 * 1024,
            pid,
            proc_name,
        )
        .ok_or_else(|| std::io::Error::other("open failed"))?;

        let mut pkt = PbBuf::with_capacity(256);
        let t0 = now_ns();
        let cp_uuid = alloc_thread_track_uuid();
        let w0_uuid = alloc_thread_track_uuid();
        for (uuid, tid, rank, name) in [
            (cp_uuid, 1001i64, 1i32, "VROOOM-CP"),
            (w0_uuid, 1002i64, 10i32, "VROOOM-W0"),
        ] {
            let info = ThreadInfo {
                track_uuid: uuid,
                tid,
                rank,
                name: name.to_string(),
            };
            build_thread_descriptor(&mut pkt, pid, &info, Some(TRUSTED_SEQ_ID));
            sink.write(&pkt);
        }

        let recs = [
            RawRecord {
                ts_ns: t0,
                track_uuid: cp_uuid,
                a0: 0,
                a1: 0,
                aux: 42,
                name: EventName::SubmitExec as u16,
                cat: Category::Cp as u8,
                kind: RecKind::SliceBegin as u8,
                flags: 2,
            },
            RawRecord {
                ts_ns: t0 + 1_000,
                track_uuid: w0_uuid,
                a0: (3u64 << 32) | 5u64,
                a1: (2u64 << 32) | 16u64,
                aux: t0 + 50_000,
                name: EventName::SuperTile as u16,
                cat: Category::Worker as u8,
                kind: RecKind::SliceComplete as u8,
                flags: 0,
            },
            RawRecord {
                ts_ns: t0 + 55_000,
                track_uuid: cp_uuid,
                a0: 0,
                a1: 0,
                aux: 0,
                name: 0,
                cat: 0,
                kind: RecKind::SliceEnd as u8,
                flags: 0,
            },
            RawRecord {
                ts_ns: t0 + 1_000,
                track_uuid: cp_uuid,
                a0: 1,
                a1: 7,
                aux: t0 + 52_000,
                name: GpuStage::RenderPass as u16,
                cat: GpuQueue::Graphics as u8,
                kind: RecKind::GpuStage as u8,
                flags: 1,
            },
            RawRecord {
                ts_ns: t0 + 10_000,
                track_uuid: cp_uuid,
                a0: 65000,
                a1: 0,
                aux: 0,
                name: 0,
                cat: CounterKind::FreeBinBlocks as u8,
                kind: RecKind::Counter as u8,
                flags: 0,
            },
        ];
        for r in &recs {
            encode_record_packets(&mut pkt, r, Some(TRUSTED_SEQ_ID), |p| sink.write(p));
        }
        sink.flush();
        Ok(sink.written_bytes)
    }

    #[cfg(all(test, unix))]
    pub(crate) fn run_mock_traced_ipc_test() {
        use super::pb::{PbReader, WireType};

        // Create Unix stream socketpair: fds[0] = client (TracedClient), fds[1] = mock traced.
        let mut sv = [-1 as RawFd; 2];
        assert_eq!(
            unsafe { libc::socketpair(libc::AF_UNIX, libc::SOCK_STREAM, 0, sv.as_mut_ptr()) },
            0
        );
        let client_fd = sv[0];
        let server_fd = sv[1];

        // Create a real anonymous shared-memory FD (16 pages * 4 KiB = 64 KiB).
        let page_size = 4096usize;
        let num_pages = 16usize;
        let smb_len = page_size * num_pages;
        let memfd = unsafe {
            let name = b"vrooom_test_smb\0";
            let fd = libc::syscall(
                libc::SYS_memfd_create,
                name.as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            ) as RawFd;
            assert!(fd >= 0, "memfd_create failed");
            assert_eq!(libc::ftruncate(fd, smb_len as libc::off_t), 0);
            assert_eq!(libc::fcntl(fd, libc::F_ADD_SEALS, libc::F_SEAL_SHRINK), 0);
            fd
        };
        let server_smb_ptr = unsafe {
            let p = libc::mmap(
                core::ptr::null_mut(),
                smb_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                memfd,
                0,
            );
            assert_ne!(p, libc::MAP_FAILED);
            p as *mut u8
        };

        fn srv_read_frame(fd: RawFd) -> Vec<u8> {
            let mut len_b = [0u8; 4];
            let mut got = 0;
            while got < 4 {
                let n = unsafe {
                    libc::read(
                        fd,
                        len_b.as_mut_ptr().add(got) as *mut libc::c_void,
                        4 - got,
                    )
                };
                assert!(n > 0, "unexpected EOF reading frame len");
                got += n as usize;
            }
            let len = u32::from_le_bytes(len_b) as usize;
            let mut buf = vec![0u8; len];
            got = 0;
            while got < len {
                let n = unsafe {
                    libc::read(
                        fd,
                        buf.as_mut_ptr().add(got) as *mut libc::c_void,
                        len - got,
                    )
                };
                assert!(n > 0, "unexpected EOF reading frame payload");
                got += n as usize;
            }
            buf
        }

        fn srv_send_frame(fd: RawFd, frame: &PbBuf, attach_fd: Option<RawFd>) {
            let payload = frame.as_slice();
            let mut wire = Vec::with_capacity(4 + payload.len());
            wire.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            wire.extend_from_slice(payload);
            let mut iov = libc::iovec {
                iov_base: wire.as_mut_ptr() as *mut libc::c_void,
                iov_len: wire.len(),
            };
            #[repr(C, align(16))]
            struct AlignedCmsg([u8; 64]);
            let mut cmsg_buf = AlignedCmsg([0u8; 64]);
            let mut msg: libc::msghdr = unsafe { core::mem::zeroed() };
            msg.msg_iov = &mut iov;
            msg.msg_iovlen = 1;
            if let Some(sfd) = attach_fd {
                unsafe {
                    msg.msg_control = cmsg_buf.0.as_mut_ptr() as *mut libc::c_void;
                    msg.msg_controllen =
                        libc::CMSG_SPACE(core::mem::size_of::<RawFd>() as u32) as _;
                    let cmsg = libc::CMSG_FIRSTHDR(&msg);
                    (*cmsg).cmsg_level = libc::SOL_SOCKET;
                    (*cmsg).cmsg_type = libc::SCM_RIGHTS;
                    (*cmsg).cmsg_len = libc::CMSG_LEN(core::mem::size_of::<RawFd>() as u32) as _;
                    core::ptr::copy_nonoverlapping(
                        &sfd as *const RawFd as *const u8,
                        libc::CMSG_DATA(cmsg),
                        core::mem::size_of::<RawFd>(),
                    );
                }
            }
            let n = unsafe { libc::sendmsg(fd, &msg, 0) };
            assert_eq!(n as usize, wire.len());
        }

        fn parse_invoke(frame: &[u8]) -> (u64, u32, Vec<u8>) {
            let mut req_id = 0u64;
            let mut method_id = 0u32;
            let mut args = Vec::new();
            let mut r = PbReader::new(frame);
            while let Some((f, wt)) = r.next_tag() {
                match (f, wt) {
                    (2, WireType::Varint) => req_id = r.read_varint().unwrap(),
                    (5, WireType::Len) => {
                        let im = r.read_bytes().unwrap();
                        let mut ir = PbReader::new(im);
                        while let Some((ifd, iwt)) = ir.next_tag() {
                            match (ifd, iwt) {
                                (2, WireType::Varint) => {
                                    method_id = ir.read_varint().unwrap() as u32
                                }
                                (3, WireType::Len) => args = ir.read_bytes().unwrap().to_vec(),
                                _ => {
                                    ir.skip(iwt);
                                }
                            }
                        }
                    }
                    _ => {
                        r.skip(wt);
                    }
                }
            }
            (req_id, method_id, args)
        }

        // Attach TracedClient (sends BindService("ProducerPort") immediately).
        let mut client = TracedClient::from_connected_fd(client_fd, None);
        let mut events = Vec::new();

        // 1. Server receives BindService("ProducerPort"), replies with method table.
        let bind_frame = srv_read_frame(server_fd);
        let mut bind_req_id = 0u64;
        let mut svc_name = String::new();
        {
            let mut r = PbReader::new(&bind_frame);
            while let Some((f, wt)) = r.next_tag() {
                match (f, wt) {
                    (2, WireType::Varint) => bind_req_id = r.read_varint().unwrap(),
                    (3, WireType::Len) => {
                        let mut br = PbReader::new(r.read_bytes().unwrap());
                        while let Some((bf, bwt)) = br.next_tag() {
                            if bf == 1 && bwt == WireType::Len {
                                svc_name = br.read_str().unwrap().to_string();
                            } else {
                                br.skip(bwt);
                            }
                        }
                    }
                    _ => {
                        r.skip(wt);
                    }
                }
            }
        }
        assert_eq!(svc_name, "ProducerPort");

        let mut bind_reply = PbBuf::with_capacity(256);
        bind_reply.write_uint64(2, bind_req_id);
        bind_reply.write_msg(4, |br| {
            br.write_uint32(1, 1); // success
            br.write_uint32(2, 1); // service_id
            for (mid, mname) in [
                (1u32, "InitializeConnection"),
                (2, "RegisterDataSource"),
                (3, "CommitData"),
                (4, "GetAsyncCommand"),
                (5, "RegisterTraceWriter"),
                (6, "UnregisterTraceWriter"),
                (7, "NotifyDataSourceStarted"),
                (8, "NotifyDataSourceStopped"),
            ] {
                br.write_msg(3, |mi| {
                    mi.write_uint32(1, mid);
                    mi.write_str(2, mname);
                });
            }
        });
        srv_send_frame(server_fd, &bind_reply, None);
        client.on_socket_readable(&mut events);

        // 2. Server receives InitializeConnection (method 1) + GetAsyncCommand (method 4).
        let (init_req_id, init_mid, _) = parse_invoke(&srv_read_frame(server_fd));
        assert_eq!(init_mid, 1);
        let (async_req_id, async_mid, _) = parse_invoke(&srv_read_frame(server_fd));
        assert_eq!(async_mid, 4);

        let mut init_reply = PbBuf::with_capacity(64);
        init_reply.write_uint64(2, init_req_id);
        init_reply.write_msg(6, |ir| {
            ir.write_uint32(1, 1); // success
            ir.write_msg(3, |resp| {
                resp.write_uint32(4, 1); // PROTOCOL_ABI_VERSION_V1
            });
        });
        srv_send_frame(server_fd, &init_reply, None);
        client.on_socket_readable(&mut events);

        // 3. Server receives RegisterDataSource for "track_event" and "gpu.renderstages".
        let mut registered = Vec::new();
        for _ in 0..2 {
            let (_, mid, args) = parse_invoke(&srv_read_frame(server_fd));
            assert_eq!(mid, 2);
            let mut r = PbReader::new(&args);
            while let Some((f, wt)) = r.next_tag() {
                if f == 1 && wt == WireType::Len {
                    let mut dr = PbReader::new(r.read_bytes().unwrap());
                    while let Some((df, dwt)) = dr.next_tag() {
                        if df == 1 && dwt == WireType::Len {
                            registered.push(dr.read_str().unwrap().to_string());
                        } else {
                            dr.skip(dwt);
                        }
                    }
                } else {
                    r.skip(wt);
                }
            }
        }
        assert_eq!(registered, vec!["track_event", "gpu.renderstages"]);

        // 4. Server sends SetupTracing with memfd via SCM_RIGHTS + StartDataSource x2.
        let mut setup_frame = PbBuf::with_capacity(64);
        setup_frame.write_uint64(2, async_req_id);
        setup_frame.write_msg(6, |ir| {
            ir.write_uint32(1, 1);
            ir.write_uint32(2, 1); // has_more
            ir.write_msg(3, |cmd| {
                cmd.write_msg(3, |st| {
                    st.write_uint32(1, (page_size / 1024) as u32);
                });
            });
        });
        srv_send_frame(server_fd, &setup_frame, Some(memfd));
        client.on_socket_readable(&mut events);

        for (inst_id, ds_name, target_buf) in [
            (101u64, "track_event", 0u32),
            (102u64, "gpu.renderstages", 1u32),
        ] {
            let mut start_frame = PbBuf::with_capacity(96);
            start_frame.write_uint64(2, async_req_id);
            start_frame.write_msg(6, |ir| {
                ir.write_uint32(1, 1);
                ir.write_uint32(2, 1);
                ir.write_msg(3, |cmd| {
                    cmd.write_msg(1, |sd| {
                        sd.write_uint64(1, inst_id);
                        sd.write_msg(2, |cfg| {
                            cfg.write_str(1, ds_name);
                            cfg.write_uint32(2, target_buf);
                        });
                    });
                });
            });
            srv_send_frame(server_fd, &start_frame, None);
        }
        events.clear();
        client.on_socket_readable(&mut events);
        assert_eq!(client.effective_track_event_level(), TraceLevel::Tile);
        assert!(client.has_gpu_renderstages());

        // Drain 2x (RegisterTraceWriter + NotifyDataSourceStarted).
        for _ in 0..4 {
            let (_, mid, _) = parse_invoke(&srv_read_frame(server_fd));
            assert!(
                mid == 5 || mid == 7,
                "expected RegisterTraceWriter or NotifyStarted, got {mid}"
            );
        }

        // 5. Emit preambles + sample TrackEvent and GpuRenderStageEvent packets.
        let pid = current_pid();
        let mut pkt = PbBuf::with_capacity(256);
        let cp_uuid = alloc_thread_track_uuid();
        let known = vec![ThreadInfo {
            track_uuid: cp_uuid,
            tid: 42,
            rank: 1,
            name: "vrooom-cp".to_string(),
        }];
        for (iid, kind) in client.take_instances_needing_preamble() {
            emit_instance_preamble(&mut client, iid, kind, pid, "vrooom-test", &known, &mut pkt);
        }
        let t0 = now_ns();
        let te_rec = RawRecord {
            ts_ns: t0,
            track_uuid: cp_uuid,
            a0: 7,
            a1: 0,
            aux: t0 + 10_000,
            name: EventName::Draw as u16,
            cat: Category::Cp as u8,
            kind: RecKind::SliceComplete as u8,
            flags: 0,
        };
        encode_record_packets(&mut pkt, &te_rec, None, |p| {
            client.write_packet_to_kind(DataSourceKind::TrackEvent, TraceLevel::Tile, p);
        });
        let gpu_rec = RawRecord {
            ts_ns: t0,
            track_uuid: cp_uuid,
            a0: 1,
            a1: 99,
            aux: t0 + 20_000,
            name: GpuStage::RenderPass as u16,
            cat: GpuQueue::Graphics as u8,
            kind: RecKind::GpuStage as u8,
            flags: 1,
        };
        encode_record_packets(&mut pkt, &gpu_rec, None, |p| {
            client.write_packet_to_kind(DataSourceKind::GpuRenderStages, TraceLevel::Frame, p);
        });

        // 6. Server sends Flush(request_id = 777), client flushes chunks & commits.
        let mut flush_frame = PbBuf::with_capacity(64);
        flush_frame.write_uint64(2, async_req_id);
        flush_frame.write_msg(6, |ir| {
            ir.write_uint32(1, 1);
            ir.write_uint32(2, 1);
            ir.write_msg(3, |cmd| {
                cmd.write_msg(5, |fl| {
                    fl.write_uint64(1, 101);
                    fl.write_uint64(1, 102);
                    fl.write_uint64(2, 777);
                });
            });
        });
        srv_send_frame(server_fd, &flush_frame, None);
        events.clear();
        client.on_socket_readable(&mut events);
        let mut saw_flush = false;
        for ev in events.drain(..) {
            if let IpcEvent::FlushRequested {
                request_id,
                instance_ids,
            } = ev
            {
                assert_eq!(request_id, 777);
                client.flush_and_commit(&instance_ids, Some(request_id));
                saw_flush = true;
            }
        }
        assert!(saw_flush);

        // 7. Server reads CommitDataRequest and verifies SharedMemoryABI chunks directly in memfd!
        let (_, commit_mid, commit_args) = parse_invoke(&srv_read_frame(server_fd));
        assert_eq!(commit_mid, 3, "expected CommitData");
        let mut flush_ack = 0u64;
        let mut moved: Vec<(u32, u32)> = Vec::new();
        {
            let mut r = PbReader::new(&commit_args);
            while let Some((f, wt)) = r.next_tag() {
                match (f, wt) {
                    (1, WireType::Len) => {
                        let mut cr = PbReader::new(r.read_bytes().unwrap());
                        let mut page = 0u32;
                        let mut tbuf = 0u32;
                        while let Some((cf, cwt)) = cr.next_tag() {
                            match (cf, cwt) {
                                (1, WireType::Varint) => page = cr.read_varint().unwrap() as u32,
                                (3, WireType::Varint) => tbuf = cr.read_varint().unwrap() as u32,
                                _ => {
                                    cr.skip(cwt);
                                }
                            }
                        }
                        moved.push((page, tbuf));
                    }
                    (3, WireType::Varint) => flush_ack = r.read_varint().unwrap(),
                    _ => {
                        r.skip(wt);
                    }
                }
            }
        }
        assert_eq!(flush_ack, 777);
        assert_eq!(
            moved.len(),
            2,
            "expected 2 committed SMB pages (track_event + gpu.renderstages)"
        );

        // Inspect each committed page directly via SharedMemoryABI layout & verify no reserved fields!
        let mut total_packets = 0usize;
        for &(page, _tbuf) in &moved {
            let page_slice = unsafe {
                core::slice::from_raw_parts(
                    server_smb_ptr.add(page as usize * page_size),
                    page_size,
                )
            };
            let bitmap = u32::from_le_bytes(page_slice[0..4].try_into().unwrap());
            assert_eq!(
                bitmap,
                (1u32 << 28) | 3u32,
                "expected kPageDiv1 | kChunkComplete"
            );
            let writer_id = u16::from_le_bytes(page_slice[12..14].try_into().unwrap());
            let pkts_word = u16::from_le_bytes(page_slice[14..16].try_into().unwrap());
            let pkt_count = (pkts_word & 0x03FF) as usize;
            assert!(writer_id >= 1);
            assert!(pkt_count >= 1);

            let mut pr = PbReader::new(&page_slice[16..]);
            for _ in 0..pkt_count {
                let pkt_bytes = pr
                    .read_bytes()
                    .expect("valid varint-prefixed TracePacket in SMB");
                // Verify PacketStreamValidator rule: NO trusted_packet_sequence_id (field 10)!
                let mut tr = PbReader::new(pkt_bytes);
                while let Some((tf, twt)) = tr.next_tag() {
                    assert_ne!(
                        tf, 10,
                        "traced SMB TracePacket must NOT contain reserved field 10 (trusted_packet_sequence_id)"
                    );
                    assert!(tr.skip(twt), "malformed TracePacket field {tf}");
                }
                total_packets += 1;
            }
        }
        // track_event: process(1) + counters(4) + thread(1) + interned(1) + begin(1) + end(1) = 9
        // gpu.renderstages: interned(1) + gpu_stage(1) = 2
        assert_eq!(total_packets, 11);

        // 8. Server sends StopDataSource x2, verify UnregisterTraceWriter + NotifyStopped.
        for inst_id in [101u64, 102u64] {
            let mut stop_frame = PbBuf::with_capacity(64);
            stop_frame.write_uint64(2, async_req_id);
            stop_frame.write_msg(6, |ir| {
                ir.write_uint32(1, 1);
                ir.write_uint32(2, 1);
                ir.write_msg(3, |cmd| {
                    cmd.write_msg(2, |sd| {
                        sd.write_uint64(1, inst_id);
                    });
                });
            });
            srv_send_frame(server_fd, &stop_frame, None);
        }
        events.clear();
        client.on_socket_readable(&mut events);
        assert!(!client.has_active_instances());
        assert_eq!(client.effective_track_event_level(), TraceLevel::Off);
        assert!(!client.has_gpu_renderstages());
        for _ in 0..4 {
            let (_, mid, _) = parse_invoke(&srv_read_frame(server_fd));
            assert!(
                mid == 6 || mid == 8,
                "expected UnregisterTraceWriter or NotifyStopped, got {mid}"
            );
        }

        // Cleanup
        drop(client);
        unsafe {
            libc::munmap(server_smb_ptr as *mut libc::c_void, smb_len);
            libc::close(memfd);
            libc::close(server_fd);
        }
    }
}

pub use imp::*;

#[cfg(all(test, feature = "perfetto"))]
mod tests {
    use super::*;

    #[test]
    fn synthetic_pftrace_encodes_valid_packets() {
        let p = std::env::temp_dir().join(format!(
            "vrooom_perfetto_unit_{}.pftrace",
            std::process::id()
        ));
        let ps = p.to_string_lossy().to_string();
        let bytes = imp::write_synthetic_trace_for_test(&ps).expect("write synthetic pftrace");
        assert!(bytes > 200, "expected >200 bytes, got {bytes}");
        let raw = std::fs::read(&ps).expect("read back");
        assert_eq!(raw.len() as u64, bytes);
        // Every top-level TracePacket starts with field 1, wire type 2 => 0x0A.
        assert_eq!(raw[0], 0x0A);
        let _ = std::fs::remove_file(&ps);
    }

    #[cfg(unix)]
    #[test]
    fn traced_ipc_end_to_end_mock_server_and_smb_readback() {
        imp::run_mock_traced_ipc_test();
    }

    #[test]
    fn debug_utils_labels_encode_valid_perfetto_track_events() {
        imp::verify_dynamic_debug_label_encoding_for_test();
    }
}
