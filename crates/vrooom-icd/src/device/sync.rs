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

//! Synchronization primitives (`FenceState`, `SemaphoreState`, `EventState`, `WakeNotify`)
//! and `QueryPoolState`.

use super::*;

// ============================================================================
// Device Object Pool Entries
// ============================================================================

pub(super) struct FenceInner {
    pub(super) signaled: bool,
    pub(super) perm_fd: Option<i32>,
    pub(super) perm_shared: *mut AtomicU32,
    /// Temporary imported payload (OPAQUE_FD -> temp_shared, SYNC_FD -> pollable fd or -1).
    pub(super) temp_fd: Option<i32>,
    pub(super) temp_shared: *mut AtomicU32,
    pub(super) temp_is_sync_fd: bool,
    /// Sync FDs exported while the fence had a pending signal (copy transference).
    pub(super) transferred_sync_efds: Vec<i32>,
}

unsafe impl Send for FenceInner {}

/// Cached OS virtual memory page size (4096 on Linux x86_64, 16384 on 16KB-page Android ARM64).
#[inline]
pub fn os_page_size() -> usize {
    pub(super) static PAGE_SIZE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if ps >= 4096 && (ps as usize).is_power_of_two() {
            ps as usize
        } else {
            4096
        }
    })
}

#[inline]
pub fn try_align_up_page(size: usize) -> Option<usize> {
    let ps = os_page_size();
    let mask = ps - 1;
    let base = size.max(ps);
    let rounded = base.checked_add(mask)? & !mask;
    // Reject values that would wrap signed `off_t` / `isize` in `ftruncate`/`mmap`.
    if rounded == 0 || rounded > (isize::MAX as usize) {
        return None;
    }
    Some(rounded)
}

#[allow(dead_code)]
#[inline]
pub fn align_up_page(size: usize) -> usize {
    try_align_up_page(size).unwrap_or_else(os_page_size)
}

pub(super) fn create_fence_memfd(signaled: bool) -> Option<(i32, *mut AtomicU32)> {
    let ps = os_page_size();
    unsafe {
        let fd = libc::memfd_create(
            c"vrooom-fence".as_ptr(),
            libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
        );
        if fd < 0 {
            return None;
        }
        if libc::ftruncate(fd, ps as libc::off_t) != 0 {
            libc::close(fd);
            return None;
        }
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            let _ = libc::fcntl(
                fd,
                libc::F_ADD_SEALS,
                libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL,
            );
        }
        let ptr = libc::mmap(
            core::ptr::null_mut(),
            ps,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            0,
        );
        if ptr == libc::MAP_FAILED || ptr.is_null() {
            libc::close(fd);
            return None;
        }
        let atom = ptr as *mut AtomicU32;
        (*atom).store(u32::from(signaled), Ordering::SeqCst);
        Some((fd, atom))
    }
}

pub(super) fn map_fence_memfd(fd: i32) -> Option<*mut AtomicU32> {
    if fd < 0 {
        return None;
    }
    let ps = os_page_size();
    unsafe {
        // Confirm/apply `F_SEAL_SHRINK` BEFORE `fstat` so a peer cannot race `ftruncate(fd, 0)`
        // between the size check and sealing (eliminating shrink-TOCTOU `SIGBUS`).
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            let seals = libc::fcntl(fd, libc::F_GET_SEALS);
            if seals < 0 {
                return None;
            }
            if (seals & libc::F_SEAL_SHRINK) == 0 {
                let _ = libc::fcntl(fd, libc::F_ADD_SEALS, libc::F_SEAL_SHRINK);
                let seals2 = libc::fcntl(fd, libc::F_GET_SEALS);
                if seals2 < 0 || (seals2 & libc::F_SEAL_SHRINK) == 0 {
                    return None;
                }
            }
        }
        let mut st: libc::stat = core::mem::zeroed();
        if libc::fstat(fd, &mut st) != 0 || st.st_size < (ps as libc::off_t) {
            return None;
        }
        let ptr = libc::mmap(
            core::ptr::null_mut(),
            ps,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            0,
        );
        if ptr == libc::MAP_FAILED || ptr.is_null() {
            None
        } else {
            Some(ptr as *mut AtomicU32)
        }
    }
}

pub struct FenceState {
    pub(super) inner: Mutex<FenceInner>,
    pub(super) cv: Condvar,
    pub(super) wake_notify: Option<Arc<WakeNotify>>,
}

impl Drop for FenceState {
    fn drop(&mut self) {
        if let Ok(mut g) = self.inner.lock() {
            if !g.perm_shared.is_null() {
                unsafe {
                    libc::munmap(g.perm_shared as *mut c_void, os_page_size());
                }
                g.perm_shared = core::ptr::null_mut();
            }
            if let Some(fd) = g.perm_fd.take() {
                if fd >= 0 {
                    unsafe { libc::close(fd) };
                }
            }
            if !g.temp_shared.is_null() {
                unsafe {
                    libc::munmap(g.temp_shared as *mut c_void, os_page_size());
                }
                g.temp_shared = core::ptr::null_mut();
            }
            if let Some(fd) = g.temp_fd.take() {
                if fd >= 0 {
                    unsafe { libc::close(fd) };
                }
            }
            for fd in g.transferred_sync_efds.drain(..) {
                if fd >= 0 {
                    unsafe { libc::close(fd) };
                }
            }
        }
    }
}

impl FenceState {
    #[allow(dead_code)]
    pub fn new(signaled: bool) -> Self {
        Self::new_with_export(signaled, 0)
    }

    pub fn new_with_export(
        signaled: bool,
        export_handle_types: sys::VkExternalFenceHandleTypeFlags,
    ) -> Self {
        Self::new_with_export_and_wake(signaled, export_handle_types, None)
    }

    pub fn new_with_export_and_wake(
        signaled: bool,
        export_handle_types: sys::VkExternalFenceHandleTypeFlags,
        wake_notify: Option<Arc<WakeNotify>>,
    ) -> Self {
        let (perm_fd, perm_shared) =
            if (export_handle_types & sys::VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT) != 0 {
                match create_fence_memfd(signaled) {
                    Some((fd, ptr)) => (Some(fd), ptr),
                    None => (None, core::ptr::null_mut()),
                }
            } else {
                (None, core::ptr::null_mut())
            };
        Self {
            inner: Mutex::new(FenceInner {
                signaled,
                perm_fd,
                perm_shared,
                temp_fd: None,
                temp_shared: core::ptr::null_mut(),
                temp_is_sync_fd: false,
                transferred_sync_efds: Vec::new(),
            }),
            cv: Condvar::new(),
            wake_notify,
        }
    }

    pub(super) fn is_signaled_locked(g: &FenceInner) -> bool {
        if let Some(tfd) = g.temp_fd {
            if g.temp_is_sync_fd {
                return crate::sync_file::sync_file_is_signaled(tfd);
            }
            if !g.temp_shared.is_null() {
                return unsafe { (*g.temp_shared).load(Ordering::Acquire) != 0 };
            }
        }
        if !g.perm_shared.is_null() {
            return unsafe { (*g.perm_shared).load(Ordering::Acquire) != 0 };
        }
        g.signaled
    }

    pub fn signal(&self) {
        {
            let mut g = self.inner.lock().unpoisoned();
            if !g.transferred_sync_efds.is_empty() {
                let one: u64 = 1;
                for fd in g.transferred_sync_efds.drain(..) {
                    if fd >= 0 {
                        unsafe {
                            let _ = libc::write(fd, (&one as *const u64) as *const c_void, 8);
                            libc::close(fd);
                        }
                    }
                }
                self.cv.notify_all();
                drop(g);
                if let Some(ref wn) = self.wake_notify {
                    wn.notify_all();
                }
                return;
            }
            if g.temp_fd.is_some() {
                if g.temp_is_sync_fd {
                    // Replace temporary sync_fd with already-signaled sentinel (-1).
                    if let Some(old) = g.temp_fd.replace(-1) {
                        if old >= 0 {
                            unsafe { libc::close(old) };
                        }
                    }
                } else if !g.temp_shared.is_null() {
                    unsafe { (*g.temp_shared).store(1, Ordering::Release) };
                }
            } else if !g.perm_shared.is_null() {
                unsafe { (*g.perm_shared).store(1, Ordering::Release) };
            } else {
                g.signaled = true;
            }
            self.cv.notify_all();
        }
        if let Some(ref wn) = self.wake_notify {
            wn.notify_all();
        }
    }

    pub fn reset(&self) {
        let mut g = self.inner.lock().unpoisoned();
        for fd in g.transferred_sync_efds.drain(..) {
            if fd >= 0 {
                unsafe { libc::close(fd) };
            }
        }
        if g.temp_fd.is_some() {
            // Per Vulkan §7.3.2, resetting a fence with a temporary imported payload restores
            // its permanent payload (and resets it).
            if !g.temp_shared.is_null() {
                unsafe { libc::munmap(g.temp_shared as *mut c_void, os_page_size()) };
                g.temp_shared = core::ptr::null_mut();
            }
            if let Some(fd) = g.temp_fd.take() {
                if fd >= 0 {
                    unsafe { libc::close(fd) };
                }
            }
            g.temp_is_sync_fd = false;
        }
        if !g.perm_shared.is_null() {
            unsafe { (*g.perm_shared).store(0, Ordering::Release) };
        }
        g.signaled = false;
    }

    pub fn is_signaled(&self) -> bool {
        let g = self.inner.lock().unpoisoned();
        Self::is_signaled_locked(&g)
    }

    #[inline]
    pub fn has_external_wait(&self) -> bool {
        let g = self.inner.lock().unpoisoned();
        g.temp_is_sync_fd || !g.temp_shared.is_null() || !g.perm_shared.is_null()
    }

    pub fn wait_until(&self, deadline: Option<Instant>, zero_timeout: bool) -> bool {
        loop {
            let sync_poll_fd: Option<i32>;
            let shared_poll: bool;
            {
                let mut g = self.inner.lock().unpoisoned();
                if Self::is_signaled_locked(&g) {
                    return true;
                }
                if zero_timeout {
                    return false;
                }
                if g.temp_is_sync_fd {
                    // Dup the FD under the mutex so a concurrent reset/destroy can never close
                    // the FD out from under our unlocked poll().
                    sync_poll_fd = match g.temp_fd {
                        Some(fd) if fd >= 0 => {
                            let d = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
                            if d >= 0 {
                                Some(d)
                            } else {
                                return false;
                            }
                        }
                        other => other,
                    };
                    shared_poll = false;
                } else if !g.temp_shared.is_null() || !g.perm_shared.is_null() {
                    sync_poll_fd = None;
                    shared_poll = true;
                } else {
                    match deadline {
                        None => {
                            while !Self::is_signaled_locked(&g) {
                                g = self.cv.wait(g).unpoisoned();
                            }
                            return true;
                        }
                        Some(dl) => {
                            let now = Instant::now();
                            if now >= dl {
                                return false;
                            }
                            let (guard, _) = self
                                .cv
                                .wait_timeout_while(g, dl - now, |inner| {
                                    !Self::is_signaled_locked(inner)
                                })
                                .unpoisoned();
                            return Self::is_signaled_locked(&guard);
                        }
                    }
                }
            }
            if let Some(fd) = sync_poll_fd {
                if fd < 0 {
                    return true;
                }
                let ms: i32 = match deadline {
                    None => -1,
                    Some(dl) => {
                        let now = Instant::now();
                        if now >= dl {
                            unsafe { libc::close(fd) };
                            return false;
                        }
                        let rem = dl - now;
                        let ceil_ms = rem.as_nanos().div_ceil(1_000_000);
                        ceil_ms.clamp(1, i32::MAX as u128) as i32
                    }
                };
                let ok = crate::sync_file::sync_file_wait(fd, ms);
                unsafe { libc::close(fd) };
                if ok {
                    return true;
                }
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        return false;
                    }
                }
            } else if shared_poll {
                if let Some(dl) = deadline {
                    let now = Instant::now();
                    if now >= dl {
                        return false;
                    }
                    let rem = dl - now;
                    let g = self.inner.lock().unpoisoned();
                    if Self::is_signaled_locked(&g) {
                        return true;
                    }
                    let _ = self
                        .cv
                        .wait_timeout(g, rem.min(Duration::from_millis(1)))
                        .unpoisoned();
                } else {
                    let g = self.inner.lock().unpoisoned();
                    if Self::is_signaled_locked(&g) {
                        return true;
                    }
                    let _ = self
                        .cv
                        .wait_timeout(g, Duration::from_millis(1))
                        .unpoisoned();
                }
            }
        }
    }

    pub fn wait_ns(&self, timeout_ns: u64) -> bool {
        let deadline = if timeout_ns == u64::MAX {
            None
        } else {
            Instant::now().checked_add(Duration::from_nanos(timeout_ns))
        };
        self.wait_until(deadline, timeout_ns == 0)
    }

    /// Wait on multiple fences with a single shared deadline.
    /// - `wait_all == true`: waits until EVERY fence is signaled (without multiplying timeout by N).
    /// - `wait_all == false`: waits on the shared `wake_notify` condvar until ANY fence is
    ///   signaled (never deadlocking on an unsignaled `fences[0]` when `fences[1]` signals!).
    pub fn wait_many(
        fences: &[Arc<FenceState>],
        wait_all: bool,
        timeout_ns: u64,
        wake_notify: &WakeNotify,
    ) -> bool {
        if fences.is_empty() {
            return true;
        }
        let deadline = if timeout_ns == u64::MAX {
            None
        } else {
            Instant::now().checked_add(Duration::from_nanos(timeout_ns))
        };
        if wait_all {
            for f in fences {
                if !f.wait_until(deadline, timeout_ns == 0) {
                    return false;
                }
            }
            return true;
        }
        // waitAll == VK_FALSE
        if fences.len() == 1 {
            return fences[0].wait_until(deadline, timeout_ns == 0);
        }
        loop {
            if fences.iter().any(|f| f.is_signaled()) {
                return true;
            }
            if timeout_ns == 0 {
                return false;
            }
            let any_ext = fences.iter().any(|f| f.has_external_wait());
            let g = wake_notify.lock.lock().unpoisoned();
            // Re-check under wake_notify.lock to close any lost-wakeup window with `signal()`.
            if fences.iter().any(|f| f.is_signaled()) {
                return true;
            }
            match deadline {
                None => {
                    if any_ext {
                        let _ = wake_notify
                            .cv
                            .wait_timeout(g, Duration::from_millis(1))
                            .unpoisoned();
                    } else {
                        drop(wake_notify.cv.wait(g).unpoisoned());
                    }
                }
                Some(dl) => {
                    let now = Instant::now();
                    if now >= dl {
                        return false;
                    }
                    let mut rem = dl - now;
                    if any_ext {
                        rem = rem.min(Duration::from_millis(1));
                    }
                    let _ = wake_notify.cv.wait_timeout(g, rem).unpoisoned();
                }
            }
        }
    }

    pub fn export_fd(&self, handle_type: sys::VkExternalFenceHandleTypeFlagBits) -> Option<i32> {
        let mut g = self.inner.lock().unpoisoned();
        if handle_type == sys::VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT {
            #[cfg(target_os = "android")]
            {
                // On Android, libui::Fence / libsync::sync_merge / drm_hwcomposer require either
                // a real kernel sync_file FD or -1 (already signaled). Returning an eventfd fails
                // SYNC_IOC_FILE_INFO / SYNC_IOC_MERGE with ENOTTY and causes HWC3 BAD_DISPLAY.
                // Caller (`get_fence_fd_khr`) has already waited for device idle so any pending
                // VROOOM work is complete. Preserve a real imported kernel sync_file if still
                // pending; otherwise consume/reset the payload (copy transference) and return -1.
                if g.temp_is_sync_fd {
                    if let Some(tfd) = g.temp_fd.take() {
                        g.temp_is_sync_fd = false;
                        if tfd >= 0
                            && crate::sync_file::is_sync_file(tfd)
                            && !crate::sync_file::sync_file_is_signaled(tfd)
                        {
                            return Some(tfd);
                        }
                        if tfd >= 0 {
                            unsafe { libc::close(tfd) };
                        }
                    }
                }
                if g.temp_fd.is_some() {
                    if !g.temp_shared.is_null() {
                        unsafe { libc::munmap(g.temp_shared as *mut c_void, os_page_size()) };
                        g.temp_shared = core::ptr::null_mut();
                    }
                    if let Some(fd) = g.temp_fd.take() {
                        if fd >= 0 {
                            unsafe { libc::close(fd) };
                        }
                    }
                    g.temp_is_sync_fd = false;
                }
                if !g.perm_shared.is_null() {
                    unsafe { (*g.perm_shared).store(0, Ordering::Release) };
                }
                g.signaled = false;
                return Some(-1);
            }
            #[cfg(not(target_os = "android"))]
            {
                let already_sig = Self::is_signaled_locked(&g);
                if already_sig {
                    // Copy transference resets the source fence payload.
                    if g.temp_fd.is_some() {
                        if !g.temp_shared.is_null() {
                            unsafe { libc::munmap(g.temp_shared as *mut c_void, os_page_size()) };
                            g.temp_shared = core::ptr::null_mut();
                        }
                        if let Some(fd) = g.temp_fd.take() {
                            if fd >= 0 {
                                unsafe { libc::close(fd) };
                            }
                        }
                        g.temp_is_sync_fd = false;
                    }
                    if !g.perm_shared.is_null() {
                        unsafe { (*g.perm_shared).store(0, Ordering::Release) };
                    }
                    g.signaled = false;
                    let efd = unsafe { libc::eventfd(1, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
                    return (efd >= 0).then_some(efd);
                }
                if g.temp_is_sync_fd {
                    if let Some(tfd) = g.temp_fd.take() {
                        g.temp_is_sync_fd = false;
                        if tfd >= 0 {
                            return Some(tfd);
                        }
                        let efd =
                            unsafe { libc::eventfd(1, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
                        return (efd >= 0).then_some(efd);
                    }
                }
                // Pending signal: transfer completion to a fresh eventfd so future signal() wakes it.
                let efd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
                if efd < 0 {
                    return None;
                }
                let dup = unsafe { libc::fcntl(efd, libc::F_DUPFD_CLOEXEC, 0) };
                if dup < 0 {
                    unsafe { libc::close(efd) };
                    return None;
                }
                g.transferred_sync_efds.push(efd);
                Some(dup)
            }
        } else {
            // OPAQUE_FD_BIT: reference transference via shared memfd page.
            if g.perm_fd.is_none() {
                let (fd, ptr) = create_fence_memfd(g.signaled)?;
                g.perm_fd = Some(fd);
                g.perm_shared = ptr;
            }
            let fd = g.perm_fd?;
            let dup = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
            (dup >= 0).then_some(dup)
        }
    }

    pub fn import_fd(
        &self,
        fd: i32,
        handle_type: sys::VkExternalFenceHandleTypeFlagBits,
        temporary: bool,
    ) -> bool {
        let mut g = self.inner.lock().unpoisoned();
        if handle_type == sys::VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT {
            if !g.temp_shared.is_null() {
                unsafe { libc::munmap(g.temp_shared as *mut c_void, os_page_size()) };
                g.temp_shared = core::ptr::null_mut();
            }
            if let Some(old) = g.temp_fd.take() {
                if old >= 0 {
                    unsafe { libc::close(old) };
                }
            }
            // Per Vulkan spec, fd == -1 means already-signaled sync_fd.
            g.temp_fd = Some(fd);
            g.temp_is_sync_fd = true;
            self.cv.notify_all();
            drop(g);
            if let Some(ref wn) = self.wake_notify {
                wn.notify_all();
            }
            true
        } else if handle_type == sys::VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT && fd >= 0 {
            let Some(ptr) = map_fence_memfd(fd) else {
                return false;
            };
            if temporary {
                if !g.temp_shared.is_null() {
                    unsafe { libc::munmap(g.temp_shared as *mut c_void, os_page_size()) };
                }
                if let Some(old) = g.temp_fd.take() {
                    if old >= 0 {
                        unsafe { libc::close(old) };
                    }
                }
                g.temp_fd = Some(fd);
                g.temp_shared = ptr;
                g.temp_is_sync_fd = false;
            } else {
                if !g.perm_shared.is_null() {
                    unsafe { libc::munmap(g.perm_shared as *mut c_void, os_page_size()) };
                }
                if let Some(old) = g.perm_fd.take() {
                    if old >= 0 {
                        unsafe { libc::close(old) };
                    }
                }
                g.perm_fd = Some(fd);
                g.perm_shared = ptr;
            }
            self.cv.notify_all();
            drop(g);
            if let Some(ref wn) = self.wake_notify {
                wn.notify_all();
            }
            true
        } else {
            false
        }
    }
}

/// Shared wakeup notifier for both the CP thread (new submits / host timeline signals)
/// and `vkWaitSemaphores` (multi-semaphore timeline waits).
pub struct WakeNotify {
    pub lock: Mutex<u64>,
    pub cv: Condvar,
}

impl WakeNotify {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            lock: Mutex::new(0),
            cv: Condvar::new(),
        })
    }

    pub fn notify_all(&self) {
        let mut g = self.lock.lock().unpoisoned();
        *g = g.wrapping_add(1);
        self.cv.notify_all();
    }
}

pub(super) struct SemaphoreInner {
    pub(super) signaled: bool,
    pub(super) is_timeline: bool,
    pub(super) counter: u64,
    pub(super) perm_fd: Option<i32>,
    /// Temporary imported sync_fd (Some(-1) = already-signaled per Vulkan spec).
    pub(super) temp_fd: Option<i32>,
    /// Optional MAP_SHARED 4KB memfd page holding an `AtomicU64` timeline counter
    /// for cross-device / cross-instance `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT`.
    pub(super) shared_counter: *mut AtomicU64,
}

unsafe impl Send for SemaphoreInner {}

pub(super) fn create_timeline_memfd(initial_value: u64) -> Option<(i32, *mut AtomicU64)> {
    let ps = os_page_size();
    unsafe {
        let fd = libc::memfd_create(
            c"vrooom-tl-sem".as_ptr(),
            libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
        );
        if fd < 0 {
            return None;
        }
        if libc::ftruncate(fd, ps as libc::off_t) != 0 {
            libc::close(fd);
            return None;
        }
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            let _ = libc::fcntl(
                fd,
                libc::F_ADD_SEALS,
                libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL,
            );
        }
        let ptr = libc::mmap(
            core::ptr::null_mut(),
            ps,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            0,
        );
        if ptr == libc::MAP_FAILED {
            libc::close(fd);
            return None;
        }
        let atom_ptr = ptr as *mut AtomicU64;
        (*atom_ptr).store(initial_value, Ordering::SeqCst);
        Some((fd, atom_ptr))
    }
}

pub(super) fn map_timeline_memfd(fd: i32) -> Option<*mut AtomicU64> {
    if fd < 0 {
        return None;
    }
    let ps = os_page_size();
    unsafe {
        // Confirm/apply `F_SEAL_SHRINK` BEFORE `fstat` so a peer cannot race `ftruncate(fd, 0)`
        // between the size check and sealing (eliminating shrink-TOCTOU `SIGBUS`).
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            let seals = libc::fcntl(fd, libc::F_GET_SEALS);
            if seals < 0 {
                return None;
            }
            if (seals & libc::F_SEAL_SHRINK) == 0 {
                let _ = libc::fcntl(fd, libc::F_ADD_SEALS, libc::F_SEAL_SHRINK);
                let seals2 = libc::fcntl(fd, libc::F_GET_SEALS);
                if seals2 < 0 || (seals2 & libc::F_SEAL_SHRINK) == 0 {
                    return None;
                }
            }
        }
        let mut st: libc::stat = core::mem::zeroed();
        if libc::fstat(fd, &mut st) != 0 || st.st_size < (ps as libc::off_t) {
            return None;
        }
        let ptr = libc::mmap(
            core::ptr::null_mut(),
            ps,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            0,
        );
        if ptr == libc::MAP_FAILED {
            None
        } else {
            Some(ptr as *mut AtomicU64)
        }
    }
}

pub struct SemaphoreState {
    pub(super) inner: Mutex<SemaphoreInner>,
    pub(super) cv: Condvar,
    pub(super) wake_notify: Option<Arc<WakeNotify>>,
}

impl Drop for SemaphoreState {
    fn drop(&mut self) {
        if let Ok(mut g) = self.inner.lock() {
            if !g.shared_counter.is_null() {
                unsafe {
                    libc::munmap(g.shared_counter as *mut c_void, os_page_size());
                }
                g.shared_counter = core::ptr::null_mut();
            }
            if let Some(fd) = g.perm_fd.take() {
                if fd >= 0 {
                    unsafe { libc::close(fd) };
                }
            }
            if let Some(fd) = g.temp_fd.take() {
                if fd >= 0 {
                    unsafe { libc::close(fd) };
                }
            }
        }
    }
}

impl SemaphoreState {
    #[allow(dead_code)]
    pub fn new_with_export(exportable: bool) -> Self {
        Self::new_with_export_and_wake(exportable, None)
    }

    pub fn new_with_export_and_wake(
        exportable: bool,
        wake_notify: Option<Arc<WakeNotify>>,
    ) -> Self {
        let perm_fd = if exportable {
            let efd = unsafe {
                libc::eventfd(
                    0,
                    libc::EFD_CLOEXEC | libc::EFD_NONBLOCK | libc::EFD_SEMAPHORE,
                )
            };
            if efd >= 0 {
                Some(efd)
            } else {
                None
            }
        } else {
            None
        };
        Self {
            inner: Mutex::new(SemaphoreInner {
                signaled: false,
                is_timeline: false,
                counter: 0,
                perm_fd,
                temp_fd: None,
                shared_counter: core::ptr::null_mut(),
            }),
            cv: Condvar::new(),
            wake_notify,
        }
    }

    pub fn new_timeline(
        initial_value: u64,
        exportable: bool,
        wake_notify: Arc<WakeNotify>,
    ) -> Self {
        let (perm_fd, shared_counter) = if exportable {
            match create_timeline_memfd(initial_value) {
                Some((fd, ptr)) => (Some(fd), ptr),
                None => (None, core::ptr::null_mut()),
            }
        } else {
            (None, core::ptr::null_mut())
        };
        Self {
            inner: Mutex::new(SemaphoreInner {
                signaled: false,
                is_timeline: true,
                counter: initial_value,
                perm_fd,
                temp_fd: None,
                shared_counter,
            }),
            cv: Condvar::new(),
            wake_notify: Some(wake_notify),
        }
    }

    #[inline]
    pub fn is_timeline(&self) -> bool {
        self.inner.lock().unpoisoned().is_timeline
    }

    #[inline]
    pub fn has_external_timeline(&self) -> bool {
        !self.inner.lock().unpoisoned().shared_counter.is_null()
    }

    #[inline]
    pub fn get_counter_value(&self) -> u64 {
        let g = self.inner.lock().unpoisoned();
        if !g.shared_counter.is_null() {
            unsafe { (*g.shared_counter).load(Ordering::Acquire) }
        } else {
            g.counter
        }
    }

    pub fn signal_timeline(&self, value: u64) {
        {
            let mut g = self.inner.lock().unpoisoned();
            if !g.shared_counter.is_null() {
                unsafe {
                    (*g.shared_counter).fetch_max(value, Ordering::AcqRel);
                }
            }
            if value > g.counter {
                g.counter = value;
            }
            self.cv.notify_all();
        }
        if let Some(ref wn) = self.wake_notify {
            wn.notify_all();
        }
    }

    #[inline]
    pub fn is_binary_ready_nonblocking(&self) -> bool {
        let g = self.inner.lock().unpoisoned();
        if g.is_timeline {
            return true;
        }
        if let Some(tfd) = g.temp_fd {
            return crate::sync_file::sync_file_is_signaled(tfd);
        }
        if let Some(pfd_fd) = g.perm_fd {
            let mut pfd = libc::pollfd {
                fd: pfd_fd,
                events: libc::POLLIN,
                revents: 0,
            };
            return unsafe { libc::poll(&mut pfd, 1, 0) > 0 };
        }
        g.signaled
    }

    pub fn signal(&self) {
        {
            let mut g = self.inner.lock().unpoisoned();
            if let Some(tfd) = g.temp_fd {
                if tfd >= 0 {
                    if crate::sync_file::is_sync_file(tfd) {
                        // Kernel sync_file FDs cannot be signaled from userspace; per Vulkan
                        // SYNC_FD temporary-payload semantics, replace the stale unsignaled
                        // sync_file with `-1` (already-signaled sync_file sentinel).
                        unsafe { libc::close(tfd) };
                        g.temp_fd = Some(-1);
                    } else {
                        let one: u64 = 1;
                        unsafe {
                            let _ = libc::write(tfd, (&one as *const u64) as *const c_void, 8);
                        }
                    }
                }
            } else {
                g.signaled = true;
                if let Some(efd) = g.perm_fd {
                    let one: u64 = 1;
                    unsafe {
                        let _ = libc::write(efd, (&one as *const u64) as *const c_void, 8);
                    }
                }
            }
            self.cv.notify_all();
        }
        if let Some(ref wn) = self.wake_notify {
            wn.notify_all();
        }
    }

    pub fn wait_and_consume(&self, shutdown: &AtomicBool) {
        // Check external FD payload first so cross-device waits synchronize properly.
        // Dup `perm_fd` under lock so concurrent import/destroy can never close our polled FD.
        let ext_wait = {
            let mut g = self.inner.lock().unpoisoned();
            if let Some(tfd) = g.temp_fd.take() {
                Some((tfd, true))
            } else if let Some(pfd) = g.perm_fd {
                g.signaled = false;
                let dup_pfd = unsafe { libc::fcntl(pfd, libc::F_DUPFD_CLOEXEC, 0) };
                if dup_pfd >= 0 {
                    Some((dup_pfd, true))
                } else {
                    None
                }
            } else {
                while !g.signaled && !shutdown.load(Ordering::Acquire) {
                    let (guard, _) = self
                        .cv
                        .wait_timeout(g, Duration::from_millis(2))
                        .unpoisoned();
                    g = guard;
                }
                g.signaled = false;
                None
            }
        };

        if let Some((fd, close_after)) = ext_wait {
            let t0 = if crate::stats::enabled() {
                Some(Instant::now())
            } else {
                None
            };
            if fd >= 0 {
                while !shutdown.load(Ordering::Acquire) {
                    if crate::sync_file::sync_file_wait(fd, 50) {
                        break;
                    }
                }
                unsafe {
                    if !crate::sync_file::is_sync_file(fd) {
                        let mut val: u64 = 0;
                        let _ = libc::read(fd, (&mut val as *mut u64) as *mut c_void, 8);
                    }
                    if close_after {
                        libc::close(fd);
                    }
                }
            }
            if let Some(t0) = t0 {
                crate::stats::STATS
                    .sem_waits
                    .fetch_add(1, Ordering::Relaxed);
                crate::stats::STATS
                    .cp_sem_wait_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
    }

    pub fn export_fd(
        &self,
        handle_type: sys::VkExternalSemaphoreHandleTypeFlagBits,
    ) -> Option<i32> {
        let mut g = self.inner.lock().unpoisoned();
        if g.is_timeline {
            if handle_type != sys::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT {
                return None;
            }
            if g.perm_fd.is_none() {
                let (fd, ptr) = create_timeline_memfd(g.counter)?;
                g.perm_fd = Some(fd);
                g.shared_counter = ptr;
            }
            let fd = g.perm_fd?;
            let dup = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
            return (dup >= 0).then_some(dup);
        }
        if handle_type == sys::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT {
            #[cfg(target_os = "android")]
            {
                // On Android, libui::Fence / libsync::sync_merge / drm_hwcomposer require either
                // a real kernel sync_file FD or -1 (already signaled), never an eventfd.
                // Caller (`get_semaphore_fd_khr`) has already waited for device idle.
                if let Some(tfd) = g.temp_fd.take() {
                    if tfd >= 0
                        && crate::sync_file::is_sync_file(tfd)
                        && !crate::sync_file::sync_file_is_signaled(tfd)
                    {
                        return Some(tfd);
                    }
                    if tfd >= 0 {
                        unsafe { libc::close(tfd) };
                    }
                }
                if let Some(efd) = g.perm_fd {
                    let mut val: u64 = 0;
                    let _ = unsafe { libc::read(efd, (&mut val as *mut u64) as *mut c_void, 8) };
                }
                g.signaled = false;
                return Some(-1);
            }
            #[cfg(not(target_os = "android"))]
            {
                // Check whether already signaled (locally or via eventfd).
                let mut is_sig = g.signaled;
                if let Some(efd) = g.perm_fd {
                    let mut val: u64 = 0;
                    let n = unsafe { libc::read(efd, (&mut val as *mut u64) as *mut c_void, 8) };
                    if n == 8 && val > 0 {
                        is_sig = true;
                    }
                }
                if is_sig {
                    g.signaled = false;
                    let efd = unsafe { libc::eventfd(1, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
                    return (efd >= 0).then_some(efd);
                }
                let efd = match g.perm_fd {
                    Some(fd) => fd,
                    None => {
                        let fd =
                            unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
                        if fd < 0 {
                            return None;
                        }
                        g.perm_fd = Some(fd);
                        fd
                    }
                };
                let dup = unsafe { libc::fcntl(efd, libc::F_DUPFD_CLOEXEC, 0) };
                (dup >= 0).then_some(dup)
            }
        } else {
            // OPAQUE_FD_BIT: export temporary payload if active, else share permanent eventfd.
            if let Some(tfd) = g.temp_fd {
                if tfd >= 0 {
                    let dup = unsafe { libc::fcntl(tfd, libc::F_DUPFD_CLOEXEC, 0) };
                    return (dup >= 0).then_some(dup);
                }
            }
            let efd = match g.perm_fd {
                Some(fd) => fd,
                None => {
                    let init = if g.signaled { 1 } else { 0 };
                    let fd = unsafe { libc::eventfd(init, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
                    if fd < 0 {
                        return None;
                    }
                    g.perm_fd = Some(fd);
                    fd
                }
            };
            let dup = unsafe { libc::fcntl(efd, libc::F_DUPFD_CLOEXEC, 0) };
            (dup >= 0).then_some(dup)
        }
    }

    pub fn import_fd(
        &self,
        fd: i32,
        handle_type: sys::VkExternalSemaphoreHandleTypeFlagBits,
        temporary: bool,
    ) -> bool {
        let mut g = self.inner.lock().unpoisoned();
        if g.is_timeline {
            if handle_type != sys::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT || fd < 0 {
                return false;
            }
            // Validate & mmap before transferring ownership or touching existing payload;
            // per Vulkan spec, caller retains `fd` on VK_ERROR_INVALID_EXTERNAL_HANDLE.
            let Some(ptr) = map_timeline_memfd(fd) else {
                return false;
            };
            if !g.shared_counter.is_null() {
                unsafe {
                    libc::munmap(g.shared_counter as *mut c_void, os_page_size());
                }
            }
            if let Some(old) = g.perm_fd.take() {
                if old >= 0 {
                    unsafe { libc::close(old) };
                }
            }
            g.shared_counter = ptr;
            g.perm_fd = Some(fd);
            self.cv.notify_all();
            drop(g);
            if let Some(ref wn) = self.wake_notify {
                wn.notify_all();
            }
            return true;
        }
        let is_sync_fd = handle_type == sys::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        let is_opaque_fd = handle_type == sys::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        if !is_sync_fd && !is_opaque_fd {
            return false;
        }
        if !is_sync_fd && fd < 0 {
            return false;
        }
        if temporary || is_sync_fd {
            if let Some(old) = g.temp_fd.take() {
                if old >= 0 {
                    unsafe { libc::close(old) };
                }
            }
            g.temp_fd = Some(fd);
        } else {
            if let Some(old) = g.perm_fd.take() {
                if old >= 0 {
                    unsafe { libc::close(old) };
                }
            }
            g.perm_fd = Some(fd);
            g.signaled = false;
        }
        self.cv.notify_all();
        drop(g);
        if let Some(ref wn) = self.wake_notify {
            wn.notify_all();
        }
        true
    }
}

pub struct EventState {
    pub(super) signaled: Mutex<bool>,
    pub(super) cv: Condvar,
}

impl EventState {
    pub fn new() -> Self {
        Self {
            signaled: Mutex::new(false),
            cv: Condvar::new(),
        }
    }

    pub fn set(&self) {
        let mut g = self.signaled.lock().unpoisoned();
        *g = true;
        self.cv.notify_all();
    }

    pub fn reset(&self) {
        let mut g = self.signaled.lock().unpoisoned();
        *g = false;
    }

    pub fn is_set(&self) -> bool {
        *self.signaled.lock().unpoisoned()
    }

    /// Wait up to `timeout` for the event to become signaled; returns `true` if set.
    pub fn wait_timeout_until_set(&self, shutdown: &AtomicBool, timeout: Duration) -> bool {
        let g = self.signaled.lock().unpoisoned();
        if *g || shutdown.load(Ordering::Acquire) {
            return *g;
        }
        let (ng, _) = self.cv.wait_timeout(g, timeout).unpoisoned();
        *ng
    }
}

pub struct QueryPoolState {
    pub query_type: sys::VkQueryType,
    #[allow(dead_code)]
    pub query_count: u32,
    pub pipeline_statistics: sys::VkQueryPipelineStatisticFlags,
    pub counters_per_query: usize,
    pub values: Box<[AtomicU64]>,
    pub available: Box<[AtomicBool]>,
}

impl QueryPoolState {
    pub fn try_new(
        query_type: sys::VkQueryType,
        query_count: u32,
        pipeline_statistics: sys::VkQueryPipelineStatisticFlags,
    ) -> Option<Self> {
        const MAX_QUERY_COUNT: usize = 1 << 20;
        let n = query_count as usize;
        if n > MAX_QUERY_COUNT {
            return None;
        }
        let counters_per_query = if query_type == sys::VK_QUERY_TYPE_PIPELINE_STATISTICS {
            pipeline_statistics.count_ones().max(1) as usize
        } else if query_type == sys::VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT {
            2
        } else {
            1
        };
        let total_values = n.checked_mul(counters_per_query)?;
        let mut values = Vec::new();
        values.try_reserve_exact(total_values).ok()?;
        for _ in 0..total_values {
            values.push(AtomicU64::new(0));
        }
        let mut available = Vec::new();
        available.try_reserve_exact(n).ok()?;
        for _ in 0..n {
            available.push(AtomicBool::new(false));
        }
        Some(Self {
            query_type,
            query_count,
            pipeline_statistics,
            counters_per_query,
            values: values.into_boxed_slice(),
            available: available.into_boxed_slice(),
        })
    }

    #[inline]
    pub fn stat_counter(
        &self,
        query: u32,
        stat_bit: sys::VkQueryPipelineStatisticFlagBits,
    ) -> Option<&AtomicU64> {
        if self.query_type != sys::VK_QUERY_TYPE_PIPELINE_STATISTICS
            || (self.pipeline_statistics & stat_bit) == 0
        {
            return None;
        }
        let slot = (self.pipeline_statistics & (stat_bit - 1)).count_ones() as usize;
        let idx = (query as usize) * self.counters_per_query + slot;
        self.values.get(idx)
    }

    #[inline]
    pub fn add_stat(
        &self,
        query: u32,
        stat_bit: sys::VkQueryPipelineStatisticFlagBits,
        delta: u64,
    ) {
        if delta != 0 {
            if let Some(c) = self.stat_counter(query, stat_bit) {
                c.fetch_add(delta, Ordering::Relaxed);
            }
        }
    }

    pub fn reset(&self, first: u32, count: u32) {
        let start = (first as usize).min(self.available.len());
        let end = start
            .saturating_add(count as usize)
            .min(self.available.len());
        for q in start..end {
            let base = q * self.counters_per_query;
            for k in 0..self.counters_per_query {
                self.values[base + k].store(0, Ordering::Release);
            }
            self.available[q].store(false, Ordering::Release);
        }
    }

    pub fn all_available(&self, first: u32, count: u32) -> bool {
        let start = first as usize;
        let end = start.saturating_add(count as usize);
        if end > self.available.len() {
            return false;
        }
        for i in start..end {
            if !self.available[i].load(Ordering::Acquire) {
                return false;
            }
        }
        true
    }

    pub fn write_results(
        &self,
        first_query: u32,
        query_count: u32,
        dst: *mut u8,
        dst_size: usize,
        stride: u64,
        flags: sys::VkQueryResultFlags,
    ) -> sys::VkResult {
        let is_64 = (flags & sys::VK_QUERY_RESULT_64_BIT) != 0;
        let with_avail = (flags & sys::VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
        let partial = (flags & sys::VK_QUERY_RESULT_PARTIAL_BIT) != 0;
        let elem_size = if is_64 { 8usize } else { 4usize };
        let c_cnt = self.counters_per_query;
        let row_elems = c_cnt + usize::from(with_avail);
        let row_bytes = elem_size * row_elems;
        let eff_stride = if stride == 0 {
            row_bytes
        } else {
            stride as usize
        };
        let mut all_ready = true;
        for i in 0..query_count as usize {
            let q = (first_query as usize).saturating_add(i);
            if q >= self.available.len() {
                all_ready = false;
                break;
            }
            let avail = self.available[q].load(Ordering::Acquire);
            if !avail {
                all_ready = false;
            }
            let off = i.saturating_mul(eff_stride);
            if dst.is_null() || off.saturating_add(row_bytes) > dst_size {
                break;
            }
            let base = q * c_cnt;
            unsafe {
                if avail || partial {
                    for k in 0..c_cnt {
                        let val = self.values[base + k].load(Ordering::Acquire);
                        let elem_off = off + k * elem_size;
                        if is_64 {
                            core::ptr::write_unaligned(dst.add(elem_off) as *mut u64, val);
                        } else {
                            core::ptr::write_unaligned(dst.add(elem_off) as *mut u32, val as u32);
                        }
                    }
                }
                if with_avail {
                    let av = if avail { 1u64 } else { 0u64 };
                    let av_off = off + c_cnt * elem_size;
                    if is_64 {
                        core::ptr::write_unaligned(dst.add(av_off) as *mut u64, av);
                    } else {
                        core::ptr::write_unaligned(dst.add(av_off) as *mut u32, av as u32);
                    }
                }
            }
        }
        if all_ready {
            sys::VK_SUCCESS
        } else {
            sys::VK_NOT_READY
        }
    }
}
