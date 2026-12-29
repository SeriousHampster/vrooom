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

//! Fixed storage for command-processor snapshots. The CP populates each
//! slot before releasing work to readers, and drains all users before reuse.

use std::cell::{Cell, UnsafeCell};
use std::mem::MaybeUninit;

/// Reserve space for every slot, but only construct descriptor tables for
/// slots the CP actually uses. No allocation is needed on first use or wrap.
pub(crate) struct StateRing<T, const N: usize> {
    // CP-only. Wrapping the write cursor reuses the initialized prefix.
    initialized_len: Cell<usize>,
    slots: Box<[UnsafeCell<MaybeUninit<T>>]>,
}

impl<T: Default, const N: usize> StateRing<T, N> {
    pub(crate) fn new() -> Self {
        Self {
            initialized_len: Cell::new(0),
            // SAFETY: UnsafeCell is transparent and MaybeUninit<T> permits
            // uninitialized bytes. Only `prepare` constructs the inner T.
            slots: unsafe { Box::new_uninit_slice(N).assume_init() },
        }
    }

    /// Returns `true` if `slot` has already been initialized by [`Self::prepare`].
    ///
    /// # Safety
    /// Must only be called from the CP thread (the sole accessor of `initialized_len`).
    #[inline]
    pub(crate) unsafe fn is_initialized(&self, slot: usize) -> bool {
        slot < self.initialized_len.get()
    }

    /// New slots must be prepared in order, starting at zero.
    ///
    /// # Safety
    /// Only the CP may initialize a slot. It must have exclusive access to
    /// the slot until it publishes the work that references the snapshot.
    #[allow(clippy::mut_from_ref)]
    #[inline]
    pub(crate) unsafe fn prepare(&self, slot: usize) -> &mut T {
        if slot < self.initialized_len.get() {
            return (*self.slots[slot].get()).assume_init_mut();
        }
        self.init_next(slot)
    }

    /// Cold out-of-line first-time slot constructor so callers (`exec_draw`,
    /// `exec_dispatch`) do not reserve a `size_of::<T>()` stack frame on every
    /// hot-path call.
    #[allow(clippy::mut_from_ref)]
    #[cold]
    #[inline(never)]
    unsafe fn init_next(&self, slot: usize) -> &mut T {
        let len = self.initialized_len.get();
        assert_eq!(slot, len, "state ring cannot skip uninitialized slots");
        let state = (*self.slots[slot].get()).write(T::default());
        self.initialized_len.set(len + 1);
        state
    }

    /// # Safety
    /// The caller must have acquired work published after `prepare` for
    /// this slot and must finish reading before the CP can recycle it.
    #[inline]
    pub(crate) unsafe fn read(&self, slot: usize) -> &T {
        (*self.slots[slot].get()).assume_init_ref()
    }

    /// Invoke `f` on every initialized slot in `0..count` at a quiescent CP point.
    ///
    /// # Safety
    /// Must only be called from the CP thread when no workers are reading any slot in `0..count`.
    #[inline]
    pub(crate) unsafe fn clear_prefix(&self, count: usize, mut f: impl FnMut(&mut T)) {
        let n = count.min(self.initialized_len.get());
        for i in 0..n {
            f((*self.slots[i].get()).assume_init_mut());
        }
    }
}

impl<T, const N: usize> Drop for StateRing<T, N> {
    fn drop(&mut self) {
        for slot in &mut self.slots[..self.initialized_len.get()] {
            // SAFETY: the CP advances the length only after construction.
            unsafe { slot.get_mut().assume_init_drop() };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn reuses_and_drops_the_initialized_prefix() {
        let ring = StateRing::<Option<Arc<u32>>, 4>::new();
        let value = Arc::new(42);
        // SAFETY: single CP, no outstanding readers when preparing a slot.
        unsafe {
            assert!(!ring.is_initialized(0));
            assert!(!ring.is_initialized(1));
            *ring.prepare(0) = Some(value.clone());
            assert!(ring.is_initialized(0));
            assert!(!ring.is_initialized(1));
            *ring.prepare(1) = Some(value.clone());
            assert!(ring.is_initialized(1));
            assert_eq!(ring.read(0).as_deref(), Some(&42));
            assert_eq!(ring.prepare(0).as_deref(), Some(&42));
            assert_eq!(ring.prepare(1).as_deref(), Some(&42));
            assert!(ring.prepare(2).is_none());
            assert!(ring.is_initialized(2));
            assert!(!ring.is_initialized(3));
        }
        assert_eq!(ring.initialized_len.get(), 3);
        assert_eq!(Arc::strong_count(&value), 3);
        drop(ring);
        assert_eq!(Arc::strong_count(&value), 1);
    }

    #[test]
    #[should_panic(expected = "state ring cannot skip uninitialized slots")]
    fn rejects_skipped_slots() {
        let ring = StateRing::<u32, 2>::new();
        // SAFETY: only the CP accesses this ring.
        unsafe { ring.prepare(1) };
    }
}
