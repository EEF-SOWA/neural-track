//! Shared slot table between Neural Track Send instances and Neural Track.
//!
//! Each plugin bundle is its own dylib, so a process-wide static is not shared between them; a
//! POSIX shared-memory object (a named file mapping on Windows) is, in one host process or across sandboxed ones. The table is
//! fixed size and every field is an atomic, so the audio thread only stores into mapped memory.
//! Mapping happens in `activate`, never on the audio thread.
//!
//! A track claims a free slot, publishes its measurements every analysis step together with a
//! wall-clock heartbeat, and releases the slot when it is deactivated or dropped. A slot whose
//! heartbeat is older than [`STALE_MS`] belongs to an instance that died without releasing it
//! (a crash, a host that never deactivated it); readers skip it and a new track may take it over.

#[cfg(unix)]
use std::ffi::CString;
use std::io;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

pub const SLOTS: usize = 32;
pub const N_BANDS: usize = 10;
/// Track roles by the index a Neural Track Send publishes.
pub const ROLES: [&str; 5] = ["Other", "Vocal", "Drums", "Bass", "Music"];
/// The shared-memory object every instance opens. macOS limits the name to 31 bytes.
pub const DEFAULT_NAME: &str = "/neural-track-link-v1";
const MAGIC: u32 = 0x4E54_4C31;
/// A heartbeat older than this marks a slot as abandoned.
pub const STALE_MS: u64 = 2_000;

/// Slot states stored in `Slot::claimed`.
const FREE: u32 = 0;
const CLAIMED: u32 = 1;
const PUBLISHED: u32 = 2;
/// Transitional state while a caller is initialising `beat_ms` and `token` on a freshly claimed slot.
const CLAIMING: u32 = 3;

#[repr(C)]
pub struct Slot {
    /// `FREE`, `CLAIMED` (not yet published), `PUBLISHED`, or `CLAIMING`.
    claimed: AtomicU32,
    /// Bumped on every claim, so an owner that lost its slot to a takeover can tell.
    token: AtomicU32,
    beat_ms: AtomicU64,
    role: AtomicU32,
    /// f32 bits: short-term loudness and the ten-band tone shape, both in dB.
    lufs: AtomicU32,
    bands: [AtomicU32; N_BANDS],
}

#[repr(C)]
pub struct Table {
    magic: AtomicU32,
    version: AtomicU32,
    slots: [Slot; SLOTS],
}

/// What a reader sees of one live slot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reading {
    pub slot: usize,
    pub role: u32,
    pub lufs: f32,
    pub bands: [f32; N_BANDS],
    pub age_ms: u64,
}

/// Milliseconds since the Unix epoch. A vDSO/commpage clock read: no allocation, no lock.
pub fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

impl Table {
    /// Take a free slot, or one whose owner stopped beating. Prefers free slots over stale ones
    /// and never exposes a previous owner's reading before the new owner calls [`Self::publish`].
    /// Returns `(slot, token)`.
    pub fn claim(&self, now_ms: u64) -> Option<(usize, u32)> {
        // Pass 1: prefer a genuinely free slot.
        for (i, s) in self.slots.iter().enumerate() {
            if s.claimed.compare_exchange(FREE, CLAIMING, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                s.beat_ms.store(now_ms, Ordering::Release);
                let token = s.token.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
                s.claimed.store(CLAIMED, Ordering::Release);
                return Some((i, token));
            }
        }
        // Pass 2: table has no free slots; take over a dead owner's stale slot.
        for (i, s) in self.slots.iter().enumerate() {
            let state = s.claimed.load(Ordering::Acquire);
            if state == FREE || state == CLAIMING {
                continue;
            }
            // Whoever moves the stale heartbeat first wins.
            let beat = s.beat_ms.load(Ordering::Acquire);
            if now_ms.saturating_sub(beat) > STALE_MS
                && s.beat_ms.compare_exchange(beat, now_ms, Ordering::AcqRel, Ordering::Acquire).is_ok()
            {
                let token = s.token.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
                s.claimed.store(CLAIMED, Ordering::Release);
                return Some((i, token));
            }
        }
        None
    }

    /// Free a slot, unless someone else has taken it over since.
    pub fn release(&self, slot: usize, token: u32) {
        if let Some(s) = self.slots.get(slot) {
            if s.token.load(Ordering::Acquire) == token {
                s.claimed.store(FREE, Ordering::Release);
            }
        }
    }

    /// Publish one measurement. Returns false when the slot was released or taken over (this owner
    /// was presumed dead) and the caller should claim again. Audio-thread safe.
    pub fn publish(&self, slot: usize, token: u32, now_ms: u64, role: u32, lufs: f32, bands: &[f32; N_BANDS]) -> bool {
        let Some(s) = self.slots.get(slot) else { return false };
        let state = s.claimed.load(Ordering::Acquire);
        if state == FREE || state == CLAIMING || s.token.load(Ordering::Acquire) != token {
            return false;
        }
        s.role.store(role, Ordering::Relaxed);
        s.lufs.store(lufs.to_bits(), Ordering::Relaxed);
        for (field, db) in s.bands.iter().zip(bands) {
            field.store(db.to_bits(), Ordering::Relaxed);
        }
        s.beat_ms.store(now_ms, Ordering::Release);
        s.claimed.store(PUBLISHED, Ordering::Release);
        true
    }

    /// Every published slot with a fresh heartbeat.
    pub fn live(&self, now_ms: u64) -> impl Iterator<Item = Reading> + '_ {
        self.slots.iter().enumerate().filter_map(move |(i, s)| {
            if s.claimed.load(Ordering::Acquire) != PUBLISHED {
                return None;
            }
            let age_ms = now_ms.saturating_sub(s.beat_ms.load(Ordering::Acquire));
            (age_ms <= STALE_MS).then(|| Reading {
                slot: i,
                role: s.role.load(Ordering::Relaxed),
                lufs: f32::from_bits(s.lufs.load(Ordering::Relaxed)),
                bands: std::array::from_fn(|k| f32::from_bits(s.bands[k].load(Ordering::Relaxed))),
                age_ms,
            })
        })
    }
}

/// A mapping of the shared table. Opening allocates and makes syscalls: not on the audio thread.
pub struct Link {
    table: *mut Table,
    #[cfg(windows)]
    handle: *mut std::ffi::c_void,
}

#[cfg(windows)]
mod win {
    use std::ffi::c_void;

    pub const PAGE_READWRITE: u32 = 0x04;
    pub const FILE_MAP_WRITE: u32 = 0x02;
    pub const INVALID_HANDLE_VALUE: *mut c_void = -1isize as *mut c_void;

    #[link(name = "kernel32")]
    extern "system" {
        pub fn CreateFileMappingW(
            file: *mut c_void,
            attributes: *const c_void,
            protect: u32,
            size_high: u32,
            size_low: u32,
            name: *const u16,
        ) -> *mut c_void;
        pub fn MapViewOfFile(handle: *mut c_void, access: u32, offset_high: u32, offset_low: u32, len: usize) -> *mut c_void;
        pub fn UnmapViewOfFile(ptr: *const c_void) -> i32;
        pub fn CloseHandle(handle: *mut c_void) -> i32;
    }
}

// The mapping is only ever accessed through atomics.
unsafe impl Send for Link {}
unsafe impl Sync for Link {}

impl Link {
    #[cfg(windows)]
    pub fn open(name: &str) -> io::Result<Self> {
        let name = name.trim_start_matches('/');
        if name.contains('\0') {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let wide: Vec<u16> = format!("Local\\{name}\0").encode_utf16().collect();
        let len = std::mem::size_of::<Table>();
        // SAFETY: the name is NUL-terminated and outlives the call; every result is checked.
        unsafe {
            // Backed by the page file, so a fresh object is zero-filled. Opens an existing one.
            let handle = win::CreateFileMappingW(
                win::INVALID_HANDLE_VALUE,
                std::ptr::null(),
                win::PAGE_READWRITE,
                0,
                len as u32,
                wide.as_ptr(),
            );
            if handle.is_null() {
                return Err(io::Error::last_os_error());
            }
            let ptr = win::MapViewOfFile(handle, win::FILE_MAP_WRITE, 0, 0, len);
            if ptr.is_null() {
                let e = io::Error::last_os_error();
                win::CloseHandle(handle);
                return Err(e);
            }
            let link = Self { table: ptr.cast(), handle };
            // Whoever comes first writes the magic, so an opener never sees the creator's half-done setup.
            let t = link.table();
            let _ = t.magic.compare_exchange(0, MAGIC, Ordering::AcqRel, Ordering::Acquire);
            t.version.store(1, Ordering::Release);
            if t.magic.load(Ordering::Acquire) != MAGIC {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "not a Neural Track link table"));
            }
            Ok(link)
        }
    }

    #[cfg(unix)]
    pub fn open(name: &str) -> io::Result<Self> {
        let cname = CString::new(name).map_err(|_| io::ErrorKind::InvalidInput)?;
        let len = std::mem::size_of::<Table>();
        // SAFETY: plain libc calls on a name and a descriptor we own; every result is checked.
        unsafe {
            // macOS can size a shared-memory object only once, so only its creator does it.
            let mut fd = libc::shm_open(cname.as_ptr(), libc::O_RDWR | libc::O_CREAT | libc::O_EXCL, 0o600);
            if fd >= 0 {
                if libc::ftruncate(fd, len as libc::off_t) != 0 {
                    let e = io::Error::last_os_error();
                    libc::close(fd);
                    return Err(e);
                }
            } else {
                fd = libc::shm_open(cname.as_ptr(), libc::O_RDWR, 0o600);
                if fd < 0 {
                    return Err(io::Error::last_os_error());
                }
                // The creator may not have sized it yet.
                let mut st: libc::stat = std::mem::zeroed();
                for _ in 0..100 {
                    if libc::fstat(fd, &mut st) == 0 && st.st_size as usize >= len {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                if (st.st_size as usize) < len {
                    libc::close(fd);
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "link table has the wrong size"));
                }
            }
            let ptr = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0);
            libc::close(fd);
            if ptr == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            let link = Self { table: ptr.cast() };
            // A fresh object is zero-filled, which is a valid empty table.
            let t = link.table();
            let _ = t.magic.compare_exchange(0, MAGIC, Ordering::AcqRel, Ordering::Acquire);
            t.version.store(1, Ordering::Release);
            if t.magic.load(Ordering::Acquire) != MAGIC {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "not a Neural Track link table"));
            }
            Ok(link)
        }
    }

    pub fn table(&self) -> &Table {
        // SAFETY: mapped with the size of `Table` for the lifetime of `self`, and only accessed
        // through atomics.
        unsafe { &*self.table }
    }
}

impl Drop for Link {
    fn drop(&mut self) {
        // SAFETY: unmaps exactly what `open` mapped.
        #[cfg(unix)]
        unsafe {
            libc::munmap(self.table.cast(), std::mem::size_of::<Table>());
        }
        // SAFETY: unmaps and closes exactly what `open` created.
        #[cfg(windows)]
        unsafe {
            win::UnmapViewOfFile(self.table.cast());
            win::CloseHandle(self.handle);
        }
    }
}

/// Windows removes the object with its last handle.
#[cfg(windows)]
pub fn unlink(_name: &str) {}

/// Remove the shared object's name. Existing mappings stay valid; tests only.
#[cfg(unix)]
pub fn unlink(name: &str) {
    if let Ok(c) = CString::new(name) {
        // SAFETY: a plain libc call on a valid C string.
        unsafe {
            libc::shm_unlink(c.as_ptr());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A name per test, so parallel tests and a running host do not share a table.
    fn name(tag: &str) -> String {
        format!("/ntl-{}-{tag}", std::process::id() % 100_000)
    }

    #[test]
    fn two_mappings_see_each_other_and_release_frees_the_slot() {
        let n = name("a");
        unlink(&n);
        let (writer, reader) = (Link::open(&n).unwrap(), Link::open(&n).unwrap());
        let now = 1_000_000;
        let (slot, token) = writer.table().claim(now).unwrap();
        let bands = [-3.0; N_BANDS];
        assert!(writer.table().publish(slot, token, now, 2, -14.5, &bands));
        let seen: Vec<_> = reader.table().live(now + 100).collect();
        assert_eq!(seen.len(), 1);
        assert_eq!((seen[0].role, seen[0].lufs, seen[0].bands), (2, -14.5, bands));

        writer.table().release(slot, token);
        assert_eq!(reader.table().live(now + 100).count(), 0);
        unlink(&n);
    }

    #[test]
    fn a_dead_owner_is_skipped_and_its_slot_taken_over() {
        let n = name("b");
        unlink(&n);
        let link = Link::open(&n).unwrap();
        let t = link.table();
        let now = 5_000_000;
        // Fill every slot, then let one owner go silent.
        let owners: Vec<_> = (0..SLOTS).map(|_| t.claim(now).unwrap()).collect();
        assert!(t.claim(now).is_none(), "the table is full");
        for &(slot, token) in &owners[1..] {
            t.publish(slot, token, now + STALE_MS + 500, 0, -20.0, &[0.0; N_BANDS]);
        }
        let later = now + STALE_MS + 500;
        assert_eq!(t.live(later).count(), SLOTS - 1, "the silent slot is not live");

        let (slot, token) = t.claim(later).expect("the dead slot is taken over");
        assert_eq!(slot, owners[0].0);
        // The old owner learns it lost the slot and cannot free the new owner's claim.
        assert!(!t.publish(owners[0].0, owners[0].1, later, 0, 0.0, &[0.0; N_BANDS]));
        t.release(owners[0].0, owners[0].1);
        assert!(t.publish(slot, token, later, 1, -9.0, &[0.0; N_BANDS]));
        assert_eq!(t.live(later).count(), SLOTS);
        unlink(&n);
    }

    #[test]
    fn claim_prefers_free_slots_over_stale_slots() {
        let n = name("c");
        unlink(&n);
        let link = Link::open(&n).unwrap();
        let t = link.table();
        let now = 2_000_000;
        let (first, _) = t.claim(now).unwrap();
        assert_eq!(first, 0);
        // Slot 0 goes stale while slots 1..SLOTS are still free.
        let later = now + STALE_MS + 500;
        let (second, _) = t.claim(later).unwrap();
        assert_eq!(second, 1, "must take a free slot before stealing a stale one");
        unlink(&n);
    }

    #[test]
    fn claiming_a_slot_does_not_expose_previous_owners_reading() {
        let n = name("d");
        unlink(&n);
        let link = Link::open(&n).unwrap();
        let t = link.table();
        let now = 3_000_000;
        let stale_bands = [-4.0; N_BANDS];

        // Release path: claim -> publish -> release -> re-claim without publishing yet.
        let (slot, tok) = t.claim(now).unwrap();
        assert!(t.publish(slot, tok, now, 2, -14.5, &stale_bands));
        assert_eq!(t.live(now).count(), 1);
        t.release(slot, tok);
        let (reclaimed, tok2) = t.claim(now).unwrap();
        assert_eq!(reclaimed, slot);
        assert_eq!(t.live(now).count(), 0, "un-published claim must not surface prior owner's reading");
        assert!(t.publish(reclaimed, tok2, now, 1, -18.0, &[-1.0; N_BANDS]));
        let seen: Vec<_> = t.live(now).collect();
        assert_eq!(seen.len(), 1);
        assert_eq!((seen[0].role, seen[0].lufs), (1, -18.0));

        // Stale-takeover path: fill table, let slot 0 go stale, take it over without publishing yet.
        let mut others = Vec::new();
        for _ in 1..SLOTS {
            others.push(t.claim(now).unwrap());
        }
        let later = now + STALE_MS + 500;
        for &(s, tk) in &others {
            assert!(t.publish(s, tk, later, 0, -20.0, &[0.0; N_BANDS]));
        }
        let (taken, tok3) = t.claim(later).unwrap();
        assert_eq!(taken, 0);
        assert_eq!(t.live(later).count(), SLOTS - 1, "stale takeover must stay hidden until publish");
        assert!(t.publish(taken, tok3, later, 3, -11.0, &[-2.0; N_BANDS]));
        let slot0 = t.live(later).find(|r| r.slot == 0).unwrap();
        assert_eq!((slot0.role, slot0.lufs), (3, -11.0));
        unlink(&n);
    }
}
