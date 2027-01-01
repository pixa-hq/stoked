//! What every frame leaves waits on the disk until it is used: a long shot needs no more memory than a short one.
use std::{
    collections::BTreeMap,
    fs::File,
    io,
    os::unix::fs::FileExt,
    path::Path,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
};

/// As many bytes for each frame, in a file without a name: it is gone when this is dropped, however the program ends.
pub struct Spool {
    file: File,
    size: usize,
    next: AtomicU64,
    at: Mutex<BTreeMap<i32, u64>>,
}
impl Spool {
    /// `folder` should be on a disk; on many systems the one for temporary files is in memory.
    pub fn new(folder: &Path, size: usize) -> io::Result<Self> {
        static COUNT: AtomicU64 = AtomicU64::new(0);
        let name = folder.join(format!(".frames-{}-{}", std::process::id(), COUNT.fetch_add(1, Relaxed)));
        let file = File::options().read(true).write(true).create_new(true).open(&name)?;
        std::fs::remove_file(&name)?;
        Ok(Self { file, size, next: AtomicU64::new(0), at: Mutex::default() })
    }
    pub fn put(&self, frame: i32, bytes: &[u8]) -> io::Result<()> {
        assert_eq!(bytes.len(), self.size);
        let k = self.next.fetch_add(1, Relaxed);
        self.file.write_all_at(bytes, k * self.size as u64)?;
        self.at.lock().unwrap().insert(frame, k);
        Ok(())
    }
    pub fn get(&self, frame: i32) -> io::Result<Vec<u8>> {
        let k = *self.at.lock().unwrap().get(&frame).ok_or(io::ErrorKind::NotFound)?;
        let mut bytes = vec![0; self.size];
        self.file.read_exact_at(&mut bytes, k * self.size as u64)?;
        Ok(bytes)
    }
    /// In order.
    pub fn frames(&self) -> Vec<i32> {
        self.at.lock().unwrap().keys().copied().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_come_back_in_order_and_leave_no_file() {
        let folder = std::env::temp_dir().join(format!("stoked-spool-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let s = Spool::new(&folder, 4).unwrap();
        for f in [7, -2, 3] {
            s.put(f, &[f as u8; 4]).unwrap();
        }
        assert_eq!(s.frames(), [-2, 3, 7]);
        assert_eq!(s.get(3).unwrap(), [3; 4]);
        assert!(s.get(4).is_err());
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 0);
        std::fs::remove_dir(&folder).unwrap();
    }
}
