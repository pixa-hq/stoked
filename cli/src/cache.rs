//! Set lighting on disk, shared by every take that shows the same frame.
//! Pixels are half floats: red, green, blue, depth. Oldest entries go first.
use half::f16;
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
    time::SystemTime,
};

const LIMIT_BYTES: u64 = 10 << 30;

pub struct Cache {
    dir: PathBuf,
    pub hits: AtomicUsize,
}

impl Cache {
    pub fn new(store: &Path) -> Self {
        Self { dir: store.join("cache"), hits: AtomicUsize::new(0) }
    }

    pub fn load(&self, key: &str, pixels: usize) -> Option<(Vec<[f32; 3]>, Vec<f32>)> {
        let bytes = fs::read(self.dir.join(key)).ok().filter(|b| b.len() == pixels * 8)?;
        let v = |b: &[u8]| f16::from_le_bytes([b[0], b[1]]).to_f32();
        self.hits.fetch_add(1, Ordering::Relaxed);
        Some(bytes.chunks_exact(8).map(|p| ([v(p), v(&p[2..]), v(&p[4..])], v(&p[6..]))).unzip())
    }

    /// Best effort: a full disk costs speed, never correctness.
    pub fn save(&self, key: &str, set: &[[f32; 3]], depth: &[f32]) {
        let data: Vec<[f16; 4]> =
            set.iter().zip(depth).map(|(c, d)| [c[0], c[1], c[2], *d].map(f16::from_f32)).collect();
        let part = self.dir.join(format!("{key}.{}", std::process::id()));
        let ok = fs::create_dir_all(&self.dir)
            .and_then(|_| fs::File::create(&part))
            .and_then(|mut f| f.write_all(bytemuck::cast_slice(&data)));
        // Rename so a reader never sees half a file.
        if ok.and_then(|_| fs::rename(&part, self.dir.join(key))).is_err() {
            let _ = fs::remove_file(&part);
        }
    }

    pub fn trim(&self) {
        let mut all: Vec<(SystemTime, u64, PathBuf)> = fs::read_dir(&self.dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let m = e.metadata().ok()?;
                Some((m.modified().ok()?, m.len(), e.path()))
            })
            .collect();
        all.sort();
        let mut total: u64 = all.iter().map(|x| x.1).sum();
        for (_, n, p) in all {
            if total <= LIMIT_BYTES {
                break;
            }
            if fs::remove_file(p).is_ok() {
                total -= n;
            }
        }
    }
}
