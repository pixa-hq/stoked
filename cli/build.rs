//! Fingerprint the code that decides motion, so takes from different solvers never share an ID.
use std::{
    collections::hash_map::DefaultHasher,
    fs,
    hash::{Hash, Hasher},
};
fn main() {
    let mut h = DefaultHasher::new();
    for dir in ["core", "sim", "rigs"] {
        let dir = format!("../{dir}/src");
        println!("cargo:rerun-if-changed={dir}");
        let mut files: Vec<_> = fs::read_dir(&dir).unwrap().map(|f| f.unwrap().path()).collect();
        files.sort();
        for f in files {
            fs::read(f).unwrap().hash(&mut h);
        }
    }
    for f in ["src/take.rs", "../io/src/lib.rs"] {
        println!("cargo:rerun-if-changed={f}");
        fs::read(f).unwrap().hash(&mut h);
    }
    println!("cargo:rustc-env=STOKED_BUILD={:016x}", h.finish());
}
