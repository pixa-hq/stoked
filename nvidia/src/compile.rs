//! From a Metal program to code for the card. What was compiled once is kept in `~/.cache/stoked-nvidia`, or in the
//! folder STOKED_SHADERS names.
use crate::{
    cuda::{Card, compiler, toolkit},
    rewrite::{Kernel, rewrite},
};
use std::{
    ffi::{CString, c_char},
    path::PathBuf,
};

const HEADER: &str = include_str!("metal.h");
const RAYS: &str = include_str!("rays.h");
/// Only for instruments.
const SEE: &str = include_str!("see.h");
const WIDE: &str = include_str!("wide.h");
static WIDE_METAL: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| crate::rewrite::wide_header(HEADER));

pub struct Code {
    pub binary: Vec<u8>,
    pub kernels: Vec<Kernel>,
    /// Names the program: text, options and compiler.
    pub key: String,
}

/// The compiler's `file(line): error: text` in the way Metal says it, `file:line: error: text`.
fn plain(log: &str) -> String {
    let mut out: Vec<String> = log
        .lines()
        .map(|l| {
            let Some((place, said)) =
                l.split_once("): ").filter(|x| x.1.starts_with("error") || x.1.starts_with("catastrophic"))
            else {
                return l.into();
            };
            let Some((file, line)) = place.rsplit_once('(') else { return l.into() };
            format!("{file}:{line}: error: {}", said.split_once(": ").map_or(said, |x| x.1))
        })
        .collect();
    // What went wrong in the caller's own text comes first.
    out.sort_by_key(|l| (!l.contains(": error: "), l.starts_with("wrappers:") || l.starts_with("metal.h:")));
    out.join("\n")
}
pub(crate) fn folder() -> Option<PathBuf> {
    std::env::var_os("STOKED_SHADERS")
        .map(PathBuf::from)
        .or_else(|| Some(PathBuf::from(std::env::var_os("HOME")?).join(".cache/stoked-nvidia")))
}
/// Where the OptiX headers are. They are NVIDIA's and not ours to pass on, so they are not part of Stoked.
pub fn optix_headers() -> Result<String, String> {
    let home = std::env::var("HOME").unwrap_or_default();
    if let Ok(p) = std::env::var("OPTIX_HOME")
        && !std::path::Path::new(&p).join("include/optix.h").exists()
    {
        return Err(format!(
            "OPTIX_HOME names {p}, but there is no include/optix.h in it: it must be the folder of github.com/NVIDIA/optix-dev, version 9.0.0"
        ));
    }
    [std::env::var("OPTIX_HOME").ok().map(|p| format!("{p}/include")), Some(format!("{home}/optix-dev/include"))].into_iter().flatten().find(|p| std::path::Path::new(p).join("optix.h").exists())
        .ok_or("the OptiX 9.0 headers are missing: git clone --depth 1 --branch v9.0.0 https://github.com/NVIDIA/optix-dev ~/optix-dev (another place: name it in OPTIX_HOME)".into())
}

pub fn compile(card: &Card, source: &str, rays: bool) -> Result<Code, String> {
    if *crate::unset::ON {
        crate::unset::look_at(card, source, rays);
    }
    make(card, source, rewrite(source, rays)?, rays)
}
/// The ray kernels with the search along a ray laid into every place that asks, and the name of that in the store.
pub fn laid(card: &Card, source: &str) -> Result<Code, String> {
    make_with(card, source, rewrite(source, true)?, true, compiler()?, &["-DMK_LAID"])
}
pub fn laid_key(card: &Card, source: &str) -> Result<String, String> {
    named(card, source, &rewrite(source, true)?.text, true, compiler()?, &["-DMK_LAID"]).map(|n| n.1)
}
/// The same program with pointers that know their ends.
pub fn seen(card: &Card, source: &str) -> Result<Code, String> {
    make(card, source, crate::rewrite::seen_wrappers(rewrite(&crate::rewrite::seen(source), false)?), false)
}
/// The same program reckoned in double, with its memory as it is. Its pointers know their ends: a thread may decide for
/// another place than the one that was counted for it in single precision, and must not write into its neighbors'
/// memory for that.
pub fn wide(card: &Card, source: &str) -> Result<Code, String> {
    let mut r = crate::rewrite::seen_wrappers(rewrite(&crate::rewrite::seen(&crate::rewrite::wide(source)), false)?);
    r.text = r.text.replacen("#include \"metal.h\"\n", "#include \"wide_metal.h\"\n#include \"wide.h\"\n", 1);
    make(card, source, r, false)
}
fn other_compiler(path: &str) -> Result<&'static crate::cuda::Compiler, String> {
    static OTHER: std::sync::OnceLock<Result<crate::cuda::Compiler, String>> = std::sync::OnceLock::new();
    OTHER.get_or_init(|| crate::cuda::compiler_at(path)).as_ref().map_err(Clone::clone)
}
/// What programs for rays are made for: OptiX translates them for the card itself, so the oldest target will do. The
/// compiler of CUDA 13 no longer knows those before Turing.
fn oldest(compiler: i32) -> &'static str {
    if compiler < 13 { "-arch=compute_60" } else { "-arch=compute_75" }
}
/// What ray programs are compiled with beside the rest, to PTX. `-optix-ir` comes on top for the form that OptiX runs.
fn ray_options(version: i32) -> Result<[String; 3], String> {
    Ok([format!("-I{}", optix_headers()?), format!("-I{}/include", toolkit()), oldest(version).into()])
}
/// For `probe builds`: the same program by another compiler, or with other options. `with`: words that begin with `-`
/// are options, another one is the path of a libnvrtc. Gives the code and the version of the compiler.
pub fn other(card: &Card, source: &str, with: &str) -> Result<(Code, String), String> {
    let (options, path): (Vec<&str>, Vec<&str>) = with.split_whitespace().partition(|w| w.starts_with('-'));
    if path.len() > 1 || with.trim().is_empty() {
        return Err("--with takes the path of one libnvrtc, compiler options, or both".into());
    }
    let c = match path.first() {
        None => compiler()?,
        Some(p) => other_compiler(p)?,
    };
    let mut v = (0, 0);
    unsafe { (c.version)(&mut v.0, &mut v.1) };
    Ok((make_with(card, source, rewrite(source, false)?, false, c, &options)?, format!("{}.{}", v.0, v.1)))
}
/// The program's PTX with every byte of a thread's own memory written at the start of each kernel, by the small number
/// `mark`: a kernel that reads there before it writes gives another result with another mark. Ready for the driver,
/// which takes PTX as it takes code.
pub fn marked(card: &Card, source: &str, mark: u32) -> Result<(Vec<u8>, usize), String> {
    let (text, many) = with_marks(&ptx(card, source, false, "")?.0, mark);
    let mut b = text.into_bytes();
    b.push(0);
    Ok((b, many))
}
/// The program's PTX by our compiler, or by another build as `other` takes it, and the version of that compiler.
pub fn ptx(card: &Card, source: &str, rays: bool, with: &str) -> Result<(String, String), String> {
    let (more, path): (Vec<&str>, Vec<&str>) = with.split_whitespace().partition(|w| w.starts_with('-'));
    let c = match path.first() {
        None => compiler()?,
        Some(p) => other_compiler(p)?,
    };
    let mut v = (0, 0);
    unsafe { (c.version)(&mut v.0, &mut v.1) };
    let r = rewrite(source, rays)?;
    if r.kernels.is_empty() {
        return Ok((String::new(), String::new()));
    }
    let mut options = plain_options(source, rays);
    if rays {
        options.extend(ray_options(v.0)?);
    } else {
        options.push(format!("-arch=sm_{}{}", card.arch.0, card.arch.1));
    }
    told_options(&mut options);
    for w in more {
        let name = w.split('=').next().unwrap();
        options.retain(|o| o != w && (w.starts_with("-D") || o.split('=').next() != Some(name)));
        options.push(w.into());
    }
    let text = |s: &str| CString::new(s).map_err(|e| e.to_string());
    let (source, name, headers, names) =
        (text(&r.text)?, text("program_source")?, [text(HEADER)?, text(RAYS)?], [text("metal.h")?, text("rays.h")?]);
    let options: Vec<CString> = options.iter().map(|o| text(o)).collect::<Result<_, _>>()?;
    let list = |v: &[CString]| -> Vec<*const c_char> { v.iter().map(|x| x.as_ptr()).collect() };
    let (h, n, o) = (list(&headers), list(&names), list(&options));
    let mut program = std::ptr::null_mut();
    // SAFETY: as in `make_with`.
    unsafe {
        if (c.create)(&mut program, source.as_ptr(), name.as_ptr(), 2, h.as_ptr(), n.as_ptr()) != 0
            || (c.compile)(program, o.len() as i32, o.as_ptr()) != 0
        {
            (c.destroy)(&mut program);
            return Err("the program did not compile to PTX".into());
        }
        let mut size = 0;
        (c.ptx_size)(program, &mut size);
        let mut b = vec![0u8; size.max(1)];
        let got = (c.ptx)(program, b.as_mut_ptr().cast());
        (c.destroy)(&mut program);
        if got != 0 {
            return Err("the compiler gave no PTX".into());
        }
        Ok((String::from_utf8_lossy(&b).trim_end_matches('\0').to_string(), format!("{}.{}", v.0, v.1)))
    }
}
/// Gives the text and how many kernels have memory of their own.
fn with_marks(ptx: &str, mark: u32) -> (String, usize) {
    let (mut out, mut size, mut many) = (String::with_capacity(ptx.len() * 2), 0usize, 0);
    for l in ptx.lines() {
        out += l;
        out.push('\n');
        let t = l.trim();
        if t.starts_with(".local") && t.contains("__local_depot") {
            size = t.rsplit_once('[').and_then(|x| x.1.split(']').next()).and_then(|x| x.parse().ok()).unwrap_or(0);
        } else if t.starts_with("mov.u64") && t.contains("%SPL, __local_depot") {
            many += 1;
            for k in (0..size / 4 * 4).step_by(4) {
                out += &format!("\tst.local.u32 \t[%SPL+{k}], {mark};\n");
            }
            size = 0;
        }
    }
    (out, many)
}
pub fn version() -> Result<String, String> {
    let c = compiler()?;
    let mut v = (0, 0);
    unsafe { (c.version)(&mut v.0, &mut v.1) };
    Ok(format!("{}.{}", v.0, v.1))
}
/// The compiler's options for a program, before those that depend on the card.
fn plain_options(source: &str, rays: bool) -> Vec<String> {
    // Metal reckons fast by default. Where a program asks for exact sums, nothing may be drawn together.
    // Ray programs come in two forms that must give the same bits (forms.rs).
    let exact = rays || source.contains("contract(off)");
    // Exact division and root for all: with the fast division a block that breaks through a wall in 4 steps a frame
    // kept 10.9 m/s instead of the 13.8 that Metal gives. A solver may go back to the fast ones only where results are
    // shown to be the same and the gain is measured.
    [
        "-std=c++17",
        "-default-device",
        "-ftz=true",
        "-prec-div=true",
        "-prec-sqrt=true",
        if exact { "-fmad=false" } else { "-fmad=true" },
        "-w",
    ]
    .map(String::from)
    .into()
}
fn told_options(options: &mut Vec<String>) {
    // For experiments: words to define, with spaces between; one that begins with `-` is an option of the compiler and
    // replaces ours.
    if let Ok(words) = std::env::var("STOKED_NV_DEFINES") {
        for w in words.split_whitespace() {
            if w.starts_with('-') {
                let name = w.split('=').next().unwrap();
                options.retain(|o| o.split('=').next() != Some(name));
                options.push(w.into());
            } else {
                options.push(format!("-D{w}"));
            }
        }
    }
}
/// For instruments: the options that count for the numbers, as they really are.
pub fn options(source: &str) -> Vec<String> {
    let mut o = plain_options(source, false);
    told_options(&mut o);
    o
}
fn make(card: &Card, source: &str, r: crate::rewrite::Rewritten, rays: bool) -> Result<Code, String> {
    if r.kernels.is_empty() {
        return Ok(Code { binary: vec![], kernels: vec![], key: String::new() });
    }
    make_with(card, source, r, rays, compiler()?, &[])
}
fn make_with(
    card: &Card,
    source: &str,
    r: crate::rewrite::Rewritten,
    rays: bool,
    c: &crate::cuda::Compiler,
    more: &[&str],
) -> Result<Code, String> {
    let (options, key, file) = named(card, source, &r.text, rays, c, more)?;
    if let Some(binary) = stored(file.as_ref()) {
        return Ok(Code { binary, kernels: r.kernels, key });
    }
    let binary = build(c, &r.text, &options, rays, &key)?;
    store(file.as_ref(), &binary);
    Ok(Code { binary, kernels: r.kernels, key })
}
/// Options, the program's name in the store, and the file for it there.
fn named(
    card: &Card,
    source: &str,
    text: &str,
    rays: bool,
    c: &crate::cuda::Compiler,
    more: &[&str],
) -> Result<(Vec<String>, String, Option<PathBuf>), String> {
    let mut version = (0, 0);
    unsafe { (c.version)(&mut version.0, &mut version.1) };
    let mut options = plain_options(source, rays);
    if rays {
        options.push("-optix-ir".into());
        options.extend(ray_options(version.0)?);
    } else {
        options.push(format!("-arch=sm_{}{}", card.arch.0, card.arch.1));
    }
    told_options(&mut options);
    for w in more {
        if options.iter().any(|o| o == w) {
            continue;
        }
        let name = w.split('=').next().unwrap();
        options.retain(|o| o.split('=').next() != Some(name));
        options.push(w.to_string());
    }
    let key = blake3::hash(
        format!(
            "{version:?}{options:?}{HEADER}{RAYS}{}{}{}",
            if text.contains("\"see.h\"") { SEE } else { "" },
            if text.contains("\"wide.h\"") { WIDE } else { "" },
            text
        )
        .as_bytes(),
    )
    .to_hex()
    .to_string();
    let file = folder().map(|f| f.join(&key));
    Ok((options, key, file))
}
fn stored(file: Option<&PathBuf>) -> Option<Vec<u8>> {
    std::fs::read(file?).ok().filter(|b| !b.is_empty())
}
/// Written aside and moved, so that no one ever reads half of it.
fn store(file: Option<&PathBuf>, bytes: &[u8]) {
    if let Some(f) = file {
        let aside = f.with_extension(std::process::id().to_string());
        let _ = std::fs::create_dir_all(f.parent().unwrap())
            .and_then(|_| std::fs::write(&aside, bytes))
            .and_then(|_| std::fs::rename(&aside, f));
    }
}

/// A program in up to PARTS pieces, each with the whole text but only some of the kernels: they compile side by side,
/// which makes a first start several times shorter. The number is fixed, so that any machine makes the same pieces.
const PARTS: usize = 16;
pub fn parts() -> usize {
    std::env::var("STOKED_NV_PARTS").ok().and_then(|x| x.parse().ok()).unwrap_or(PARTS)
}
pub struct Pieces {
    pub binaries: Vec<Vec<u8>>,
    pub kernels: Vec<Kernel>,
    /// The piece each kernel is in.
    pub piece: Vec<usize>,
    pub key: String,
}
/// Which piece each kernel goes to: the longest first, each to the piece that has the least so far.
fn deal(source: &str, kernels: &[Kernel], parts: usize) -> Vec<usize> {
    let size: Vec<usize> = kernels
        .iter()
        .map(|k| {
            source
                .find(&format!("kernel void {}(", k.name))
                .map_or(0, |at| source[at + 1..].find("\nkernel ").unwrap_or(source.len() - at))
        })
        .collect();
    let mut order: Vec<usize> = (0..kernels.len()).collect();
    order.sort_by_key(|i| (std::cmp::Reverse(size[*i]), *i));
    let (mut load, mut piece) = (vec![0; parts], vec![0; kernels.len()]);
    // A kernel costs something however short it is.
    for i in order {
        let to = (0..parts).min_by_key(|p| (load[*p], *p)).unwrap();
        load[to] += size[i] + 500;
        piece[i] = to;
    }
    piece
}
fn pack(binaries: &[Vec<u8>]) -> Vec<u8> {
    let mut all = vec![];
    for b in binaries {
        all.extend_from_slice(&(b.len() as u64).to_le_bytes());
        all.extend_from_slice(b);
    }
    all
}
fn unpack(mut all: &[u8]) -> Option<Vec<Vec<u8>>> {
    let mut out = vec![];
    while !all.is_empty() {
        let (n, rest) = all.split_first_chunk::<8>()?;
        let (b, rest) = rest.split_at_checked(u64::from_le_bytes(*n) as usize)?;
        out.push(b.to_vec());
        all = rest;
    }
    Some(out)
}
/// All kernels of a program that do not follow rays.
pub fn pieces(card: &Card, source: &str) -> Result<Pieces, String> {
    if *crate::unset::ON {
        crate::unset::look_at(card, source, false);
    }
    let r = rewrite(source, false)?;
    let n = parts().clamp(1, r.kernels.len().max(1));
    let whole = |r| {
        make(card, source, r, false).map(|c| Pieces {
            piece: vec![0; c.kernels.len()],
            binaries: if c.kernels.is_empty() { vec![] } else { vec![c.binary] },
            kernels: c.kernels,
            key: c.key,
        })
    };
    if n == 1 {
        return whole(r);
    }
    let (options, key, file) = named(card, source, &r.text, false, compiler()?, &[])?;
    // Compiled in one piece by an earlier version: just as good.
    if file.as_ref().is_some_and(|f| f.exists()) {
        return whole(r);
    }
    let piece = deal(source, &r.kernels, n);
    let file = file.map(|f| f.with_file_name(format!("{key}-{n}")));
    if let Some(binaries) = stored(file.as_ref()).and_then(|b| unpack(&b)).filter(|b| b.len() == n) {
        return Ok(Pieces { binaries, kernels: r.kernels, piece, key });
    }
    let texts: Vec<String> = (0..n)
        .map(|p| {
            r.text
                .lines()
                .filter(|l| {
                    l.strip_prefix(WRAPPER).is_none_or(|l| {
                        r.kernels.iter().zip(&piece).any(|(k, at)| *at == p && l.split('(').next() == Some(&k.name))
                    })
                })
                .flat_map(|l| [l, "\n"])
                .collect()
        })
        .collect();
    // "Since CUDA 12.3, NVRTC allows concurrent invocations of nvrtcCompileProgram": NVRTC guide, Thread Safety.
    let (next, done) = (std::sync::atomic::AtomicUsize::new(0), std::sync::Mutex::new(vec![None; n]));
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(1, |x| x.get()).min(n) {
            s.spawn(|| {
                loop {
                    let p = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if p >= n {
                        break;
                    }
                    let b = compiler().and_then(|c| build(c, &texts[p], &options, false, &format!("{key}-{p}")));
                    done.lock().unwrap()[p] = Some(b);
                }
            });
        }
    });
    let binaries = done.into_inner().unwrap().into_iter().map(|b| b.unwrap()).collect::<Result<Vec<_>, _>>()?;
    store(file.as_ref(), &pack(&binaries));
    Ok(Pieces { binaries, kernels: r.kernels, piece, key })
}
/// How `rewrite` begins the line that makes a kernel known to the card.
const WRAPPER: &str = "extern \"C\" __global__ void mk_run_";

fn build(
    c: &crate::cuda::Compiler,
    program: &str,
    options: &[String],
    rays: bool,
    called: &str,
) -> Result<Vec<u8>, String> {
    let clock = std::time::Instant::now();
    if let Some(to) = std::env::var_os("STOKED_KEEP_SHADERS") {
        let _ = std::fs::write(PathBuf::from(to).join(format!("{called}.cu")), program);
    }
    let text = |s: &str| CString::new(s).map_err(|e| e.to_string());
    let (source, name, headers, names) = (
        text(program)?,
        text("program_source")?,
        [
            text(HEADER)?,
            text(RAYS)?,
            text(SEE)?,
            text(WIDE)?,
            text(if program.contains("\"wide.h\"") { &WIDE_METAL } else { "" })?,
        ],
        [text("metal.h")?, text("rays.h")?, text("see.h")?, text("wide.h")?, text("wide_metal.h")?],
    );
    let options: Vec<CString> = options.iter().map(|o| text(o)).collect::<Result<_, _>>()?;
    let list = |v: &[CString]| -> Vec<*const c_char> { v.iter().map(|x| x.as_ptr()).collect() };
    let (h, n, o) = (list(&headers), list(&names), list(&options));
    let mut program = std::ptr::null_mut();
    // SAFETY: all texts live until the program is destroyed, and each buffer has the size the compiler names.
    unsafe {
        if (c.create)(&mut program, source.as_ptr(), name.as_ptr(), 5, h.as_ptr(), n.as_ptr()) != 0 {
            return Err("the CUDA compiler did not start".into());
        }
        let ok = (c.compile)(program, o.len() as i32, o.as_ptr());
        let mut size = 0;
        (c.log_size)(program, &mut size);
        let mut log = vec![0u8; size.max(1)];
        (c.log)(program, log.as_mut_ptr().cast());
        let log = String::from_utf8_lossy(&log).trim_end_matches('\0').to_string();
        if ok != 0 {
            (c.destroy)(&mut program);
            return Err(plain(&log));
        }
        let mut size = 0;
        let got = if rays { (c.ir_size)(program, &mut size) } else { (c.size)(program, &mut size) };
        let mut binary = vec![0u8; size];
        let got =
            got + if rays { (c.ir)(program, binary.as_mut_ptr()) } else { (c.code)(program, binary.as_mut_ptr()) };
        (c.destroy)(&mut program);
        if got != 0 || binary.is_empty() {
            return Err(format!("the CUDA compiler gave no code\n{log}"));
        }
        if std::env::var_os("STOKED_TELL_COMPILE").is_some() {
            eprintln!("compiled {}{} in {:.2} s", &called[..12], &called[64..], clock.elapsed().as_secs_f64());
        }
        Ok(binary)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn pieces_come_back_from_the_store() {
        let b = vec![vec![1u8, 2, 3], vec![], vec![9; 300]];
        let p = super::pack(&b);
        assert_eq!(super::unpack(&p), Some(b));
        assert_eq!(super::unpack(&p[..p.len() - 1]), None);
    }
    #[test]
    fn every_kernel_is_in_one_piece() {
        let source: String = (0..40).map(|i| format!("kernel void k{i}(device uint *x [[buffer(0)]], uint i [[thread_position_in_grid]]) {{ x[i] += {i}; {} }}\n", "x[i] *= 3; ".repeat(i % 7 * 20))).collect();
        let r = super::rewrite(&source, false).unwrap();
        let piece = super::deal(&source, &r.kernels, 16);
        assert!(piece.len() == 40 && (0..16).all(|p| piece.contains(&p)));
        assert_eq!(r.text.lines().filter(|l| l.starts_with(super::WRAPPER)).count(), 40);
    }
    #[test]
    fn marks_come_before_all_else() {
        let (s, n) = super::with_marks(
            ".entry a(\n{\n\t.local .align 16 .b8 \t__local_depot9[8];\n\tmov.u64 \t%SPL, __local_depot9;\n\tld.local.f32 %f1, [%SPL];\n}\n.entry b(\n{\n\tret;\n}\n",
            7,
        );
        assert_eq!(n, 1);
        assert_eq!(s.matches("st.local.u32").count(), 2);
        assert!(s.find("[%SPL+4], 7;").unwrap() < s.find("ld.local").unwrap());
    }
    #[test]
    fn rays_name_a_target_the_compiler_knows() {
        assert_eq!((super::oldest(12), super::oldest(13)), ("-arch=compute_60", "-arch=compute_75"));
    }
    #[test]
    fn messages_read_like_metals() {
        assert_eq!(
            super::plain("metal.h(3): error: no\nprogram(12): error: identifier \"x\" is undefined\n  x = 1;"),
            "program:12: error: identifier \"x\" is undefined\nmetal.h:3: error: no\n  x = 1;"
        );
    }
}
