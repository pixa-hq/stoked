//! Instruments for agents: ask a run for its first number out of the ordinary, who wrote an element and from what,
//! which outputs jump when the inputs move by their last digit, and who reads outside a buffer. Works for every kernel
//! under CUDA, with no word from the solvers. Told by the environment (the command `stoked probe` sets it); without
//! STOKED_PROBE a launch costs one test of a flag. See docs/instruments.md.
use crate::{
    Memory, Picture, Slot, TexArg, Texture, compile,
    cuda::{ARRAY, Card, Copy3D, Handle, Ptr, Side, open, symbol},
    layout::{self, Kind, Layout},
    rewrite::{self, Arg, Kernel, TEXTURES},
};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    ffi::{c_int, c_void},
    fmt::Write,
    sync::{LazyLock, Mutex},
};

type Res<T> = Result<T, String>;
fn env(k: &str) -> Option<String> {
    std::env::var(format!("STOKED_PROBE{k}")).ok().filter(|x| !x.is_empty())
}
pub static ON: LazyLock<bool> = LazyLock::new(|| env("").is_some_and(|m| m != "unset"));
/// What memory that is not promised to be empty starts with: every byte 255, which is not a number, or any other given
/// byte.
pub static FILL: LazyLock<Option<u8>> =
    LazyLock::new(|| if *ON { env("_FILL").and_then(|x| x.parse().ok()) } else { None });

pub struct Launch<'a> {
    pub kernel: &'a Kernel,
    pub module: usize,
    pub hold: &'a [(usize, Slot)],
    pub textures: &'a [Texture],
    pub base: Ptr,
    pub args: &'a [u8],
    pub groups: [u32; 3],
    pub group: [u32; 3],
    pub shared: u32,
}
struct Bound {
    name: String,
    ty: String,
    atomic: bool,
    layout: Option<Layout>,
    writes: bool,
    adds: bool,
}
struct Source {
    text: String,
    key: String,
    bounds: HashMap<String, HashMap<usize, Bound>>,
    seen: Option<usize>,
    wide: Option<usize>,
    other: Option<usize>,
    marked: Option<[usize; 2]>,
}
/// One buffer of a launch. `at`: where the kernel sees it begin.
struct Held {
    index: usize,
    at: Ptr,
    len: usize,
    serial: usize,
    offset: usize,
    writes: bool,
    constant: bool,
    picture: Option<*const Picture>,
}
#[derive(Default)]
struct Past {
    top: f64,
    launches: usize,
    crowd: bool,
}
struct Probe {
    mode: String,
    window: Option<(String, usize, usize)>,
    only: Vec<String>,
    skip: Vec<String>,
    go: bool,
    at: (usize, usize, usize, usize),
    back: usize,
    sources: HashMap<usize, Source>,
    made: usize,
    count: BTreeMap<String, (usize, usize, usize)>,
    past: HashMap<(String, usize, usize), Past>,
    copies: HashMap<(char, usize), Memory>,
    copy: unsafe extern "C" fn(Ptr, Ptr, usize, Handle) -> c_int,
    must: Vec<(String, String)>,
    met: BTreeSet<String>,
    seed: u32,
    nudge: usize,
    copy3: unsafe extern "C" fn(*const Copy3D, Handle) -> c_int,
    scan: usize,
    /// What was really looked at, by kernel and output: launches and elements. And what was passed over, and why.
    /// For `builds`: launches with equal results, with last digits that differ, and the version of the other compiler.
    same: (usize, usize, String),
    thin: Option<usize>,
    thinned: usize,
    when: BTreeMap<String, (usize, String)>,
    idle: Option<(usize, String, usize)>,
    cover: BTreeMap<String, (usize, u64)>,
    blind: BTreeMap<String, usize>,
    nudges: u64,
    /// For `launches`: which kernel ran, in order.
    ids: HashMap<(usize, String), u32>,
    order: Vec<u32>,
    /// For `wide`: by output and field, the largest usual size, the largest error, how many, where.
    wides: BTreeMap<(String, usize), (f64, f64, usize, String)>,
    strayed: BTreeMap<String, usize>,
    soft: BTreeMap<String, (usize, String)>,
    hard: BTreeMap<String, usize>,
    said: usize,
    last: Option<String>,
    known: Vec<u32>,
    writer: Option<usize>,
    own: Ptr,
    checked: usize,
    plain: BTreeSet<String>,
}
// SAFETY: raw pointers to pictures live no longer than one launch.
unsafe impl Send for Probe {}
static PROBE: LazyLock<Mutex<Res<Probe>>> = LazyLock::new(|| Mutex::new(Probe::new()));

pub fn note(module: usize, source: &str, key: &str) {
    let Ok(p) = &mut *PROBE.lock().unwrap() else { return };
    if let Some(to) = env("_SOURCES") {
        let _ = std::fs::create_dir_all(&to)
            .and_then(|_| std::fs::write(std::path::Path::new(&to).join(format!("{key}.metal")), source));
    }
    let flat = rewrite::flat(source);
    let all = layout::structs(&flat);
    let dense: String = flat.split_whitespace().collect();
    let body = |k: &str| {
        let from = dense.find(&format!("kernelvoid{k}(")).unwrap_or(0);
        let rest = &dense[from + 1..];
        rest[..rest.find("kernelvoid").unwrap_or(rest.len())].to_string()
    };
    let bounds = rewrite::said(source)
        .into_iter()
        .map(|(k, v)| {
            let body = body(&k);
            (
                k,
                v.into_iter()
                    .map(|(i, what)| {
                        let words: Vec<&str> = what
                            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                            .filter(|w| !w.is_empty() && !matches!(*w, "const" | "device" | "constant"))
                            .collect();
                        let ty = words.first().copied().unwrap_or("").to_string();
                        let words: Vec<&str> = if ty.starts_with("texture") {
                            words[..words.len() - what.contains("= ") as usize].to_vec()
                        } else {
                            words
                        };
                        let name = words.last().copied().unwrap_or("");
                        (
                            i,
                            Bound {
                                name: name.into(),
                                adds: body.contains(&format!("atomic_fetch_add_explicit(&{name}[")),
                                atomic: ty.contains("atomic"),
                                writes: what.contains("write"),
                                layout: layout::of(&ty, &all),
                                ty,
                            },
                        )
                    })
                    .collect(),
            )
        })
        .collect();
    p.sources.insert(
        module,
        Source {
            text: source.into(),
            key: key[..12.min(key.len())].into(),
            bounds,
            seen: None,
            wide: None,
            other: None,
            marked: None,
        },
    );
}
/// Every launch comes by here while an instrument is on.
pub fn launch(c: &Card, s: Handle, l: &Launch, run: &mut dyn FnMut() -> Res<()>) -> Res<()> {
    let mut p = PROBE.lock().unwrap();
    let p = p.as_mut().map_err(|e| format!("probe: {e}"))?;
    // A solver may pass over the error of one command: an instrument that fails must not look like one that found
    // nothing.
    p.launch(c, s, l, run).inspect_err(|e| {
        p.say(&format!("FAILED the instrument could not go on, nothing after launch {} was looked at: {e}", p.made));
        unsafe { _exit(4) }
    })
}
/// How many numbers of the program are what they were, and what is left to say when it ends.
extern "C" fn end() {
    if let Ok(p) = PROBE.lock()
        && let Ok(p) = &*p
    {
        p.finish();
    }
}
unsafe extern "C" {
    fn atexit(f: extern "C" fn()) -> c_int;
    fn _exit(code: c_int) -> !;
}

fn number(x: u32, k: Kind) -> String {
    match k {
        Kind::F32 => {
            let f = f32::from_bits(x);
            if x == u32::MAX {
                "unset(ffffffff)".into()
            } else if f == 0.0 || (1e-3..1e6).contains(&f.abs()) {
                format!("{f}")
            } else {
                format!("{f:.6e}")
            }
        }
        Kind::I32 => format!("{}", x as i32),
        _ => format!("{x}"),
    }
}
fn half(x: u32) -> String {
    let (e, m, s) = (x >> 10 & 31, (x & 1023) as f32 / 1024.0, if x & 0x8000 != 0 { -1.0 } else { 1.0f32 });
    format!(
        "{}",
        if e == 31 {
            if m == 0.0 { s * f32::INFINITY } else { f32::NAN }
        } else if e == 0 {
            s * m * 2f32.powi(-14)
        } else {
            s * (1.0 + m) * 2f32.powi(e as i32 - 15)
        }
    )
}
fn mix(mut x: u64) -> u64 {
    x ^= x >> 31;
    x = x.wrapping_mul(0x9E3779B97F4A7C15);
    x ^= x >> 29;
    x.wrapping_mul(0xBF58476D1CE4E5B9) ^ x >> 32
}

impl Probe {
    fn new() -> Res<Self> {
        let window = env("_WINDOW")
            .map(|w| {
                let (k, r) = w.split_once(':').ok_or("a window is KERNEL:FROM-TO")?;
                let (a, b) = r.split_once('-').unwrap_or((r, r));
                let n = |x: &str| x.parse::<usize>().map_err(|_| "a window is KERNEL:FROM-TO");
                Ok::<_, String>((k.into(), n(a)?, n(b)?))
            })
            .transpose()?;
        let list = |k: &str| env(k).map(|x| x.split(',').map(String::from).collect()).unwrap_or_default();
        // mSERIAL+BYTE:SIZE@LAUNCH
        let at = match env("_AT") {
            None => (0, 0, 0, 0),
            Some(a) => (|| {
                let (m, l) = a.strip_prefix('m')?.split_once('@')?;
                let (m, n) = m.split_once(':').unwrap_or((m, "4"));
                let (m, b) = m.split_once('+')?;
                Some((m.parse().ok()?, b.parse().ok()?, n.parse().ok()?, l.parse().ok()?))
            })()
            .ok_or("--at is mSERIAL+BYTE:SIZE@LAUNCH, as printed by `first`")?,
        };
        let lib = open(&["libcuda.so.1".into(), "libcuda.so".into()]).ok_or("no libcuda")?;
        let copy = unsafe { symbol(lib, "cuMemcpyDtoDAsync_v2") }.ok_or("cuMemcpyDtoDAsync is missing")?;
        let copy3 = unsafe { symbol(lib, "cuMemcpy3DAsync_v2") }.ok_or("cuMemcpy3DAsync is missing")?;
        if let Some(f) = env("_OUT") {
            let _ = std::fs::write(f, "");
        }
        unsafe { atexit(end) };
        Ok(Self {
            mode: env("").unwrap(),
            window,
            only: list("_KERNELS"),
            skip: list("_SKIP"),
            go: env("_GO").is_some(),
            at,
            back: env("_BACK").and_then(|x| x.parse().ok()).unwrap_or(3000),
            sources: HashMap::new(),
            made: 0,
            count: BTreeMap::new(),
            past: HashMap::new(),
            copies: HashMap::new(),
            copy,
            copy3,
            must: env("_MUST")
                .map(|m| {
                    m.split("&&&")
                        .filter_map(|x| x.split_once(':'))
                        .map(|(k, t)| (k.into(), t.split_whitespace().collect()))
                        .collect()
                })
                .unwrap_or_default(),
            met: BTreeSet::new(),
            seed: env("_SEED").and_then(|x| x.parse().ok()).unwrap_or(0),
            nudge: 0,
            scan: 0,
            same: (0, 0, String::new()),
            thin: env("_THIN").and_then(|x| x.parse().ok()),
            thinned: 0,
            when: BTreeMap::new(),
            idle: None,
            cover: BTreeMap::new(),
            blind: BTreeMap::new(),
            nudges: 0,
            ids: HashMap::new(),
            order: vec![],
            wides: BTreeMap::new(),
            strayed: BTreeMap::new(),
            soft: BTreeMap::new(),
            hard: BTreeMap::new(),
            said: 0,
            last: None,
            known: vec![],
            writer: None,
            own: 0,
            checked: 0,
            plain: BTreeSet::new(),
        })
    }
    fn say(&self, text: &str) {
        match env("_OUT") {
            Some(f) => {
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new().append(true).create(true).open(f) {
                    let _ = writeln!(f, "{text}");
                }
            }
            None => eprintln!("{text}"),
        }
    }
    fn stop(&self) -> ! {
        unsafe { _exit(3) }
    }

    fn pass_over(&mut self, what: &str, why: &str) {
        *self.blind.entry(format!("{what}: {why}")).or_default() += 1;
    }
    fn looked(&mut self, l: &Launch, name: &str, elements: usize) {
        let c = self.cover.entry(format!("{}/{}", l.kernel.name, name.split('`').nth(1).unwrap_or("?"))).or_default();
        c.0 += 1;
        c.1 += elements as u64;
    }
    fn of(l: &Launch, name: &str) -> String {
        format!("{}/{}", l.kernel.name, name.split('`').nth(1).unwrap_or("?"))
    }

    /// `--must KERNEL:TEXT`: the program that really runs KERNEL must hold TEXT, in its source or among the compiler's
    /// options. Else stop at once.
    fn meet(&mut self, l: &Launch) {
        let Some(src) = self.sources.get(&l.module) else { return };
        self.plain.insert(format!("{} {}", l.kernel.name, src.key));
        for (k, t) in &self.must {
            if *k != l.kernel.name {
                continue;
            }
            let dense: String = src.text.split_whitespace().collect();
            if dense.contains(t) || compile::options(&src.text).iter().any(|o| o == t) {
                self.met.insert(format!("{k}:{t}"));
            } else {
                self.say(&format!("WRONG PROGRAM `{k}` runs as program {} without `{t}`, which was asked for (--must). Stopped: no result of this run counts.", src.key));
                unsafe { _exit(5) }
            }
        }
    }

    // ---- Moving memory.
    fn room(&mut self, c: &Card, what: char, i: usize, len: usize) -> Res<Ptr> {
        if self.copies.get(&(what, i)).is_none_or(|m| m.len < len) {
            self.copies.remove(&(what, i));
            let m = Memory::new(c, len, false, true)?;
            // Ours do not count, so that names stay the same whichever instrument is on.
            crate::MADE.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            self.copies.insert((what, i), m);
        }
        Ok(self.copies[&(what, i)].at)
    }
    fn dup(&self, c: &Card, s: Handle, to: Ptr, from: Ptr, n: usize) -> Res<()> {
        if n == 0 {
            return Ok(());
        }
        c.check(unsafe { (self.copy)(to, from, n, s) })
    }
    fn pull(c: &Card, s: Handle, at: Ptr, len: usize) -> Res<Vec<u32>> {
        let mut v = vec![0u32; len.div_ceil(4)];
        if len > 0 {
            c.check(unsafe { (c.cu.down_later)(v.as_mut_ptr().cast(), at, len, s) })?;
        }
        c.check(unsafe { (c.cu.wait_stream)(s) })?;
        Ok(v)
    }
    fn push(c: &Card, s: Handle, at: Ptr, v: &[u32], len: usize) -> Res<()> {
        c.check(unsafe { (c.cu.up)(at, v.as_ptr().cast::<c_void>(), len, s) })?;
        c.check(unsafe { (c.cu.wait_stream)(s) })
    }

    fn launch(&mut self, c: &Card, s: Handle, l: &Launch, run: &mut dyn FnMut() -> Res<()>) -> Res<()> {
        let n = self.made;
        self.made += 1;
        let k = self.count.entry(l.kernel.name.clone()).or_insert((0, n, n));
        k.0 += 1;
        k.2 = n;
        let nth = k.0;
        if matches!(self.mode.as_str(), "launches" | "trail") {
            let i = self.ids.len() as u32;
            let i = *self.ids.entry((l.module, l.kernel.name.clone())).or_insert(i);
            self.order.push(i);
        }
        let inside = match &self.window {
            None => true,
            Some((k, a, b)) => {
                let at = self.count.get(k).map_or(0, |x| x.0);
                if at > *b {
                    self.finish();
                    self.stop();
                }
                at >= *a
            }
        };
        if nth == 1 {
            self.meet(l);
        }
        if self.mode == "launches"
            || self.mode == "nudge" && (self.seed == 0 || nth > 3)
            || !inside
            || !(self.only.is_empty() || self.only.contains(&l.kernel.name))
        {
            return run();
        }
        if !self.sources.contains_key(&l.module) {
            self.pass_over(&l.kernel.name, "its source is not known");
            return run();
        }
        // The first few of each kernel, then ever fewer: number 8, 16, 32 and so on.
        if self.thin.is_some_and(|t| nth > t && !nth.is_power_of_two()) {
            self.thinned += 1;
            return run();
        }
        self.checked += 1;
        let bounds = self.sources[&l.module].bounds.get(&l.kernel.name);
        let mut held: Vec<Held> = l
            .hold
            .iter()
            .filter_map(|(i, x)| match x {
                Slot::Buffer(b, at) if b.it.len > *at => Some(Held {
                    index: *i,
                    at: b.it.at + *at as u64,
                    len: b.it.len - at,
                    serial: b.it.serial,
                    offset: *at,
                    writes: l.kernel.writes.contains(i),
                    constant: false,
                    picture: None,
                }),
                Slot::Bytes(at) => Some(Held {
                    index: *i,
                    at: l.base + *at as u64,
                    len: bounds.and_then(|b| b.get(i)).and_then(|b| b.layout.as_ref()).map_or(0, |l| l.size),
                    serial: usize::MAX,
                    offset: *at,
                    writes: false,
                    constant: true,
                    picture: None,
                }),
                _ => None,
            })
            .filter(|h| l.kernel.args.contains(&Arg::Buffer(h.index)))
            .collect();
        // Pictures are looked at as plain memory beside them.
        let mut given = l.textures.iter();
        let mut at = 16;
        for a in &l.kernel.args {
            if !matches!(a, Arg::Texture(_)) {
                at += 8;
                continue;
            }
            let there = l.args[at..at + 8] != [0; 8];
            at += size_of::<TexArg>();
            let Arg::Texture(i) = a else { continue };
            if !there {
                continue;
            }
            let Some(t) = given.next() else { break };
            let t: &Picture = &t.it;
            let writes = self.sources[&l.module]
                .bounds
                .get(&l.kernel.name)
                .and_then(|b| b.get(&(TEXTURES + i)))
                .is_some_and(|b| b.writes);
            let len = t.shape.n.iter().product::<usize>().max(1) * t.shape.format.parts().2;
            held.push(Held {
                index: TEXTURES + i,
                at: 0,
                len,
                serial: t.arg.surf as usize,
                offset: 0,
                writes,
                constant: false,
                picture: Some(t),
            });
        }
        if held.iter().any(|h| h.picture.is_some()) {
            let whole = matches!(self.mode.as_str(), "jumps" | "builds");
            held.retain(|h| h.picture.is_none() || h.writes || whole);
            if matches!(self.mode.as_str(), "outside" | "races") {
                held.retain(|h| h.picture.is_none());
            }
            for (i, h) in held.iter_mut().enumerate().filter(|x| x.1.picture.is_some()) {
                h.at = self.room(c, 'x', i, h.len.next_multiple_of(4))?;
            }
        }
        match self.mode.as_str() {
            "first" => {
                self.keep(c, s, &held)?;
                run()?;
                self.fetch(c, s, &held)?;
                self.first(c, s, l, &held, n, nth)
            }
            "nudge" => {
                self.keep(c, s, &held)?;
                run()?;
                self.fetch(c, s, &held)?;
                self.nudged(c, s, l, &held)
            }
            "why" => self.why(c, s, l, &held, n, nth, run),
            "trail" => {
                run()?;
                self.trail(c, s, l, &held, n, nth)
            }
            "races" => {
                self.keep(c, s, &held)?;
                run()?;
                self.races(c, s, l, &held, n, nth)
            }
            "outside" => self.outside(c, s, l, &held, n, nth),
            "jumps" | "repeat" | "wide" => {
                self.keep(c, s, &held)?;
                self.jumps(c, s, l, &held, n, nth, run)
            }
            "own" => {
                self.keep(c, s, &held)?;
                self.own_memory(c, s, l, &held, n, nth, run)
            }
            "builds" => {
                self.keep(c, s, &held)?;
                self.builds(c, s, l, &held, n, nth, run)
            }
            m => Err(format!("no instrument is called {m}")),
        }
    }
    /// Between a picture and the plain memory beside it.
    fn swap(&self, c: &Card, s: Handle, h: &Held, out: bool) -> Res<()> {
        let Some(p) = h.picture else { return Ok(()) };
        let p = unsafe { &*p };
        let (n, size) = (p.shape.n, p.shape.format.parts().2);
        let (plain, there) = (
            Side { kind: 2, device: h.at, pitch: n[0] * size, height: n[1], ..Default::default() },
            Side { kind: ARRAY, array: p.array, ..Default::default() },
        );
        let (from, to) = if out { (there, plain) } else { (plain, there) };
        c.check(unsafe {
            (self.copy3)(&Copy3D { from, to, width_bytes: n[0] * size, height: n[1], depth: n[2].max(1) }, s)
        })
    }
    fn fetch(&self, c: &Card, s: Handle, held: &[Held]) -> Res<()> {
        for h in held.iter() {
            self.swap(c, s, h, true)?;
        }
        Ok(())
    }
    fn keep(&mut self, c: &Card, s: Handle, held: &[Held]) -> Res<()> {
        self.fetch(c, s, held)?;
        for (i, h) in held.iter().enumerate().filter(|x| x.1.writes) {
            let to = self.room(c, 'k', i, h.len)?;
            self.dup(c, s, to, h.at, h.len)?;
        }
        Ok(())
    }
    fn back(&mut self, c: &Card, s: Handle, what: char, held: &[Held]) -> Res<()> {
        for (i, h) in held.iter().enumerate().filter(|x| x.1.writes) {
            let from = self.copies[&(what, i)].at;
            self.dup(c, s, h.at, from, h.len)?;
            self.swap(c, s, h, false)?;
        }
        Ok(())
    }
    fn bound(&self, l: &Launch, i: usize) -> (String, Option<Layout>, bool) {
        self.sources[&l.module]
            .bounds
            .get(&l.kernel.name)
            .and_then(|b| b.get(&i))
            .map_or((format!("buffer {i}"), None, false), |b| {
                (format!("`{}` ({})", b.name, b.ty), b.layout.clone(), b.atomic)
            })
    }
    fn typed(&self, l: &Launch, h: &Held) -> (String, Option<Layout>, bool) {
        let (name, t, atomic) = self.bound(l, h.index);
        let Some(p) = h.picture else { return (name, t, atomic) };
        let (kind, many, size) = unsafe { &*p }.shape.format.parts();
        let one = match kind {
            0x20 => 4,
            0x10 => 2,
            _ => 1,
        };
        // A picture of single halves is read two at a time.
        let many = if size == 2 { 2 } else { many as usize };
        let kind = match one {
            4 => Kind::F32,
            2 => Kind::Half,
            _ => Kind::Other,
        };
        (
            name,
            Some(Layout {
                size: one * many,
                align: 4,
                fields: (0..many)
                    .map(|i| layout::Field {
                        at: i * one,
                        kind,
                        name: if size == 2 { ["", "next"][i].into() } else { format!(".{}", ["x", "y", "z", "w"][i]) },
                    })
                    .collect(),
            }),
            false,
        )
    }
    /// Which element of a buffer, or which cell of a picture.
    fn place(h: &Held, e: usize, size: usize) -> String {
        match h.picture {
            None => format!("element {e}"),
            Some(p) => {
                let s = unsafe { &(*p).shape };
                let k = e * size / s.format.parts().2;
                format!("cell ({}, {}, {}) of {:?}", k % s.n[0], k / s.n[0] % s.n[1], k / s.n[0] / s.n[1], s.n)
            }
        }
    }
    fn head(&self, l: &Launch, n: usize, nth: usize) -> String {
        format!("launch {n}, number {nth} of `{}`, program {}", l.kernel.name, self.sources[&l.module].key)
    }

    fn tools(&mut self, c: &Card) -> Res<()> {
        if self.scan != 0 {
            return Ok(());
        }
        let code = compile::compile(c, include_str!("scan.metal"), false)?;
        let m = crate::Module::load(c, &code.binary)?;
        self.scan = m.function(c, "mk_run_scan")? as usize;
        self.nudge = m.function(c, "mk_run_nudge")? as usize;
        std::mem::forget(m);
        Ok(())
    }
    /// Another card's rounding, in the first launches of each kernel: every kind of step starts a little otherwise,
    /// with no word from the solver.
    fn nudged(&mut self, c: &Card, s: Handle, l: &Launch, held: &[Held]) -> Res<()> {
        self.tools(c)?;
        for (i, h) in held.iter().enumerate().filter(|x| x.1.writes) {
            let (_, t, atomic) = self.typed(l, h);
            let Some(t) =
                t.filter(|t| !atomic && t.size % 4 == 0 && t.size > 0 && t.fields.iter().any(|f| f.kind == Kind::F32))
            else {
                continue;
            };
            let wide = t.size / 4;
            let words = h.len / t.size * wide;
            if words == 0 {
                continue;
            }
            let mut told = vec![words as u32, wide as u32, self.seed, 0];
            told.resize(4 + wide, 0);
            for f in &t.fields {
                if f.kind == Kind::F32 && f.at % 4 == 0 {
                    told[4 + f.at / 4] = 1;
                }
            }
            self.nudges += words as u64;
            let at = self.room(c, 'q', 0, told.len() * 4)?;
            Self::push(c, s, at, &told, told.len() * 4)?;
            #[repr(C)]
            struct Args {
                grid: [u32; 4],
                f: [u64; 4],
            }
            let mut a = Args { grid: [words as u32, 1, 1, 0], f: [h.at, self.copies[&('k', i)].at, at + 16, at] };
            let mut one = (&raw mut a).cast::<c_void>();
            c.check(unsafe {
                (c.cu.launch)(
                    self.nudge as Handle,
                    words.div_ceil(128) as u32,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    s,
                    &mut one,
                    std::ptr::null_mut(),
                )
            })?;
            self.swap(c, s, h, false)?;
        }
        c.check(unsafe { (c.cu.wait_stream)(s) })
    }

    // ---- The first number out of the ordinary.
    fn first(&mut self, c: &Card, s: Handle, l: &Launch, held: &[Held], n: usize, nth: usize) -> Res<()> {
        self.tools(c)?;
        const EACH: usize = 6;
        let mut asked = vec![];
        for (i, h) in held.iter().enumerate().filter(|x| x.1.writes) {
            let (name, layout, _) = self.typed(l, h);
            let Some(t) =
                layout.filter(|t| t.size % 4 == 0 && t.size > 0 && t.fields.iter().any(|f| f.kind != Kind::Other))
            else {
                self.pass_over(&Self::of(l, &name), "its type is not understood, or holds bytes only");
                continue;
            };
            if h.len / t.size * t.size == 0 {
                self.pass_over(&Self::of(l, &name), "shorter than one element");
                continue;
            }
            self.looked(l, &name, h.len / t.size);
            let wide = t.size / 4;
            let mut kinds = vec![0u32; wide];
            for f in &t.fields {
                if f.at % 4 == 0 {
                    kinds[f.at / 4] = match f.kind {
                        Kind::F32 => 1,
                        Kind::I32 => 2,
                        Kind::U32 => 3,
                        Kind::Half => 4,
                        _ => 0,
                    };
                }
            }
            asked.push((i, t, kinds, h.len / 4 / wide * wide));
        }
        if asked.is_empty() {
            return Ok(());
        }
        let (ks, os): (Vec<usize>, Vec<usize>) = asked
            .iter()
            .scan((0, 0), |a, x| {
                let r = *a;
                a.0 += x.2.len() + 4;
                a.1 += x.2.len() * EACH;
                Some(r)
            })
            .unzip();
        let (kn, on) = (
            ks.last().unwrap() + asked.last().unwrap().2.len() + 4,
            os.last().unwrap() + asked.last().unwrap().2.len() * EACH,
        );
        let (kp, op) = (self.room(c, 'q', 0, kn * 4)?, self.room(c, 'o', 0, on * 4)?);
        let mut told = vec![0u32; kn];
        for ((_, _, k, words), at) in asked.iter().zip(&ks) {
            told[*at..at + 4].copy_from_slice(&[*words as u32, k.len() as u32, 0, 0]);
            told[at + 4..at + 4 + k.len()].copy_from_slice(k);
        }
        c.check(unsafe { (c.cu.up)(kp, told.as_ptr().cast(), kn * 4, s) })?;
        c.check(unsafe { (c.cu.set8_later)(op, 0, on * 4, s) })?;
        for ((i, _, k, words), (ka, oa)) in asked.iter().zip(ks.iter().zip(&os)) {
            let threads = words.div_ceil(k.len()).div_ceil(64) * k.len();
            #[repr(C)]
            struct Args {
                grid: [u32; 4],
                f: [u64; 5],
            }
            let mut a = Args {
                grid: [threads as u32, 1, 1, 0],
                f: [
                    held[*i].at,
                    self.copies[&('k', *i)].at,
                    kp + (*ka as u64 + 4) * 4,
                    kp + *ka as u64 * 4,
                    op + *oa as u64 * 4,
                ],
            };
            let mut one = (&raw mut a).cast::<c_void>();
            c.check(unsafe {
                (c.cu.launch)(
                    self.scan as Handle,
                    threads.div_ceil(128) as u32,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    s,
                    &mut one,
                    std::ptr::null_mut(),
                )
            })?;
        }
        let got = Self::pull(c, s, op, on * 4)?;
        for ((i, t, _, _), oa) in asked.iter().zip(&os) {
            let h = &held[*i];
            let (name, _, atomic) = self.typed(l, h);
            let adds = self.sources[&l.module]
                .bounds
                .get(&l.kernel.name)
                .and_then(|b| b.get(&h.index))
                .is_some_and(|b| b.adds);
            for f in &t.fields {
                if f.kind == Kind::Other || f.at % 4 != 0 {
                    continue;
                }
                let o = &got[oa + f.at / 4 * EACH..][..EACH];
                if o[3] == 0 {
                    continue;
                }
                let id = format!(
                    "{}/{}{}",
                    l.kernel.name,
                    name.split('`').nth(1).unwrap_or("?"),
                    if f.name.is_empty() || f.name.starts_with(['.', '[']) {
                        f.name.clone()
                    } else {
                        format!(".{}", f.name)
                    }
                );
                let float = matches!(f.kind, Kind::F32 | Kind::Half);
                let top = if float { f32::from_bits(o[0]) as f64 } else { o[0] as f64 };
                let mean = f32::from_bits(o[4]) as f64 / o[3] as f64;
                // Sums that near their limit are rare among small ones; keys and packed bits are large everywhere.
                let trouble = if o[1] == 0 {
                    None
                } else if float {
                    Some("not a number")
                } else if atomic && (adds || (o[1] as f64) < 0.02 * o[3] as f64 && mean < (1u64 << 28) as f64) {
                    Some("a whole-number sum has passed half its limit; past the limit it changes its sign")
                } else {
                    None
                };
                if let Some(what) = trouble
                    && !self.skip.contains(&id)
                {
                    let new = !self.hard.contains_key(&id);
                    *self.hard.entry(id.clone()).or_default() += 1;
                    if new {
                        let at = !o[2] as usize;
                        let whole = h.len / t.size;
                        self.when.insert(id.clone(), (n, format!("{what}, {} of {whole}", o[1])));
                        // The first is told in full; what follows from it needs no more than its place in the order of
                        // events.
                        if self.said == 0 {
                            let text = self.tell(c, s, l, held, *i, at, n, nth, what, &id, o[1], whole)?;
                            self.said += 1;
                            self.say(&text);
                            if !self.go {
                                let e: u64 = self.cover.values().map(|x| x.1).sum();
                                self.say(&format!("LOOKED AT {} launches and {e} elements up to here; nothing before this was out of the ordinary by these rules (not a number, sums near their limit), nothing after it was looked at. The whole order of events: --go", self.checked));
                                self.stop();
                            }
                        }
                    }
                }
                if o[5] > 0 {
                    self.soft.entry(format!("{id} infinite")).or_insert((
                        n,
                        format!(
                            "{} of {} changed values are infinite (often on purpose: empty boxes, no hit)",
                            o[5], o[3]
                        ),
                    ));
                }
                let p = self.past.entry((l.kernel.name.clone(), h.index, f.at)).or_default();
                p.launches += 1;
                if float && p.launches > 64 && p.top > 0.0 && top > 10.0 * p.top {
                    self.soft.entry(format!("{id} jump")).or_insert((
                        n,
                        format!(
                            "largest size {top:.4e}, over {} launches before at most {:.4e}",
                            p.launches - 1,
                            p.top
                        ),
                    ));
                }
                if atomic && !float && !p.crowd && o[3] > 100 && mean > 0.0 && top > 100.0 * mean {
                    p.crowd = true;
                    self.soft.insert(
                        format!("{id} crowded"),
                        (
                            n,
                            format!(
                                "one element holds {top:.4e}, {:.0} times the average of the {} that changed",
                                top / mean,
                                o[3]
                            ),
                        ),
                    );
                }
                p.top = p.top.max(top);
            }
        }
        Ok(())
    }
    /// All about one element: its value before and after, who wrote it, and what one of these threads looked at.
    #[allow(clippy::too_many_arguments)]
    fn tell(
        &mut self,
        c: &Card,
        s: Handle,
        l: &Launch,
        held: &[Held],
        i: usize,
        word: usize,
        n: usize,
        nth: usize,
        what: &str,
        id: &str,
        many: u32,
        whole: usize,
    ) -> Res<String> {
        let h = &held[i];
        let mut o = String::new();
        let _ =
            writeln!(o, "FIRST {what}\n  {id} in {} ({many} such values in {whole} elements)", self.head(l, n, nth));
        let trace = self.trace(c, s, l, held, i, word * 4, 4)?;
        o += &trace;
        let name = self.typed(l, h).0;
        let name = name.split('`').nth(1).unwrap_or("?").to_string();
        o += &self.lines_that_write(l, &name);
        let sound = trace.split_once(" looked at ").is_some_and(|(_, t)| !t.contains("NaN") && !t.contains("inf"));
        if sound && what.starts_with("not") {
            let _ = writeln!(
                o,
                "HERE every number it looked at is finite and what it wrote is not: read this kernel. What it was given may still be wrong in size: then `why`, as below"
            );
        }
        let _ = writeln!(
            o,
            "NEXT who wrote what it looked at: stoked probe why --at NAME@{n} -- (the same command), with NAME from the list above\n     to go on past this finding: --skip {id}   its element: m{}+{}",
            h.serial,
            h.offset + word * 4
        );
        Ok(o)
    }
    fn row(t: &Layout, v: &[u32], shift: usize) -> String {
        t.fields
            .iter()
            .filter(|f| matches!(f.kind, Kind::Half) || f.kind != Kind::Other && f.at % 4 == 0)
            .take(14)
            .filter_map(|f| {
                let x = *v.get(shift + f.at / 4)?;
                Some(format!(
                    "{}{}",
                    if f.name.is_empty() { String::new() } else { format!("{}=", f.name.trim_start_matches('.')) },
                    if f.kind == Kind::Half { half(x >> (f.at % 4 * 8)) } else { number(x, f.kind) }
                ))
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
    /// The lines of the program that set this buffer, to find the place in the source files.
    fn lines_that_write(&self, l: &Launch, name: &str) -> String {
        let text = &self.sources[&l.module].text;
        let Some(at) = text.find(&format!("kernel void {}(", l.kernel.name)) else { return String::new() };
        let body = &text[at..];
        let body = &body[..body[1..].find("\nkernel void ").map_or(body.len(), |e| e + 1)];
        let sets = |line: &&str| {
            line.match_indices(&format!("{name}[")).any(|(i, _)| {
                let mut depth = 0;
                let rest = &line[i + name.len()..];
                let end = rest
                    .char_indices()
                    .find(|(_, c)| {
                        match c {
                            '[' => depth += 1,
                            ']' => depth -= 1,
                            _ => {}
                        }
                        depth == 0
                    })
                    .map_or(rest.len(), |(k, _)| k + 1);
                let after =
                    rest[end..].trim_start_matches(|c: char| c == '.' || c.is_ascii_alphanumeric()).trim_start();
                after.starts_with('=') && !after.starts_with("==")
                    || ["+=", "-=", "*=", "/=", "|="].iter().any(|o| after.starts_with(o))
                    || line[..i].ends_with("(&")
            })
        };
        let mut o = String::new();
        for x in body.lines().filter(sets).take(4) {
            let _ = writeln!(o, "  set in `{}` by: {}", l.kernel.name, x.trim().chars().take(220).collect::<String>());
        }
        o
    }
    /// Needs the kept copies ('k') of what the launch found. Leaves all buffers as the launch left them.
    fn trace(
        &mut self,
        c: &Card,
        s: Handle,
        l: &Launch,
        held: &[Held],
        i: usize,
        byte: usize,
        size: usize,
    ) -> Res<String> {
        let mut o = String::new();
        let h = &held[i];
        let (name, t, _) = self.typed(l, h);
        for (j, h) in held.iter().enumerate().filter(|x| x.1.writes) {
            let to = self.room(c, 't', j, h.len)?;
            self.dup(c, s, to, h.at, h.len)?;
        }
        let each = t.as_ref().map_or(4, |t| t.size);
        let e = byte / each;
        let len = each.min(h.len - e * each);
        let (old, now) = (
            Self::pull(c, s, self.copies[&('k', i)].at + (e * each) as u64, len)?,
            Self::pull(c, s, h.at + (e * each) as u64, len)?,
        );
        let plain =
            Layout { size: 4, align: 4, fields: vec![layout::Field { at: 0, kind: Kind::I32, name: String::new() }] };
        let show = |v: &[u32]| Self::row(t.as_ref().unwrap_or(&plain), v, 0);
        let _ = writeln!(o, "  {name} {}: found {}\n    left {}", Self::place(h, e, each), show(&old), show(&now));
        let mark = h.at + byte as u64;
        self.back(c, s, 'k', held)?;
        let log = self.seen(c, s, l, held, 1, mark, mark + size as u64, [0; 3])?;
        self.fetch(c, s, held)?;
        let again = Self::pull(c, s, h.at + (e * each) as u64, len)?;
        let who: BTreeSet<[u32; 3]> =
            (0..(log[9] as usize).min(256)).map(|k| [log[288 + k * 4], log[289 + k * 4], log[290 + k * 4]]).collect();
        if again != now {
            let _ = writeln!(
                o,
                "  CARE: launched again it leaves {}: it depends on the order of its threads, or on how it was compiled",
                show(&again)
            );
        }
        if h.picture.is_some() {
            let _ = writeln!(
                o,
                "  a picture: which thread wrote it is not traced (most kernels: the one of the same place)"
            );
        } else {
            let _ = writeln!(
                o,
                "  touched {} times{}, by {}{} threads",
                log[9],
                if log[9] > 256 { " (names of the first 256 kept)" } else { "" },
                if log[9] > 256 { "at least " } else { "" },
                who.len()
            );
        }
        // Of several threads the one that found the worst is not known: the first that came.
        if let Some(w) = (log[9] > 0).then(|| [log[288], log[289], log[290]]) {
            self.back(c, s, 'k', held)?;
            let log = self.seen(c, s, l, held, 2, 0, 0, w)?;
            self.back(c, s, 'k', held)?;
            let (all, mut had) = ((log[10] as usize).min(1024), BTreeSet::new());
            let mut lines = vec![];
            for k in 0..all {
                let r = &log[1312 + k * 4..];
                let (which, size, at) = (r[0] as usize, r[1] as usize, (r[2] as u64 | (r[3] as u64) << 32) as i64);
                if !had.insert((which, at)) {
                    continue;
                }
                let Some(h) = held.iter().find(|h| h.index == which) else { continue };
                let (name, t, _) = self.bound(l, which);
                if at < 0 || at as usize + size > h.len {
                    lines.push((9, format!("    {name} byte {at}: OUTSIDE the buffer of {} bytes", h.len)));
                    continue;
                }
                let at = at as usize;
                let v = Self::pull(c, s, h.at + at as u64, size)?;
                let bad = t.as_ref().is_some_and(|t| {
                    t.fields.iter().any(|f| {
                        f.at % 4 == 0
                            && v.get(f.at / 4).is_some_and(|x| match f.kind {
                                Kind::F32 => !f32::from_bits(*x).is_finite(),
                                Kind::I32 => (*x as i32).unsigned_abs() >= 1 << 30 && *x != i32::MAX as u32,
                                _ => false,
                            })
                    })
                });
                lines.push((
                    bad as i32,
                    format!(
                        "    m{}+{}:{size}  {name} element {}: {}",
                        h.serial,
                        h.offset + at,
                        at / t.as_ref().map_or(4, |t| t.size),
                        t.as_ref().map_or("(unknown type)".into(), |t| Some(Self::row(t, &v, 0))
                            .filter(|r| !r.is_empty())
                            .unwrap_or("(no field of 4 bytes)".into()))
                    ),
                ));
            }
            lines.sort_by_key(|l| -l.0);
            let kept = lines.len().min(24);
            let _ = writeln!(
                o,
                "  thread {w:?} looked at {} elements{}, as it found them:",
                had.len(),
                if log[10] > 1024 { " or more" } else { "" }
            );
            for (_, l) in &lines[..kept] {
                let _ = writeln!(o, "{l}");
            }
            if kept < lines.len() {
                let _ = writeln!(o, "    and {} more", lines.len() - kept);
            }
        }
        self.back(c, s, 't', held)?;
        c.check(unsafe { (c.cu.wait_stream)(s) })?;
        Ok(o)
    }
    /// Launch the variant whose pointers tell.
    #[allow(clippy::too_many_arguments)]
    fn seen(
        &mut self,
        c: &Card,
        s: Handle,
        l: &Launch,
        held: &[Held],
        ask: u32,
        lo: Ptr,
        hi: Ptr,
        thread: [u32; 3],
    ) -> Res<Vec<u32>> {
        let src = self.sources.get_mut(&l.module).unwrap();
        let (kept, make) = if self.mode == "wide" {
            (&mut src.wide, compile::wide as fn(&Card, &str) -> Result<compile::Code, String>)
        } else {
            (&mut src.seen, compile::seen as _)
        };
        if kept.is_none() {
            let code = make(c, &src.text).map_err(|e| {
                format!(
                    "the changed variant of the program with `{}`: {}",
                    l.kernel.name,
                    e.lines().take(6).collect::<Vec<_>>().join("\n")
                )
            })?;
            let m = crate::Module::load(c, &code.binary)?;
            *kept = Some(m.handle as usize);
            std::mem::forget(m);
        }
        let mut f = std::ptr::null_mut();
        let name = std::ffi::CString::new(format!("mk_run_{}", l.kernel.name)).unwrap();
        c.check(unsafe { (c.cu.function)(&mut f, kept.unwrap() as Handle, name.as_ptr()) })?;
        const LOG: usize = 1 << 16;
        let log = self.room(c, 'l', 0, LOG)?;
        c.check(unsafe { (c.cu.set8_later)(log, 0, LOG, s) })?;
        let head = [
            0u32,
            ask,
            lo as u32,
            (lo >> 32) as u32,
            hi as u32,
            (hi >> 32) as u32,
            thread[0],
            thread[1],
            thread[2],
            0,
            0,
            0,
            self.own as u32,
            (self.own >> 32) as u32,
        ];
        Self::push(c, s, log, &head, 56)?;
        // The same argument block, with the log and the end of each buffer. The block is 8-aligned throughout.
        let mut a: Vec<u8> = l.args[..16].to_vec();
        a.extend(log.to_le_bytes());
        let mut at = 16;
        for x in &l.kernel.args {
            let n = if matches!(x, Arg::Texture(_)) { size_of::<TexArg>() } else { 8 };
            a.extend(&l.args[at..at + n]);
            at += n;
            match x {
                Arg::Buffer(i) => a.extend(
                    held.iter()
                        .find(|h| h.index == *i && !h.constant)
                        .map_or(u64::MAX, |h| h.at + h.len as u64)
                        .to_le_bytes(),
                ),
                Arg::Textures(_) => a.extend(u64::MAX.to_le_bytes()),
                _ => {}
            }
        }
        let mut block: Vec<u64> =
            a.chunks(8).map(|b| u64::from_le_bytes(std::array::from_fn(|i| *b.get(i).unwrap_or(&0)))).collect();
        let mut one = block.as_mut_ptr().cast::<c_void>();
        let (g, n) = (l.groups, l.group);
        c.check(unsafe {
            (c.cu.launch)(f, g[0], g[1], g[2], n[0], n[1], n[2], l.shared, s, &mut one, std::ptr::null_mut())
        })
        .map_err(|e| format!("telling variant of {}: {e}", l.kernel.name))?;
        Self::pull(c, s, log, LOG)
    }

    // ---- Who wrote this element last before a launch, and from what.
    #[allow(clippy::too_many_arguments)]
    fn why(
        &mut self,
        c: &Card,
        s: Handle,
        l: &Launch,
        held: &[Held],
        n: usize,
        nth: usize,
        run: &mut dyn FnMut() -> Res<()>,
    ) -> Res<()> {
        let (serial, byte, size, until) = self.at;
        if n + self.back < until {
            return run();
        }
        let covers =
            |h: &&Held| h.serial == serial && !h.constant && byte >= h.offset && byte + size <= h.offset + h.len;
        if n >= until {
            let now = match held.iter().find(covers) {
                Some(h) => format!(
                    "At launch {until} it holds {:?} as whole numbers, {:?} as floats.",
                    Self::pull(c, s, h.at + (byte - h.offset) as u64, size)?
                        .iter()
                        .map(|x| *x as i32)
                        .collect::<Vec<_>>(),
                    Self::pull(c, s, h.at + (byte - h.offset) as u64, size)?
                        .iter()
                        .map(|x| f32::from_bits(*x))
                        .collect::<Vec<_>>()
                ),
                None => format!(
                    "CARE: launch {until} is `{}` and does not have m{serial}: this run is not the one that gave the name.",
                    l.kernel.name
                ),
            };
            let text = format!("WHY m{serial}+{byte}:{size}, before launch {until}\n{}\n{now}\nNOT SEEN writes by copies, textures, ray kernels or the processor; launches further back than {} (--back N).{}", self.last.clone().unwrap_or("No launch changed it in this stretch.".into()) + &self.idle.as_ref().map_or(String::new(), |(n, k, many)| format!("\nSince then {many} launches had this buffer to write and left the element as it was, the last `{k}`, launch {n}: they may have written the same value again, or not have touched it.")), self.back, self.writer.map_or(String::new(), |w| format!("\nNEXT stoked probe why --at NAME@{w} -- (the same command), with NAME from the list above")));
            self.said += 1;
            self.say(&text);
            self.stop();
        }
        let Some(i) = held.iter().position(|h| h.writes && covers(&h)) else { return run() };
        self.keep(c, s, held)?;
        run()?;
        self.fetch(c, s, held)?;
        let h = &held[i];
        let at = byte - h.offset;
        let (old, now) =
            (Self::pull(c, s, self.copies[&('k', i)].at + at as u64, size)?, Self::pull(c, s, h.at + at as u64, size)?);
        if !self.known.is_empty() && self.known != old {
            self.writer = None;
            self.last = Some(format!(
                "Changed between launches (a copy, a texture pass or the processor), before {}",
                self.head(l, n, nth)
            ));
        }
        if old == now {
            self.idle = Some((n, l.kernel.name.clone(), self.idle.take().map_or(0, |x| x.2) + 1));
        } else {
            self.idle = None;
            self.writer = Some(n);
            self.last = Some(format!(
                "Last changed by {}\n{}",
                self.head(l, n, nth),
                self.trace(c, s, l, held, i, at, size)?.trim_end()
            ));
        }
        self.known = now;
        Ok(())
    }

    // ---- Who looks outside a buffer. The kernels themselves run in the telling variant.
    fn outside(&mut self, c: &Card, s: Handle, l: &Launch, held: &[Held], n: usize, nth: usize) -> Res<()> {
        let log = self.seen(c, s, l, held, 0, 0, 0, [0; 3])?;
        let mut had = BTreeSet::new();
        // The pointers note that they were used at all: a variant that never asks them would find nothing, always.
        if log[14] == 0 {
            self.pass_over(&l.kernel.name, "touched no buffer that knows its end");
        } else {
            for h in held.iter().filter(|h| !h.constant) {
                let (name, t, _) = self.bound(l, h.index);
                self.looked(l, &name, h.len / t.map_or(4, |t| t.size.max(1)));
            }
        }
        for k in 0..(log[0] as usize).min(32) {
            let r = &log[32 + k * 8..];
            let (which, at) = (r[0] as usize, (r[2] as u64 | (r[3] as u64) << 32) as i64);
            if !had.insert(which) {
                continue;
            }
            let id = format!("{}/{which}", l.kernel.name);
            let new = !self.hard.contains_key(&id);
            *self.hard.entry(id.clone()).or_default() += log[0] as usize;
            if !new || self.skip.contains(&id) {
                continue;
            }
            let (name, t, _) = self.bound(l, which);
            let size = t.map_or(r[1] as i64, |t| t.size as i64);
            let len = held.iter().find(|h| h.index == which).map_or(0, |h| h.len);
            self.said += 1;
            self.say(&format!("OUTSIDE {name} in {}: thread [{}, {}, {}] touches element {}, the buffer holds {} ({} such accesses in this launch)", self.head(l, n, nth), r[4], r[5], r[6], at.div_euclid(size), len as i64 / size, log[0]));
        }
        Ok(())
    }

    // ---- Words that one thread changes and another touches in the same launch, without an atomic.
    fn races(&mut self, c: &Card, s: Handle, l: &Launch, held: &[Held], n: usize, nth: usize) -> Res<()> {
        for (i, h) in held.iter().enumerate().filter(|x| x.1.writes) {
            let (name, t, atomic) = self.bound(l, h.index);
            let id = format!("{}/{}", l.kernel.name, name.split('`').nth(1).unwrap_or("?"));
            if atomic || h.len < 4 || self.skip.contains(&id) {
                self.pass_over(&id, if atomic { "atomic" } else { "skipped" });
                continue;
            }
            let (old, now) =
                (Self::pull(c, s, self.copies[&('k', i)].at, h.len / 4 * 4)?, Self::pull(c, s, h.at, h.len / 4 * 4)?);
            if old == now {
                self.pass_over(&id, "changed nothing in these launches");
                continue;
            }
            for (j, h) in held.iter().enumerate().filter(|x| x.1.writes) {
                let to = self.room(c, 't', j, h.len)?;
                self.dup(c, s, to, h.at, h.len)?;
            }
            let own = self.room(c, 'w', 0, h.len + 256)?;
            c.check(unsafe { (c.cu.set8_later)(own, 0, h.len, s) })?;
            self.back(c, s, 'k', held)?;
            self.own = own;
            self.seen(c, s, l, held, 3, h.at, h.at + h.len as u64 / 4 * 4, [0; 3])?;
            self.back(c, s, 't', held)?;
            let own = Self::pull(c, s, own, h.len / 4 * 4)?;
            if own.iter().all(|x| *x == 0) {
                self.pass_over(&id, "no thread was seen touching it");
                continue;
            }
            self.looked(l, &name, own.len());
            let size = t.as_ref().map_or(4, |t| t.size).max(4);
            let hit: BTreeSet<usize> = own
                .iter()
                .enumerate()
                .filter(|(j, x)| **x >> 31 == 1 && old[*j] != now[*j])
                .map(|(j, _)| j * 4 / size)
                .collect();
            let Some(e) = hit.first() else { continue };
            let new = !self.hard.contains_key(&id);
            *self.hard.entry(id.clone()).or_default() += hit.len();
            if !new {
                continue;
            }
            let word = *e * size / 4;
            let show = |v: &[u32]| t.as_ref().map_or(String::new(), |t| Self::row(t, &v[word..], 0));
            self.said += 1;
            self.say(&format!("RACE {id} in {}: {} of {} elements are changed by a thread while another touches them, first element {e}: found {} left {}{}", self.head(l, n, nth), hit.len(), h.len / size, show(&old), show(&now),
                if size > 4 { "\n  (an access counts for the whole struct: threads that keep to different fields are no fault)" } else { "" }));
        }
        Ok(())
    }

    // ---- Which outputs change by far more than the last digit when the inputs change by it.
    #[allow(clippy::too_many_arguments)]
    fn jumps(
        &mut self,
        c: &Card,
        s: Handle,
        l: &Launch,
        held: &[Held],
        n: usize,
        nth: usize,
        run: &mut dyn FnMut() -> Res<()>,
    ) -> Res<()> {
        let exact = self.mode == "repeat";
        let mut was = vec![];
        for h in held {
            was.push(Self::pull(c, s, h.at, h.len / 4 * 4)?);
        }
        run()?;
        self.fetch(c, s, held)?;
        let mut truth = vec![];
        for h in held {
            truth.push(if h.writes { Self::pull(c, s, h.at, h.len / 4 * 4)? } else { vec![] });
        }
        let types: Vec<(String, Option<Layout>, bool)> = held.iter().map(|h| self.typed(l, h)).collect();
        let kinds: Vec<Vec<Kind>> = types
            .iter()
            .map(|(_, t, _)| {
                t.as_ref().filter(|t| t.size % 4 == 0 && t.size > 0).map_or(vec![Kind::Other], |t| {
                    let mut k = vec![Kind::Other; t.size / 4];
                    for f in &t.fields {
                        if f.at % 4 == 0 {
                            k[f.at / 4] = f.kind;
                        }
                    }
                    k
                })
            })
            .collect();
        for (h, ((name, t, _), k)) in held.iter().zip(types.iter().zip(&kinds)).filter(|x| x.0.writes) {
            if !exact && k.iter().all(|k| *k == Kind::Other) {
                self.pass_over(&Self::of(l, name), "its type is not understood, or holds bytes only");
            } else {
                self.looked(l, name, h.len / t.as_ref().map_or(4, |t| t.size.max(1)));
            }
        }
        if self.mode == "jumps" && !kinds.iter().flatten().any(|k| *k == Kind::F32) {
            self.pass_over(&l.kernel.name, "has no float whose last digit could be changed");
        }
        let float = |x: u32| f32::from_bits(x).is_finite();
        let mut found: Vec<(f64, String)> = vec![];
        let wide = self.mode == "wide";
        for trial in 0..if wide { 1 } else { 2u64 } {
            let mut given: Vec<Vec<u32>> = vec![vec![]; held.len()];
            for (i, ((h, v), k)) in held.iter().zip(&was).zip(&kinds).enumerate() {
                if v.is_empty() || !h.writes && self.mode != "jumps" {
                    continue;
                }
                if self.mode != "jumps" {
                    Self::push(c, s, h.at, v, v.len() * 4)?;
                    self.swap(c, s, h, false)?;
                    continue;
                }
                // Up or down by the last digit; zero stays zero.
                let moved: Vec<u32> = v
                    .iter()
                    .enumerate()
                    .map(|(j, x)| {
                        if k[j % k.len()] == Kind::F32 && float(*x) && x << 1 > 0x0200_0000 {
                            if mix((n as u64) << 40 ^ (h.index as u64) << 34 ^ trial << 33 ^ j as u64) & 1 == 0 {
                                x + 1
                            } else {
                                x - 1
                            }
                        } else {
                            *x
                        }
                    })
                    .collect();
                Self::push(c, s, h.at, &moved, v.len() * 4)?;
                self.swap(c, s, h, false)?;
                given[i] = moved;
            }
            if wide {
                let log = self.seen(c, s, l, held, 0, 0, 0, [0; 3])?;
                if log[0] > 0 {
                    *self.strayed.entry(l.kernel.name.clone()).or_default() += 1;
                }
            } else {
                run()?;
            }
            self.fetch(c, s, held)?;
            for (i, h) in held.iter().enumerate().filter(|x| x.1.writes) {
                let got = Self::pull(c, s, h.at, h.len / 4 * 4)?;
                let (t, k, w) = (&truth[i], &kinds[i], kinds[i].len());
                // The size of each field: root mean square of what this launch changed.
                let (mut sum, mut many) = (vec![0f64; w], vec![0usize; w]);
                for (j, x) in t.iter().enumerate() {
                    if k[j % w] == Kind::F32 && float(*x) && *x != was[i][j] {
                        sum[j % w] += (f32::from_bits(*x) as f64).powi(2);
                        many[j % w] += 1;
                    }
                }
                for f in 0..w {
                    if many[f] == 0 && k[f] == Kind::F32 {
                        for x in t.iter().skip(f).step_by(w).filter(|x| float(**x) && **x << 1 != 0) {
                            sum[f] += (f32::from_bits(*x) as f64).powi(2);
                            many[f] += 1;
                        }
                    }
                }
                let size: Vec<f64> = sum.iter().zip(&many).map(|(s, n)| (s / (*n).max(1) as f64).sqrt()).collect();
                let differ = |j: usize, a: u32, b: u32| -> f64 {
                    if a == b {
                        return 0.0;
                    }
                    if exact && k[j % w] != Kind::F32 {
                        return 1.0;
                    }
                    match k[j % w] {
                        Kind::F32 => {
                            let (x, y) = (f32::from_bits(a) as f64, f32::from_bits(b) as f64);
                            if x == y {
                                0.0
                            } else if !(x - y).is_finite() {
                                f64::INFINITY
                            } else {
                                (x - y).abs() / size[j % w].max(1e-300)
                            }
                        }
                        Kind::I32 => {
                            let (x, y) = (a as i32 as f64, b as i32 as f64);
                            if (x - y).abs() <= 1.0 + 1e-3 * x.abs().max(y.abs()) {
                                0.0
                            } else {
                                (x - y).abs() / x.abs().max(1.0)
                            }
                        }
                        Kind::U32 => {
                            if a.abs_diff(b) <= 1 && a.max(b) > 1000 {
                                0.0
                            } else {
                                1.0
                            }
                        }
                        Kind::Half => {
                            let h = |x: u32| half(x).parse::<f32>().unwrap_or(f32::NAN);
                            [0, 16]
                                .iter()
                                .map(|s| {
                                    let (x, y) = (h(a >> s), h(b >> s));
                                    if x == y {
                                        0.0
                                    } else {
                                        (x - y).abs() as f64 / (x.abs().max(y.abs()) as f64).max(1e-2) / 10.0
                                    }
                                })
                                .fold(0.0, f64::max)
                        }
                        Kind::Other => 0.0,
                    }
                };
                let least = if exact { 0.0 } else { 1e-3 }; // of its usual size
                let mut rows: BTreeMap<usize, (f64, usize)> = BTreeMap::new();
                for (j, (a, b)) in t.iter().zip(&got).enumerate() {
                    // What the launch does not write keeps the moved number: no output.
                    if given[i].get(j) == Some(b) && *a == was[i][j] {
                        continue;
                    }
                    let d = differ(j, *a, *b);
                    if d > least {
                        let r = rows.entry(j / w).or_insert((0.0, j));
                        if d > r.0 {
                            *r = (d, j);
                        }
                    }
                }
                if rows.is_empty() {
                    continue;
                }
                if wide {
                    // Judged at the end, against the largest usual size a field ever had: at rest, what is left of a
                    // difference is all noise and harms nobody.
                    let name = types[i].0.split('`').nth(1).unwrap_or("?");
                    let id = format!("{}/{name}", l.kernel.name);
                    if self.skip.contains(&id) {
                        continue;
                    }
                    let whole = rows.values().filter(|r| k[r.1 % w] != Kind::F32).count();
                    if whole > 0 {
                        self.soft.entry(format!("{id} whole numbers")).or_insert((n, format!("{whole} of {} elements decide otherwise in double (right on an edge, or another place in a list)", t.len() / w)));
                    }
                    for (e, (_, j)) in rows.iter().filter(|r| k[r.1.1 % w] == Kind::F32) {
                        let f = j % w;
                        let (x, y) = (f32::from_bits(t[*j]) as f64, f32::from_bits(got[*j]) as f64);
                        let off = (x - y).abs() / x.abs().max(y.abs()).max(size[f]).max(1e-300);
                        let r = self.wides.entry((id.clone(), f)).or_insert((0.0, 0.0, 0, String::new()));
                        r.0 = r.0.max(size[f]);
                        r.2 += 1;
                        if (x - y).abs() > r.1 && off > 1e-2 {
                            r.1 = (x - y).abs();
                            let part = types[i]
                                .1
                                .as_ref()
                                .and_then(|t| t.fields.iter().find(|q| q.at / 4 == f))
                                .map_or("", |q| q.name.as_str());
                            r.3 = format!(
                                "m{}+{}:{}  {} {part}: {x:e} in float, {y:e} in double",
                                h.serial,
                                h.offset + e * w * 4,
                                w * 4,
                                Self::place(h, *e, w * 4)
                            );
                            r.3 = format!(
                                "in launch {n}, number {nth}, program {}\n    {}",
                                self.sources[&l.module].key.get(..12).unwrap_or(""),
                                r.3
                            );
                        }
                    }
                    continue;
                }
                // A list in another order is no jump: the same element elsewhere among the changed ones.
                let same =
                    |a: usize, b: usize| (0..w).all(|f| differ(a * w + f, t[a * w + f], got[b * w + f]) <= least);
                let moved = if rows.len() <= 3000 {
                    rows.keys()
                        .filter(|a| rows.keys().any(|b| *a != b && same(**a, *b)))
                        .copied()
                        .collect::<BTreeSet<_>>()
                } else {
                    BTreeSet::new()
                };
                let id = format!("{}/{}", l.kernel.name, types[i].0.split('`').nth(1).unwrap_or("?"));
                if self.skip.contains(&id) {
                    continue;
                }
                let mut real: Vec<_> = rows.iter().filter(|r| !moved.contains(r.0)).collect();
                real.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
                if real.is_empty() {
                    self.soft
                        .entry(format!("{id} reordered"))
                        .or_insert((n, format!("{} elements come in another order, otherwise the same", moved.len())));
                    continue;
                }
                *self.hard.entry(id.clone()).or_default() += real.len();
                let mut o = format!(
                    "{} {id} in {}, trial {trial}: {} of {} elements{}",
                    if self.mode == "jumps" { "JUMPS" } else { "DIFFERS when repeated (threads race)" },
                    self.head(l, n, nth),
                    real.len(),
                    t.len() / w,
                    if moved.is_empty() {
                        String::new()
                    } else {
                        format!("; {} more only changed places", moved.len())
                    }
                );
                for (e, (d, j)) in real.iter().take(3) {
                    let f = types[i]
                        .1
                        .as_ref()
                        .and_then(|t| t.fields.iter().find(|f| f.at / 4 == j % w))
                        .map_or("", |f| f.name.as_str());
                    let _ = write!(
                        o,
                        "\n    m{}+{}:{}  {}{}{f}: {} becomes {} ({d:.1e} of its usual size)",
                        h.serial,
                        h.offset + **e * w * 4,
                        w * 4,
                        Self::place(h, **e, w * 4),
                        if f.is_empty() || f.starts_with(['.', '[']) { "" } else { " ." },
                        number(t[*j], k[j % w]),
                        number(got[*j], k[j % w])
                    );
                }
                found.push((real[0].1.0, o));
            }
        }
        for ((h, v), t) in held.iter().zip(&was).zip(&truth) {
            let v = if h.writes { t } else { v };
            if !v.is_empty() {
                Self::push(c, s, h.at, v, v.len() * 4)?;
                self.swap(c, s, h, false)?;
            }
        }
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (_, o) in found.into_iter().take(1) {
            self.said += 1;
            if self.said <= 12 {
                self.say(&o);
            }
        }
        Ok(())
    }
    /// Does an output depend on what lay in the threads' own memory (arrays and vectors inside a kernel) before they
    /// started? The kernel runs with that memory written all over by one small number, then by another.
    #[allow(clippy::too_many_arguments)]
    fn own_memory(
        &mut self,
        c: &Card,
        s: Handle,
        l: &Launch,
        held: &[Held],
        n: usize,
        nth: usize,
        run: &mut dyn FnMut() -> Res<()>,
    ) -> Res<()> {
        let src = self.sources.get_mut(&l.module).unwrap();
        if src.marked.is_none() {
            let mut two = [0; 2];
            for (i, x) in two.iter_mut().enumerate() {
                let (code, _) = compile::marked(c, &src.text, i as u32 + 1)
                    .map_err(|e| format!("the marked program with `{}`: {e}", l.kernel.name))?;
                let m = crate::Module::load(c, &code)?;
                *x = m.handle as usize;
                std::mem::forget(m);
            }
            src.marked = Some(two);
        }
        let two = src.marked.unwrap();
        let outs: Vec<usize> = (0..held.len()).filter(|i| held[*i].writes).collect();
        let mut got: Vec<Vec<Vec<u32>>> = vec![];
        // The first mark twice: what then differs has another cause.
        for m in [two[0], two[1], two[0]] {
            let mut f = std::ptr::null_mut();
            let name = std::ffi::CString::new(format!("mk_run_{}", l.kernel.name)).unwrap();
            c.check(unsafe { (c.cu.function)(&mut f, m as Handle, name.as_ptr()) })?;
            let mut block: Vec<u64> = l
                .args
                .chunks(8)
                .map(|b| u64::from_le_bytes(std::array::from_fn(|i| *b.get(i).unwrap_or(&0))))
                .collect();
            let mut one = block.as_mut_ptr().cast::<c_void>();
            let (g, q) = (l.groups, l.group);
            c.check(unsafe {
                (c.cu.launch)(f, g[0], g[1], g[2], q[0], q[1], q[2], l.shared, s, &mut one, std::ptr::null_mut())
            })
            .and_then(|_| c.check(unsafe { (c.cu.wait_stream)(s) }))
            .map_err(|e| {
                format!("FOUND `{}` cannot run launch {n} with marks in its own memory: {e}", l.kernel.name)
            })?;
            self.fetch(c, s, held)?;
            got.push(outs.iter().map(|i| Self::pull(c, s, held[*i].at, held[*i].len / 4 * 4)).collect::<Res<_>>()?);
            self.back(c, s, 'k', held)?;
        }
        run()?;
        self.fetch(c, s, held)?;
        for (o, i) in outs.iter().enumerate() {
            let h = &held[*i];
            let (name, t, _) = self.typed(l, h);
            let id = Self::of(l, &name);
            let w = t.as_ref().map_or(1, |t| (t.size / 4).max(1));
            self.looked(l, &name, got[0][o].len() / w);
            if self.skip.contains(&id) {
                continue;
            }
            let odd: Vec<usize> = (0..got[0][o].len()).filter(|j| got[0][o][*j] != got[1][o][*j]).collect();
            let steady = got[0][o] == got[2][o];
            if odd.is_empty() {
                continue;
            }
            // The unused fourth number of a float3 is carried along unwritten, and harms nobody.
            let used = |j: usize| t.as_ref().is_none_or(|t| t.size < 4 || t.fields.iter().any(|f| f.at / 4 == j % w));
            let many = odd.iter().filter(|j| used(**j)).map(|j| j / w).collect::<BTreeSet<_>>().len();
            if many == 0 {
                continue;
            }
            if !steady {
                self.soft.entry(format!("{id} not steady")).or_insert((
                    n,
                    "differs with the same marks too: threads race, or fill a list in any order (`races`, `repeat`)"
                        .into(),
                ));
                continue;
            }
            *self.hard.entry(id.clone()).or_default() += 1;
            let whole = got[0][o].len() / w;
            self.when.entry(id.clone()).or_insert((n, format!("{many} of {whole} elements depend on it")));
            if self.plain.insert(format!("said {}", l.kernel.name)) {
                let mut text = format!(
                    "OWN MEMORY read before it was written: {id} in {}: {many} of {whole} elements depend on what lay there",
                    self.head(l, n, nth)
                );
                for j in odd.iter().filter(|j| used(**j)).take(3) {
                    let f = t.as_ref().and_then(|t| t.fields.iter().find(|f| f.at / 4 == j % w));
                    let k = f.map_or(Kind::U32, |f| f.kind);
                    let _ = write!(
                        text,
                        "\n    m{}+{}:{}@{n}  {} {}: {} with 1 there, {} with 2",
                        h.serial,
                        h.offset + j / w * w * 4,
                        w * 4,
                        Self::place(h, j / w, w * 4),
                        f.map_or("", |f| f.name.as_str()),
                        number(got[0][o][*j], k),
                        number(got[1][o][*j], k)
                    );
                }
                text += "\n    An array or vector in the source that is not set on every path, or a compiler that moved the writing: compare with `builds`";
                self.said += 1;
                self.say(&text);
            }
        }
        c.check(unsafe { (c.cu.wait_stream)(s) })
    }
    /// The same launch by two builds of its kernel, from the same memory. The run goes on with the first. What differs
    /// is held against what the first build itself does when it runs again and when its inputs move by their last
    /// digit: rounding cannot do more than that by much.
    #[allow(clippy::too_many_arguments)]
    fn builds(
        &mut self,
        c: &Card,
        s: Handle,
        l: &Launch,
        held: &[Held],
        n: usize,
        nth: usize,
        run: &mut dyn FnMut() -> Res<()>,
    ) -> Res<()> {
        const TRIALS: usize = 5;
        let with = env("_WITH").ok_or("builds needs --with: the path of another libnvrtc, or compiler options")?;
        let src = self.sources.get_mut(&l.module).unwrap();
        if src.other.is_none() {
            let (code, v) = compile::other(c, &src.text, &with).map_err(|e| {
                format!(
                    "the other build of the program with `{}`: {}",
                    l.kernel.name,
                    e.lines().take(6).collect::<Vec<_>>().join("\n")
                )
            })?;
            if code.key.starts_with(&src.key) {
                return Err(format!("--with {with} gives the very same build: nothing to compare"));
            }
            let m = crate::Module::load(c, &code.binary)?;
            src.other = Some(m.handle as usize);
            std::mem::forget(m);
            self.same.2 = v;
        }
        let mut f = std::ptr::null_mut();
        let name = std::ffi::CString::new(format!("mk_run_{}", l.kernel.name)).unwrap();
        c.check(unsafe { (c.cu.function)(&mut f, self.sources[&l.module].other.unwrap() as Handle, name.as_ptr()) })?;
        let pull = |h: &Held| Self::pull(c, s, h.at, h.len / 4 * 4);
        let was: Vec<Vec<u32>> = held.iter().map(pull).collect::<Res<_>>()?;
        run()?;
        self.fetch(c, s, held)?;
        let outs: Vec<usize> = (0..held.len()).filter(|i| held[*i].writes).collect();
        let truth: Vec<Vec<u32>> = outs.iter().map(|i| pull(&held[*i])).collect::<Res<_>>()?;
        let put = |i: usize, v: &[u32]| -> Res<()> {
            if v.is_empty() {
                return Ok(());
            }
            Self::push(c, s, held[i].at, v, v.len() * 4)?;
            self.swap(c, s, &held[i], false)
        };
        let second = || -> Res<Vec<Vec<u32>>> {
            for i in &outs {
                put(*i, &was[*i])?;
            }
            let mut block: Vec<u64> = l
                .args
                .chunks(8)
                .map(|b| u64::from_le_bytes(std::array::from_fn(|i| *b.get(i).unwrap_or(&0))))
                .collect();
            let mut one = block.as_mut_ptr().cast::<c_void>();
            let (g, m) = (l.groups, l.group);
            c.check(unsafe {
                (c.cu.launch)(f, g[0], g[1], g[2], m[0], m[1], m[2], l.shared, s, &mut one, std::ptr::null_mut())
            })
            .and_then(|_| c.check(unsafe { (c.cu.wait_stream)(s) }))
            .map_err(|e| {
                format!(
                    "FOUND the other build of `{}` cannot even run launch {n}, which the first build runs: {e}",
                    l.kernel.name
                )
            })?;
            self.fetch(c, s, held)?;
            outs.iter().map(|i| pull(&held[*i])).collect()
        };
        let got = second()?;
        let types: Vec<(String, Option<Layout>, bool)> = held.iter().map(|h| self.typed(l, h)).collect();
        let kinds: Vec<Vec<Kind>> = types
            .iter()
            .map(|(_, t, _)| {
                t.as_ref().filter(|t| t.size % 4 == 0 && t.size > 0).map_or(vec![Kind::Other], |t| {
                    let mut k = vec![Kind::Other; t.size / 4];
                    for f in &t.fields {
                        if f.at % 4 == 0 {
                            k[f.at / 4] = f.kind;
                        }
                    }
                    k
                })
            })
            .collect();
        // By how much two values of a field differ, as a part of its usual size. Whole numbers and words of unknown
        // type: equal or not.
        let mut size: Vec<Vec<f64>> = vec![];
        for (o, i) in outs.iter().enumerate() {
            let (t, k) = (&truth[o], &kinds[*i]);
            let w = k.len();
            let (mut sum, mut many) = (vec![0.0f64; w], vec![0usize; w]);
            for (j, x) in t.iter().enumerate() {
                let v = f32::from_bits(*x);
                if k[j % w] == Kind::F32 && v.is_finite() && *x != was[*i][j] {
                    sum[j % w] += (v as f64).powi(2);
                    many[j % w] += 1;
                }
            }
            // A field this launch only wrote again has the size of all its values.
            for f in 0..w {
                if many[f] == 0 {
                    for x in t.iter().skip(f).step_by(w).filter(|x| **x << 1 != 0 && f32::from_bits(**x).is_finite()) {
                        sum[f] += (f32::from_bits(*x) as f64).powi(2);
                        many[f] += 1;
                    }
                }
            }
            size.push(sum.iter().zip(&many).map(|(s, n)| (s / (*n).max(1) as f64).sqrt()).collect());
        }
        let differ = |o: usize, j: usize, a: u32, b: u32| -> f64 {
            if a == b {
                return 0.0;
            }
            let k = &kinds[outs[o]];
            let w = k.len();
            match k[j % w] {
                Kind::F32 => {
                    let (x, y) = (f32::from_bits(a) as f64, f32::from_bits(b) as f64);
                    if x == y || x.is_nan() && y.is_nan() {
                        0.0
                    } else if !(x - y).is_finite() {
                        1e30
                    } else {
                        (x - y).abs() / size[o][j % w].max(1e-300)
                    }
                }
                Kind::Half => {
                    let h = |x: u32| half(x & 0xffff).parse::<f32>().unwrap_or(f32::NAN);
                    [0, 16]
                        .iter()
                        .map(|s| {
                            let (x, y) = (h(a >> s), h(b >> s));
                            if x == y || x.is_nan() && y.is_nan() {
                                0.0
                            } else if !(x - y).is_finite() {
                                1e30
                            } else {
                                (x - y).abs() as f64 / (x.abs().max(y.abs()) as f64).max(1e-2) / 10.0
                            }
                        })
                        .fold(0.0, f64::max)
                }
                // The unused fourth number of a float3, and bytes: only a buffer of wholly unknown type counts word by
                // word.
                Kind::Other if w > 1 => 0.0,
                _ => 1.0,
            }
        };
        let mut digits = false;
        let mut odd: Vec<(usize, usize, f64)> = vec![];
        for (o, (t, g)) in truth.iter().zip(&got).enumerate() {
            for (j, (a, b)) in t.iter().zip(g).enumerate() {
                if a != b {
                    digits = true;
                    let d = differ(o, j, *a, *b);
                    if d > 1e-3 {
                        odd.push((o, j, d));
                    }
                }
            }
        }
        let mut wild: Vec<f64> = vec![0.0; odd.len()];
        let mut unsteady = 0;
        if !odd.is_empty() {
            let again = second()?;
            unsteady = odd.iter().filter(|(o, j, _)| again[*o][*j] != got[*o][*j]).count();
            for trial in 0..=TRIALS {
                for (i, (v, k)) in was.iter().zip(&kinds).enumerate() {
                    if trial == 0 {
                        put(i, v)?;
                        continue;
                    }
                    let moved: Vec<u32> = v
                        .iter()
                        .enumerate()
                        .map(|(j, x)| {
                            if k[j % k.len()] == Kind::F32 && f32::from_bits(*x).is_finite() && x << 1 > 0x0200_0000 {
                                if mix((n as u64) << 40
                                    ^ (held[i].index as u64) << 34
                                    ^ (trial as u64) << 56
                                    ^ j as u64)
                                    & 1
                                    == 0
                                {
                                    x + 1
                                } else {
                                    x - 1
                                }
                            } else {
                                *x
                            }
                        })
                        .collect();
                    put(i, &moved)?;
                }
                run()?;
                self.fetch(c, s, held)?;
                let now: Vec<Vec<u32>> = outs.iter().map(|i| pull(&held[*i])).collect::<Res<_>>()?;
                for (w, (o, j, _)) in wild.iter_mut().zip(&odd) {
                    *w = w.max(differ(*o, *j, truth[*o][*j], now[*o][*j]));
                }
            }
        }
        for (i, v) in was.iter().enumerate() {
            if !held[i].writes {
                put(i, v)?;
            }
        }
        for (o, i) in outs.iter().enumerate() {
            put(*i, &truth[o])?;
        }
        if !digits {
            self.same.0 += 1;
        } else if odd.is_empty() {
            self.same.1 += 1;
        }
        for i in &outs {
            let (h, (name, t, _)) = (&held[*i], &types[*i]);
            self.looked(l, name, h.len / t.as_ref().map_or(4, |t| t.size.max(1)));
        }
        let mut found: Vec<(f64, String)> = vec![];
        for (o, i) in outs.iter().enumerate() {
            let (h, k) = (&held[*i], &kinds[*i]);
            let w = k.len();
            let id = Self::of(l, &types[*i].0);
            if self.skip.contains(&id) {
                continue;
            }
            // An element whose value the first build changes itself, by a last digit of its inputs or from run to run,
            // says nothing about the other.
            let (mut bad, mut edge): (BTreeMap<usize, (f64, usize)>, BTreeSet<usize>) = Default::default();
            for ((_, j, d), w0) in odd.iter().zip(&wild).filter(|x| x.0.0 == o) {
                if *d > 10.0 * w0 {
                    let r = bad.entry(j / w).or_insert((0.0, *j));
                    if *d > r.0 {
                        *r = (*d, *j);
                    }
                } else {
                    edge.insert(j / w);
                }
            }
            if !edge.is_empty() {
                self.soft.entry(format!("{id} on an edge")).or_insert((n, format!("{} elements differ between the builds, and the first build changes them as much by itself when its inputs move by a last digit, or from run to run", edge.len())));
            }
            if bad.is_empty() {
                continue;
            }
            // A list written in whatever order the threads came: most of it changes from run to run, and a few numbers
            // happen not to in five runs.
            if edge.len() > 2 * bad.len() {
                self.soft.entry(format!("{id} in no fixed order")).or_insert((n, format!("{} elements differ between the builds that the first build left alone in five runs, but it changes {} others by itself: most likely a list in the order the threads came", bad.len(), edge.len())));
                continue;
            }
            *self.hard.entry(id.clone()).or_default() += 1;
            let whole = truth[o].len() / w;
            self.when
                .entry(id.clone())
                .or_insert((n, format!("{} of {whole} elements differ by more than rounding", bad.len())));
            let mut v: Vec<_> = bad.iter().collect();
            v.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
            let mut text = format!(
                "BUILDS DIFFER {id} in {}: {} of {whole} elements by more than rounding{}",
                self.head(l, n, nth),
                bad.len(),
                if unsteady > 0 {
                    format!(
                        "; the other build does not even repeat itself ({unsteady} of {} words) (`own` says whether it reads its own memory before it writes there)",
                        odd.len()
                    )
                } else {
                    String::new()
                }
            );
            for (e, (d, j)) in v.iter().take(3) {
                let field = types[*i]
                    .1
                    .as_ref()
                    .and_then(|t| t.fields.iter().find(|f| f.at / 4 == j % w))
                    .map_or("", |f| f.name.as_str());
                let _ = write!(
                    text,
                    "\n    m{}+{}:{}@{n}  {} {field}: {} by the first build, {} by the other{}",
                    h.serial,
                    h.offset + **e * w * 4,
                    w * 4,
                    Self::place(h, **e, w * 4),
                    number(truth[o][*j], k[j % w]),
                    number(got[o][*j], k[j % w]),
                    if *d < 1e29 && k[j % w] == Kind::F32 {
                        format!(" ({d:.1e} of its usual size)")
                    } else {
                        String::new()
                    }
                );
            }
            found.push((bad.len() as f64, text));
        }
        // One word per kernel is enough; what follows is counted.
        if !found.is_empty() {
            let known = self.plain.contains(&format!("said {}", l.kernel.name));
            self.plain.insert(format!("said {}", l.kernel.name));
            if !known {
                found.sort_by(|a, b| b.0.total_cmp(&a.0));
                self.said += 1;
                if self.said <= 12 {
                    self.say(&found[0].1);
                }
            }
        }
        Ok(())
    }
    /// What a kernel leaves in its small outputs, launch by launch: the few numbers that steer a solve.
    fn trail(&mut self, c: &Card, s: Handle, l: &Launch, held: &[Held], n: usize, nth: usize) -> Res<()> {
        let mut o = format!("{n} {} {nth}", l.kernel.name);
        if !held.iter().any(|h| h.writes && h.picture.is_none() && h.len <= 256) {
            o += " (its outputs are larger than 256 bytes: not shown)";
        }
        for h in held.iter().filter(|h| h.writes && h.picture.is_none() && h.len <= 256) {
            let (name, t, _) = self.typed(l, h);
            let k = t.as_ref().and_then(|t| t.fields.first()).map_or(Kind::F32, |f| f.kind);
            let _ = write!(o, " {}", name.split('`').nth(1).unwrap_or("?"));
            if h.offset > 0 {
                let _ = write!(o, "+{}", h.offset);
            }
            for x in Self::pull(c, s, h.at, h.len.min(64) / 4 * 4)? {
                let _ = write!(o, " {}", number(x, k));
                let f = f32::from_bits(x);
                if matches!(k, Kind::U32 | Kind::I32)
                    && x >> 24 != 0
                    && x != u32::MAX
                    && (!f.is_finite() || f.abs() > 1e-6 && f.abs() < 1e12)
                {
                    let _ = write!(o, "(as float {f:e})");
                }
            }
        }
        self.say(&o);
        Ok(())
    }
    /// Kernels that run a varying number of times in each round of an outer loop, and pile up at one highest number: a
    /// solve that ends at its limit and not because it is done. Nobody else tells: a solver may well not.
    fn loops(&self) -> String {
        let mut names = vec![(0, ""); self.ids.len()];
        for ((m, k), i) in &self.ids {
            names[*i as usize] = (*m, k.as_str());
        }
        let mut n = vec![0usize; names.len()];
        for i in &self.order {
            n[*i as usize] += 1;
        }
        let mut o = String::new();
        let asked = env("_PER");
        let modules: BTreeSet<usize> = names.iter().map(|x| x.0).collect();
        // Each program is a solver or a part of one. The beat of its loops is not known, so every kernel that may be
        // one is tried: the one that shows most counts.
        for m in modules {
            let mine: Vec<usize> = (0..names.len()).filter(|i| names[*i].0 == m).collect();
            let mut tried = BTreeSet::new();
            let mut best: Option<(f64, usize, usize, Vec<(u32, usize, usize, usize, u32, &str)>)> = None;
            for beat in mine.iter().copied().filter(|i| n[*i] >= 5 && asked.as_ref().is_none_or(|a| a == names[*i].1)) {
                if !tried.insert(n[beat]) || tried.len() > 12 {
                    continue;
                }
                let mut rows: Vec<Vec<u32>> = vec![];
                for i in &self.order {
                    if *i as usize == beat {
                        rows.push(vec![0; names.len()]);
                    }
                    if let Some(r) = rows.last_mut() {
                        r[*i as usize] += 1;
                    }
                }
                rows.pop();
                let mut found = vec![];
                for k in &mine {
                    let v: Vec<u32> = rows.iter().map(|r| r[*k]).collect();
                    let top = *v.iter().max().unwrap();
                    if top < 8 || v.iter().min() == Some(&top) {
                        continue;
                    }
                    let at = v.iter().filter(|x| **x == top).count();
                    if at < 2 {
                        continue;
                    }
                    let mut w = v.clone();
                    w.sort_unstable();
                    found.push((
                        top,
                        at,
                        v.iter().position(|x| *x == top).unwrap() + 1,
                        v.iter().rposition(|x| *x == top).unwrap() + 1,
                        w[w.len() / 2],
                        names[*k].1,
                    ));
                }
                let score = found.iter().map(|x| x.1 as f64 / rows.len() as f64).fold(0.0, f64::max);
                if !found.is_empty() && best.as_ref().is_none_or(|b| score > b.0) {
                    best = Some((score, beat, rows.len(), found));
                }
            }
            let Some((_, beat, rounds, mut found)) = best else { continue };
            found.sort_by_key(|f| std::cmp::Reverse(f.0));
            let mut lines: Vec<((u32, usize, usize, usize, u32), Vec<&str>)> = vec![];
            for (a, b, c, d, e, k) in found {
                match lines.iter_mut().find(|l| l.0 == (a, b, c, d, e)) {
                    Some(l) => l.1.push(k),
                    None => lines.push(((a, b, c, d, e), vec![k])),
                }
            }
            let _ = write!(
                o,
                "\nLOOPS between two launches of `{}` ({rounds} rounds; --per NAME for another):",
                names[beat].1
            );
            for ((top, at, first, last, mid), k) in lines.iter().take(5) {
                let _ = write!(
                    o,
                    "\n  at most {top} times, so in {at} rounds, first in number {first}, last in {last}; half the rounds need {mid} or fewer: {}",
                    k.iter().take(6).copied().collect::<Vec<_>>().join(" ")
                );
            }
        }
        if o.is_empty() {
            "\nLOOPS none that ends twice or more at one highest count. Loops that always run the same number of times are not shown: nobody may be measuring what they leave.".into()
        } else {
            o + "\n  A highest count reached again and again may be the limit of a solve that was not done. Look it up in the solver's source, and whether it tells. Loops that always run the same number are not shown."
        }
    }
    fn finish(&self) {
        let mut o = String::new();
        for (k, t) in &self.must {
            if !self.met.contains(&format!("{k}:{t}")) {
                self.say(&format!("WRONG PROGRAM `{k}` was never launched, so nothing shows that a program with `{t}` ran (--must). Results from a cache?"));
            }
        }
        if self.made == 0 {
            self.say("NOTHING RAN: no kernel was launched. The result came from a cache, or the program does not use the card.");
            return;
        }
        if self.mode == "nudge" {
            for x in &self.plain {
                let _ = writeln!(o, "MARK {x}");
            }
            let _ = writeln!(o, "NUDGED {}", self.nudges);
            self.say(o.trim_end());
            return;
        }
        if self.mode == "launches" {
            let _ = writeln!(o, "{} launches of {} kernels in all{}", self.made, self.count.len(), self.loops());
            for (k, (n, a, b)) in &self.count {
                let _ = writeln!(o, "{k}: {n} launches, first {a}, last {b}");
            }
            self.say(o.trim_end());
            return;
        }
        if self.mode == "trail" {
            self.say(&if self.checked == 0 {
                format!("NOTHING CHECKED: none of the {} launches was of --kernels and in the window", self.made)
            } else {
                format!(
                    "DONE {} of {} launches written down, none judged. Only outputs of 256 bytes or less.{}{}",
                    self.checked,
                    self.made,
                    self.only
                        .iter()
                        .filter(|k| !self.count.contains_key(*k))
                        .map(|k| format!(" `{k}` was never launched."))
                        .collect::<String>(),
                    self.loops()
                )
            });
            return;
        }
        let mut hard = self.hard.clone();
        if self.mode == "wide" {
            let mut v: Vec<_> = self
                .wides
                .iter()
                .map(|((id, _), r)| (r.1 / r.0.max(1e-300), id, r))
                .filter(|x| !x.2.3.is_empty())
                .collect();
            v.sort_by(|a, b| b.0.total_cmp(&a.0));
            let small = v.iter().filter(|x| x.0 <= 1e-2).count();
            for (d, id, r) in v.iter().filter(|x| x.0 > 1e-2) {
                let e = hard.entry(id.to_string()).or_insert(0);
                *e += r.2;
                if hard.len() <= 8 {
                    let _ = writeln!(
                        o,
                        "IMPRECISE {id} {}\n    off by {:.1} % of the largest usual size this number has in the run ({:.1e})",
                        r.3,
                        100.0 * d,
                        r.0
                    );
                }
            }
            if small > 0 {
                let _ = writeln!(
                    o,
                    "{small} more lose digits only where they are far smaller than usual: most likely harmless"
                );
            }
            if !self.strayed.is_empty() {
                let _ = writeln!(
                    o,
                    "CARE in double these reached past an end, since the room was counted in float before; their findings mean little: {}",
                    self.strayed.keys().cloned().collect::<Vec<_>>().join(" ")
                );
            }
        }
        // No finding must never mean: did not run.
        let (outputs, elements) = (self.cover.len(), self.cover.values().map(|x| x.1).sum::<u64>());
        for k in &self.only {
            if !self.count.contains_key(k) {
                let _ = writeln!(
                    o,
                    "CARE no kernel `{k}` was ever launched (--kernels); `stoked probe launches` names them"
                );
            }
        }
        if let Some((k, a, _)) = &self.window
            && self.count.get(k).map_or(0, |x| x.0) < *a
        {
            let _ =
                writeln!(o, "CARE the window never began: `{k}` ran {} times", self.count.get(k).map_or(0, |x| x.0));
        }
        if self.checked == 0 || elements == 0 {
            let _ = writeln!(
                o,
                "NOTHING CHECKED: {} of {} launches came by and 0 elements were looked at. This is no result.",
                self.checked, self.made
            );
        } else {
            let _ = writeln!(
                o,
                "LOOKED AT {elements} elements in {outputs} outputs of {} kernels{}",
                self.cover.keys().map(|k| k.split('/').next().unwrap()).collect::<BTreeSet<_>>().len(),
                if self.mode == "outside" { " (inputs count too)" } else { "" }
            );
        }
        if !self.blind.is_empty() {
            let v: Vec<String> = self
                .blind
                .iter()
                .filter(|(k, _)| !self.cover.contains_key(k.split(':').next().unwrap()))
                .map(|(k, n)| format!("{k} ({n} launches)"))
                .collect();
            if !v.is_empty() {
                let _ = writeln!(
                    o,
                    "PASSED OVER, never looked at: {}{}",
                    v.iter().take(8).cloned().collect::<Vec<_>>().join("; "),
                    if v.len() > 8 { format!("; and {} more", v.len() - 8) } else { String::new() }
                );
            }
        }
        let _ = writeln!(
            o,
            "DONE {} of {} launches looked at; {} finding{}{}",
            self.checked,
            self.made,
            hard.len(),
            if hard.len() == 1 { "" } else { "s" },
            if !hard.is_empty() {
                ""
            } else {
                match self.mode.as_str() {
                    "repeat" => {
                        ": each launch gave the same bits three times, one after the other. This does NOT clear a thread that reads its own memory before it writes there (`own`), a race that this card settles the same way each time (`races`), nor a difference between two runs (compare those)"
                    }
                    "builds" => ": no difference beyond rounding in what was looked at",
                    "outside" => ": no access past an end in what was looked at",
                    "own" => ": no output depends on what lay in the threads' own memory, in what was looked at",
                    "races" => ": no two threads at one word in what was looked at",
                    _ => ": nothing out of the ordinary by the rules of this instrument, in what was looked at",
                }
            }
        );
        let mut v: Vec<_> = hard.iter().map(|(k, n)| (self.when.get(k).map_or(0, |w| w.0), k, n)).collect();
        v.sort();
        for (at, k, n) in v.iter().take(30) {
            let _ = match self.when.get(*k) {
                Some(w) => writeln!(o, "  from launch {at} {k}: {}; in {n} launches", w.1),
                None => writeln!(o, "  {k}: {n} times"),
            };
        }
        if v.len() > 30 {
            let _ = writeln!(o, "  and {} more, later", v.len() - 30);
        }
        if self.mode == "builds" {
            let _ = writeln!(
                o,
                "BUILDS compiler {} as the run uses it, against {} --with {}: {} launches equal to the last bit, {} differ in last digits only",
                compile::version().unwrap_or_default(),
                self.same.2,
                env("_WITH").unwrap_or_default(),
                self.same.0,
                self.same.1
            );
            if !hard.is_empty() {
                let _ = writeln!(
                    o,
                    "  Which build is wrong is not shown here: compare the values with the processor or with a third build, or read the compiled text (STOKED_KEEP_SHADERS)"
                );
            }
        }
        if self.thinned > 0 {
            let _ = writeln!(
                o,
                "THINNED {} launches were not looked at: only the first {} of each kernel, then number 8, 16, 32 and so on (--thin)",
                self.thinned,
                self.thin.unwrap_or(0)
            );
        }
        if self.mode == "first" && self.soft.is_empty() {
            let _ = writeln!(o, "MAYBE none: no infinite value, no sudden growth, no crowded element");
        }
        if !self.soft.is_empty() {
            let _ = writeln!(o, "MAYBE, look yourself (may be right):");
            let mut v: Vec<_> = self.soft.iter().collect();
            v.sort_by_key(|x| x.1.0);
            for (k, (n, t)) in v.iter().take(20) {
                let _ = writeln!(o, "  launch {n} {k}: {t}");
            }
            if v.len() > 20 {
                let _ = writeln!(o, "  and {} more", v.len() - 20);
            }
        }
        let _ = write!(
            o,
            "NOT CHECKED {}ray kernels, byte values, values a launch wrote but did not change{}",
            if matches!(self.mode.as_str(), "outside" | "races") { "textures, " } else { "" },
            if self.mode == "outside" {
                ", threadgroup memory, constants, pointers taken from an element (&x[i])"
            } else if self.mode == "races" {
                ", atomic buffers, threads that a barrier keeps apart (they would be named here though they are right)"
            } else {
                ", whole-number sums that are not atomic"
            }
        );
        self.say(&o);
    }
}
