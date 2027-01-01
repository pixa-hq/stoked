//! `stoked probe unset`: which kernels may read their own memory (arrays and vectors inside a kernel) before they write
//! it, by the compiled text alone. Looks at every program as it is compiled, ray programs too; the run itself goes on
//! as it is. Sees memory only: a wrong value that stays in registers is not found.
use crate::compile;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt::Write,
    sync::{LazyLock, Mutex},
};

fn env(k: &str) -> Option<String> {
    std::env::var(format!("STOKED_PROBE{k}")).ok().filter(|x| !x.is_empty())
}
pub static ON: LazyLock<bool> = LazyLock::new(|| env("").is_some_and(|m| m == "unset"));

type Bits = Vec<u64>;
#[derive(Clone, PartialEq)]
enum Does {
    Load(Option<BTreeSet<i64>>, usize),
    Store(Option<BTreeSet<i64>>, usize),
    Other,
}
struct Step {
    does: Does,
    next: Vec<usize>,
}
/// What one kernel may read too early: how many loads lack bytes, by the bytes they lack; and how many loads go to a
/// place reckoned while it runs.
#[derive(Default, Clone)]
pub struct Seen {
    pub early: BTreeMap<(i64, i64), usize>,
    pub fourth: usize,
    pub unknown: usize,
    pub size: usize,
}

fn words(l: &str) -> Vec<&str> {
    l.split(|c: char| c.is_whitespace() || matches!(c, ',' | ';')).filter(|w| !w.is_empty()).collect()
}
/// The bodies of the program's kernels and functions, by name.
fn bodies(ptx: &str) -> Vec<(String, Vec<&str>)> {
    let (mut out, mut name, mut depth, mut lines) = (vec![], None::<String>, 0usize, vec![]);
    for l in ptx.lines() {
        let l = l.split("//").next().unwrap().trim();
        if depth == 0 && (l.contains(".entry ") || l.contains(".func ")) {
            name = l
                .split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '$' | '.')))
                .filter(|w| !w.is_empty() && !w.starts_with('.'))
                .find(|w| {
                    *w != "param" && !w.starts_with("func_retval") && !w.starts_with("b32") && !w.starts_with("b64")
                })
                .map(String::from);
        }
        if l == "{" {
            depth += 1;
            if depth == 1 {
                lines.clear();
            }
            continue;
        }
        if l.starts_with('}') {
            depth = depth.saturating_sub(1);
            if depth == 0
                && let Some(n) = name.take()
            {
                out.push((n, std::mem::take(&mut lines)));
            }
            continue;
        }
        if depth > 0 && !l.is_empty() {
            lines.push(l);
        }
    }
    out
}
fn width(op: &str) -> usize {
    let one = op
        .rsplit('.')
        .next()
        .and_then(|t| t.trim_start_matches(|c: char| c.is_ascii_alphabetic()).parse::<usize>().ok())
        .unwrap_or(32)
        / 8;
    one * if op.contains(".v4") {
        4
    } else if op.contains(".v2") {
        2
    } else {
        1
    }
}
fn look(lines: &[&str]) -> Seen {
    let mut size = 0;
    let mut at: HashMap<&str, usize> = HashMap::new();
    let mut text: Vec<&str> = vec![];
    for l in lines {
        if l.starts_with(".local") && l.contains("__local_depot") {
            size = l.rsplit_once('[').and_then(|x| x.1.split(']').next()).and_then(|x| x.parse().ok()).unwrap_or(0);
        }
        let mut l = *l;
        if l.starts_with('$')
            && let Some((name, rest)) = l.split_once(':')
        {
            at.insert(name, text.len());
            l = rest.trim();
        }
        if !l.is_empty() && !l.starts_with('.') {
            text.push(l);
        }
    }
    let mut seen = Seen { size, ..Default::default() };
    if size == 0 {
        return seen;
    }
    // Which registers hold a place in this memory, and which places. A register that a loop moves on runs past the end
    // here: its place counts as reckoned while it runs.
    let strip = |l: &str| -> String {
        if l.starts_with('@') {
            l.split_once(char::is_whitespace).map_or(String::new(), |x| x.1.trim().into())
        } else {
            l.into()
        }
    };
    let plain: Vec<String> = text.iter().map(|l| strip(l)).collect();
    let mut places: HashMap<&str, Option<BTreeSet<i64>>> = HashMap::new();
    for _ in 0..400 {
        let mut more = false;
        for l in &plain {
            let q = words(l);
            if q.len() < 3 {
                continue;
            }
            let op = q[0];
            let have = |r: &str| places.get(r).cloned();
            let new = if op.starts_with("mov") && q[2].starts_with("__local_depot") {
                Some(Some(BTreeSet::from([0])))
            } else if op.starts_with("mov") || op.starts_with("cvta") {
                have(q[2])
            } else if op.starts_with("add") && q.len() > 3 {
                match (have(q[2]), have(q[3])) {
                    (Some(p), None) => Some(match q[3].parse::<i64>() {
                        Ok(n) => p.map(|p| p.iter().map(|x| x + n).collect()),
                        Err(_) => None,
                    }),
                    (None, Some(_)) => Some(None),
                    (Some(_), Some(_)) => Some(None),
                    _ => None,
                }
            } else if op.starts_with("selp") && q.len() > 3 {
                match (have(q[2]), have(q[3])) {
                    (None, None) => None,
                    (Some(Some(a)), Some(Some(b))) => Some(Some(a.union(&b).copied().collect())),
                    _ => Some(None),
                }
            } else {
                None
            };
            let Some(new) = new else { continue };
            let old = places.get(q[1]).cloned();
            let both = match (&old, new) {
                (None, n) => n,
                (Some(Some(a)), Some(b)) => Some(a.union(&b).copied().collect::<BTreeSet<_>>()),
                _ => None,
            }
            .filter(|s: &BTreeSet<i64>| s.len() <= 256 && s.iter().all(|x| (0..=size as i64).contains(x)));
            if old.as_ref() != Some(&both) {
                more = true;
                places.insert(q[1], both);
            }
        }
        if !more {
            break;
        }
    }
    let steps: Vec<Step> = plain
        .iter()
        .enumerate()
        .map(|(n, l)| {
            let op = l.split_whitespace().next().unwrap_or("");
            let does = if (op.starts_with("ld.") || op.starts_with("st."))
                && let Some(place) = l.split_once('[').and_then(|x| x.1.split_once(']')).map(|x| x.0)
            {
                let (r, off) = match place.find(['+', '-']) {
                    Some(i) => (&place[..i], place[i..].trim_start_matches('+').parse::<i64>().unwrap_or(0)),
                    None => (place, 0),
                };
                let known = places.get(r).cloned().or(if op.contains(".local") { Some(None) } else { None });
                match known {
                    None => Does::Other,
                    Some(p) => {
                        let p = p.map(|p| p.iter().map(|x| x + off).collect());
                        if op.starts_with("ld") { Does::Load(p, width(op)) } else { Does::Store(p, width(op)) }
                    }
                }
            } else {
                Does::Other
            };
            let guarded = text[n].starts_with('@');
            let mut next: Vec<usize> = if op.starts_with("bra") || op.starts_with("brx") {
                words(l).iter().filter_map(|w| at.get(w).copied()).collect()
            } else {
                vec![]
            };
            if guarded
                || !(op.starts_with("bra") || op.starts_with("brx") || op.starts_with("ret") || op.starts_with("exit"))
            {
                next.push(n + 1);
            }
            next.retain(|x| *x < plain.len());
            Step { does, next }
        })
        .collect();
    // A call that is handed a place in this memory may fill it; that is not followed. Before each step: the bytes that
    // every path has written.
    let mut before: Vec<Option<Bits>> = vec![None; steps.len()];
    if steps.is_empty() {
        return seen;
    }
    before[0] = Some(vec![0; size.div_ceil(64)]);
    let mut todo = vec![0];
    while let Some(n) = todo.pop() {
        let mut b = before[n].clone().unwrap();
        match &steps[n].does {
            Does::Store(Some(p), w) if p.len() == 1 && !text[n].starts_with('@') => {
                for i in p.first().map(|p| *p..*p + *w as i64).unwrap() {
                    if (0..size as i64).contains(&i) {
                        b[i as usize / 64] |= 1 << (i % 64);
                    }
                }
            }
            Does::Store(None, _) => b.fill(u64::MAX),
            _ => {}
        }
        for &x in &steps[n].next {
            let new = match &before[x] {
                None => b.clone(),
                Some(o) => o.iter().zip(&b).map(|(a, b)| a & b).collect(),
            };
            if before[x].as_ref() != Some(&new) {
                before[x] = Some(new);
                todo.push(x);
            }
        }
    }
    for (n, s) in steps.iter().enumerate() {
        let (Does::Load(p, w), Some(b)) = (&s.does, &before[n]) else { continue };
        let Some(p) = p else {
            seen.unknown += 1;
            continue;
        };
        for p in p {
            let miss: Vec<i64> = (*p..*p + *w as i64)
                .filter(|i| !(0..size as i64).contains(i) || b[*i as usize / 64] >> (i % 64) & 1 == 0)
                .collect();
            let Some(a) = miss.first() else { continue };
            // Vectors of three lie on 16 bytes. Copied whole, their last four were never anybody's.
            let end = miss[miss.len() - 1] + 1;
            if *w == 16 && *a == p + 12 && p % 16 == 0 || *w == 4 && plain[n].contains(".v4.u8") && p % 16 == 12 {
                seen.fourth += 1;
            } else {
                *seen.early.entry((*a, end)).or_default() += 1;
            }
        }
    }
    seen
}
pub fn read(ptx: &str) -> Vec<(String, Seen)> {
    bodies(ptx).into_iter().map(|(n, l)| (n, look(&l))).collect()
}

#[derive(Default)]
struct All {
    programs: BTreeSet<String>,
    kernels: usize,
    with: usize,
    early: usize,
    new: usize,
    only: usize,
    unknown: usize,
    fourth: usize,
    failed: usize,
    rays: usize,
}
static ALL: LazyLock<Mutex<All>> = LazyLock::new(|| {
    if let Some(f) = env("_OUT") {
        let _ = std::fs::write(f, "");
    }
    unsafe extern "C" {
        fn atexit(f: extern "C" fn()) -> i32;
    }
    unsafe { atexit(end) };
    Mutex::new(All::default())
});
fn say(text: &str) {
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
fn places(s: &Seen) -> String {
    let v: Vec<_> = s.early.iter().collect();
    let mut o = v
        .iter()
        .take(6)
        .map(|((a, b), n)| format!("{a}..{}{}", b - 1, if **n > 1 { format!(" ({n} loads)") } else { String::new() }))
        .collect::<Vec<_>>()
        .join(", ");
    if v.len() > 6 {
        let _ = write!(o, " and {} more places", v.len() - 6);
    }
    o
}
/// A program is about to be compiled.
pub fn look_at(card: &crate::cuda::Card, source: &str, rays: bool) {
    let key = blake3::hash(format!("{rays}{source}").as_bytes()).to_hex()[..12].to_string();
    let mut all = ALL.lock().unwrap();
    if !all.programs.insert(key.clone()) {
        return;
    }
    let with = env("_WITH");
    let what = if rays { "ray program" } else { "program" };
    let one = match compile::ptx(card, source, rays, "") {
        Ok(p) => read(&p.0),
        Err(e) => {
            all.failed += 1;
            say(&format!("CARE {what} {key} was not looked at: {}", e.lines().next().unwrap_or("")));
            return;
        }
    };
    let two = with
        .as_ref()
        .map(|w| compile::ptx(card, source, rays, w).map(|p| (read(&p.0).into_iter().collect::<HashMap<_, _>>(), p.1)));
    if let Some(Err(e)) = &two {
        all.failed += 1;
        say(&format!("CARE {what} {key} was not looked at in the other build: {}", e.lines().next().unwrap_or("")));
    }
    let two = two.and_then(Result::ok);
    all.rays += (rays && !one.is_empty()) as usize;
    for (k, s) in &one {
        all.kernels += 1;
        all.with += (s.size > 0) as usize;
        all.unknown += s.unknown;
        all.fourth += s.fourth;
        let name = k.trim_start_matches("mk_run_");
        if !s.early.is_empty() {
            all.early += 1;
        }
        match &two {
            None if !s.early.is_empty() => say(&format!(
                "MAY READ UNWRITTEN {name}, {what} {key}: bytes {} of {} of its own memory",
                places(s),
                s.size
            )),
            None => {}
            Some((t, v)) => {
                let e = Seen::default();
                let t = t.get(k).unwrap_or(&e);
                match (s.early.is_empty(), t.early.is_empty()) {
                    (true, false) => {
                        all.new += 1;
                        say(&format!(
                            "ONLY IN THE OTHER BUILD ({v}) {name}, {what} {key}: reads bytes {} of {} of its own memory that some path has not written",
                            places(t),
                            t.size
                        ));
                    }
                    (false, true) => {
                        all.only += 1;
                        say(&format!(
                            "ONLY IN THE BUILD OF THIS RUN {name}, {what} {key}: reads bytes {} of {} of its own memory that some path has not written",
                            places(s),
                            s.size
                        ));
                    }
                    (false, false) => say(&format!("IN BOTH {name}, {what} {key}: bytes {} of {}", places(s), s.size)),
                    _ => {}
                }
            }
        }
    }
}
extern "C" fn end() {
    let a = ALL.lock().unwrap();
    let builds = env("_WITH").is_some();
    if a.kernels == 0 {
        say("NOTHING CHECKED: no program was compiled or none could be read. This is no result.");
        return;
    }
    say(&format!(
        "LOOKED AT {} programs, {} of them for rays, {} kernels, {} with memory of their own; compiler {}{}",
        a.programs.len(),
        a.rays,
        a.kernels,
        a.with,
        compile::version().unwrap_or_default(),
        if a.failed > 0 { format!("; {} programs NOT looked at, see CARE", a.failed) } else { String::new() }
    ));
    let found = if builds { a.new + a.only } else { a.early };
    say(&format!(
        "DONE {found} finding{}{}",
        if found == 1 { "" } else { "s" },
        if builds {
            format!(" that only one build has; {} kernels in this run's build may read early", a.early)
        } else {
            String::new()
        }
    ));
    if a.early + a.new > 0 {
        say(
            "  A finding is a MAYBE. An array filled up to a counter and read up to the same counter is named too, and is right: look for the counter in the source. One that only one build has is most likely a fault of a compiler: ask `own`, then `builds`.",
        );
    }
    say(&format!(
        "NOT CHECKED values that stay in registers (a compiler can lose those too); {} loads whose place is reckoned while the kernel runs, x[i] or by a loop (after such a write everything counts as written); past ends; whether a path is ever taken; programs this run did not compile. {} loads of the unused fourth number of a float3 are counted here only.",
        a.unknown, a.fourth
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    const TEXT: &str = ".visible .entry mk_run_a(\n\t.param .u64 mk_run_a_param_0\n)\n{\n\t.local .align 16 .b8 \t__local_depot0[32];\n\tmov.u64 \t%SPL, __local_depot0;\n\tadd.u64 \t%rd1, %SPL, 16;\nBEFORE\t@%p1 bra \t$L_2;\n\tselp.b64 \t%rd3, %SPL, %rd1, %p2;\n$L_1:\n\tld.local.v2.u32 \t{%r1, %r2}, [%rd3+4];\n\t@%p3 bra \t$L_1;\n$L_2:\nAFTER\tret;\n}\n";
    fn of(before: &str, after: &str) -> Seen {
        let (k, s) = read(&TEXT.replace("BEFORE", before).replace("AFTER", after)).pop().unwrap();
        assert_eq!(k, "mk_run_a");
        s
    }
    #[test]
    fn a_write_behind_the_loop_that_reads_is_found() {
        let (a, b) = (
            "\tst.local.v4.u32 \t[%SPL], {%r3, %r4, %r5, %r6};\n",
            "\tst.local.v4.u32 \t[%rd1], {%r3, %r4, %r5, %r6};\n",
        );
        assert!(of(&format!("{a}{b}"), "").early.is_empty());
        assert_eq!(of(a, b).early, BTreeMap::from([((20, 28), 1)]));
        assert_eq!(of(&format!("{a}\t@%p1 st.local.v4.u32 \t[%rd1], {{%r3, %r4, %r5, %r6}};\n"), "").early.len(), 1);
    }
    #[test]
    fn a_place_that_a_loop_moves_is_not_guessed() {
        let s = of(
            "\tst.local.v4.u32 \t[%SPL], {%r3, %r4, %r5, %r6};\n\tst.local.v4.u32 \t[%rd1], {%r3, %r4, %r5, %r6};\n\tmov.u64 \t%rd9, %SPL;\n$L_7:\n\tld.local.u32 \t%r8, [%rd9+4];\n\tadd.u64 \t%rd9, %rd9, 16;\n\t@%p5 bra \t$L_7;\n",
            "",
        );
        assert!(s.early.is_empty() && s.unknown == 1, "{:?} {}", s.early, s.unknown);
    }
}
