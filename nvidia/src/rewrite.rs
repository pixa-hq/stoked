//! Turns a Metal program into CUDA C++. The types and functions come from `metal.h`; what is changed here is only what
//! a header cannot supply: kernel signatures, samplers, constants outside functions, plain decimal numbers (single
//! precision in Metal) and address spaces of local variables. Every line keeps its number, so that compiler messages
//! point into the program itself.
use std::{
    collections::{BTreeSet, HashMap},
    fmt::Write,
};

/// What a kernel is handed, in the order of its argument block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arg {
    Buffer(usize),
    Texture(usize),
    /// A list of textures that starts at this index.
    Textures(usize),
    Shared(usize),
    Scene(usize),
}
#[derive(Clone, Debug)]
pub struct Kernel {
    pub name: String,
    pub args: Vec<Arg>,
    /// Follows rays, so it runs under OptiX.
    pub traces: bool,
    /// Buffers it may write: all that are not marked `constant` or `device const`.
    pub writes: Vec<usize>,
    /// Its groups wait for each other (`grid_barrier` in its own body): all must be on the card at once.
    pub meets: bool,
}
pub struct Rewritten {
    pub text: String,
    pub kernels: Vec<Kernel>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Word,
    Number,
    Text,
    Sign,
}
#[derive(Clone, Copy)]
struct Token {
    kind: Kind,
    from: usize,
    to: usize,
}

/// Words, numbers and signs; spaces and comments are left out. `#` lines are read like all others.
fn tokens(s: &str) -> Vec<Token> {
    let b = s.as_bytes();
    let (mut i, mut out) = (0, vec![]);
    while i < b.len() {
        let c = b[i];
        let from = i;
        if c.is_ascii_whitespace() || c == b'\\' {
            i += 1;
            continue;
        }
        if b[i..].starts_with(b"//") {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b[i..].starts_with(b"/*") {
            i = s[i + 2..].find("*/").map_or(b.len(), |k| i + k + 4);
            continue;
        }
        let kind = if c == b'"' || c == b'\'' {
            i += 1;
            while i < b.len() && b[i] != c && b[i] != b'\n' {
                i += if b[i] == b'\\' { 2 } else { 1 };
            }
            i = (i + 1).min(b.len());
            Kind::Text
        } else if c.is_ascii_alphabetic() || c == b'_' {
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            Kind::Word
        } else if c.is_ascii_digit() || c == b'.' && b.get(i + 1).is_some_and(u8::is_ascii_digit) {
            let hex = b[i..].starts_with(b"0x") || b[i..].starts_with(b"0X");
            while i < b.len()
                && (b[i].is_ascii_alphanumeric()
                    || b[i] == b'.'
                    || (b[i] == b'+' || b[i] == b'-')
                        && matches!((b[i - 1], hex), (b'e' | b'E', false) | (b'p' | b'P', true)))
            {
                i += 1;
            }
            Kind::Number
        } else {
            i += s[i..].chars().next().map_or(1, char::len_utf8);
            Kind::Sign
        };
        out.push(Token { kind, from, to: i });
    }
    out
}
/// Whether a number is a decimal without a suffix.
fn plain(n: &str) -> bool {
    let hex = n.starts_with("0x") || n.starts_with("0X");
    let real = if hex { n.contains(['p', 'P']) } else { n.contains(['.', 'e', 'E']) };
    real && !n.ends_with(['f', 'F', 'h', 'H', 'l', 'L'])
}
/// Every macro on one line of its own. The line ends that stood in it follow it, so that later lines keep their numbers.
fn joined(s: &str) -> String {
    let (mut out, mut owed) = (String::with_capacity(s.len()), 0);
    for l in s.split_inclusive('\n') {
        if let Some(l) = l.strip_suffix("\\\n") {
            out += l.trim_end();
            out.push(' ');
            owed += 1;
        } else {
            out += l;
            out.extend(std::iter::repeat_n('\n', std::mem::take(&mut owed)));
        }
    }
    out
}
/// `name` and what stands behind it, for macros without arguments.
fn macros(s: &str) -> HashMap<&str, &str> {
    s.lines()
        .filter_map(|l| l.trim_start().strip_prefix('#')?.trim_start().strip_prefix("define "))
        .filter_map(|l| {
            let l = l.trim_start();
            let end = l.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).unwrap_or(l.len());
            (!l[end..].starts_with('(')).then(|| (&l[..end], l[end..].trim()))
        })
        .collect()
}
fn expand(s: &str, m: &HashMap<&str, &str>, depth: usize) -> String {
    let mut out = String::new();
    let mut last = 0;
    for t in tokens(s) {
        // Comments and line ends between two tokens become one space.
        if t.from > last && last > 0 {
            out.push(' ');
        }
        let w = &s[t.from..t.to];
        last = t.to;
        match m.get(w) {
            Some(x) if t.kind == Kind::Word && depth < 8 => out += &expand(x, m, depth + 1),
            _ => {
                out += w;
                if t.kind == Kind::Number && plain(w) {
                    out.push('f');
                }
            }
        }
    }
    out
}
/// For instruments: the program without macros and comments, all on one line.
pub fn flat(s: &str) -> String {
    let s = &joined(s);
    expand(&s.lines().filter(|l| !l.trim_start().starts_with('#')).collect::<Vec<_>>().join("\n"), &macros(s), 0)
}
/// In `said`, textures are counted from here.
pub const TEXTURES: usize = 1000;
/// For instruments: what each kernel says of its buffers: index and declaration.
pub fn said(source: &str) -> HashMap<String, Vec<(usize, String)>> {
    let flat = flat(source);
    let mut out = HashMap::new();
    let mut rest = flat.as_str();
    while let Some(i) = rest.find("kernel void ") {
        rest = &rest[i + 12..];
        let Some(open) = rest.find('(') else { break };
        let name = rest[..open].trim().to_string();
        let mut d = 0;
        let Some(close) = rest[open..]
            .char_indices()
            .find(|(_, c)| {
                match c {
                    '(' => d += 1,
                    ')' => d -= 1,
                    _ => {}
                }
                d == 0
            })
            .map(|x| open + x.0)
        else {
            break;
        };
        let list = parts(&rest[open + 1..close])
            .into_iter()
            .filter_map(|p| {
                let (what, say) = p.split_once("[[")?;
                let say = say.replace(' ', "");
                let (which, n) = say.split_once('(')?;
                let n: usize = n.split(')').next()?.parse().ok()?;
                Some((
                    match which {
                        "buffer" => n,
                        "texture" => TEXTURES + n,
                        _ => return None,
                    },
                    what.trim().to_string(),
                ))
            })
            .collect();
        out.insert(name, list);
        rest = &rest[close..];
    }
    out
}
/// For instruments: every `device T *` becomes a pointer that knows its ends (see.h).
pub fn seen(source: &str) -> String {
    let t = tokens(source);
    let word = |i: usize| t.get(i).map_or("", |t| &source[t.from..t.to]);
    let (mut out, mut last) = (String::new(), 0);
    for i in 0..t.len() {
        if word(i) != "device" {
            continue;
        }
        let mut k = i + 1;
        let mut fixed = false;
        let mut ty = "";
        while matches!(t.get(k), Some(x) if x.kind == Kind::Word) {
            if word(k) == "const" {
                fixed = true;
            } else {
                ty = word(k);
            }
            k += 1;
        }
        if word(k) != "*" || ty.is_empty() {
            continue;
        }
        out += &source[last..t[i].from];
        out += &format!("mk_see<{}{ty}> ", if fixed { "const " } else { "" });
        last = t[k].to;
        // `device T *a, *b;`: the type stands once, the star before each name.
        let mut j = k + 1;
        while !matches!(word(j), ";" | ")" | "=" | "[" | "") {
            if word(j) == "," && word(j + 1) == "*" {
                out += &source[last..t[j + 1].from];
                last = t[j + 1].to;
            }
            j += 1;
        }
    }
    out + &source[last..]
}
/// For instruments: the names of single precision become those of double. In what lies in memory they become `mk_f`, a
/// float that reads as a double (wide.h).
pub fn wide(source: &str) -> String {
    let t = tokens(source);
    let word = |i: usize| t.get(i).map_or("", |t| &source[t.from..t.to]);
    let (mut out, mut last, mut braces, mut record, mut round) = (String::new(), 0, 0usize, usize::MAX, 0i32);
    let (mut kept, mut asks) = (0usize, Vec::<i32>::new());
    for i in 0..t.len() {
        let at_start = t[i].from == 0 || source.as_bytes()[t[i].from - 1] == b'\n';
        // Macros may hold half a block: what stands at the start of a line sets the count right again.
        if at_start && matches!(word(i), "kernel" | "static" | "struct" | "constant" | "template") {
            braces = 0;
            record = usize::MAX;
            round = 0;
            asks.clear();
        }
        match word(i) {
            "{" => braces += 1,
            "}" => {
                braces = braces.saturating_sub(1);
                if braces == record {
                    record = usize::MAX;
                }
            }
            "(" | "[" => round += 1,
            ")" | "]" => round -= 1,
            // Both ends of `a ? b : c` must be of one type (see the plus in wide.h).
            "?" => {
                asks.push(round);
                out += &source[last..t[i].to];
                out += " +";
                last = t[i].to;
            }
            ":" if asks.last() == Some(&round) => {
                asks.pop();
                out += &source[last..t[i].to];
                out += " +";
                last = t[i].to;
            }
            "struct" if record == usize::MAX => {
                let mut k = i;
                while !matches!(word(k), "{" | ";" | "") {
                    k += 1;
                }
                if word(k) == "{" {
                    record = braces;
                }
            }
            // The type behind an address space, up to its star or name.
            "device" | "constant" | "threadgroup" => {
                let mut k = i + 1;
                if word(k) == "const" {
                    k += 1;
                }
                if matches!(word(k + 1), "*" | "&" | "const") || word(i) == "threadgroup" {
                    kept = k;
                }
            }
            w @ ("float" | "float2" | "float3" | "float4" | "float3x3") => {
                // `texture3d<float>` names a format.
                if word(i - 1) == "<" && word(i.wrapping_sub(2)).starts_with("texture") {
                    continue;
                }
                let stored = kept == i || record != usize::MAX && braces > record;
                out += &source[last..t[i].from];
                out += &format!("{}{}", if stored { "mk_f" } else { "double" }, &w[5..]);
                last = t[i].to;
            }
            _ => {}
        }
    }
    out + &source[last..]
}
/// metal.h for `wide`: its float becomes double from the vectors on; `half`, atomics and what the card's own functions
/// take stay.
pub fn wide_header(h: &str) -> String {
    let cut = |from: &str, to: &str| -> (usize, usize) {
        let a = h.find(from).unwrap_or(0);
        (a, h[a..].find(to).map_or(a, |k| a + k))
    };
    let (half, packed, atomics, tex) = (
        cut("struct half {", "template <class T> struct vec2;"),
        cut("struct packed_float2 {", "// ---- Arithmetic."),
        cut("template <class T> struct mk_atomic", "// ---- Groups of threads."),
        cut("MK float4 mk_from(::float4 v)", "// Writes to 16-bit"),
    );
    let swap = |s: &str| -> String {
        let t = tokens(s);
        let word = |i: usize| t.get(i).map_or("", |t| &s[t.from..t.to]);
        let (mut out, mut last) = (String::new(), 0);
        for i in 0..t.len() {
            let w = word(i);
            let global = i >= 2
                && word(i - 1) == ":"
                && word(i - 2) == ":"
                && (i < 3 || t[i - 3].to < t[i - 2].from || t[i - 3].kind != Kind::Word);
            let new = if global {
                match w {
                    "__saturatef" => Some("mk_m::saturate".into()),
                    _ if t[i].kind == Kind::Word
                        && w.ends_with('f')
                        && !w.starts_with("make")
                        && !w.starts_with("surf")
                        && word(i + 1) == "(" =>
                    {
                        Some(format!("mk_m::{}", &w[..w.len() - 1]))
                    }
                    _ => None,
                }
            } else if w.starts_with("float")
                && matches!(&w[5..], "" | "2" | "3" | "4" | "3x3")
                && !(word(i - 1) == "<" && word(i.wrapping_sub(2)).starts_with("surf3D"))
            {
                Some(format!("double{}", &w[5..]))
            } else {
                None
            };
            if let Some(n) = new {
                let from = if n.starts_with("mk_m") { t[i - 2].from } else { t[i].from };
                out += &s[last..from];
                out += &n;
                last = t[i].to;
            }
        }
        out + &s[last..]
    };
    let scalar = "struct mk_f { float v; mk_f() = default; __forceinline__ constexpr mk_f(double a) : v(float(a)) {} __forceinline__ constexpr operator double() const { return v; }\n    __forceinline__ mk_f &operator+=(double a) { v = float(v + a); return *this; } __forceinline__ mk_f &operator-=(double a) { v = float(v - a); return *this; } __forceinline__ mk_f &operator*=(double a) { v = float(v * a); return *this; } __forceinline__ mk_f &operator/=(double a) { v = float(v / a); return *this; } };\nnamespace mk_m {\nMK float one(double x) { return float(x); }\nMK double sqrt(double x) { return ::sqrt(x); } MK double rsqrt(double x) { return ::rsqrt(x); } MK double exp(double x) { return ::exp(x); } MK double exp2(double x) { return ::exp2(x); } MK double log(double x) { return ::log(x); } MK double log2(double x) { return ::log2(x); } MK double log10(double x) { return ::log10(x); } MK double sin(double x) { return ::sin(x); } MK double cos(double x) { return ::cos(x); } MK double tan(double x) { return ::tan(x); } MK double asin(double x) { return ::asin(x); } MK double acos(double x) { return ::acos(x); } MK double atan(double x) { return ::atan(x); } MK double sinh(double x) { return ::sinh(x); } MK double cosh(double x) { return ::cosh(x); } MK double tanh(double x) { return ::tanh(x); } MK double floor(double x) { return ::floor(x); } MK double ceil(double x) { return ::ceil(x); } MK double rint(double x) { return ::rint(x); } MK double round(double x) { return ::round(x); } MK double trunc(double x) { return ::trunc(x); } MK double fabs(double x) { return ::fabs(x); }\nMK double fmin(double a, double b) { return ::fmin(a, b); } MK double fmax(double a, double b) { return ::fmax(a, b); } MK double pow(double a, double b) { return ::pow(a, b); } MK double fmod(double a, double b) { return ::fmod(a, b); } MK double atan2(double a, double b) { return ::atan2(a, b); } MK double copysign(double a, double b) { return ::copysign(a, b); }\nMK double fma(double a, double b, double c) { return ::fma(a, b, c); } MK void sincos(double x, double *s, double *c) { ::sincos(x, s, c); } MK double saturate(double x) { return x > 0 ? x < 1 ? x : 1.0 : 0.0; }\n}\n";
    // What goes to the card's own textures is single again.
    let end = swap(&h[tex.1..])
        .replace("\"f\"(v)", "\"f\"(mk_m::one(v))")
        .replace("::surf3Dwrite(v.x,", "::surf3Dwrite(mk_m::one(v.x),");
    format!(
        "{}{}{scalar}{}{}{}{}",
        swap(&h[..half.0]),
        &h[half.0..half.1],
        swap(&h[half.1..packed.0]),
        swap(&h[packed.1..atomics.0]),
        &h[atomics.0..atomics.1],
        swap(&h[atomics.1..tex.1])
    ) + &end
}
/// The wrappers hand over where each buffer ends, and the place to tell things to.
pub fn seen_wrappers(mut r: Rewritten) -> Rewritten {
    let (head, tail) =
        r.text.split_once("\n#line 1 \"wrappers\"\n").map(|x| (x.0.to_string(), x.1.to_string())).unwrap_or_default();
    let tail: Vec<String> = tail
        .lines()
        .map(|l| {
            let Some(k) = r.kernels.iter().find(|k| l.contains(&format!("mk_args_{} ", k.name))) else {
                return l.into();
            };
            let mut l = l.replace("uint grid[4];", "uint grid[4]; void *log;");
            for (i, a) in k.args.iter().enumerate() {
                if let Arg::Buffer(n) | Arg::Textures(n) = a {
                    l = l.replace(&format!("void *f{i};"), &format!("void *f{i}; void *e{i};")).replace(
                        &format!("mk_ptr{{a.f{i}}}"),
                        &format!("mk_seen{{a.f{i}, a.e{i}, (uint *)a.log, {n}}}"),
                    );
                }
            }
            l
        })
        .collect();
    r.text = format!(
        "{}\n#line 1 \"wrappers\"\n{}\n",
        head.replacen("#include \"metal.h\"\n", "#include \"metal.h\"\n#include \"see.h\"\n", 1),
        tail.join("\n")
    );
    r
}
/// Cut at the commas that stand in no bracket.
fn parts(s: &str) -> Vec<&str> {
    let (mut depth, mut from, mut out) = (0i32, 0, vec![]);
    for (i, c) in s.char_indices() {
        match c {
            '(' | '[' | '{' | '<' => depth += 1,
            ')' | ']' | '}' | '>' => depth -= 1,
            ',' if depth == 0 => {
                out.push(&s[from..i]);
                from = i + 1;
            }
            _ => {}
        }
    }
    out.push(&s[from..]);
    out
}

const IDS: [(&str, &str); 11] = [
    ("thread_position_in_grid", "at"),
    ("threadgroup_position_in_grid", "group"),
    ("thread_position_in_threadgroup", "inner"),
    ("threadgroups_per_grid", "groups"),
    ("thread_index_in_threadgroup", "mk_id{inner.x + blockDim.x * (inner.y + blockDim.y * inner.z), 0, 0}"),
    ("simdgroup_index_in_threadgroup", "mk_id{(inner.x + blockDim.x * (inner.y + blockDim.y * inner.z)) >> 5, 0, 0}"),
    ("thread_index_in_simdgroup", "mk_id{(inner.x + blockDim.x * (inner.y + blockDim.y * inner.z)) & 31, 0, 0}"),
    ("threads_per_simdgroup", "mk_id{32, 0, 0}"),
    ("simdgroups_per_threadgroup", "mk_id{(blockDim.x * blockDim.y * blockDim.z + 31) >> 5, 0, 0}"),
    ("threads_per_grid", "mk_id{a.grid[0], a.grid[1], a.grid[2]}"),
    ("threads_per_threadgroup", "mk_id{blockDim.x, blockDim.y, blockDim.z}"),
];

/// A list inside a function of an effect program that is picked from by a number known only while it runs, and the line
/// it stands in.
#[derive(Clone, Debug, PartialEq)]
pub struct Table {
    pub name: String,
    pub line: usize,
}
/// The loops to roll out, from their first byte to behind their last, and the lists no loop explains.
/// Registers cannot be numbered at run time. So `const Burst all[] = {...}` and `for (int i = 0; i < 17; i++)
/// burst(all[i])` puts the whole list on every thread's stack, which lies in the card's main memory: hundreds of bytes
/// for each of a hundred thousand threads, more than any cache holds. With the loop rolled out each pick has a fixed
/// number and the list is gone. Only the program's own text is touched, not the engine around it.
pub fn tables(source: &str) -> (Vec<(usize, usize)>, Vec<Table>) {
    const MOST: usize = 64; // times a body may be written out, loops within loops taken together
    let (mut rolls, mut left) = (BTreeSet::new(), vec![]);
    // `constant int MANY = 17;`: such lines stand apart from the functions, see `wrap` in sim/src/program.rs.
    let numbers: HashMap<&str, usize> = source
        .lines()
        .filter_map(|l| {
            let l = l.strip_prefix("constant ")?;
            let (name, n) = l.strip_prefix("int ").or(l.strip_prefix("uint "))?.split_once('=')?;
            Some((name.trim(), n.split(';').next()?.trim().parse().ok()?))
        })
        .collect();
    for (at, mark) in source.match_indices("#line 1 \"program\"\n") {
        let from = at + mark.len();
        let text = &source[from..source[from..].find("\n#line 1 \"").map_or(source.len(), |k| from + k)];
        let t = tokens(text);
        let word = |i: usize| t.get(i).map_or("", |t| &text[t.from..t.to]);
        // The last token of what opens at `i`, and of the statement that begins at `i`.
        let close = |i: usize| {
            let mut d = 0i32;
            let mut k = i;
            while k < t.len() {
                match word(k) {
                    "(" | "{" | "[" => d += 1,
                    ")" | "}" | "]" => {
                        d -= 1;
                        if d == 0 {
                            break;
                        }
                    }
                    _ => {}
                }
                k += 1;
            }
            k.min(t.len().saturating_sub(1))
        };
        fn ends(i: usize, word: &dyn Fn(usize) -> String, close: &dyn Fn(usize) -> usize, n: usize) -> usize {
            match word(i).as_str() {
                "{" => close(i),
                "for" | "while" => ends(close(i + 1) + 1, word, close, n),
                "if" => {
                    let k = ends(close(i + 1) + 1, word, close, n);
                    if word(k + 1) == "else" { ends(k + 2, word, close, n) } else { k }
                }
                _ => {
                    let mut k = i;
                    while k < n && word(k) != ";" {
                        k = if matches!(word(k).as_str(), "(" | "{" | "[") { close(k) + 1 } else { k + 1 };
                    }
                    k.min(n.saturating_sub(1))
                }
            }
        }
        let known = |w: &str| w.parse::<usize>().ok().or_else(|| numbers.get(w).copied());
        // Loops that count from one known number to another: the counter, first and last token, times.
        let loops: Vec<(&str, usize, usize, usize)> = (0..t.len())
            .filter(|i| {
                word(*i) == "for"
                    && word(i + 1) == "("
                    && matches!(word(i + 2), "int" | "uint")
                    && word(i + 4) == "="
                    && word(i + 6) == ";"
            })
            .filter_map(|i| {
                let v = word(i + 3);
                let same = word(i + 9) == "=";
                let k = i + 9 + same as usize;
                if word(i + 7) != v || word(i + 8) != "<" || word(k + 1) != ";" {
                    return None;
                }
                let step: String = (k + 2..k + 5).map(word).collect();
                if step != format!("{v}++") && step != format!("++{v}") || word(k + 5) != ")" {
                    return None;
                }
                let times = (known(word(k))? + same as usize).checked_sub(known(word(i + 5))?)?;
                Some((v, i, ends(k + 6, &|i| word(i).to_string(), &close, t.len()), times))
            })
            .collect();
        let mut deep = vec![];
        let mut round = 0i32;
        for i in 0..t.len() {
            match word(i) {
                "{" => deep.push(i),
                "}" => {
                    deep.pop();
                }
                "(" => round += 1,
                ")" => round -= 1,
                _ => {}
            }
            // `TYPE NAME[` at the start of a statement within a function.
            if deep.is_empty()
                || round != 0
                || t[i].kind != Kind::Word
                || word(i + 1) != "["
                || i == 0
                || t[i - 1].kind != Kind::Word
                || matches!(word(i - 1), "return" | "else" | "case")
            {
                continue;
            }
            let mut k = i - 1;
            while k > 0 && !matches!(word(k - 1), ";" | "{" | "}" | ")") {
                k -= 1;
            }
            if (k..i).any(|k| matches!(word(k), "threadgroup" | "constant" | "device" | "*" | "&" | "=")) {
                continue;
            }
            let (name, end) = (word(i), close(*deep.last().unwrap()));
            let mut lost = false;
            for j in close(i + 1)..end {
                if word(j) != name || word(j + 1) != "[" || matches!(word(j - 1), "." | ">") {
                    continue;
                }
                let picks: Vec<&str> = (j + 2..close(j + 1))
                    .filter(|k| t[*k].kind == Kind::Word)
                    .map(word)
                    .filter(|w| known(w).is_none())
                    .collect();
                if picks.is_empty() {
                    continue;
                }
                // All counted loops around it, from the outermost: unrolling the inner ones too costs their product.
                let around: Vec<_> = loops.iter().filter(|l| l.1 > i && l.1 < j && j <= l.2).collect();
                let used: Vec<_> = around.iter().filter(|l| picks.contains(&l.0)).collect();
                if picks.iter().all(|p| used.iter().any(|l| l.0 == *p))
                    && used.iter().map(|l| l.3).product::<usize>() <= MOST
                {
                    for l in used {
                        rolls.insert((from + t[l.1].from, from + t[l.2].to));
                    }
                } else {
                    lost = true;
                }
            }
            if lost {
                left.push(Table { name: name.into(), line: text[..t[i].from].matches('\n').count() + 1 });
            }
        }
    }
    left.dedup();
    (rolls.into_iter().collect(), left)
}

/// `rays`: keep only the kernels that follow rays, as OptiX programs; otherwise only the others.
pub fn rewrite(source: &str, rays: bool) -> Result<Rewritten, String> {
    let source = &joined(source);
    let t = tokens(source);
    let word = |i: usize| t.get(i).map_or("", |t| &source[t.from..t.to]);
    let macros = macros(source);
    let mut edits: Vec<(usize, usize, String)> = vec![];
    let mut kernels = vec![];
    let (mut wrappers, mut raygens) = (String::new(), String::new());
    let mut swizzles = BTreeSet::new();
    // The braces keep the pragma right before its loop where the loop hangs on an `if`.
    for (a, b) in tables(source).0 {
        edits.push((a, a, "{ _Pragma(\"unroll\") ".into()));
        edits.push((b, b, " }".into()));
    }
    let (mut braces, mut round) = (0i32, 0i32);
    let mut lanes = false;
    let mut i = 0;
    let mut macro_end = 0;
    // The end of a statement or block that starts at token `i`.
    let closing = |mut i: usize, open: &str, close: &str| {
        let mut d = 0;
        while i < t.len() {
            if word(i) == open {
                d += 1;
            } else if word(i) == close {
                d -= 1;
                if d == 0 {
                    return i;
                }
            }
            i += 1;
        }
        t.len().saturating_sub(1)
    };
    let blank = |a: usize, b: usize| source[a..b].chars().filter(|c| *c == '\n').collect::<String>();
    while i < t.len() {
        let w = word(i);
        let Token { kind, from, to } = t[i];
        // Macros may hold half a block: what stands at the start of a line sets the count right again.
        if kind == Kind::Word
            && matches!(w, "kernel" | "static" | "struct" | "constant" | "template")
            && (from == 0 || source.as_bytes()[from - 1] == b'\n')
        {
            braces = 0;
            round = 0;
        }
        let in_macro = from < macro_end;
        match (kind, w) {
            (Kind::Number, n) if plain(n) => edits.push((to, to, "f".into())),
            (Kind::Sign, "{") if !in_macro => braces += 1,
            (Kind::Sign, "}") if !in_macro => braces -= 1,
            (Kind::Sign, "(") if !in_macro => round += 1,
            (Kind::Sign, ")") if !in_macro => round -= 1,
            (Kind::Sign, "#") if word(i + 1) == "include" && word(i + 3).starts_with("metal_") => {
                let end = source[from..].find('\n').map_or(source.len(), |k| from + k);
                edits.push((from, end, String::new()));
                while i < t.len() && t[i].from < end {
                    i += 1;
                }
                continue;
            }
            (Kind::Sign, "#") => {
                let mut end = from;
                loop {
                    end = source[end..].find('\n').map_or(source.len(), |k| end + k);
                    if end == source.len() || !source[..end].trim_end_matches('\r').ends_with('\\') {
                        break;
                    }
                    end += 1;
                }
                macro_end = end;
            }
            (Kind::Word, "using") if word(i + 1) == "namespace" && matches!(word(i + 2), "metal" | "raytracing") => {
                edits.push((from, t[i + 3].to, String::new()));
                i += 4;
                continue;
            }
            (Kind::Word, "_Pragma") if word(i + 2).starts_with("\"METAL") => {
                edits.push((from, t[i + 3].to, String::new()));
                i += 4;
                continue;
            }
            (Kind::Word, "threadgroup") if !in_macro && round == 0 && braces > 0 && word(i + 1) != "(" => {
                // A star before the name makes it a pointer; one inside the size of a list does not: `threadgroup float
                // part[A * 3];`
                let mut k = i;
                while !matches!(word(k), ";" | "=" | "[" | "") {
                    k += 1;
                }
                edits.push((from, to, if (i..k).any(|j| word(j) == "*") { "" } else { "static __shared__" }.into()));
            }
            (Kind::Word, "threadgroup") => edits.push((from, to, String::new())),
            (Kind::Word, "constant") if !in_macro && braces == 0 && round == 0 => {
                // Plain numbers stay known to the compiler; lists and vectors need a place in memory.
                let mut k = i;
                while !matches!(word(k), ";" | "=" | "") {
                    k += 1;
                }
                let simple =
                    matches!(word(i + 1), "float" | "int" | "uint" | "bool") && !(i..k).any(|j| word(j) == "[");
                if word(k) == "=" {
                    edits.push((from, to, if simple { "constexpr" } else { "__constant__ const" }.into()));
                }
            }
            (Kind::Word, "constexpr") if word(i + 1) == "sampler" => {
                let end = closing(i, "(", ")");
                let said: Vec<&str> = (i + 3..end).map(word).collect();
                let has = |a: &str, b: &str| said.windows(4).any(|w| w[0] == a && w[3] == b);
                if !has("coord", "normalized") || !has("filter", "linear") {
                    return Err(format!(
                        "sampler {}: only linear filters with normalized coordinates are supported on NVIDIA cards",
                        word(i + 2)
                    ));
                }
                let mut n = if has("address", "repeat") {
                    1
                } else if has("address", "clamp_to_zero") {
                    2
                } else if has("address", "clamp_to_edge") || !said.contains(&"address") {
                    0
                } else {
                    return Err(format!("sampler {}: unknown address mode", word(i + 2)));
                };
                if said.contains(&"mip_filter") {
                    n |= 4;
                }
                edits.push((from, t[end].to, format!("constexpr mk_smp {} = mk_smp({n})", word(i + 2))));
                i = end + 1;
                continue;
            }
            (Kind::Sign, ".") if t.get(i + 1).is_some_and(|n| n.kind == Kind::Word && n.from == to) => {
                let n = word(i + 1);
                if (2..=4).contains(&n.len())
                    && (n.bytes().all(|c| b"xyzw".contains(&c)) || n.bytes().all(|c| b"rgba".contains(&c)))
                {
                    swizzles.insert(n.to_string());
                }
            }
            (Kind::Word, "kernel") if !in_macro && word(i + 1) == "void" => {
                let name = word(i + 2);
                let close = closing(i + 3, "(", ")");
                let end = closing(close, "{", "}");
                let list = expand(&source[t[i + 3].to..t[close].from], &macros, 0);
                let traces = list.contains("instance_acceleration_structure");
                if traces != rays {
                    edits.push((from, t[end].to, blank(from, t[end].to)));
                    i = end + 1;
                    continue;
                }
                let (mut args, mut plain_list, mut fields, mut given, mut writes) =
                    (vec![], vec![], String::new(), vec![], vec![]);
                for p in parts(&list) {
                    let at = p
                        .find("[[")
                        .ok_or_else(|| format!("kernel {name}: `{}` says nothing of where it comes from", p.trim()))?;
                    let stop = p.rfind("]]").ok_or("unclosed attribute")?;
                    let (what, say) = (p[..at].trim(), p[at + 2..stop].replace(' ', ""));
                    let k = args.len();
                    plain_list.push(what.replace("threadgroup ", ""));
                    if let Some((_, value)) = IDS.iter().find(|x| x.0 == say) {
                        given.push(if *value == "at" || !value.starts_with("mk_id") {
                            value.to_string()
                        } else {
                            format!("({value})")
                        });
                        continue;
                    }
                    let (which, n) = say
                        .strip_suffix(')')
                        .and_then(|s| s.split_once('('))
                        .ok_or_else(|| format!("kernel {name}: [[{say}]] is not supported on NVIDIA cards"))?;
                    let n: usize = n.parse().map_err(|_| format!("kernel {name}: bad index in [[{say}]]"))?;
                    let (arg, field, value) = match which {
                        "buffer" if what.contains("instance_acceleration_structure") => (
                            Arg::Scene(n),
                            format!("unsigned long long f{k};"),
                            format!("instance_acceleration_structure{{a.f{k}}}"),
                        ),
                        "buffer" => (
                            Arg::Buffer(n),
                            format!("void *f{k};"),
                            format!("{}{{a.f{k}}}", if what.contains('&') { "mk_ref" } else { "mk_ptr" }),
                        ),
                        "texture" if what.starts_with("texture") => {
                            (Arg::Texture(n), format!("mk_tex f{k};"), format!("mk_tref{{&a.f{k}}}"))
                        }
                        "texture" => (Arg::Textures(n), format!("void *f{k};"), format!("mk_ref{{a.f{k}}}")),
                        "threadgroup" => (
                            Arg::Shared(n),
                            format!("unsigned long long f{k};"),
                            format!("mk_ptr{{mk_shared + a.f{k}}}"),
                        ),
                        _ => return Err(format!("kernel {name}: [[{say}]] is not supported on NVIDIA cards")),
                    };
                    // What stands behind the star says whether the pointer may change, not what it points to.
                    if let Arg::Buffer(n) = arg {
                        if !tokens(what)
                            .iter()
                            .map(|t| &what[t.from..t.to])
                            .take_while(|w| !matches!(*w, "*" | "&"))
                            .any(|w| matches!(w, "const" | "constant"))
                        {
                            writes.push(n);
                        }
                    }
                    args.push(arg);
                    fields += &field;
                    given.push(value);
                }
                // A list of textures is handed over as a reference.
                let plain_list: Vec<String> = plain_list
                    .iter()
                    .zip(parts(&list))
                    .map(|(p, o)| {
                        if o.contains("[[texture(") && !p.starts_with("texture") {
                            let (ty, n) = p.rsplit_once(' ').unwrap_or((p, ""));
                            format!("const {ty} &{n}")
                        } else {
                            p.clone()
                        }
                    })
                    .collect();
                edits.push((
                    from,
                    t[close].to,
                    format!(
                        "static {} void {name}({}){}",
                        if rays { "" } else { "__forceinline__" },
                        plain_list.join(", "),
                        blank(from, t[close].to)
                    ),
                ));
                let body = source[t[close].to..t[end].to].contains("simd") || list.contains("simd");
                let uses = body
                    || (close..end).any(|j| {
                        macros.contains_key(word(j))
                            || source.contains("simd_")
                                && t[j].kind == Kind::Word
                                && word(j).chars().all(|c| c.is_ascii_uppercase())
                    });
                lanes |= uses && source.contains("simd_");
                let _ = writeln!(wrappers, "struct mk_args_{name} {{ uint grid[4]; {fields} }};");
                let call = format!("{name}({});", given.join(", "));
                if rays {
                    let _ = writeln!(
                        raygens,
                        "extern \"C\" __global__ void __raygen__{name}() {{ const mk_args_{name} &a = mk_params.{name}; const ::uint3 l = ::optixGetLaunchIndex(); mk_id at{{l.x, l.y, l.z}}; {call} }}"
                    );
                } else {
                    let mask = if uses && source.contains("simd_") { "mk_set_lanes(in);" } else { "" };
                    let leave = if mask.is_empty() { "" } else { "mk_leave();" };
                    let _ = writeln!(
                        wrappers,
                        "extern \"C\" __global__ void mk_run_{name}(const mk_args_{name} a) {{ mk_id inner{{threadIdx.x, threadIdx.y, threadIdx.z}}, group{{blockIdx.x, blockIdx.y, blockIdx.z}}, groups{{gridDim.x, gridDim.y, gridDim.z}}; mk_id at{{group.x * blockDim.x + inner.x, group.y * blockDim.y + inner.y, group.z * blockDim.z + inner.z}}; bool in = at.x < a.grid[0] && at.y < a.grid[1] && at.z < a.grid[2]; {mask} if (!in) return; {call} {leave} }}"
                    );
                }
                kernels.push(Kernel {
                    name: name.into(),
                    args,
                    traces,
                    writes,
                    meets: (close..end).any(|j| word(j) == "grid_barrier"),
                });
                // The body is read on, for its numbers and swizzles.
                i = close + 1;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    let mut out = String::new();
    for n in [2, 3, 4] {
        let _ = write!(out, "#define MK_SW{n} ");
        for s in &swizzles {
            let k: Vec<usize> = s.bytes().map(|c| b"xyzwrgba".iter().position(|x| *x == c).unwrap() % 4).collect();
            if k.iter().all(|x| *x < n) {
                let _ = write!(out, "MK_S({s}, {}) ", k.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", "));
            }
        }
        out.push('\n');
    }
    if lanes {
        out += "#define MK_LANES\n";
    }
    if rays {
        out += "#define MK_OPTIX\n#include <optix.h>\n";
    }
    out += "#include \"metal.h\"\n";
    // Helpers that follow rays stay in the program even where none of its kernels calls them.
    if rays || source.contains("metal_raytracing") {
        out += "#include \"rays.h\"\n";
    }
    if !rays {
        out += "extern __shared__ __align__(16) unsigned char mk_shared[];\n";
    }
    out += "namespace metal {\n#line 1 \"program_source\"\n";
    edits.sort_by_key(|e| e.0);
    let mut last = 0;
    for (a, b, with) in edits {
        if a < last {
            continue;
        }
        out += &source[last..a];
        out += &with;
        last = b;
    }
    out += &source[last..];
    out += "\n#line 1 \"wrappers\"\n";
    out += &wrappers;
    // OptiX knows one name for what all kernels of a program are handed.
    if rays {
        let _ = writeln!(
            out,
            "union mk_all {{ {} }};\nextern \"C\" {{ __constant__ mk_all mk_params; }}\n{raygens}",
            kernels.iter().map(|k| format!("mk_args_{0} {0};", k.name)).collect::<Vec<_>>().join(" ")
        );
    }
    out += "}\n";
    Ok(Rewritten { text: out, kernels })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_kernel_keeps_its_lines_and_gets_a_wrapper() {
        let s = "#include <metal_stdlib>\nusing namespace metal;\n#define WHERE uint3 id [[thread_position_in_grid]]\nconstant float K = 1.5, L = 2e3;\nkernel void go(constant int &n [[buffer(0)]],\n   device float *x [[buffer(3)]], WHERE) {\n  x[id.x] = 0.5 * K + float3(1).xy.x;\n}\n";
        let r = rewrite(s, false).unwrap();
        assert_eq!(
            (r.kernels[0].name.as_str(), r.kernels[0].args.as_slice()),
            ("go", &[Arg::Buffer(0), Arg::Buffer(3)][..])
        );
        let body = r.text.split("#line 1 \"program_source\"\n").nth(1).unwrap();
        assert_eq!(body.lines().position(|l| l.contains("0.5f * K")), Some(6), "{body}");
        assert!(
            body.contains("constexpr float K = 1.5f, L = 2e3f;")
                && r.text.contains("MK_S(xy, 0, 1)")
                && !r.text.contains("MK_LANES"),
            "{}",
            r.text
        );
    }
    #[test]
    fn a_macro_may_run_over_lines() {
        let s = "#define WHERE \\\n    uint3 id [[thread_position_in_grid]], \\\n    uint3 tg [[threadgroup_position_in_grid]]\nkernel void go(device float *x [[buffer(0)]], WHERE) {\n  x[id.x] = tg.x;\n}\n";
        let r = rewrite(s, false).unwrap();
        assert_eq!(r.kernels[0].args, [Arg::Buffer(0)]);
        let body = r.text.split("#line 1 \"program_source\"\n").nth(1).unwrap();
        assert_eq!(body.lines().position(|l| l.contains("tg.x")), Some(4), "{body}");
    }
    #[test]
    fn what_a_kernel_may_write() {
        let s = "#define LIST device const uint *list [[buffer(0)]]\n#define OUT device float *out\nkernel void go(LIST, constant int &n [[buffer(1)]], const device float *a [[buffer(2)]], device float *const b [[buffer(3)]], device atomic_uint *c [[buffer(4)]], device int &d [[buffer(5)]], OUT [[buffer(6)]]) { }\n";
        assert_eq!(rewrite(s, false).unwrap().kernels[0].writes, [3, 4, 5, 6]);
    }
    #[test]
    fn what_a_group_shares() {
        let s = "constant uint N = 4;\nkernel void go(device float *x [[buffer(0)]], uint t [[thread_index_in_threadgroup]]) { threadgroup float a[N * 3], b; threadgroup const float *p = a + N * t; x[t] = p[0]; }";
        let text = rewrite(s, false).unwrap().text;
        assert!(
            text.contains("static __shared__ float a[N * 3], b;")
                && !text.contains("__shared__ const")
                && !text.contains("__shared__ float *"),
            "{text}"
        );
    }
    #[test]
    fn lists_that_loops_pick_from() {
        let body = "constant int MANY = 3;\nvoid react() {\n  const Burst all[] = {{1}, {2}};\n  if (t > 0) for (int i = 0; i < 2; i++) go(all[i]);\n  float a[MANY], b[4]; for (int i = 0; i < MANY; i++) { a[i] = b[1]; }\n  float c[5]; c[k] = 1; for (int k = 0; k < 5; k++) x += c[k];\n  for (int i = 0; i < 99; i++) y += i;\n}\n";
        let s = format!(
            "float outside(int k) {{ float q[9]; return q[k]; }}\n#line 1 \"program\"\n{body}\n#line 1 \"engine\"\n"
        );
        let (rolls, left) = tables(&s);
        assert_eq!(
            rolls.iter().map(|(a, b)| &s[*a..*b]).collect::<Vec<_>>(),
            [
                "for (int i = 0; i < 2; i++) go(all[i]);",
                "for (int i = 0; i < MANY; i++) { a[i] = b[1]; }",
                "for (int k = 0; k < 5; k++) x += c[k];"
            ]
        );
        assert_eq!(left, [Table { name: "c".into(), line: 6 }]);
        let text = rewrite(&s, false).unwrap().text;
        assert!(
            text.contains("if (t > 0) { _Pragma(\"unroll\") for (int i = 0; i < 2; i++) go(all[i]); }\n"),
            "{text}"
        );
    }
    #[test]
    fn numbers() {
        for (n, p) in [
            ("1.0", true),
            ("1", false),
            ("1e5", true),
            ("0x1p-24f", false),
            ("0x1p-24", true),
            ("0xfe", false),
            ("2.f", false),
            (".5", true),
            ("0x8da6b343u", false),
        ] {
            assert_eq!(plain(n), p, "{n}");
        }
    }
}
