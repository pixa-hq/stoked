//! What the bytes of a buffer mean, read from the Metal text: which field of which struct, and what kind of number.
//! Only instruments ask for it.
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    F32,
    I32,
    U32,
    Half,
    Other,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    pub at: usize,
    pub kind: Kind,
    pub name: String,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    pub size: usize,
    pub align: usize,
    pub fields: Vec<Field>,
}

fn plain(name: &str) -> Option<Layout> {
    let one = |kind, n: usize| (kind, n);
    let (packed, name) = match name.strip_prefix("packed_") {
        Some(n) => (true, n),
        None => (false, name),
    };
    if name == "float3x3" {
        let mut f = vec![];
        for c in 0..3 {
            for r in 0..3 {
                f.push(Field { at: c * 16 + r * 4, kind: Kind::F32, name: format!("[{c}][{r}]") });
            }
        }
        return Some(Layout { size: 48, align: 16, fields: f });
    }
    let (base, count) = match name.as_bytes().last()? {
        b @ b'2'..=b'4' => (&name[..name.len() - 1], (b - b'0') as usize),
        _ => (name, 1),
    };
    let (kind, wide) = match base {
        "float" | "atomic_float" => one(Kind::F32, 4),
        "int" | "atomic_int" => one(Kind::I32, 4),
        "uint" | "atomic_uint" => one(Kind::U32, 4),
        "half" => one(Kind::Half, 2),
        "ushort" | "short" => one(Kind::Other, 2),
        "uchar" | "char" | "bool" => one(Kind::Other, 1),
        "ulong" | "long" => one(Kind::Other, 8),
        _ => return None,
    };
    let room = if count == 3 && !packed { 4 } else { count };
    Some(Layout {
        size: wide * room,
        align: if packed { wide } else { wide * room },
        fields: (0..count)
            .map(|i| Field {
                at: i * wide,
                kind,
                name: if count == 1 { String::new() } else { format!(".{}", ["x", "y", "z", "w"][i]) },
            })
            .collect(),
    })
}
/// All structs of a program whose fields are plain. `source`: without macros and comments, words apart by spaces or
/// signs.
pub fn structs(source: &str) -> HashMap<String, Layout> {
    let mut all: HashMap<String, Layout> = HashMap::new();
    let mut rest = source;
    while let Some(i) = rest.find("struct ") {
        let bound = i == 0 || !(rest.as_bytes()[i - 1].is_ascii_alphanumeric() || rest.as_bytes()[i - 1] == b'_');
        rest = &rest[i + 7..];
        if !bound {
            continue;
        }
        let Some(open) = rest.find('{') else { break };
        let name = rest[..open].trim().to_string();
        if name.contains(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) || name.is_empty() {
            continue;
        }
        let Some(close) = rest[open..].find('}') else { break };
        let body = &rest[open + 1..open + close];
        if let Some(l) = record(body, &all) {
            all.insert(name, l);
        }
    }
    all
}
fn record(body: &str, all: &HashMap<String, Layout>) -> Option<Layout> {
    let mut out = Layout { size: 0, align: 1, fields: vec![] };
    for line in body.split(';') {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line.contains(['(', '*', '&', '<', '=']) {
            return None;
        }
        let (ty, names) = line.split_once(char::is_whitespace)?;
        let l = of(ty, all)?;
        for n in names.split(',') {
            let (n, count) = match n.trim().split_once('[') {
                Some((n, c)) => (n.trim(), c.trim_end_matches(']').trim().parse::<usize>().ok()?),
                None => (n.trim(), 1),
            };
            out.size = out.size.next_multiple_of(l.align);
            out.align = out.align.max(l.align);
            for k in 0..count {
                for f in &l.fields {
                    out.fields.push(Field {
                        at: out.size + f.at,
                        kind: f.kind,
                        name: if count == 1 { format!("{n}{}", f.name) } else { format!("{n}[{k}]{}", f.name) },
                    });
                }
                out.size += l.size;
            }
        }
    }
    out.size = out.size.next_multiple_of(out.align);
    // Nested structs name their fields without a dot of their own.
    Some(out)
}
pub fn of(ty: &str, all: &HashMap<String, Layout>) -> Option<Layout> {
    plain(ty).or_else(|| {
        all.get(ty).map(|l| Layout {
            fields: l
                .fields
                .iter()
                .map(|f| Field {
                    name: if f.name.starts_with(['.', '[']) { f.name.clone() } else { format!(".{}", f.name) },
                    ..f.clone()
                })
                .collect(),
            ..l.clone()
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fields_lie_where_the_compiler_puts_them() {
        let s = structs(
            "struct Pose { float4 p, q; }; struct Head { uint a, b, pa, pb; packed_float3 n; uint count; float most; }; struct Move { float3 v; half2 h; Pose at; float t[2]; }; struct F { float a; float go() { return a; } };",
        );
        assert_eq!((s["Head"].size, s["Head"].fields[8].at, s["Head"].fields[8].name.as_str()), (36, 32, "most"));
        let m = &s["Move"];
        assert_eq!((m.size, m.align), (80, 16));
        assert_eq!(m.fields.iter().find(|f| f.name == "at.q.y").unwrap().at, 52);
        assert!(!s.contains_key("F"));
        assert_eq!(of("packed_float3", &s).unwrap().size, 12);
    }
}
