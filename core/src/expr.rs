//! Bounded scalar expressions: no loops, no state, no I/O. Size and nesting are
//! capped, and every name is resolved at compile time.
use crate::Diagnostic;
use crate::math::Same;

const MAX_NODES: usize = 512;
const MAX_DEPTH: usize = 64;

#[derive(Clone, Debug)]
enum Node {
    Const(f64),
    Var(usize),
    Neg(usize),
    Bin(u8, usize, usize),
    Call(Func, [usize; 3]),
}

#[derive(Clone, Copy, Debug)]
enum Func {
    Sin,
    Cos,
    Exp,
    Log,
    Sqrt,
    Abs,
    Floor,
    Pow,
    Min,
    Max,
    Step,
    Clamp,
    Mix,
    Smoothstep,
}

const FUNCS: &[(&str, Func, usize)] = &[
    ("sin", Func::Sin, 1),
    ("cos", Func::Cos, 1),
    ("exp", Func::Exp, 1),
    ("log", Func::Log, 1),
    ("sqrt", Func::Sqrt, 1),
    ("abs", Func::Abs, 1),
    ("floor", Func::Floor, 1),
    ("pow", Func::Pow, 2),
    ("min", Func::Min, 2),
    ("max", Func::Max, 2),
    ("step", Func::Step, 2),
    ("clamp", Func::Clamp, 3),
    ("mix", Func::Mix, 3),
    ("smoothstep", Func::Smoothstep, 3),
];

/// A formula from a shot file, read once and worked out many times.
#[derive(Clone, Debug)]
pub struct Expr {
    nodes: Vec<Node>,
    root: usize,
}

impl Expr {
    /// Reads a formula over the variables `vars`; their order is the order of the values given later. `path` is where
    /// the shot has it, for errors.
    pub fn parse(source: &str, vars: &[&str], path: &str) -> Result<Self, Diagnostic> {
        let mut p = Parser { s: source.as_bytes(), i: 0, vars, nodes: vec![], path, depth: 0 };
        let root = p.binary(0)?;
        p.space();
        if p.i < p.s.len() {
            return Err(p.err("unexpected trailing input"));
        }
        Ok(Self { nodes: p.nodes, root })
    }
    /// `vars` must be in the order given to `parse`.
    pub fn eval(&self, vars: &[f64]) -> f64 {
        self.at(self.root, vars)
    }
    fn at(&self, i: usize, v: &[f64]) -> f64 {
        match &self.nodes[i] {
            Node::Const(c) => *c,
            Node::Var(k) => v[*k],
            Node::Neg(a) => -self.at(*a, v),
            Node::Bin(op, a, b) => {
                let (a, b) = (self.at(*a, v), self.at(*b, v));
                match op {
                    b'+' => a + b,
                    b'-' => a - b,
                    b'*' => a * b,
                    b'/' => a / b,
                    b'<' => (a < b) as u8 as f64,
                    _ => (a > b) as u8 as f64,
                }
            }
            Node::Call(f, [a, b, c]) => {
                let x = self.at(*a, v);
                let y = || self.at(*b, v);
                let z = || self.at(*c, v);
                match f {
                    Func::Sin => x.sin_(),
                    Func::Cos => x.cos_(),
                    Func::Exp => x.exp_(),
                    Func::Log => x.ln_(),
                    Func::Sqrt => x.sqrt(),
                    Func::Abs => x.abs(),
                    Func::Floor => x.floor(),
                    Func::Pow => x.powf_(y()),
                    Func::Min => x.min(y()),
                    Func::Max => x.max(y()),
                    Func::Step => (y() >= x) as u8 as f64,
                    Func::Clamp => x.max(y()).min(z()),
                    Func::Mix => {
                        let a = x;
                        a + (y() - a) * z()
                    }
                    Func::Smoothstep => {
                        let t = ((z() - x) / (y() - x)).clamp(0.0, 1.0);
                        t * t * (3.0 - 2.0 * t)
                    }
                }
            }
        }
    }
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    vars: &'a [&'a str],
    nodes: Vec<Node>,
    path: &'a str,
    depth: usize,
}

impl Parser<'_> {
    fn err(&self, m: &str) -> Diagnostic {
        Diagnostic::error("BAD_EXPRESSION", self.path, format!("{m} at column {}", self.i + 1))
    }
    fn space(&mut self) {
        while self.s.get(self.i).is_some_and(u8::is_ascii_whitespace) {
            self.i += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.space();
        self.s.get(self.i).copied()
    }
    fn push(&mut self, n: Node) -> Result<usize, Diagnostic> {
        if self.nodes.len() >= MAX_NODES {
            return Err(self.err("expression is too large"));
        }
        self.nodes.push(n);
        Ok(self.nodes.len() - 1)
    }
    fn expect(&mut self, c: u8) -> Result<(), Diagnostic> {
        if self.peek() == Some(c) {
            self.i += 1;
            Ok(())
        } else {
            Err(self.err(&format!("expected '{}'", c as char)))
        }
    }
    /// Levels: 0 comparison, 1 sum, 2 product.
    fn binary(&mut self, level: usize) -> Result<usize, Diagnostic> {
        const OPS: [&[u8]; 3] = [b"<>", b"+-", b"*/"];
        if level == 3 {
            return self.unary();
        }
        let mut a = self.binary(level + 1)?;
        while let Some(op) = self.peek().filter(|c| OPS[level].contains(c)) {
            self.i += 1;
            let b = self.binary(level + 1)?;
            a = self.push(Node::Bin(op, a, b))?;
        }
        Ok(a)
    }
    fn unary(&mut self) -> Result<usize, Diagnostic> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(self.err("expression is nested too deeply"));
        }
        let r = if self.peek() == Some(b'-') {
            self.i += 1;
            let a = self.unary()?;
            self.push(Node::Neg(a))
        } else {
            self.atom()
        };
        self.depth -= 1;
        r
    }
    fn atom(&mut self) -> Result<usize, Diagnostic> {
        match self.peek() {
            Some(b'(') => {
                self.i += 1;
                let a = self.binary(0)?;
                self.expect(b')')?;
                Ok(a)
            }
            Some(c) if c.is_ascii_digit() || c == b'.' => {
                let start = self.i;
                while let Some(&c) = self.s.get(self.i) {
                    let exponent_sign = (c == b'+' || c == b'-') && matches!(self.s[self.i - 1], b'e' | b'E');
                    if c.is_ascii_digit() || matches!(c, b'.' | b'e' | b'E') || (exponent_sign && self.i > start) {
                        self.i += 1
                    } else {
                        break;
                    }
                }
                let text = std::str::from_utf8(&self.s[start..self.i]).unwrap();
                let v = text.parse().map_err(|_| self.err("bad number"))?;
                self.push(Node::Const(v))
            }
            Some(c) if c.is_ascii_alphabetic() || c == b'_' => {
                let start = self.i;
                while self.s.get(self.i).is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_') {
                    self.i += 1;
                }
                let name = String::from_utf8_lossy(&self.s[start..self.i]).into_owned();
                if self.peek() != Some(b'(') {
                    return match self.vars.iter().position(|v| *v == name) {
                        Some(k) => self.push(Node::Var(k)),
                        None => Err(self.err(&format!("unknown name '{name}'")).with(self.vars.iter().copied())),
                    };
                }
                let Some(&(_, f, arity)) = FUNCS.iter().find(|f| f.0 == name) else {
                    return Err(self.err(&format!("unknown function '{name}'")).with(FUNCS.iter().map(|f| f.0)));
                };
                self.i += 1;
                let mut args = [0; 3];
                for (k, slot) in args.iter_mut().take(arity).enumerate() {
                    if k > 0 {
                        self.expect(b',')?;
                    }
                    *slot = self.binary(0)?;
                }
                self.expect(b')')?;
                self.push(Node::Call(f, args))
            }
            _ => Err(self.err("expected a value")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ev(s: &str) -> f64 {
        Expr::parse(s, &["u", "t"], "x").unwrap().eval(&[0.25, 2.0])
    }
    #[test]
    fn arithmetic() {
        assert_eq!(ev("1 + 2 * 3 - 4 / 2"), 5.0);
        assert_eq!(ev("-(u + 1) * 2e0"), -2.5);
        assert_eq!(ev("mix(0, 10, u) + clamp(t, 0, 1)"), 3.5);
        assert_eq!(ev("(u < 0.5) * 3 + 1e-1"), 3.1);
    }
    #[test]
    fn rejects_unknown_names_and_deep_nesting() {
        let e = Expr::parse("u + q", &["u"], "x").unwrap_err();
        assert_eq!((e.code, e.alternatives), ("BAD_EXPRESSION", vec!["u".to_string()]));
        assert!(Expr::parse(&"(".repeat(5000), &[], "x").is_err());
        assert!(Expr::parse("1 +", &[], "x").is_err());
    }
}
