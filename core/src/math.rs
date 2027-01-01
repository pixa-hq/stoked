//! Sines, powers and the like that give the same bits on every system. The standard ones ask the C library of the
//! machine, and that differs: the same fall of 6220 pieces lay elsewhere after 50 frames on Ubuntu 22 and 24, with the
//! same card and program (29 December 2026). These are plain Rust. Solvers and rigs use them throughout: `x.sin_()` in
//! place of `x.sin()`; a test below finds what slips back. The basic sums, `sqrt` and `mul_add` are exact by the
//! standard.
/// `x.floor()` without a call: a processor of the first 64-bit kind has no instruction for it, and this runs for every
/// point that has a share in a grid. Next to 2^52 there are no fractions left, so going there and back rounds to a
/// whole number. True for every number; only the sign of a zero may differ.
#[inline(always)]
pub fn low(x: f64) -> f64 {
    const WHOLE: f64 = (1u64 << 52) as f64;
    let far = WHOLE.copysign(x);
    let near = (x + far) - far;
    let down = if near > x { near - 1.0 } else { near };
    if x.abs() < WHOLE { down } else { x }
}
/// `low` for each of three.
#[inline(always)]
pub fn low3(x: glam::DVec3) -> glam::DVec3 {
    glam::DVec3::new(low(x.x), low(x.y), low(x.z))
}
/// The functions, each named after the standard one with `_` at the end.
pub trait Same: Copy {
    fn sin_(self) -> Self;
    fn cos_(self) -> Self;
    fn tan_(self) -> Self;
    fn sin_cos_(self) -> (Self, Self);
    fn asin_(self) -> Self;
    fn acos_(self) -> Self;
    fn atan_(self) -> Self;
    fn atan2_(self, x: Self) -> Self;
    fn sinh_(self) -> Self;
    fn cosh_(self) -> Self;
    fn tanh_(self) -> Self;
    fn asinh_(self) -> Self;
    fn exp_(self) -> Self;
    fn exp2_(self) -> Self;
    fn exp_m1_(self) -> Self;
    fn ln_(self) -> Self;
    fn ln_1p_(self) -> Self;
    fn log2_(self) -> Self;
    fn log10_(self) -> Self;
    fn powf_(self, y: Self) -> Self;
    fn powi_(self, n: i32) -> Self;
    fn cbrt_(self) -> Self;
    fn hypot_(self, y: Self) -> Self;
}
macro_rules! same { ($t:ty, $($name:ident = $f:ident),*; $sincos:ident, $atan2:ident, $pow:ident, $hypot:ident) => { impl Same for $t {
    $(#[inline] fn $name(self) -> Self { libm::$f(self) })*
    #[inline] fn sin_cos_(self) -> (Self, Self) { libm::$sincos(self) }
    #[inline] fn atan2_(self, x: Self) -> Self { libm::$atan2(self, x) }
    #[inline] fn powf_(self, y: Self) -> Self { libm::$pow(self, y) }
    #[inline] fn hypot_(self, y: Self) -> Self { libm::$hypot(self, y) }
    /// By squaring, always in the same order: for the standard one the compiler may choose.
    #[inline] fn powi_(self, n: i32) -> Self {
        let (mut all, mut x, mut left) = (1.0, self, n.unsigned_abs());
        loop { if left & 1 == 1 { all *= x; } left >>= 1; if left == 0 { break; } x *= x; }
        if n < 0 { 1.0 / all } else { all }
    }
} } }
same!(f64, sin_ = sin, cos_ = cos, tan_ = tan, asin_ = asin, acos_ = acos, atan_ = atan, sinh_ = sinh, cosh_ = cosh, tanh_ = tanh, asinh_ = asinh, exp_ = exp, exp2_ = exp2, exp_m1_ = expm1, ln_ = log, ln_1p_ = log1p, log2_ = log2, log10_ = log10, cbrt_ = cbrt; sincos, atan2, pow, hypot);
same!(f32, sin_ = sinf, cos_ = cosf, tan_ = tanf, asin_ = asinf, acos_ = acosf, atan_ = atanf, sinh_ = sinhf, cosh_ = coshf, tanh_ = tanhf, asinh_ = asinhf, exp_ = expf, exp2_ = exp2f, exp_m1_ = expm1f, ln_ = logf, ln_1p_ = log1pf, log2_ = log2f, log10_ = log10f, cbrt_ = cbrtf; sincosf, atan2f, powf, hypotf);

#[cfg(test)]
mod tests {
    use super::*;
    const NAMES: [&str; 25] = [
        "sin", "cos", "tan", "sin_cos", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "exp", "exp2",
        "exp_m1", "ln", "ln_1p", "log", "log2", "log10", "powf", "powi", "cbrt", "hypot", "asinh", "acosh",
    ];
    /// The system's functions must not creep back into what falls, flows and breaks.
    #[test]
    fn no_solver_asks_the_system() {
        fn files(d: &std::path::Path, all: &mut Vec<std::path::PathBuf>) {
            for f in std::fs::read_dir(d).unwrap() {
                let f = f.unwrap().path();
                if f.is_dir() {
                    files(&f, all)
                } else if f.extension().is_some_and(|e| e == "rs") {
                    all.push(f)
                }
            }
        }
        let (mut all, mut found) = (vec![], vec![]);
        for part in ["core", "sim", "rigs"] {
            files(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(part).join("src"), &mut all);
        }
        assert!(all.len() > 20, "{} files", all.len());
        for f in all.iter().filter(|f| !f.ends_with("math.rs")) {
            for (i, l) in std::fs::read_to_string(f).unwrap().lines().enumerate() {
                for n in NAMES {
                    if [format!(".{n}("), format!("f64::{n}"), format!("f32::{n}")].iter().any(|x| {
                        l.match_indices(x.as_str())
                            .any(|(at, x)| !l[at + x.len()..].starts_with(|c: char| c == '_' || c.is_alphanumeric()))
                    }) {
                        found.push(format!("{}:{}: {n}", f.display(), i + 1));
                    }
                }
            }
        }
        assert!(found.is_empty(), "use the functions of stoked_core::math, with a _ at the end:\n{}", found.join("\n"));
    }
    #[test]
    fn low_is_the_floor() {
        let edges = [
            0.0,
            -0.0,
            0.5,
            1.0,
            1.0 - f64::EPSILON / 2.0,
            1e-300,
            5e-324,
            4503599627370495.5,
            4503599627370496.0,
            2251799813685248.5,
            2251799813685247.5,
            9007199254740993.0,
            1e300,
            f64::INFINITY,
        ];
        for x in edges
            .into_iter()
            .chain((0..20_000).map(|i| (crate::rng::uniform(i, "low") - 0.5) * 10f64.powi_(i as i32 % 20)))
            .flat_map(|x| [x, -x])
        {
            assert!(low(x) == x.floor(), "{x}: {} for {}", low(x), x.floor());
        }
        assert!(low(f64::NAN).is_nan());
    }
    #[test]
    fn they_are_right() {
        let near = |a: f64, b: f64, what: &str, x: f64| {
            assert!((a - b).abs() <= 4.0 * f64::EPSILON * b.abs().max(f64::MIN_POSITIVE), "{what}({x}): {a} for {b}")
        };
        for i in 0..20_000 {
            let x = (crate::rng::uniform(i, "same") - 0.5) * 40.0;
            let p = x.abs() + 1e-3;
            near(x.sin_(), x.sin(), "sin", x);
            near(x.cos_(), x.cos(), "cos", x);
            near(x.exp_(), x.exp(), "exp", x);
            near(p.ln_(), p.ln(), "ln", p);
            near(p.powf_(x), p.powf(x), "powf", p);
            near(p.cbrt_(), p.cbrt(), "cbrt", p);
            near(x.atan2_(p), x.atan2(p), "atan2", x);
            near(x.hypot_(p), x.hypot(p), "hypot", x);
            near(x.powi_(3), x * x * x, "powi", x);
            near(x.powi_(-2), 1.0 / (x * x), "powi", x);
            near(x.cosh_(), x.cosh(), "cosh", x);
            near(p.log2_(), p.log2(), "log2", p);
        }
    }
    /// Written down on one machine, and true on all of them.
    #[test]
    fn the_same_bits_everywhere() {
        let mut h = blake3::Hasher::new();
        for i in 0..20_000 {
            let x = (crate::rng::uniform(i, "same") - 0.5) * 40.0;
            let (p, s) = (x.abs() + 1e-3, x / 20.01);
            let (a, b) = x.sin_cos_();
            let q = glam::DQuat::from_axis_angle(glam::DVec3::new(s, a, 1.0).normalize(), x);
            for y in [
                a,
                b,
                x.sin_(),
                x.cos_(),
                x.tan_(),
                s.asin_(),
                s.acos_(),
                x.atan_(),
                x.atan2_(p),
                x.sinh_(),
                x.cosh_(),
                x.tanh_(),
                x.exp_(),
                x.exp2_(),
                x.exp_m1_(),
                p.ln_(),
                p.ln_1p_(),
                p.log2_(),
                p.log10_(),
                p.powf_(s),
                x.powi_(5),
                x.powi_(-3),
                x.cbrt_(),
                x.hypot_(s),
                q.x,
                q.y,
                q.z,
                q.w,
                q.to_scaled_axis().x,
            ] {
                h.update(&y.to_bits().to_le_bytes());
            }
            let (x, p, s) = (x as f32, p as f32, s as f32);
            for y in [
                x.sin_(),
                x.cos_(),
                x.tan_(),
                s.asin_(),
                s.acos_(),
                x.atan2_(p),
                x.exp_(),
                p.ln_(),
                p.log2_(),
                p.powf_(s),
                x.powi_(5),
                x.cbrt_(),
                x.hypot_(s),
            ] {
                h.update(&y.to_bits().to_le_bytes());
            }
        }
        assert_eq!(&h.finalize().to_hex()[..16], "b55938c2c26cfc27");
    }
}
