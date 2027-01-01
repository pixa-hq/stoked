//! Loops over long rows of numbers, several numbers at once where the processor can.
//! A program for every 64-bit PC may count on two at a time only, but nearly all PCs since 2013 do four (AVX2). `wide!`
//! compiles a function for both and asks the processor which to take. Apple's and other ARM processors have one form
//! for all, and the function is compiled once. The answer has the same bits in either form: each number goes through
//! the same sums in the same order. Rust never joins a product and a sum into one rounding by itself.

/// Defines a function that runs in its wide form where the processor has it: `wide! { fn name(a: &mut [f64], b: &[f64])
/// { plain loops } }`. What it calls has to be `#[inline(always)]` to become wide with it. Asking costs next to
/// nothing, but the function is not laid into its caller: give it whole loops, not single numbers.
#[macro_export]
macro_rules! wide {
    ($(#[$about:meta])* $seen:vis fn $name:ident($($a:ident: $t:ty),* $(,)?) $(-> $r:ty)? $body:block) => {
        $(#[$about])* $seen fn $name($($a: $t),*) $(-> $r)? {
            #[inline(always)] fn plain($($a: $t),*) $(-> $r)? $body
            #[cfg(target_arch = "x86_64")] {
                #[target_feature(enable = "avx2")] fn four($($a: $t),*) $(-> $r)? { plain($($a),*) }
                // SAFETY: the processor has just said that it can.
                if std::arch::is_x86_feature_detected!("avx2") { return unsafe { four($($a),*) }; }
            }
            plain($($a),*)
        }
    };
}

/// Adds N rows to `sum`, each times its factor: the first row first, as if one after the other, but `sum` is fetched
/// and put back only once. The rows stand `n` apart in `rows`, and are read from place `from` on.
#[inline(always)]
pub fn add_rows<const N: usize>(sum: &mut [f64], rows: &[f64], n: usize, from: usize, times: &[f64; N]) {
    let len = sum.len();
    let mut row = [&rows[..0]; N];
    for k in 0..N {
        row[k] = &rows[k * n + from..][..len];
    }
    let chunks = len / 4;
    for b in 0..chunks {
        let c = b * 4;
        let (mut s0, mut s1, mut s2, mut s3) = (sum[c], sum[c + 1], sum[c + 2], sum[c + 3]);
        for k in 0..N {
            let t = times[k];
            let r = row[k];
            s0 += r[c] * t;
            s1 += r[c + 1] * t;
            s2 += r[c + 2] * t;
            s3 += r[c + 3] * t;
        }
        sum[c] = s0;
        sum[c + 1] = s1;
        sum[c + 2] = s2;
        sum[c + 3] = s3;
    }
    for c in chunks * 4..len {
        let mut s = sum[c];
        for k in 0..N {
            s += row[k][c] * times[k];
        }
        sum[c] = s;
    }
}

#[cfg(test)]
mod tests {
    wide! { fn both(sum: &mut [f64], rows: &[f64], n: usize, times: &[f64; 3]) { super::add_rows(sum, rows, n, 2, times); } }
    #[test]
    fn wide_and_one_by_one_give_the_same_bits() {
        for n in [0usize, 1, 3, 4, 7, 64, 101] {
            let rows: Vec<f64> =
                (0..3 * (n as u64 + 2)).map(|i| crate::rng::uniform(i, "wide") * 1e3 - 500.0).collect();
            let times = [0.1, -3.7, 1e-9];
            let mut one: Vec<f64> = (0..n).map(|i| 1.0 / (i as f64 + 3.0)).collect();
            let mut all = one.clone();
            for (r, t) in rows.chunks(n + 2).zip(times) {
                for (s, x) in one.iter_mut().zip(&r[2..]) {
                    *s += x * t;
                }
            }
            both(&mut all, &rows, n + 2, &times);
            assert!(one.iter().zip(&all).all(|(a, b)| a.to_bits() == b.to_bits()), "{n} numbers");
        }
    }
}
