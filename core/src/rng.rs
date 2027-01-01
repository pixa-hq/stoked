//! Stateless random streams. A value depends only on the shot seed, the
//! persistent emitter ID, the birth ordinal and the attribute name, so editing
//! one attribute or removing one particle never perturbs another.

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Unrelated bits for every number.
pub fn scramble(i: u64) -> u64 {
    mix(i)
}

/// A number for a name, the same on every machine and in every version.
/// Loops ask for the same few names again and again, and hashing one takes far longer than all the rest: each thread
/// keeps the last ones of up to 15 letters.
pub fn hash_name(name: &str) -> u64 {
    let anew = || u64::from_le_bytes(blake3::hash(name.as_bytes()).as_bytes()[..8].try_into().unwrap());
    if name.len() > 15 {
        return anew();
    }
    // The letters and how many they are, as one number: no two names share it.
    let mut key = [0u8; 16];
    key[..name.len()].copy_from_slice(name.as_bytes());
    key[15] = name.len() as u8 + 1;
    let key = u128::from_le_bytes(key);
    thread_local! { static KEPT: [std::cell::Cell<(u128, u64)>; 64] = const { [const { std::cell::Cell::new((0, 0)) }; 64] }; }
    KEPT.with(|kept| {
        let at = &kept[(mix(key as u64 ^ (key >> 64) as u64) & 63) as usize];
        let (k, h) = at.get();
        if k == key {
            return h;
        }
        let h = anew();
        at.set((key, h));
        h
    })
}

/// The particles of one emitter.
#[derive(Clone, Copy, Debug)]
pub struct Stream {
    key: u64,
}

impl Stream {
    /// The stream of the emitter with this name, in a shot with this seed.
    pub fn new(seed: u64, emitter: &str) -> Self {
        Self { key: mix(mix(seed) ^ hash_name(emitter)) }
    }
    /// Stable particle ID for a birth ordinal.
    pub fn id(&self, ordinal: u64) -> u64 {
        mix(self.key ^ mix(ordinal))
    }
}

/// Raw bits for a named attribute of one particle.
pub fn bits(id: u64, attribute: &str) -> u64 {
    mix(id ^ hash_name(attribute))
}
/// `uniform` for loops: hash the name once with `hash_name`, outside.
#[inline]
pub fn uniform_by(id: u64, name: u64) -> f64 {
    (mix(id ^ name) >> 11) as f64 / (1u64 << 53) as f64
}
/// Uniform in `[0, 1)`.
pub fn uniform(id: u64, attribute: &str) -> f64 {
    (bits(id, attribute) >> 11) as f64 / (1u64 << 53) as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    /// What a thread keeps of a name is what the name gives anew, also when hundreds of names push each other out.
    #[test]
    fn kept_names_are_the_same_numbers() {
        let mut names: Vec<String> =
            (0..500).map(|i| format!("{}{i}", ["", "x", "speed", "a name longer than kept"][i % 4])).collect();
        names.extend(["", "x", "x\0", "fifteen letters", "sixteen letters!"].map(String::from));
        for _ in 0..3 {
            for n in &names {
                assert_eq!(
                    hash_name(n),
                    u64::from_le_bytes(blake3::hash(n.as_bytes()).as_bytes()[..8].try_into().unwrap()),
                    "{n:?}"
                );
                assert_eq!(hash_name(n), hash_name(n));
            }
        }
    }
    #[test]
    fn streams_are_uniform_and_independent() {
        let s = Stream::new(712, "sparks");
        let n = 100_000u64;
        let (mut ma, mut mb, mut cov) = (0.0, 0.0, 0.0);
        for i in 0..n {
            let (a, b) = (uniform(s.id(i), "speed"), uniform(s.id(i), "life"));
            ma += a;
            mb += b;
            cov += (a - 0.5) * (b - 0.5);
        }
        let n = n as f64;
        assert!((ma / n - 0.5).abs() < 0.005 && (mb / n - 0.5).abs() < 0.005);
        assert!((cov / n).abs() < 0.002);
    }
    #[test]
    fn ids_are_distinct() {
        let s = Stream::new(1, "a");
        let ids: std::collections::HashSet<_> = (0..100_000).map(|i| s.id(i)).collect();
        assert_eq!(ids.len(), 100_000);
    }
}
