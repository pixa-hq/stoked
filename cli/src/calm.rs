//! Leftover noise of finals, evened out over time. Each frame is freed of noise by itself, and what stays behind differs
//! from frame to frame: slow smoke shimmers. Here every pixel of the effect becomes the mean of itself and the same pixel
//! up to `REACH` frames before and after, each counted by how alike its surroundings are there. What moves is unlike
//! itself a frame later and stays as it was drawn. Footage is never averaged, only what the effect adds and hides.
use rayon::prelude::*;

pub const REACH: i32 = 4;
/// Half the width of the surroundings, pixels.
const AROUND: usize = 3;
/// Mean difference of the surroundings, in steps of 255: how much of it leftover noise makes, and from where on nothing
/// is taken over.
const NOISE: f32 = 4.0;
const OTHER: f32 = 9.0;

/// A finished frame, taken apart: `picture = front + (1 - covers) * (effect + what is behind * (1 - hides))`.
pub struct Drawn {
    pub frame: i32,
    pub picture: Vec<[f32; 3]>,
    pub effect: Vec<[f32; 3]>,
    pub hides: Vec<f32>,
    pub front: Vec<[f32; 3]>,
    pub covers: Vec<f32>,
}
impl Drawn {
    /// About as an eye sees it on a screen, 0 to 255.
    fn seen(&self, exposure: f32) -> Vec<[f32; 4]> {
        let screen = |x: f32| 255.0 * (1.0 - (-exposure * x.max(0.0)).exp()).powf(1.0 / 2.2);
        self.effect
            .par_iter()
            .zip(&self.hides)
            .map(|(e, a)| [screen(e[0]), screen(e[1]), screen(e[2]), 255.0 * a])
            .collect()
    }
}

/// The picture of `me`, calmed by the frames beside it, all of them `w` pixels wide.
pub fn calm(me: &Drawn, beside: &[&Drawn], w: usize, exposure: f32) -> Vec<[f32; 3]> {
    let mine = me.seen(exposure);
    let weights: Vec<Vec<f32>> = beside
        .iter()
        .map(|o| {
            let apart: Vec<f32> = mine
                .par_iter()
                .zip(o.seen(exposure))
                .map(|(a, b)| (0..4).map(|c| (a[c] - b[c]).abs()).fold(0.0, f32::max))
                .collect();
            let late = ((o.frame - me.frame) as f32 / 3.0).powi(2);
            around(&apart, w)
                .into_par_iter()
                .map(|d| if d < OTHER { (-0.5 * ((d / NOISE).powi(2) + late)).exp() } else { 0.0 })
                .collect()
        })
        .collect();
    (0..me.picture.len())
        .into_par_iter()
        .map(|i| {
            let (mut add, mut hides, mut all) = ([0f32; 3], 0f32, 1f32);
            for (o, k) in beside.iter().zip(&weights) {
                let k = k[i];
                for c in 0..3 {
                    add[c] += k * (o.effect[i][c] - me.effect[i][c]);
                }
                hides += k * (o.hides[i] - me.hides[i]);
                all += k;
            }
            let (open, left) = (1.0 - me.covers[i], 1.0 - me.hides[i]);
            // How much more of what lies behind comes through. Where next to nothing does, there is nothing to correct.
            let more = if left > 0.02 { -hides / all / left } else { 0.0 };
            std::array::from_fn(|c| {
                let behind = me.picture[i][c] - me.front[i][c] - open * me.effect[i][c];
                me.picture[i][c] + open * add[c] / all + behind * more
            })
        })
        .collect()
}

/// The mean over a square of pixels around each one.
fn around(v: &[f32], w: usize) -> Vec<f32> {
    let h = v.len() / w;
    // Along the rows, then along the columns.
    let mean = |n: usize, at: &(dyn Fn(usize) -> f32 + Sync)| -> Vec<f32> {
        let near = |i: usize| i.saturating_sub(AROUND)..(i + AROUND + 1).min(n);
        let mut sum: f32 = near(0).map(at).sum();
        (0..n)
            .map(|i| {
                if i > 0 {
                    let (old, new) = (near(i - 1), near(i));
                    sum += (old.end..new.end).map(at).sum::<f32>() - (old.start..new.start).map(at).sum::<f32>();
                }
                sum / near(i).len() as f32
            })
            .collect()
    };
    let rows: Vec<f32> = v.par_chunks(w).flat_map_iter(|r| mean(w, &|x| r[x])).collect();
    let columns: Vec<Vec<f32>> = (0..w).into_par_iter().map(|x| mean(h, &|y| rows[y * w + x])).collect();
    (0..v.len()).into_par_iter().map(|i| columns[i % w][i / w]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    const W: usize = 96;

    fn dice(i: usize, frame: i32, seed: u32) -> f32 {
        let mut h = (i as u32).wrapping_mul(0x9E3779B1) ^ (frame as u32).wrapping_mul(0x85EBCA77) ^ seed;
        for k in [0x2C1B3C6D, 0x297A2D39u32] {
            h = (h ^ (h >> 15)).wrapping_mul(k);
        }
        (h >> 16) as f32 / 65535.0 - 0.5
    }
    /// Half see-through smoke over film with grain. A bright lump crosses it, `speed` pixels a frame.
    fn shot(frame: i32, noise: f32, speed: i32) -> Drawn {
        let at = |i: usize| ((i % W) as i32, (i / W) as i32);
        let lump = |i: usize| {
            let (x, y) = at(i);
            ((x - 48 - speed * frame).pow(2) + (y - 24).pow(2) < 100) as i32 as f32
        };
        let effect: Vec<[f32; 3]> = (0..W * 48).map(|i| [0.2 + 0.4 * lump(i) + noise * dice(i, frame, 1); 3]).collect();
        let hides: Vec<f32> = (0..W * 48).map(|i| 0.5 + 0.4 * lump(i) + noise * dice(i, frame, 2)).collect();
        let picture = (0..W * 48).map(|i| effect[i].map(|e| e + film(i, frame) * (1.0 - hides[i]))).collect();
        Drawn { frame, picture, effect, hides, front: vec![[0.0; 3]; W * 48], covers: vec![0.0; W * 48] }
    }
    fn film(i: usize, frame: i32) -> f32 {
        0.3 + 0.1 * dice(i, frame, 3)
    }
    /// How far a picture is from the same one drawn without noise, on average.
    fn off(p: &[[f32; 3]], clean: &Drawn) -> f32 {
        p.iter().zip(&clean.picture).map(|(a, b)| (a[0] - b[0]).abs()).sum::<f32>() / p.len() as f32
    }
    fn calmed(noise: f32, speed: i32) -> (Vec<[f32; 3]>, Drawn) {
        let all: Vec<Drawn> = (-REACH..=REACH).map(|f| shot(f, noise, speed)).collect();
        let (me, beside): (Vec<&Drawn>, Vec<&Drawn>) = all.iter().partition(|d| d.frame == 0);
        let p = calm(me[0], &beside, W, 1.0);
        (p, shot(0, noise, speed))
    }

    #[test]
    fn noise_goes_and_grain_of_film_stays() {
        // The clean picture holds this frame's grain: if that were averaged too, this would not come close to it.
        let (p, drawn) = calmed(0.03, 0);
        let clean = shot(0, 0.0, 0);
        assert!(
            off(&p, &clean) < 0.5 * off(&drawn.picture, &clean),
            "{} of {}",
            off(&p, &clean),
            off(&drawn.picture, &clean)
        );
        let (p, drawn) = calmed(0.0, 0);
        assert!(off(&p, &drawn) < 1e-6);
    }
    #[test]
    fn what_moves_fast_is_not_smeared() {
        for speed in [3, 12] {
            let (p, drawn) = calmed(0.0, speed);
            let worst = p.iter().zip(&drawn.picture).map(|(a, b)| (a[0] - b[0]).abs()).fold(0.0, f32::max);
            assert!(worst < 0.01, "{speed} pixels a frame: off by {worst}");
        }
    }
    #[test]
    fn the_mean_of_what_is_around() {
        let v: Vec<f32> = (0..60).map(|i| (i * i % 17) as f32).collect();
        let slow = |i: usize| {
            let (x, y) = (i % 10, i / 10);
            let all: Vec<f32> = (0..60)
                .filter(|j: &usize| (j % 10).abs_diff(x) <= AROUND && (j / 10).abs_diff(y) <= AROUND)
                .map(|j| v[j])
                .collect();
            all.iter().sum::<f32>() / all.len() as f32
        };
        assert!(around(&v, 10).iter().enumerate().all(|(i, a)| (a - slow(i)).abs() < 1e-3));
    }
}
