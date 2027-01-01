//! Grains as others see them. The solver's own arrays stay in the GPU's memory: if the processor looked into them after
//! every frame, each page would go down and up again.
use crate::{
    grains::{FREE, Grain, Grains, SOURCE},
    heap::Kit,
    mesher::read,
};
use rayon::prelude::*;
use stoked_core::Diagnostic;

/// Matches `Ask` in told.metal.
#[repr(C)]
#[derive(Clone, Copy)]
struct Ask {
    count: u32,
    made: u32,
    now: u32,
    block: u32,
}
/// Matches `Told`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Told {
    x: [f32; 3],
    id: u32,
    v: [f32; 3],
    kind: u32,
    dense: f32,
    harm: f32,
}
/// Grains as they came down. Another thread may make the rest of it.
pub struct News {
    all: Vec<Told>,
    min: stoked_core::DVec3,
    cell: f64,
}
impl News {
    pub fn len(&self) -> usize {
        self.all.len()
    }
    pub fn is_empty(&self) -> bool {
        self.all.is_empty()
    }
    pub fn grains(&self) -> Vec<Grain> {
        let (o, h) = (self.min, self.cell);
        self.all
            .par_iter()
            .map(|t| Grain {
                p: [0, 1, 2].map(|a| (o[a] + t.x[a] as f64 * h) as f32),
                v: t.v,
                id: t.id,
                kind: t.kind & 0xffff,
                dense: t.dense,
                harm: t.harm,
                free: t.kind & FREE != 0,
            })
            .collect()
    }
}

/// Kernels with the solver's own words for what they read.
pub(crate) fn with_words(source: &str) -> String {
    let words = ["Spot", "Motion", "State", "Trait"]
        .map(|name| {
            let from = &SOURCE[SOURCE
                .find(&format!("struct {name} {{"))
                .unwrap_or_else(|| panic!("grains.metal has no struct {name}, which told.metal reads"))..];
            &from[..from.find("};").expect("its end") + 2]
        })
        .join("\n");
    source.replacen("using namespace metal;", &format!("using namespace metal;\n{words}"), 1)
}

impl Grains {
    /// Every grain that is out and still here, in the order they came: what `grains` gives, to the last bit.
    pub fn told(&self) -> Result<News, Diagnostic> {
        let news = |all| Ok(News { all, min: self.settings.min, cell: self.settings.cell });
        static KIT: std::sync::OnceLock<Result<Kit, Diagnostic>> = std::sync::OnceLock::new();
        let kit = KIT
            .get_or_init(|| {
                Kit::new(
                    &with_words(include_str!("told.metal")),
                    &["clear_ids", "find_ids", "count_ids", "tell_grains"],
                )
            })
            .as_ref()
            .map_err(Clone::clone)?;
        let (n, made) = (self.len(), self.made as usize);
        if n == 0 || made == 0 {
            return news(vec![]);
        }
        const BLOCK: usize = 256;
        let blocks = made.div_ceil(BLOCK);
        let a = Ask { count: n as u32, made: made as u32, now: self.bed.step + 1, block: BLOCK as u32 };
        let [spot, motion, state, traits] = ["spot", "motion", "state", "trait"].map(|k| self.part(k));
        let (at, count) = (kit.private(made * 4)?, kit.buffer(blocks * 4)?);
        kit.run(&a, &[(0, made, &[&at]), (1, n, &[spot, traits, &at]), (2, blocks, &[&at, &count])])?;
        let mut first: Vec<u32> = read(&count, blocks);
        let mut all = 0;
        for c in &mut first {
            let own = *c;
            *c = all;
            all += own;
        }
        let (first, out) = (kit.upload(&first)?, kit.buffer(all as usize * size_of::<Told>())?);
        kit.run(&a, &[(3, blocks, &[spot, motion, state, traits, &at, &first, &out])])?;
        news(read(&out, all as usize))
    }
}
