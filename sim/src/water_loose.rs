//! What a picture shows of the water beside its surface: drops in the air, the mist they are together, and wet places.
//! All of it is worked out on the GPU, and mist and wet places stay there for the renderer. Only the drops come over.
use crate::{
    detail::Laid,
    gas_gpu::copied,
    water::{Buffer, Size, Soaked, Water, White, b, val},
};
use half::f16;
use objc2::rc::autoreleasepool;
use rayon::prelude::*;
use std::sync::Arc;
use stoked_core::Diagnostic;

/// Buffers for pictures: one that nobody reads any more is written again. Several pictures are drawn at a time.
#[derive(Default)]
struct Lent(Vec<(Buffer, Arc<()>)>);
impl Lent {
    fn free(&mut self, make: impl FnOnce() -> Result<Buffer, Diagnostic>) -> Result<(Buffer, Arc<()>), Diagnostic> {
        if let Some(x) = self.0.iter().find(|x| Arc::strong_count(&x.1) == 1) {
            return Ok(x.clone());
        }
        self.0.push((make()?, Default::default()));
        Ok(self.0[self.0.len() - 1].clone())
    }
}
/// `list` has room for as many drops as `room` says.
#[derive(Default)]
pub(crate) struct Loose {
    list: Option<Buffer>,
    room: usize,
    sum: Option<Buffer>,
    mist: Lent,
    wet: Lent,
    tint: Option<([u8; 4], Buffer)>,
}

impl Water {
    /// Drops in the air, not under water, in an order that is the same in every run.
    pub fn flying(&self) -> Result<Vec<White>, Diagnostic> {
        self.fly(None).map(|x| x.0)
    }
    /// The same, and what they are together: how much light a meter of each cell takes when one drop takes `each`, and
    /// its color, which is `tint` everywhere.
    pub fn spray(&self, each: f32, tint: [u8; 4]) -> Result<(Vec<White>, Laid<[f16; 4]>, Laid<[u8; 4]>), Diagnostic> {
        let (drops, mist) = self.fly(Some(each))?;
        let n = self.grid.cells();
        let mut loose = self.loose.borrow_mut();
        if loose.tint.as_ref().is_none_or(|t| t.0 != tint) {
            let all = self.buffer(n * 4)?;
            autoreleasepool(|_| {
                self.encode(|enc| self.run(enc, "paint", Size::Threads([n, 1, 1]), &[val(&tint), b(&all)]))
            })?;
            loose.tint = Some((tint, all));
        }
        // Never written again, so any number of pictures may read it.
        let color = Laid::lent(n, loose.tint.as_ref().expect("made above").1.clone(), Default::default());
        Ok((drops, mist.expect("asked for"), color))
    }
    fn fly(&self, each: Option<f32>) -> Result<(Vec<White>, Option<Laid<[f16; 4]>>), Diagnostic> {
        let mut loose = self.loose.borrow_mut();
        let loose = &mut *loose;
        let n = self.grid.cells();
        if loose.list.is_none() || loose.room < self.whites {
            loose.room = self.whites * 3 / 2;
            loose.list = Some(self.buffer(loose.room * size_of::<White>())?);
        }
        if each.is_some() && loose.sum.is_none() {
            loose.sum = Some(self.buffer(n * 4)?);
        }
        let mist = each.map(|_| loose.mist.free(|| self.buffer(n * 8))).transpose()?;
        let (list, made, sea, adds) =
            (loose.list.as_ref().expect("made above"), self.buffer(4)?, self.sea(0.0), each.is_some() as u32);
        let sum = loose.sum.as_ref().unwrap_or(&made);
        autoreleasepool(|_| {
            self.encode(|enc| {
                self.run(enc, "clear_counts", Size::Threads([1, 1, 1]), &[b(&made)]);
                if each.is_some() {
                    self.run(enc, "clear_counts", Size::Threads([n, 1, 1]), &[b(sum)]);
                }
                if self.whites > 0 {
                    self.run(
                        enc,
                        "fly",
                        Size::Threads([self.whites, 1, 1]),
                        &[val(&sea), b(&self.white[0]), b(&self.rho), b(list), b(&made), b(sum), val(&adds)],
                    );
                }
                if let (Some(each), Some((to, _))) = (&each, &mist) {
                    self.run(enc, "mist", Size::Threads([n, 1, 1]), &[val(each), b(sum), b(to)]);
                }
            })
        })?;
        // SAFETY: the GPU is done with both, and it counted what it wrote.
        let mut drops: Vec<White> = unsafe {
            let k = copied::<u32>(&made, 1)[0] as usize;
            copied(list, k)
        };
        drops.par_sort_unstable_by_key(|w| (w.id, w.x.map(f32::to_bits)));
        Ok((drops, mist.map(|(to, lent)| Laid::lent(n, to, lent))))
    }
    /// How wet the solids are now, if `dries` asked for it: they dry evenly over that time after water last touched
    /// them.
    pub fn soaked(&self, keeps: [f64; 3]) -> Result<Option<Soaked>, Diagnostic> {
        let Some(since) = &self.soaked else { return Ok(None) };
        let (n, when) = (self.grid.cells(), [self.time as f32, self.settings.dries as f32]);
        let (to, lent) = self.loose.borrow_mut().wet.free(|| self.buffer(n))?;
        autoreleasepool(|_| {
            self.encode(|enc| self.run(enc, "dry", Size::Threads([n, 1, 1]), &[val(&when), b(since), b(&to)]))
        })?;
        Ok(Some(Soaked { grid: self.grid, keeps, cells: Laid::lent(n, to, lent) }))
    }
}
