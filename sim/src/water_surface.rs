//! The water's surface as a mesh (see `mesher`), with the white of the bubbles in it and of the foam that floats there.
use crate::{
    mesher::{Field, Mesh, Mesher, read},
    water::Water,
};
use std::borrow::Cow;
use stoked_core::Diagnostic;

/// Meters. Triangles face out of the water.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Surface {
    pub points: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    /// Share of the surface that is white, 0 to 1.
    pub foam: Vec<f32>,
    pub triangles: Vec<[u32; 3]>,
    /// GPU seconds spent on the shape.
    pub seconds: f64,
}

/// A surface to be drawn: on the GPU where it was made, or here.
pub enum Drawn {
    /// Five floats a point beside its place: normal, foam, meters down to the ground (0: not known).
    Card(Mesh),
    Here(Surface),
}
impl Drawn {
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Card(m) => m.count[1] == 0,
            Self::Here(s) => s.triangles.is_empty(),
        }
    }
    /// For files and tests: brings it over if need be.
    pub fn here(&self) -> Cow<'_, Surface> {
        match self {
            Self::Here(s) => Cow::Borrowed(s),
            Self::Card(m) => {
                let more: Vec<[f32; 5]> = read(&m.normals, m.count[0]);
                Cow::Owned(Surface {
                    points: read(&m.points, m.count[0]),
                    normals: more.iter().map(|x| [x[0], x[1], x[2]]).collect(),
                    foam: more.iter().map(|x| x[3]).collect(),
                    triangles: read(&m.triangles, m.count[1]),
                    seconds: m.seconds,
                })
            }
        }
    }
}

impl Water {
    /// `ratio`: how many times finer than the water's own grid. `foam`: how white a given amount of foam looks.
    pub fn surface(&self, ratio: usize, smooth: usize, foam: f64) -> Result<Surface, Diagnostic> {
        Ok(self.skin(ratio, smooth, foam)?.here().into_owned())
    }
    /// The same, left on the GPU.
    pub fn skin(&self, ratio: usize, smooth: usize, foam: f64) -> Result<Drawn, Diagnostic> {
        let shaped = self.shape(ratio, 0.16, smooth)?;
        if self.mesher.borrow().is_none() {
            *self.mesher.borrow_mut() = Some(Mesher::new(&self.device, &self.queue)?);
        }
        let (mesher, skin) = (self.mesher.borrow(), self.skin.borrow());
        let (mesher, skin) = (mesher.as_ref().expect("made above"), skin.as_ref().expect("shaped above"));
        let field = Field {
            values: &skin.a,
            corners: self.grid.n.map(|x| x * ratio + 1),
            h: self.grid.h / ratio as f64,
            origin: self.grid.origin,
        };
        let (mut mesh, places) = mesher.mesh(&field, 5)?;
        mesh.seconds += shaped + self.whiten(skin, &mesh, &places, foam)?;
        Ok(Drawn::Card(mesh))
    }
}
