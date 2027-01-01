# Credits: methods and measurements

The published methods Stoked uses, and the measurements it is checked against.

**Rigid pieces** (`sim/src/rigid.metal`, `solid.rs`, `blows.rs`)
- Giles, Diaz, Yuksel: Augmented Vertex Block Descent, SIGGRAPH 2025. How bodies move and touch.
- Notay 2000, flexible conjugate gradients; Ogita, Rump, Oishi 2005, exact sums. In the stress solve.
- Bond's law of grinding: how much energy turns a piece to rubble.

**Cloth and soft solids** (`sim/src/soft.metal`, `rigs/src/soft.rs`)
- Chen et al.: Offset Geometric Contact, SIGGRAPH 2025. The idea behind the planes that keep layers apart.
- Smith et al. 2018, stable neo-Hookean solids.
- Boubekeur and Alexa 2008, Phong tessellation. For what rides on simulated cloth.

**Gas** (`sim/src/gas.metal`, `detail.metal`)
- Boris and Book 1973, Zalesak 1979, flux-corrected transport. Smoke that is neither made nor lost.
- Kim et al. 2008, wavelet turbulence: how added swirls are renewed.
- Deardorff 1980: eddies too small for the grid, carried along.

**Water** (`sim/src/water.metal`, `sheet.metal`)
- Yu and Turk 2013: a surface from stretched blobs.
- Weta 2022, guided bubbles and wet foam: when air enters water.
- Chen and Noelle 2017, thin water over steps in the ground; Chow 1959, Elder 1959, Hager 1991, open channels.

**Grains** (`sim/src/grains.metal`)
- The material point method with MLS-MPM transfers.
- Kok et al. 2012: how fast grains leave where a blow splashes them out.

**Light** (`render/src/trace.metal`, `smoke_followed.metal`)
- Koerner et al. 2014, flux-limited diffusion in smoke.
- van de Hulst: how bright a thick cloud looks.
- Estevez and Kulla 2017, with the masking term of Neubelt and Pettineo, sheen of cloth; Kulla and Conty 2017, light in snow.

**Measurements that tests or settings are held against**
- Martin and Moyce 1952, a breaking dam; Ritter 1892, a dam break on dry ground.
- Lube et al. 2004, falling columns of sand.
- Abele and Gow 1975, Jamieson and Johnston 1990, snow under load.
- Kimura and Inoue 2022, US Bureau of Standards 1933, grinding sparks.

The films that shots follow, with makers and licenses, are named in `footage.json` in each shot's folder.
