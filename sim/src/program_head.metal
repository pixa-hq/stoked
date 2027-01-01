#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)

// ---- What an effect program sees. Meters, seconds, Z up.
// expand: gas created per unit volume per second, 0 on entry to react().
// dye: rides along with the smoke and does nothing by itself. Release it with one kind of smoke, and
// dye / smoke in look() tells that kind apart wherever it drifts. The motion pass and push() see it as 0,
// unless the header sets `marks`.
// age: seconds since the smoke here was let out, averaged; read only. It is kept when the header sets `calms` or
// `spread`, and is 0 otherwise. Like dye, the motion pass and push() see it only with `marks`.
struct Gas {
    float smoke, heat, flame, expand, dye, age;
};
// p: where; v: how fast the gas moves there; time: seconds since the start; dt: step; frame: host frame.
// What broken pieces do there: `solid` is the share of space they fill and `solid_v` how fast they go. `broke` is the
// area torn open per second, and `hit` the energy pieces lose in impacts, in kilowatts; both per cubic meter. `blast`:
// gas let off by charges, per unit volume per second. Add it to `expand`, and give it smoke, heat or both. `crush`: air
// pressed out of broken material as it packs together, per unit volume per second: floors falling on floors. Give off
// dust in proportion. The pieces drive that air out by themselves: added to `expand` it counts twice. Pieces already
// push the gas; a program only has to say what they release. All are 0 in shots without pieces.
struct Point {
    float3 p, v;
    float time, dt, frame;
    float solid, broke, hit;
    float3 solid_v;
    float blast, crush;
};
// One lit speck: ice, grit, a droplet. Used when the header asks for `bits`.
// Set `trail` in fly() and the speck leaves smoke along the way it goes in this step: that many cubic meters, at
// smoke 1, for each meter flown. `dye` is the share of it that is dyed. Both are 0 again in the next step.
struct Bit {
    float3 p, v, color;
    float size, age, life;
    float trail, dye;
}; // color: share of light it reflects; size: radius, meters
// With `"falling": 60000` a program also defines `Loss lose(Parent w, Point at, constant Params &P)`: what everything
// that is there loses, asked for every cell of smoke and for every piece, bit of debris, loose grain and drop that
// moves. `kind` is one of the five below; ask for it first, as the answer for the others is none. `size`: radius,
// meters; `v`: its speed; `wind`: its speed against the air around it, 0 for smoke. `holds`: for smoke, how much is in
// the cell, cubic meters at smoke 1; for the others the cubic meters of matter in it. `smoke`, `dye` (the dyed share),
// `heat`: of smoke only.
struct Parent {
    int kind;
    float size, holds, smoke, dye, heat;
    float3 v, wind;
};
constant int SMOKE = 0, PIECE = 1, DEBRIS = 2, GRAIN = 3, DROP = 4;
// Both in cubic meters at smoke 1 each second. `dust` hangs along the way of a body; smoke has none to give. `grit`
// falls out and goes down as specks that give it back as threads: for smoke `0.5 * w.holds` is half of it, and what
// falls is taken out of the cell. `dye`: the dyed share of what a body gives; `size`: radius of the grains, meters,
// which sets how fast they fall (0.0002: 2.8 m/s, 0.001: 6); `back`: meters over which they give the smoke back.
struct Loss {
    float dust, grit, size, back, dye;
};
struct Look {
    float density;
    float3 glow, color;
}; // extinction per meter, light given off per meter, share of light the smoke scatters

constant float PI = 3.14159265;
