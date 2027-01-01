#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)

// ---- What a grains program sees. Meters, seconds, Z up.
struct Gas {
    float smoke, heat, flame, expand, dye;
};
struct Bit {
    float3 p, v, color;
    float size, age, life;
};
// p: where; v: how fast. bond: how strong it holds to its neighbors, times its material's `bond`. dense: 1 where
// packed, near 0 when alone. kind: which source it came from, counted in the order of their names. id: its own number,
// for chance(). Set `gone` to take it away.
struct Grain {
    float3 p, v;
    float bond, dense;
    uint kind, id;
    bool gone;
};
// time: seconds since the start; dt: step; frame: host frame; wall: distance to the nearest solid thing, up to three
// nodes, then very large.
struct Point {
    float3 p, v;
    float time, dt, frame, wall;
};
