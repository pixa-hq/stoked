#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)

// ---- What a water program sees. Meters, seconds, Z up.
// p: where; v: how fast the water moves there; time: seconds since the start; dt: step; frame: host frame.
// water: how full of water it is there, 0 to 1; wall: meters to the nearest solid, up to four cells.
//   bool fill(thread float3 &v, Point at, constant Params &P)   true where water stands at the start; v: its speed
//   bool pour(thread float3 &v, Point at, constant Params &P)   true where water keeps coming in, at speed v
//   void push(thread float3 &v, Point at, constant Params &P)   changes the speed of the water: v += dt * force
struct Point {
    float3 p, v;
    float time, dt, frame;
    float water, wall;
};
// Only so that the tools shared with gas programs compile.
struct Gas {
    float smoke, heat, flame, expand, dye;
};
struct Bit {
    float3 p, v, color;
    float size, age, life;
};
