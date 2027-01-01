#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
// How far places are from the surface of a body that lies: a cube of them for each patch of a field. shape.rs says
// which faces are near each column of places.
#pragma METAL fp contract(off)
struct Ask {
    uint side;
    float gap, band;
    uint pad;
}; // places along a cube, how far apart, and beyond which it is all the same
struct Corner {
    packed_float3 x, rest;
}; // a point, and what is left of it beyond a float
static float3 closest(float3 p, float3 a, float3 b,
                      float3 c) { // Ericson, Real-Time Collision Detection, 5.1.5, as in grains.rs
    float3 ab = b - a, ac = c - a, ap = p - a;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0 && d2 <= 0) return a;
    float3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0 && d4 <= d3) return b;
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) return a + ab * (d1 / (d1 - d3));
    float3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0 && d5 <= d6) return c;
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) return a + ac * (d2 / (d2 - d6));
    float va = d3 * d6 - d5 * d4;
    if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    float k = 1.0f / (va + vb + vc);
    return a + ab * (vb * k) + ac * (vc * k);
}
/// Counted from the cube's own corner, so that little is lost far from the middle of the world.
static float3 from_(Corner c, Corner o) { return (float3(c.x) - float3(o.x)) + (float3(c.rest) - float3(o.rest)); }
kernel void far_from(constant Ask &a [[buffer(0)]], device const Corner *points [[buffer(1)]],
                     device const uint *faces [[buffer(2)]], device const uint *start [[buffer(3)]],
                     device const uint *list [[buffer(4)]], device const Corner *cubes [[buffer(5)]],
                     device const uint *bins [[buffer(6)]], device float *out [[buffer(7)]],
                     uint i [[thread_position_in_grid]]) {
    uint S = a.side, cube = i / (S * S * S), in = i % (S * S * S), column = in % (S * S);
    float3 p = float3(uint3(in % S, column / S, in / (S * S))) * a.gap;
    Corner o = cubes[cube];
    uint bin = bins[cube * S * S + column];
    float best = a.band * a.band;
    for (uint k = start[bin]; k < start[bin + 1]; k++) {
        uint t = list[k] * 3;
        uint3 f = uint3(faces[t], faces[t + 1], faces[t + 2]);
        float3 d = p - closest(p, from_(points[f.x], o), from_(points[f.y], o), from_(points[f.z], o));
        float q = dot(d, d);
        if (q < best) best = q;
    }
    out[i] = min(sqrt(best), a.band);
}
