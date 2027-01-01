#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
// The sums are the processor's (`Bins::full` in rigs/src/heap.rs) to the last bit: the same order, and nothing is
// fused.
#pragma METAL fp contract(off)

// Grains sorted by bins one gap wide. n: bins, then how many places are asked for; lo: corner, gap; reach.
struct Bins {
    uint4 n;
    float4 lo;
    float reach;
    uint pad[3];
};
static float full(float3 x, constant Bins &b, device const uint *start, device const packed_float3 *p,
                  device const float *big) {
    float r = b.reach * b.lo.w, k = 1.0f / (r * r), sum = 0;
    float3 a = max((x - r - b.lo.xyz) / b.lo.w, float3(0)), c = max((x + r - b.lo.xyz) / b.lo.w, float3(0));
    uint3 f = uint3(a), t = min(uint3(c), b.n.xyz - 1);
    f.x = min(f.x, b.n.x - 1);
    for (uint z = f.z; z <= t.z; z++)
        for (uint y = f.y; y <= t.y; y++) {
            uint row = (z * b.n.y + y) * b.n.x;
            for (uint i = start[row + f.x]; i < start[row + t.x + 1]; i++) {
                float3 d = float3(p[i]) - x;
                float s = d.x * d.x;
                s = s + d.y * d.y;
                s = s + d.z * d.z;
                float v = 1.0f - s * k;
                if (v > 0) {
                    float w = v * v;
                    w = w * v;
                    w = w * big[i];
                    sum = sum + w;
                }
            }
        }
    return sum;
}
// At every node; far from any grain there is nothing to add up.
kernel void full_at_nodes(constant Bins &b [[buffer(0)]], device const uint *start [[buffer(1)]],
                          device const packed_float3 *p [[buffer(2)]], device const float *big [[buffer(3)]],
                          device float *out [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint slab = b.n.x * b.n.y;
    float3 at = float3(float(i % b.n.x), float(i % slab / b.n.x), float(i / slab)) * b.lo.w;
    out[i] = full(b.lo.xyz + at, b, start, p, big);
}
// At every grain.
kernel void full_at_grains(constant Bins &b [[buffer(0)]], device const uint *start [[buffer(1)]],
                           device const packed_float3 *p [[buffer(2)]], device const float *big [[buffer(3)]],
                           device float *out [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    out[i] = full(float3(p[i]), b, start, p, big);
}
