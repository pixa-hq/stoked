#include <metal_stdlib>
using namespace metal;
// The sums here are the processor's (`fire_lights` in lib.rs) to the last bit: one thread adds up a block, in the same
// order, and nothing is fused.
#pragma METAL fp contract(off)

// Smoke that lies in the GPU's memory: into textures, and the lamps its fire makes. n: cells, then what is faint;
// blocks: of four cells a side, then what is dark; both as the bits of a half float.
struct Grid {
    uint4 n, blocks;
    float volume;
    uint pad[3];
};
kernel void lay_smoke(constant Grid &g [[buffer(0)]], device const half4 *cells [[buffer(1)]],
                      device const uchar4 *color [[buffer(2)]], texture3d<float, access::write> gas [[texture(0)]],
                      texture3d<float, access::write> tint [[texture(1)]], uint3 c [[thread_position_in_grid]]) {
    ulong i = (ulong(c.z) * g.n.y + c.y) * g.n.x + c.x;
    gas.write(float4(cells[i]), c);
    tint.write(float4(color[i]) / 255.0f, c);
}
// sums: glow of a block, where it lies, how much. count: lamps in each row of blocks. span: the first and last cell
// that shows, by axis.
kernel void find_fire(constant Grid &g [[buffer(0)]], device const half4 *cells [[buffer(1)]],
                      device const ushort4 *bits [[buffer(2)]], device float *sums [[buffer(3)]],
                      device atomic_uint *count [[buffer(4)]], device atomic_uint *span [[buffer(5)]],
                      uint3 b [[thread_position_in_grid]]) {
    float3 glow = 0, at = 0;
    float w = 0;
    uint3 lo = uint3(0xffffffffu), hi = 0;
    bool any_ = false;
    for (uint z = b.z * 4; z < min(b.z * 4 + 4, g.n.z); z++)
        for (uint y = b.y * 4; y < min(b.y * 4 + 4, g.n.y); y++)
            for (uint x = b.x * 4; x < min(b.x * 4 + 4, g.n.x); x++) {
                ulong i = (ulong(z) * g.n.y + y) * g.n.x + x;
                ushort4 v = bits[i];
                uint most = max(uint(v.y), max(uint(v.z), uint(v.w)));
                if (max(most, uint(v.x)) <= g.n.w) continue;
                lo = min(lo, uint3(x, y, z));
                hi = max(hi, uint3(x, y, z));
                any_ = true;
                if (most <= g.blocks.w) continue;
                float4 c = float4(cells[i]);
                float f = c.y + c.z;
                f = f + c.w;
                glow.x = glow.x + c.y * g.volume;
                glow.y = glow.y + c.z * g.volume;
                glow.z = glow.z + c.w * g.volume;
                at.x = at.x + (float(x) + 0.5f) * f;
                at.y = at.y + (float(y) + 0.5f) * f;
                at.z = at.z + (float(z) + 0.5f) * f;
                w = w + f;
            }
    uint row = b.z * g.blocks.y + b.y;
    device float *s = sums + (ulong(row) * g.blocks.x + b.x) * 8;
    s[0] = glow.x;
    s[1] = glow.y;
    s[2] = glow.z;
    s[3] = at.x;
    s[4] = at.y;
    s[5] = at.z;
    s[6] = w;
    s[7] = 0;
    if (w > 0) atomic_fetch_add_explicit(&count[row], 1u, memory_order_relaxed);
    if (any_)
        for (uint a = 0; a < 3; a++) {
            atomic_fetch_min_explicit(&span[a], lo[a], memory_order_relaxed);
            atomic_fetch_max_explicit(&span[a + 3], hi[a], memory_order_relaxed);
        }
}
// Those that glow, in the order of their blocks. first: how many came in the rows before.
kernel void list_fire(constant Grid &g [[buffer(0)]], device const float *sums [[buffer(1)]],
                      device const uint *first [[buffer(2)]], device float *out [[buffer(3)]],
                      uint row [[thread_position_in_grid]]) {
    uint k = first[row];
    if (first[row + 1] == k) return;
    for (uint x = 0; x < g.blocks.x; x++) {
        device const float *s = sums + (ulong(row) * g.blocks.x + x) * 8;
        if (!(s[6] > 0)) continue;
        for (uint a = 0; a < 8; a++) out[ulong(k) * 8 + a] = s[a];
        k++;
    }
}
// How much smoke stands between each point and the camera, on top of what `thick` has: in strides of one and a half
// cells, until the grid ends or hardly any light is left. eye.w: a stride; origin.w: a cell.
struct Veil {
    float4 eye, origin;
    uint4 n;
};
kernel void veil(constant Veil &v [[buffer(0)]], device const half4 *cells [[buffer(1)]],
                 device const float4 *point [[buffer(2)]], device float *thick [[buffer(3)]],
                 uint i [[thread_position_in_grid]]) {
    float sum = thick[i];
    if (sum > 6) return;
    float3 p = point[i].xyz, d = v.eye.xyz - p;
    float l = d.x * d.x;
    l = l + d.y * d.y;
    l = l + d.z * d.z;
    d = d * (1.0f / sqrt(l));
    d = d * v.eye.w;
    for (int k = 1; k < 160; k++) {
        float3 c = d * (float(k) + 0.5f);
        c = p + c;
        c = c - v.origin.xyz;
        c = c / v.origin.w;
        if (!(c.x >= 0 && c.y >= 0 && c.z >= 0 && c.x < float(v.n.x) && c.y < float(v.n.y) && c.z < float(v.n.z)))
            break;
        float a = float(cells[(ulong(c.z) * v.n.y + uint(c.y)) * v.n.x + uint(c.x)].x) * v.eye.w;
        sum = sum + a;
        if (sum > 6) break;
    }
    thick[i] = sum;
}
