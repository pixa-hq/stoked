#include <metal_stdlib>
using namespace metal;
// Only for instruments (probe.rs): of the words a launch changed, per field: [0] largest size, [1] not a number, or
// whole numbers near their limit, [2] ~place of the first of these, [3] how many changed, [4] sum of sizes, [5]
// infinite.
struct Ask {
    uint words, wide, pa, pb;
};
kernel void scan(device const uint *now [[buffer(0)]], device const uint *old [[buffer(1)]],
                 device const uint *kind [[buffer(2)]], constant Ask &q [[buffer(3)]],
                 device atomic_uint *out [[buffer(4)]], uint id [[thread_position_in_grid]]) {
    uint col = id % q.wide, row = id / q.wide * 64, k = kind[col];
    if (k == 0) return;
    uint top = 0, bad = 0, place = 0, changed = 0, endless = 0;
    float sum = 0;
    for (uint r = row; r < row + 64; r++) {
        uint at = r * q.wide + col;
        if (at >= q.words) break;
        uint x = now[at];
        if (x == old[at]) continue;
        changed++;
        if (k == 1) {
            uint m = x & 0x7fffffffu;
            if (m == 0x7f800000u)
                endless++;
            else if (m > 0x7f800000u) {
                if (x != ~0u) {
                    bad++;
                    place = max(place, ~at);
                }
            } else {
                top = max(top, m);
                sum += as_type<float>(m);
            }
        } else if (k == 2) {
            if (x == 0x7fffffffu || x == 0x80000000u) continue;
            uint m = int(x) < 0 ? 0u - x : x;
            top = max(top, m);
            sum += float(m);
            if (m >= 1u << 30) {
                bad++;
                place = max(place, ~at);
            }
        } else if (k == 4) {
            for (uint i = 0; i < 2; i++) {
                uint m = x >> 16 * i & 0x7fffu;
                if (m == 0x7c00u)
                    endless++;
                else if (m > 0x7c00u && x != ~0u) {
                    bad++;
                    place = max(place, ~at);
                }
            }
        } else {
            if (x == ~0u) continue;
            top = max(top, x);
            sum += float(x);
            if (x >= 1u << 31) {
                bad++;
                place = max(place, ~at);
            }
        }
    }
    if (changed == 0) return;
    device atomic_uint *o = out + col * 6;
    atomic_fetch_add_explicit(&o[3], changed, memory_order_relaxed);
    if (top > atomic_load_explicit(&o[0], memory_order_relaxed))
        atomic_fetch_max_explicit(&o[0], top, memory_order_relaxed);
    if (bad > 0) {
        atomic_fetch_add_explicit(&o[1], bad, memory_order_relaxed);
        atomic_fetch_max_explicit(&o[2], place, memory_order_relaxed);
    }
    if (endless > 0) atomic_fetch_add_explicit(&o[5], endless, memory_order_relaxed);
    atomic_fetch_add_explicit((device atomic_float *)&o[4], sum, memory_order_relaxed);
}
// The last digit of what a launch changed, up or down by the seed: another card's rounding. Numbers with a short tail
// (whole, halves, flags) stay, and so does what cannot be a number in use: bits packed into a float.
kernel void nudge(device uint *now [[buffer(0)]], device const uint *old [[buffer(1)]],
                  device const uint *kind [[buffer(2)]], constant Ask &q [[buffer(3)]],
                  uint id [[thread_position_in_grid]]) {
    if (id >= q.words || kind[id % q.wide] != 1) return;
    uint x = now[id], e = x >> 23 & 255;
    if (x == old[id] || e < 87 || e > 167 || (x & 1023) == 0) return;
    uint h = (id ^ q.pa * 0x9E3779B9u) * 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    now[id] = h & 1 ? x + 1 : x - 1;
}
