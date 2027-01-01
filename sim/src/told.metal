#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
// Grains as others see them, in the order of their ids: only that comes down to the processor. `Spot`, `Motion`,
// `State` and `Trait` come from grains.metal: told.rs puts them here.
struct Told {
    packed_float3 x;
    uint id;
    packed_float3 v;
    uint kind;
    float dense, harm;
};
struct Ask {
    uint count, made, now, block;
}; // grains in the arrays, ids given out, the step up to which they are out, ids to a block
kernel void clear_ids(constant Ask &a [[buffer(0)]], device uint *at [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    at[i] = 0;
}
kernel void find_ids(constant Ask &a [[buffer(0)]], device const Spot *spot [[buffer(1)]],
                     device const Trait *traits [[buffer(2)]], device uint *at [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    if (traits[i].born <= a.now && spot[i].id < a.made) at[spot[i].id] = i + 1;
}
kernel void count_ids(constant Ask &a [[buffer(0)]], device const uint *at [[buffer(1)]],
                      device uint *count [[buffer(2)]], uint b [[thread_position_in_grid]]) {
    uint n = 0;
    for (uint i = b * a.block; i < min((b + 1) * a.block, a.made); i++) n += at[i] != 0;
    count[b] = n;
}
kernel void tell_grains(constant Ask &a [[buffer(0)]], device const Spot *spot [[buffer(1)]],
                        device const Motion *motion [[buffer(2)]], device const State *state [[buffer(3)]],
                        device const Trait *traits [[buffer(4)]], device const uint *at [[buffer(5)]],
                        device const uint *first [[buffer(6)]], device Told *out [[buffer(7)]],
                        uint b [[thread_position_in_grid]]) {
    uint k = first[b];
    for (uint i = b * a.block; i < min((b + 1) * a.block, a.made); i++) {
        uint j = at[i];
        if (j-- == 0) continue;
        Told t;
        t.x = spot[j].x;
        t.id = spot[j].id;
        t.v = motion[j].v;
        t.kind = traits[j].kind;
        t.dense = traits[j].dense;
        t.harm = state[j].harm;
        out[k++] = t;
    }
}
