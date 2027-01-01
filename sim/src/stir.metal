#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
// Which chunks of a field stir, and the grains that wake, sleep and leave it: field.rs decides, by chunks of 4 x 4 x 4
// nodes. `Spot`, `Motion`, `State` and `Trait` come from grains.metal: stir.rs puts them here. contract(off): every sum
// in the order written, as the processor does it.
#pragma METAL fp contract(off)
struct Whole {
    Spot spot;
    Motion motion;
    State state;
    Trait traits;
};
struct Ask {
    int4 n;
    float ahead, calm, loose;
    uint count, block, pad0, pad1, pad2;
}; // chunks along x, y, z and in all; nodes a grain comes in a frame at 1 m/s; slower is at rest; less packed is loose
constant uint DEAD = 0xffffffff, HELD = 0x80000000, ROOT = 0x40000000, NONE = 0xffffffff;
static float speed(Motion m) { return sqrt(m.v[0] * m.v[0] + m.v[1] * m.v[1] + m.v[2] * m.v[2]); }
static uint chunk(float3 x, constant Ask &a) {
    x = floor(x / 4.0f);
    if (!all(x >= 0.0f) || !all(x < float3(a.n.xyz))) return NONE;
    int3 c = int3(x);
    return uint((c.z * a.n.y + c.y) * a.n.x + c.x);
}

/// How many packed grains move in each chunk, and which chunks something on its way may need to land in.
kernel void stir(constant Ask &a [[buffer(0)]], device const Spot *spot [[buffer(1)]],
                 device const Motion *motion [[buffer(2)]], device const Trait *traits [[buffer(3)]],
                 device atomic_uint *fast [[buffer(4)]], device atomic_uint *near [[buffer(5)]],
                 uint i [[thread_position_in_grid]]) {
    Trait t = traits[i];
    if (t.born == DEAD || (t.kind & HELD)) return;
    float v = speed(motion[i]);
    float3 x = float3(spot[i].x), way = float3(motion[i].v);
    if (v > a.calm && t.dense > a.loose) {
        uint c = chunk(x, a);
        if (c != NONE) atomic_fetch_add_explicit(&fast[c], 1, memory_order_relaxed);
    }
    if (!(v > a.calm || t.dense < a.loose)) return;
    for (uint k = 0; k < 24; k++) {
        float late = float(k >> 3) * 0.5f * a.ahead;
        float3 side = float3(k & 1 ? 4.0f : -4.0f, k >> 1 & 1 ? 4.0f : -4.0f, k >> 2 & 1 ? 4.0f : -4.0f);
        uint c = chunk(x + way * late + side, a);
        if (c != NONE) atomic_store_explicit(&near[c], 1, memory_order_relaxed);
    }
}
/// What becomes of each grain: 0 it is gone, 1 it stays, 2 it leaves. `place`: 1 for a chunk that is awake, 2 for one
/// that holds still what the others lean on.
kernel void choose(constant Ask &a [[buffer(0)]], device const Spot *spot [[buffer(1)]],
                   device const Motion *motion [[buffer(2)]], device Trait *traits [[buffer(3)]],
                   device const uint *place [[buffer(4)]], device uint *mark [[buffer(5)]],
                   uint i [[thread_position_in_grid]]) {
    Trait t = traits[i];
    if (t.born == DEAD) {
        mark[i] = 0;
        return;
    }
    uint c = chunk(float3(spot[i].x), a), at = c == NONE ? 0 : place[c];
    mark[i] = 1;
    if (at == 1) {
        if (!(t.kind & ROOT) && (t.kind & HELD)) traits[i].kind = t.kind & ~HELD;
        return;
    }
    if (!(t.kind & HELD)) {
        if (speed(motion[i]) > a.calm || t.dense < a.loose || c == NONE) return;
        traits[i].kind = t.kind | HELD;
    }
    if (at != 2) mark[i] = 2;
}
/// Of each block of grains: how many stay, how many leave, how many of those that stay are held.
kernel void count_marks(constant Ask &a [[buffer(0)]], device const Trait *traits [[buffer(1)]],
                        device const uint *mark [[buffer(2)]], device uint *count [[buffer(3)]],
                        uint b [[thread_position_in_grid]]) {
    uint n[3] = {0, 0, 0};
    for (uint i = b * a.block; i < min((b + 1) * a.block, a.count); i++) {
        n[0] += mark[i] == 1;
        n[1] += mark[i] == 2;
        n[2] += mark[i] == 1 && (traits[i].kind & HELD);
    }
    for (uint k = 0; k < 3; k++) count[b * 3 + k] = n[k];
}
/// Those that stay move together, in the order they had; those that leave go to `out`.
kernel void part(constant Ask &a [[buffer(0)]], device const Spot *spot [[buffer(1)]],
                 device const Motion *motion [[buffer(2)]], device const State *state [[buffer(3)]],
                 device const Trait *traits [[buffer(4)]], device const uint *mark [[buffer(5)]],
                 device const uint *first [[buffer(6)]], device Spot *spot2 [[buffer(7)]],
                 device Motion *motion2 [[buffer(8)]], device State *state2 [[buffer(9)]],
                 device Trait *trait2 [[buffer(10)]], device Whole *out [[buffer(11)]],
                 uint b [[thread_position_in_grid]]) {
    uint k = first[b * 3], j = first[b * 3 + 1];
    for (uint i = b * a.block; i < min((b + 1) * a.block, a.count); i++) {
        if (mark[i] == 1) {
            spot2[k] = spot[i];
            motion2[k] = motion[i];
            state2[k] = state[i];
            trait2[k] = traits[i];
            k++;
        } else if (mark[i] == 2) {
            Whole w;
            w.spot = spot[i];
            w.motion = motion[i];
            w.state = state[i];
            w.traits = traits[i];
            out[j++] = w;
        }
    }
}
/// Room for the nodes: a block of 4 x 4 x 4 nodes is on if a grain has its middle node in it, and wanted if any of the
/// 27 around it is on.
kernel void clear_blocks(constant Ask &a [[buffer(0)]], device uint *on [[buffer(1)]],
                         uint b [[thread_position_in_grid]]) {
    on[b] = 0;
}
kernel void mark_blocks(constant Ask &a [[buffer(0)]], device const Spot *spot [[buffer(1)]],
                        device const Trait *traits [[buffer(2)]], device atomic_uint *on [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (traits[i].born == DEAD) return;
    int3 c = int3(float3(spot[i].x) - 0.5f) / 4;
    if (all(c >= 0) && all(c < a.n.xyz))
        atomic_store_explicit(&on[(c.z * a.n.y + c.y) * a.n.x + c.x], 1, memory_order_relaxed);
}
kernel void count_blocks(constant Ask &a [[buffer(0)]], device const uint *on [[buffer(1)]],
                         device atomic_uint *wanted [[buffer(2)]], uint b [[thread_position_in_grid]]) {
    int i = int(b);
    int3 c = int3(i % a.n.x, i / a.n.x % a.n.y, i / (a.n.x * a.n.y));
    for (int k = 0; k < 27; k++) {
        int3 q = c + int3(k % 3, k / 3 % 3, k / 9) - 1;
        if (all(q >= 0) && all(q < a.n.xyz) && on[(q.z * a.n.y + q.y) * a.n.x + q.x]) {
            atomic_fetch_add_explicit(wanted, 1, memory_order_relaxed);
            return;
        }
    }
}
