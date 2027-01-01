#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
// Neither infinite nor "not a number". By its bits: a compiler that is told to be fast may take `isfinite` for always
// true.
static bool sound(float x) { return (as_type<uint>(x) & 0x7f800000u) != 0x7f800000u; }
static bool sound(float3 x) { return sound(x.x) && sound(x.y) && sound(x.z); }

// Sand, snow, mud and soil: a material point method. Particles carry the material, a grid of nodes `h` apart
// carries the motion for one step (MLS-MPM transfers, quadratic weights, affine velocities).
//
// Work goes by blocks of 4 x 4 x 4 nodes. Only blocks near particles exist; `slot` says where each one's nodes are.
// Particles are kept in the order of their blocks, and sorted again only once one of them strays more than a node
// from its block, which the GPU decides by itself. Sums on the grid are whole numbers, so they cannot depend on
// which thread came first, and a run repeats bit for bit.
struct Bed {
    int4 nb;
    float4 origin, gravity;
    float h, dt, mass, pad;
    uint step, count, room, kinds;
};
struct Spot {
    packed_float3 x;
    uint id;
}; // in nodes, from the corner
struct Motion {
    packed_float3 v, a, b, c;
}; // m/s, and the rows of what it adds per meter
static bool sound(Motion m) {
    return sound(float3(m.v)) && sound(float3(m.a)) && sound(float3(m.b)) && sound(float3(m.c));
}
struct State {
    float e[6];
    float gap, harm;
}; // elastic strain xx yy zz xy yz zx; swelling; how torn up
struct Trait {
    uint born;
    float vary, dense;
    uint kind;
}; // step it appears in; strength against its fellows; how packed its surroundings are; HELD: it only bears on others,
   // and stays
struct Kind {
    float density, bulk, shear, slope, quick, brisk, bond, brittle, cap, harden, stick, thick, drag, grain, spread,
        fine, settle, pieces, flat, toss, packs;
};
struct Mover {
    float4 r0, r1, r2, center, speed, turn, pressed;
    int4 n, lo, hi;
    float grip, scale, slip, cling;
}; // n.w: where its own marks of pressing begin
struct Batch {
    uint block, first, count;
};
constant uint DEAD = 0xffffffff, NONE = 0xffffffff, HELD = 0x80000000,
              FREE = 0x20000000; // FREE: a piece that flies by itself, out of the grid until it lands
constant float WHOLE = 16777216.0;
constant int W = 8; // nodes a block's particles may reach, per side

static inline int3 corner(uint b, int3 nb) {
    int i = int(b);
    return int3(i % nb.x, i / nb.x % nb.y, i / (nb.x * nb.y)) * 4;
}
static inline uint block_at(int3 b, int3 nb) { return uint((b.z * nb.y + b.y) * nb.x + b.x); }
static inline uint node(int3 l) { return uint((l.z * 4 + l.y) * 4 + l.x); }
static inline uint near(int3 l) { return uint((l.z * W + l.y) * W + l.x); }
static inline ulong place(int3 c, int3 nb) { return (ulong(c.z) * (nb.y * 4) + c.y) * (nb.x * 4) + c.x; }

// ---- Sorting. All of it runs only when `decide` found that something strayed.
kernel void decide(constant Bed &s [[buffer(0)]], device uint *stats [[buffer(1)]], device uint *args [[buffer(2)]]) {
    uint go = stats[0], cells = uint(s.nb.w) + 2;
    stats[0] = 0;
    stats[1] += go;
    uint one = (cells + 255) / 256, two = (one + 255) / 256;
    uint size[5] = {(s.count + 255) / 256, one, two, 1, (uint(s.nb.w) + 255) / 256};
    for (uint i = 0; i < 5; i++) {
        args[i * 3] = go ? size[i] : 0;
        args[i * 3 + 1] = args[i * 3 + 2] = 1;
    }
}
kernel void zero(device uint *x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] = 0; }
kernel void bin(constant Bed &s [[buffer(0)]], device const Spot *spot [[buffer(1)]],
                device const Trait *trait [[buffer(2)]], device atomic_uint *cells [[buffer(3)]],
                device uint *of [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= s.count) return;
    uint b = trait[i].born == DEAD ? uint(s.nb.w) : block_at(int3(float3(spot[i].x) - 0.5) / 4, s.nb.xyz);
    of[i] = b;
    atomic_fetch_add_explicit(&cells[b], 1, memory_order_relaxed);
}
// Running sums over runs of 256 using SIMD-group primitives: no atomics, one barrier.
kernel void scan_up(constant uint &n [[buffer(0)]], device const uint *x [[buffer(1)]], device uint *sums [[buffer(2)]],
                    uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]],
                    threadgroup uint *part [[threadgroup(0)]]) {
    uint i = g * 256 + t;
    uint s = simd_sum(i < n ? x[i] : 0u);
    if (simd_is_first()) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        uint all = 0;
        for (uint k = 0; k < sgs; k++) all += part[k];
        sums[g] = all;
    }
}
kernel void scan_down(constant uint &n [[buffer(0)]], constant uint &top [[buffer(1)]], device uint *x [[buffer(2)]],
                      device const uint *sums [[buffer(3)]], uint g [[threadgroup_position_in_grid]],
                      uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      threadgroup uint *part [[threadgroup(0)]]) {
    uint i = g * 256 + t, own = i < n ? x[i] : 0u;
    uint before = simd_prefix_exclusive_sum(own), all = simd_sum(own);
    if (simd_is_first()) part[sg] = all;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < n) {
        uint base = top ? 0u : sums[g];
        for (uint k = 0; k < sg; k++) base += part[k];
        x[i] = base + before;
    }
}
kernel void order(constant Bed &s [[buffer(0)]], device const uint *of [[buffer(1)]],
                  device const uint *start [[buffer(2)]], device atomic_uint *used [[buffer(3)]],
                  device uint *to [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= s.count) return;
    to[i] = start[of[i]] + atomic_fetch_add_explicit(&used[of[i]], 1, memory_order_relaxed);
}
kernel void shuffle(constant Bed &s [[buffer(0)]], device const uint *to [[buffer(1)]],
                    device const Spot *a0 [[buffer(2)]], device const Motion *a1 [[buffer(3)]],
                    device const State *a2 [[buffer(4)]], device const Trait *a3 [[buffer(5)]],
                    device Spot *b0 [[buffer(6)]], device Motion *b1 [[buffer(7)]], device State *b2 [[buffer(8)]],
                    device Trait *b3 [[buffer(9)]], uint i [[thread_position_in_grid]]) {
    if (i >= s.count) return;
    uint j = to[i];
    b0[j] = a0[i];
    b1[j] = a1[i];
    b2[j] = a2[i];
    b3[j] = a3[i];
}
kernel void put_back(constant Bed &s [[buffer(0)]], device const Spot *b0 [[buffer(1)]],
                     device const Motion *b1 [[buffer(2)]], device const State *b2 [[buffer(3)]],
                     device const Trait *b3 [[buffer(4)]], device Spot *a0 [[buffer(5)]],
                     device Motion *a1 [[buffer(6)]], device State *a2 [[buffer(7)]], device Trait *a3 [[buffer(8)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < s.count) {
        a0[i] = b0[i];
        a1[i] = b1[i];
        a2[i] = b2[i];
        a3[i] = b3[i];
    }
}
// Blocks whose nodes particles may touch, and how many batches of 256 each block's particles make.
kernel void mark(constant Bed &s [[buffer(0)]], device const uint *start [[buffer(1)]], device uint *slot [[buffer(2)]],
                 device uint *batches [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i == uint(s.nb.w)) slot[i] = batches[i] = 0;
    if (i >= uint(s.nb.w)) return;
    int3 nb = s.nb.xyz, b = corner(i, nb) / 4;
    uint any = 0;
    for (int k = 0; k < 27 && !any; k++) {
        int3 q = b + int3(k % 3, k / 3 % 3, k / 9) - 1;
        if (all(q >= 0) && all(q < nb)) {
            uint j = block_at(q, nb);
            any = start[j + 1] > start[j];
        }
    }
    slot[i] = any;
    batches[i] = (start[i + 1] - start[i] + 255) / 256;
}
kernel void list(constant Bed &s [[buffer(0)]], device const uint *start [[buffer(1)]], device uint *slot [[buffer(2)]],
                 device const uint *batches [[buffer(3)]], device uint *live [[buffer(4)]],
                 device Batch *batch [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    if (i >= uint(s.nb.w)) return;
    if (slot[i + 1] > slot[i] && slot[i] < s.room) live[slot[i]] = i;
    // Never more than there can be, whatever the sums say: a loop without an end stops the whole machine's GPU.
    uint a = start[i], n = min(start[i + 1] - a, s.count), k = batches[i], most = (s.count + 255) / 256 + uint(s.nb.w);
    for (uint e = 0; e < (n + 255) / 256 && k + e < most; e++)
        batch[k + e] = Batch{i, a + e * 256, min(256u, n - e * 256)};
}
kernel void sizes(constant Bed &s [[buffer(0)]], device const uint *slot [[buffer(1)]],
                  device const uint *batches [[buffer(2)]], device uint *args [[buffer(3)]],
                  device uint *stats [[buffer(4)]], uint t [[thread_index_in_threadgroup]]) {
    if (t != 0) return;
    uint blocks = slot[s.nb.w];
    uint runs = min(batches[s.nb.w], (s.count + 255) / 256 + uint(s.nb.w));
    stats[2] = max(stats[2], blocks);
    stats[4] = runs;
    args[15] = runs;
    args[16] = args[17] = 1;
    args[18] = min(blocks, s.room);
    args[19] = args[20] = 1;
}
// `slot` becomes the place of each block's nodes, or NONE.
kernel void name(constant Bed &s [[buffer(0)]], device const uint *live [[buffer(1)]], device uint *slot [[buffer(2)]],
                 device const uint *args [[buffer(3)]], device uint *at [[buffer(4)]],
                 uint i [[thread_position_in_grid]]) {
    if (i >= uint(s.nb.w)) return;
    uint k = slot[i];
    at[i] = k < args[18] && live[k] == i ? k : NONE;
}

// ---- One step.
kernel void clear(device int4 *sum [[buffer(0)]], uint g [[threadgroup_position_in_grid]],
                  uint t [[thread_index_in_threadgroup]]) {
    sum[g * 64 + t] = 0;
}
struct Weights {
    int3 base;
    float3 w[3];
    float3 f;
};
static inline Weights weigh(float3 x) {
    Weights k;
    k.base = int3(x - 0.5);
    k.f = x - float3(k.base);
    k.w[0] = 0.5 * (1.5 - k.f) * (1.5 - k.f);
    k.w[1] = 0.75 - (k.f - 1) * (k.f - 1);
    k.w[2] = 0.5 * (k.f - 0.5) * (k.f - 0.5);
    return k;
}
kernel void scatter(constant Bed &s [[buffer(0)]], device const Batch *batch [[buffer(1)]],
                    device const Spot *spot [[buffer(2)]], device const float4 *motion [[buffer(3)]],
                    device const Trait *trait [[buffer(4)]], constant Kind *kinds [[buffer(5)]],
                    device const uint *slot [[buffer(6)]], device atomic_int *sum [[buffer(7)]],
                    threadgroup atomic_int *part [[threadgroup(0)]], uint g [[threadgroup_position_in_grid]],
                    uint t [[thread_index_in_threadgroup]]) {
    for (uint k = t; k < 2048; k += 256) atomic_store_explicit(&part[k], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Batch b = batch[g];
    int3 nb = s.nb.xyz, from = corner(b.block, nb) - 1;
    if (t < b.count) {
        uint i = b.first + t;
        Trait tr = trait[i];
        if (tr.born <= s.step && !(tr.kind & FREE)) {
            Weights k = weigh(float3(spot[i].x));
            int3 l = k.base - from;
            float4 m0 = motion[i * 3], m1 = motion[i * 3 + 1], m2 = motion[i * 3 + 2];
            float own_w = kinds[tr.kind & 0xffff].density / s.mass * WHOLE;
            float fast = s.dt / s.h, fast_h = s.dt;
            float3 cx = float3(m0.w, m1.z, m2.y) * fast_h;
            float3 cy = float3(m1.x, m1.w, m2.z) * fast_h;
            float3 cz = float3(m1.y, m2.x, m2.w) * fast_h;
            float3 vz = m0.xyz * fast - cx * k.f.x - cy * k.f.y - cz * k.f.z;
            float wx0 = k.w[0].x * own_w, wx1 = k.w[1].x * own_w, wx2 = k.w[2].x * own_w;
            for (int z = 0; z < 3; z++) {
                float wz = k.w[z].z;
                uint zb = uint(l.z + z) * 64u;
                float3 vzy = vz;
                for (int y = 0; y < 3; y++) {
                    float wyz = k.w[y].y * wz;
                    uint base_j = zb + uint(l.y + y) * 8u + uint(l.x);
                    float w0 = wx0 * wyz;
                    int4 q0 = int4(rint(float4(w0 * vzy, w0)));
                    atomic_fetch_add_explicit(&part[base_j], q0.x, memory_order_relaxed);
                    atomic_fetch_add_explicit(&part[512u + base_j], q0.y, memory_order_relaxed);
                    atomic_fetch_add_explicit(&part[1024u + base_j], q0.z, memory_order_relaxed);
                    atomic_fetch_add_explicit(&part[1536u + base_j], q0.w, memory_order_relaxed);
                    float w1 = wx1 * wyz;
                    float3 v1 = vzy + cx;
                    int4 q1 = int4(rint(float4(w1 * v1, w1)));
                    atomic_fetch_add_explicit(&part[base_j + 1u], q1.x, memory_order_relaxed);
                    atomic_fetch_add_explicit(&part[513u + base_j], q1.y, memory_order_relaxed);
                    atomic_fetch_add_explicit(&part[1025u + base_j], q1.z, memory_order_relaxed);
                    atomic_fetch_add_explicit(&part[1537u + base_j], q1.w, memory_order_relaxed);
                    float w2 = wx2 * wyz;
                    float3 v2 = v1 + cx;
                    int4 q2 = int4(rint(float4(w2 * v2, w2)));
                    atomic_fetch_add_explicit(&part[base_j + 2u], q2.x, memory_order_relaxed);
                    atomic_fetch_add_explicit(&part[514u + base_j], q2.y, memory_order_relaxed);
                    atomic_fetch_add_explicit(&part[1026u + base_j], q2.z, memory_order_relaxed);
                    atomic_fetch_add_explicit(&part[1538u + base_j], q2.w, memory_order_relaxed);
                    vzy += cy;
                }
                vz += cz;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = t; k < 512; k += 256) {
        int qw = atomic_load_explicit(&part[1536u + k], memory_order_relaxed);
        if (qw == 0) continue;
        int3 c = from + int3(k & 7u, (k >> 3) & 7u, k >> 6);
        if (any(c < 0) || any(c >= nb * 4)) continue;
        uint at = slot[block_at(c / 4, nb)];
        if (at == NONE) continue;
        uint j = (at * 64 + node(c & 3)) * 4;
        int qx = atomic_load_explicit(&part[k], memory_order_relaxed);
        int qy = atomic_load_explicit(&part[512u + k], memory_order_relaxed);
        int qz = atomic_load_explicit(&part[1024u + k], memory_order_relaxed);
        atomic_fetch_add_explicit(&sum[j], qx, memory_order_relaxed);
        atomic_fetch_add_explicit(&sum[j + 1], qy, memory_order_relaxed);
        atomic_fetch_add_explicit(&sum[j + 2], qz, memory_order_relaxed);
        atomic_fetch_add_explicit(&sum[j + 3], qw, memory_order_relaxed);
    }
}
// Which way is out, and how plainly: near 1, but less in the middle of a thin plate, where both ways are.
static inline float4 slope_at(device const float *dist, int3 c, int3 n) {
    float3 g;
    int3 lo = max(c - 1, 0), hi = min(c + 1, n - 1);
    int3 nb = n / 4;
    g.x = dist[place(int3(hi.x, c.yz), nb)] - dist[place(int3(lo.x, c.yz), nb)];
    g.y = dist[place(int3(c.x, hi.y, c.z), nb)] - dist[place(int3(c.x, lo.y, c.z), nb)];
    g.z = dist[place(int3(c.xy, hi.z), nb)] - dist[place(int3(c.xy, lo.z), nb)];
    float l = length(g);
    return float4(l > 1e-6 ? g / l : float3(0, 0, 1), l);
}
// Which way a plate faces, seen from a node in its middle, where distances fall off on both sides; 0 in edges and
// corners.
static inline float3 plate_at(device const float *dist, int3 c, int3 n) {
    int3 nb = n / 4;
    auto at = [&](int3 o) { return dist[place(clamp(c + o, int3(0), n - 1), nb)]; };
    float d = at(int3(0));
    int3 x = int3(1, 0, 0), y = int3(0, 1, 0), z = int3(0, 0, 1);
    float3 own = float3(at(x) + at(-x), at(y) + at(-y), at(z) + at(-z)) - 2 * d;
    float xy = (at(x + y) + at(-x - y) - at(x - y) - at(y - x)) / 4,
          yz = (at(y + z) + at(-y - z) - at(y - z) - at(z - y)) / 4,
          zx = (at(z + x) + at(-z - x) - at(z - x) - at(x - z)) / 4;
    float3 a = float3(own.x, xy, zx), b = float3(xy, own.y, yz), e = float3(zx, yz, own.z);
    float3 up = length_squared(a) > length_squared(b) ? a : b;
    if (length_squared(e) > length_squared(up)) up = e;
    float l = length(up);
    if (l < 1e-6) return 0;
    up /= l;
    // The rest of the bend: none in a flat plate.
    float most = dot(up, float3(dot(a, up), dot(b, up), dot(e, up))), all = sqrt(dot(a, a) + dot(b, b) + dot(e, e));
    return all * all - most * most < 0.2 * most * most ? up : float3(0);
}
static inline float spots(float3 p) {
    float3 c = floor(p), f = p - c;
    f = f * f * (3 - 2 * f);
    float sum = 0;
    for (int i = 0; i < 8; i++) {
        float3 o = float3(i & 1, i >> 1 & 1, i >> 2), w = select(1 - f, f, o > 0);
        uint3 q = uint3(int3(c + o));
        uint h = q.x * 0x9e3779b1u ^ q.y * 0x85ebca77u ^ q.z * 0xc2b2ae3du;
        h ^= h >> 15;
        h *= 0x2c1b3c6du;
        h ^= h >> 13;
        sum += w.x * w.y * w.z * float(h & 0xffff) / 65535.0;
    }
    return sum;
}
// How well a spot of a moving thing holds what sticks to it, 0 to 1: patches some 5 cm wide grab lumps, two thirds stay
// bare. `p` in meters on the thing.
static inline float spot_hold(float3 p) {
    return smoothstep(0.55, 0.70, 0.72 * spots(p / 0.05) + 0.28 * spots(p / 0.017 + 7));
}
// What sticks is let go once it takes more than `cling` pascals to bring it along: a thin coat stays, a thick lump goes
// sooner. `r`: how it moves past the thing.
static float3 stuck(device const Mover &m, constant Bed &s, device const float *dist, device const uint *press,
                    device atomic_uint *fresh, int3 c, float3 r, float3 up, float mass, float push) {
    // Marks belong to the surface, so the nodes on both sides of it look at the same ones.
    float4 g = float4(float3(c) - up * clamp(dist[place(c, s.nb.xyz)] / s.h, -2.0f, 1.0f), 1);
    float into = min(dot(r, up), 0.0f);
    float3 away = r - into * up;
    float l = length(away);
    float3 own = float3(dot(m.r0, g), dot(m.r1, g), dot(m.r2, g));
    float weight = s.h * s.mass * mass / (8 * WHOLE); // kg over each square meter
    // Snow sticks where it was pressed on, and for how long: pascals times seconds, kept with the thing itself. `push`:
    // the speed the wall took out of it, m/s. Only that is a force, whatever the length of a step and however stiff the
    // snow is reckoned.
    int3 q = clamp(int3(rint(own)), int3(0), m.n.xyz - 1);
    uint at = uint(m.n.w) + uint((q.z * m.n.y + q.y) * m.n.x + q.x);
    uint more = uint(clamp(push * weight * 1024, 0.0f, 262144.0f));
    uint had = press[at];
    // Several nodes may press on one spot. Each sees what was there before the step, so it does not matter which comes
    // first.
    if (more) atomic_fetch_add_explicit(&fresh[at], more, memory_order_relaxed);
    float pressed = smoothstep(m.pressed.x, m.pressed.y, float(had) / 1024);
    // It stays in corners, on ledges and under hems, holds poorly to flat faces and hardly at all to edges that stand
    // out.
    float bend = -6 * dist[place(c, s.nb.xyz)] / s.h;
    float most = dist[place(c, s.nb.xyz)] / s.h + 2;
    int3 end = s.nb.xyz * 4 - 1;
    for (int k = 0; k < 6; k++) {
        int3 e = 0;
        e[k >> 1] = k & 1 ? 2 : -2;
        bend += min(dist[place(clamp(c + e, int3(0), end), s.nb.xyz)] / s.h, most);
    }
    float nook = bend < 0 ? mix(0.1f, 1.5f, smoothstep(0.3f, 2.0f, -bend)) : 0.1f * (1 - smoothstep(0.3f, 1.5f, bend));
    float hold = m.cling * pressed * nook * (0.5f + spot_hold(own * (s.h / length(m.r0.xyz)))) * s.dt / weight;
    return into * up + (l > hold ? away * (1 - hold / l) : float3(0));
}
// Momentum to velocity, gravity, and the surfaces of solid things: nothing goes in, and sliding along them rubs.
// Also zeroes `sum[g * 64 + t]` after reading so that the next step needs no `clear`.
kernel void solve(constant Bed &s [[buffer(0)]], device const uint *live [[buffer(1)]],
                  device int4 *sum [[buffer(2)]], device float4 *speed [[buffer(3)]],
                  device const float *dist [[buffer(4)]], device const ushort *who [[buffer(5)]],
                  device const Mover *movers [[buffer(6)]], device const uint *press [[buffer(7)]],
                  device atomic_uint *fresh [[buffer(8)]], uint g [[threadgroup_position_in_grid]],
                  uint t [[thread_index_in_threadgroup]]) {
    uint idx = g * 64 + t;
    int4 q = sum[idx];
    sum[idx] = int4(0);
    if (q.w <= 16) {
        speed[idx] = 0;
        return;
    }
    int3 n = s.nb.xyz * 4, c = corner(live[g], s.nb.xyz) + int3(t % 4, t / 4 % 4, t / 16);
    float3 v = float3(q.xyz) / float(q.w) * (s.h / s.dt) + s.gravity.xyz * s.dt;
    float d = dist[place(c, s.nb.xyz)];
    if (d <= 0) {
        device const Mover &m = movers[who[place(c, s.nb.xyz)]];
        float3 wall = m.speed.xyz + cross(m.turn.xyz, s.origin.xyz + float3(c) * s.h - m.center.xyz), r = v - wall;
        float4 out = slope_at(dist, c, n);
        float3 up = out.xyz;
        // Nothing gets through the middle of a plate, whichever side it comes from.
        if (out.w < 1.4 * s.h) {
            up = plate_at(dist, c, n);
            if (dot(r, up) > 0) up = -up;
        }
        float into = dot(r, up), push = max(-into, 0.0f);
        if (all(up == 0))
            r = 0;
        else if (into < 0) {
            r -= into * up;
            float l = length(r);
            r *= l > 0 ? max(0.0, 1 + mix(m.grip, m.slip, smoothstep(0.05, 0.3, l)) * into / l) : 0;
        }
        if (m.cling > 0) r = stuck(m, s, dist, press, fresh, c, r, up, float(q.w), push);
        v = wall + r;
    } else if (d < s.h) {
        // What lies against a thing that moves holds on to it as well.
        device const Mover &m = movers[who[place(c, s.nb.xyz)]];
        if (m.cling > 0) {
            float3 wall = m.speed.xyz + cross(m.turn.xyz, s.origin.xyz + float3(c) * s.h - m.center.xyz);
            v = wall + stuck(m, s, dist, press, fresh, c, v - wall, slope_at(dist, c, n).xyz, float(q.w), 0);
        }
    }
    float l = length(v), most = 0.8 * s.h / s.dt;
    if (l > most) v *= most / l;
    // Below zero: held by something solid.
    speed[g * 64 + t] = float4(v, d <= 0 ? -float(q.w) / WHOLE : float(q.w) / WHOLE);
}
// What was pressed on in this step joins the rest.
kernel void fold(device uint *press [[buffer(0)]], device uint *fresh [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
    uint f = fresh[i];
    if (f) {
        press[i] = min(press[i] + f, 0x7fffffffu);
        fresh[i] = 0;
    }
}
// Stress from the strain a particle has kept, after letting it slip, tear, crush or flow as its material does.
static void yield(constant Kind &k, thread State &p, float vary, float dt, float3x3 c, thread float *stress) {
    // Rows of c are the gradients of vx, vy, vz. The kept strain turns with the material.
    float div = c[0][0] + c[1][1] + c[2][2];
    float3 d = float3(c[0][0], c[1][1], c[2][2]) * dt,
           o = 0.5 * dt * float3(c[0][1] + c[1][0], c[1][2] + c[2][1], c[2][0] + c[0][2]);
    float3 w = 0.5 * dt * float3(c[0][1] - c[1][0], c[1][2] - c[2][1], c[2][0] - c[0][2]); // xy yz zx
    float xx = p.e[0], yy = p.e[1], zz = p.e[2], xy = p.e[3], yz = p.e[4], zx = p.e[5];
    p.e[0] += d.x + 2 * (w.x * xy - w.z * zx);
    p.e[1] += d.y + 2 * (w.y * yz - w.x * xy);
    p.e[2] += d.z + 2 * (w.z * zx - w.y * yz);
    p.e[3] += o.x + w.x * (yy - xx) + w.y * zx - w.z * yz;
    p.e[4] += o.y + w.y * (zz - yy) + w.z * xy - w.x * zx;
    p.e[5] += o.z + w.z * (xx - zz) + w.x * yz - w.y * xy;
    float vol = p.e[0] + p.e[1] + p.e[2], third = vol / 3;
    float3 s = float3(p.e[0], p.e[1], p.e[2]) - third;
    float3 t = float3(p.e[3], p.e[4], p.e[5]);
    // What came apart must close up again before it can push.
    if (vol < 0 && p.gap > 0) {
        float use = min(-vol, p.gap);
        vol += use;
        p.gap -= use;
    }
    // Torn material keeps less friction too, down to that of its flowing angle where that is the lower one.
    float whole = (k.bond > 0 || k.quick < k.slope) ? exp(-p.harm / k.brittle) : 1.0f;
    float slope = k.quick < k.slope ? mix(k.quick, k.slope, whole) : k.slope;
    // Pressed closer, it holds together better, by a power of its density.
    float bond = k.bond > 0 ? k.bond * vary * whole * (k.packs > 0 ? exp(k.packs * max(-p.gap, 0.0f)) : 1.0f) : 0.0f;
    float pull = bond > 0 ? min(bond, bond / max(slope, 0.05f)) : 0.0f, pressure = -k.bulk * vol;
    if (pressure < -pull) {
        float keep = pull / k.bulk;
        p.gap += vol - keep;
        p.harm += vol - keep;
        vol = keep;
        pressure = -pull;
    }
    // Crushing packs it for good, which makes it harder and, if it sticks, mends it.
    float cap = 0.0f;
    if (k.cap > 0) {
        cap = k.cap * vary * exp(min(k.harden * max(-p.gap, 0.0f), 12.0f));
        if (pressure > cap) {
            float more = (pressure - cap) / (k.bulk + cap * k.harden);
            vol += more;
            p.gap -= more;
            pressure = -k.bulk * vol;
            p.harm = max(0.0f, p.harm - k.stick * more);
        }
    }
    // Friction grows with the speed of shearing against the pressure (the inertial number).
    float size = 2 * k.shear * sqrt(0.5f * dot(s, s) + dot(t, t));
    float rub = slope;
    if (k.quick > k.slope) {
        float rate = sqrt(max(0.0f, 0.5f * (dot(d, d) - div * div * dt * dt / 3) + dot(o, o))) * 2 / dt;
        float number = rate * k.grain / sqrt(max(pressure, 1e-3f) / k.density);
        rub = slope + (k.quick - k.slope) * number / (number + k.brisk);
    }
    float most = max(0.0f, bond + rub * pressure);
    if (size > most) {
        float over = size - most;
        if (k.thick > 0) over *= 1 - exp(-k.shear * dt / k.thick);
        float left = 1 - over / size;
        s *= left;
        t *= left;
        // Critical state: sheared under little load it loosens and tears, but from half of what crushes it upward the
        // grains are pressed together anew and stay one.
        p.harm += over / (2 * k.shear) * (k.packs > 0 && k.cap > 0 ? 1 - clamp(2 * pressure / cap, 0.0f, 1.0f) : 1.0f);
    }
    // Torn is torn: beyond this no bond is left to lose, and pressing it together must be able to mend it.
    if (k.packs > 0) p.harm = min(p.harm, 4 * k.brittle);
    float mid = vol / 3;
    p.e[0] = s.x + mid;
    p.e[1] = s.y + mid;
    p.e[2] = s.z + mid;
    p.e[3] = t.x;
    p.e[4] = t.y;
    p.e[5] = t.z;
    stress[0] = 2 * k.shear * s.x - pressure;
    stress[1] = 2 * k.shear * s.y - pressure;
    stress[2] = 2 * k.shear * s.z - pressure;
    stress[3] = 2 * k.shear * t.x;
    stress[4] = 2 * k.shear * t.y;
    stress[5] = 2 * k.shear * t.z;
}
// Three numbers from -1 to 1 that belong to a grain.
static inline float3 lot(uint id) {
    uint3 h = id * uint3(0x9e3779b1u, 0x85ebca77u, 0xc2b2ae3du) + uint3(1, 2, 3);
    h ^= h >> 15;
    h *= 0x2c1b3c6du;
    h ^= h >> 12;
    h *= 0x297a2d39u;
    h ^= h >> 15;
    return float3(h) / 2147483648.0 - 1;
}
// How fast still air slows a ball `wide` meters across, of so many kg/m3, at this speed, 1/s: Stokes, then Schiller and
// Naumann, then a constant share.
static inline float air(float wide, float heavy, float speed) {
    float re = 1.2f * speed * wide / 1.8e-5f;
    return 18 * 1.8e-5f / (heavy * wide * wide) *
           (re < 1000 ? 1 + 0.15f * pow(max(re, 1e-6f), 0.687f) : 0.44f / 24 * re);
}
// Width of what a grain is made of, by its lot from 0 to 1. Loose: as much of each size, by ratio. Pieces: from the
// coarsest down to a quarter of it, as much of each width.
static inline float wide_of(constant Kind &k, float u, bool piece) {
    return piece ? k.grain * (1 - 0.75f * u) : k.grain * pow(k.fine / k.grain, u);
}
// The same for a plate that tumbles: on average it shows the air a quarter of its whole surface (Cauchy), and a flat
// face drags with 1.2 times the pressure of the wind.
static inline float air_plate(float wide, float thin, float heavy, float speed) {
    return 18 * 1.8e-5f / (heavy * wide * thin) + 0.5f * 1.2f * 1.2f * (0.5f / thin + 1 / wide) / heavy * speed;
}
kernel void gather(constant Bed &s [[buffer(0)]], device const Batch *batch [[buffer(1)]],
                   device Spot *spot [[buffer(2)]], device float4 *motion [[buffer(3)]],
                   device float4 *state [[buffer(4)]], device Trait *trait [[buffer(5)]],
                   constant Kind *kinds [[buffer(6)]], device const uint *slot [[buffer(7)]],
                   device const float4 *speed [[buffer(8)]], device atomic_uint *stats [[buffer(9)]],
                   device const float *dist [[buffer(10)]], threadgroup float4 *part [[threadgroup(0)]],
                   uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    Batch b = batch[g];
    int3 nb = s.nb.xyz, home = corner(b.block, nb), from = home - 1;
    // Preload the 27 neighbor block slots into part[0..26].x (0 extra TG bytes; cuts 512 global slot[] loads to 27).
    if (t < 27u) {
        int3 bb = home / 4 + int3(t % 3u, (t / 3u) % 3u, t / 9u) - 1;
        uint sl = all(bb >= 0) && all(bb < nb) ? slot[block_at(bb, nb)] : NONE;
        part[t].x = as_type<float>(sl);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int3 c0 = from + int3(t & 7u, (t >> 3) & 7u, t >> 6);
    int3 b0 = (c0 - home + 4) >> 2;
    uint at0 = as_type<uint>(part[uint(b0.z * 9 + b0.y * 3 + b0.x)].x);
    uint k1 = t + 256u;
    int3 c1 = from + int3(k1 & 7u, (k1 >> 3) & 7u, k1 >> 6);
    int3 b1 = (c1 - home + 4) >> 2;
    uint at1 = as_type<uint>(part[uint(b1.z * 9 + b1.y * 3 + b1.x)].x);
    float4 v0 = at0 != NONE ? speed[at0 * 64 + node(c0 & 3)] : float4(0);
    float4 v1 = at1 != NONE ? speed[at1 * 64 + node(c1 & 3)] : float4(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    part[t] = v0;
    part[k1] = v1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint my_speed = 0, my_stray = 0, my_dead = 0;
    if (t < b.count) {
        uint i = b.first + t;
        Trait tr = trait[i];
        if (tr.born <= s.step && !(tr.kind & HELD)) {
            constant Kind &kind = kinds[tr.kind & 0xffff];
            float3 x = float3(spot[i].x);
            float4 m0 = motion[i * 3], m1 = motion[i * 3 + 1], m2 = motion[i * 3 + 2];
            bool came_bad = !sound(m0.xyz) || !sound(float3(m0.w, m1.x, m1.y)) ||
                            !sound(float3(m1.z, m1.w, m2.x)) || !sound(m2.yzw);
            float3 old = m0.xyz;
            Weights k = weigh(x);
            int3 l = k.base - from;
            float3 v = 0, gx = 0, gy = 0, gz = 0, rise = 0;
            float dense = 0, held = 0;
            bool need_rise = kind.settle > 0 || kind.pieces > 0 || (tr.kind & FREE);
            float wx0 = k.w[0].x, wx1 = k.w[1].x, wx2 = k.w[2].x;
            float dwx0 = wx0 * (-k.f.x), dwx1 = wx1 * (1.0f - k.f.x), dwx2 = wx2 * (2.0f - k.f.x);
            for (int z = 0; z < 3; z++) {
                float3 vz = 0, gxz = 0, gyz = 0;
                float dz_dense = 0, dz_held = 0, rzx = 0, rzy = 0;
                uint zb = uint(l.z + z) * 64u;
                for (int y = 0; y < 3; y++) {
                    uint base_j = zb + uint(l.y + y) * 8u + uint(l.x);
                    float4 q0 = part[base_j], q1 = part[base_j + 1], q2 = part[base_j + 2];
                    float3 vy = wx0 * q0.xyz + wx1 * q1.xyz + wx2 * q2.xyz;
                    float3 gxy = dwx0 * q0.xyz + dwx1 * q1.xyz + dwx2 * q2.xyz;
                    float aw0 = abs(q0.w), aw1 = abs(q1.w), aw2 = abs(q2.w);
                    float dy_dense = wx0 * aw0 + wx1 * aw1 + wx2 * aw2;
                    float dy_held = (q0.w < 0 ? wx0 : 0.0f) + (q1.w < 0 ? wx1 : 0.0f) + (q2.w < 0 ? wx2 : 0.0f);
                    float wy = k.w[y].y, dwy = wy * (float(y) - k.f.y);
                    vz += wy * vy;
                    gxz += wy * gxy;
                    gyz += dwy * vy;
                    dz_dense += wy * dy_dense;
                    dz_held += wy * dy_held;
                    if (need_rise) {
                        rzx += wy * (dwx0 * aw0 + dwx1 * aw1 + dwx2 * aw2);
                        rzy += dwy * dy_dense;
                    }
                }
                float wz = k.w[z].z, dwz = wz * (float(z) - k.f.z);
                v += wz * vz;
                gx += wz * gxz;
                gy += wz * gyz;
                gz += dwz * vz;
                dense += wz * dz_dense;
                held += wz * dz_held;
                if (need_rise) rise += float3(wz * rzx, wz * rzy, dwz * dz_dense);
            }
            float s4 = 4.0f / s.h;
            gx *= s4;
            gy *= s4;
            gz *= s4;
            float3x3 c = float3x3(float3(gx.x, gy.x, gz.x), float3(gx.y, gy.y, gz.y), float3(gx.z, gy.z, gz.z));
            if (need_rise) rise *= s4;
            dense *= s.mass / kind.density / 8;
            // Grains with next to no company fly on their own instead of moving as a lump.
            // What has torn and bears no weight comes apart sooner, the more so the more its material spreads.
            float4 s0 = state[i * 2], s1 = state[i * 2 + 1];
            State p = {{s0.x, s0.y, s0.z, s0.w, s1.x, s1.y}, s1.z, s1.w};
            float torn = kind.bond > 0 ? 1 - exp(-p.harm / kind.brittle) : 1, sooner = p.gap > 0 ? kind.spread * torn : 0;
            float alone = held > 0 ? 0 : 1 - smoothstep(0.04f + 0.3f * sooner, 0.12f + 0.6f * sooner, dense);
            if (kind.settle > 0 && torn > 0) {
                // Torn material has forgotten how much room it took while it flew. It must come to lie as closely as before it
                // may bear a load, or heaps stand that are mostly air. Near a surface half of what is around is missing; how
                // fast the amount changes from place to place says how much.
                float true_dense = min(dense + 0.7f * length(rise) * s.h * s.mass / kind.density / 8, 1.0f),
                      room = -log(max(true_dense, 0.2f)) - 0.1f;
                if (room > 0) p.gap = max(p.gap, kind.settle * torn * room);
                // And no more room than there is: what landed from the air took some without pushing anyone.
                float most = max(room + 0.1f, 0.0f);
                if (p.gap > most) p.gap = mix(p.gap, most, kind.settle * torn);
                // Closer than it was ever pressed: grains landed inside each other, and no strain knows of it. It pushes until
                // they have made room, gently, or it would burst.
                float over = log(max(dense, 0.2f)) + min(p.gap, 0.0f), vol = p.e[0] + p.e[1] + p.e[2];
                if (over > 0 && held <= 0) {
                    float push = max(min(over, 0.07f) * torn + min(vol, 0.0f), 0.0f) / 3;
                    p.e[0] -= push;
                    p.e[1] -= push;
                    p.e[2] -= push;
                }
            }
            // A grid makes all blows dull: what is struck or torn off moves on with its neighbors, and nothing ever bounces
            // away. Some of what tears where there is room leaves as pieces instead. They take their speed from how fast the
            // snow is pulled apart there, some much more than others, and fly alone until they land.
            float3 out = need_rise && length(rise) > 0 ? -normalize(rise) : float3(0);
            bool free = tr.kind & FREE;
            if (free) {
                bool lands = held > 0.4f || (dense > 0.1f && dot(old - v, out) < 0);
                if (lands) {
                    tr.kind &= ~FREE;
                    trait[i].kind = tr.kind;
                    free = false;
                } else
                    alone = 1;
            } else if (kind.pieces > 0 && torn > 0.5f && p.gap > 0 && held < 0.3f && dense < 0.7f) {
                float3 a = lot(spot[i].id ^ 0x5bd1e995u), b2 = lot(spot[i].id * 31u + s.step);
                float dxy = 0.5f * (c[0].y + c[1].x), dyz = 0.5f * (c[1].z + c[2].y), dzx = 0.5f * (c[2].x + c[0].z);
                float tear = sqrt(c[0].x * c[0].x + c[1].y * c[1].y + c[2].z * c[2].z +
                                  2.0f * (dxy * dxy + dyz * dyz + dzx * dzx)) *
                             s.h;
                if (a.x * 0.5f + 0.5f < kind.pieces && tear > 0.3f) {
                    // Any way that leads out; speeds as measured for grains that a blow splashes out: exponential, and never
                    // more than that of the blow (Kok and others 2012).
                    float3 way = normalize(b2 + 1e-4f);
                    if (dot(way, out) < 0) way = -way;
                    old = v + way * min(-log(max(a.y * 0.5f + 0.5f, 0.02f)) * kind.toss * tear, length(v));
                    tr.kind |= FREE;
                    trait[i].kind = tr.kind;
                    free = true;
                    alone = 1;
                    for (int e = 0; e < 6; e++) p.e[e] = 0;
                }
            }
            if (alone > 0) {
                // Each has a size of its own, so air holds some back, and tumbles off to its own side.
                float3 own = lot(spot[i].id), g = s.gravity.xyz;
                float weight = dot(g, g);
                float3 aside = weight > 0 ? own - g * (dot(own, g) / weight) : 0;
                float3 fly = old + (g + aside * (0.5f * kind.spread * sqrt(weight) * min(length(old) * 0.4f, 1.0f))) * s.dt;
                float wide = wide_of(kind, own.z * 0.5f + 0.5f, free), heavy = kind.density / 0.6f,
                      hold = free ? air_plate(wide, wide * (1 - kind.flat), heavy, length(old)) : air(wide, heavy, length(old));
                v = mix(v, fly * exp(-kind.drag * hold * s.dt), alone);
                for (int e = 0; e < 3; e++) c[e] *= 1 - alone;
            }
            float stress[6];
            yield(kind, p, tr.vary, s.dt, c, stress);
            state[i * 2] = float4(p.e[0], p.e[1], p.e[2], p.e[3]);
            state[i * 2 + 1] = float4(p.e[4], p.e[5], p.gap, p.harm);
            float push = 4 * s.dt / (s.h * s.h * kind.density);
            float3 ma = c[0] - push * float3(stress[0], stress[3], stress[5]);
            float3 mb = c[1] - push * float3(stress[3], stress[1], stress[4]);
            float3 mc = c[2] - push * float3(stress[5], stress[4], stress[2]);
            motion[i * 3] = float4(v, ma.x);
            motion[i * 3 + 1] = float4(ma.y, ma.z, mb.x, mb.y);
            motion[i * 3 + 2] = float4(mb.z, mc.x, mc.y, mc.z);
            x += v * (s.dt / s.h);
            // The whole-number sums on the grid take what is no number for nothing at all, so a grain would lose its motion or
            // its stress and nobody would know. It shows as a speed beyond all sense instead, and stops the run.
            bool bad = came_bad || !sound(x) || !sound(v) || !sound(ma) || !sound(mb) || !sound(mc);
            if (bad) my_speed = 0xffffffffu;
            float3 end = float3(nb * 4) - 3;
            // A grain that something closed in on is set back a little at a time. Its speed stays, so this feeds no motion.
            // Those just at the surface are left alone: lifting them again and again makes a heap at rest sink.
            if (held > 0 && all(x > 2) && all(x < end)) {
                int3 o = int3(x);
                float3 f = x - float3(o), up = 0;
                float deep = 0;
                for (int j = 0; j < 8; j++) {
                    int3 e = int3(j & 1, j >> 1 & 1, j >> 2);
                    float3 u = select(1 - f, f, e == 1), way = select(float3(-1), float3(1), e == 1);
                    float d = clamp(dist[place(o + e, nb)] / s.h, -3.0f, 3.0f);
                    deep += d * u.x * u.y * u.z;
                    up += d * way * float3(u.y * u.z, u.x * u.z, u.x * u.y);
                }
                float l = length(up);
                if (deep < -0.25 && l > 0.7) x += up / l * min(-0.25 - deep, 0.02f);
            }
            if (!all(x > 2) || !all(x < end)) {
                trait[i].born = DEAD;
                my_dead = 1;
            } else {
                // What lies against something solid has less snow around it, but is no looser for that.
                if (kind.settle > 0) dense /= max(1 - held, 0.3f);
                spot[i].x = packed_float3(x);
                trait[i].dense = dense;
                int3 r = int3(x - 0.5) - home;
                if (any(r < -1) || any(r > 4)) my_stray = 1;
                if (!bad) my_speed = uint(length(v) * 1024);
            }
        }
    }
    uint sg_speed = simd_max(my_speed);
    uint sg_dead = simd_sum(my_dead);
    uint sg_stray = simd_max(my_stray);
    if (simd_is_first()) {
        if (sg_stray) atomic_store_explicit(&stats[0], 1, memory_order_relaxed);
        if (sg_dead) atomic_fetch_add_explicit(&stats[3], sg_dead, memory_order_relaxed);
        if (sg_speed > atomic_load_explicit(&stats[5], memory_order_relaxed))
            atomic_fetch_max_explicit(&stats[5], sg_speed, memory_order_relaxed);
    }
}

// What is held does not move, but bears its share: its stress goes to the grid as it would at rest. `s.dt` may change
// from frame to frame.
kernel void hold(constant Bed &s [[buffer(0)]], device Motion *motion [[buffer(1)]],
                 device const State *state [[buffer(2)]], device const Trait *trait [[buffer(3)]],
                 constant Kind *kinds [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (!(trait[i].kind & HELD) || trait[i].born == DEAD) return;
    constant Kind &k = kinds[trait[i].kind & 0xffff];
    State p = state[i];
    float vol = p.e[0] + p.e[1] + p.e[2], push = -4 * s.dt / (s.h * s.h * k.density);
    float3 d = 2 * k.shear * (float3(p.e[0], p.e[1], p.e[2]) - vol / 3) + k.bulk * vol,
           o = 2 * k.shear * float3(p.e[3], p.e[4], p.e[5]);
    motion[i] = Motion{packed_float3(0), packed_float3(push * float3(d.x, o.x, o.z)),
                       packed_float3(push * float3(o.x, d.y, o.y)), packed_float3(push * float3(o.z, o.y, d.z))};
}

// ---- Things that move: each has its own grid of distances, laid into the big one where it is now.
kernel void lift(constant int4 &nb [[buffer(0)]], constant Mover &m [[buffer(1)]],
                 device const float *still [[buffer(2)]], device float *dist [[buffer(3)]],
                 device ushort *who [[buffer(4)]], uint3 id [[thread_position_in_grid]]) {
    ulong i = place(m.lo.xyz + int3(id), nb.xyz);
    dist[i] = still[i];
    who[i] = 0;
}
kernel void put(constant uint *from [[buffer(0)]], constant uint &at [[buffer(1)]], device uint *to [[buffer(2)]],
                uint i [[thread_position_in_grid]]) {
    to[at + i] = from[i];
}
kernel void stamp(constant int4 &nb [[buffer(0)]], constant Mover &m [[buffer(1)]],
                  device const float *own [[buffer(2)]], device float *dist [[buffer(3)]],
                  device ushort *who [[buffer(4)]], constant uint &index [[buffer(5)]],
                  uint3 id [[thread_position_in_grid]]) {
    int3 c = m.lo.xyz + int3(id);
    float4 g = float4(float3(c), 1);
    float3 p = float3(dot(m.r0, g), dot(m.r1, g), dot(m.r2, g));
    if (any(p < 0) || any(p > float3(m.n.xyz - 1))) return;
    int3 b = min(int3(p), m.n.xyz - 2);
    float3 t = p - float3(b);
    float d = 0;
    int row = m.n.x, slab = row * m.n.y, j = b.z * slab + b.y * row + b.x;
    for (int k = 0; k < 8; k++) {
        int3 e = int3(k & 1, k >> 1 & 1, k >> 2);
        float3 w = select(1 - t, t, e == 1);
        d += w.x * w.y * w.z * own[j + e.x + e.y * row + e.z * slab];
    }
    d *= m.scale;
    ulong i = place(c, nb.xyz);
    if (d < dist[i]) {
        dist[i] = d;
        who[i] = ushort(index);
    }
}
