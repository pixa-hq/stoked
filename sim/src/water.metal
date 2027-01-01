#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)

// Water as particles that carry the motion and a grid that keeps it from compressing.
//
// Every grid array is (n + 2)^3 with a ghost layer. Work goes by blocks of 8 x 4 x 4 cells, one threadgroup each,
// through lists of the blocks that matter: `full` holds particles, `live` is that and its neighbors.
// Particles sit in memory in the order of their cells. They are added to the grid as whole numbers, so the
// sums cannot depend on which thread came first, and a run repeats bit for bit.
struct Sea {
    int4 n, nb;
    float h, dt, lively, scale;
    int open;
    uint step, count, white;
    float4 origin, gravity;
    float spray, foam, bubbles, room_left;
    float time, frame, aerate, arrives;
    float4 froth, more;
}; // froth: size of its lumps in cells, relief, seconds a pattern lasts, unit of the weights; more: seconds foam rests
   // on quiet water (0: as long as any), seconds until solids are dry
struct Spot {
    packed_float3 x;
    uint id;
}; // cells from the corner
struct Motion {
    packed_float3 v;
    float air;
}; // m/s; how much air it is beating in
// Change of u, v, w per cell. a.w: how white with bubbles, 0 to 1. d.xyz and (b.w, c.w, d.w): how far the particle has
// come, in cells, since each of two patterns was last laid out.
struct Swirl {
    half4 a, b, c, d;
};
static_assert(sizeof(Spot) == 16 && sizeof(Motion) == 16 && sizeof(Swirl) == 32, "RECORDS in water.rs");
constant int3 BLOCK = int3(8, 4, 4);
constant float SHARE =
    1048576.0; // weights as whole numbers; on the grid s.froth.w instead, which is this unless cells are crowded
constant float DRAW = 6;  // per second, how fast floating foam gathers
constant float BURST = 5; // how much sooner a bubble at the surface goes than one inside the water
constant float REST = 8;  // particles in a full cell

static inline int at(int3 c, int3 n) { return ((c.z + 1) * (n.y + 2) + c.y + 1) * (n.x + 2) + c.x + 1; }
static inline int3 stride(int3 n) { return int3(1, n.x + 2, (n.x + 2) * (n.y + 2)); }
static inline int3 corner(uint b, int3 nb) {
    int i = int(b);
    return int3(i % nb.x, i / nb.x % nb.y, i / (nb.x * nb.y)) * BLOCK;
}
static inline uint key(int3 c, int3 nb) {
    int3 b = c / BLOCK, l = c - b * BLOCK;
    return uint(((b.z * nb.y + b.y) * nb.x + b.x) * 128 + (l.z * 4 + l.y) * 8 + l.x);
}
static inline float3 middle(int a) { return float3(a == 0 ? 0.0 : 0.5, a == 1 ? 0.0 : 0.5, a == 2 ? 0.0 : 0.5); }
static inline uint mixed(uint h) {
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return h;
}
static inline float chance(uint id, uint step, uint k) {
    return float(mixed(id * 0x9e3779b9u ^ mixed(step * 0x85ebca6bu + k)) >> 8) / 16777216.0;
}
#define LISTED                                                                                                         \
    device const uint *list [[buffer(0)]], uint3 group [[threadgroup_position_in_grid]],                               \
        uint3 l [[thread_position_in_threadgroup]]
#define CELL(N, NB)                                                                                                    \
    int3 c = corner(list[group.x], NB) + int3(l);                                                                      \
    if (any(c >= N)) return;                                                                                           \
    int i = at(c, N)

// ---- Running sums, and lists of blocks.
kernel void scan_sum(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],
                     constant uint &count [[buffer(2)]], uint g [[threadgroup_position_in_grid]],
                     uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     threadgroup uint *part [[threadgroup(0)]]) {
    uint i = g * 1024 + t * 4, s = 0;
    for (uint k = i; k < i + 4; k++) s += k < count ? in[k] : 0;
    part[sg] = simd_sum(s);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        uint sum = 0;
        for (uint k = 0; k < 8; k++) sum += part[k];
        out[g] = sum;
    }
}
// Each entry becomes the sum of all before it. `carry` holds that sum for the start of each run of 1024.
kernel void scan_spread(device uint *x [[buffer(0)]], device const uint *carry [[buffer(1)]],
                        constant uint &count [[buffer(2)]], constant uint &top [[buffer(3)]],
                        uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], threadgroup uint *part [[threadgroup(0)]]) {
    uint i = g * 1024 + t * 4;
    uint4 v = 0;
    for (uint k = 0; k < 4; k++) v[k] = i + k < count ? x[i + k] : 0;
    uint own = v.x + v.y + v.z + v.w, before = simd_prefix_exclusive_sum(own), all = simd_sum(own);
    part[sg] = all;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    before += top ? 0 : carry[g];
    for (uint k = 0; k < sg; k++) before += part[k];
    for (uint k = 0; k < 4; k++) {
        if (i + k < count) x[i + k] = before;
        before += v[k];
    }
}
kernel void find_full(constant Sea &s [[buffer(0)]], device const uint *start [[buffer(1)]],
                      device uint *flag [[buffer(2)]], uint b [[thread_position_in_grid]]) {
    flag[b] = start[b * 128 + 128] > start[b * 128];
}
kernel void find_live(constant Sea &s [[buffer(0)]], device const uint *start [[buffer(1)]],
                      device uint *flag [[buffer(2)]], uint3 id [[thread_position_in_grid]]) {
    int3 b = int3(id), nb = s.nb.xyz;
    uint any = 0;
    for (int k = 0; k < 27 && !any; k++) {
        int3 q = b + int3(k % 3, k / 3 % 3, k / 9) - 1;
        if (all(q >= 0) && all(q < nb)) {
            uint j = ((q.z * nb.y + q.y) * nb.x + q.x) * 128;
            any = start[j + 128] > start[j];
        }
    }
    flag[(b.z * nb.y + b.y) * nb.x + b.x] = any;
}
// `flag` now holds places in the list; the last entry is how many there are.
kernel void make_list(device const uint *flag [[buffer(0)]], device uint *list [[buffer(1)]],
                      device uint *args [[buffer(2)]], constant uint &count [[buffer(3)]],
                      uint b [[thread_position_in_grid]]) {
    if (b == count) {
        args[0] = flag[b];
        args[1] = args[2] = 1;
    } else if (flag[b + 1] > flag[b])
        list[flag[b]] = b;
}
kernel void coarse_list(LISTED, constant int3 &nb [[buffer(1)]], constant int3 &mb [[buffer(2)]],
                        device atomic_uint *flag [[buffer(3)]], device uint *out [[buffer(4)]],
                        device atomic_uint *args [[buffer(5)]]) {
    int3 b = corner(list[group.x], nb) / BLOCK / 2;
    uint j = (b.z * mb.y + b.y) * mb.x + b.x;
    if (atomic_exchange_explicit(&flag[j], 1, memory_order_relaxed) == 0)
        out[atomic_fetch_add_explicit(args, 1, memory_order_relaxed)] = j;
}
kernel void coarse_unlist(LISTED, device uint *flag [[buffer(1)]]) { flag[list[group.x]] = 0; }
kernel void zero_args(device uint *args [[buffer(0)]], constant uint &one [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    args[0] = 0;
    args[1] = args[2] = 1;
}
// Blocks no longer in use must read as air.
kernel void forget(LISTED, constant int4 &n [[buffer(1)]], constant int4 &nb [[buffer(2)]],
                   device float *x [[buffer(3)]], device float *diag [[buffer(4)]], device uint *links [[buffer(5)]]) {
    CELL(n.xyz, nb.xyz);
    x[i] = 0;
    diag[i] = 0;
    links[i] = 0;
}
kernel void forget_top(LISTED, constant int4 &n [[buffer(1)]], constant int4 &nb [[buffer(2)]],
                       device float *crash [[buffer(3)]], device float *d [[buffer(4)]],
                       device uchar *wet [[buffer(5)]], device float *rho [[buffer(6)]],
                       device uchar *layer [[buffer(7)]]) {
    CELL(n.xyz, nb.xyz);
    crash[i] = 0;
    d[i] = 0;
    wet[i] = 0;
    rho[i] = 0;
    layer[i * 3] = layer[i * 3 + 1] = layer[i * 3 + 2] = 255;
}

// ---- Solids: signed distance at cell corners, in cells, positive outside.
struct Solid {
    float4 r0, r1, r2, spin, speed, turn;
    int4 n, lo, hi;
    float4 low;
}; // grid to object; how it moves; its own distance grid
kernel void solid_start(constant Sea &s [[buffer(0)]], device const float *still [[buffer(1)]],
                        device float *dist [[buffer(2)]], device packed_float3 *push [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    dist[i] = still[i];
    push[i] = float3(0);
}
// Its distance at a corner, from its own grid.
static inline float own_at(constant Solid &o, device const float *own, float3 p) {
    float3 t = clamp(p, 0.0, float3(o.n.xyz - 1));
    int3 b = min(int3(t), o.n.xyz - 2);
    t -= float3(b);
    int row = o.n.x, slab = row * o.n.y, j = (b.z * o.n.y + b.y) * o.n.x + b.x;
    float d = 0;
    for (int k = 0; k < 8; k++) {
        int3 e = int3(k & 1, k >> 1 & 1, k >> 2);
        float3 w = select(1 - t, t, e == 1);
        d += w.x * w.y * w.z * own[j + e.x + e.y * row + e.z * slab];
    }
    return d;
}
static inline float3 own_place(constant Solid &o, int3 c) {
    float4 g = float4(float3(c), 1);
    return float3(dot(o.r0, g), dot(o.r1, g), dot(o.r2, g));
}
// Whether this solid, `d` away, is the nearest so far at a corner; then the corner takes its distance, and near by its
// speed too.
static inline bool nearest(constant Sea &s, constant Solid &o, float d, device float *dist, device packed_float3 *push,
                           int3 c) {
    int i = at(c, s.n.xyz);
    bool first = d < dist[i];
    // A wide band, so that water about to be hit already knows how fast the object comes.
    if (d < 3 && first) push[i] = o.speed.xyz + cross(o.turn.xyz, s.origin.xyz + float3(c) * s.h - o.spin.xyz);
    dist[i] = min(dist[i], d);
    return first;
}
kernel void solid_move(constant Sea &s [[buffer(0)]], constant Solid &o [[buffer(1)]],
                       device const float *own [[buffer(2)]], device float *dist [[buffer(3)]],
                       device packed_float3 *push [[buffer(4)]], uint3 id [[thread_position_in_grid]]) {
    int3 c = o.lo.xyz + int3(id);
    if (any(c > o.hi.xyz)) return;
    nearest(s, o, own_at(o, own, own_place(o, c)), dist, push, c);
}
// The same where water pushes back: `who` keeps whose surface is nearest, 0 for all that is not pushed. Solids come one
// after another, so on a tie the first one stays.
kernel void solid_who(constant Sea &s [[buffer(0)]], constant Solid &o [[buffer(1)]],
                      device const float *own [[buffer(2)]], device float *dist [[buffer(3)]],
                      device packed_float3 *push [[buffer(4)]], device uint *who [[buffer(5)]],
                      uint3 id [[thread_position_in_grid]]) {
    int3 c = o.lo.xyz + int3(id);
    if (any(c > o.hi.xyz)) return;
    if (nearest(s, o, own_at(o, own, own_place(o, c)), dist, push, c)) who[at(c, s.n.xyz)] = 0;
}
// A piece that is pushed is convex: its distance is that from its farthest plane, exact inside and in front of its
// faces. A grid of its own would round its edges off by a third of a cell, and water would run past them.
kernel void piece_move(constant Sea &s [[buffer(0)]], constant Solid &o [[buffer(1)]],
                       device const float4 *planes [[buffer(2)]], device float *dist [[buffer(3)]],
                       device packed_float3 *push [[buffer(4)]], device uint *who [[buffer(5)]],
                       uint3 id [[thread_position_in_grid]]) {
    int3 c = o.lo.xyz + int3(id);
    if (any(c > o.hi.xyz)) return;
    float3 p = own_place(o, c);
    float d = -100;
    for (int k = o.lo.w; k < o.hi.w; k++) d = max(d, dot(planes[k].xyz, p) - planes[k].w);
    // Where it only touches what stands there already, that keeps the corner.
    int i = at(c, s.n.xyz);
    bool mine = d < dist[i] - 1e-3;
    nearest(s, o, d, dist, push, c);
    if (mine) who[i] = uint(o.n.w);
}
kernel void who_none(device uint *who [[buffer(0)]], uint i [[thread_position_in_grid]]) { who[i] = 0; }
// Particles keep KEEP cells away from solids (see `move`). A cell with no point that far from them can hold none: it
// counts as solid, whatever sliver of it is free. Were its faces open, water would flow into it for ever and the
// particles would pile up in front. Neither infinite nor "not a number". By its bits: a compiler that is told to be
// fast may take `isfinite` for always true.
static bool sound(float x) { return (as_type<uint>(x) & 0x7f800000u) != 0x7f800000u; }
static bool sound(float3 x) { return sound(x.x) && sound(x.y) && sound(x.z); }
constant float KEEP = 0.08;
static bool roomy(device const float *dist, int3 n, int3 c) {
    if (any(c < 0) || any(c >= n)) return true;
    int i = at(c, n);
    int3 e = stride(n);
    float most = -1;
    for (int k = 0; k < 8; k++) most = max(most, dist[i + (k & 1) + (k >> 1 & 1) * e.y + (k >> 2) * e.z]);
    return most > KEEP;
}
static inline float share(float4 a) {
    float4 p = max(a, 0.0);
    float t = dot(abs(a), float4(1));
    return t > 0 ? dot(p, float4(1)) / t : 0;
}
// How open each low face is, in sixteenths, five bits an axis; then how much of the cell is not solid, in 255ths.
kernel void solid_faces(constant Sea &s [[buffer(0)]], device const float *dist [[buffer(1)]],
                        device uint *gate [[buffer(2)]], uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id), n = s.n.xyz, e = stride(n);
    int i = at(c, n);
    uint out = 0;
    bool here = roomy(dist, n, c);
    for (int a = 0; a < 3; a++) {
        int3 b = c;
        b[a] -= 1;
        int p = e[(a + 1) % 3], q = e[(a + 2) % 3];
        if (c[(a + 1) % 3] >= n[(a + 1) % 3] || c[(a + 2) % 3] >= n[(a + 2) % 3]) continue;
        bool shut = (c[a] == 0 && !(s.open >> (2 * a) & 1)) || (c[a] == n[a] && !(s.open >> (2 * a + 1) & 1));
        float f =
            shut || !here || !roomy(dist, n, b) ? 0 : share(float4(dist[i], dist[i + p], dist[i + q], dist[i + p + q]));
        // Water does not get through a gap much smaller than a cell.
        out |= uint(f < 0.25 ? 0 : rint(f * 16)) << (5 * a);
    }
    if (all(c < n) && here) {
        float4 lo = float4(dist[i], dist[i + 1], dist[i + e.y], dist[i + e.y + 1]),
               hi = float4(dist[i + e.z], dist[i + e.z + 1], dist[i + e.z + e.y], dist[i + e.z + e.y + 1]);
        float t = dot(abs(lo) + abs(hi), float4(1));
        out |= uint(rint(255 * (t > 0 ? dot(max(lo, 0.0) + max(hi, 0.0), float4(1)) / t : 0))) << 16;
    }
    gate[i] = out;
}
static inline float gap(uint k, int a) { return float(k >> (5 * a) & 31) * 0.0625; }
static inline float space(uint k) { return float(k >> 16 & 255) / 255; }
static float solid_at(device const float *dist, int3 n, float3 x, thread float3 &normal) {
    x = clamp(x, 0.0, float3(n) - 1e-3);
    int3 c = int3(x), e = stride(n);
    float3 t = x - float3(c);
    int i = at(c, n);
    float4 a = float4(dist[i], dist[i + e.y], dist[i + e.z], dist[i + e.y + e.z]),
           b = float4(dist[i + 1], dist[i + 1 + e.y], dist[i + 1 + e.z], dist[i + 1 + e.y + e.z]);
    float4 w = float4((1 - t.y) * (1 - t.z), t.y * (1 - t.z), (1 - t.y) * t.z, t.y * t.z), m = mix(a, b, t.x);
    normal = float3(dot(b - a, w), mix(m.y - m.x, m.w - m.z, t.z), mix(m.z - m.x, m.w - m.y, t.y));
    return dot(m, w);
}
static float3 push_at(device const packed_float3 *push, int3 n, float3 x) {
    return push[at(clamp(int3(rint(x)), int3(0), n), n)];
}

// ---- Particles to grid. One block a threadgroup: add up locally, then hand over the total.
constant int3 PAD = int3(10, 6, 6);
constant int NODES = 360;
kernel void gather(LISTED, constant Sea &s [[buffer(1)]], device const uint *start [[buffer(2)]],
                   device const Spot *spot [[buffer(3)]], device const Motion *motion [[buffer(4)]],
                   device const Swirl *swirl [[buffer(5)]], device atomic_int *sum [[buffer(6)]],
                   uint t [[thread_index_in_threadgroup]], threadgroup atomic_int *tile [[threadgroup(0)]]) {
    for (int j = t; j < NODES * 8; j += 256) atomic_store_explicit(&tile[j], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint b = list[group.x], end = start[b * 128 + 128];
    int3 base = corner(b, s.nb.xyz) - 1;
    float fw = s.froth.w, sc = s.scale;
    for (uint p = start[b * 128] + t; p < end; p += 256) {
        float3 x = spot[p].x, v = motion[p].v;
        Swirl m = swirl[p];
        float3 slope[3] = {float3(m.a.xyz), float3(m.b.xyz), float3(m.c.xyz)};
        float3 c0f = floor(x), chf = floor(x - 0.5f);
        float3 f0 = x - c0f, fh = (x - 0.5f) - chf;
        int3 q0 = int3(c0f) - base, qh = int3(chf) - base;
        float wx0[2] = {1.0f - f0.x, f0.x}, wy0[2] = {1.0f - f0.y, f0.y}, wz0[2] = {1.0f - f0.z, f0.z};
        float wxh[2] = {1.0f - fh.x, fh.x}, wyh[2] = {1.0f - fh.y, fh.y}, wzh[2] = {1.0f - fh.z, fh.z};
        // Velocity axes a = 0, 1, 2
        for (int a = 0; a < 3; a++) {
            int3 q = int3(a == 0 ? q0.x : qh.x, a == 1 ? q0.y : qh.y, a == 2 ? q0.z : qh.z);
            float3 f = float3(a == 0 ? f0.x : fh.x, a == 1 ? f0.y : fh.y, a == 2 ? f0.z : fh.z);
            float wx[2] = {a == 0 ? wx0[0] : wxh[0], a == 0 ? wx0[1] : wxh[1]};
            float wy[2] = {a == 1 ? wy0[0] : wyh[0], a == 1 ? wy0[1] : wyh[1]};
            float wz[2] = {a == 2 ? wz0[0] : wzh[0], a == 2 ? wz0[1] : wzh[1]};
            float3 sl = slope[a];
            float dx[2] = {-f.x, 1.0f - f.x}, dy[2] = {-f.y, 1.0f - f.y}, dz[2] = {-f.z, 1.0f - f.z};
            int base_node = (q.z * 6 + q.y) * 10 + q.x;
            int off_w = a * NODES, off_u = (3 + a) * NODES;
            for (int ez = 0; ez < 2; ez++) {
                float uz = sl.z * dz[ez];
                for (int ey = 0; ey < 2; ey++) {
                    float uzy = sl.y * dy[ey] + uz;
                    float wzy = wz[ez] * wy[ey];
                    int row = base_node + ez * 60 + ey * 10;
                    float w_0 = wzy * wx[0], w_1 = wzy * wx[1];
                    float u_0 = v[a] + (sl.x * dx[0] + uzy);
                    float u_1 = v[a] + (sl.x * dx[1] + uzy);
                    atomic_fetch_add_explicit(&tile[off_w + row], int(rint(w_0 * fw)), memory_order_relaxed);
                    atomic_fetch_add_explicit(&tile[off_u + row], int(rint(w_0 * u_0 * sc)), memory_order_relaxed);
                    atomic_fetch_add_explicit(&tile[off_w + row + 1], int(rint(w_1 * fw)), memory_order_relaxed);
                    atomic_fetch_add_explicit(&tile[off_u + row + 1], int(rint(w_1 * u_1 * sc)), memory_order_relaxed);
                }
            }
        }
        // Density & bubbles (a = 3)
        int base_node = (qh.z * 6 + qh.y) * 10 + qh.x;
        float air = float(m.a.w);
        bool has_air = air != 0.0f;
        for (int ez = 0; ez < 2; ez++) {
            for (int ey = 0; ey < 2; ey++) {
                float wzy = wzh[ez] * wyh[ey];
                int row = base_node + ez * 60 + ey * 10;
                float w_0 = wzy * wxh[0], w_1 = wzy * wxh[1];
                atomic_fetch_add_explicit(&tile[6 * NODES + row], int(rint(w_0 * fw)), memory_order_relaxed);
                atomic_fetch_add_explicit(&tile[6 * NODES + row + 1], int(rint(w_1 * fw)), memory_order_relaxed);
                if (has_air) {
                    atomic_fetch_add_explicit(&tile[7 * NODES + row], int(rint(w_0 * air * fw)), memory_order_relaxed);
                    atomic_fetch_add_explicit(&tile[7 * NODES + row + 1], int(rint(w_1 * air * fw)),
                                              memory_order_relaxed);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = t; j < NODES; j += 256) {
        int3 c = base + int3(j % 10, j / 10 % 6, j / 60);
        int i = at(c, s.n.xyz) * 8;
        if (any(c < -1) || any(c > s.n.xyz)) continue;
        for (int k = 0; k < 8; k++) {
            int v = atomic_load_explicit(&tile[k * NODES + j], memory_order_relaxed);
            if (v) atomic_fetch_add_explicit(&sum[i + k], v, memory_order_relaxed);
        }
    }
}
// Speeds on faces from the totals, which go back to zero for the next step. layer 0: known, 255: not.
constant float NEW = 1e9; // in `old`: no water was here to have a speed
kernel void settle(LISTED, constant Sea &s [[buffer(1)]], device int *sum [[buffer(2)]],
                   device packed_float3 *u [[buffer(3)]], device packed_float3 *old [[buffer(4)]],
                   device float *rho [[buffer(5)]], device uchar *layer [[buffer(6)]],
                   device const uint *gate [[buffer(7)]], device uchar *wet [[buffer(8)]],
                   device const uint *start [[buffer(9)]], device float *bubbly [[buffer(10)]]) {
    int3 n = s.n.xyz, nb = s.nb.xyz, base = corner(list[group.x], nb), c = base + int3(l);
    int i = at(c, n);
    float3 v = 0, was = NEW;
    for (int a = 0; a < 3; a++) {
        float w = float(sum[i * 8 + a]) / s.froth.w;
        bool some = w > 1e-4;
        v[a] = some ? float(sum[i * 8 + 3 + a]) / s.scale / w : 0;
        if (some) was[a] = v[a];
        layer[i * 3 + a] = some ? 0 : 255;
    }
    // Weight that would have fallen into solids counts as missing, not as empty.
    float near = 0;
    if (all(c > 0) && all(c < n - 1)) {
        int3 e = stride(n);
        uint ssum = 0;
        for (int dz = -1; dz <= 1; dz++) {
            uint wz = dz == 0 ? 6u : 1u;
            int iz = i + dz * e.z;
            for (int dy = -1; dy <= 1; dy++) {
                uint wzy = wz * (dy == 0 ? 6u : 1u);
                int izy = iz + dy * e.y;
                ssum += wzy * ((gate[izy - 1] >> 16 & 255u) + 6u * (gate[izy] >> 16 & 255u) +
                               (gate[izy + 1] >> 16 & 255u));
            }
        }
        near = float(ssum) / (512.0f * 255.0f);
    } else {
        for (int k = 0; k < 27; k++) {
            int3 e = int3(k % 3, k / 3 % 3, k / 9) - 1, q = c + e;
            float3 w = select(float3(0.75), float3(0.125), e != 0);
            if (all(q >= 0) && all(q < n))
                near += w.x * w.y * w.z * space(gate[at(q, n)]);
            else {
                bool leaves = false;
                for (int a = 0; a < 3; a++)
                    leaves |= (q[a] < 0 && s.open >> (2 * a) & 1) || (q[a] >= n[a] && s.open >> (2 * a + 1) & 1);
                if (leaves) near += w.x * w.y * w.z;
            }
        }
    }
    float r = float(sum[i * 8 + 6]) / s.froth.w / REST / max(near, 0.1);
    bubbly[i] = float(sum[i * 8 + 7]) / s.froth.w / REST / max(near, 0.1);
    for (int k = 0; k < 8; k++) sum[i * 8 + k] = 0;
    uint b = list[group.x];
    rho[i] = r;
    u[i] = v;
    old[i] = was;
    wet[i] = r > 0.5 && space(gate[i]) > 0.02 && start[b * 128 + 128] > start[b * 128];
}
// The far ghost faces of the grid belong to no block.
kernel void settle_edge(constant Sea &s [[buffer(0)]], constant int &a [[buffer(1)]], device int *sum [[buffer(2)]],
                        device packed_float3 *u [[buffer(3)]], device packed_float3 *old [[buffer(4)]],
                        device uchar *layer [[buffer(5)]], uint3 id [[thread_position_in_grid]]) {
    int3 c, n = s.n.xyz;
    c[a] = id.z == 0 ? -1 : n[a];
    c[(a + 1) % 3] = int(id.x) - 1;
    c[(a + 2) % 3] = int(id.y) - 1;
    int i = at(c, n);
    if (c[a] == n[a] && c[(a + 1) % 3] >= 0 && c[(a + 1) % 3] < n[(a + 1) % 3] && c[(a + 2) % 3] >= 0 &&
        c[(a + 2) % 3] < n[(a + 2) % 3]) {
        float w = float(sum[i * 8 + a]) / s.froth.w;
        float3 v = 0;
        v[a] = w > 1e-4 ? float(sum[i * 8 + 3 + a]) / s.scale / w : 0;
        u[i] = v;
        old[i] = w > 1e-4 ? v : float3(NEW);
        layer[i * 3] = layer[i * 3 + 1] = layer[i * 3 + 2] = 255;
        if (w > 1e-4) layer[i * 3 + a] = 0;
    }
    for (int k = 0; k < 8; k++) sum[i * 8 + k] = 0;
}
kernel void fall(LISTED, constant Sea &s [[buffer(1)]], device packed_float3 *u [[buffer(2)]],
                 device const uchar *layer [[buffer(3)]]) {
    int i = at(corner(list[group.x], s.nb.xyz) + int3(l), s.n.xyz);
    float3 v = u[i];
    for (int a = 0; a < 3; a++)
        if (layer[i * 3 + a] == 0) v[a] += s.dt * s.gravity[a];
    u[i] = v;
}

// ---- Pressure. `links` holds the openings toward cells that also hold water, as the gas does; `diag` adds those
// toward open air, divided by how far away the surface is, so that the surface may lie anywhere between two cells.
// diag: > 0 water, 0 air, < 0 solid.
constant uint ALL_OPEN = 0x21084210u;
static inline float open(uint k, int f) { return float(k >> (5 * f) & 31u) * 0.0625; }
static inline float total(uint k) {
    return k == ALL_OPEN ? 6.0f : open(k, 0) + open(k, 1) + open(k, 2) + open(k, 3) + open(k, 4) + open(k, 5);
}
static inline float around(device const float *q, int i, int3 e, uint k) {
    if (k == ALL_OPEN)
        return (q[i - 1] + q[i + 1]) + (q[i - e.y] + q[i + e.y]) + (q[i - e.z] + q[i + e.z]);
    if (k == 0u) return 0.0f;
    return open(k, 0) * q[i - 1] + open(k, 1) * q[i + 1] + open(k, 2) * q[i - e.y] + open(k, 3) * q[i + e.y] +
           open(k, 4) * q[i - e.z] + open(k, 5) * q[i + e.z];
}
kernel void init_diag(constant int4 &n [[buffer(0)]], constant int &open_sides [[buffer(1)]],
                      device float *diag [[buffer(2)]], uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id);
    if (any(c >= n.xyz + 2)) return;
    bool shut = (c.x == 0 && !(open_sides & 1)) || (c.x == n.x + 1 && !(open_sides & 2)) ||
                (c.y == 0 && !(open_sides & 4)) || (c.y == n.y + 1 && !(open_sides & 8)) ||
                (c.z == 0 && !(open_sides & 16)) || (c.z == n.z + 1 && !(open_sides & 32));
    diag[(c.z * (n.y + 2) + c.y) * (n.x + 2) + c.x] = shut ? -1.0f : 0.0f;
}
static inline float reach(float here, float there) {
    return clamp((here - 0.5) / max(here - there, 1e-3f), 0.1f, 1.0f);
}
kernel void connect(LISTED, constant Sea &s [[buffer(1)]], device const uint *gate [[buffer(2)]],
                    device const uchar *wet [[buffer(3)]], device const float *rho [[buffer(4)]],
                    device uint *links [[buffer(5)]], device float *diag [[buffer(6)]], device float *q [[buffer(7)]],
                    device float *q2 [[buffer(8)]], device const packed_float3 *push [[buffer(9)]]) {
    int3 n = s.n.xyz, e = stride(n), c = corner(list[group.x], s.nb.xyz) + int3(l);
    int i = at(c, n);
    uint k = 0;
    float d = 0;
    bool driven = wet[i] == 2 || any(float3(push[i]) != 0 || float3(push[i + e.x + e.y + e.z]) != 0);
    if (wet[i])
        for (int f = 0; f < 6; f++) {
            int a = f / 2, j = f & 1 ? i + e[a] : i - e[a];
            uint g = gate[f & 1 ? j : i] >> (5 * a) & 31;
            if (!g) continue;
            if (wet[j]) {
                k |= g << (5 * f);
                d += g * 0.0625;
            } else
                d += g * 0.0625 / reach(rho[i], rho[j]);
        }
    // Water shut in by something that moves has nowhere to go and no pressure would do: let it give a little.
    if (driven && d > 0) d += 1e-3;
    links[i] = k;
    diag[i] = d > 0 ? d : space(gate[i]) <= 0.02 ? -1 : 0;
    if (d <= 0) q[i] = q2[i] = 0;
}
kernel void connect_coarse(LISTED, constant int4 &n [[buffer(1)]], constant int4 &m [[buffer(2)]],
                           constant int4 &mb [[buffer(3)]], device const uint *fine [[buffer(4)]],
                           device const float *fine_diag [[buffer(5)]], device uint *coarse [[buffer(6)]],
                           device float *diag [[buffer(7)]]) {
    CELL(m.xyz, mb.xyz);
    uint out = 0;
    float air = 0;
    int on = 0, shut = 0;
    for (int j = 0; j < 8; j++) {
        int o = at(c * 2 + int3(j & 1, j >> 1 & 1, j >> 2), n.xyz);
        float d = fine_diag[o];
        if (d < 0)
            shut++;
        else if (d > 0) {
            on++;
            float x = max(d - total(fine[o]), 0.0);
            air += x / (2 + x);
        }
    }
    for (int f = 0; f < 6; f++) {
        int a = f / 2;
        uint sum = 0;
        for (int q = 0; q < 4; q++) {
            int3 b = c * 2;
            b[a] += f & 1;
            b[(a + 1) % 3] += q & 1;
            b[(a + 2) % 3] += q >> 1;
            sum += fine[at(b, n.xyz)] >> (5 * f) & 31;
        }
        out |= sum / 4 << (5 * f);
    }
    coarse[i] = on ? out : 0;
    diag[i] = on ? max(total(out) + air, 1e-3f) : shut == 8 ? -1 : 0;
}
#define SUMS device float *dots
#define SUM(VALUE) dots[group.x * 4 + sg] = simd_sum(VALUE)
#define SG uint sg [[simdgroup_index_in_threadgroup]]
// Flow into each cell through its faces, solid parts moving with the solid. Also how hard water is running into water:
// air gets caught there. Fuses level-0 relax_zero into x.
kernel void residual_start(LISTED, constant Sea &s [[buffer(1)]], device const packed_float3 *u [[buffer(2)]],
                           device const uint *gate [[buffer(3)]], device const packed_float3 *push [[buffer(4)]],
                           device const uint *links [[buffer(5)]], device const float *diag [[buffer(6)]],
                           device const float *q [[buffer(7)]], device float *r [[buffer(8)]], SUMS [[buffer(9)]],
                           device float *crash [[buffer(10)]], device const uchar *wet [[buffer(11)]],
                           device float *x [[buffer(12)]], SG) {
    int3 n = s.n.xyz, e = stride(n), c = corner(list[group.x], s.nb.xyz) + int3(l);
    int i = at(c, n);
    float d = diag[i];
    float b = 0;
    if (d > 0)
        for (int a = 0; a < 3; a++) {
            int j = i + e[a], p = e[(a + 1) % 3], o = e[(a + 2) % 3];
            float lo = gap(gate[i], a), hi = gap(gate[j], a);
            float wl = 0.25 * (push[i][a] + push[i + p][a] + push[i + o][a] + push[i + p + o][a]),
                  wh = 0.25 * (push[j][a] + push[j + p][a] + push[j + o][a] + push[j + p + o][a]);
            b += lo * u[i][a] + (1 - lo) * wl - hi * u[j][a] - (1 - hi) * wh;
        }
    if (wet[i] == 2) {
        b += d > 0 ? crash[i] : 0;
        crash[i] = 0;
    } else
        crash[i] = max(b, 0.0);
    float ri = d > 0 ? b - (d * q[i] - around(q, i, e, links[i])) : 0;
    r[i] = ri;
    x[i] = d > 0 && ((c.x + c.y + c.z) & 1) == 0 ? ri / d : 0;
    SUM(b * b);
}
// Particles bunched up or thinned out: how far to shift them. Same matrix, other right-hand side.
kernel void shift_start(LISTED, constant Sea &s [[buffer(1)]], device const float *rho [[buffer(2)]],
                        device const uint *links [[buffer(3)]], device const float *diag [[buffer(4)]],
                        device float *q [[buffer(5)]], device float *r [[buffer(6)]], SUMS [[buffer(7)]],
                        device float *x [[buffer(8)]], SG) {
    int3 n = s.n.xyz, c = corner(list[group.x], s.nb.xyz) + int3(l);
    int i = at(c, n);
    float d = diag[i];
    float b = 0;
    if (d > 0) {
        b = clamp(rho[i] - 1, -0.5f, 0.5f);
        if (d > total(links[i]) + 1e-4) b = max(b, 0.0f);
    }
    q[i] = 0;
    r[i] = b;
    x[i] = d > 0 && ((c.x + c.y + c.z) & 1) == 0 ? b / d : 0;
    SUM(b * b);
}
kernel void relax(LISTED, constant int4 &n [[buffer(1)]], constant int4 &nb [[buffer(2)]],
                  constant int &color [[buffer(3)]], device float *x [[buffer(4)]], device const float *b [[buffer(5)]],
                  device const uint *links [[buffer(6)]], device const float *diag [[buffer(7)]]) {
    int3 c = corner(list[group.x], nb.xyz) + int3(int(l.x * 2 + ((l.y + l.z + uint(color)) & 1)), int2(l.yz));
    if (any(c >= n.xyz)) return;
    int i = at(c, n.xyz);
    float d = diag[i];
    if (d > 0) {
        uint k = links[i];
        int3 e = stride(n.xyz);
        if (k == ALL_OPEN && d == 6.0f) {
            float sum = (x[i - 1] + x[i + 1]) + (x[i - e.y] + x[i + e.y]) + (x[i - e.z] + x[i + e.z]);
            x[i] = (b[i] + sum) / 6.0f;
        } else {
            x[i] = (b[i] + around(x, i, e, k)) / d;
        }
    }
}
static inline float prolong_at(int3 c, int3 m, device const float *coarse, device const float *coarse_diag) {
    int3 b = c >> 1, side = c & 1, step = (2 * side - 1) * stride(m);
    int j = at(b, m);
    float base = coarse[j];
    int sx = step.x, sy = step.y, sz = step.z;
    float v100 = coarse_diag[j + sx] < 0 ? base : coarse[j + sx];
    float v010 = coarse_diag[j + sy] < 0 ? base : coarse[j + sy];
    float v110 = coarse_diag[j + sx + sy] < 0 ? base : coarse[j + sx + sy];
    float v001 = coarse_diag[j + sz] < 0 ? base : coarse[j + sz];
    float v101 = coarse_diag[j + sx + sz] < 0 ? base : coarse[j + sx + sz];
    float v011 = coarse_diag[j + sy + sz] < 0 ? base : coarse[j + sy + sz];
    float v111 = coarse_diag[j + sx + sy + sz] < 0 ? base : coarse[j + sx + sy + sz];
    return (27.0f * base + 9.0f * (v100 + v010 + v001) + 3.0f * (v110 + v101 + v011) + v111) * (1.0f / 64.0f);
}
// All small coarse tiers in one threadgroup launch: down-sweeps, 23 bottom sweeps, up-sweeps.
struct Tiers {
    int4 n[8];
    uint at[8];
    uint count;
    uint pad[3];
};
static inline void small_relax(int3 n, device float *x, device const float *b, device const uint *links,
                               device const float *diag, int color, uint tid) {
    int hx = (n.x + 1) >> 1;
    int half_count = hx * n.y * n.z;
    int3 e = stride(n);
    for (int j = int(tid); j < half_count; j += 512) {
        int yz = j / hx;
        int y = yz % n.y, z = yz / n.y;
        int cx = (j - yz * hx) * 2 + ((y + z + color) & 1);
        if (cx >= n.x) continue;
        int i = at(int3(cx, y, z), n);
        float d = diag[i];
        if (d > 0) {
            uint k = links[i];
            if (k == ALL_OPEN && d == 6.0f) {
                float sum = (x[i - 1] + x[i + 1]) + (x[i - e.y] + x[i + e.y]) + (x[i - e.z] + x[i + e.z]);
                x[i] = (b[i] + sum) / 6.0f;
            } else {
                x[i] = (b[i] + around(x, i, e, k)) / d;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
}
kernel void small_tiers(constant Tiers &t [[buffer(0)]], device const uint *args [[buffer(1)]],
                        device float *x_all [[buffer(2)]], device float *b_all [[buffer(3)]],
                        device const uint *links_all [[buffer(4)]], device const float *diag_all [[buffer(5)]],
                        uint tid [[thread_index_in_threadgroup]]) {
    if (args[0] == 0) return;
    // Down-sweeps on small_start .. depth - 2 (lv == 0 already has relax_zero from caller).
    for (uint lv = 0; lv + 1 < t.count; lv++) {
        int3 n = t.n[lv].xyz, m = t.n[lv + 1].xyz;
        device float *x = x_all + t.at[lv], *b = b_all + t.at[lv];
        device const uint *links = links_all + t.at[lv];
        device const float *diag = diag_all + t.at[lv];
        small_relax(n, x, b, links, diag, 1, tid);
        small_relax(n, x, b, links, diag, 0, tid);
        small_relax(n, x, b, links, diag, 1, tid);
        // Restrict residual into lv + 1 fused with relax_zero on lv + 1.
        device float *cx = x_all + t.at[lv + 1], *cb = b_all + t.at[lv + 1];
        device const float *cdiag = diag_all + t.at[lv + 1];
        int3 ef = stride(n);
        int mcount = m.x * m.y * m.z;
        for (int j = int(tid); j < mcount; j += 512) {
            int3 c = int3(j % m.x, j / m.x % m.y, j / (m.x * m.y));
            int i = at(c, m);
            float sum = 0.0f;
            for (int k = 0; k < 4; k++) {
                int y = k & 1, z = k >> 1;
                int jf = at(c * 2 + int3((y + z) & 1, y, z), n);
                float df = diag[jf];
                if (df > 0) sum += b[jf] - (df * x[jf] - around(x, jf, ef, links[jf]));
            }
            float rhs = 0.5f * sum;
            cb[i] = rhs;
            float cd = cdiag[i];
            cx[i] = cd > 0 && ((c.x + c.y + c.z) & 1) == 0 ? rhs / cd : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
    // Bottom sweeps on depth - 1 (23 sweeps, symmetric).
    uint last = t.count - 1;
    int3 nb = t.n[last].xyz;
    device float *xb = x_all + t.at[last], *bb = b_all + t.at[last];
    device const uint *lb = links_all + t.at[last];
    device const float *db = diag_all + t.at[last];
    for (int r = 0; r < 23; r++) {
        int color = (r + (r > 11 ? 0 : 1)) & 1;
        small_relax(nb, xb, bb, lb, db, color, tid);
    }
    // Up-sweeps on depth - 2 .. 0.
    for (int lv = int(t.count) - 2; lv >= 0; lv--) {
        int3 n = t.n[lv].xyz, m = t.n[lv + 1].xyz;
        device float *x = x_all + t.at[lv], *b = b_all + t.at[lv];
        device const uint *links = links_all + t.at[lv];
        device const float *diag = diag_all + t.at[lv];
        device const float *cx = x_all + t.at[lv + 1], *cdiag = diag_all + t.at[lv + 1];
        int hx = (n.x + 1) >> 1;
        int half_count = hx * n.y * n.z;
        for (int j = int(tid); j < half_count; j += 512) {
            int yz = j / hx;
            int y = yz % n.y, z = yz / n.y;
            int x0 = (j - yz * hx) * 2 + ((y + z) & 1);
            if (x0 >= n.x) continue;
            int3 c = int3(x0, y, z);
            int i = at(c, n);
            if (diag[i] > 0) x[i] += prolong_at(c, m, cx, cdiag);
        }
        threadgroup_barrier(mem_flags::mem_device);
        small_relax(n, x, b, links, diag, 1, tid);
        small_relax(n, x, b, links, diag, 0, tid);
        small_relax(n, x, b, links, diag, 1, tid);
        small_relax(n, x, b, links, diag, 0, tid);
    }
}
kernel void restrict_residual(LISTED, constant int4 &n [[buffer(1)]], constant int4 &m [[buffer(2)]],
                              constant int4 &mb [[buffer(3)]], device const float *x [[buffer(4)]],
                              device const float *b [[buffer(5)]], device const uint *links [[buffer(6)]],
                              device const float *diag [[buffer(7)]], device float *coarse [[buffer(8)]],
                              device float *coarse_x [[buffer(9)]], device const float *coarse_diag [[buffer(10)]]) {
    CELL(m.xyz, mb.xyz);
    float sum = 0;
    int3 e = stride(n.xyz);
    for (int k = 0; k < 4; k++) {
        int y = k & 1, z = k >> 1;
        int j = at(c * 2 + int3((y + z) & 1, y, z), n.xyz);
        float df = diag[j];
        if (df > 0) sum += b[j] - (df * x[j] - around(x, j, e, links[j]));
    }
    float rhs = 0.5f * sum;
    coarse[i] = rhs;
    float cd = coarse_diag[i];
    coarse_x[i] = cd > 0 && ((c.x + c.y + c.z) & 1) == 0 ? rhs / cd : 0.0f;
}
kernel void prolong(LISTED, constant int4 &n [[buffer(1)]], constant int4 &nb [[buffer(2)]],
                    constant int4 &m [[buffer(3)]], device float *x [[buffer(4)]],
                    device const float *diag [[buffer(5)]], device const float *coarse [[buffer(6)]],
                    device const uint *coarse_links [[buffer(7)]], device const float *coarse_diag [[buffer(8)]]) {
    int3 c = corner(list[group.x], nb.xyz) + int3(int(l.x * 2 + ((l.y + l.z) & 1)), int2(l.yz));
    if (any(c >= n.xyz)) return;
    int i = at(c, n.xyz);
    if (!(diag[i] > 0)) return;
    x[i] += prolong_at(c, m.xyz, coarse, coarse_diag);
}
// Conjugate gradients. 0 r.z, 1 d.Ad, 2 next r.z, 3 |r|^2, 4 |b|^2, 5 z.Ad.
kernel void apply(LISTED, constant Sea &s [[buffer(1)]], device const float *x [[buffer(2)]],
                  device const uint *links [[buffer(3)]], device const float *diag [[buffer(4)]],
                  device float *out [[buffer(5)]], SUMS [[buffer(6)]], SG) {
    int i = at(corner(list[group.x], s.nb.xyz) + int3(l), s.n.xyz);
    float d = diag[i];
    float v = d > 0 ? d * x[i] - around(x, i, stride(s.n.xyz), links[i]) : 0;
    out[i] = v;
    SUM(v * x[i]);
}
kernel void direction_product_first(LISTED, constant Sea &s [[buffer(1)]], device float *d [[buffer(2)]],
                                    device const float *r [[buffer(3)]], device const float *z [[buffer(4)]],
                                    SUMS [[buffer(5)]], SG) {
    int i = at(corner(list[group.x], s.nb.xyz) + int3(l), s.n.xyz);
    float zi = z[i];
    d[i] = zi;
    SUM(r[i] * zi);
}
kernel void products_2(LISTED, constant Sea &s [[buffer(1)]], device const float *z [[buffer(2)]],
                       device const float *ad [[buffer(3)]], device const float *r [[buffer(4)]],
                       device float *dots [[buffer(5)]], constant uint &half_dots [[buffer(6)]], SG) {
    int i = at(corner(list[group.x], s.nb.xyz) + int3(l), s.n.xyz);
    float zi = z[i];
    uint idx = group.x * 4 + sg;
    dots[idx] = simd_sum(zi * ad[i]);
    dots[half_dots + idx] = simd_sum(r[i] * zi);
}
kernel void advance(LISTED, constant Sea &s [[buffer(1)]], device const float *k [[buffer(2)]],
                    device float *q [[buffer(3)]], device float *r [[buffer(4)]], device const float *d [[buffer(5)]],
                    device const float *ad [[buffer(6)]], SUMS [[buffer(7)]], device const float *diag [[buffer(8)]],
                    device float *x [[buffer(9)]], SG) {
    int3 c = corner(list[group.x], s.nb.xyz) + int3(l);
    int i = at(c, s.n.xyz);
    float a = k[1] > 0 ? k[0] / k[1] : 0, next = r[i] - a * ad[i];
    q[i] += a * d[i];
    r[i] = next;
    float di = diag[i];
    x[i] = di > 0 && ((c.x + c.y + c.z) & 1) == 0 ? next / di : 0;
    SUM(next * next);
}
kernel void direction(LISTED, constant Sea &s [[buffer(1)]], constant int &first [[buffer(2)]],
                      device const float *k [[buffer(3)]], device float *d [[buffer(4)]],
                      device const float *z [[buffer(5)]]) {
    int i = at(corner(list[group.x], s.nb.xyz) + int3(l), s.n.xyz);
    d[i] = z[i] - (!first && k[1] > 0 ? k[5] / k[1] * d[i] : 0);
}
kernel void reduce(device const float *in [[buffer(0)]], device float *out [[buffer(1)]],
                   device const uint *args [[buffer(2)]], uint g [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint t [[thread_index_in_threadgroup]],
                   threadgroup float *part [[threadgroup(0)]]) {
    uint i = g * 256 + t, count = args[0] * 4;
    part[sg] = simd_sum(i < count ? in[i] : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float sum = 0.0f;
        for (uint j = 0; j < 8; j++) sum += part[j];
        out[g] = sum;
    }
}
kernel void reduce_last(device const float *in [[buffer(0)]], device float *out [[buffer(1)]],
                        device const uint *args [[buffer(2)]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint t [[thread_index_in_threadgroup]], threadgroup float *part [[threadgroup(0)]]) {
    uint count = args[0];
    if (count == 0) return;
    float sum = 0.0f;
    for (uint i = t; i < count; i += 256) sum += in[i];
    part[sg] = simd_sum(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float total = 0.0f;
        for (uint j = 0; j < 8; j++) total += part[j];
        out[0] = total;
    }
}
kernel void reduce_2(device const float *in [[buffer(0)]], device float *out [[buffer(1)]],
                     device const uint *args [[buffer(2)]], constant uint2 &strides [[buffer(3)]],
                     uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint t [[thread_index_in_threadgroup]], threadgroup float *part [[threadgroup(0)]]) {
    uint i = g * 256 + t, count = args[0] * 4;
    float va = i < count ? in[i] : 0.0f;
    float vb = i < count ? in[strides.x + i] : 0.0f;
    part[sg] = simd_sum(va);
    part[8 + sg] = simd_sum(vb);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float sa = 0.0f, sb = 0.0f;
        for (uint j = 0; j < 8; j++) {
            sa += part[j];
            sb += part[8 + j];
        }
        out[g] = sa;
        out[strides.y + g] = sb;
    }
}
kernel void reduce_last_2(device const float *in [[buffer(0)]], device float *k [[buffer(1)]],
                          device const uint *args [[buffer(2)]], constant uint &stride1 [[buffer(3)]],
                          constant uint2 &slots [[buffer(4)]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint t [[thread_index_in_threadgroup]], threadgroup float *part [[threadgroup(0)]]) {
    uint count = args[0];
    if (count == 0) return;
    float sa = 0.0f, sb = 0.0f;
    for (uint i = t; i < count; i += 256) {
        sa += in[i];
        sb += in[stride1 + i];
    }
    part[sg] = simd_sum(sa);
    part[8 + sg] = simd_sum(sb);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float ta = 0.0f, tb = 0.0f;
        for (uint j = 0; j < 8; j++) {
            ta += part[j];
            tb += part[8 + j];
        }
        k[slots.x] = ta;
        k[slots.y] = tb;
    }
}
// Work for the solver's loop: 12 bytes a level, one for the sums, one for 1-group kernels (check/small_tiers/reduce_last).
kernel void loop_args(constant uint &levels [[buffer(0)]], device const uint *args [[buffer(1)]],
                      device uint *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    for (uint l = 0; l < levels * 3 + 6; l++) out[l] = args[l];
}
kernel void gather_args(constant uint &levels [[buffer(0)]], device uint *out [[buffer(1)]],
                        device const uint *a [[buffer(2)]], device const uint *b [[buffer(3)]],
                        device const uint *c [[buffer(4)]], device const uint *d [[buffer(5)]],
                        device const uint *e [[buffer(6)]], device const uint *f [[buffer(7)]],
                        device const uint *g [[buffer(8)]], device const uint *h [[buffer(9)]],
                        uint i [[thread_position_in_grid]]) {
    device const uint *args[8] = {a, b, c, d, e, f, g, h};
    for (uint l = 0; l < levels; l++) {
        out[l * 3] = args[l][0];
        out[l * 3 + 1] = out[l * 3 + 2] = 1;
    }
    uint t = (a[0] * 4 + 255) / 256;
    out[levels * 3] = t;
    out[levels * 3 + 1] = out[levels * 3 + 2] = 1;
    out[(levels + 1) * 3] = a[0] > 0 ? 1u : 0u;
    out[(levels + 1) * 3 + 1] = out[(levels + 1) * 3 + 2] = 1;
}
kernel void clear_shift(LISTED, constant Sea &s [[buffer(1)]], device packed_float3 *u [[buffer(2)]]) {
    u[at(corner(list[group.x], s.nb.xyz) + int3(l), s.n.xyz)] = float3(0);
}
kernel void check(constant uint &levels [[buffer(0)]], constant float &tolerance [[buffer(1)]],
                  device float *k [[buffer(2)]], device uint *out [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (out[0] == 0) return;
    k[6] += 1;
    if (!(k[3] > tolerance * tolerance * k[4]))
        for (uint l = 0; l < levels + 2; l++) out[l * 3] = 0;
}
kernel void subtract(LISTED, constant Sea &s [[buffer(1)]], device packed_float3 *u [[buffer(2)]],
                     device const uint *gate [[buffer(3)]], device const packed_float3 *push [[buffer(4)]],
                     device const float *q [[buffer(5)]], device const uchar *wet [[buffer(6)]],
                     device const float *rho [[buffer(7)]], device uchar *layer [[buffer(8)]],
                     constant int &kind [[buffer(9)]]) {
    int3 n = s.n.xyz, e = stride(n), c = corner(list[group.x], s.nb.xyz) + int3(l);
    int i = at(c, n);
    float3 v = kind ? float3(0) : float3(u[i]);
    for (int a = 0; a < 3; a++) {
        int j = i - e[a], p = e[(a + 1) % 3], o = e[(a + 2) % 3];
        bool here = wet[i], there = wet[j];
        if (!(gate[i] >> (5 * a) & 31)) {
            v[a] = kind ? 0 : 0.25 * (push[i][a] + push[i + p][a] + push[i + o][a] + push[i + p + o][a]);
            // Deep inside a solid, take the speed of the water next to it instead: water slides along walls.
            if (!kind) layer[i * 3 + a] = c[a] == 0 || space(gate[i]) > 0.02 || space(gate[j]) > 0.02 ? 0 : 255;
            continue;
        }
        if (!here && !there) continue;
        // Evening out never throws particles through the surface, so there it pulls no harder than inside.
        float d = here && there ? q[i] - q[j]
                  : here        ? q[i] / (kind ? 1 : reach(rho[i], rho[j]))
                                : -q[j] / (kind ? 1 : reach(rho[j], rho[i]));
        v[a] = kind ? (here && there ? clamp(-d, -0.3f, 0.3f) : clamp(-d, -0.05f, 0.05f)) : v[a] - d;
        if (!kind) layer[i * 3 + a] = 0;
    }
    u[i] = v;
}
// Water shut in between pieces that close on each other, or drawn apart, has no way out: the solver would answer with
// any pressure at all, and throw water and pieces. Real ones give way. So a cell in which the pressure is beyond what
// water in this box can bring about gives in from there on, and the pressure is solved again. `r` holds what is left of
// the error.
kernel void give_in(LISTED, constant Sea &s [[buffer(1)]], constant float &most [[buffer(2)]],
                    device float *diag [[buffer(3)]], device const float *q [[buffer(4)]],
                    device float *r [[buffer(5)]], device atomic_uint *count [[buffer(6)]], SUMS [[buffer(7)]],
                    device float *x [[buffer(8)]], SG) {
    int3 c = corner(list[group.x], s.nb.xyz) + int3(l);
    int i = at(c, s.n.xyz);
    float d = diag[i], ri = r[i];
    if (d > 0 && abs(q[i]) > 1.05 * most) {
        d += 4;
        ri += 4 * (clamp(q[i], -most, most) - q[i]);
        diag[i] = d;
        r[i] = ri;
        atomic_fetch_add_explicit(count, 1, memory_order_relaxed);
    }
    x[i] = d > 0 && ((c.x + c.y + c.z) & 1) == 0 ? ri / d : 0;
    SUM(ri * ri);
}
// ---- What the water does to the pieces it may push, step by step, from the pressure that `subtract` is about to take
// off its speed. The pressure in a cell is a plane: its value in the middle and its slope toward neighbors with water.
// The push of such a plane on whatever solid lies in the cell is exact by Gauss: over the closed shares of the faces,
// less slope times volume of the solid. So still water carries a floating block by the volume it displaces, not by
// whole cells of it. q is time step x pressure / (density x cell), m/s; times density x cell^3 it is an impulse. Sums
// are whole numbers of 64 bits in two words, so the order of adding does not matter.
static inline void add_up(device atomic_uint *sum, float x) {
    int v = int(rint(clamp(x, -2e9f, 2e9f)));
    if (v == 0) return;
    uint low = uint(v), old = atomic_fetch_add_explicit(&sum[0], low, memory_order_relaxed);
    int high = (v < 0 ? -1 : 0) + (old + low < old ? 1 : 0);
    if (high != 0) atomic_fetch_add_explicit(&sum[1], uint(high), memory_order_relaxed);
}
kernel void wall_push(LISTED, constant Sea &s [[buffer(1)]], device const uint *gate [[buffer(2)]],
                      device const float *dist [[buffer(3)]], device const float *diag [[buffer(4)]],
                      device const float *q [[buffer(5)]], device const uchar *wet [[buffer(6)]],
                      device const float *rho [[buffer(7)]], device const uint *who [[buffer(8)]],
                      device const float4 *middle [[buffer(9)]], device atomic_uint *sum [[buffer(10)]]) {
    int3 n = s.n.xyz, e = stride(n), c = corner(list[group.x], s.nb.xyz) + int3(l);
    int i = at(c, n);
    if (!(diag[i] > 0)) return;
    float lo[3], hi[3], full = space(gate[i]), most = full;
    for (int a = 0; a < 3; a++) {
        lo[a] = gap(gate[i], a);
        hi[a] = gap(gate[i + e[a]], a);
        most = min(most, min(lo[a], hi[a]));
    }
    if (most >= 1) return;
    float deep[8], sunk = 0;
    int at8[8];
    for (int k = 0; k < 8; k++) {
        int j = at8[k] = i + (k & 1) + (k >> 1 & 1) * e.y + (k >> 2) * e.z;
        deep[k] = max(-dist[j], 0.0f);
        sunk += deep[k];
    }
    // Who is pushed here, and how hard; 0 in the first place.
    uint own[9];
    float3 J[9];
    int count = 1;
    own[0] = 0;
    for (int k = 0; k < 9; k++) J[k] = 0;
    for (int a = 0; a < 3; a++) {
        int up = i + e[a], down = i - e[a];
        float above = hi[a] > 0 ? (wet[up] ? q[up] - q[i] : -q[i] / reach(rho[i], rho[up])) : 0,
              below = lo[a] > 0 ? (wet[down] ? q[i] - q[down] : q[i] / reach(rho[i], rho[down])) : 0;
        float slope = lo[a] + hi[a] > 0 ? (hi[a] * above + lo[a] * below) / (lo[a] + hi[a]) : 0;
        // On what closes the low face, on what closes the high one, and on what fills the cell.
        float part[3] = {-(q[i] - 0.5f * slope) * (1 - lo[a]), (q[i] + 0.5f * slope) * (1 - hi[a]),
                         -slope * (1 - full)};
        for (int f = 0; f < 3; f++) {
            if (part[f] == 0) continue;
            // Each goes to those whose corners lie inside the solid there, by how deep. Where a face just lies on a
            // solid, the corners one cell further in tell whose it is; the box itself is nobody's.
            bool rim = f == 0 ? c[a] == 0 : f == 1 ? c[a] == n[a] - 1 : false;
            int in = 0;
            float sum = sunk;
            if (f < 2 && !rim) {
                sum = 0;
                for (int k = 0; k < 8; k++)
                    if ((k >> a & 1) == f) sum += deep[k];
                if (sum < 0.05f) {
                    in = f ? e[a] : -e[a];
                    sum = 0;
                    for (int k = 0; k < 8; k++)
                        if ((k >> a & 1) == f) sum += max(-dist[at8[k] + in], 0.0f);
                }
            }
            if (rim || !(sum > 0)) {
                J[0][a] += part[f];
                continue;
            }
            for (int k = 0; k < 8; k++)
                if (f == 2 || (k >> a & 1) == f) {
                    float d = max(-dist[at8[k] + in], 0.0f);
                    if (d == 0) continue;
                    uint o = who[at8[k] + in];
                    int m = 0;
                    while (m < count && own[m] != o) m++;
                    if (m == count) {
                        if (count == 9)
                            m = 0;
                        else
                            own[count++] = o;
                    }
                    J[m][a] += part[f] * d / sum;
                }
        }
    }
    for (int m = 0; m < count; m++) {
        float3 f = J[m], t = cross(float3(c) + 0.5 - middle[own[m]].xyz, f);
        for (int a = 0; a < 3; a++) {
            add_up(&sum[own[m] * 12 + a * 2], f[a] * 1048576.0f);
            add_up(&sum[own[m] * 12 + 6 + a * 2], t[a] * 4096.0f);
        }
    }
}
// Under a piece that stands on the ground there is no room for a cell of water, yet water gets there and lifts it.
// Along the edge of where they touch: how hard the water presses (air: not at all), and how long that edge is. Inside:
// how much of the piece lies on the ground, facing which way, and its moment. Mean pressure along the edge times that
// is the lift. `sum`: 3 for the area, 3 for the moment, pressure, length.
kernel void under(constant Sea &s [[buffer(0)]], device const uint *gate [[buffer(1)]],
                  device const float *dist [[buffer(2)]], device const float *diag [[buffer(3)]],
                  device const float *q [[buffer(4)]], device const uint *who [[buffer(5)]],
                  device const float4 *middle [[buffer(6)]], device atomic_uint *sum [[buffer(7)]],
                  uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id), n = s.n.xyz, e = stride(n);
    int i = at(c, n), at8[8];
    uint one = 0;
    bool ground = false;
    for (int k = 0; k < 8; k++) {
        int j = at8[k] = i + (k & 1) + (k >> 1 & 1) * e.y + (k >> 2) * e.z;
        uint o = who[j];
        one = max(one, o);
        ground |= o == 0 && dist[j] <= KEEP;
    }
    if (one == 0 || !ground) return;
    bool water = diag[i] > 0, shut = !water && space(gate[i]) <= 0.02f;
    float3 area = 0, turn = 0;
    float press = 0, length = 0;
    for (int a = 0; a < 3; a++)
        for (int k = 0; k < 8; k++) {
            if (k >> a & 1) continue;
            // An edge of the cell from the ground into the piece, or the other way.
            int l = k | 1 << a;
            bool low = who[at8[k]] == one && dist[at8[k]] <= KEEP, high = who[at8[l]] == one && dist[at8[l]] <= KEEP;
            if (low == high || who[at8[low ? l : k]] != 0 || dist[at8[low ? l : k]] > KEEP) continue;
            float3 p = float3(float(k & 1), float(k >> 1 & 1), float(k >> 2));
            p[a] = low ? 1 : 0;
            if (shut) {
                float3 f = 0;
                f[a] = low ? -0.25f : 0.25f;
                area += f;
                turn += cross(float3(c) + p - middle[one].xyz, f);
            } else {
                length += 1;
                if (water) press += max(q[i] + s.dt * dot(s.gravity.xyz, p - 0.5f), 0.0f);
            }
        }
    for (int a = 0; a < 3; a++) {
        add_up(&sum[one * 16 + a * 2], area[a] * 65536.0f);
        add_up(&sum[one * 16 + 6 + a * 2], turn[a] * 4096.0f);
    }
    add_up(&sum[one * 16 + 12], press * 1048576.0f);
    add_up(&sum[one * 16 + 14], length * 65536.0f);
}
// The faces at the far end of each axis.
kernel void subtract_edge(constant Sea &s [[buffer(0)]], constant int &a [[buffer(1)]],
                          device packed_float3 *u [[buffer(2)]], device const uint *gate [[buffer(3)]],
                          device const float *q [[buffer(4)]], device const uchar *wet [[buffer(5)]],
                          device const float *rho [[buffer(6)]], device uchar *layer [[buffer(7)]],
                          constant int &kind [[buffer(8)]], uint3 id [[thread_position_in_grid]]) {
    int3 c, n = s.n.xyz;
    c[a] = n[a];
    c[(a + 1) % 3] = id.x;
    c[(a + 2) % 3] = id.y;
    int i = at(c, n), j = i - stride(n)[a];
    if (!(gate[i] >> (5 * a) & 31)) {
        u[i][a] = 0;
        layer[i * 3 + a] = 0;
        return;
    }
    if (!wet[j]) {
        if (kind) u[i][a] = 0;
        return;
    }
    float d = -q[j] / reach(rho[j], 0);
    u[i][a] = kind ? clamp(-d, -0.3f, 0.3f) : u[i][a] - d;
    layer[i * 3 + a] = 0;
}
// Speed one more cell into the air. Only older layers are read, so doing it in place is safe.
kernel void spread(LISTED, constant Sea &s [[buffer(1)]], constant int &round [[buffer(2)]],
                   device packed_float3 *u [[buffer(3)]], device uchar *layer [[buffer(4)]]) {
    int3 n = s.n.xyz, e = stride(n);
    int i = at(corner(list[group.x], s.nb.xyz) + int3(l), n);
    for (int a = 0; a < 3; a++) {
        if (layer[i * 3 + a] < round) continue;
        float sum = 0, w = 0;
        for (int f = 0; f < 6; f++) {
            int j = f & 1 ? i + e[f / 2] : i - e[f / 2];
            if (layer[j * 3 + a] < round) {
                sum += u[j][a];
                w += 1;
            }
        }
        if (w > 0) {
            u[i][a] = sum / w;
            layer[i * 3 + a] = round;
        }
    }
}

// ---- Grid to particles, and on they go.
// Past the outermost sample a field stays as it is, so that water slides along the sides.
static inline float3 inside(float3 y, int a, int3 n) {
    float3 hi = float3(n - 1);
    if (a < 3) hi[a] += 1;
    return clamp(y, 0.0, hi);
}
static float3 flow(device const packed_float3 *u, int3 n, float3 x) {
    int3 e = stride(n);
    float3 r;
    x = clamp(x, 0.0, float3(n));
    for (int a = 0; a < 3; a++) {
        float3 y = inside(x - middle(a), a, n);
        int3 c = int3(floor(y));
        float3 f = y - float3(c);
        int i = at(c, n);
        float4 lo = float4(u[i][a], u[i + e.y][a], u[i + e.z][a], u[i + e.y + e.z][a]),
               hi = float4(u[i + 1][a], u[i + 1 + e.y][a], u[i + 1 + e.z][a], u[i + 1 + e.y + e.z][a]);
        float4 m = mix(lo, hi, f.x);
        r[a] = mix(mix(m.x, m.y, f.y), mix(m.z, m.w, f.y), f.z);
    }
    return r;
}
static inline float pick_at(device const float *q, int i, int3 e, float fx, float4 w) {
    float4 m = mix(float4(q[i], q[i + e.y], q[i + e.z], q[i + e.y + e.z]),
                   float4(q[i + 1], q[i + 1 + e.y], q[i + 1 + e.z], q[i + 1 + e.y + e.z]), fx);
    return dot(m, w);
}
static float pick(device const float *q, int3 n, float3 x) {
    x = inside(x - 0.5, 3, n);
    int3 c = int3(floor(x)), e = stride(n);
    float3 f = x - float3(c);
    int i = at(c, n);
    float4 m = mix(float4(q[i], q[i + e.y], q[i + e.z], q[i + e.y + e.z]),
                   float4(q[i + 1], q[i + 1 + e.y], q[i + 1 + e.z], q[i + 1 + e.y + e.z]), f.x);
    return mix(mix(m.x, m.y, f.y), mix(m.z, m.w, f.y), f.z);
}
static float3 slope(device const float *q, int3 n, float3 x) {
    return float3(pick(q, n, x + float3(0.5, 0, 0)) - pick(q, n, x - float3(0.5, 0, 0)),
                  pick(q, n, x + float3(0, 0.5, 0)) - pick(q, n, x - float3(0, 0.5, 0)),
                  pick(q, n, x + float3(0, 0, 0.5)) - pick(q, n, x - float3(0, 0, 0.5)));
}
// Smooth random numbers, 0 to 1, one lattice point per unit.
static float cloudy(float3 p, uint seed = 0) {
    int3 c = int3(floor(p));
    float3 f = p - float3(c);
    f = f * f * (3 - 2 * f);
    float sum = 0;
    for (int k = 0; k < 8; k++) {
        int3 b = int3(k & 1, k >> 1 & 1, k >> 2), q = c + b;
        float3 w = select(1 - f, f, b == 1);
        sum += w.x * w.y * w.z *
               chance(mixed(uint(q.x) * 73856093u ^ uint(q.y) * 19349663u ^ uint(q.z) * 83492791u), 7, seed);
    }
    return sum;
}
// Round lumps with creases between them, 0 to 1, laid over the place a particle set out from.
static float lumps(float3 p, uint seed) {
    float big = abs(2 * cloudy(p, seed) - 1), small = abs(2 * cloudy(p * 2.3 + 17, seed) - 1);
    return min(1.0, 1.9 * (0.65 * big + 0.35 * small));
}
// How sharply the surface bends in each cell, as 1 / radius in cells, from the amount of water around it.
kernel void curve(LISTED, constant Sea &s [[buffer(1)]], device const float *rho [[buffer(2)]],
                  device float *bend [[buffer(3)]]) {
    CELL(s.n.xyz, s.nb.xyz);
    int3 e = stride(s.n.xyz);
    float q[27];
    for (int k = 0; k < 27; k++)
        q[k] = min(rho[i + (k % 3 - 1) * e.x + (k / 3 % 3 - 1) * e.y + (k / 9 - 1) * e.z], 1.0f);
    // Slopes and bends averaged across, 1 2 1, so that the odd particle does not count as a wave.
    float3 g = 0, d = 0, m = 0;
    const int o[3] = {1, 3, 9};
    for (int a = 0; a < 3; a++) {
        int p = o[a], r = o[(a + 1) % 3], t = o[(a + 2) % 3];
        for (int y = -1; y <= 1; y++)
            for (int z = -1; z <= 1; z++) {
                float w = (2 - abs(y)) * (2 - abs(z)) / 16.0;
                int at0 = 13 + y * r + z * t;
                g[a] += w * 0.5 * (q[at0 + p] - q[at0 - p]);
                d[a] += w * (q[at0 + p] + q[at0 - p] - 2 * q[at0]);
            }
        for (int z = -1; z <= 1; z++) {
            int at0 = 13 + z * t;
            m[a] += (2 - abs(z)) / 4.0 * 0.25 * (q[at0 + p + r] + q[at0 - p - r] - q[at0 + p - r] - q[at0 - p + r]);
        }
    }
    float l2 = length_squared(g);
    bend[i] = 0;
    if (l2 < 0.0025) return; // no surface here
    float along = dot(d, g * g) + 2 * (m.x * g.x * g.y + m.y * g.y * g.z + m.z * g.z * g.x);
    bend[i] = min(0.5 * abs((d.x + d.y + d.z) * l2 - along) / (l2 * sqrt(l2)), 1.0f);
}
constant uint GONE = 0xffffffffu;
constant uint CROWD = 64; // a cell with more particles than this is counted as crowded; 8 fill it
kernel void move(constant Sea &s [[buffer(0)]], device Spot *spot [[buffer(1)]], device Motion *motion [[buffer(2)]],
                 device Swirl *swirl [[buffer(3)]], device const packed_float3 *u [[buffer(4)]],
                 device const packed_float3 *old [[buffer(5)]], device const packed_float3 *shift [[buffer(6)]],
                 device const uchar *layer [[buffer(7)]], device const float *rho [[buffer(8)]],
                 device const float *dist [[buffer(9)]], device const packed_float3 *push [[buffer(10)]],
                 device atomic_uint *count [[buffer(11)]], device uint2 *place [[buffer(12)]],
                 device atomic_uint *peak [[buffer(13)]], device const float *crash [[buffer(14)]],
                 device const uint *gate [[buffer(15)]], device const float *bubbly [[buffer(16)]],
                 device const float *bend [[buffer(17)]], uint p [[thread_position_in_grid]]) {
    int3 n = s.n.xyz, e = stride(n);
    float3 x = spot[p].x, from = x, before = motion[p].v, pic = 0, change = 0, apart = 0;
    float3 m[3];
    for (int a = 0; a < 3; a++) {
        float3 raw = x - middle(a), y = inside(raw, a, n);
        int3 c = int3(floor(y));
        float3 f = y - float3(c);
        int i = at(c, n);
        float now[8], sh[8];
        float dv = 0, w = 0;
        for (int k = 0; k < 8; k++) {
            int3 b = int3(k & 1, k >> 1 & 1, k >> 2);
            int j = i + b.x + b.y * e.y + b.z * e.z;
            float3 g = select(1 - f, f, b == 1);
            float t = g.x * g.y * g.z;
            now[k] = u[j][a];
            sh[k] = shift[j][a];
            if (layer[j * 3 + a] == 0 && old[j][a] < NEW) {
                dv += t * (now[k] - old[j][a]);
                w += t;
            }
        }
        float4 lo = float4(now[0], now[2], now[4], now[6]), hi = float4(now[1], now[3], now[5], now[7]),
               slo = float4(sh[0], sh[2], sh[4], sh[6]), shi = float4(sh[1], sh[3], sh[5], sh[7]),
               q = mix(lo, hi, f.x), wx = float4((1 - f.y) * (1 - f.z), f.y * (1 - f.z), (1 - f.y) * f.z, f.y * f.z);
        pic[a] = dot(q, wx);
        apart[a] = dot(mix(slo, shi, f.x), wx);
        m[a] = float3(dot(hi - lo, wx), mix(q.y - q.x, q.w - q.z, f.z), mix(q.z - q.x, q.w - q.y, f.y)) *
               select(float3(0), float3(1), raw == y);
        change[a] = w > 1e-3 ? dv / w : 0;
    }
    // Shared trilinear cell & weights at `from` for rho, crash, bend, bubbly.
    float3 from_in = inside(from - 0.5f, 3, n);
    int3 fc = int3(floor(from_in));
    float3 ff = from_in - float3(fc);
    int fi = at(fc, n);
    float4 fw = float4((1.0f - ff.y) * (1.0f - ff.z), ff.y * (1.0f - ff.z), (1.0f - ff.y) * ff.z, ff.y * ff.z);
    float deep = pick_at(rho, fi, e, ff.x, fw), tight = space(gate[at(clamp(int3(x), int3(0), n - 1), n)]);
    float pic_len = length(pic);
    float wave_speed = sqrt(length(s.gravity.xyz) * s.h + 1e-9f);
    // Calm water takes the grid's word for it; lively water keeps its own, with the grid's change on top.
    // The scale is the speed a wave one cell long travels at: anything slower is noise from the spacing of the
    // particles.
    float3 v = mix(pic, before + change, s.lively * smoothstep(0.0f, 0.5f, pic_len / wave_speed));
    float3 step = flow(u, n, x + pic * (0.5 * s.dt / s.h));
    // In a crack narrower than a cell water mostly sticks.
    if (tight < 0.5) v = mix(pic, v, 0.5) * 0.9;
    // Loose drops fly on their own.
    float loose = 1 - smoothstep(0.05, 0.3, deep);
    step = mix(step, before + change, loose);
    v = mix(v, before + change, loose);
    float far = length(step) * s.dt / s.h;
    if (far > 3.5) step *= 3.5 / far;
    // The shift's grid holds cells, not speeds.
    x += step * (s.dt / s.h) + apart;
    // Spreading crowded water lifts it. If nothing pays for that, a wave in a closed tank grows again by itself. Lively
    // water pays a share of it from its speed, and gets it back where it is let down. Calm water already loses as much
    // on the way to the grid and back: it would stop dead.
    if (s.gravity.w > 0) {
        float had = dot(v, v),
              lift = -dot(s.gravity.xyz, apart) * s.h * s.gravity.w * smoothstep(0.25f, 0.5f, pic_len / wave_speed);
        v *= sqrt(clamp(1 - 2 * lift / max(had, 1e-6f), 0.0f, 2.0f));
    }
    // Asked before the walls: a limit put on something that is no number makes a number of it. Counted, or it would
    // pass for water that ran out of the box.
    bool lost = !sound(x) || !sound(v);
    float3 normal;
    float d = solid_at(dist, n, x, normal);
    if (d < KEEP) {
        float l = length(normal);
        normal = l > 1e-6 ? normal / l : float3(0, 0, 1);
        x += normal * (KEEP - d);
        float3 wall = push_at(push, n, x);
        v -= normal * min(dot(v - wall, normal), 0.0);
    }
    bool gone = false;
    float3 top = float3(n);
    for (int a = 0; a < 3; a++) {
        if (x[a] < 0.02) {
            if (s.open >> (2 * a) & 1)
                gone |= x[a] < 0;
            else {
                x[a] = 0.02;
                v[a] = max(v[a], 0.0);
            }
        }
        if (x[a] > top[a] - 0.02) {
            if (s.open >> (2 * a + 1) & 1)
                gone |= x[a] >= top[a];
            else {
                x[a] = top[a] - 0.02;
                v[a] = min(v[a], 0.0);
            }
        }
    }
    if (lost || !sound(x) || !sound(v)) {
        atomic_fetch_add_explicit(&peak[5], 1, memory_order_relaxed);
        gone = true;
    }
    if (gone) {
        place[p] = uint2(GONE);
        return;
    }
    float3 turn = float3(m[2].y - m[1].z, m[0].z - m[2].x, m[1].x - m[0].y);
    motion[p].air = pick_at(crash, fi, e, ff.x, fw) + 0.35 * length(turn);
    spot[p].x = x;
    motion[p].v = v;
    // Two patterns ride along, each laid out afresh while the other shows: they stretch with the flow and never boil.
    Swirl was = swirl[p];
    float3 moved = x - from, one = float3(was.d.xyz) + moved, two = float3(was.b.w, was.c.w, was.d.w) + moved;
    float turnover = s.time / s.froth.z, ago = (s.time - s.dt) / s.froth.z;
    if (floor(turnover) != floor(ago)) one = 0;
    if (floor(turnover + 0.5) != floor(ago + 0.5)) two = 0;
    float white = was.a.w;
    // Air enters where the surface is rough and the water churns against its surroundings (Weta 2022): A = 2 H a rho
    // |u'u'| / (pi gamma), from the first bubbles at A = 1 to as many as fit at 100. u' is what the particle does
    // beyond its neighborhood, 1.5 cells wide; a = h * h. A film: the water standing on a wall here, in cells, is less
    // than a few. It cannot fold air in, and its bubbles are at the surface already.
    float stands = 100;
    if (d < 4) {
        float3 up = normal / max(length(normal), 1e-6f);
        stands = max(d, 0.0f);
        for (int k = 1; k <= 4; k++) stands += pick(rho, n, x + up * float(k));
    }
    float film = smoothstep(2.2, 0.9, stands);
    // Water sliding over a wall is faster farther out. That shear is no eddy and folds in nothing: leave out what
    // changes along the wall's normal.
    float3 out = d < 5 ? normal / max(length(normal), 1e-6f) * sqrt(smoothstep(5.0, 3.0, d)) : float3(0);
    float churn = length_squared(v - pic);
    for (int a = 0; a < 3; a++) churn += 0.75 * length_squared(m[a] - dot(m[a], out) * out);
    float A = 2 * pick_at(bend, fi, e, ff.x, fw) * s.h * 1000 / 0.072 / M_PI_F * churn,
          full = saturate(log10(max(A, 1e-6f)) / 2) * smoothstep(1.2, 0.95, deep) * (1 - 0.8 * film);
    // Foam that floats on quiet water is carried by the surface alone. Where the surface stretches, its water comes
    // from below and is clear; where it closes, the water goes down and the foam stays. So the foam gathers into lines
    // with dark cells between.
    bool inner = all(fc >= 1) && all(fc <= n - 3);
    float rho_mx, rho_px, rho_my, rho_py, rho_mz, rho_pz;
    if (inner) {
        rho_mx = pick_at(rho, fi - 1, e, ff.x, fw);
        rho_px = pick_at(rho, fi + 1, e, ff.x, fw);
        rho_my = pick_at(rho, fi - e.y, e, ff.x, fw);
        rho_py = pick_at(rho, fi + e.y, e, ff.x, fw);
        rho_mz = pick_at(rho, fi - e.z, e, ff.x, fw);
        rho_pz = pick_at(rho, fi + e.z, e, ff.x, fw);
    } else {
        rho_mx = pick(rho, n, from - float3(1, 0, 0));
        rho_px = pick(rho, n, from + float3(1, 0, 0));
        rho_my = pick(rho, n, from - float3(0, 1, 0));
        rho_py = pick(rho, n, from + float3(0, 1, 0));
        rho_mz = pick(rho, n, from - float3(0, 0, 1));
        rho_pz = pick(rho, n, from + float3(0, 0, 1));
    }
    float3 rise = float3(rho_mx - rho_px, rho_my - rho_py, rho_mz - rho_pz);
    float steep = length(rise);
    rise /= max(steep, 1e-6f);
    float floats = smoothstep(0.3, 0.8, steep) * (1 - smoothstep(0.2, 0.6, full)) * (1 - loose);
    // Thick foam on slow water that hardly stretches packs into a raft and rests: it does not mix with the clear water
    // below, and shear is what tears its bubbles apart.
    float torn = sqrt(length_squared(m[0]) + length_squared(m[1]) + length_squared(m[2])) / wave_speed,
          near = deep > 0.1 ? saturate(pick_at(bubbly, fi, e, ff.x, fw) / deep) : white,
          rest = s.more.x > 0 ? floats * smoothstep(3.3, 2.2, torn) * smoothstep(1.0, 0.4, pic_len) *
                                    smoothstep(0.1, 0.35, max(white, near))
                              : 0;
    // Bubbles mix with the water next to them, so that foam holds together in patches; a floating layer hardly spreads.
    if (deep > 0.1)
        white =
            mix(white, near,
                1 - exp(-(near > white ? mix(mix(6.0, 0.7, floats), 6.0, rest) : mix(6.0, 0.7, floats) * (1 - rest)) *
                        s.dt));
    float spread = -(rise.x * dot(m[0], rise) + rise.y * dot(m[1], rise) + rise.z * dot(m[2], rise)) / s.h;
    white = saturate(white * exp(-floats * (1 - rest) * clamp(spread, -20.0, 20.0) * s.dt));
    // Floating bubbles draw each other in (the dip each makes in the surface) until they are packed: a place with more
    // foam than there is around it, some 4 cells away along the surface, takes from what lies between. Loose foam
    // becomes lines and patches with clear water between them.
    if (floats > 0.05 && white > 0.01) {
        float3 along = normalize(abs(rise.z) < 0.9 ? cross(rise, float3(0, 0, 1)) : cross(rise, float3(1, 0, 0))),
               across = cross(rise, along);
        float around = 0, seen = 0;
        for (int k = 0; k < 8; k++) {
            float t = k * M_PI_F / 4;
            float3 q = from + (k & 1 ? 2.5 : 4.5) * (cos(t) * along + sin(t) * across) - 0.5 * rise;
            float wet = pick(rho, n, q);
            around += pick(bubbly, n, q);
            seen += wet;
        }
        if (seen > 1)
            white = saturate(white + floats * (1 - exp(-DRAW * s.dt)) * 4 * white * (1 - white) *
                                         (near - saturate(around / seen)));
    }
    // It is folded in as fast as the eddies turn over.
    white += max(full - white, 0.0) * (1 - exp(-0.5 * s.aerate * sqrt(churn) / (1.5 * s.h) * s.dt));
    // Bubbles rise through the water at some 0.2 m/s and gather at the surface as foam, up to what fits there. Water
    // that wells up from below is clear, so where the surface is pulled apart dark holes open in the foam.
    float3 away = -s.gravity.xyz / max(length(s.gravity.xyz), 1e-6f);
    bool vert = all(abs(away - float3(0, 0, 1)) < 1e-5f);
    float below = vert ? rho_mz : pick(rho, n, from - away),
          over = smoothstep(
              0.6, 1.0,
              vert ? rho_pz : pick(rho, n, from + away)); // what leaves must arrive: none goes up into a cell with no water in it
    float come = below > 0.1
                     ? saturate((vert && inner ? pick_at(bubbly, fi - e.z, e, ff.x, fw) : pick(bubbly, n, from - away)) /
                                below) *
                           saturate(below)
                     : 0;
    white = saturate(white + (1 - exp(-0.2 / s.h * s.dt)) * (come - white * over * (1 - rest)));
    // Bubbles stay for seconds, and burst sooner where they meet the air. Sparse ones go first; calm water lets them
    // rise out, and a mere film on a wall has no room for them.
    float fades =
        mix(6.0, 0.3, smoothstep(0.15, 0.6, white)) * (1 + 10 * film + BURST * (1 - over)) / max(s.foam, 0.01f);
    fades = mix(fades, 1 / max(s.more.x, 0.01f), rest);
    white *= exp(-s.dt * fades);
    swirl[p] = Swirl{half4(half3(m[0]), half(white)), half4(half3(m[1]), half(two.x)), half4(half3(m[2]), half(two.y)),
                     half4(half3(one), half(two.z))};
    uint where = key(min(int3(x), n - 1), s.nb.xyz),
         before_me = atomic_fetch_add_explicit(&count[where], 1, memory_order_relaxed);
    place[p] = uint2(where, before_me);
    if (before_me == CROWD) atomic_fetch_add_explicit(&peak[4], 1, memory_order_relaxed);
    uint most = simd_max(before_me + 1);
    float fast = simd_max(max(abs(v.x), max(abs(v.y), abs(v.z))));
    if (simd_is_first()) {
        uint fast_u = as_type<uint>(fast);
        if (fast_u > atomic_load_explicit(peak, memory_order_relaxed))
            atomic_fetch_max_explicit(peak, fast_u, memory_order_relaxed);
        if (most > atomic_load_explicit(&peak[3], memory_order_relaxed))
            atomic_fetch_max_explicit(&peak[3], most, memory_order_relaxed);
    }
}
// New water. `feed`: speed, then the cell. Cells of a source that hold little water are filled once; a full one brings
// in just what its speed carries through its upstream side. Topping up every cell that is short of a particle would
// turn each chance clump into more water.
kernel void pour(constant Sea &s [[buffer(0)]], device const float4 *feed [[buffer(1)]],
                 device Spot *spot [[buffer(2)]], device Motion *motion [[buffer(3)]],
                 device Swirl *swirl [[buffer(4)]], device atomic_uint *count [[buffer(5)]],
                 device uint2 *place [[buffer(6)]], device atomic_uint *made [[buffer(7)]],
                 constant uint &room [[buffer(8)]], device const float *dist [[buffer(9)]],
                 device const uchar *wet [[buffer(10)]], device const uint *gate [[buffer(11)]],
                 constant bool &counted [[buffer(12)]], device const uint *args [[buffer(13)]],
                 constant int &flowing [[buffer(14)]], uint f [[thread_position_in_grid]]) {
    if (counted && f >= args[3]) return;
    int flat = as_type<int>(feed[f].w);
    int3 n = s.n.xyz, e = stride(n), c = int3(flat % n.x, flat / n.x % n.y, flat / (n.x * n.y));
    int i = at(c, n);
    float3 away;
    if (wet[i] != (flowing ? 2 : 0) || solid_at(dist, n, float3(c) + 0.5, away) < 1.0) return;
    float3 v = feed[f].xyz;
    int have = flowing ? 0 : int(atomic_load_explicit(&count[key(c, s.nb.xyz)], memory_order_relaxed));
    for (int a = 0; a < (flowing ? 3 : 1); a++) {
        float far = abs(v[a]) * s.dt / s.h;
        int most = REST;
        if (flowing) {
            if (wet[v[a] > 0 ? i - e[a] : i + e[a]] == 2) continue;
            most = int(REST * far * space(gate[i]) + chance(uint(flat), s.step, 20 + a));
        }
        for (int k = have; k < most; k++) {
            uint id = mixed(mixed(uint(flat) * 128 + uint(a * 40 + k)) + s.step * 0x9e3779b9u);
            float3 r = float3(chance(id, 1, 0), chance(id, 1, 1), chance(id, 1, 2)),
                   x = float3(c) + (flowing ? r : 0.5 * (float3(k & 1, k >> 1 & 1, k >> 2) + 0.1 + 0.8 * r)), normal;
            if (flowing) x[a] = v[a] > 0 ? c[a] + r[a] * far : c[a] + 1 - r[a] * far;
            if (any(x <= 0) || any(x >= float3(n)) || solid_at(dist, n, x, normal) < 0.1) continue;
            uint p = atomic_fetch_add_explicit(made, 1, memory_order_relaxed);
            if (p >= room) return;
            uint where = key(int3(x), s.nb.xyz);
            p += s.count;
            spot[p] = Spot{x, id};
            motion[p] = Motion{v, 0};
            swirl[p] = Swirl{
                half4(0, 0, 0,
                      half(min(1.0, s.arrives *
                                        (0.1 + 1.1 * smoothstep(0.25, 0.6, cloudy(x / 8 - v * (s.time / s.h / 8))))))),
                0, 0, 0};
            uint before_me = atomic_fetch_add_explicit(&count[where], 1, memory_order_relaxed);
            place[p] = uint2(where, before_me);
            atomic_fetch_max_explicit(&made[2], before_me + 1, memory_order_relaxed);
            if (before_me == CROWD) atomic_fetch_add_explicit(&made[3], 1, memory_order_relaxed);
        }
    }
}
// Full cells of a source, marked 2 in `wet`, start every step at their given speed. Water also has to appear where
// their upstream side is shut by a wall or by other water: that much new volume per step goes to the solver, through
// `crash`.
kernel void feed_wall(constant Sea &s [[buffer(0)]], device const float4 *feed [[buffer(1)]],
                      device packed_float3 *u [[buffer(2)]], device uchar *layer [[buffer(3)]],
                      device uchar *wet [[buffer(4)]], constant int &high [[buffer(5)]],
                      constant bool &counted [[buffer(6)]], device const uint *args [[buffer(7)]],
                      device const uint *gate [[buffer(8)]], device float *crash [[buffer(9)]],
                      device const float *dist [[buffer(10)]], uint f [[thread_position_in_grid]]) {
    if (counted && f >= args[3]) return;
    int flat = as_type<int>(feed[f].w);
    int3 n = s.n.xyz, e = stride(n), c = int3(flat % n.x, flat / n.x % n.y, flat / (n.x * n.y));
    int i = at(c, n);
    // Cells against a solid are left alone: shut in a crack, a source would have nowhere to go.
    float3 normal;
    if (!wet[i] || solid_at(dist, n, float3(c) + 0.5, normal) < 1.0) return;
    if (!high) wet[i] = 2;
    float more = 0;
    for (int a = 0; a < 3; a++) {
        int j = i + e[a];
        float v = feed[f][a];
        if (!high) {
            u[i][a] = v;
            layer[i * 3 + a] = 0;
            continue;
        }
        if (wet[j] != 2) {
            u[j][a] = v;
            layer[j * 3 + a] = 0;
        }
        int up = v > 0 ? i - e[a] : j;
        if (wet[up] != 2) more += abs(v) * (wet[up] ? 1 : 1 - gap(gate[v > 0 ? i : j], a));
    }
    if (high) crash[i] = more;
}
kernel void arrange(constant Sea &s [[buffer(0)]], device const uint *start [[buffer(1)]],
                    device const uint2 *place [[buffer(2)]], device const uint4 *spot [[buffer(3)]],
                    device const uint4 *motion [[buffer(4)]], device const uint4 *swirl [[buffer(5)]],
                    device uint4 *spot2 [[buffer(6)]], device uint4 *motion2 [[buffer(7)]],
                    device uint4 *swirl2 [[buffer(8)]], device const uint *made [[buffer(9)]],
                    uint p [[thread_position_in_grid]]) {
    if (p >= s.count + *made) return;
    uint2 k = place[p];
    if (k.x == GONE) return;
    uint to = start[k.x] + k.y;
    spot2[to] = spot[p];
    motion2[to] = motion[p];
    swirl2[to * 2] = swirl[p * 2];
    swirl2[to * 2 + 1] = swirl[p * 2 + 1];
}
kernel void clear_counts(device uint *x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] = 0; }

// ---- Whitewater: spray flies, foam rides the surface, bubbles rise. Which one a grain is depends only on how much
// water surrounds it.
struct White {
    packed_float3 x;
    float life;
    packed_float3 v;
    uint id;
}; // cells; seconds left; m/s
kernel void shed(constant Sea &s [[buffer(0)]], device const Spot *spot [[buffer(1)]],
                 device const Motion *motion [[buffer(2)]], device const float *rho [[buffer(3)]],
                 device White *out [[buffer(4)]], device atomic_uint *made [[buffer(5)]],
                 constant uint &room [[buffer(6)]], uint p [[thread_position_in_grid]]) {
    float3 x = spot[p].x, v = motion[p].v;
    float fast = dot(v, v);
    uint id = spot[p].id;
    if (fast < 0.5) return;
    int3 n = s.n.xyz;
    float deep = pick(rho, n, x);
    float3 g = -slope(rho, n, x);
    float edge = length(g), l = sqrt(fast);
    // Air is caught where water runs into water or tears, near the surface; and thrown off where a crest outruns the
    // rest.
    float caught = smoothstep(0.6, 6.0, motion[p].air) * smoothstep(1.25, 0.9, deep),
          crest = edge > 0.25 ? smoothstep(0.5, 1.0, dot(g, v) / (edge * l)) * smoothstep(3.0, 9.0, l) : 0;
    float energy = smoothstep(0.5, 30.0, 0.5 * fast),
          rate = energy * (120 * caught + 60 * crest) * s.spray * s.room_left * s.dt;
    int births = int(rate + chance(id, s.step, 11));
    births = min(births, 12);
    for (int k = 0; k < births; k++) {
        uint key = mixed(id * 31 + s.step * 977 + k);
        float3 r = float3(chance(key, 2, 0), chance(key, 2, 1), chance(key, 2, 2)) * 2 - 1;
        uint to = atomic_fetch_add_explicit(made, 1, memory_order_relaxed);
        if (to >= room) return;
        float back = chance(key, 2, 3);
        float3 w = v * (1 + 0.25 * chance(key, 2, 4)) + r * (0.12 * l + 0.1 * motion[p].air);
        out[to] = White{x + r * 0.6 - v * (s.dt * back / s.h), 1.2f + 3.5f * chance(key, 2, 5) * energy, w, key};
    }
}
kernel void drift(constant Sea &s [[buffer(0)]], device const White *in [[buffer(1)]], device White *out [[buffer(2)]],
                  device atomic_uint *made [[buffer(3)]], device const packed_float3 *u [[buffer(4)]],
                  device const float *rho [[buffer(5)]], device const uchar *layer [[buffer(6)]],
                  device const float *dist [[buffer(7)]], uint p [[thread_position_in_grid]]) {
    White w = in[p];
    float3 x = w.x, v = w.v;
    int3 n = s.n.xyz;
    float deep = pick(rho, n, x);
    if (deep < 0.25) {
        // Fine drops slow down sooner: sizes differ from grain to grain.
        float tau = 0.25 + 2.5 * pow(chance(w.id, 3, 0), 2.0);
        v = v * exp(-s.dt / tau) + s.gravity.xyz * tau * (1 - exp(-s.dt / tau));
        w.life -= 0.35 * s.dt;
    } else {
        float3 water = flow(u, n, x);
        if (deep < 0.85) {
            v = water;
            w.life -= s.dt / max(s.foam, 0.01f);
        } else {
            v = mix(water, v, exp(-s.dt * 12)) - s.gravity.xyz * (0.25 * s.dt * s.bubbles);
            w.life -= 0.5 * s.dt / max(s.foam, 0.01f);
        }
    }
    x += v * (s.dt / s.h);
    float3 normal;
    float d = solid_at(dist, n, x, normal);
    if (d < 0.05) {
        float l = length(normal);
        normal = l > 1e-6 ? normal / l : float3(0, 0, 1);
        x += normal * (0.05 - d);
        v -= normal * (1.15 * min(dot(v, normal), 0.0));
        v *= 0.8;
    }
    if (w.life <= 0 || any(x < 0) || any(x.xy >= float2(n.xy)) || x.z > 1.5 * float(n.z) || !all(isfinite(x)) ||
        !all(isfinite(v)))
        return;
    w.x = x;
    w.v = v;
    out[atomic_fetch_add_explicit(made, 1, memory_order_relaxed)] = w;
}

// ---- Which places of the solids are wet: when water last stood on them. `soaked` is that time in seconds, by cell;
// all writers of a step write the same. The eight cells around the place on the wall are marked, those that a look at
// that place mixes.
static void soak_at(constant Sea &s, device const float *dist, device float *soaked, float3 x, float reach,
                    float when) {
    int3 n = s.n.xyz;
    if (any(x < 0) || any(x >= float3(n))) return;
    float3 normal;
    float d = solid_at(dist, n, x, normal);
    if (d > reach) return;
    float l = length(normal);
    x -= (l > 1e-6 ? normal / l : float3(0)) * d;
    int3 c = int3(floor(x - 0.5));
    for (int k = 0; k < 8; k++) {
        int3 q = c + int3(k & 1, k >> 1 & 1, k >> 2);
        if (all(q >= 0) && all(q < n)) {
            int i = (q.z * n.y + q.y) * n.x + q.x;
            if (soaked[i] < when) soaked[i] = when;
        }
    }
}
kernel void soak(constant Sea &s [[buffer(0)]], device const Spot *spot [[buffer(1)]],
                 device const float *dist [[buffer(2)]], device float *soaked [[buffer(3)]],
                 uint p [[thread_position_in_grid]]) {
    soak_at(s, dist, soaked, spot[p].x, 1, s.time);
}
// A drop wets a place only partly.
kernel void soak_drops(constant Sea &s [[buffer(0)]], device const White *white [[buffer(1)]],
                       device const float *dist [[buffer(2)]], device float *soaked [[buffer(3)]],
                       uint p [[thread_position_in_grid]]) {
    soak_at(s, dist, soaked, white[p].x, 0.5, s.time - 0.6 * s.more.y);
}

// How wet a place is now, 0 to 255. when: now, and the seconds until it is dry.
kernel void dry(constant float2 &when [[buffer(0)]], device const float *since [[buffer(1)]],
                device uchar *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = uchar(round(255 * clamp(1 - (when.x - since[i]) / when.y, 0.0f, 1.0f)));
}

// ---- Drops in the air, for the picture: a list of those that are not under water, and how many there are around the
// middle of each cell, as whole numbers of 65536ths.
kernel void fly(constant Sea &s [[buffer(0)]], device const White *white [[buffer(1)]],
                device const float *rho [[buffer(2)]], device White *out [[buffer(3)]],
                device atomic_uint *made [[buffer(4)]], device atomic_uint *sum [[buffer(5)]],
                constant uint &adds [[buffer(6)]], uint p [[thread_position_in_grid]]) {
    White w = white[p];
    float3 x = w.x;
    int3 n = s.n.xyz;
    if (pick(rho, n, x) > 0.25) return;
    out[atomic_fetch_add_explicit(made, 1, memory_order_relaxed)] = w;
    if (!adds) return;
    x -= 0.5;
    int3 c = int3(floor(x));
    float3 f = x - float3(c);
    for (int k = 0; k < 8; k++) {
        int3 e = int3(k & 1, k >> 1 & 1, k >> 2), q = c + e;
        if (any(q < 0) || any(q >= n)) continue;
        float3 t = select(1 - f, f, e == 1);
        atomic_fetch_add_explicit(&sum[(q.z * n.y + q.y) * n.x + q.x], uint(rint(t.x * t.y * t.z * 65536)),
                                  memory_order_relaxed);
    }
}
// Light that each takes from a meter of the cell, as smoke does; it does not glow.
kernel void mist(constant float &each [[buffer(0)]], device const uint *sum [[buffer(1)]],
                 device half4 *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = half4(half(min(float(sum[i]) / 65536 * each, 60.0f)), 0, 0, 0);
}
kernel void paint(constant uchar4 &tint [[buffer(0)]], device uchar4 *out [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    out[i] = tint;
}

// ---- The surface, on a grid `ratio` times finer: average place of the particles nearby, less their size.
struct Skin {
    int4 n;
    float ratio, reach, size, pad;
};
// Each particle becomes a soft lens laid along the sheet, strand or body it belongs to (Yu and Turk 2013), so the drawn
// surface is one skin and not a heap of balls. The lens, the air and the pattern are averages over a neighborhood three
// particles wide.
struct Lens {
    float4 x;
    float4 g;
    float4 k;
}; // place, air; how the lens squeezes space: xx yy zz, amount of water; xy yz zx, lift
// ---- Surface-band compaction: skip deep bulk interior particles in skin_lens & skin_add.
kernel void skin_band_seed(constant Sea &s [[buffer(0)]], device const float *rho [[buffer(1)]],
                           device const uint *gate [[buffer(2)]], device uchar *out [[buffer(3)]],
                           uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id), n = s.n.xyz;
    if (any(c >= n)) return;
    int i = at(c, n);
    bool edge = c.x == 0 || c.x == n.x - 1 || c.y == 0 || c.y == n.y - 1 || c.z == 0 || c.z == n.z - 1;
    out[i] = (edge || rho[i] < 0.85f || space(gate[i]) < 0.99f) ? 1 : 0;
}
kernel void skin_band_dilate(constant Sea &s [[buffer(0)]], constant int2 &axis_rad [[buffer(1)]],
                             device const uchar *in [[buffer(2)]], device uchar *out [[buffer(3)]],
                             uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id), n = s.n.xyz;
    if (any(c >= n)) return;
    int a = axis_rad.x, r = axis_rad.y, e = stride(n)[a];
    int i = at(c, n);
    int lo = max(-r, -c[a]), hi = min(r, n[a] - 1 - c[a]);
    uchar v = 0;
    for (int d = lo; d <= hi; d++) v |= in[i + d * e];
    out[i] = v;
}
kernel void skin_band_bubble(constant Sea &s [[buffer(0)]], device const uchar *near4 [[buffer(1)]],
                             device const float *bubbly [[buffer(2)]], device uchar *inner [[buffer(3)]],
                             uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id), n = s.n.xyz;
    if (any(c >= n)) return;
    int i = at(c, n);
    if (near4[i] && bubbly[i] > 1e-4f) inner[i] = 1;
}
kernel void skin_pick(constant Sea &s [[buffer(0)]], device const Spot *spot [[buffer(1)]],
                      device const uchar *splat [[buffer(2)]], device uint *picked [[buffer(3)]],
                      device atomic_uint *args [[buffer(4)]], uint p [[thread_position_in_grid]]) {
    if (p >= s.count) return;
    int3 c = clamp(int3(float3(spot[p].x)), int3(0), s.n.xyz - 1);
    if (splat[at(c, s.n.xyz)]) {
        uint idx = atomic_fetch_add_explicit(args + 3, 1, memory_order_relaxed);
        picked[idx] = p;
    }
}
kernel void skin_pack(device uint *args [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint n = args[3];
    args[0] = (n + 255) / 256;
    args[1] = args[2] = 1;
}
kernel void skin_lens(constant Sea &s [[buffer(0)]], constant Skin &k [[buffer(1)]],
                      device const Spot *spot [[buffer(2)]], device const Swirl *swirl [[buffer(3)]],
                      device const uint *start [[buffer(4)]], device Lens *out [[buffer(5)]],
                      device const uint *picked [[buffer(6)]], device const uint *args [[buffer(7)]],
                      uint idx [[thread_position_in_grid]]) {
    if (idx >= args[3]) return;
    uint p = picked[idx];
    const float R = 1.5f, R2 = 2.25f, INV_R3 = 1.0f / (1.5f * 1.5f * 1.5f);
    float3 x = spot[p].x;
    int3 lo = max(int3(floor(x - R)), 0), hi = min(int3(floor(x + R)), s.n.xyz - 1);
    // Added up as whole numbers: a cell's particles lie in memory in another order in every run.
    const float W = 1048576;
    bool has_froth = s.froth.y > 0;
    int2 n0 = 0;
    int3 n1 = 0, n2 = 0, n3 = 0, n4 = 0, n5 = 0;
    for (int cz = lo.z; cz <= hi.z; cz++)
        for (int cy = lo.y; cy <= hi.y; cy++)
            for (int cx = lo.x; cx <= hi.x; cx++) {
                uint c = key(int3(cx, cy, cz), s.nb.xyz);
                for (uint q = start[c]; q < start[c + 1]; q++) {
                    float3 d = spot[q].x - x;
                    float d2 = dot(d, d);
                    if (d2 >= R2) continue;
                    float w = 1.0f - d2 * sqrt(d2) * INV_R3;
                    float wW = w * W;
                    float aw = float(swirl[q].a.w);
                    n0 += int2(rint(wW), rint(wW * aw));
                    n1 += int3(rint(d * wW));
                    n2 += int3(rint(d * d * wW));
                    n3 += int3(rint(d * d.yzx * wW));
                    if (has_froth) {
                        Swirl m = swirl[q];
                        n4 += int3(rint(w * float3(m.d.xyz) * 1024));
                        n5 += int3(rint(w * float3(m.b.w, m.c.w, m.d.w) * 1024));
                    }
                }
            }
    float sum = float(n0.x) / W, air = float(n0.y) / W;
    float3 mean = float3(n1) / W, a = float3(n2) / W, b = float3(n3) / W, one = float3(n4) / 1024,
           two = float3(n5) / 1024;
    mean /= sum;
    a = a / sum - 0.5 * mean * mean;
    b = b / sum - 0.5 * mean * mean.yzx;
    air /= sum;
    one /= sum;
    two /= sum;
    // Own axes of the spread, by in-place Givens Jacobi rotations on symmetric 3x3 A.
    float3x3 A = float3x3(float3(a.x, b.x, b.z), float3(b.x, a.y, b.y), float3(b.z, b.y, a.z)), V = float3x3(1);
    for (int turn = 0; turn < 9; turn++) {
        int i = turn % 3, j = (i + 1) % 3, k = (i + 2) % 3;
        float off = A[i][j];
        if (abs(off) < 1e-7f) continue;
        float aii = A[i][i], ajj = A[j][j];
        float tau = (ajj - aii) / (2.0f * off);
        float t = (tau < 0 ? -1.0f : 1.0f) / (abs(tau) + sqrt(tau * tau + 1.0f));
        float cs = rsqrt(t * t + 1.0f), sn = t * cs;
        A[i][i] = aii - t * off;
        A[j][j] = ajj + t * off;
        A[i][j] = A[j][i] = 0.0f;
        float aik = A[i][k], ajk = A[j][k];
        A[i][k] = A[k][i] = cs * aik - sn * ajk;
        A[j][k] = A[k][j] = sn * aik + cs * ajk;
        float3 vi = V[i], vj = V[j];
        V[i] = cs * vi - sn * vj;
        V[j] = sn * vi + cs * vj;
    }
    // Deep in water the spread is FULL each way; there the lens is a ball of the usual reach.
    const float FULL = 0.58;
    float3 size = sqrt(max(float3(A[0][0], A[1][1], A[2][2]), 0.0)) / FULL;
    size = clamp(size, max(0.4, 0.3 * max3(size.x, size.y, size.z)), 1.5);
    float3x3 S = float3x3(0);
    for (int e = 0; e < 3; e++) S[e][e] = 1 / size[e];
    float3x3 G = V * S * transpose(V);
    // The pattern lifts the skin a little; it never paints.
    float t = s.time / s.froth.z, first = 1 - abs(2 * fract(t) - 1), second = 1 - first, lift = 0;
    if (s.froth.y > 0)
        lift = (first * (lumps((x - one) / s.froth.x + floor(t) * 7.3, 1) - 0.5) +
                second * (lumps((x - two) / s.froth.x + floor(t + 0.5) * 7.3, 2) - 0.5)) /
               sqrt(first * first + second * second) * s.froth.y * air;
    // A lone particle is not a drop: drops are drawn as drops.
    float whole = smoothstep(3.0, 10.0, sum);
    out[idx] = Lens{float4(x + 0.7 * mean, air), float4(G[0][0], G[1][1], G[2][2], whole / (size.x * size.y * size.z)),
                    float4(G[1][0], G[2][1], G[0][2], lift)};
}
kernel void skin_add(constant Sea &s [[buffer(0)]], constant Skin &k [[buffer(1)]],
                     device const Lens *lens [[buffer(2)]], device atomic_int *sum [[buffer(3)]],
                     device atomic_int *milk [[buffer(4)]], device const uint *args [[buffer(5)]],
                     uint p [[thread_position_in_grid]]) {
    if (p >= args[3]) return;
    Lens m = lens[p];
    if (m.g.w <= 0) return;
    float3x3 G =
        float3x3(float3(m.g.x, m.k.x, m.k.z), float3(m.k.x, m.g.y, m.k.y), float3(m.k.z, m.k.y, m.g.z)) * (1 / k.reach);
    // How far the lens reaches along each axis of the grid: the rows of its inverse.
    float3x3 C;
    C[0] = cross(G[1], G[2]);
    C[1] = cross(G[2], G[0]);
    C[2] = cross(G[0], G[1]);
    float det = dot(G[0], C[0]);
    float3 far = float3(length(C[0]), length(C[1]), length(C[2])) / det;
    // Weights of all the lenses in full water add up to 1: the integral of (1 - r2)^3 over a ball is 64 pi / 315.
    float one = m.g.w * k.ratio * k.ratio * k.ratio / (REST * 0.6383 * k.reach * k.reach * k.reach) * (1 + m.k.w);
    float3 x = m.x.xyz * k.ratio;
    int3 lo = max(int3(ceil(x - far)), 0), hi = min(int3(floor(x + far)), k.n.xyz);
    int nx1 = k.n.x + 1, ny1 = k.n.y + 1;
    bool has_milk = m.x.w > 0.0f;
    float3 dz = G * (x - float3(lo));
    for (int c = lo.z; c <= hi.z; c++, dz -= G[2]) {
        float3 dy = dz;
        int cz_off = c * ny1;
        for (int b = lo.y; b <= hi.y; b++, dy -= G[1]) {
            float3 d = dy;
            int row = (cz_off + b) * nx1;
            for (int a = lo.x; a <= hi.x; a++, d -= G[0]) {
                float q = 1.0f - dot(d, d);
                if (q <= 0.0f) continue;
                q = q * q * q * one;
                int i = row + a;
                atomic_fetch_add_explicit(&sum[i], int(rint(q * SHARE)), memory_order_relaxed);
                if (has_milk)
                    atomic_fetch_add_explicit(&milk[i], int(rint(q * m.x.w * SHARE)), memory_order_relaxed);
            }
        }
    }
}
kernel void skin_foam(constant Sea &s [[buffer(0)]], constant Skin &k [[buffer(1)]],
                      device const White *white [[buffer(2)]], device atomic_int *sum [[buffer(3)]],
                      uint p [[thread_position_in_grid]]) {
    float3 x = white[p].x * k.ratio;
    int3 c = int3(floor(x));
    float3 f = x - float3(c);
    if (any(c < 0) || any(c >= k.n.xyz)) return;
    for (int j = 0; j < 8; j++) {
        int3 e = int3(j & 1, j >> 1 & 1, j >> 2);
        float3 w = select(1 - f, f, e == 1);
        int3 q = c + e;
        atomic_fetch_add_explicit(&sum[(q.z * (k.n.y + 1) + q.y) * (k.n.x + 1) + q.x],
                                  int(rint(w.x * w.y * w.z * 4096)), memory_order_relaxed);
    }
}
// About a distance in fine cells, below 0 in water: the skin lies where the lenses add up to `size`.
kernel void skin_shape(constant Sea &s [[buffer(0)]], constant Skin &k [[buffer(1)]], device int *sum [[buffer(2)]],
                       device float *out [[buffer(3)]], device int *milk [[buffer(4)]],
                       device const uchar *inner [[buffer(5)]], uint3 id [[thread_position_in_grid]]) {
    int3 f = int3(id), fn = k.n.xyz;
    if (any(f > fn)) return;
    int i = (f.z * (fn.y + 1) + f.y) * (fn.x + 1) + f.x;
    int3 cc = min(f / int(k.ratio), s.n.xyz - 1);
    int v = sum[i];
    sum[i] = 0;
    if (!inner[at(cc, s.n.xyz)]) {
        milk[i] = 0;
        out[i] = -k.reach;
        return;
    }
    milk[i] = v > 1000 ? int(4096 * (float(milk[i]) / float(v))) : -1;
    out[i] = v > 0 ? max(1 - float(v) / SHARE / k.size, -1.0) * k.reach : k.reach;
}
kernel void skin_smooth(constant Sea &s [[buffer(0)]], constant Skin &k [[buffer(1)]],
                        constant float &amount [[buffer(2)]], device const float *in [[buffer(3)]],
                        device float *out [[buffer(4)]], device const uchar *inner [[buffer(5)]],
                        uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id), n = k.n.xyz;
    if (any(c > n)) return;
    int3 e = int3(1, n.x + 1, (n.x + 1) * (n.y + 1));
    int i = c.x + c.y * e.y + c.z * e.z;
    float here = in[i];
    if (here >= k.reach) {
        out[i] = here;
        return;
    }
    int3 cc = min(c / int(k.ratio), s.n.xyz - 1);
    if (!inner[at(cc, s.n.xyz)]) {
        out[i] = -k.reach;
        return;
    }
    float sum = 0;
    for (int a = 0; a < 3; a++) sum += (c[a] > 0 ? in[i - e[a]] : here) + (c[a] < n[a] ? in[i + e[a]] : here);
    out[i] = mix(here, sum / 6, amount);
}
// How white the drawn surface is at each of its points: the bubbles in the water, then what floats on it. `cells` and
// `place` as in mesher.metal; `skin`: five floats a point.
kernel void skin_white(constant int4 &size [[buffer(0)]], constant float2 &look [[buffer(1)]],
                       device const int *milk [[buffer(2)]], device const int *foam [[buffer(3)]],
                       device const uint *cells [[buffer(4)]], device const packed_float3 *place [[buffer(5)]],
                       device float *skin [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    int3 n = size.xyz, w = n + 2, e = int3(1, n.x + 1, (n.x + 1) * (n.y + 1));
    uint cell = cells[i];
    int3 c = int3(cell % uint(w.x), cell / uint(w.x) % uint(w.y), cell / (uint(w.x) * uint(w.y))) - 1;
    device float *out = skin + ulong(i) * 5;
    if (any(c < 0) || any(c >= n)) {
        out[3] = 0;
        return;
    }
    int at = c.x + c.y * e.y + c.z * e.z;
    float sum = 0, count = 0, floats = 0;
    for (int k = 0; k < 8; k++) {
        int q = at + (k & 1) + (k >> 1 & 1) * e.y + (k >> 2) * e.z;
        floats += float(foam[q]);
        if (milk[q] >= 0) {
            sum += float(milk[q]);
            count += 1;
        }
    }
    // Light goes in some way: what counts is the air on that way, not at the skin alone. Foam floating on clear water
    // is thin.
    sum = sum / 4096 / max(count, 1.0f);
    count = 1;
    float3 x = float3(c) + float3(place[i]) + 0.5, g = float3(out[0], out[1], out[2]);
    for (int k = 1; k <= 4; k++) {
        float3 q = x - g * (float(k) * look.x);
        if (any(q < 0) || any(int3(q) > n)) break;
        int3 b = int3(q);
        int m = milk[b.x + b.y * e.y + b.z * e.z];
        if (m < 0) break;
        sum += float(m) / 4096;
        count += 1;
    }
    // A few stray bubbles do not cloud water: it goes from clear to white over a smooth curve.
    float air = sum / count, t = clamp((air - 0.04f) / 0.26f, 0.0f, 1.0f);
    air *= t * t * (3 - 2 * t);
    out[3] = 1 - (1 - min(air, 1.0f)) * exp(-floats / 4096 * look.y);
}
