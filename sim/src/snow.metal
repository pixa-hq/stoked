#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)

// The skin of what lies in a field, tile by tile (rigs/src/snow.rs says what it means). Every node adds up the grains
// near it, always in the same order: grains lie sorted by bins two gaps wide, counted through the whole field, so two
// tiles that share a node find the very same value there.
struct Field {
    float4 lo;
    int4 from, size;
    float wide, reach, full, band;
    uint side, cells, chunk, pad;
}; // lo: corner of the field, gap; from, size: the table of chunks
struct Tile {
    int c[3];
    uint ends;
    uint near[27];
    uint known[7];
    uint pad[2];
};
struct Grain {
    packed_float3 p;
    float much;
    packed_float3 u;
    float dense;
    packed_float3 v;
    float pad;
};
struct Node {
    float torn, packed_;
    packed_float3 u, v;
}; // how broken; how dense; how far it came, m; its speed, m/s
#define GIVEN device const uint *table, device const float *chunks, device atomic_uint *missing
#define PASS table, chunks, missing

static inline float smooth(float a, float b, float x) {
    float t = clamp((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3 - 2 * t);
}
// Signed distance to the shape the field was given, no further than three gaps. In the table: 0 nothing near, all bits
// set: not worked out yet, else one more than the chunk's number.
static float given(float3 p, constant Field &f, GIVEN) {
    float3 q = (p - f.lo.xyz) / f.wide, b = floor(q);
    int3 c = int3(b) - f.from.xyz;
    if (any(c < 0) || any(c >= f.size.xyz)) return f.band;
    uint at = uint((c.z * f.size.y + c.y) * f.size.x + c.x), slot = table[at];
    if (slot == 0) return f.band;
    if (slot == 0xffffffffu) {
        atomic_store_explicit(&missing[at + 1], 1u, memory_order_relaxed);
        atomic_store_explicit(&missing[0], 1u, memory_order_relaxed);
        return f.band;
    }
    uint S = f.chunk;
    float3 x = (q - b) * float(S - 1), i = min(floor(x), float3(float(S - 2))), t = x - i;
    device const float *v = chunks + ulong(slot - 1) * (S * S * S) + (uint(i.z) * S + uint(i.y)) * S + uint(i.x);
    float r[4];
    for (uint k = 0; k < 4; k++) {
        device const float *w = v + (k & 1) * S + (k >> 1) * S * S;
        r[k] = w[0] + (w[1] - w[0]) * t.x;
    }
    float a = r[0] + (r[1] - r[0]) * t.y, z = r[2] + (r[3] - r[2]) * t.y;
    return a + (z - a) * t.z;
}
static inline ulong mix_(ulong z) {
    z += 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    return z ^ (z >> 31);
}
// `noise` of field.rs, with short numbers.
static float noise(float3 p, ulong seed) {
    float3 b = floor(p), f = p - b;
    f = f * f * (3 - 2 * f);
    float sum = 0;
    for (int c = 0; c < 8; c++) {
        int3 o = int3(c & 1, c >> 1 & 1, c >> 2), q = int3(b) + o;
        float w = (o.x ? f.x : 1 - f.x) * (o.y ? f.y : 1 - f.y) * (o.z ? f.z : 1 - f.z);
        ulong h = mix_(ulong(long(q.x)) * 0x9e3779b97f4a7c15ul ^ ulong(long(q.y)) * 0xc2b2ae3d27d4eb4ful ^
                       ulong(long(q.z)) * 0x165667b19e3779f9ul ^ seed);
        sum += w * (2 * (float(uint(h >> 40)) / 16777216.0f) - 1);
    }
    return sum;
}
static inline float3x3 inverse_(float3x3 m) {
    float3 a = cross(m[1], m[2]), b = cross(m[2], m[0]), c = cross(m[0], m[1]);
    float d = 1 / dot(m[2], c);
    return transpose(float3x3(a * d, b * d, c * d));
}
static inline float dots(float3x3 a, float3x3 b) { return dot(a[0], b[0]) + dot(a[1], b[1]) + dot(a[2], b[2]); }
// How far the snow at a place came, and how much it lost its order: `came` in snow.rs.
static float came(thread const float *n, float gap, thread float3 &from) {
    float w = 1 / n[0];
    float3 u = float3(n[1], n[2], n[3]) * w, d = float3(n[9], n[10], n[11]) * w;
    float3x3 c = float3x3(float3(n[18], n[19], n[20]) * w - u * d.x, float3(n[21], n[22], n[23]) * w - u * d.y,
                          float3(n[24], n[25], n[26]) * w - u * d.z);
    float xy = n[15] * w - d.x * d.y, yz = n[16] * w - d.y * d.z, zx = n[17] * w - d.z * d.x, more = 0.03f * gap * gap;
    float3x3 m = float3x3(float3(n[12] * w - d.x * d.x, xy, zx), float3(xy, n[13] * w - d.y * d.y, yz),
                          float3(zx, yz, n[14] * w - d.z * d.z));
    float3x3 g =
        c * inverse_(float3x3(m[0] + float3(more, 0, 0), m[1] + float3(0, more, 0), m[2] + float3(0, 0, more)));
    float left = max(n[4] * w - dot(u, u) - 2 * dots(g, c) + dots(g * m, g), 0.0f);
    float3x3 f = float3x3(float3(1, 0, 0) - g[0], float3(0, 1, 0) - g[1], float3(0, 0, 1) - g[2]), e = transpose(f) * f;
    e = float3x3((e[0] - float3(1, 0, 0)) * 0.5f, (e[1] - float3(0, 1, 0)) * 0.5f, (e[2] - float3(0, 0, 1)) * 0.5f);
    from = u - g * d;
    return sqrt(left / (gap * gap) + 0.3f * 2 * dots(e, e));
}
// Whether the chunk is made in which a node lies, or a place `off` tenths of a node from it.
static inline bool made(device const Tile &t, int3 n, int3 off, int per) {
    int3 q;
    for (int a = 0; a < 3; a++) {
        int x = (n[a] - 2) * 10 + off[a], w = per * 10;
        x = x >= 0 ? x / w : -((w - 1 - x) / w);
        q[a] = clamp(x, -2, 3) + 2;
    }
    uint k = uint(q.x + q.y * 6 + q.z * 36);
    return t.known[k / 32] >> (k % 32) & 1;
}
// Node `n` of a tile, and `off` nodes from there. Whole numbers are counted through the entire field, so tiles that
// share a node find the same place to the last bit.
static inline float3 place(device const Tile &t, int3 n, float3 off, constant Field &f) {
    return f.lo.xyz + (float3(int3(t.c[0], t.c[1], t.c[2]) * int(f.cells) - 2 + n) + off) * (f.lo.w * 0.5f);
}

kernel void snow_field(constant Field &f [[buffer(0)]], device const Tile *tiles [[buffer(1)]],
                       device const uint *start [[buffer(2)]], device const Grain *grains [[buffer(3)]],
                       device const uint *table [[buffer(4)]], device const float *chunks [[buffer(5)]],
                       device atomic_uint *missing [[buffer(6)]], device float *field [[buffer(7)]],
                       device Node *nodes [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    uint S = f.side;
    device const Tile &t = tiles[i / (S * S * S)];
    int3 n = int3(int(i % S), int(i / S % S), int(i / (S * S) % S));
    float gap = f.lo.w;
    float3 p = place(t, n, float3(0), f);
    float s[27];
    for (int k = 0; k < 27; k++) s[k] = 0;
    float r2 = 1 / (f.reach * f.reach);
    // Four nodes to a bin; 3.6 nodes is as far as a grain reaches.
    int3 a = int3(floor((float3(n - 2) - 3.7f) / 4)), b = int3(floor((float3(n - 2) + 3.7f) / 4));
    for (int z = a.z; z <= b.z; z++)
        for (int y = a.y; y <= b.y; y++)
            for (int x = a.x; x <= b.x; x++) {
                int3 c = int3(x < 0 ? 0 : x > 7 ? 2 : 1, y < 0 ? 0 : y > 7 ? 2 : 1, z < 0 ? 0 : z > 7 ? 2 : 1);
                uint slot = t.near[c.x + c.y * 3 + c.z * 9];
                if (slot == 0xffffffffu) continue;
                int3 l = int3(x, y, z) - (c - 1) * 8;
                uint k = slot * 513 + uint((l.z * 8 + l.y) * 8 + l.x);
                for (uint j = start[k]; j < start[k + 1]; j++) {
                    Grain g = grains[j];
                    if (g.much <= 0) continue;
                    float3 d = float3(g.p) - p;
                    float v = 1 - dot(d, d) * r2;
                    if (v <= 0) continue;
                    float w = g.much * v * v * v;
                    float3 e = d * w, u = float3(g.u), q = float3(g.v);
                    s[0] += w;
                    s[1] += w * u.x;
                    s[2] += w * u.y;
                    s[3] += w * u.z;
                    s[4] += w * dot(u, u);
                    s[5] += w * q.x;
                    s[6] += w * q.y;
                    s[7] += w * q.z;
                    s[8] += w * g.dense;
                    s[9] += e.x;
                    s[10] += e.y;
                    s[11] += e.z;
                    s[12] += e.x * d.x;
                    s[13] += e.y * d.y;
                    s[14] += e.z * d.z;
                    s[15] += e.x * d.y;
                    s[16] += e.y * d.z;
                    s[17] += e.z * d.x;
                    for (int h = 0; h < 3; h++) {
                        s[18 + h * 3] += e[h] * u.x;
                        s[19 + h * 3] += e[h] * u.y;
                        s[20 + h * 3] += e[h] * u.z;
                    }
                }
            }
    int per = int(f.cells) / 2;
    float full = s[0] / f.full;
    float3 u = 0;
    float apart = 0;
    if (s[0] > 0) apart = came(s, gap, u);
    // At a surface half of what is around is air.
    float dense = s[0] > 0 ? clamp(2 * s[8] / s[0], 1.0f, 4.0f) : 1.0f, d = 0, out;
    if (!made(t, n, int3(0), per)) {
        out = given(p, f, PASS);
        if (s[0] > 0) out = min(out, (0.4f - full) * 1.6f * gap);
    } else if (s[0] < 0.02f)
        out = 1.6f * 0.4f * gap;
    else {
        d = smooth(0.7f, 1.6f, apart);
        float kept = 0, loose = 0;
        if (d < 1) {
            kept = given(p - u, f, PASS);
            bool rim = false;
            // Next to what is no grains yet some are missing, but not the snow.
            for (int k = 0; k < 5 && !rim; k++) {
                int3 o = k == 0   ? int3(1, 0, 0)
                         : k == 1 ? int3(0, 1, 0)
                         : k == 2 ? int3(-1, 0, 0)
                         : k == 3 ? int3(0, -1, 0)
                                  : int3(0, 0, -1);
                rim = !made(t, n, o * 36, per) && given(p + float3(o) * f.reach, f, PASS) < 0;
            }
            if (!rim) kept = max(kept, (0.2f - full) * 1.6f * gap);
        }
        // Broken faces are rough at every scale down to the finest the skin can show; what was pressed is smooth.
        if (d > 0) {
            loose = (0.4f - full) * 1.6f * gap;
            if (full >= 0.1f && full < 0.9f) {
                float3 q = (p - u * 0.98f) / gap;
                loose += gap * (0.08f * noise(q / 1.4f, 5) + 0.2f * noise(q / 3.7f, 6)) / (dense * dense);
            }
        }
        out = kept + (loose - kept) * d;
    }
    field[i] = round(out / (1e-3f * gap)) * (1e-3f * gap);
    Node o;
    o.torn = d;
    o.packed_ = dense;
    o.u = packed_float3(u);
    o.v = packed_float3(s[0] > 0 ? float3(s[5], s[6], s[7]) / s[0] : float3(0));
    nodes[i] = o;
}
// The field `off` nodes from node `n` of its tile.
static float sample_(device const float *v, int3 n, float3 off, uint S) {
    float3 b = floor(off), t = off - b;
    int3 i = n + int3(b);
    for (int a = 0; a < 3; a++) {
        if (i[a] < 0) {
            i[a] = 0;
            t[a] = 0;
        }
        if (i[a] > int(S) - 2) {
            i[a] = int(S) - 2;
            t[a] = 1;
        }
    }
    device const float *w = v + (uint(i.z) * S + uint(i.y)) * S + uint(i.x);
    float sum = 0;
    for (uint c = 0; c < 8; c++)
        sum += (c & 1 ? t.x : 1 - t.x) * (c >> 1 & 1 ? t.y : 1 - t.y) * (c >> 2 ? t.z : 1 - t.z) *
               w[(c & 1) + (c >> 1 & 1) * S + (c >> 2) * S * S];
    return sum;
}
constant int2 EDGES[12] = {int2(0, 1), int2(2, 3), int2(4, 5), int2(6, 7), int2(0, 2), int2(1, 3),
                           int2(4, 6), int2(5, 7), int2(0, 4), int2(1, 5), int2(2, 6), int2(3, 7)};
// 13 floats a point: place, normal, how far it came, speed, how dense. The length of the normal says how broken the
// surface is there.
kernel void snow_point(constant Field &f [[buffer(0)]], device const Tile *tiles [[buffer(1)]],
                       device const float *field [[buffer(2)]], device const Node *nodes [[buffer(3)]],
                       device const uint *cells [[buffer(4)]], device float *out [[buffer(5)]],
                       uint i [[thread_position_in_grid]]) {
    uint S = f.side, all = S * S * S, k = cells[i] % all, m = cells[i] / all;
    device const Tile &t = tiles[m];
    device const float *d = field + ulong(m) * all;
    int3 c = int3(int(k % S), int(k / S % S), int(k / (S * S)));
    float v[8];
    for (uint j = 0; j < 8; j++) v[j] = d[k + (j & 1) + (j >> 1 & 1) * S + (j >> 2) * S * S];
    float3 mid = 0;
    float n = 0;
    for (int e = 0; e < 12; e++) {
        int a = EDGES[e].x, b = EDGES[e].y;
        if ((v[a] < 0) == (v[b] < 0)) continue;
        float3 x = float3(a & 1, a >> 1 & 1, a >> 2), y = float3(b & 1, b >> 1 & 1, b >> 2);
        mid += x + (y - x) * (v[a] / (v[a] - v[b]));
        n += 1;
    }
    mid /= n;
    float3 q = mid;
    const float e = 0.9f;
    float s = f.lo.w * 0.5f;
    float3 up = float3(sample_(d, c, q + float3(e, 0, 0), S) - sample_(d, c, q - float3(e, 0, 0), S),
                       sample_(d, c, q + float3(0, e, 0), S) - sample_(d, c, q - float3(0, e, 0), S),
                       sample_(d, c, q + float3(0, 0, e), S) - sample_(d, c, q - float3(0, 0, e), S));
    float l = length(up);
    up = l > 0 ? up / l : float3(0, 0, 1);
    // There the seam runs exactly along the side: the point goes onto it, along the surface.
    for (int a = 0; a < 3; a++) {
        int to = c[a] == 1 && (t.ends >> a & 1)                        ? 2
                 : c[a] == int(f.cells) + 2 && (t.ends >> (a + 3) & 1) ? int(f.cells) + 2
                                                                       : -1;
        if (to < 0) continue;
        q[a] = float(to - c[a]);
        float3 way = up;
        way[a] = 0;
        float w = dot(way, way);
        if (w > 0.1f) q -= way * clamp(sample_(d, c, q, S) / w, -s, s) / s;
    }
    int3 r = c + int3(round(mid));
    Node o = nodes[ulong(m) * all + uint((r.z * int(S) + r.y) * int(S) + r.x)];
    float3 p = place(t, c, q, f);
    up *= 1 + o.torn;
    device float *z = out + ulong(i) * 13;
    for (int a = 0; a < 3; a++) {
        z[a] = p[a];
        z[a + 3] = up[a];
    }
    z[6] = o.u.x;
    z[7] = o.u.y;
    z[8] = o.u.z;
    z[9] = o.v.x;
    z[10] = o.v.y;
    z[11] = o.v.z;
    z[12] = o.packed_;
}
// The field where a grain is. `ask`: tile, grain.
kernel void snow_at(constant Field &f [[buffer(0)]], device const Tile *tiles [[buffer(1)]],
                    device const float *field [[buffer(2)]], device const Grain *grains [[buffer(3)]],
                    device const uint2 *ask [[buffer(4)]], device float *out [[buffer(5)]],
                    uint i [[thread_position_in_grid]]) {
    uint2 a = ask[i];
    device const Tile &t = tiles[a.x];
    uint S = f.side;
    float3 lo = place(t, int3(0), float3(0), f);
    out[i] = sample_(field + ulong(a.x) * (S * S * S), int3(0), (float3(grains[a.y].p) - lo) / (f.lo.w * 0.5f), S);
}
/// No chunk is missing yet.
kernel void snow_clear(constant Field &f [[buffer(0)]], device uint *missing [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    missing[i] = 0;
}
