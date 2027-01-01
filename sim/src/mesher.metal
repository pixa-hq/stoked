#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)

// A field in, a mesh out: one point in every cell the surface crosses, joined by quads (surface nets). Below 0 is
// inside.
//
// The field has a value at each corner of its cells. Outside of it everything is air, so one more layer of cells lies
// around it and the mesh is closed there too: cell and corner `c` here are `c - 1` of the field. Work goes by blocks of
// 8 x 8 x 8 cells. A block keeps one bit a cell, set if the cell has a point; with the number of points before the
// block that gives any cell's point, without a table.
struct Shape {
    int4 k, n, nb;
    float4 origin;
    float h;
    uint stride;
    uint pad[2];
}; // corners of the field; cells; blocks

static inline float value(device const float *d, int3 c, int3 k) {
    c -= 1;
    return any(c < 0) || any(c >= k) ? 1.0f : d[(ulong(c.z) * k.y + c.y) * k.x + c.x];
}
static inline int3 block(uint b, int3 nb) { return int3(b % nb.x, b / nb.x % nb.y, b / (nb.x * nb.y)) * 8; }
// Which of the 9 x 9 x 9 corners of a block are inside, a row of x to a word.
static inline bool rows(device const float *d, constant Shape &s, uint b, thread uint *r) {
    int3 o = block(b, s.nb.xyz), k = s.k.xyz;
    uint some = 0, all_in = 511;
    if (all(o >= 1) && all(o + 8 < k)) {
        ulong row = ulong(k.x), slab = row * ulong(k.y);
        ulong base = (ulong(o.z - 1) * ulong(k.y) + ulong(o.y - 1)) * row + ulong(o.x - 1);
        for (int z = 0; z < 9; z++)
            for (int y = 0; y < 9; y++) {
                device const float *p = d + base + ulong(z) * slab + ulong(y) * row;
                uint w = uint(p[0] < 0) | (uint(p[1] < 0) << 1) | (uint(p[2] < 0) << 2) | (uint(p[3] < 0) << 3) |
                         (uint(p[4] < 0) << 4) | (uint(p[5] < 0) << 5) | (uint(p[6] < 0) << 6) | (uint(p[7] < 0) << 7) |
                         (uint(p[8] < 0) << 8);
                r[z * 9 + y] = w;
                some |= w;
                all_in &= w;
            }
        return some != 0 && all_in != 511;
    }
    for (int z = 0; z < 9; z++)
        for (int y = 0; y < 9; y++) {
            uint w = 0;
            for (int x = 0; x < 9; x++) w |= uint(value(d, o + int3(x, y, z), k) < 0) << x;
            r[z * 9 + y] = w;
            some |= w;
            all_in &= w;
        }
    return some != 0 && all_in != 511;
}
// Of a row of eight cells: those with a point.
static inline uint mixed(thread const uint *r, int y, int z) {
    uint a = r[z * 9 + y], b = r[z * 9 + y + 1], c = r[z * 9 + y + 9], d = r[z * 9 + y + 10], any = a | b | c | d,
         all = a & b & c & d;
    return (any | any >> 1) & ~(all & all >> 1) & 255;
}
// Of a row of eight corners: whose edge along x, y, z the surface crosses.
static inline uint3 crossed(thread const uint *r, int y, int z) {
    uint a = r[z * 9 + y];
    return uint3((a ^ a >> 1) & 255, (a ^ r[z * 9 + y + 1]) & 255, (a ^ r[z * 9 + y + 9]) & 255);
}

kernel void mesh_count(constant Shape &s [[buffer(0)]], device const float *d [[buffer(1)]],
                       device uint *mask [[buffer(2)]], device uint *count [[buffer(3)]],
                       uint b [[thread_position_in_grid]]) {
    uint r[81];
    uint points = 0, quads = 0, m[16];
    for (int i = 0; i < 16; i++) m[i] = 0;
    if (rows(d, s, b, r))
        for (int z = 0; z < 8; z++)
            for (int y = 0; y < 8; y++) {
                uint w = mixed(r, y, z);
                uint3 e = crossed(r, y, z);
                m[z * 2 + y / 4] |= w << (y % 4 * 8);
                points += popcount(w);
                quads += popcount(e.x) + popcount(e.y) + popcount(e.z);
            }
    for (int i = 0; i < 16; i++) mask[b * 16 + i] = m[i];
    count[b * 2] = points;
    count[b * 2 + 1] = quads;
}

static inline uint point_of(int3 c, constant Shape &s, device const uint *mask, device const uint *first) {
    int3 g = c / 8, l = c - g * 8;
    uint b = uint((g.z * s.nb.y + g.y) * s.nb.x + g.x), w = l.z * 2 + l.y / 4, id = first[b * 2];
    for (uint i = 0; i < w; i++) id += popcount(mask[b * 16 + i]);
    return id + popcount(mask[b * 16 + w] & ((1u << (l.y % 4 * 8 + l.x)) - 1));
}
// `first`: points and quads before each block.
kernel void mesh_join(constant Shape &s [[buffer(0)]], device const float *d [[buffer(1)]],
                      device const uint *mask [[buffer(2)]], device const uint *first [[buffer(3)]],
                      device const uint *full [[buffer(4)]], device uint *cells [[buffer(5)]],
                      device uint *out [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    uint b = full[i], r[81];
    rows(d, s, b, r);
    int3 o = block(b, s.nb.xyz);
    uint p = first[b * 2];
    ulong t = ulong(first[b * 2 + 1]) * 6;
    for (int z = 0; z < 8; z++)
        for (int y = 0; y < 8; y++) {
            for (uint w = mixed(r, y, z); w; w &= w - 1) {
                int3 c = o + int3(int(ctz(w)), y, z);
                cells[p++] = (uint(c.z) * s.n.y + c.y) * s.n.x + c.x;
            }
            uint3 e = crossed(r, y, z);
            for (uint w = e.x | e.y | e.z; w; w &= w - 1) {
                int x = int(ctz(w));
                int3 c = o + int3(x, y, z);
                bool in = r[z * 9 + y] >> x & 1;
                // A crossed edge between two corners is shared by four cells, whose points make a quad. It faces out.
                for (int a = 0; a < 3; a++)
                    if (e[a] >> x & 1) {
                        int3 u = a == 0   ? int3(0, 1, 0)
                                 : a == 1 ? int3(0, 0, 1)
                                          : int3(1, 0, 0),
                             v = a == 0   ? int3(0, 0, 1)
                                 : a == 1 ? int3(1, 0, 0)
                                          : int3(0, 1, 0);
                        uint q0 = point_of(c - u - v, s, mask, first), q1 = point_of(c - v, s, mask, first),
                             q2 = point_of(c, s, mask, first), q3 = point_of(c - u, s, mask, first);
                        out[t] = q0;
                        out[t + 1] = in ? q1 : q2;
                        out[t + 2] = in ? q2 : q1;
                        out[t + 3] = q0;
                        out[t + 4] = in ? q2 : q3;
                        out[t + 5] = in ? q3 : q2;
                        t += 6;
                    }
            }
        }
}
// Each point: the mean of where the surface crosses its cell's edges. `place` is that within the cell, for whoever adds
// more to the point.
kernel void mesh_points(constant Shape &s [[buffer(0)]], device const float *d [[buffer(1)]],
                        device const uint *cells [[buffer(2)]], device packed_float3 *points [[buffer(3)]],
                        device float *normals [[buffer(4)]], device packed_float3 *place [[buffer(5)]],
                        uint i [[thread_position_in_grid]]) {
    uint cell = cells[i];
    int3 c = int3(cell % s.n.x, cell / s.n.x % s.n.y, cell / (uint(s.n.x) * s.n.y));
    float v[8];
    for (int k = 0; k < 8; k++) v[k] = value(d, c + int3(k & 1, k >> 1 & 1, k >> 2), s.k.xyz);
    float p[3] = {0, 0, 0}, g[3], count = 0;
    for (int a = 0; a < 3; a++)
        for (int k = 0; k < 8; k++)
            if (!(k >> a & 1)) {
                float x = v[k], y = v[k | 1 << a];
                if ((x < 0) == (y < 0)) continue;
                for (int e = 0; e < 3; e++) p[e] += e == a ? x / (x - y) : float(k >> e & 1);
                count += 1;
            }
    for (int a = 0; a < 3; a++) p[a] /= count;
    for (int a = 0; a < 3; a++) {
        g[a] = 0;
        for (int k = 0; k < 8; k++)
            if (!(k >> a & 1)) {
                float w = 1;
                for (int e = 0; e < 3; e++)
                    if (e != a) w *= k >> e & 1 ? p[e] : 1 - p[e];
                g[a] += w * (v[k | 1 << a] - v[k]);
            }
    }
    float l = max(sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]), 1e-9f);
    float3 at = float3(p[0], p[1], p[2]);
    place[i] = packed_float3(at);
    points[i] = packed_float3((float3(c - 1) + at) * s.h + s.origin.xyz);
    for (uint a = 0; a < s.stride; a++) normals[ulong(i) * s.stride + a] = a < 3 ? g[a] / l : 0.0f;
}

// ---- A field in tiles of `side` nodes a side, each with two nodes of the tile before it and two of the one after. The
// mesh of a tile fits those beside it, because both read the same values there. Where the tile beside is not drawn this
// way (`ends`, a bit a side: lower x y z, upper x y z), one more row closes the gap. Rows of cells along x, points and
// triangles in the order of tile, z, y, x.
struct Rows {
    uint side, tiles;
};
struct Row {
    uint t, y, z, base;
};
static inline Row row_of(uint r, constant Rows &s) {
    uint w = s.side - 3, t = r / (w * w);
    Row o;
    o.t = t;
    o.z = r / w % w + 1;
    o.y = r % w + 1;
    o.base = ((t * s.side + o.z) * s.side + o.y) * s.side;
    return o;
}
static inline bool skin_in(device const float *d, uint k, uint n) {
    uint in = 0;
    for (uint c = 0; c < 8; c++) in += d[k + (c & 1) + (c >> 1 & 1) * n + (c >> 2) * n * n] < 0;
    return in != 0 && in != 8;
}
// Where along x the quads of this row end; 0 if it has none.
static inline uint quads_to(Row w, uint side, uint ends) {
    uint top = side - 3;
    return w.y < 2 || w.z < 2 || w.y >= top + (ends >> 4 & 1) || w.z >= top + (ends >> 5 & 1) ? 0
                                                                                              : top + (ends >> 3 & 1);
}
kernel void rows_count(constant Rows &s [[buffer(0)]], device const float *d [[buffer(1)]],
                       device const uint *ends [[buffer(2)]], device uint *count [[buffer(3)]],
                       uint r [[thread_position_in_grid]]) {
    Row w = row_of(r, s);
    uint n = s.side, points = 0, quads = 0, to = quads_to(w, n, ends[w.t]);
    for (uint x = 1; x < n - 2; x++) points += skin_in(d, w.base + x, n);
    for (uint x = 2; x < to; x++) {
        uint k = w.base + x;
        bool here = d[k] < 0;
        quads += uint(here != (d[k + 1] < 0)) + uint(here != (d[k + n] < 0)) + uint(here != (d[k + n * n] < 0));
    }
    count[r * 2] = points;
    count[r * 2 + 1] = quads;
}
// `first`: points and quads before each row. `name`: the point of each cell; `cells`: the cell of each point.
kernel void rows_name(constant Rows &s [[buffer(0)]], device const float *d [[buffer(1)]],
                      device const uint *first [[buffer(2)]], device uint *name [[buffer(3)]],
                      device uint *cells [[buffer(4)]], uint r [[thread_position_in_grid]]) {
    Row w = row_of(r, s);
    uint p = first[r * 2];
    for (uint x = 1; x < s.side - 2; x++)
        if (skin_in(d, w.base + x, s.side)) {
            name[w.base + x] = p;
            cells[p++] = w.base + x;
        }
}
// Points are counted from the first of their tile.
kernel void rows_join(constant Rows &s [[buffer(0)]], device const float *d [[buffer(1)]],
                      device const uint *ends [[buffer(2)]], device const uint *first [[buffer(3)]],
                      device const uint *name [[buffer(4)]], device uint *out [[buffer(5)]],
                      uint r [[thread_position_in_grid]]) {
    Row w = row_of(r, s);
    uint n = s.side, to = quads_to(w, n, ends[w.t]), base = first[w.t * (n - 3) * (n - 3) * 2],
         t = first[r * 2 + 1] * 6;
    for (uint x = 2; x < to; x++) {
        uint k = w.base + x;
        bool here = d[k] < 0;
        for (int a = 0; a < 3; a++) {
            uint step = a == 0 ? 1 : a == 1 ? n : n * n;
            if (here == (d[k + step] < 0)) continue;
            uint u = a == 0 ? n : a == 1 ? n * n : 1, v = a == 0 ? n * n : a == 1 ? 1 : n;
            uint q0 = name[k - u - v] - base, q1 = name[k - v] - base, q2 = name[k] - base, q3 = name[k - u] - base;
            out[t] = q0;
            out[t + 1] = here ? q1 : q2;
            out[t + 2] = here ? q2 : q1;
            out[t + 3] = q0;
            out[t + 4] = here ? q2 : q3;
            out[t + 5] = here ? q3 : q2;
            t += 6;
        }
    }
}
