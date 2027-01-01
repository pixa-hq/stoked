// Cloth, rope and soft solids: implicit steps, each a Newton step or two toward the lowest energy, solved by
// conjugate gradients that also see groups of 8, 64, 512... points moving as one, so that stiff cloth does not stretch
// like rubber. Contact: every pair of surface parts that could meet this step gets a plane between them that neither
// side may cross, which keeps layers in order without continuous collision tests (in the spirit of Offset Geometric
// Contact, 2025).
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)

constant uint SLOTS = 32, WIDE = 8, HOLDS = 16;
struct Step {
    uint verts, edges, parts, leaves, moving, objects, substep, level_from, level_to, level_count, levels, soft;
    float dt, slack, friction, hard, keep, air, wind_on, time;
    packed_float3 gravity, wind;
    float gust, gust_size;
    packed_float3 field_at;
    packed_float3 field_size;
    uint tops[8];
    float cling;
    uint grips;
};
struct Matter {
    float mu, lam, alpha, damp, drag, skin;
};
struct Tri {
    uint a, b, c, flags;
}; // flags: bits 0-2 corners it stands for, 3-5 edges, 6 rope, 7 scenery
struct Skin {
    packed_float2 u, v;
    float area;
    uint matter;
}; // u, v: rest shape gradients of corners b and c
// Where bends begin to stay: the length rope springs back from, or how sharply cloth does, 1/m; seconds until it has
// given way; the triangles beside a fold and the corner across, triangle << 2 | corner.
struct Crease {
    float limit, time;
    uint t1, t2;
};
struct Hinge {
    uint a, b, c, d;
    float rest, stiff, damp, crease;
};
struct Tet {
    uint a, b, c, d;
    packed_float3 gb, gc, gd;
    float volume;
    uint matter;
    uint pad;
};
struct Spring {
    uint a, b;
    float length, stiff, damp, wide;
}; // wide: thickness the wind feels, with its drag
struct Arch {
    uint a, b, c;
    float stiff, damp, rest;
}; // rest: how far it stays bent, as a length: whichever way
struct Drive {
    uint point, object;
    packed_float3 at;
};
struct Way {
    float4 p, q;
};
struct Box {
    packed_float3 lo, hi;
};
struct Near {
    packed_float3 n;
    float c;
    uint other;
    float gap;
};

static float3 turn(float4 q, float3 v) {
    float3 t = 2 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}
static float3 unit(float3 v) {
    float l = length(v);
    return l > 1e-20f ? v / l : float3(0, 0, 1);
}

// ---- Closest points. Weights of the two sides are returned.
static float3 on_triangle(float3 p, float3 a, float3 b, float3 c) {
    float3 ab = b - a, ac = c - a, ap = p - a;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0 && d2 <= 0) return float3(1, 0, 0);
    float3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0 && d4 <= d3) return float3(0, 1, 0);
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) {
        float v = d1 / (d1 - d3);
        return float3(1 - v, v, 0);
    }
    float3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0 && d5 <= d6) return float3(0, 0, 1);
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) {
        float w = d2 / (d2 - d6);
        return float3(1 - w, 0, w);
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return float3(0, 1 - w, w);
    }
    float k = 1 / (va + vb + vc);
    return float3(1 - (vb + vc) * k, vb * k, vc * k);
}
static float2 on_edges(float3 p1, float3 q1, float3 p2, float3 q2) {
    float3 d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
    float a = dot(d1, d1), e = dot(d2, d2), f = dot(d2, r), c = dot(d1, r), b = dot(d1, d2), den = a * e - b * b;
    float s = den > 1e-6f * a * e ? clamp((b * f - c * e) / den, 0.0f, 1.0f) : 0.5f;
    float t = (b * s + f) / max(e, 1e-20f);
    if (t < 0) {
        t = 0;
        s = clamp(-c / max(a, 1e-20f), 0.0f, 1.0f);
    } else if (t > 1) {
        t = 1;
        s = clamp((b - c) / max(a, 1e-20f), 0.0f, 1.0f);
    }
    return float2(s, t);
}

// ---- A part that looks for contact: a vertex, an edge or a triangle, counted in that order.
struct Part {
    uint3 v;
    uint n;
};
static Part part(uint i, constant Step &s, device const uint2 *edge, device const Tri *tri) {
    if (i < s.verts) return {uint3(i, i, i), 1};
    i -= s.verts;
    if (i < s.edges) {
        uint2 e = edge[i] & 0x7fffffff;
        return {uint3(e, e.x), 2};
    }
    Tri t = tri[i - s.edges];
    return {uint3(t.a, t.b, t.c), 3};
}
// What it met: a triangle, an edge or a vertex.
static Part met(Part p, uint other, device const Tri *tri) {
    if (p.n == 3) return {uint3(other), 1};
    Tri t = tri[other >> 2];
    uint3 v(t.a, t.b, t.c);
    uint k = other & 3;
    if (p.n == 1) return {v, 3};
    return {uint3(v[k], v[(k + 1) % 3], v[k]), 2};
}
static inline void closest_edges(uint3 pv, uint3 ov, device const float4 *x, thread float3 &wp, thread float3 &wo) {
    bool flip = pv.x + pv.y > ov.x + ov.y || (pv.x + pv.y == ov.x + ov.y && pv.x > ov.x);
    uint3 a = select(pv, ov, bool3(flip)), b = select(ov, pv, bool3(flip));
    float2 k = on_edges(x[min(a.x, a.y)].xyz, x[max(a.x, a.y)].xyz, x[min(b.x, b.y)].xyz, x[max(b.x, b.y)].xyz);
    if (a.x > a.y) k.x = 1 - k.x;
    if (b.x > b.y) k.y = 1 - k.y;
    if (flip) k = k.yx;
    wp = float3(1 - k.x, k.x, 0);
    wo = float3(1 - k.y, k.y, 0);
}
// Weights of the closest points of two such parts.
static void closest(Part p, Part o, device const float4 *x, thread float3 &wp, thread float3 &wo) {
    if (p.n == 1) {
        wp = float3(1, 0, 0);
        wo = on_triangle(x[p.v.x].xyz, x[o.v.x].xyz, x[o.v.y].xyz, x[o.v.z].xyz);
    } else if (p.n == 3) {
        wo = float3(1, 0, 0);
        wp = on_triangle(x[o.v.x].xyz, x[p.v.x].xyz, x[p.v.y].xyz, x[p.v.z].xyz);
    } else {
        closest_edges(p.v, o.v, x, wp, wo);
    }
}
static float3 mix3(float3 w, uint3 v, device const float4 *x) {
    return w.x * x[v.x].xyz + w.y * x[v.y].xyz + w.z * x[v.z].xyz;
}

// ---- Air. Gusts are smooth noise carried along by the wind.
static float3 lattice(int3 c) {
    uint h = uint(c.x) * 0x8da6b343u ^ uint(c.y) * 0xd8163841u ^ uint(c.z) * 0xcb1ab31fu;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return float3(uint3(h & 1023, h >> 10 & 1023, h >> 20 & 1023)) / 511.5f - 1;
}
static float3 noise(float3 p) {
    float3 i = floor(p), f = p - i;
    f = f * f * (3 - 2 * f);
    int3 c = int3(i);
    float3 sum = 0;
    for (int k = 0; k < 8; k++) {
        int3 o(k & 1, k >> 1 & 1, k >> 2);
        float3 w = select(1 - f, f, o == 1);
        sum += w.x * w.y * w.z * lattice(c + o);
    }
    return sum;
}
constexpr sampler linear(coord::normalized, filter::linear, address::clamp_to_zero);
static float3 wind_at(float3 p, constant Step &s, texture3d<float> field) {
    float3 w = s.wind;
    if (s.gust > 0) {
        float3 q = (p - w * s.time) / s.gust_size;
        w += s.gust * length(float3(s.wind)) *
             (noise(q + 7.3f) + 0.5f * noise(q * 2.03f + float3(0, 0, s.time)) + 0.25f * noise(q * 4.1f));
    }
    if (s.wind_on > 0) w += field.sample(linear, (p - float3(s.field_at)) / float3(s.field_size)).xyz;
    return w;
}

// Air that must follow the sheet. Where the sheet makes the air passing over it turn, the air pushes back, and because
// air also moves what lies next to it, that push reaches as far as the sheet does: it is summed over patches of points,
// falling off with distance (the acceleration potential of a thin sheet). This is what makes a flag wave instead of
// crumpling. `heft` is the share of a point's mass that is air moving along with it; without it so light a cloth could
// not be stepped.
kernel void crest(constant Step &s [[buffer(0)]], device const float4 *x [[buffer(1)]],
                  device const float4 *vel [[buffer(2)]], device const uint *first [[buffer(3)]],
                  device const uint *uses [[buffer(4)]], device const Tri *tri [[buffer(5)]],
                  constant Matter *matter [[buffer(6)]], device const Skin *skin [[buffer(7)]],
                  device float4 *facing [[buffer(8)]], device float4 *lean [[buffer(9)]],
                  device const float4 *gain [[buffer(10)]], texture3d<float> field [[texture(0)]],
                  uint i [[thread_position_in_grid]]) {
    float3 n = 0;
    for (uint k = first[i]; k < first[i + 1]; k++) {
        uint u = uses[k], e = u & 0x7ffffff;
        if (u >> 29 || matter[skin[e].matter].mu == 0) continue;
        Tri t = tri[e];
        n += cross(x[t.b].xyz - x[t.a].xyz, x[t.c].xyz - x[t.a].xyz);
    }
    float l = length(n);
    if (l < 1e-12f) {
        facing[i] = 0;
        lean[i] = 0;
        return;
    }
    n /= l;
    float3 slip = wind_at(x[i].xyz, s, field) - vel[i].xyz;
    facing[i] = float4(n, l / 6);
    lean[i] = float4(slip - n * dot(slip, n), -dot(slip, n));
}
// Per point, then per patch: how hard the air there is made to turn, times area; its middle; which way it faces. Until
// `patches` has them, middle and face are times area.
struct Patch {
    float4 middle, facing;
};
kernel void turning(constant Step &s [[buffer(0)]], device const float4 *x [[buffer(1)]],
                    device const float4 *facing [[buffer(2)]], device const float4 *lean [[buffer(3)]],
                    device const uint *first [[buffer(4)]], device const uint *uses [[buffer(5)]],
                    device const Tri *tri [[buffer(6)]], constant Matter *matter [[buffer(7)]],
                    device const Skin *skin [[buffer(8)]], device const float4 *gain [[buffer(9)]],
                    device Patch *turned [[buffer(10)]], uint i [[thread_position_in_grid]]) {
    float w = facing[i].w;
    if (w == 0) {
        turned[i] = Patch{};
        return;
    }
    float3 n = facing[i].xyz, q = lean[i].xyz;
    float turn_ = w * dot(gain[i].xyz, n);
    // How the slope changes along the way the air goes.
    for (uint k = first[i]; k < first[i + 1]; k++) {
        uint u = uses[k], e = u & 0x7ffffff;
        if (u >> 29 || matter[skin[e].matter].mu == 0) continue;
        Tri t = tri[e];
        float3 e1 = x[t.b].xyz - x[t.a].xyz, e2 = x[t.c].xyz - x[t.a].xyz, m = cross(e1, e2);
        float mm = dot(m, m);
        if (mm < 1e-20f) continue;
        float3 along = (cross(e2, m) * (lean[t.b].w - lean[t.a].w) + cross(m, e1) * (lean[t.c].w - lean[t.a].w)) / mm;
        turn_ += sqrt(mm) / 6 * dot(along, q);
    }
    turned[i] = Patch{float4(w * x[i].xyz, turn_), float4(w * n, w)};
}
// Sums are made in passes of eight: a single thread that adds up a whole patch or group keeps the card waiting.
static Patch eight(constant Step &s, device const Patch *from, uint g) {
    Patch t = {};
    for (uint i = g * 8; i < min(g * 8 + 8, s.level_count); i++) {
        Patch p = from[s.level_from + i];
        t.middle += p.middle;
        t.facing += p.facing;
    }
    return t;
}
kernel void patch_up(constant Step &s [[buffer(0)]], device const Patch *from [[buffer(1)]],
                     device Patch *to [[buffer(2)]], uint g [[thread_position_in_grid]]) {
    to[s.level_to + g] = eight(s, from, g);
}
kernel void patches(constant Step &s [[buffer(0)]], device const Patch *from [[buffer(1)]],
                    device Patch *patch_ [[buffer(2)]], uint g [[thread_position_in_grid]]) {
    Patch t = eight(s, from, g);
    float area = t.facing.w;
    patch_[g] = area > 0 ? Patch{float4(t.middle.xyz / area, t.middle.w), float4(t.facing.xyz / area, area)} : Patch{};
}

kernel void carry(constant Step &s [[buffer(0)]], device float4 *x [[buffer(1)]], device float4 *x0 [[buffer(2)]],
                  device float4 *y [[buffer(3)]], device float4 *vel [[buffer(4)]],
                  device const Drive *drive [[buffer(5)]], device const Way *way [[buffer(6)]],
                  device float4 *aim [[buffer(7)]], device float4 *base [[buffer(8)]],
                  uint i [[thread_position_in_grid]]) {
    Drive d = drive[i];
    Way w = way[(s.substep + 1) * s.objects + d.object];
    x0[d.point] = x[d.point];
    float3 to = turn(w.q, d.at) + w.p.xyz;
    vel[d.point] = float4((to - x[d.point].xyz) / s.dt, 0);
    x[d.point].xyz = to;
    y[d.point] = aim[d.point] = base[d.point] = x[d.point];
}
// uses: 3 bits kind, 2 bits corner, 27 bits element. x.w is mass; 0 is held.
kernel void predict(constant Step &s [[buffer(0)]], device const float4 *x [[buffer(1)]],
                    device float4 *x0 [[buffer(2)]], device float4 *y [[buffer(3)]],
                    device const float4 *vel [[buffer(4)]], device const uint *first [[buffer(5)]],
                    device const uint *uses [[buffer(6)]], device const Tri *tri [[buffer(7)]],
                    device const Skin *skin [[buffer(8)]], constant Matter *matter [[buffer(9)]],
                    device float4 *aim [[buffer(10)]], device const Spring *spring [[buffer(11)]],
                    device const float4 *gain [[buffer(12)]], device float4 *base [[buffer(13)]],
                    device const float *heft [[buffer(14)]], device const float4 *facing [[buffer(15)]],
                    device const Patch *patch_ [[buffer(16)]], texture3d<float> field [[texture(0)]],
                    uint i [[thread_position_in_grid]]) {
    float m = x[i].w;
    if (m == 0) return;
    x0[i] = base[i] = x[i];
    float3 f = 0;
    float grip = 0;
    if (s.air > 0)
        for (uint k = first[i]; k < first[i + 1]; k++) {
            uint u = uses[k], e = u & 0x7ffffff;
            if (u >> 29 == 3 && spring[e].wide > 0) {
                Spring q = spring[e];
                float3 d = x[q.b].xyz - x[q.a].xyz, t = unit(d),
                       r = wind_at((x[q.a].xyz + x[q.b].xyz) / 2, s, field) - (vel[q.a].xyz + vel[q.b].xyz) / 2;
                r -= t * dot(r, t);
                float w = length(d) * 0.25f * s.air * q.wide * length(r);
                grip += w;
                f += w * r;
            }
            if (u >> 29) continue;
            Tri t = tri[e];
            constant Matter &q = matter[skin[e].matter];
            float3 a = x[t.a].xyz, b = x[t.b].xyz, c = x[t.c].xyz, n = cross(b - a, c - a);
            float l = length(n);
            if (l < 1e-12f) continue;
            n /= l;
            float3 r = wind_at((a + b + c) / 3, s, field) - (vel[t.a].xyz + vel[t.b].xyz + vel[t.c].xyz) / 3;
            float rn = dot(r, n);
            grip += (l / 6) * 0.5f * s.air * length(r) * max(q.drag, q.skin);
            f += (l / 6) * 0.5f * s.air * length(r) * (q.drag * rn * n + q.skin * (r - rn * n));
        }
    float air = heft[i];
    float3 pull;
    if (s.cling > 0 && air > 0) {
        float push = 0;
        float3 n = facing[i].xyz;
        for (uint k = 0; k < s.level_count; k++) {
            Patch p = patch_[k];
            if (p.facing.w > 0)
                push += p.middle.w * dot(n, p.facing.xyz) /
                        sqrt(distance_squared(p.middle.xyz, x[i].xyz) + 0.08f * p.facing.w);
        }
        f -= s.cling * s.air / M_PI_F * push * facing[i].w * n;
        pull = ((m - air) * float3(s.gravity) + f + air * gain[i].xyz) / (m + s.dt * grip);
        // Air can bring a point up to its own speed, never past it.
    } else
        pull = float3(s.gravity) + f / (m + s.dt * grip);
    float3 coast = x[i].xyz + s.dt * vel[i].xyz;
    y[i] = float4(coast + s.dt * s.dt * pull, m);
    // The search for the lowest energy starts from as much of the pull as had any effect last step: what hangs still
    // starts out right.
    float share = clamp(dot(gain[i].xyz, pull) / max(dot(pull, pull), 1e-12f), 0.0f, 1.0f);
    aim[i] = float4(coast + s.dt * s.dt * share * pull, m);
}

// ---- Boxes around everything a triangle may sweep through this step; eight to a parent.
kernel void wrap(constant Step &s [[buffer(0)]], device const float4 *x0 [[buffer(1)]],
                 device const float4 *y [[buffer(2)]], device const float2 *radius [[buffer(3)]],
                 device const Tri *tri [[buffer(4)]], device const uint *leaf [[buffer(5)]],
                 device Box *box [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    if (i >= s.leaves) return;
    Tri t = tri[leaf[i]];
    float3 a = x0[t.a].xyz, b = x0[t.b].xyz, c = x0[t.c].xyz, d = y[t.a].xyz, e = y[t.b].xyz, f = y[t.c].xyz;
    float r = max3(radius[t.a].x, radius[t.b].x, radius[t.c].x) +
              1.5f * min(max3(radius[t.a].y, radius[t.b].y, radius[t.c].y), s.slack);
    box[i] = {packed_float3(min(min3(a, b, c), min3(d, e, f)) - r),
              packed_float3(max(max3(a, b, c), max3(d, e, f)) + r)};
}
// Coalesced level-1 (8->1) and level-2 (64->1) BVH box climb in one 64-thread threadgroup.
kernel void climb_first(constant Step &s [[buffer(0)]], device Box *box [[buffer(1)]],
                        uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                        threadgroup Box *tmp [[threadgroup(0)]]) {
    uint idx = g * 64 + t;
    tmp[t] = idx < s.leaves ? box[idx] : Box{packed_float3(1e30f), packed_float3(-1e30f)};
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 8 && s.levels >= 2) {
        uint g8 = g * 8 + t;
        uint l1_cnt = (s.leaves + 7) / 8;
        if (g8 < l1_cnt) {
            float3 lo = 1e30f, hi = -1e30f;
            for (uint k = 0; k < 8; k++) {
                Box b = tmp[t * 8 + k];
                lo = min(lo, float3(b.lo));
                hi = max(hi, float3(b.hi));
            }
            Box m = {packed_float3(lo), packed_float3(hi)};
            box[s.tops[1] + g8] = m;
            tmp[64 + t] = m;
        } else {
            tmp[64 + t] = {packed_float3(1e30f), packed_float3(-1e30f)};
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0 && s.levels >= 3 && g < (s.leaves + 63) / 64) {
        float3 lo = 1e30f, hi = -1e30f;
        for (uint k = 0; k < 8; k++) {
            Box b = tmp[64 + k];
            lo = min(lo, float3(b.lo));
            hi = max(hi, float3(b.hi));
        }
        box[s.tops[2] + g] = {packed_float3(lo), packed_float3(hi)};
    }
}
// Remaining BVH box levels (l = 3..levels-1) in one 256-thread launch (skips if gated & converged).
kernel void climb_top(constant Step &s [[buffer(0)]], device Box *box [[buffer(1)]],
                      device const uint *args [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
    if (s.level_from && args[0] == 0) return;
    for (uint l = 3; l < s.levels; l++) {
        uint prev_off = s.tops[l - 1], cur_off = s.tops[l];
        uint prev_cnt = cur_off - prev_off;
        uint cur_cnt = (prev_cnt + 7) / 8;
        for (uint i = tid; i < cur_cnt; i += 256) {
            float3 lo = 1e30f, hi = -1e30f;
            uint end = min((i + 1) * WIDE, prev_cnt);
            for (uint k = i * WIDE; k < end; k++) {
                Box b = box[prev_off + k];
                lo = min(lo, float3(b.lo));
                hi = max(hi, float3(b.hi));
            }
            box[cur_off + i] = {packed_float3(lo), packed_float3(hi)};
        }
        if (l + 1 < s.levels) threadgroup_barrier(mem_flags::mem_device);
    }
}

// Inside a face or between two edges the direction follows from those exactly; 0 elsewhere. The gap itself is the small
// difference of two places that are only known to a ten-millionth of the size of the triangle: on a ground 200 m wide
// it leaned by a hundredth, always against the way things slid.
static float3 sure(Part p, Part o, device const float4 *x, float3 wp, float3 wo) {
    float3 e = 0;
    if (p.n == 1 && all(wo > 0))
        e = cross(x[o.v.y].xyz - x[o.v.x].xyz, x[o.v.z].xyz - x[o.v.x].xyz);
    else if (p.n == 3 && all(wp > 0))
        e = cross(x[p.v.y].xyz - x[p.v.x].xyz, x[p.v.z].xyz - x[p.v.x].xyz);
    else if (p.n == 2 && all(wp.xy > 0) && all(wo.xy > 0)) {
        float3 a = unit(x[p.v.y].xyz - x[p.v.x].xyz), b = unit(x[o.v.y].xyz - x[o.v.x].xyz);
        e = cross(a, b);
        if (dot(e, e) < 1e-3f) e = 0;
    }
    return dot(e, e) > 0 ? unit(e) : e;
}
template <uint PN>
static void find_impl(uint i, const Part p, constant Step &s, device const float4 *base, device const float4 *y,
                      device const float2 *radius, device const Tri *tri, device const uint *leaf,
                      device const Box *box, device Near *near, device uint *count, device const float4 *home,
                      device atomic_uint *lost, device float *room, device atomic_uint *again) {
    count[i] = 0;
    room[i] = 1e30f;
    if (radius[p.v.x].x < 0) return; // inside a solid nothing touches
    if (PN == 1) {
        if (base[p.v.x].w == 0) return;
    } else if (PN == 2) {
        if (base[p.v.x].w == 0 && base[p.v.y].w == 0) return;
    } else {
        if (base[p.v.x].w == 0 && base[p.v.y].w == 0 && base[p.v.z].w == 0) return;
    }
    float3 lo = 1e30f, hi = -1e30f;
    float r = 0, loose = 0;
    for (uint k = 0; k < PN; k++) {
        uint pv = p.v[k];
        float3 a = base[pv].xyz, b = y[pv].xyz;
        lo = min(lo, min(a, b));
        hi = max(hi, max(a, b));
        float2 rad = radius[pv];
        r = max(r, rad.x);
        loose = max(loose, rad.y);
    }
    lo -= r + 1.5f * loose;
    hi += r + 1.5f * loose;
    bool strict = atomic_load_explicit(again + 2, memory_order_relaxed) > 0, last = strict || s.level_from;
    uint stack[48], top = 0, n = 0, worst = 0;
    float far[SLOTS], gaps[SLOTS], free = 1e30f;
    packed_float3 sspot[16];
    uchar sslot[16];
    uint s_count = 0;
    {
        uint root_lv = s.levels - 1;
        Box rb = box[s.tops[root_lv]];
        if (!any(lo > float3(rb.hi)) && !any(hi < float3(rb.lo))) stack[top++] = root_lv << 28;
    }
    const uint ON = 4 - PN;
    while (top) {
        uint at = stack[--top], level = at >> 28, q = at & 0xfffffff;
        uint q_start, q_end;
        if (level > 1) {
            uint size = s.tops[level] - s.tops[level - 1];
            uint child_base = s.tops[level - 1];
            for (uint k = min((q + 1) * WIDE, size); k-- > q * WIDE;) {
                Box b = box[child_base + k];
                if (any(lo > float3(b.hi)) || any(hi < float3(b.lo))) continue;
                if (top < 48)
                    stack[top++] = (level - 1) << 28 | k;
                else
                    atomic_fetch_add_explicit(lost, 1, memory_order_relaxed);
            }
            continue;
        } else if (level == 1) {
            q_start = q * WIDE;
            q_end = min((q + 1) * WIDE, s.leaves);
        } else {
            q_start = q;
            q_end = q + 1;
        }
        for (uint ql = q_start; ql < q_end; ql++) {
            if (level == 1) {
                Box b = box[ql];
                if (any(lo > float3(b.hi)) || any(hi < float3(b.lo))) continue;
            }
            uint id = leaf[ql];
            Tri t = tri[id];
            uint choices = PN == 1 ? ((t.flags & 64) ? 0u : 1u) : PN == 2 ? ((t.flags >> 3) & 7u) : (t.flags & 7u);
            if (!choices) continue;
            const uint3 tv = uint3(t.a, t.b, t.c);
            for (uint ch = choices; ch; ch &= ch - 1) {
                uint k = ctz(ch);
                uint other;
                uint3 ov;
                if (PN == 3) {
                    other = tv[k];
                    if (p.v.x == other || p.v.y == other || p.v.z == other) continue;
                    ov = uint3(other);
                } else if (PN == 1) {
                    other = id << 2;
                    if (p.v.x == tv.x || p.v.x == tv.y || p.v.x == tv.z) continue;
                    ov = tv;
                } else {
                    other = id << 2 | k;
                    uint u0 = tv[k], u1 = tv[(k + 1) % 3];
                    if (p.v.x == u0 || p.v.x == u1 || p.v.y == u0 || p.v.y == u1) continue;
                    ov = uint3(u0, u1, u0);
                }
                const Part o = {ov, ON};
                float o_r = 0, play = 0;
                if (PN == 3) {
                    float3 oa = base[o.v.x].xyz, ob = y[o.v.x].xyz;
                    float2 orad = radius[o.v.x];
                    o_r = orad.x;
                    play = orad.y;
                    float pad = o_r + 1.5f * play;
                    if (any(lo > max(oa, ob) + pad) || any(hi < min(oa, ob) - pad)) continue;
                } else if (PN == 2) {
                    float3 oa0 = base[o.v.x].xyz, ob0 = y[o.v.x].xyz;
                    float3 oa1 = base[o.v.y].xyz, ob1 = y[o.v.y].xyz;
                    float3 o_lo = min(min(oa0, ob0), min(oa1, ob1));
                    float3 o_hi = max(max(oa0, ob0), max(oa1, ob1));
                    float2 r0 = radius[o.v.x], r1 = radius[o.v.y];
                    o_r = max(r0.x, r1.x);
                    play = max(r0.y, r1.y);
                    float pad = o_r + 1.5f * play;
                    if (any(lo > o_hi + pad) || any(hi < o_lo - pad)) continue;
                } else {
                    float2 r0 = radius[o.v.x], r1 = radius[o.v.y], r2 = radius[o.v.z];
                    o_r = max3(r0.x, r1.x, r2.x);
                    play = max3(r0.y, r1.y, r2.y);
                }
                float thick = r + o_r;
                float3 wp, wo;
                if (PN == 1) {
                    wp = float3(1, 0, 0);
                    wo = on_triangle(base[p.v.x].xyz, base[o.v.x].xyz, base[o.v.y].xyz, base[o.v.z].xyz);
                } else if (PN == 3) {
                    wp = on_triangle(base[o.v.x].xyz, base[p.v.x].xyz, base[p.v.y].xyz, base[p.v.z].xyz);
                    wo = float3(1, 0, 0);
                } else {
                    closest_edges(p.v, o.v, base, wp, wo);
                }
                float3 p_at = PN == 1 ? base[p.v.x].xyz : mix3(wp, p.v, base);
                float3 mid = ON == 1 ? base[o.v.x].xyz : mix3(wo, o.v, base);
                float3 gap = p_at - mid;
                float d = length(gap);
                float3 nn = d > 1e-9f ? gap / d : float3(0, 0, 1);
                {
                    float3 e = 0;
                    if (PN == 1 && all(wo > 0))
                        e = cross(base[o.v.y].xyz - base[o.v.x].xyz, base[o.v.z].xyz - base[o.v.x].xyz);
                    else if (PN == 3 && all(wp > 0))
                        e = cross(base[p.v.y].xyz - base[p.v.x].xyz, base[p.v.z].xyz - base[p.v.x].xyz);
                    else if (PN == 2 && all(wp.xy > 0) && all(wo.xy > 0)) {
                        float3 ea = unit(base[p.v.y].xyz - base[p.v.x].xyz);
                        float3 eb = unit(base[o.v.y].xyz - base[o.v.x].xyz);
                        e = cross(ea, eb);
                        if (dot(e, e) < 1e-3f) e = 0;
                    }
                    if (dot(e, e) > 0) {
                        e = unit(e);
                        nn = dot(e, gap) < 0 ? -e : e;
                    }
                }
                float low = 1e30f, high = -1e30f;
                for (uint a = 0; a < PN; a++) {
                    float3 from = base[p.v[a]].xyz, to = y[p.v[a]].xyz;
                    low = min(low, last ? min(dot(from - mid, nn), dot(to - mid, nn)) : d + dot(to - from, nn));
                }
                for (uint b = 0; b < ON; b++) {
                    float3 from = base[o.v[b]].xyz, to = y[o.v[b]].xyz;
                    high = max(high, last ? max(dot(from - mid, nn), dot(to - mid, nn)) : dot(to - from, nn));
                }
                if (min(low - high, d) > thick + 1.5f * (loose + play)) continue;
                bool scenery = o.v.x >= s.verts;
                float score = min(low - high, d) - (scenery ? 1e3f : 0);
                uint slot = n, same = SLOTS;
                if (scenery) {
                    for (uint sj = 0; sj < s_count; sj++) {
                        uint j = sslot[sj];
                        if (j < SLOTS && dot(float3(near[i * SLOTS + j].n), nn) > 0.99999f &&
                            distance_squared(float3(sspot[sj]), mid) < 1e-6f * thick * thick) {
                            same = j;
                            break;
                        }
                    }
                }
                if (same < SLOTS) {
                    float ahead = 1e30f, c = dot(ON == 1 ? y[o.v.x].xyz : mix3(wo, o.v, y), nn);
                    for (uint a = 0; a < PN; a++) ahead = min(ahead, dot(base[p.v[a]].xyz, nn));
                    ahead -= c;
                    c += ahead > 0 ? min(0.05f * thick, ahead) : 0.05f * thick;
                    device Near &nq = near[i * SLOTS + same];
                    nq.c = max(nq.c, c);
                    continue;
                }
                if (n < SLOTS)
                    n++;
                else {
                    atomic_fetch_add_explicit(lost, 1, memory_order_relaxed);
                    atomic_store_explicit(again + 3, 1, memory_order_relaxed);
                    if (score >= far[worst]) {
                        free = min(free, 0.45f * d);
                        continue;
                    }
                    free = min(free, gaps[worst]);
                    slot = worst;
                    for (uint sj = 0; sj < s_count; sj++)
                        if (sslot[sj] == worst) sslot[sj] = SLOTS;
                }
                far[slot] = score;
                gaps[slot] = 0.45f * d;
                if (scenery && s_count < 16) {
                    sspot[s_count] = packed_float3(mid);
                    sslot[s_count] = uchar(slot);
                    s_count++;
                }
                float c, pd = 1e30f, od = -1e30f, margin = min(0.025f * thick, 0.5f * d);
                bool still = true;
                for (uint a = 0; a < PN; a++) pd = min(pd, dot(y[p.v[a]].xyz - base[p.v[a]].xyz, nn));
                for (uint b = 0; b < ON; b++) {
                    od = max(od, dot(y[o.v[b]].xyz - base[o.v[b]].xyz, nn));
                    still &= base[o.v[b]].w == 0;
                }
                if (still) {
                    c = dot(ON == 1 ? y[o.v.x].xyz : mix3(wo, o.v, y), nn);
                    float ahead = 1e30f;
                    for (uint a = 0; a < PN; a++) ahead = min(ahead, dot(base[p.v[a]].xyz, nn));
                    ahead -= c;
                    c += ahead > 0 ? min(0.05f * thick, ahead) : 0.05f * thick;
                } else {
                    float spare = 0.5f * d - margin, shift = 0.5f * (pd + od);
                    if (od - pd > 1.9f * spare || last)
                        shift = strict ? 0 : clamp(shift, -0.95f * spare, 0.95f * spare);
                    c = dot(0.5f * (p_at + mid), nn) + shift + margin;
                }
                float rest = thick;
                if (!scenery) {
                    float3 h_plo = home[p.v.x].xyz, h_phi = h_plo;
                    for (uint a = 1; a < PN; a++) {
                        float3 hpv = home[p.v[a]].xyz;
                        h_plo = min(h_plo, hpv);
                        h_phi = max(h_phi, hpv);
                    }
                    float3 h_olo = home[o.v.x].xyz, h_ohi = h_olo;
                    for (uint b = 1; b < ON; b++) {
                        float3 hov = home[o.v[b]].xyz;
                        h_olo = min(h_olo, hov);
                        h_ohi = max(h_ohi, hov);
                    }
                    float h_lim = thick * (1.0f / 0.9f);
                    if (!any(h_plo > h_ohi + h_lim) && !any(h_phi < h_olo - h_lim)) {
                        float3 hp, ho;
                        if (PN == 1) {
                            hp = float3(1, 0, 0);
                            ho = on_triangle(home[p.v.x].xyz, home[o.v.x].xyz, home[o.v.y].xyz, home[o.v.z].xyz);
                        } else if (PN == 3) {
                            hp = on_triangle(home[o.v.x].xyz, home[p.v.x].xyz, home[p.v.y].xyz, home[p.v.z].xyz);
                            ho = float3(1, 0, 0);
                        } else {
                            closest_edges(p.v, o.v, home, hp, ho);
                        }
                        float3 hpa = PN == 1 ? home[p.v.x].xyz : mix3(hp, p.v, home);
                        float3 hoa = ON == 1 ? home[o.v.x].xyz : mix3(ho, o.v, home);
                        rest = clamp(0.9f * distance(hpa, hoa), 0.25f * thick, thick);
                    }
                }
                near[i * SLOTS + slot] = {packed_float3(nn), c, other, rest};
                if (n == SLOTS) {
                    worst = 0;
                    for (uint j = 1; j < SLOTS; j++)
                        if (far[j] > far[worst]) worst = j;
                }
            }
        }
    }
    count[i] = n;
    room[i] = free;
}
kernel void find_vert(constant Step &s [[buffer(0)]], device const float4 *base [[buffer(1)]],
                      device const float4 *y [[buffer(2)]], device const float2 *radius [[buffer(3)]],
                      device const Tri *tri [[buffer(4)]], device const uint *leaf [[buffer(5)]],
                      device const Box *box [[buffer(6)]], device Near *near [[buffer(7)]],
                      device uint *count [[buffer(8)]], device const float4 *home [[buffer(9)]],
                      device atomic_uint *lost [[buffer(10)]], device float *room [[buffer(11)]],
                      device atomic_uint *again [[buffer(12)]], uint idx [[thread_position_in_grid]]) {
    if (idx >= s.verts) return;
    const Part p = {uint3(idx), 1};
    find_impl<1>(idx, p, s, base, y, radius, tri, leaf, box, near, count, home, lost, room, again);
}
kernel void find_edge(constant Step &s [[buffer(0)]], device const float4 *base [[buffer(1)]],
                      device const float4 *y [[buffer(2)]], device const float2 *radius [[buffer(3)]],
                      device const Tri *tri [[buffer(4)]], device const uint *leaf [[buffer(5)]],
                      device const Box *box [[buffer(6)]], device const uint2 *edge [[buffer(7)]],
                      device Near *near [[buffer(8)]], device uint *count [[buffer(9)]],
                      device const float4 *home [[buffer(10)]], device atomic_uint *lost [[buffer(11)]],
                      device float *room [[buffer(12)]], device atomic_uint *again [[buffer(13)]],
                      device const uint *edge_order [[buffer(14)]], uint idx [[thread_position_in_grid]]) {
    if (idx >= s.edges) return;
    uint e_id = edge_order[idx];
    uint2 e = edge[e_id];
    const Part p = {uint3(e.x, e.y & 0x7fffffff, e.x), 2};
    find_impl<2>(s.verts + e_id, p, s, base, y, radius, tri, leaf, box, near, count, home, lost, room, again);
}
kernel void find_tri(constant Step &s [[buffer(0)]], device const float4 *base [[buffer(1)]],
                     device const float4 *y [[buffer(2)]], device const float2 *radius [[buffer(3)]],
                     device const Tri *tri [[buffer(4)]], device const uint *leaf [[buffer(5)]],
                     device const Box *box [[buffer(6)]], device Near *near [[buffer(7)]],
                     device uint *count [[buffer(8)]], device const float4 *home [[buffer(9)]],
                     device atomic_uint *lost [[buffer(10)]], device float *room [[buffer(11)]],
                     device atomic_uint *again [[buffer(12)]], uint idx [[thread_position_in_grid]]) {
    if (idx >= s.soft) return;
    uint t_id = leaf[idx];
    uint i = s.verts + s.edges + t_id;
    Tri pt = tri[t_id];
    if (pt.flags & 64) {
        count[i] = 0;
        room[i] = 1e30f;
        return;
    }
    const Part p = {uint3(pt.a, pt.b, pt.c), 3};
    find_impl<3>(i, p, s, base, y, radius, tri, leaf, box, near, count, home, lost, room, again);
}

// Before contacts are looked for, space itself is moved: with things that move, fully close by and less further off;
// and elsewhere with the average motion of the soft points around, kept on a coarse grid. A map that smooth leaves
// every layer on its side, however fast it all goes, so the search only has to deal with how neighbors move against
// each other. Nodes of the grid are found by hashing. Two that share a place share their motion too, which is still one
// smooth map.
static uint node(int3 c, uint size) {
    uint h = uint(c.x) * 0x8da6b343u ^ uint(c.y) * 0xd8163841u ^ uint(c.z) * 0xcb1ab31fu;
    h ^= h >> 15;
    h *= 0x2c1b3c6du;
    h ^= h >> 13;
    return h & (size - 1);
}
constant float FINE = 16384; // whole numbers, so that the order of adding does not matter
kernel void wipe(constant Step &s [[buffer(0)]], device int4 *grid [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    grid[i] = 0;
}
kernel void drift(constant Step &s [[buffer(0)]], device const float4 *x0 [[buffer(1)]],
                  device const float4 *aim [[buffer(2)]], device atomic_int *grid [[buffer(3)]],
                  uint i [[thread_position_in_grid]]) {
    float wide = 16 * s.slack;
    float3 q = x0[i].xyz / wide, c = floor(q), f = q - c, go = clamp((aim[i].xyz - x0[i].xyz) / wide, -8.0f, 8.0f);
    for (int k = 0; k < 8; k++) {
        int3 o(k & 1, k >> 1 & 1, k >> 2);
        float3 w = select(1 - f, f, o == 1);
        float m = w.x * w.y * w.z * FINE;
        uint n = node(int3(c) + o, s.level_count) * 4;
        int3 v = int3(round(m * go));
        atomic_fetch_add_explicit(grid + n, v.x, memory_order_relaxed);
        atomic_fetch_add_explicit(grid + n + 1, v.y, memory_order_relaxed);
        atomic_fetch_add_explicit(grid + n + 2, v.z, memory_order_relaxed);
        atomic_fetch_add_explicit(grid + n + 3, int(round(m)), memory_order_relaxed);
    }
}
// The motion there, and how unevenly it changes from place to place.
static float3 drift_at(float3 p, constant Step &s, device const int4 *grid, thread float &steep) {
    float wide = 16 * s.slack;
    float3 q = p / wide, c = floor(q), f = q - c, v[8], sum = 0;
    for (int k = 0; k < 8; k++) {
        int3 o(k & 1, k >> 1 & 1, k >> 2);
        float3 w = select(1 - f, f, o == 1);
        int4 n = grid[node(int3(c) + o, s.level_count)];
        v[k] = n.w > 0 ? float3(n.xyz) / n.w : 0;
        sum += w.x * w.y * w.z * v[k];
    }
    float most = 0;
    for (int k = 0; k < 8; k++)
        for (int j = 1; j < 8; j <<= 1)
            if (!(k & j)) most = max(most, distance(v[k], v[k | j]));
    steep = 1.8f * most;
    return sum * wide;
}
kernel void steepest(constant Step &s [[buffer(0)]], device const float4 *x0 [[buffer(1)]],
                     device const int4 *grid [[buffer(2)]], device atomic_uint *steep [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    if (x0[i].w == 0) return;
    float k;
    drift_at(x0[i].xyz, s, grid, k);
    atomic_fetch_max_explicit(steep, uint(k * 1024), memory_order_relaxed);
}
kernel void sweep(constant Step &s [[buffer(0)]], device const float4 *x0 [[buffer(1)]],
                  device float4 *base [[buffer(2)]], device const Tri *tri [[buffer(3)]],
                  device const uint *leaf [[buffer(4)]], device const Box *box [[buffer(5)]],
                  device const Way *way [[buffer(6)]], device const uchar *solid [[buffer(7)]],
                  device const int4 *grid [[buffer(8)]], device const uint *steep [[buffer(9)]],
                  uint i [[thread_position_in_grid]]) {
    if (i >= s.verts || x0[i].w == 0) return;
    float3 p = x0[i].xyz, sum = 0;
    float uneven, all = 0, near = s.slack * 8, wide = s.slack * 16;
    float3 along =
        drift_at(p, s, grid, uneven) * min(1.0f, 0.4f * 1024 / max(float(steep[0]), 1.0f)) * (s.level_to ? 1 : 0);
    float far = length(along), reach = near + max(wide, far / 0.4f), closest_ = reach;
    uint stack[48], top = 0;
    {
        uint root_lv = s.levels - 1;
        uint root_idx = s.tops[root_lv];
        if (solid[root_idx]) {
            Box b = box[root_idx];
            if (!any(p + reach < float3(b.lo)) && !any(p - reach > float3(b.hi))) stack[top++] = root_lv << 28;
        }
    }
    while (top) {
        uint at = stack[--top], level = at >> 28, q = at & 0xfffffff;
        uint q_start, q_end;
        if (level > 1) {
            uint size = s.tops[level] - s.tops[level - 1];
            uint child_base = s.tops[level - 1];
            for (uint k = min((q + 1) * WIDE, size); k-- > q * WIDE;) {
                if (!solid[child_base + k]) continue;
                Box b = box[child_base + k];
                if (any(p + reach < float3(b.lo)) || any(p - reach > float3(b.hi))) continue;
                if (top < 48) stack[top++] = (level - 1) << 28 | k;
            }
            continue;
        } else if (level == 1) {
            q_start = q * WIDE;
            q_end = min((q + 1) * WIDE, s.leaves);
        } else {
            q_start = q;
            q_end = q + 1;
        }
        for (uint ql = q_start; ql < q_end; ql++) {
            if (level == 1) {
                if (!solid[ql]) continue;
                Box b = box[ql];
                if (any(p + reach < float3(b.lo)) || any(p - reach > float3(b.hi))) continue;
            }
            Tri t = tri[leaf[ql]];
            float3 w = on_triangle(p, x0[t.a].xyz, x0[t.b].xyz, x0[t.c].xyz),
                   at_ = w.x * x0[t.a].xyz + w.y * x0[t.b].xyz + w.z * x0[t.c].xyz;
            float d = distance(p, at_);
            closest_ = min(closest_, d);
            if (d >= near + wide) continue;
            // How the thing's motion moves this point. The nearest thing counts by far the most.
            uint o = t.flags >> 8;
            Way was = way[s.substep * s.objects + o], is = way[(s.substep + 1) * s.objects + o];
            float3 move = turn(is.q, turn(float4(-was.q.xyz, was.q.w), p - was.p.xyz)) + is.p.xyz - p;
            float share = 1 - smoothstep(near, near + wide, d), k = d / s.slack + 0.01f;
            k = 1 / (k * k * k);
            k *= k;
            sum += k * share * move;
            all += k;
        }
    }
    // Close to things the cloth's own drift dies away: it must not be carried into them.
    if (far > 0) along *= min(1.0f, 0.4f * max(0.0f, closest_ - near) / far);
    base[i].xyz = p + along + (all > 0 ? sum / all : 0);
}

// Everything a point takes part in: itself, its edges, its triangles; and which corner of each it is.
#define EACH_PART(i)                                                                                                   \
    for (uint part_k = part_first[i], of = 0, me = 0, corner_of = 0;                                                   \
         part_k <= part_first[i + 1] &&                                                                                \
         (of = part_k == part_first[i + 1] ? i : parts[part_k], me = of & 0x3fffffff, corner_of = of >> 30, true);     \
         part_k++)

// The furthest from `from` toward `to` that crosses no plane; then on along the plane that stopped it.
static float3 keep_apart(uint i, float3 from, float3 to, constant Step &s, device const uint *part_first,
                         device const uint *parts, device const uint *count, device const Near *near) {
    for (int go = 0; go < 2; go++) {
        float t = 1;
        float3 wall = 0;
        EACH_PART (i) {
            for (uint k = 0; k < count[me]; k++) {
                Near q = near[me * SLOTS + k];
                float3 n = q.n;
                float a = dot(from, n) - q.c, b = dot(to, n) - q.c;
                if (b >= 0 || b >= a) continue;
                float u = a <= 0 ? 0 : 0.99f * a / (a - b);
                if (u < t) {
                    t = u;
                    wall = n;
                }
            }
        }
        float3 rest = to - from;
        from += t * rest;
        if (t == 1) return from;
        rest *= 1 - t;
        to = from + rest - wall * dot(rest, wall);
    }
    return from;
}
// Go toward the aim as far as the planes allow. Whoever stops short of it was looked for in the wrong place: the search
// runs again.
kernel void start(constant Step &s [[buffer(0)]], device float4 *x [[buffer(1)]],
                  device const float4 *base [[buffer(2)]], device float4 *aim [[buffer(3)]],
                  device const uint *part_first [[buffer(4)]], device const uint *parts [[buffer(5)]],
                  device const uint *count [[buffer(6)]], device const Near *near [[buffer(7)]],
                  device float4 *from [[buffer(8)]], device atomic_uint *again [[buffer(9)]],
                  device const float *room [[buffer(10)]], device const float2 *radius [[buffer(11)]],
                  device atomic_uint *tally [[buffer(12)]], uint i [[thread_position_in_grid]]) {
    if (i >= s.verts) return;
    bool last = s.level_from || atomic_load_explicit(again + 2, memory_order_relaxed);
    float m = base[i].w;
    if (m == 0) {
        from[i] = aim[i] = x[i];
        return;
    }
    float3 a = base[i].xyz, b = aim[i].xyz, to = b;
    float most = 1e30f;
    bool clear = true;
    EACH_PART (i) {
        most = min(most, room[me]);
    }
    // While there are searches left, it slides along what is in its way.
    if (!last)
        for (int go = 0; go < 12; go++) {
            clear = true;
            EACH_PART (i) {
                for (uint k = 0; k < count[me]; k++) {
                    Near q = near[me * SLOTS + k];
                    float h = dot(to, float3(q.n)) - q.c;
                    if (h < 0) {
                        to -= (go < 6 ? 1.02f : 1.5f) * h * float3(q.n);
                        clear = false;
                    }
                }
            }
            if (clear) break;
        }
    // Straight from where it is, up to the first plane, is always safe.
    float t = 1;
    if (!clear || last)
        EACH_PART (i) {
            for (uint k = 0; k < count[me]; k++) {
                Near q = near[me * SLOTS + k];
                float3 n = q.n;
                float g = dot(a, n) - q.c, h = dot(to, n) - q.c;
                if (h < 0 && h < g) t = min(t, 0.99f * max(g, 0.0f) / (g - h));
            }
        }
    to = a + t * (to - a);
    float far = distance(to, a);
    if (far > most) to = a + (to - a) * (most / far);
    if (distance(to, b) > 0.5f * radius[i].y) {
        if (last)
            atomic_fetch_add_explicit(tally + 2, 1, memory_order_relaxed);
        else
            atomic_store_explicit(again, 1, memory_order_relaxed);
    }
    x[i] = from[i] = float4(to, m);
    aim[i] = float4(to, m);
}
kernel void apart(constant Step &s [[buffer(0)]], device float4 *x [[buffer(1)]],
                  device const float4 *base [[buffer(2)]], device const float4 *aim [[buffer(3)]],
                  device const uint *part_first [[buffer(4)]], device const uint *parts [[buffer(5)]],
                  device const uint *count [[buffer(6)]], device const Near *near [[buffer(7)]],
                  device float4 *from [[buffer(8)]], device atomic_uint *held [[buffer(9)]],
                  device const float *room [[buffer(10)]], device const float2 *radius [[buffer(11)]],
                  device float4 *want [[buffer(12)]], device atomic_uint *again [[buffer(13)]],
                  uint i [[thread_position_in_grid]]) {
    want[i] = x[i];
    if (x[i].w == 0) return;
    // Contacts were looked for this close to the aim only.
    float3 to = x[i].xyz, off = to - aim[i].xyz;
    float far = length(off), loose = radius[i].y;
    if (far > loose) {
        to = aim[i].xyz + off * (loose / far);
        // If the solver gets another go, the search is made anew around where it wants to be.
        if (s.level_from)
            atomic_store_explicit(again, 1, memory_order_relaxed);
        else
            atomic_fetch_add_explicit(held, 1, memory_order_relaxed);
        want[i].xyz = aim[i].xyz + off * min(1.0f, 8 * s.slack / far);
    }
    float most = 1e30f;
    EACH_PART (i) {
        most = min(most, room[me]);
    }
    far = distance(to, base[i].xyz);
    if (far > most) to = base[i].xyz + (to - base[i].xyz) * (most / far);
    x[i].xyz = keep_apart(i, from[i].xyz, to, s, part_first, parts, count, near);
    from[i] = x[i];
}

// Between coarse triangles the drift is not quite smooth. Should it have made anything cross, it is left out for this
// step.
kernel void judge(constant Step &s [[buffer(0)]], device uint *crossed [[buffer(1)]], device uint *again [[buffer(2)]],
                  uint i [[thread_position_in_grid]]) {
    again[0] = crossed[0] > 0;
    crossed[1] += again[0];
    crossed[0] = 0;
}
kernel void aim_there(constant Step &s [[buffer(0)]], device const float4 *want [[buffer(1)]],
                      device float4 *aim [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < s.verts) aim[i] = want[i];
}

// How many searches the next round needs: all, or none.
// args slots: 0=parts(gate), 1=verts(find_vert/start/aim_there/sweep), 2=wrap, 3=climb_first, 4=find_edge, 5=find_tri, 6=single(climb_top/decide).
kernel void decide(constant Step &s [[buffer(0)]], device uint *again [[buffer(1)]], device uint *args [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    // A list that ran over makes one careful search follow, in which everyone keeps to their half of each gap; and that
    // is the last.
    uint over = again[3] && !again[2], go = again[2] ? 0 : again[0] | over;
    again[0] = 0;
    again[1] += go;
    again[2] = again[2] | over;
    again[3] = 0;
    uint counts[7] = {(s.parts + 63) / 64,  (s.verts + 63) / 64, (s.leaves + 63) / 64, (s.leaves + 63) / 64,
                      (s.edges + 63) / 64, (s.soft + 63) / 64,  1u};
    for (uint k = 0; k < 7; k++) {
        args[3 * k] = go * counts[k];
        args[3 * k + 1] = args[3 * k + 2] = 1;
    }
}

// ---- Lowest energy: Newton's method, each step solved by conjugate gradients. First, what everything pushes with and
// how stiffly, from where it stands now.
struct Taut {
    packed_float3 f0, f1;
    float xx, yy, xy, mu, lam;
}; // cloth: its two stretched threads, tension, stiffness
struct Bent {
    packed_float3 g[4];
    float push, k;
};
struct Firm {
    packed_float3 f0, f1, f2;
    float c, mu, lam, damp, press;
};
struct Pull {
    packed_float3 n, force;
    float k, side;
};
struct Hit {
    packed_float3 n, force;
    float k, rub;
    packed_float2 p, o;
    uint other;
};
struct Six {
    float xx, yy, zz, xy, xz, yz;
};
struct Two {
    packed_float3 a, b;
};
struct Three {
    packed_float3 a, b, c;
};
static float3 three(packed_float2 w) { return float3(w.x, w.y, 1 - w.x - w.y); }
static float at(float3 v, uint k) { return k == 0 ? v.x : k == 1 ? v.y : v.z; }

kernel void brace_cloth(constant Step &s [[buffer(0)]], device const float4 *x [[buffer(1)]],
                        device const float4 *x0 [[buffer(2)]], device const Tri *tri [[buffer(3)]],
                        device const Skin *skin [[buffer(4)]], constant Matter *matter [[buffer(5)]],
                        device Taut *taut [[buffer(6)]], device Two *pull [[buffer(7)]],
                        uint e [[thread_position_in_grid]]) {
    Tri t = tri[e];
    Skin q = skin[e];
    constant Matter &m = matter[q.matter];
    float2 u = q.u, v = q.v;
    if (m.mu == 0 || q.area == 0) {
        taut[e] = {};
        pull[e] = {};
        return;
    }
    float3 a = x[t.a].xyz, ab = x[t.b].xyz - a, ac = x[t.c].xyz - a, f0 = ab * u.x + ac * v.x, f1 = ab * u.y + ac * v.y;
    float3 ma = a - x0[t.a].xyz, mb = x[t.b].xyz - x0[t.b].xyz - ma, mc = x[t.c].xyz - x0[t.c].xyz - ma,
           d0 = mb * u.x + mc * v.x, d1 = mb * u.y + mc * v.y;
    // Strain (Saint Venant-Kirchhoff), and how much of it is new, which damping resists.
    float r = m.damp / s.dt;
    float3 E = 0.5f * float3(dot(f0, f0) - 1, dot(f1, f1) - 1, dot(f0, f1)),
           D = float3(dot(f0, d0), dot(f1, d1), 0.5f * (dot(f0, d1) + dot(f1, d0)));
    float3 S = 2 * m.mu * E + m.lam * (E.x + E.y) * float3(1, 1, 0),
           P = q.area * (S + r * (2 * m.mu * D + m.lam * (D.x + D.y) * float3(1, 1, 0)));
    pull[e] = {packed_float3(f0 * P.x + f1 * P.z), packed_float3(f0 * P.z + f1 * P.y)};
    // Only pulling makes it stiffer sideways; pushing would make the problem unsolvable, and it folds instead.
    float mean = 0.5f * (S.x + S.y), half_ = 0.5f * (S.x - S.y), l = sqrt(half_ * half_ + S.z * S.z),
          hi = max(mean + l, 0.0f), lo = max(mean - l, 0.0f), c = l > 0 ? half_ / l : 0, z = l > 0 ? S.z / l : 0;
    float am = 0.5f * (hi + lo) * q.area, ad = 0.5f * (hi - lo) * q.area;
    taut[e] = {packed_float3(f0),       packed_float3(f1),       am + ad * c, am - ad * c, ad * z,
               q.area * m.mu * (1 + r), q.area * m.lam * (1 + r)};
}
// `sets`: the angle it rests at may be anything, so the way there may lead past flat. Known when compiled: a choice
// made while it runs would change how sums are rounded.
static void lift_fold(constant Step &s, device const float4 *x, device const float4 *x0, device const Hinge *hinge,
                      device Bent *bent, uint e, bool sets) {
    Hinge q = hinge[e];
    float3 a = x[q.a].xyz, b = x[q.b].xyz, c = x[q.c].xyz, d = x[q.d].xyz, ed = b - a, n1 = cross(c - a, c - b),
           n2 = cross(d - b, d - a);
    float l = length(ed), s1 = dot(n1, n1), s2 = dot(n2, n2);
    if (l < 1e-9f || s1 < 1e-20f || s2 < 1e-20f) {
        bent[e] = {};
        return;
    }
    float3 g1 = n1 / s1, g2 = n2 / s2;
    float3 g[4] = {-(dot(c - b, ed) / l * g1 + dot(d - b, ed) / l * g2),
                   dot(c - a, ed) / l * g1 + dot(d - a, ed) / l * g2, -l * g1, -l * g2};
    float angle = atan2(dot(cross(n1, n2), ed) / l, dot(n1, n2)), r = q.damp / s.dt;
    float turned = dot(g[0], a - x0[q.a].xyz) + dot(g[1], b - x0[q.b].xyz) + dot(g[2], c - x0[q.c].xyz) +
                   dot(g[3], d - x0[q.d].xyz);
    for (int k = 0; k < 4; k++) bent[e].g[k] = g[k];
    float open = angle - q.rest;
    if (sets) open -= 2 * M_PI_F * round(open / (2 * M_PI_F));
    float more = q.crease * open * open;
    bent[e].push = q.stiff * (open * (1 + more) + r * turned);
    bent[e].k = q.stiff * (1 + 3 * more + r);
}
kernel void brace_folds(constant Step &s [[buffer(0)]], device const float4 *x [[buffer(1)]],
                        device const float4 *x0 [[buffer(2)]], device const Hinge *hinge [[buffer(3)]],
                        device Bent *bent [[buffer(4)]], uint e [[thread_position_in_grid]]) {
    lift_fold(s, x, x0, hinge, bent, e, false);
}
kernel void brace_creases(constant Step &s [[buffer(0)]], device const float4 *x [[buffer(1)]],
                          device const float4 *x0 [[buffer(2)]], device const Hinge *hinge [[buffer(3)]],
                          device Bent *bent [[buffer(4)]], uint e [[thread_position_in_grid]]) {
    lift_fold(s, x, x0, hinge, bent, e, true);
}
// Largest eigenvalue of a symmetric matrix.
static float widest(float3x3 A) {
    float q = (A[0][0] + A[1][1] + A[2][2]) / 3, off = A[1][0] * A[1][0] + A[2][0] * A[2][0] + A[2][1] * A[2][1];
    float3 d = float3(A[0][0], A[1][1], A[2][2]) - q;
    float p = sqrt((dot(d, d) + 2 * off) / 6);
    if (p < 1e-9f * q) return q;
    float3x3 B = (A - q * float3x3(1)) * (1 / p);
    return q + 2 * p * cos(acos(clamp(determinant(B) / 2, -1.0f, 1.0f)) / 3);
}
kernel void brace_solid(constant Step &s [[buffer(0)]], device const float4 *x [[buffer(1)]],
                        device const float4 *x0 [[buffer(2)]], device const Tet *tet [[buffer(3)]],
                        constant Matter *matter [[buffer(4)]], device Firm *firm [[buffer(5)]],
                        device Three *pull [[buffer(6)]], uint e [[thread_position_in_grid]]) {
    device const Tet &q = tet[e];
    constant Matter &m = matter[q.matter];
    float3 a = x[q.a].xyz, b = x[q.b].xyz - a, c = x[q.c].xyz - a, d = x[q.d].xyz - a, gb = q.gb, gc = q.gc, gd = q.gd;
    float3x3 F(b * gb.x + c * gc.x + d * gd.x, b * gb.y + c * gc.y + d * gd.y, b * gb.z + c * gc.z + d * gd.z),
        cof(cross(F[1], F[2]), cross(F[2], F[0]), cross(F[0], F[1]));
    float3 ma = a - x0[q.a].xyz, mb = x[q.b].xyz - x0[q.b].xyz - ma, mc = x[q.c].xyz - x0[q.c].xyz - ma,
           md = x[q.d].xyz - x0[q.d].xyz - ma;
    float3x3 D(mb * gb.x + mc * gc.x + md * gd.x, mb * gb.y + mc * gc.y + md * gd.y, mb * gb.z + mc * gc.z + md * gd.z),
        E = transpose(F) * D;
    E = E + transpose(E);
    float J = dot(F[0], cof[0]), press = m.lam * (J - m.alpha), r = m.damp / s.dt,
          wide = sqrt(widest(transpose(F) * F)), most = m.mu / max(wide, 1e-6f);
    float3x3 P = q.volume * (m.mu * F + press * cof + r * m.mu * (F * E)); // stable neo-Hookean, Smith et al. 2018
    pull[e] = {packed_float3(P[0]), packed_float3(P[1]), packed_float3(P[2])};
    firm[e] = {packed_float3(F[0]), packed_float3(F[1]), packed_float3(F[2]), q.volume * clamp(press, -most, most),
               q.volume * m.mu,     q.volume * m.lam,    q.volume * m.mu * r, 0};
}
kernel void brace_rope(constant Step &s [[buffer(0)]], device const float4 *x [[buffer(1)]],
                       device const float4 *x0 [[buffer(2)]], device const Spring *spring [[buffer(3)]],
                       device Pull *pull [[buffer(4)]], uint e [[thread_position_in_grid]]) {
    Spring q = spring[e];
    float3 d = x[q.b].xyz - x[q.a].xyz, rel = d - (x0[q.b].xyz - x0[q.a].xyz);
    float l = length(d), r = q.damp / s.dt;
    if (q.length == 0) {
        pull[e] = {packed_float3(0), packed_float3(q.stiff * (d + r * rel)), q.stiff * (1 + r), q.stiff * (1 + r)};
        return;
    }
    float3 n = unit(d);
    pull[e] = {packed_float3(n), packed_float3(q.stiff * (l - q.length + r * dot(rel, n)) * n), q.stiff * (1 + r),
               max(0.0f, q.stiff * (1 - q.length / max(l, 1e-9f)))};
}
// Rope that stayed bent resists more or less of a bend, not one another way round: its share of the full stiffness for
// that, and which way it is bent.
static float sideways(Arch q, device const float4 *x, thread float3 &n) {
    float3 b = x[q.a].xyz - 2 * x[q.b].xyz + x[q.c].xyz;
    n = unit(b);
    return max(0.0f, 1 - q.rest / max(length(b), 1e-12f));
}
kernel void brace_arch(constant Step &s [[buffer(0)]], device const float4 *x [[buffer(1)]],
                       device const float4 *x0 [[buffer(2)]], device const Arch *arch [[buffer(3)]],
                       device packed_float3 *pull [[buffer(4)]], uint e [[thread_position_in_grid]]) {
    Arch q = arch[e];
    float3 now = x[q.a].xyz - 2 * x[q.b].xyz + x[q.c].xyz, was = x0[q.a].xyz - 2 * x0[q.b].xyz + x0[q.c].xyz;
    if (q.rest > 0) {
        pull[e] = packed_float3(q.stiff * (now - q.rest * unit(now) + q.damp / s.dt * (now - was)));
        return;
    }
    pull[e] = packed_float3(q.stiff * (now + q.damp / s.dt * (now - was)));
}
// The sideways pull in a contact when the last step ended, in newtons on this side: what lies still is held by it, not
// by slipping on.
struct Grip {
    uint other;
    packed_float3 pull;
};
// Two soft parts both have their contact in their row, and both must know the same pull, or they would not push each
// other equally: the one with the lower number keeps it, unless nothing of it can move. `key` is what an edge is called
// in the rows of others, `sides` the edges of a triangle as parts.
struct Both {
    uint row, other;
    float sign;
};
static Both keeper(uint me, Part p, uint other, Part o, constant Step &s, device const float4 *x,
                   device const uint *key, device const uint *sides) {
    if (o.v.x >= s.verts) return {me, other, 1};
    uint k = (other >> 2) * 3 + (other & 3);
    uint them = p.n == 1 ? s.verts + s.edges + (other >> 2) : p.n == 3 ? other : sides[k];
    if (me < them || (x[o.v.x].w == 0 && x[o.v.y].w == 0 && x[o.v.z].w == 0)) return {me, other, 1};
    return {them, p.n == 1 ? me : p.n == 3 ? (me - s.verts - s.edges) << 2 : key[me - s.verts], -1};
}
// Contact and friction of a part with one of those it was found near; false if they do not touch.
static bool meet(uint me, Part p, Near q, constant Step &s, device const float4 *x, device const float4 *x0,
                 device const Tri *tri, device const uint2 *edge, device const uint *gripped, device const Grip *grip,
                 device const uint *key, device const uint *sides, thread Hit &h) {
    Part o = met(p, q.other, tri);
    float3 wp, wo;
    closest(p, o, x, wp, wo);
    bool ropes = p.n == 2 && ((tri[q.other >> 2].flags & 64) || edge[me - s.verts].y >> 31);
    // An end of an edge meets several edges at once.
    float part_of = p.n != 2 || ropes ? 1 : (min(wp.x, wp.y) <= 0 ? 0.3f : 1) * (min(wo.x, wo.y) <= 0 ? 0.3f : 1);
    float3 d = mix3(wp, p.v, x) - mix3(wo, o.v, x), n = q.n;
    float l = length(d);
    // Which side is which was settled when they met.
    float3 e = sure(p, o, x, wp, wo);
    bool told = dot(e, e) > 0;
    if (told || l > 1e-9f) {
        if (!told) e = d / l;
        if (dot(e, n) < 0) {
            e = -e;
            l = -l;
        }
        if (told) l = dot(d, e);
        if (dot(e, n) > 0.2f)
            n = e;
        else
            l = dot(d, n);
    }
    float deep = q.gap - l;
    if (deep <= 0) return false;
    float light = 0;
    for (uint a = 0; a < p.n; a++)
        if (x[p.v[a]].w > 0) light += wp[a] * wp[a] / x[p.v[a]].w;
    for (uint b = 0; b < o.n; b++)
        if (x[o.v[b]].w > 0) light += wo[b] * wo[b] / x[o.v[b]].w;
    if (light == 0) return false;
    float stiff = part_of * s.hard / (s.dt * s.dt * light), load = stiff * deep;
    float3 slip = (mix3(wp, p.v, x) - mix3(wp, p.v, x0)) - (mix3(wo, o.v, x) - mix3(wo, o.v, x0));
    slip -= n * dot(slip, n);
    if (s.grips) {
        // It gives like a spring that remembers how far it is stretched, and slides once that takes more than friction
        // can hold.
        float3 pull = 0;
        Both k = keeper(me, p, q.other, o, s, x, key, sides);
        for (uint j = 0; j < gripped[k.row]; j++)
            if (grip[k.row * HOLDS + j].other == k.other) {
                pull = k.sign * float3(grip[k.row * HOLDS + j].pull);
                break;
            }
        pull += stiff * slip - n * dot(n, pull);
        float all = length(pull), most = s.friction * load, share = all > most ? most / all : 1;
        h = {packed_float3(n),
             packed_float3(load * n - share * pull),
             stiff,
             share * stiff,
             packed_float2(wp.xy),
             packed_float2(wo.xy),
             q.other};
        return true;
    }
    float sl = length(slip), eps = 2e-3f * s.dt; // below 2 mm/s it sticks
    float rub = min(s.friction * load * (sl > eps ? 1 / sl : (2 - sl / eps) / eps), stiff);
    h = {packed_float3(n), packed_float3(load * n - rub * slip), stiff, rub, packed_float2(wp.xy), packed_float2(wo.xy),
         q.other};
    return true;
}
kernel void press(constant Step &s [[buffer(0)]], device const float4 *x [[buffer(1)]],
                  device const float4 *x0 [[buffer(2)]], device const Tri *tri [[buffer(3)]],
                  device const uint2 *edge [[buffer(4)]], device const uint *count [[buffer(5)]],
                  device const Near *near [[buffer(6)]], device uint *hits [[buffer(7)]], device Hit *hit [[buffer(8)]],
                  device const uint *gripped [[buffer(9)]], device const Grip *grip [[buffer(10)]],
                  device const uint *key [[buffer(11)]], device const uint *sides [[buffer(12)]],
                  device uint *hit_list [[buffer(13)]], device atomic_uint *hit_args [[buffer(14)]],
                  uint me [[thread_position_in_grid]]) {
    uint n_hit = 0, c = count[me];
    hits[me] = 0;
    if (!c) return;
    Part p = part(me, s, edge, tri);
    Hit h;
    for (uint k = 0; k < c; k++)
        if (meet(me, p, near[me * SLOTS + k], s, x, x0, tri, edge, gripped, grip, key, sides, h))
            hit[me * SLOTS + n_hit++] = h;
    hits[me] = n_hit;
    if (n_hit) {
        uint idx = atomic_fetch_add_explicit(hit_args + 3, 1, memory_order_relaxed);
        hit_list[idx] = me;
    }
}
kernel void pack_hits(constant Step &s [[buffer(0)]], device uint *hit_args [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    uint n = hit_args[3];
    hit_args[0] = (n + 63) / 64;
    hit_args[1] = hit_args[2] = 1;
}
// What each contact holds by where the step ended, for the next one. Those without room begin anew.
kernel void grip_on(constant Step &s [[buffer(0)]], device const float4 *x [[buffer(1)]],
                    device const float4 *x0 [[buffer(2)]], device const Tri *tri [[buffer(3)]],
                    device const uint2 *edge [[buffer(4)]], device const uint *count [[buffer(5)]],
                    device const Near *near [[buffer(6)]], device const uint *gripped [[buffer(7)]],
                    device const Grip *grip [[buffer(8)]], device uint *now [[buffer(9)]],
                    device Grip *next [[buffer(10)]], device const uint *key [[buffer(11)]],
                    device const uint *sides [[buffer(12)]], uint me [[thread_position_in_grid]]) {
    uint n = 0, c = count[me];
    now[me] = 0;
    if (!c) return;
    Part p = part(me, s, edge, tri);
    Hit h;
    // Scenery first: it carries the others too.
    for (uint soft = 0; soft < 2; soft++)
        for (uint k = 0; k < c && n < HOLDS; k++) {
            Near q = near[me * SLOTS + k];
            if ((met(p, q.other, tri).v.x < s.verts) != (soft > 0) ||
                keeper(me, p, q.other, met(p, q.other, tri), s, x, key, sides).row != me)
                continue;
            if (meet(me, p, q, s, x, x0, tri, edge, gripped, grip, key, sides, h))
                next[me * HOLDS + n++] = {
                    q.other, packed_float3(dot(float3(h.force), float3(h.n)) * float3(h.n) - float3(h.force))};
        }
    now[me] = n;
}

struct Sum {
    float xx, yy, zz, xy, xz, yz;
};
static inline Sum sum_diag(float d) { return {d, d, d, 0, 0, 0}; }
static inline void add_diag(thread Sum &s, float d) {
    s.xx += d;
    s.yy += d;
    s.zz += d;
}
static inline void add(thread Sum &s, float w, float3 a) {
    float3 wa = w * a;
    s.xx += wa.x * a.x;
    s.yy += wa.y * a.y;
    s.zz += wa.z * a.z;
    s.xy += wa.x * a.y;
    s.xz += wa.x * a.z;
    s.yz += wa.y * a.z;
}
static inline Six pack_sum(Sum s) { return {s.xx, s.yy, s.zz, s.xy, s.xz, s.yz}; }
static float3 times(Six m, float3 v) {
    return float3(m.xx * v.x + m.xy * v.y + m.xz * v.z, m.xy * v.x + m.yy * v.y + m.yz * v.z,
                  m.xz * v.x + m.yz * v.y + m.zz * v.z);
}
static Six inverse_sym(Six m) {
    float3 a = float3(m.xx, m.xy, m.xz), b = float3(m.xy, m.yy, m.yz), c = float3(m.xz, m.yz, m.zz);
    float3 bc = cross(b, c);
    float det = dot(a, bc);
    if (!(det > 0)) {
        float t = (m.xx + m.yy + m.zz) / 3.0f;
        return t > 0 ? Six{1 / t, 1 / t, 1 / t, 0, 0, 0} : Six{};
    }
    float inv = 1.0f / det;
    float3 ca = cross(c, a), ab = cross(a, b);
    return {bc.x * inv, ca.y * inv, ab.z * inv, ca.x * inv, ab.x * inv, ab.y * inv};
}

// What pushes each point. Also records `has_hit[i]` so `weigh` and `multiply` skip empty contact checks.
kernel void gather(constant Step &s [[buffer(0)]], device const float4 *x [[buffer(1)]],
                   device const float4 *y [[buffer(2)]], device const uint *first [[buffer(3)]],
                   device const uint *uses [[buffer(4)]], device const float4 *skin_uv [[buffer(5)]],
                   device const Two *cloth [[buffer(6)]], device const Bent *bent [[buffer(7)]],
                   device const Tet *tet [[buffer(8)]], device const Three *solid [[buffer(9)]],
                   device const Pull *rope [[buffer(10)]], device const packed_float3 *arch [[buffer(11)]],
                   device const uint *part_first [[buffer(12)]], device const uint *parts [[buffer(13)]],
                   device const uint *hits [[buffer(14)]], device const Hit *hit [[buffer(15)]],
                   device float4 *rest [[buffer(16)]], device float4 *go [[buffer(17)]],
                   device uchar *has_hit [[buffer(18)]], uint i [[thread_position_in_grid]]) {
    go[i] = 0;
    if (x[i].w == 0) {
        rest[i] = 0;
        has_hit[i] = 0;
        return;
    }
    float3 f = x[i].w / (s.dt * s.dt) * (y[i].xyz - x[i].xyz);
    uint u_end = first[i + 1];
    for (uint k = first[i]; k < u_end; k++) {
        uint use = uses[k], kind = use >> 29, corner = use >> 27 & 3, e = use & 0x7ffffff;
        if (kind == 0) {
            float4 uv = skin_uv[e];
            float2 u = uv.xy, v = uv.zw, b = corner == 0 ? -(u + v) : corner == 1 ? u : v;
            f -= float3(cloth[e].a) * b.x + float3(cloth[e].b) * b.y;
        } else if (kind == 1)
            f -= bent[e].push * float3(bent[e].g[corner]);
        else if (kind == 2) {
            float3 gb = tet[e].gb, gc = tet[e].gc, gd = tet[e].gd,
                   g = corner == 0   ? -(gb + gc + gd)
                       : corner == 1 ? gb
                       : corner == 2 ? gc
                                     : gd;
            f -= float3(solid[e].a) * g.x + float3(solid[e].b) * g.y + float3(solid[e].c) * g.z;
        } else if (kind == 3)
            f += (corner ? -1 : 1) * float3(rope[e].force);
        else
            f -= (corner == 1 ? -2 : 1) * float3(arch[e]);
    }
    uchar any_hit = 0;
    EACH_PART (i) {
        uint hc = hits[me];
        if (hc) {
            any_hit = 1;
            for (uint k = 0; k < hc; k++) {
                device const Hit &h = hit[me * SLOTS + k];
                f += at(three(h.p), corner_of) * float3(h.force);
            }
        }
    }
    has_hit[i] = any_hit;
    rest[i] = float4(f, 0);
}

// How stiff a group of neighbors, 8^level of them moving as one, is against the rest: this makes the search see far. A
// single point is a group of its own.
kernel void weigh(constant Step &s [[buffer(0)]], device const float4 *x [[buffer(1)]],
                  device const Tri *tri [[buffer(2)]], device const uint *first [[buffer(3)]],
                  device const uint *uses [[buffer(4)]], device const float4 *skin_uv [[buffer(5)]],
                  device const Taut *taut [[buffer(6)]], device const Bent *bent [[buffer(7)]],
                  device const Hinge *hinge [[buffer(8)]], device const Tet *tet [[buffer(9)]],
                  device const Firm *firm [[buffer(10)]], device const Spring *spring [[buffer(11)]],
                  device const Pull *rope [[buffer(12)]], device const Arch *arch [[buffer(13)]],
                  device const uint *part_first [[buffer(14)]], device const uint *parts [[buffer(15)]],
                  device const uint *hits [[buffer(16)]], device const Hit *hit [[buffer(17)]],
                  device const uint2 *edge [[buffer(18)]], device Six *out [[buffer(19)]],
                  device const uchar *has_hit [[buffer(20)]], uint i [[thread_position_in_grid]]) {
    uint shift = 3 * s.level_from;
    out[i] = {};
    float mw = x[i].w;
    if (mw == 0) return;
    Sum u = sum_diag(mw / (s.dt * s.dt));
    uint u_start = first[i], u_end = first[i + 1];
    bool vert_hit = has_hit[i] != 0;
    if (shift == 0) {
        // Fast path for single-vertex diagonal block (no ALONG checks or topology re-reads needed).
        for (uint k = u_start; k < u_end; k++) {
            uint use = uses[k], kind = use >> 29, corner = use >> 27 & 3, e = use & 0x7ffffff;
            if (kind == 0) {
                Taut q = taut[e];
                if (q.mu == 0) continue;
                float4 uv = skin_uv[e];
                float2 gu = uv.xy, gv = uv.zw;
                float2 b = corner == 0 ? -(gu + gv) : corner == 1 ? gu : gv;
                float3 f0 = q.f0, f1 = q.f1;
                float bb = dot(b, b);
                add_diag(u, b.x * b.x * q.xx + 2 * b.x * b.y * q.xy + b.y * b.y * q.yy);
                add(u, q.mu + q.lam, f0 * b.x + f1 * b.y);
                add(u, q.mu * bb, f0);
                add(u, q.mu * bb, f1);
            } else if (kind == 1) {
                add(u, bent[e].k, float3(bent[e].g[corner]));
            } else if (kind == 2) {
                float3 gb = tet[e].gb, gc = tet[e].gc, gd = tet[e].gd;
                float3 g = corner == 0 ? -(gb + gc + gd) : corner == 1 ? gb : corner == 2 ? gc : gd;
                Firm q = firm[e];
                float3 f0 = q.f0, f1 = q.f1, f2 = q.f2;
                float gg = dot(g, g);
                add_diag(u, q.mu * gg);
                add(u, q.lam, cross(f1, f2) * g.x + cross(f2, f0) * g.y + cross(f0, f1) * g.z);
                if (q.damp > 0) {
                    float dgg = q.damp * gg;
                    add(u, dgg, f0);
                    add(u, dgg, f1);
                    add(u, dgg, f2);
                    add(u, q.damp, f0 * g.x + f1 * g.y + f2 * g.z);
                }
            } else if (kind == 3) {
                add_diag(u, rope[e].side);
                add(u, rope[e].k - rope[e].side, float3(rope[e].n));
            } else {
                Arch q = arch[e];
                float w = corner == 1 ? -2.0f : 1.0f;
                float ww = w * w;
                if (q.rest > 0) {
                    float3 n;
                    float side = sideways(q, x, n);
                    add_diag(u, q.stiff * (side + q.damp / s.dt) * ww);
                    add(u, q.stiff * (1 - side) * ww, n);
                } else
                    add_diag(u, q.stiff * (1 + q.damp / s.dt) * ww);
            }
        }
        if (vert_hit) {
            EACH_PART (i) {
                uint hc = hits[me];
                for (uint k = 0; k < hc; k++) {
                    device const Hit &h = hit[me * SLOTS + k];
                    float w = at(three(h.p), corner_of);
                    w *= w;
                    add_diag(u, w * h.rub);
                    add(u, w * (h.k - h.rub), float3(h.n));
                }
            }
        }
        out[i] = inverse_sym(pack_sum(u));
        return;
    }
    uint group = i >> shift;
    // Whether a corner moves along, and whether an earlier corner already speaks for this element.
#define ALONG(j) ((j) < s.verts && (j) >> shift == group && x[j].w > 0)
    for (uint k = u_start; k < u_end; k++) {
        uint use = uses[k], kind = use >> 29, corner = use >> 27 & 3, e = use & 0x7ffffff;
        if (kind == 0) {
            // Check group membership BEFORE loading heavy taut/skin (skip interior rigid elements & told corners!).
            Tri tr = tri[e];
            const uint3 v(tr.a, tr.b, tr.c);
            uint mask = 0;
            bool told = false;
            for (uint c = 0; c < 3; c++) {
                if (ALONG(v[c])) {
                    told |= c < corner;
                    mask |= 1u << c;
                }
            }
            if (told || mask == 7u) continue;
            Taut q = taut[e];
            if (q.mu == 0) continue;
            float4 uv = skin_uv[e];
            float2 gu = uv.xy, gv = uv.zw, b = 0;
            if (mask & 1u) b -= gu + gv;
            if (mask & 2u) b += gu;
            if (mask & 4u) b += gv;
            float3 f0 = q.f0, f1 = q.f1;
            float bb = dot(b, b);
            add_diag(u, b.x * b.x * q.xx + 2 * b.x * b.y * q.xy + b.y * b.y * q.yy);
            add(u, q.mu + q.lam, f0 * b.x + f1 * b.y);
            add(u, q.mu * bb, f0);
            add(u, q.mu * bb, f1);
        } else if (kind == 1) {
            Hinge hq = hinge[e];
            const uint4 v(hq.a, hq.b, hq.c, hq.d);
            uint mask = 0;
            bool told = false;
            for (uint c = 0; c < 4; c++) {
                if (ALONG(v[c])) {
                    told |= c < corner;
                    mask |= 1u << c;
                }
            }
            // All 4 corners moving together translates the hinge rigidly (sum of g[0..4] == 0).
            if (told || mask == 15u) continue;
            float3 g = 0;
            for (uint c = 0; c < 4; c++)
                if (mask & (1u << c)) g += float3(bent[e].g[c]);
            add(u, bent[e].k, g);
        } else if (kind == 2) {
            const uint4 v(tet[e].a, tet[e].b, tet[e].c, tet[e].d);
            uint mask = 0;
            bool told = false;
            for (uint c = 0; c < 4; c++) {
                if (ALONG(v[c])) {
                    told |= c < corner;
                    mask |= 1u << c;
                }
            }
            if (told || mask == 15u) continue;
            float3 gb = tet[e].gb, gc = tet[e].gc, gd = tet[e].gd, g = 0;
            if (mask & 1u) g -= gb + gc + gd;
            if (mask & 2u) g += gb;
            if (mask & 4u) g += gc;
            if (mask & 8u) g += gd;
            Firm q = firm[e];
            float3 f0 = q.f0, f1 = q.f1, f2 = q.f2;
            float gg = dot(g, g);
            add_diag(u, q.mu * gg);
            add(u, q.lam, cross(f1, f2) * g.x + cross(f2, f0) * g.y + cross(f0, f1) * g.z);
            if (q.damp > 0) {
                float dgg = q.damp * gg;
                add(u, dgg, f0);
                add(u, dgg, f1);
                add(u, dgg, f2);
                add(u, q.damp, f0 * g.x + f1 * g.y + f2 * g.z);
            }
        } else if (kind == 3) {
            Spring q = spring[e];
            if (ALONG(corner ? q.a : q.b)) continue;
            add_diag(u, rope[e].side);
            add(u, rope[e].k - rope[e].side, float3(rope[e].n));
        } else {
            Arch q = arch[e];
            const uint3 v(q.a, q.b, q.c);
            uint mask = 0;
            bool told = false;
            float w = 0;
            for (uint c = 0; c < 3; c++) {
                if (ALONG(v[c])) {
                    told |= c < corner;
                    mask |= 1u << c;
                    w += c == 1 ? -2 : 1;
                }
            }
            if (told || mask == 7u) continue;
            float ww = w * w;
            if (q.rest > 0) {
                float3 n;
                float side = sideways(q, x, n);
                add_diag(u, q.stiff * (side + q.damp / s.dt) * ww);
                add(u, q.stiff * (1 - side) * ww, n);
            } else
                add_diag(u, q.stiff * (1 + q.damp / s.dt) * ww);
        }
    }
    if (vert_hit) {
        EACH_PART (i) {
            uint hc = hits[me];
            if (!hc) continue;
            const Part p = part(me, s, edge, tri);
            bool told = false;
            for (uint a = 0; a < corner_of; a++) told |= ALONG(p.v[a]);
            if (told) continue;
            for (uint k = 0; k < hc; k++) {
                Hit h = hit[me * SLOTS + k];
                const Part o = met(p, h.other, tri);
                const float3 wp = three(h.p), wo = three(h.o);
                float w = 0, share = 1;
                for (uint a = 0; a < p.n; a++)
                    if (ALONG(p.v[a])) w += wp[a];
                for (uint b = 0; b < o.n; b++)
                    if (ALONG(o.v[b])) {
                        w -= wo[b];
                        share = 0.5f;
                    }
                w *= w * share;
                add_diag(u, w * h.rub);
                add(u, w * (h.k - h.rub), float3(h.n));
            }
        }
    }
    out[i] = pack_sum(u);
}
static inline void add_six(thread Six &m, Six q) {
    m.xx += q.xx;
    m.yy += q.yy;
    m.zz += q.zz;
    m.xy += q.xy;
    m.xz += q.xz;
    m.yz += q.yz;
}
// Coalesced pooling of 8 (level 1) or 64 (level >= 2) symmetric 3x3 matrices in one 64-thread threadgroup.
kernel void pool_first(constant Step &s [[buffer(0)]], device const Six *from [[buffer(1)]],
                       device Six *out [[buffer(2)]], uint g [[threadgroup_position_in_grid]],
                       uint t [[thread_index_in_threadgroup]], threadgroup Six *tmp [[threadgroup(0)]]) {
    uint idx = g * 64 + t;
    tmp[t] = idx < s.verts ? from[idx] : Six{};
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // s.level_from == 1: invert groups of 8 directly into `groups[s.level_to + ...]`.
    if (s.level_from == 1) {
        if (t < 8) {
            uint g8 = g * 8 + t;
            if (g8 < (s.verts + 7) / 8) {
                Six m = {};
                for (uint k = 0; k < 8; k++) add_six(m, tmp[t * 8 + k]);
                out[s.level_to + g8] = inverse_sym(m);
            }
        }
        return;
    }
    // s.level_from >= 2: reduce 64 -> 8 -> 1, invert if level == 2, else write to `heap[s.level_to + g]`.
    if (t < 8) {
        Six m = {};
        for (uint k = 0; k < 8; k++) add_six(m, tmp[t * 8 + k]);
        tmp[64 + t] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0 && g < (s.verts + 63) / 64) {
        Six m = {};
        for (uint k = 0; k < 8; k++) add_six(m, tmp[64 + k]);
        out[s.level_to + g] = s.level_from == 2 ? inverse_sym(m) : m;
    }
}
// Remaining pool levels (level >= 3) in one 256-thread launch.
kernel void pool_top(constant Step &s [[buffer(0)]], device Six *heap [[buffer(1)]], device Six *groups [[buffer(2)]],
                     uint t [[thread_index_in_threadgroup]]) {
    uint target = s.level_from; // target level (3..=6), 1-indexed (same as l in soft.rs)
    for (uint lv = 3; lv <= target; lv++) {
        uint prev_off = s.tops[lv - 2];
        uint prev_cnt = uint((ulong(s.verts) + (1ul << (3 * (lv - 1))) - 1ul) >> (3 * (lv - 1)));
        uint cur_off = s.tops[lv - 1];
        uint cur_cnt = (prev_cnt + 7) / 8;
        bool last = lv == target;
        for (uint g = t; g < cur_cnt; g += 256) {
            Six m = {};
            uint end = min(g * 8 + 8, prev_cnt);
            for (uint k = g * 8; k < end; k++) add_six(m, heap[prev_off + k]);
            if (last)
                groups[cur_off + g] = inverse_sym(m);
            else
                heap[cur_off + g] = m;
        }
        if (!last) threadgroup_barrier(mem_flags::mem_device);
    }
}

// ---- Stiffness times a motion, element by element, then point by point.
kernel void flow_cloth(constant Step &s [[buffer(0)]], device const float4 *p [[buffer(1)]],
                       device const Tri *tri [[buffer(2)]], device const float4 *skin_uv [[buffer(3)]],
                       device const Taut *taut [[buffer(4)]], device Two *out [[buffer(5)]],
                       uint e [[thread_position_in_grid]]) {
    Taut q = taut[e];
    if (q.mu == 0) {
        out[e] = {};
        return;
    }
    Tri t = tri[e];
    float4 uv = skin_uv[e];
    float2 u = uv.xy, v = uv.zw;
    float3 a = p[t.a].xyz, b = p[t.b].xyz - a, c = p[t.c].xyz - a, d0 = b * u.x + c * v.x, d1 = b * u.y + c * v.y,
           f0 = q.f0, f1 = q.f1;
    float xx = dot(f0, d0), yy = dot(f1, d1), xy = q.mu * (dot(f0, d1) + dot(f1, d0)), tr = q.lam * (xx + yy);
    xx = 2 * q.mu * xx + tr;
    yy = 2 * q.mu * yy + tr;
    out[e] = {packed_float3(f0 * xx + f1 * xy + d0 * q.xx + d1 * q.xy),
              packed_float3(f0 * xy + f1 * yy + d0 * q.xy + d1 * q.yy)};
}
kernel void flow_folds(constant Step &s [[buffer(0)]], device const float4 *p [[buffer(1)]],
                       device const Hinge *hinge [[buffer(2)]], device const Bent *bent [[buffer(3)]],
                       device float *out [[buffer(4)]], uint e [[thread_position_in_grid]]) {
    device const Hinge &q = hinge[e];
    device const Bent &b = bent[e];
    out[e] = b.k * (dot(float3(b.g[0]), p[q.a].xyz) + dot(float3(b.g[1]), p[q.b].xyz) +
                    dot(float3(b.g[2]), p[q.c].xyz) + dot(float3(b.g[3]), p[q.d].xyz));
}
// flow_cloth and flow_folds in one launch: they read the same p.
kernel void flow_cloth_folds(constant Step &s [[buffer(0)]], device const float4 *p [[buffer(1)]],
                             device const Tri *tri [[buffer(2)]], device const float4 *skin_uv [[buffer(3)]],
                             device const Taut *taut [[buffer(4)]], device Two *cloth_out [[buffer(5)]],
                             device const Hinge *hinge [[buffer(6)]], device const Bent *bent [[buffer(7)]],
                             device float *fold_out [[buffer(8)]], uint idx [[thread_position_in_grid]]) {
    if (idx < s.soft) {
        Taut q = taut[idx];
        if (q.mu == 0) {
            cloth_out[idx] = {};
            return;
        }
        Tri t = tri[idx];
        float4 uv = skin_uv[idx];
        float2 u = uv.xy, v = uv.zw;
        float3 a = p[t.a].xyz, b = p[t.b].xyz - a, c = p[t.c].xyz - a, d0 = b * u.x + c * v.x, d1 = b * u.y + c * v.y,
               f0 = q.f0, f1 = q.f1;
        float xx = dot(f0, d0), yy = dot(f1, d1), xy = q.mu * (dot(f0, d1) + dot(f1, d0)), tr = q.lam * (xx + yy);
        xx = 2 * q.mu * xx + tr;
        yy = 2 * q.mu * yy + tr;
        cloth_out[idx] = {packed_float3(f0 * xx + f1 * xy + d0 * q.xx + d1 * q.xy),
                          packed_float3(f0 * xy + f1 * yy + d0 * q.xy + d1 * q.yy)};
    } else {
        uint e = idx - s.soft;
        device const Hinge &q = hinge[e];
        device const Bent &b = bent[e];
        fold_out[e] = b.k * (dot(float3(b.g[0]), p[q.a].xyz) + dot(float3(b.g[1]), p[q.b].xyz) +
                             dot(float3(b.g[2]), p[q.c].xyz) + dot(float3(b.g[3]), p[q.d].xyz));
    }
}
kernel void flow_solid(constant Step &s [[buffer(0)]], device const float4 *p [[buffer(1)]],
                       device const Tet *tet [[buffer(2)]], device const Firm *firm [[buffer(3)]],
                       device Three *out [[buffer(4)]], uint e [[thread_position_in_grid]]) {
    device const Tet &t = tet[e];
    Firm q = firm[e];
    float3 a = p[t.a].xyz, b = p[t.b].xyz - a, c = p[t.c].xyz - a, d = p[t.d].xyz - a, gb = t.gb, gc = t.gc, gd = t.gd,
           f0 = q.f0, f1 = q.f1, f2 = q.f2;
    float3 d0 = b * gb.x + c * gc.x + d * gd.x, d1 = b * gb.y + c * gc.y + d * gd.y,
           d2 = b * gb.z + c * gc.z + d * gd.z, c0 = cross(f1, f2), c1 = cross(f2, f0), c2 = cross(f0, f1);
    float grow = q.lam * (dot(c0, d0) + dot(c1, d1) + dot(c2, d2));
    float3 o0 = q.mu * d0 + grow * c0 + q.c * (cross(d1, f2) + cross(f1, d2)),
           o1 = q.mu * d1 + grow * c1 + q.c * (cross(d2, f0) + cross(f2, d0)),
           o2 = q.mu * d2 + grow * c2 + q.c * (cross(d0, f1) + cross(f0, d1));
    if (q.damp > 0) {
        float3x3 F(f0, f1, f2), E = transpose(F) * float3x3(d0, d1, d2);
        E = q.damp * (F * (E + transpose(E)));
        o0 += E[0];
        o1 += E[1];
        o2 += E[2];
    }
    out[e] = {packed_float3(o0), packed_float3(o1), packed_float3(o2)};
}
kernel void flow_rope(constant Step &s [[buffer(0)]], device const float4 *p [[buffer(1)]],
                      device const Spring *spring [[buffer(2)]], device const Pull *rope [[buffer(3)]],
                      device packed_float3 *out [[buffer(4)]], uint e [[thread_position_in_grid]]) {
    float3 d = p[spring[e].b].xyz - p[spring[e].a].xyz, n = rope[e].n;
    out[e] = packed_float3(rope[e].side * d + (rope[e].k - rope[e].side) * dot(n, d) * n);
}
kernel void flow_arch(constant Step &s [[buffer(0)]], device const float4 *p [[buffer(1)]],
                      device const Arch *arch [[buffer(2)]], device packed_float3 *out [[buffer(3)]],
                      device const float4 *x [[buffer(4)]], uint e [[thread_position_in_grid]]) {
    Arch q = arch[e];
    if (q.rest > 0) {
        float3 n, d = p[q.a].xyz - 2 * p[q.b].xyz + p[q.c].xyz;
        float side = sideways(q, x, n);
        out[e] = packed_float3(q.stiff * ((side + q.damp / s.dt) * d + (1 - side) * dot(n, d) * n));
        return;
    }
    out[e] = packed_float3(q.stiff * (1 + q.damp / s.dt) * (p[q.a].xyz - 2 * p[q.b].xyz + p[q.c].xyz));
}
kernel void flow_hits(constant Step &s [[buffer(0)]], device const float4 *p [[buffer(1)]],
                      device const Tri *tri [[buffer(2)]], device const uint2 *edge [[buffer(3)]],
                      device const uint *hits [[buffer(4)]], device const Hit *hit [[buffer(5)]],
                      device packed_float3 *out [[buffer(6)]], device const uint *hit_list [[buffer(7)]],
                      device const uint *hit_args [[buffer(8)]], uint idx [[thread_position_in_grid]]) {
    if (idx >= hit_args[3]) return;
    uint me = hit_list[idx];
    uint hc = hits[me];
    Part a = part(me, s, edge, tri);
    for (uint k = 0; k < hc; k++) {
        Hit h = hit[me * SLOTS + k];
        Part o = met(a, h.other, tri);
        float3 d = mix3(three(h.p), a.v, p), n = h.n;
        if (o.v.x < s.verts) d -= mix3(three(h.o), o.v, p);
        out[me * SLOTS + k] = packed_float3(h.rub * d + (h.k - h.rub) * dot(n, d) * n);
    }
}
// Fuses add_up(q, some) directly into multiply (256 threads per threadgroup) and skips contacts via has_hit.
kernel void multiply(constant Step &s [[buffer(0)]], device const float4 *x [[buffer(1)]],
                     device const float4 *p [[buffer(2)]], device float4 *q [[buffer(3)]],
                     device const uint *first [[buffer(4)]], device const uint *uses [[buffer(5)]],
                     device const float4 *skin_uv [[buffer(6)]], device const Two *cloth [[buffer(7)]],
                     device const Bent *bent [[buffer(8)]], device const float *folds [[buffer(9)]],
                     device const Tet *tet [[buffer(10)]], device const Three *solid [[buffer(11)]],
                     device const packed_float3 *rope [[buffer(12)]], device const packed_float3 *arch [[buffer(13)]],
                     device const uint *part_first [[buffer(14)]], device const uint *parts [[buffer(15)]],
                     device const uint *hits [[buffer(16)]], device const Hit *hit [[buffer(17)]],
                     device const packed_float3 *touch [[buffer(18)]], device float *some [[buffer(19)]],
                     device const uchar *has_hit [[buffer(20)]], uint g [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     threadgroup float *part [[threadgroup(0)]]) {
    uint i = g * 256 + tid;
    float dot_pq = 0.0f;
    if (i < s.verts) {
        float mw = x[i].w;
        if (mw == 0) {
            q[i] = 0;
        } else {
            float3 pi = p[i].xyz;
            float3 f = mw / (s.dt * s.dt) * pi;
            uint u_end = first[i + 1];
            for (uint k = first[i]; k < u_end; k++) {
                uint use = uses[k], kind = use >> 29, corner = use >> 27 & 3, e = use & 0x7ffffff;
                if (kind == 0) {
                    float4 uv = skin_uv[e];
                    float2 u = uv.xy, v = uv.zw, b = corner == 0 ? -(u + v) : corner == 1 ? u : v;
                    f += float3(cloth[e].a) * b.x + float3(cloth[e].b) * b.y;
                } else if (kind == 1)
                    f += folds[e] * float3(bent[e].g[corner]);
                else if (kind == 2) {
                    float3 gb = tet[e].gb, gc = tet[e].gc, gd = tet[e].gd,
                           gv = corner == 0   ? -(gb + gc + gd)
                                : corner == 1 ? gb
                                : corner == 2 ? gc
                                              : gd;
                    f += float3(solid[e].a) * gv.x + float3(solid[e].b) * gv.y + float3(solid[e].c) * gv.z;
                } else if (kind == 3)
                    f += (corner ? 1 : -1) * float3(rope[e]);
                else
                    f += (corner == 1 ? -2 : 1) * float3(arch[e]);
            }
            if (has_hit[i]) {
                EACH_PART (i) {
                    uint hc = hits[me];
                    for (uint k = 0; k < hc; k++)
                        f += at(three(hit[me * SLOTS + k].p), corner_of) * float3(touch[me * SLOTS + k]);
                }
            }
            dot_pq = dot(f, pi);
            q[i] = float4(f, dot_pq);
        }
    }
    part[sg] = simd_sum(dot_pq);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint j = 0; j < 8; j++) total += part[j];
        some[g] = total;
    }
}

// ---- Conjugate gradients. `course`: what is left before each round of the last solve of a step, over the steps of a
// frame. k: r.z, step, blend, r.z at the start, whether it broke down. Looks at the bits, since a comparison may be
// compiled as if there were no such numbers.
static bool unreal(float v) { return (as_type<uint>(v) & 0x7f800000) == 0x7f800000; }
kernel void set_step(constant Step &s [[buffer(0)]], device const float *some [[buffer(1)]],
                     device float *k [[buffer(2)]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], threadgroup float *part [[threadgroup(0)]]) {
    uint chunks = (s.verts + 255) / 256;
    float sum = 0.0f;
    for (uint i = tid; i < chunks; i += 256) sum += some[i];
    part[sg] = simd_sum(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        for (uint j = 0; j < 8; j++) t += part[j];
        k[1] = t > 0 && k[0] > 0 ? k[0] / t : 0;
        // No step although something is left to solve: the stiffness or what eases it is not positive any more.
        if (k[1] == 0 && abs(k[0]) > 1e-12f * k[3]) k[4] = 1;
    }
}
kernel void set_blend(constant Step &s [[buffer(0)]], device const float *some [[buffer(1)]],
                      device float *k [[buffer(2)]], device float *course [[buffer(3)]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      threadgroup float *part [[threadgroup(0)]]) {
    uint chunks = (s.verts + 255) / 256;
    float sum = 0.0f;
    for (uint i = tid; i < chunks; i += 256) sum += some[i];
    part[sg] = simd_sum(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        for (uint j = 0; j < 8; j++) t += part[j];
        if (s.level_count) course[s.level_to] += t;
        k[2] = s.level_from == 0 && k[0] > 0 ? t / k[0] : 0;
        k[0] = t;
        if (s.level_from) {
            k[3] = t;
            k[4] = 0;
        }
    }
}
// Fuses `ease` (when s.level_from != 0) + coalesced level 0 & level 1 coarsening in one 64-thread threadgroup.
kernel void ease_coarsen(constant Step &s [[buffer(0)]], device const float *k [[buffer(1)]],
                         device float4 *go [[buffer(2)]], device float4 *rest [[buffer(3)]],
                         device const float4 *p [[buffer(4)]], device const float4 *q [[buffer(5)]],
                         device float4 *left [[buffer(6)]], uint g [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], threadgroup float4 *tmp [[threadgroup(0)]]) {
    uint idx = g * 64 + tid;
    float3 r = 0.0f;
    if (idx < s.verts) {
        if (s.level_from) {
            float alpha = k[1];
            go[idx] += alpha * p[idx];
            r = rest[idx].xyz - alpha * q[idx].xyz;
            rest[idx].xyz = r;
        } else {
            r = rest[idx].xyz;
        }
    }
    if (s.level_count == 0) return;
    tmp[tid] = float4(r, 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8) {
        uint g8 = g * 8 + tid;
        if (g8 < (s.verts + 7) / 8) {
            float3 s8 = tmp[tid * 8].xyz + tmp[tid * 8 + 1].xyz + tmp[tid * 8 + 2].xyz + tmp[tid * 8 + 3].xyz +
                        tmp[tid * 8 + 4].xyz + tmp[tid * 8 + 5].xyz + tmp[tid * 8 + 6].xyz + tmp[tid * 8 + 7].xyz;
            left[s.tops[0] + g8] = float4(s8, 0.0f);
            tmp[64 + tid] = float4(s8, 0.0f);
        } else {
            tmp[64 + tid] = float4(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0 && s.level_count >= 2 && g < (s.verts + 63) / 64) {
        float3 s64 = tmp[64].xyz + tmp[65].xyz + tmp[66].xyz + tmp[67].xyz + tmp[68].xyz + tmp[69].xyz + tmp[70].xyz +
                     tmp[71].xyz;
        left[s.tops[1] + g] = float4(s64, 0.0f);
    }
}
// Remaining coarsening levels (l = 2..levels-1) in one 256-thread launch.
kernel void coarsen_top(constant Step &s [[buffer(0)]], device float4 *left [[buffer(1)]],
                        uint tid [[thread_index_in_threadgroup]]) {
    for (uint l = 2; l < s.level_count; l++) {
        uint prev_off = s.tops[l - 1];
        uint prev_cnt = uint((ulong(s.verts) + (1ul << (3 * l)) - 1ul) >> (3 * l));
        uint cur_off = s.tops[l];
        uint cur_cnt = (prev_cnt + 7) / 8;
        for (uint g = tid; g < cur_cnt; g += 256) {
            float3 sum = 0.0f;
            uint end = min(g * 8 + 8, prev_cnt);
            for (uint k = g * 8; k < end; k++) sum += left[prev_off + k].xyz;
            left[cur_off + g] = float4(sum, 0.0f);
        }
        if (l + 1 < s.level_count) threadgroup_barrier(mem_flags::mem_device);
    }
}
// Fuses add_up(z, some) directly into relax (256 threads per threadgroup) and hoists coarse matvec to TG memory (8x fewer loads).
kernel void relax(constant Step &s [[buffer(0)]], device const float4 *x [[buffer(1)]],
                  device const float4 *rest [[buffer(2)]], device const Six *own [[buffer(3)]],
                  device const float4 *left [[buffer(4)]], device const Six *groups [[buffer(5)]],
                  device float4 *z [[buffer(6)]], device float *some [[buffer(7)]],
                  uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]], threadgroup float *part [[threadgroup(0)]]) {
    threadgroup float3 coarse[32];
    if (tid < 32) {
        uint base_i = g * 256 + tid * 8;
        float3 cs = 0.0f;
        if (base_i < s.verts) {
            for (uint l = 0; l < s.level_count; l++) {
                uint gi = s.tops[l] + (base_i >> (3 * l + 3));
                cs += times(groups[gi], left[gi].xyz);
            }
        }
        coarse[tid] = cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint i = g * 256 + tid;
    float dot_tr = 0.0f;
    if (i < s.verts) {
        if (x[i].w == 0) {
            z[i] = 0;
        } else {
            float3 r = rest[i].xyz, t = times(own[i], r) + coarse[tid >> 3];
            dot_tr = dot(t, r);
            z[i] = float4(t, dot_tr);
        }
    }
    part[sg] = simd_sum(dot_tr);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint j = 0; j < 8; j++) total += part[j];
        some[g] = total;
    }
}
kernel void aim_on(constant Step &s [[buffer(0)]], device const float *k [[buffer(1)]],
                   device const float4 *z [[buffer(2)]], device float4 *p [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
    p[i] = float4(z[i].xyz + k[2] * p[i].xyz, 0);
}
// Where most is left, among 256 points each; the lower number wins a tie. Parallelized across 256 threads.
struct Peak {
    float most;
    uint point;
};
kernel void peak(constant Step &s [[buffer(0)]], device const float4 *z [[buffer(1)]], device Peak *peaks [[buffer(2)]],
                 uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                 threadgroup Peak *tmp [[threadgroup(0)]]) {
    uint i = g * 256 + tid;
    float v = i < s.verts ? z[i].w : 0.0f;
    tmp[tid] = v > 0.0f ? Peak{v, i} : Peak{0.0f, 0xffffffffu};
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            Peak a = tmp[tid], b = tmp[tid + stride];
            if (b.most > a.most || (b.most == a.most && b.point < a.point)) tmp[tid] = b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) peaks[g] = tmp[0];
}
// What the rounds left over: r.z is twice the energy still to win. Parallelized across 256 threads.
kernel void tell(constant Step &s [[buffer(0)]], device const float *some [[buffer(1)]],
                 device const float *k [[buffer(2)]], device float *told [[buffer(3)]],
                 device atomic_uint *tally [[buffer(4)]], device float *course [[buffer(5)]],
                 device const Peak *peaks [[buffer(6)]], device Peak *worst [[buffer(7)]],
                 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                 threadgroup Peak *ptmp [[threadgroup(0)]]) {
    uint chunks = (s.verts + 255) / 256;
    float sum = 0.0f;
    Peak best = {0.0f, 0xffffffffu};
    for (uint i = tid; i < chunks; i += 256) {
        sum += some[i];
        if (!s.level_from) {
            Peak p = peaks[i];
            if (p.most > best.most || (p.most == best.most && p.point < best.point)) best = p;
        }
    }
    float sg_sum = simd_sum(sum);
    ptmp[tid] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!s.level_from) {
        for (uint stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                Peak a = ptmp[tid], b = ptmp[tid + stride];
                if (b.most > a.most || (b.most == a.most && b.point < a.point)) ptmp[tid] = b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    // Store the 8 simd sums into ptmp[1..8] after peak reduction is done (ptmp[0] holds final best).
    if ((tid & 31) == 0) ptmp[1 + sg].most = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        for (uint j = 0; j < 8; j++) t += ptmp[1 + j].most;
        if (unreal(t) || unreal(k[0]) || unreal(k[1]) || unreal(k[3])) {
            atomic_fetch_add_explicit(tally + 1, 1, memory_order_relaxed);
            return;
        }
        if (k[4] > 0) atomic_fetch_add_explicit(tally, 1, memory_order_relaxed);
        if (s.level_from) {
            if (s.substep == 0) told[2] += k[3];
            if (s.level_count) told[3] += t;
            return;
        }
        told[0] += k[3];
        told[1] += t;
        course[s.level_to] += t;
        Peak w = ptmp[0];
        if (w.most > worst->most) *worst = w;
    }
}
// What the point with most left over lies against when the frame ends, into the second of `worst`: scenery before soft
// things. Asked here: fetching all contacts for it would cost more than all else that is told.
kernel void against(constant Step &s [[buffer(0)]], device const uint *part_first [[buffer(1)]],
                    device const uint *parts [[buffer(2)]], device const uint *hits [[buffer(3)]],
                    device const Hit *hit [[buffer(4)]], device const Tri *tri [[buffer(5)]],
                    device Peak *worst [[buffer(6)]], uint g [[thread_position_in_grid]]) {
    uint found = 0xffffffff, i = worst->point;
    if (worst->most > 0)
        for (uint j = part_first[i]; j <= part_first[i + 1]; j++) {
            uint me = j < part_first[i + 1] ? parts[j] & 0x3fffffff : i;
            for (uint k = 0; k < hits[me]; k++) {
                uint o = hit[me * SLOTS + k].other, v = me >= s.verts + s.edges ? o : tri[o >> 2].a;
                if (found == 0xffffffff || (found < s.verts && v >= s.verts)) found = v;
            }
        }
    worst[1].point = found;
}
kernel void step_on(constant Step &s [[buffer(0)]], device float4 *x [[buffer(1)]],
                    device const float4 *go [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (x[i].w > 0 && all(isfinite(go[i].xyz))) x[i].xyz += go[i].xyz;
}

// What is bent further than it springs back from stays bent by the rest, at once or little by little. A fold that runs
// askew to the triangles is shared by several edges, each a little: so how sharp it is, is asked of the triangles on
// both sides, all their edges together.
kernel void crease_open(constant Step &s [[buffer(0)]], device const float4 *x [[buffer(1)]],
                        device const Hinge *hinge [[buffer(2)]], device float *open [[buffer(3)]],
                        uint e [[thread_position_in_grid]]) {
    Hinge q = hinge[e];
    float3 a = x[q.a].xyz, b = x[q.b].xyz, c = x[q.c].xyz, d = x[q.d].xyz, ed = b - a, n1 = cross(c - a, c - b),
           n2 = cross(d - b, d - a);
    float l = length(ed);
    open[e] = 0;
    if (l < 1e-9f || dot(n1, n1) < 1e-20f || dot(n2, n2) < 1e-20f) return;
    float o = atan2(dot(cross(n1, n2), ed) / l, dot(n1, n2)) - q.rest;
    open[e] = o - 2 * M_PI_F * round(o / (2 * M_PI_F));
}
// How a triangle is bent, 1/m, as a symmetric matrix (xx, yy, xy) in its own plane: over its edges, angle times
// gradient of the corner across, squared, over the length of that. `across`: the folds, by corner.
kernel void crease_curl(constant Step &s [[buffer(0)]], device const Skin *skin [[buffer(1)]],
                        device const uint *across [[buffer(2)]], device const float *open [[buffer(3)]],
                        device packed_float3 *curl [[buffer(4)]], uint t [[thread_position_in_grid]]) {
    float2 u = skin[t].u, v = skin[t].v;
    float3 bent = 0;
    for (uint k = 0; k < 3; k++) {
        uint e = across[3 * t + k];
        float2 g = k == 0 ? -(u + v) : k == 1 ? u : v;
        float l = length(g);
        if (e != 0xffffffff && l > 0) bent += open[e] / l * float3(g.x * g.x, g.y * g.y, g.x * g.y);
    }
    curl[t] = packed_float3(bent);
}
// The same seen from an edge: across it, along it, and both.
static float3 from_edge(uint side, device const Skin *skin, device const packed_float3 *curl) {
    uint t = side >> 2, k = side & 3;
    float2 u = skin[t].u, v = skin[t].v, n = k == 0 ? -(u + v) : k == 1 ? u : v;
    n /= max(length(n), 1e-20f);
    float3 c = curl[t];
    float xy = 2 * n.x * n.y * c.z;
    return float3(n.x * n.x * c.x + n.y * n.y * c.y + xy, n.y * n.y * c.x + n.x * n.x * c.y - xy,
                  n.x * n.y * (c.y - c.x) + (n.x * n.x - n.y * n.y) * c.z);
}
kernel void crease_folds(constant Step &s [[buffer(0)]], device Hinge *hinge [[buffer(1)]],
                         device const Crease *crease [[buffer(2)]], device const float *open [[buffer(3)]],
                         device const packed_float3 *curl [[buffer(4)]], device const Skin *skin [[buffer(5)]],
                         uint e [[thread_position_in_grid]]) {
    Crease c = crease[e];
    if (!(c.limit > 0)) return;
    float3 b = 0.5f * (from_edge(c.t1, skin, curl) + from_edge(c.t2, skin, curl));
    float sharp = sqrt(b.x * b.x + b.y * b.y + 2 * b.z * b.z);
    if (sharp > c.limit)
        hinge[e].rest =
            clamp(hinge[e].rest + open[e] * (1 - c.limit / sharp) * s.dt / (s.dt + c.time), -M_PI_F, M_PI_F);
}
// Before a frame what stays bent is put by (`level_from` 0), and taken back should the frame be done over.
kernel void creases_kept(constant Step &s [[buffer(0)]], device Hinge *hinge [[buffer(1)]],
                         device Arch *arch [[buffer(2)]], device float *kept [[buffer(3)]],
                         uint e [[thread_position_in_grid]]) {
    if (e < s.level_count) {
        if (s.level_from)
            hinge[e].rest = kept[e];
        else
            kept[e] = hinge[e].rest;
    } else {
        uint a = e - s.level_count;
        if (s.level_from)
            arch[a].rest = kept[e];
        else
            kept[e] = arch[a].rest;
    }
}
kernel void crease_rope(constant Step &s [[buffer(0)]], device const float4 *x [[buffer(1)]],
                        device Arch *arch [[buffer(2)]], device const Crease *crease [[buffer(3)]],
                        uint e [[thread_position_in_grid]]) {
    Crease c = crease[e];
    if (!(c.limit > 0)) return;
    Arch q = arch[e];
    float open = length(x[q.a].xyz - 2 * x[q.b].xyz + x[q.c].xyz) - q.rest, over = abs(open) - c.limit;
    if (over > 0) arch[e].rest = max(0.0f, q.rest + (open < 0 ? -over : over) * s.dt / (s.dt + c.time));
}

kernel void settle(constant Step &s [[buffer(0)]], device const float4 *x [[buffer(1)]],
                   device const float4 *x0 [[buffer(2)]], device float4 *vel [[buffer(3)]],
                   device float4 *gain [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (x[i].w == 0) return;
    float4 was = vel[i];
    vel[i] = float4((x[i].xyz - x0[i].xyz) / s.dt * s.keep, 0);
    gain[i] = (vel[i] - was) / s.dt;
}

// Edges that pass through triangles: none, if all went well.
kernel void crossings(constant Step &s [[buffer(0)]], device const float4 *x [[buffer(1)]],
                      device const Tri *tri [[buffer(2)]], device const uint *leaf [[buffer(3)]],
                      device const Box *box [[buffer(4)]], device const uint2 *edge [[buffer(5)]],
                      device atomic_uint *bad [[buffer(6)]], device const uint *edge_order [[buffer(7)]],
                      uint idx [[thread_position_in_grid]]) {
    uint i = idx < s.edges ? edge_order[idx] : idx;
    uint2 ends = edge[i] & 0x7fffffff;
    float3 a = x[ends.x].xyz, b = x[ends.y].xyz, lo = min(a, b), hi = max(a, b), d = b - a;
    float least = 1e-4f * length(d), eps = s.level_from ? -1e-4f : 1e-4f;
    uint stack[48], top = 0;
    {
        uint root_lv = s.levels - 1;
        Box c = box[s.tops[root_lv]];
        if (!any(lo > float3(c.hi)) && !any(hi < float3(c.lo))) stack[top++] = root_lv << 28;
    }
    while (top) {
        uint at = stack[--top], level = at >> 28, q = at & 0xfffffff;
        uint q_start, q_end;
        if (level > 1) {
            uint size = s.tops[level] - s.tops[level - 1];
            uint child_base = s.tops[level - 1];
            for (uint k = q * WIDE; k < min((q + 1) * WIDE, size) && top < 48; k++) {
                Box c = box[child_base + k];
                if (any(lo > float3(c.hi)) || any(hi < float3(c.lo))) continue;
                stack[top++] = (level - 1) << 28 | k;
            }
            continue;
        } else if (level == 1) {
            q_start = q * WIDE;
            q_end = min((q + 1) * WIDE, s.leaves);
        } else {
            q_start = q;
            q_end = q + 1;
        }
        for (uint ql = q_start; ql < q_end; ql++) {
            if (level == 1) {
                Box c = box[ql];
                if (any(lo > float3(c.hi)) || any(hi < float3(c.lo))) continue;
            }
            Tri t = tri[leaf[ql]];
            if (t.flags & 64 || (ends.x >= s.verts && t.a >= s.verts) || any(uint3(t.a, t.b, t.c) == ends.x) ||
                any(uint3(t.a, t.b, t.c) == ends.y))
                continue;
            float3 o = x[t.a].xyz, e1 = x[t.b].xyz - o, e2 = x[t.c].xyz - o;
            float3 n = unit(cross(e1, e2));
            // Lying in the same plane is not passing through, unless it must be ruled out for certain (`level_from`).
            float da = dot(a - o, n), db = dot(b - o, n);
            if (s.level_from ? da * db > 0 : (da * db >= 0 || min(abs(da), abs(db)) < least)) continue;
            float3 pv = cross(d, e2);
            float det = dot(e1, pv);
            float3 tv = a - o;
            float u = dot(tv, pv) / det;
            float3 qv = cross(tv, e1);
            float v = dot(d, qv) / det, w = dot(e2, qv) / det;
            if (u > eps && v > eps && u + v < 1 - eps && w > eps && w < 1 - eps)
                atomic_fetch_add_explicit(bad, 1, memory_order_relaxed);
        }
    }
}
kernel void zero(constant Step &s [[buffer(0)]], device uint *x [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    x[0] = x[2] = x[3] = 0;
}
// Clear per-frame accumulators on the GPU so CPU never writes managed stat buffers between frames.
kernel void clear_frame(constant Step &s [[buffer(0)]], device uint *tally [[buffer(1)]],
                        device float *told [[buffer(2)]], device float *course [[buffer(3)]],
                        device uint *worst [[buffer(4)]], device uint *lost [[buffer(5)]],
                        device uint *held [[buffer(6)]], device uint *bad [[buffer(7)]],
                        device uint *folded [[buffer(8)]], device uint *again [[buffer(9)]],
                        uint tid [[thread_index_in_threadgroup]]) {
    for (uint i = tid; i < s.level_count; i += 256) course[i] = 0.0f;
    if (tid < 4) {
        tally[tid] = 0;
        told[tid] = 0.0f;
        worst[tid] = 0;
    }
    if (tid == 0) {
        lost[0] = 0;
        held[0] = 0;
        bad[0] = 0;
        folded[1] = 0;
        again[1] = 0;
    }
}
