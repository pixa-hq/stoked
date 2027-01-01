// Rigid convex pieces. Pieces glued together move as one body, a cluster, named after its first piece.
// Clusters are moved by Augmented Vertex Block Descent (Giles, Diaz, Yuksel 2025). The unknown of each is its
// movement within the step: a shift and a turn, both small. What the glue carries inside a cluster is a separate,
// elastic problem, solved by conjugate gradients; where it carries too much, the cluster cracks.
#include <metal_stdlib>
using namespace metal;
// As NVIDIA reckons. Metal is told to be fast by default and then puts sums in another order: tall towers drift, cloth creeps.
#pragma METAL fp math_mode(safe)

struct Step {
    uint bodies, bigs, bonds, table, pairs, colors;
    float dt, cell, alpha, gamma, beta, stiffest, keep, friction;
    packed_float3 gravity;
    uint breaking, step;
    float tough;
};
struct Shape {
    uint point, face, edge, loop;
    uint counts;
    float radius;
}; // counts: points | faces << 8 | edges << 16
struct Pose {
    float4 p, q;
}; // p.w: free
struct Motion {
    float4 v, w;
};
struct Move {
    float4 x, r;
};
struct Box {
    packed_float3 lo;
    uint id;
    packed_float3 hi;
    float pad;
};
struct Head {
    uint a, b, pa, pb;
    packed_float3 n;
    uint count;
    float most;
}; // clusters, then pieces; n from b to a; most force per point before the weaker piece crushes
struct Touch {
    packed_float3 ra;
    float kn;
    packed_float3 rb;
    float kt;
    packed_float3 l;
    float c;
}; // l: force found so far
struct Link {
    uint item, other;
}; // item: contact group or bond, times two, plus one on the b side
struct Glue {
    uint a, b;
    float area, stiff;
    packed_float3 la;
    float strength;
    packed_float3 lb;
    float shear;
    packed_float3 n;
    float press;
}; // `press`: one over the pressure it bears; arms from each piece's center, in cluster axes
struct Mass {
    float4 d, o;
}; // about the center, in cluster axes: xx yy zz mass; xy xz yz
struct Fit {
    uint other;
    float deep;
}; // a pair that shared space from the start may go on doing so, but never deeper than since
struct Broke {
    uint bond;
    packed_float3 p, v;
    float area;
};
struct Stats {
    atomic_uint pairs, lost, clashes, broke, touching, colors;
};

constant uint FIXED = 1u << 31, SLOTS = 48, COLORS = 32;

static float3 turn(float4 q, float3 v) {
    float3 t = 2 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}
static float3 unturn(float4 q, float3 v) { return turn(float4(-q.xyz, q.w), v); }
static float4 mul(float4 a, float4 b) {
    return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}
static float3x3 frame(float4 q) {
    return float3x3(turn(q, float3(1, 0, 0)), turn(q, float3(0, 1, 0)), turn(q, float3(0, 0, 1)));
}
static float3x3 skew(float3 r) { return float3x3(float3(0, r.z, -r.y), float3(-r.z, 0, r.x), float3(r.y, -r.x, 0)); }
static uint place(int3 c, uint table) {
    uint3 u = uint3(c) * uint3(73856093, 19349663, 83492791);
    uint h = u.x ^ u.y ^ u.z;
    h ^= h >> 15;
    return (h * 0x9E3779B1u >> 7) & (table - 1);
}

// ---- Counting tools (256-thread SIMD-parallel prefix scan).
kernel void zero(device uint *x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] = 0; }
kernel void scan_up(constant uint &n [[buffer(0)]], device const uint *x [[buffer(1)]], device uint *sum [[buffer(2)]],
                    uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    threadgroup uint part[32];
    uint i = g * 256 + t;
    uint s = simd_sum(i < n ? x[i] : 0u);
    if (simd_is_first()) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        uint all = 0;
        for (uint k = 0; k < sgs; k++) all += part[k];
        sum[g] = all;
    }
}
kernel void scan_down(constant uint &n [[buffer(0)]], constant uint &top [[buffer(1)]], device uint *x [[buffer(2)]],
                      device const uint *sum [[buffer(3)]], uint g [[threadgroup_position_in_grid]],
                      uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint part[32];
    uint i = g * 256 + t, own = i < n ? x[i] : 0u;
    uint before = simd_prefix_exclusive_sum(own), all = simd_sum(own);
    if (simd_is_first()) part[sg] = all;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < n) {
        uint base = top ? 0u : sum[g];
        for (uint k = 0; k < sg; k++) base += part[k];
        x[i] = base + before;
    }
}

// ---- Who might touch whom.
kernel void bound(constant Step &s [[buffer(0)]], device const Pose *pose [[buffer(1)]],
                  device const Motion *motion [[buffer(2)]], device const Shape *shape [[buffer(3)]],
                  device const packed_float3 *points [[buffer(4)]], device Box *box [[buffer(5)]],
                  device atomic_uint *count [[buffer(6)]], device uint *cell [[buffer(7)]],
                  uint i [[thread_position_in_grid]]) {
    Shape h = shape[i];
    float3x3 R = frame(pose[i].q);
    float3 p = pose[i].p.xyz, lo = INFINITY, hi = -INFINITY;
    for (uint k = 0; k < (h.counts & 255); k++) {
        float3 x = R * float3(points[h.point + k]);
        lo = min(lo, x);
        hi = max(hi, x);
    }
    float3 v = motion[i].v.xyz * s.dt;
    float extra = length(motion[i].w.xyz) * s.dt * h.radius + 0.01 * min(h.radius, 1.0);
    box[i].lo = p + lo + min(v, 0.0f) - extra;
    box[i].hi = p + hi + max(v, 0.0f) + extra;
    box[i].id = i;
    if (i < s.bigs) {
        cell[i] = ~0u;
        return;
    }
    uint c = place(int3(floor((float3(box[i].lo) + float3(box[i].hi)) * 0.5 / s.cell)), s.table);
    cell[i] = c;
    atomic_fetch_add_explicit(&count[c], 1, memory_order_relaxed);
}
kernel void settle(constant Step &s [[buffer(0)]], device const Box *box [[buffer(1)]],
                   device Box *sorted [[buffer(2)]], device const uint *start [[buffer(3)]],
                   device atomic_uint *used [[buffer(4)]], device const uint *cell [[buffer(5)]],
                   uint i [[thread_position_in_grid]]) {
    if (i < s.bigs) return;
    sorted[start[cell[i]] + atomic_fetch_add_explicit(&used[cell[i]], 1, memory_order_relaxed)] = box[i];
}
static bool meet(Box a, Box b) { return all(float3(a.lo) <= float3(b.hi)) && all(float3(b.lo) <= float3(a.hi)); }
// Hands every body that body i might touch to `take`, each once, in no fixed order.
template <typename F>
static void around(constant Step &s, uint i, device const Box *box, device const Box *sorted, device const uint *start,
                   device const Mass *mass, device const uint *owner, F take) {
    Box me = box[i];
    uint mine = owner[i];
    bool fixed = mass[mine].d.w == 0;
    auto offer = [&](Box b) {
        if (!meet(me, b)) return;
        uint o = owner[b.id];
        if (o == mine || (fixed && mass[o].d.w == 0)) return;
        take(b.id);
    };
    for (uint j = i < s.bigs ? i + 1 : 0; j < s.bigs; j++) offer(box[j]);
    if (i < s.bigs) return;
    // No body here is wider than a cell, so centers of those that touch lie within half a cell of my box.
    int3 lo = int3(floor((float3(me.lo) - 0.5 * s.cell) / s.cell)),
         hi = int3(floor((float3(me.hi) + 0.5 * s.cell) / s.cell));
    for (int z = lo.z; z <= hi.z; z++)
        for (int y = lo.y; y <= hi.y; y++)
            for (int x = lo.x; x <= hi.x; x++) {
                uint c = place(int3(x, y, z), s.table);
                for (uint k = start[c]; k < start[c + 1]; k++) {
                    Box b = sorted[k];
                    if (b.id <= i) continue;
                    // Different cells may share a place in the table.
                    if (any(int3(floor((float3(b.lo) + float3(b.hi)) * 0.5 / s.cell)) != int3(x, y, z))) continue;
                    offer(b);
                }
            }
}
kernel void find(constant Step &s [[buffer(0)]], device const Box *box [[buffer(1)]],
                 device const Box *sorted [[buffer(2)]], device const uint *start [[buffer(3)]],
                 device uint *slots [[buffer(4)]], device uint *count [[buffer(5)]],
                 device const Mass *mass [[buffer(6)]], device const uint *owner [[buffer(7)]],
                 device Stats &stats [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    uint got[SLOTS], n = 0;
    // Kept sorted, so the order never depends on which thread filled a cell first. With more than fit, `pack` looks
    // again.
    around(s, i, box, sorted, start, mass, owner, [&](uint id) {
        if (n++ >= SLOTS) return;
        uint k = n - 1;
        while (k > 0 && got[k - 1] > id) {
            got[k] = got[k - 1];
            k--;
        }
        got[k] = id;
    });
    for (uint k = 0; k < min(n, SLOTS); k++) slots[i * SLOTS + k] = got[k];
    count[i] = n;
}
kernel void pack(constant Step &s [[buffer(0)]], device const uint *slots [[buffer(1)]],
                 device const uint *start [[buffer(2)]], device uint2 *pairs [[buffer(3)]],
                 device Stats &stats [[buffer(4)]], device uint *args [[buffer(5)]],
                 device const Box *box [[buffer(6)]], device const Box *sorted [[buffer(7)]],
                 device const uint *cells [[buffer(8)]], device const Mass *mass [[buffer(9)]],
                 device const uint *owner [[buffer(10)]], uint i [[thread_position_in_grid]]) {
    uint a = start[i], n = start[i + 1] - a;
    if (n <= SLOTS) {
        for (uint k = 0; k < n && a + k < s.pairs; k++) pairs[a + k] = uint2(i, slots[i * SLOTS + k]);
    } else if (a < s.pairs) {
        // Lowest numbers first, by insertion; if the whole list is full, the highest numbers go, whatever the order
        // they came in.
        uint room = min(n, s.pairs - a), m = 0;
        around(s, i, box, sorted, cells, mass, owner, [&](uint id) {
            if (m == room) {
                if (pairs[a + m - 1].y <= id) return;
                m--;
            }
            uint k = m++;
            while (k > 0 && pairs[a + k - 1].y > id) {
                pairs[a + k] = pairs[a + k - 1];
                k--;
            }
            pairs[a + k] = uint2(i, id);
        });
    }
    if (i + 1 == s.bodies) {
        uint all = start[s.bodies], kept = min(all, s.pairs);
        atomic_store_explicit(&stats.pairs, kept, memory_order_relaxed);
        if (all > kept) atomic_fetch_add_explicit(&stats.lost, all - kept, memory_order_relaxed);
        args[0] = kept;
        args[1] = (kept + 63) / 64;
        args[2] = 1;
        args[3] = 1;
    }
}

// ---- Where they touch. Separating axes over faces and edges, then clipping.
struct Hull {
    device const packed_float3 *points;
    device const float4 *faces;
    device const uint *spans;
    device const uchar *loops;
    device const uchar4 *edges;
    uint np, nf, ne;
};
static Hull hull(Shape s, device const packed_float3 *points, device const float4 *faces, device const uint *spans,
                 device const uchar *loops, device const uchar4 *edges) {
    return Hull{points + s.point, faces + s.face, spans + s.face,      loops + s.loop,
                edges + s.edge,   s.counts & 255, s.counts >> 8 & 255, s.counts >> 16};
}
// Faces of `a` against the points of `b`; R, t take b's frame to a's. Returns the largest separation.
static float face_gap(Hull a, Hull b, float3x3 R, float3 t, float limit, thread uint &best) {
    float top = -INFINITY;
    for (uint f = 0; f < a.nf; f++) {
        float4 plane = a.faces[f];
        float3 n = plane.xyz * R;
        float low = INFINITY;
        for (uint k = 0; k < b.np; k++) low = min(low, dot(n, float3(b.points[k])));
        float gap = low + dot(plane.xyz, t) - plane.w;
        if (gap > top) {
            top = gap;
            best = f;
            if (gap > limit) return gap;
        }
    }
    return top;
}
kernel void touch(constant Step &s [[buffer(0)]], device const uint2 *pairs [[buffer(1)]],
                  device const Pose *pose [[buffer(2)]], device const Motion *motion [[buffer(3)]],
                  device const Shape *shape [[buffer(4)]], device const packed_float3 *points [[buffer(5)]],
                  device const float4 *faces [[buffer(6)]], device const uint *spans [[buffer(7)]],
                  device const uchar *loops [[buffer(8)]], device const uchar4 *edges [[buffer(9)]],
                  device Head *heads [[buffer(10)]], device Touch *touches [[buffer(11)]],
                  device const Mass *mass [[buffer(12)]], device const uint *old_start [[buffer(13)]],
                  device const Head *old_heads [[buffer(14)]], device const Touch *old_touches [[buffer(15)]],
                  device atomic_uint *degree [[buffer(16)]], constant uint *args [[buffer(17)]],
                  device Stats &stats [[buffer(18)]], device const uint *owner [[buffer(19)]],
                  device const Pose *body [[buffer(20)]], device const uint *fit_start [[buffer(21)]],
                  device Fit *fits [[buffer(22)]], device const float *bears [[buffer(23)]],
                  uint id [[thread_position_in_grid]]) {
    if (id >= args[0]) return;
    uint ia = pairs[id].x, ib = pairs[id].y;
    uint ca = owner[ia], cb = owner[ib];
    heads[id].pa = ia;
    heads[id].pb = ib;
    heads[id].count = 0;
    Hull A = hull(shape[ia], points, faces, spans, loops, edges),
         B = hull(shape[ib], points, faces, spans, loops, edges);
    float3x3 Ra = frame(pose[ia].q), Rb = frame(pose[ib].q), R = transpose(Ra) * Rb;
    float3 d = pose[ib].p.xyz - pose[ia].p.xyz, t = d * Ra;
    float small = min(shape[ia].radius, shape[ib].radius), slop = 0.002 * min(small, 1.0);
    float ahead = s.dt * (length(motion[ia].v.xyz - motion[ib].v.xyz) +
                          length(motion[ia].w.xyz) * min(shape[ia].radius, 2 * small) +
                          length(motion[ib].w.xyz) * min(shape[ib].radius, 2 * small));
    float margin = 2 * slop + ahead;
    uint fit = ~0u;
    float slack = 0;
    for (uint k = fit_start[ia]; k < fit_start[ia + 1]; k++)
        if (fits[k].other == ib) {
            fit = k;
            slack = fits[k].deep;
            fits[k].deep = 0;
            break;
        }
    uint fa = 0, fb = 0;
    float ga = face_gap(A, B, R, t, margin, fa);
    if (ga > margin) return;
    float gb = face_gap(B, A, transpose(R), -(t * R), margin, fb);
    if (gb > margin) return;
    // Edge pairs that form a face of the Minkowski difference, found on the Gauss map.
    float ge = -INFINITY;
    uint ea = 0, eb = 0;
    float3 en = 0;
    for (uint j = 0; j < B.ne; j++) {
        uchar4 y = B.edges[j];
        float3 q0 = R * float3(B.points[y.x]), q1 = R * float3(B.points[y.y]), c = -(R * B.faces[y.z].xyz),
               e = -(R * B.faces[y.w].xyz), dc = q1 - q0;
        for (uint i = 0; i < A.ne; i++) {
            uchar4 x = A.edges[i];
            float3 a = A.faces[x.z].xyz, b = A.faces[x.w].xyz, ba = float3(A.points[x.y]) - float3(A.points[x.x]);
            float cba = dot(c, ba), dba = dot(e, ba);
            if (cba * dba >= 0) continue;
            float adc = dot(a, dc), bdc = dot(b, dc);
            if (adc * bdc >= 0 || cba * bdc <= 0) continue;
            float3 n = cross(ba, dc);
            float l2 = length_squared(n);
            if (l2 < 1e-6 * length_squared(ba) * length_squared(dc)) continue;
            n *= rsqrt(l2);
            float3 p0 = float3(A.points[x.x]);
            if (dot(n, p0) < 0) n = -n;
            float gap = dot(n, q0 + t - p0);
            if (gap > ge) {
                ge = gap;
                ea = i;
                eb = j;
                en = n;
                if (gap > margin) return;
            }
        }
    }
    Head h{ca, cb, ia, ib, 0, 0, 0};
    float3 pa[4], pb[4];
    float gap[4];
    uint n = 0;
    float3 normal; // all in a's frame, relative to a's center; normal from b to a
    float face = max(ga, gb);
    if (ge > face + 0.1 * slop + 0.02 * abs(face)) {
        uchar4 x = A.edges[ea], y = B.edges[eb];
        float3 p0 = float3(A.points[x.x]), u = float3(A.points[x.y]) - p0, q0 = R * float3(B.points[y.x]) + t,
               v = R * float3(B.points[y.y]) + t - q0, w = p0 - q0;
        float uu = dot(u, u), uv = dot(u, v), vv = dot(v, v), uw = dot(u, w), vw = dot(v, w), k = uu * vv - uv * uv;
        float m = clamp((uv * vw - vv * uw) / k, 0.0f, 1.0f), l = clamp((uv * m + vw) / vv, 0.0f, 1.0f);
        pa[0] = p0 + u * m;
        pb[0] = q0 + v * l;
        gap[0] = ge;
        normal = -en;
        n = 1;
    } else {
        // The reference face is a's unless b's is clearly better, so the choice does not flicker.
        bool flip = gb > ga + 0.1 * slop + 0.02 * abs(ga);
        Hull P = flip ? B : A, Q = flip ? A : B;
        float3x3 M = flip ? transpose(R) : R;
        float3 o = flip ? -(t * R) : t; // q's frame to p's
        uint f = flip ? fb : fa;
        float4 plane = P.faces[f];
        float3 into = plane.xyz * M;
        uint g = 0;
        float least = INFINITY;
        for (uint k = 0; k < Q.nf; k++) {
            float c = dot(into, Q.faces[k].xyz);
            if (c < least) {
                least = c;
                g = k;
            }
        }
        float3 poly[2][40];
        uint m = Q.spans[g] >> 16, from = Q.spans[g] & 0xffff, now = 0;
        m = min(m, 32u);
        for (uint k = 0; k < m; k++) poly[0][k] = M * float3(Q.points[Q.loops[from + k]]) + o;
        uint pn = P.spans[f] >> 16, pf = P.spans[f] & 0xffff;
        for (uint k = 0; k < pn && m > 0; k++) {
            float3 a = float3(P.points[P.loops[pf + k]]), b = float3(P.points[P.loops[pf + (k + 1) % pn]]),
                   side = cross(b - a, plane.xyz);
            uint c = 0;
            float3 last = poly[now][m - 1];
            float dl = dot(side, last - a);
            for (uint i = 0; i < m; i++) {
                float3 x = poly[now][i];
                float dx = dot(side, x - a);
                if ((dx < 0) != (dl < 0) && c < 40) poly[1 - now][c++] = last + (x - last) * (dl / (dl - dx));
                if (dx <= 0 && c < 40) poly[1 - now][c++] = x;
                last = x;
                dl = dx;
            }
            m = c;
            now = 1 - now;
        }
        // At most four: the deepest, the farthest from it, and the widest to either side of those two.
        // Compact directly into the inactive poly buffer to save 640 B of per-thread stack.
        float depth[40];
        uint keep = 0, dst = 1 - now;
        for (uint k = 0; k < m; k++) {
            float g = dot(plane.xyz, poly[now][k]) - plane.w;
            if (g <= margin) {
                poly[dst][keep] = poly[now][k];
                depth[keep++] = g;
            }
        }
        if (keep == 0) return;
        uint pick[4];
        uint i0 = 0, i1 = 0, i2 = 0, i3 = 0;
        for (uint k = 1; k < keep; k++)
            if (depth[k] < depth[i0] - 0.1 * slop) i0 = k;
        float3 p_i0 = poly[dst][i0];
        float far = 0;
        for (uint k = 0; k < keep; k++) {
            float r = length_squared(poly[dst][k] - p_i0);
            if (r > far) {
                far = r;
                i1 = k;
            }
        }
        float hi = 0, lo = 0;
        float3 across = cross(plane.xyz, poly[dst][i1] - p_i0);
        for (uint k = 0; k < keep; k++) {
            float r = dot(across, poly[dst][k] - p_i0);
            if (r > hi) {
                hi = r;
                i2 = k;
            }
            if (r < lo) {
                lo = r;
                i3 = k;
            }
        }
        pick[n++] = i0;
        if (far > 0) pick[n++] = i1;
        if (hi > 1e-4 * far) pick[n++] = i2;
        if (lo < -1e-4 * far) pick[n++] = i3;
        for (uint k = 0; k < n; k++) {
            float3 q = poly[dst][pick[k]], p = q - plane.xyz * depth[pick[k]];
            gap[k] = depth[pick[k]];
            if (flip) {
                pa[k] = R * q + t;
                pb[k] = R * p + t;
            } else {
                pa[k] = p;
                pb[k] = q;
            }
        }
        normal = flip ? R * plane.xyz : -plane.xyz;
    }
    if (slack > 0) {
        float low = 0;
        for (uint c = 0; c < n; c++) low = min(low, gap[c]);
        slack = min(slack, -low);
        fits[fit].deep = slack;
    }
    h.count = n;
    h.most = min(bears[ia], bears[ib]) / n;
    h.n = Ra * normal;
    heads[id] = h;
    // What this pair found last step, if it touched then. Pairs are sorted, and always owned by the same body.
    Head was{0, 0, 0, 0, 0, 0, 0};
    float3 oa = pose[ia].p.xyz - body[ca].p.xyz, ob = pose[ib].p.xyz - body[cb].p.xyz; // from cluster to piece center
    uint at = 0;
    uint lo_k = old_start[ia], hi_k = min(old_start[ia + 1], s.pairs);
    if (hi_k - lo_k > 8) {
        while (lo_k < hi_k) {
            uint mid_k = (lo_k + hi_k) >> 1;
            uint pb_k = old_heads[mid_k].pb;
            if (pb_k < ib)
                lo_k = mid_k + 1;
            else if (pb_k > ib)
                hi_k = mid_k;
            else {
                was = old_heads[mid_k];
                at = mid_k * 4;
                break;
            }
        }
    } else {
        for (uint k = lo_k; k < hi_k; k++)
            if (old_heads[k].pb == ib) {
                was = old_heads[k];
                at = k * 4;
                break;
            }
    }
    float ma = mass[ca].d.w, mb = mass[cb].d.w,
          m = ma == 0   ? mb
              : mb == 0 ? ma
                        : ma * mb / (ma + mb),
          k0 = m / (s.dt * s.dt);
    // A push that stopped a whole building must not go on against the splinter that is left of it.
    bool changed = max(mass[ca].o.w, mass[cb].o.w) + 1 >= float(s.step);
    uint used = 0;
    for (uint c = 0; c < n; c++) {
        Touch x;
        x.ra = Ra * pa[c] + oa;
        x.rb = Ra * (pb[c] - t) + ob;
        x.kn = k0;
        x.kt = k0;
        x.l = 0;
        float near = INFINITY;
        uint o = 4;
        for (uint k = 0; k < was.count; k++)
            if (!(used >> k & 1)) {
                float r = length_squared(float3(old_touches[at + k].ra) - float3(x.ra));
                if (r < near) {
                    near = r;
                    o = k;
                }
            }
        if (o < 4 && near < 0.09 * small * small && !changed) {
            used |= 1 << o;
            Touch y = old_touches[at + o];
            x.l = float3(y.l) * s.keep;
            x.kn = clamp(y.kn * s.gamma, k0, k0 * s.stiffest);
            x.kt = clamp(y.kt * s.gamma, k0, k0 * s.stiffest);
        }
        // An open gap may close fully within the step. Overlap is pushed out a little at a time.
        float g = gap[c] + slack + slop;
        x.c = g > 0 ? g : g * (1 - s.alpha);
        touches[id * 4 + c] = x;
    }
    if (ma > 0) atomic_fetch_add_explicit(&degree[ca], 1, memory_order_relaxed);
    if (mb > 0) atomic_fetch_add_explicit(&degree[cb], 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&stats.touching, 1, memory_order_relaxed);
}
kernel void link(constant uint *args [[buffer(0)]], device const Head *heads [[buffer(1)]],
                 device const Mass *mass [[buffer(2)]], device const uint *start [[buffer(3)]],
                 device atomic_uint *used [[buffer(4)]], device Link *links [[buffer(5)]],
                 uint i [[thread_position_in_grid]]) {
    if (i >= args[0] || heads[i].count == 0) return;
    uint a = heads[i].a, b = heads[i].b;
    bool fa = mass[a].d.w == 0, fb = mass[b].d.w == 0;
    if (!fa)
        links[start[a] + atomic_fetch_add_explicit(&used[a], 1, memory_order_relaxed)] =
            Link{i * 2, b | (fb ? FIXED : 0)};
    if (!fb)
        links[start[b] + atomic_fetch_add_explicit(&used[b], 1, memory_order_relaxed)] =
            Link{i * 2 + 1, a | (fa ? FIXED : 0)};
}
kernel void order(device const uint *start [[buffer(0)]], device Link *links [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    uint a = start[i], n = start[i + 1];
    if (n - a > 48) { // heap sort: big clusters touch thousands of pieces
        uint m = n - a;
        device Link *h = links + a;
        auto sink = [&](uint k, uint m) {
            Link x = h[k];
            while (2 * k + 1 < m) {
                uint c = 2 * k + 1;
                if (c + 1 < m && h[c + 1].item > h[c].item) c++;
                if (h[c].item <= x.item) break;
                h[k] = h[c];
                k = c;
            }
            h[k] = x;
        };
        for (uint k = m / 2; k-- > 0;) sink(k, m);
        for (uint k = m - 1; k > 0; k--) {
            Link x = h[0];
            h[0] = h[k];
            h[k] = x;
            sink(0, k);
        }
        return;
    }
    for (uint k = a + 1; k < n; k++) {
        Link x = links[k];
        uint j = k;
        while (j > a && links[j - 1].item > x.item) {
            links[j] = links[j - 1];
            j--;
        }
        links[j] = x;
    }
}

// ---- Colors: bodies of one color share nothing, so they can be solved side by side.
static uint rank(uint i) { return i * 0x9E3779B1u; }
kernel void paint(constant Step &s [[buffer(0)]], constant uint &last [[buffer(1)]],
                  device const uint *start [[buffer(2)]], device const Link *links [[buffer(3)]],
                  device const uchar *color [[buffer(4)]], device uchar *next [[buffer(5)]],
                  device const Mass *mass [[buffer(6)]], device const uint *owner [[buffer(7)]],
                  device Stats &stats [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    if (owner[i] != i || mass[i].d.w == 0) {
        next[i] = 255;
        return;
    }
    uint mine = color[i] < COLORS ? color[i] : 0, above = 0, all = 0;
    bool clash = false;
    // Whoever ranks higher keeps its color; I pick one that no neighbor uses, or at least none of those.
    for (uint k = start[i]; k < start[i + 1]; k++) {
        uint o = links[k].other;
        if (!(o & FIXED)) {
            uint c = color[o];
            all |= 1u << c;
            if (rank(o) > rank(i)) {
                above |= 1u << c;
                clash |= c == mine;
            }
        }
    }
    next[i] = clash ? min(ctz(all == ~0u ? ~above : ~all), COLORS - 1) : mine;
    if (next[i] >= s.colors) {
        next[i] = s.colors - 1;
        clash = true;
    }
    if (last && clash) atomic_fetch_add_explicit(&stats.clashes, 1, memory_order_relaxed);
}
kernel void tally(device const uchar *color [[buffer(0)]], device atomic_uint *count [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    if (color[i] < COLORS) atomic_fetch_add_explicit(&count[color[i]], 1, memory_order_relaxed);
}
// Per color: where its list starts, its length, and the size of its dispatch.
kernel void plan(device const uint *count [[buffer(0)]], device uint4 *plans [[buffer(1)]],
                 device uint *used [[buffer(2)]], device uint *groups [[buffer(3)]], device Stats &stats [[buffer(4)]],
                 uint i [[thread_position_in_grid]]) {
    uint at = 0;
    for (uint c = 0; c < COLORS; c++) {
        plans[c] = uint4(at, count[c], 0, 0);
        used[c] = 0;
        groups[c * 3] = (count[c] + 31) / 32;
        groups[c * 3 + 1] = 1;
        groups[c * 3 + 2] = 1;
        at += count[c];
        if (count[c]) atomic_fetch_max_explicit(&stats.colors, c + 1, memory_order_relaxed);
    }
}
kernel void sort_out(device const uchar *color [[buffer(0)]], constant uint4 *plans [[buffer(1)]],
                     device atomic_uint *used [[buffer(2)]], device uint *list [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    uint c = color[i];
    if (c < COLORS) list[plans[c].x + atomic_fetch_add_explicit(&used[c], 1, memory_order_relaxed)] = i;
}

// ---- The step itself. Contact groups from `s.pairs` on are steel bars: see steel.metal.
static float3 haul(device const Head &h, Touch t, float3 c, thread float &grip);
static float3x3 resist(Mass m) {
    return float3x3(float3(m.d.x, m.o.x, m.o.y), float3(m.o.x, m.d.y, m.o.z), float3(m.o.y, m.o.z, m.d.z));
}
// The spin that gives angular momentum l, both in cluster axes. In shares of the trace, for a building's numbers
// squared and cubed would not fit.
static float3 spin_for(Mass m, float3 l) {
    float t = m.d.x + m.d.y + m.d.z;
    m.d.xyz /= t;
    m.o /= t;
    float3x3 I = resist(m);
    float3 x = cross(I[1], I[2]), y = cross(I[2], I[0]), z = cross(I[0], I[1]);
    return float3(dot(x, l), dot(y, l), dot(z, l)) / (t * dot(I[0], x));
}
static float3 swing(float3 r, float3 v) {
    float a = length(r);
    return turn(float4(a > 1e-6 ? r * (sin(a / 2) / a) : r / 2, cos(a / 2)), v);
}
// By how much v changes when it is turned by r. The small change by itself, or rounding would add up over thousands of
// steps.
static float3 slight(float3 r, float3 v) {
    float a = length(r), h = sin(a / 2);
    float3 x = cross(r, v);
    return x * (a > 1e-3 ? sin(a) / a : 1 - a * a / 6) + cross(r, x) * (a > 1e-3 ? 2 * h * h / (a * a) : 0.5f);
}
kernel void begin(constant Step &s [[buffer(0)]], device const Motion *motion [[buffer(1)]],
                  device const Mass *mass [[buffer(2)]], device Move *move [[buffer(3)]],
                  device Move *aim [[buffer(4)]], device const Motion *before [[buffer(5)]],
                  device const uint *owner [[buffer(6)]], device const Pose *body [[buffer(7)]],
                  uint i [[thread_position_in_grid]]) {
    if (owner[i] != i) return;
    float3 v = motion[i].v.xyz, g = s.gravity;
    bool free = mass[i].d.w > 0;
    aim[i].x = float4(v * s.dt + (free ? g * s.dt * s.dt : 0), 0);
    aim[i].r = float4(motion[i].w.xyz * s.dt, 0);
    // Left alone, a body keeps its angular momentum, not its spin: its axes turn under it, and a plate tumbles. How it
    // turns in this step is taken from the middle of the step, going round four times; that neither adds energy nor
    // takes any, step after step.
    if (free) {
        float4 q = body[i].q;
        Mass m = mass[i];
        float3 w = unturn(q, motion[i].w.xyz), l = resist(m) * w, r = w * s.dt;
        for (int k = 0; k < 4; k++) r = spin_for(m, swing(-r / 2, l)) * s.dt;
        aim[i].r = float4(turn(q, r), 0);
    }
    // First guess: fall only as much as last step's motion says it is falling.
    float falling = free ? clamp(dot(v - before[i].v.xyz, g) / (s.dt * max(dot(g, g), 1e-12f)), 0.0f, 1.0f) : 0;
    move[i].x = float4(v * s.dt + falling * g * s.dt * s.dt, 0);
    move[i].r = aim[i].r;
}
// `grip` is how stiffly the contact resists sliding, `hold` how stiffly it resists closing: less once it slips or
// crushes, or the solver would crawl.
static float3 press(device const Head &h, Touch t, float3 c, float friction, thread float &grip, thread float &hold) {
    float3 n = h.n, l = t.l;
    float cn = dot(n, c), ln = dot(n, l);
    float want = min(t.kn * (cn + t.c) + ln, 0.0f), f = max(want, -h.most);
    hold = f > want ? f / want : 1;
    float3 side = t.kt * (c - n * cn) + (l - n * ln);
    // An open contact (`most` 0) never grips: not even where `len` is exactly 0, or the last digit would decide what
    // breaks.
    float most = -f * friction, len = length(side);
    grip = most > 0 && len <= most ? 1 : most / max(len, 1e-30f);
    return n * f + side * grip;
}
// Register-only unrolled 6x6 symmetric LDL' solver (21 lower-triangular scalars).
static void solve6_sym(float m00, float m11, float m22, float m10, float m20, float m21, float m30, float m31,
                       float m32, float m40, float m41, float m42, float m50, float m51, float m52, float m33, float m44,
                       float m55, float m43, float m53, float m54, float3 f, float3 g, thread float3 &x,
                       thread float3 &r) {
    float y0 = f.x, y1 = f.y, y2 = f.z, y3 = g.x, y4 = g.y, y5 = g.z;
    float d0 = 1.0f / m00;
    float l10 = m10 * d0, l20 = m20 * d0, l30 = m30 * d0, l40 = m40 * d0, l50 = m50 * d0;
    m11 -= l10 * m10;
    m21 -= l20 * m10;
    m22 -= l20 * m20;
    m31 -= l30 * m10;
    m32 -= l30 * m20;
    m33 -= l30 * m30;
    m41 -= l40 * m10;
    m42 -= l40 * m20;
    m43 -= l40 * m30;
    m44 -= l40 * m40;
    m51 -= l50 * m10;
    m52 -= l50 * m20;
    m53 -= l50 * m30;
    m54 -= l50 * m40;
    m55 -= l50 * m50;
    y1 -= l10 * y0;
    y2 -= l20 * y0;
    y3 -= l30 * y0;
    y4 -= l40 * y0;
    y5 -= l50 * y0;
    y0 *= d0;

    float d1 = 1.0f / m11;
    float l21 = m21 * d1, l31 = m31 * d1, l41 = m41 * d1, l51 = m51 * d1;
    m22 -= l21 * m21;
    m32 -= l31 * m21;
    m33 -= l31 * m31;
    m42 -= l41 * m21;
    m43 -= l41 * m31;
    m44 -= l41 * m41;
    m52 -= l51 * m21;
    m53 -= l51 * m31;
    m54 -= l51 * m41;
    m55 -= l51 * m51;
    y2 -= l21 * y1;
    y3 -= l31 * y1;
    y4 -= l41 * y1;
    y5 -= l51 * y1;
    y1 *= d1;

    float d2 = 1.0f / m22;
    float l32 = m32 * d2, l42 = m42 * d2, l52 = m52 * d2;
    m33 -= l32 * m32;
    m43 -= l42 * m32;
    m44 -= l42 * m42;
    m53 -= l52 * m32;
    m54 -= l52 * m42;
    m55 -= l52 * m52;
    y3 -= l32 * y2;
    y4 -= l42 * y2;
    y5 -= l52 * y2;
    y2 *= d2;

    float d3 = 1.0f / m33;
    float l43 = m43 * d3, l53 = m53 * d3;
    m44 -= l43 * m43;
    m54 -= l53 * m43;
    m55 -= l53 * m53;
    y4 -= l43 * y3;
    y5 -= l53 * y3;
    y3 *= d3;

    float d4 = 1.0f / m44;
    float l54 = m54 * d4;
    m55 -= l54 * m54;
    y5 -= l54 * y4;
    y4 *= d4;

    y5 /= m55;
    y4 -= l54 * y5;
    y3 -= l43 * y4;
    y3 -= l53 * y5;
    y2 -= l32 * y3;
    y2 -= l42 * y4;
    y2 -= l52 * y5;
    y1 -= l21 * y2;
    y1 -= l31 * y3;
    y1 -= l41 * y4;
    y1 -= l51 * y5;
    y0 -= l10 * y1;
    y0 -= l20 * y2;
    y0 -= l30 * y3;
    y0 -= l40 * y4;
    y0 -= l50 * y5;
    x = float3(y0, y1, y2);
    r = float3(y3, y4, y5);
}
// Solve the 6x6 symmetric system by LDL'. L: shift rows, X: turn against shift, A: turn.
static void solve6(float3x3 L, float3x3 X, float3x3 A, float3 f, float3 g, thread float3 &x, thread float3 &r) {
    solve6_sym(L[0][0], L[1][1], L[2][2], L[0][1], L[0][2], L[1][2], X[0][0], X[1][0], X[2][0], X[0][1], X[1][1],
               X[2][1], X[0][2], X[1][2], X[2][2], A[0][0], A[1][1], A[2][2], A[0][1], A[0][2], A[1][2], f, g, x, r);
}
kernel void solve(constant Step &s [[buffer(0)]], constant uint &color [[buffer(1)]],
                  constant uint4 *plans [[buffer(2)]], device const uint *list [[buffer(3)]],
                  device const Pose *body [[buffer(4)]], device const Mass *mass [[buffer(5)]],
                  device Move *move [[buffer(6)]], device const Move *aim [[buffer(7)]],
                  device const uint *start [[buffer(8)]], device const Link *links [[buffer(9)]],
                  device const Head *heads [[buffer(10)]], device const Touch *touches [[buffer(11)]],
                  device Move *last [[buffer(12)]], uint id [[thread_position_in_grid]]) {
    uint4 plan = plans[color];
    if (id >= plan.y) return;
    uint i = list[plan.x + id];
    float k = 1 / (s.dt * s.dt);
    float3x3 Q = frame(body[i].q);
    Mass mi_mass = mass[i];
    float mk = mi_mass.d.w * k;
    float3x3 A = Q * (resist(mi_mass) * k) * transpose(Q);
    float l00 = mk, l11 = mk, l22 = mk, l01 = 0, l02 = 0, l12 = 0;
    float x00 = 0, x01 = 0, x02 = 0, x10 = 0, x11 = 0, x12 = 0, x20 = 0, x21 = 0, x22 = 0;
    float a00 = A[0][0], a11 = A[1][1], a22 = A[2][2], a01 = A[0][1], a02 = A[0][2], a12 = A[1][2];
    Move mi = move[i], ai = aim[i];
    float3 x = mi.x.xyz, r = mi.r.xyz, f = mk * (x - ai.x.xyz), g = A * (r - ai.r.xyz);
    for (uint e = start[i], end_e = start[i + 1]; e < end_e; e++) {
        Link lk = links[e];
        uint c = lk.item >> 1, o = lk.other & ~FIXED;
        bool b = lk.item & 1;
        float sign = b ? -1 : 1;
        Move mo = move[o];
        float3 ox = mo.x.xyz, or_ = mo.r.xyz;
        device const Head &h = heads[c];
        float3 n = h.n;
        uint cnt = h.count;
        float3 dx = x - ox;
        if (c >= s.pairs) {
            for (uint j = 0; j < cnt; j++) {
                Touch t = touches[c * 4 + j];
                float3 me = b ? float3(t.rb) : float3(t.ra), it = b ? float3(t.ra) : float3(t.rb);
                float grip;
                float3 F = haul(h, t, sign * (dx + cross(r, me) - cross(or_, it)), grip);
                float kt = t.kt * grip;
                l00 += kt;
                l11 += kt;
                l22 += kt;
                x01 -= kt * me.z;
                x02 += kt * me.y;
                x10 += kt * me.z;
                x12 -= kt * me.x;
                x20 -= kt * me.y;
                x21 += kt * me.x;
                float m2 = dot(me, me);
                a00 += kt * (m2 - me.x * me.x);
                a11 += kt * (m2 - me.y * me.y);
                a22 += kt * (m2 - me.z * me.z);
                a01 -= kt * me.x * me.y;
                a02 -= kt * me.x * me.z;
                a12 -= kt * me.y * me.z;
                f += sign * F;
                g += sign * cross(me, F);
            }
            continue;
        }
        for (uint j = 0; j < cnt; j++) {
            Touch t = touches[c * 4 + j];
            float3 me = b ? float3(t.rb) : float3(t.ra), it = b ? float3(t.ra) : float3(t.rb);
            float grip, hold;
            float3 F = press(h, t, sign * (dx + cross(r, me) - cross(or_, it)), s.friction, grip, hold);
            float kt = t.kt * grip, kn = t.kn * hold - kt;
            float3 u = cross(me, n);
            float3 knn = kn * n, knu = kn * u;
            l00 += kt + knn.x * n.x;
            l11 += kt + knn.y * n.y;
            l22 += kt + knn.z * n.z;
            l01 += knn.x * n.y;
            l02 += knn.x * n.z;
            l12 += knn.y * n.z;
            x00 += knu.x * n.x;
            x01 += knu.x * n.y - kt * me.z;
            x02 += knu.x * n.z + kt * me.y;
            x10 += knu.y * n.x + kt * me.z;
            x11 += knu.y * n.y;
            x12 += knu.y * n.z - kt * me.x;
            x20 += knu.z * n.x - kt * me.y;
            x21 += knu.z * n.y + kt * me.x;
            x22 += knu.z * n.z;
            float m2 = dot(me, me);
            a00 += kt * (m2 - me.x * me.x) + knu.x * u.x;
            a11 += kt * (m2 - me.y * me.y) + knu.y * u.y;
            a22 += kt * (m2 - me.z * me.z) + knu.z * u.z;
            a01 += knu.x * u.y - kt * me.x * me.y;
            a02 += knu.x * u.z - kt * me.x * me.z;
            a12 += knu.y * u.z - kt * me.y * me.z;
            f += sign * F;
            g += sign * cross(me, F);
        }
    }
    float3 dx, dr;
    solve6_sym(l00, l11, l22, l01, l02, l12, x00, x01, x02, x10, x11, x12, x20, x21, x22, a00, a11, a22, a01, a02, a12,
               -f, -g, dx, dr);
    move[i].x = float4(x + dx, 0);
    move[i].r = float4(r + dr, 0);
    last[i].x = float4(dx, 0);
    last[i].r = float4(dr, 0);
}
kernel void press_on(constant Step &s [[buffer(0)]], constant uint *args [[buffer(1)]],
                     device const Head *heads [[buffer(2)]], device Touch *touches [[buffer(3)]],
                     device const Move *move [[buffer(4)]], device const Mass *mass [[buffer(5)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= args[0]) return;
    device const Head &h = heads[i];
    if (h.count == 0) return;
    float ma = mass[h.a].d.w, mb = mass[h.b].d.w,
          k0 = (ma == 0   ? mb
                : mb == 0 ? ma
                          : ma * mb / (ma + mb)) /
               (s.dt * s.dt);
    Move a = move[h.a], b = move[h.b];
    for (uint j = 0; j < h.count; j++) {
        Touch t = touches[i * 4 + j];
        float3 c = a.x.xyz + cross(a.r.xyz, float3(t.ra)) - b.x.xyz - cross(b.r.xyz, float3(t.rb));
        float grip, hold;
        float3 F = press(h, t, c, s.friction, grip, hold);
        float cn = dot(float3(h.n), c);
        if (dot(float3(h.n), F) < 0 && hold == 1) t.kn = min(t.kn + s.beta * k0 * abs(cn + t.c), k0 * s.stiffest);
        if (grip == 1) t.kt = min(t.kt + s.beta * k0 * length(c - float3(h.n) * cn), k0 * s.stiffest);
        t.l = F;
        touches[i * 4 + j] = t;
    }
}
// Before every round, groups of neighbors move as one, large groups first, so that a push gets through many layers at
// once: block correction on aggregates. The sweeps alone pass it on by a layer a color, and what they leave in a heap
// mostly points down. A group is a run of clusters in memory; it need not touch or stay together: what is wrong for a
// part of it the smaller groups and the sweeps put right. It shifts by the push it leaves unanswered over its mass and
// the stiffness of what holds it from outside. Shifts only, no turns; every sum runs in a fixed order.
constant float EAGER =
    0.8; // neighboring groups move at the same time, each as if the other stood still: a full step would overshoot
// The list of what a cluster touches goes in bites of 32, a thread each: a big cluster touches thousands of pieces, and
// one thread that walks them all keeps the card waiting.
struct Lean {
    packed_float3 f, d, o;
};
constant uint BITE = 32;
kernel void count_bites(constant uint &n [[buffer(0)]], device const uint *start [[buffer(1)]],
                        device const uint *owner [[buffer(2)]], device const Mass *mass [[buffer(3)]],
                        device uint *bites [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    bites[i] = i == n || owner[i] != i || mass[i].d.w == 0 ? 0 : max((start[i + 1] - start[i] + BITE - 1) / BITE, 1u);
}
// Whose each bite is, and how large a group must be, as a power of two, to hold all it touches: from that size on it
// has nothing to tell. Also writes indirect dispatch dimensions for `lean`.
kernel void hand_bites(constant uint &n [[buffer(0)]], device const uint *start [[buffer(1)]],
                       device const Link *links [[buffer(2)]], device const uint *bites [[buffer(3)]],
                       device uint2 *whose [[buffer(4)]], device uint *bite_args [[buffer(5)]],
                       uint i [[thread_position_in_grid]]) {
    for (uint t = bites[i], e = start[i]; t < bites[i + 1]; t++) {
        uint far = 0;
        for (uint to = min(e + BITE, start[i + 1]); e < to; e++)
            far = max(far, (links[e].other & FIXED) ? 32u : 32 - clz(links[e].other ^ i));
        whose[t] = uint2(i, far);
    }
    if (i + 1 == n) {
        bite_args[0] = (bites[n] + 63) / 64;
        bite_args[1] = 1;
        bite_args[2] = 1;
    }
}
kernel void lean(constant Step &s [[buffer(0)]], constant uint &shift [[buffer(1)]],
                 device const Mass *mass [[buffer(2)]], device const Move *move [[buffer(3)]],
                 device const Move *aim [[buffer(4)]], device const uint *start [[buffer(5)]],
                 device const Link *links [[buffer(6)]], device const Head *heads [[buffer(7)]],
                 device const Touch *touches [[buffer(8)]], device const uint *bites [[buffer(9)]],
                 device const uint2 *whose [[buffer(10)]], device Lean *leans [[buffer(11)]],
                 uint t [[thread_position_in_grid]]) {
    if (t >= bites[s.bodies]) return;
    uint2 w = whose[t];
    uint i = w.x, k = t - bites[i];
    float3 f = 0, d = 0, o6 = 0;
    float3 mx = 0;
    bool have_mx = false;
    if (k == 0) {
        float m = mass[i].d.w / (s.dt * s.dt);
        mx = move[i].x.xyz;
        have_mx = true;
        f = m * (mx - aim[i].x.xyz);
        d = m;
    }
    if (w.y > shift) {
        if (!have_mx) mx = move[i].x.xyz;
        float3 mr = move[i].r.xyz;
        uint is = i >> shift;
        for (uint e = start[i] + k * BITE, to = min(e + BITE, start[i + 1]); e < to; e++) {
            Link lk = links[e];
            uint o = lk.other & ~FIXED;
            if (!(lk.other & FIXED) && (o >> shift) == is) continue;
            uint c = lk.item >> 1;
            bool b = lk.item & 1;
            float sign = b ? -1 : 1;
            device const Head &h = heads[c];
            float3 n = h.n;
            Move mo = move[o];
            float3 dx = mx - mo.x.xyz;
            uint cnt = h.count;
            for (uint j = 0; j < cnt; j++) {
                Touch tc = touches[c * 4 + j];
                float3 me = b ? float3(tc.rb) : float3(tc.ra), it = b ? float3(tc.ra) : float3(tc.rb);
                float grip, hold;
                float3 way = sign * (dx + cross(mr, me) - cross(mo.r.xyz, it));
                if (c >= s.pairs) {
                    f += sign * haul(h, tc, way, grip);
                    d += tc.kt * grip;
                    continue;
                }
                float3 F = press(h, tc, way, s.friction, grip, hold);
                if (dot(n, F) >= 0) continue;
                float kt = tc.kt * grip, kn = tc.kn * hold - kt;
                f += sign * F;
                d += kt + kn * n * n;
                o6 += kn * float3(n.x * n.y, n.x * n.z, n.y * n.z);
            }
        }
    }
    leans[t] = Lean{packed_float3(f), packed_float3(d), packed_float3(o6)};
}
static inline float3 solve_shove(float3 f, float3 d, float3 o) {
    if (d.x == 0) return float3(0);
    float3 a = float3(d.x, o.x, o.y), b = float3(o.x, d.y, o.z), c = float3(o.y, o.z, d.z);
    float big = max(d.x, max(d.y, d.z));
    a /= big;
    b /= big;
    c /= big;
    f /= -big;
    float3 x = cross(b, c), y = cross(c, a), z = cross(a, b);
    float det = dot(a, x);
    return det > 1e-7 ? EAGER * float3(dot(x, f), dot(y, f), dot(z, f)) / det : float3(0);
}
// Sum, 3x3 solve and shift in one, for groups of 16 and more (shift >= 4): a threadgroup for each.
kernel void shove_shift_wide(constant Step &s [[buffer(0)]], constant uint &shift [[buffer(1)]],
                             device const uint *bites [[buffer(2)]], device const Lean *leans [[buffer(3)]],
                             device const uint *owner [[buffer(4)]], device const Mass *mass [[buffer(5)]],
                             device Move *move [[buffer(6)]], uint g [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]], uint tg_size [[threads_per_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    threadgroup float3 s_f[8], s_d[8], s_o[8], s_delta;
    uint i0 = g << shift, i1 = min((g + 1) << shift, s.bodies);
    uint t0 = bites[i0], t1 = bites[i1];
    float3 f = 0, d = 0, o = 0;
    for (uint t = t0 + tid; t < t1; t += tg_size) {
        Lean x = leans[t];
        f += float3(x.f);
        d += float3(x.d);
        o += float3(x.o);
    }
    f = float3(simd_sum(f.x), simd_sum(f.y), simd_sum(f.z));
    d = float3(simd_sum(d.x), simd_sum(d.y), simd_sum(d.z));
    o = float3(simd_sum(o.x), simd_sum(o.y), simd_sum(o.z));
    if (simd_is_first()) {
        s_f[sg] = f;
        s_d[sg] = d;
        s_o[sg] = o;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float3 af = 0, ad = 0, ao = 0;
        for (uint k = 0; k < sgs; k++) {
            af += s_f[k];
            ad += s_d[k];
            ao += s_o[k];
        }
        s_delta = solve_shove(af, ad, ao);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float3 delta = s_delta;
    if (all(delta == 0)) return;
    for (uint i = i0 + tid; i < i1; i += tg_size)
        if (owner[i] == i && mass[i].d.w > 0) move[i].x.xyz += delta;
}
// The same for tiny groups (shift < 4): a thread for each.
kernel void shove_shift_small(constant Step &s [[buffer(0)]], constant uint &shift [[buffer(1)]],
                              device const uint *bites [[buffer(2)]], device const Lean *leans [[buffer(3)]],
                              device const uint *owner [[buffer(4)]], device const Mass *mass [[buffer(5)]],
                              device Move *move [[buffer(6)]], uint g [[thread_position_in_grid]]) {
    uint i0 = g << shift, i1 = min((g + 1) << shift, s.bodies);
    uint t0 = bites[i0], t1 = bites[i1];
    float3 f = 0, d = 0, o = 0;
    for (uint t = t0; t < t1; t++) {
        Lean x = leans[t];
        f += float3(x.f);
        d += float3(x.d);
        o += float3(x.o);
    }
    float3 delta = solve_shove(f, d, o);
    if (all(delta == 0)) return;
    for (uint i = i0; i < i1; i++)
        if (owner[i] == i && mass[i].d.w > 0) move[i].x.xyz += delta;
}
// What the rounds left over: the push on each cluster that its motion does not answer, as an impulse, and all push on
// it. For the report only. And where its energy goes: the work of each push over the way its point went, taken halfway
// between the speed before and after. Summed over both sides of every contact that is all that leaves the motion, but
// for what the unanswered push puts in, which nothing real explains.
struct Spent {
    float hits, slid, steel, moved, false_work, false_push, weight, none;
}; // J, and from `false_push` on N s along gravity; `moved`: put in by what moves on rails
kernel void owe(constant Step &s [[buffer(0)]], device const Mass *mass [[buffer(1)]],
                device const Move *move [[buffer(2)]], device const Move *aim [[buffer(3)]],
                device const uint *start [[buffer(4)]], device const Link *links [[buffer(5)]],
                device const Head *heads [[buffer(6)]], device const Touch *touches [[buffer(7)]],
                device const uint *owner [[buffer(8)]], device float4 *owed [[buffer(9)]],
                device const Motion *motion [[buffer(10)]], device const Pose *body [[buffer(11)]],
                device Spent *spent [[buffer(12)]], uint i [[thread_position_in_grid]]) {
    owed[i] = 0;
    spent[i] = Spent{0, 0, 0, 0, 0, 0, 0, 0};
    if (owner[i] != i || mass[i].d.w == 0) return;
    float3 f = mass[i].d.w / (s.dt * s.dt) * (move[i].x.xyz - aim[i].x.xyz);
    float all = 0;
    float3 mx = 0.5 * (move[i].x.xyz + motion[i].v.xyz * s.dt), mr = 0.5 * (move[i].r.xyz + motion[i].w.xyz * s.dt);
    Spent out{0, 0, 0, 0, 0, 0, 0, 0};
    float4 q = body[i].q;
    float3 turned = turn(q, resist(mass[i]) * unturn(q, move[i].r.xyz - aim[i].r.xyz)) / (s.dt * s.dt);
    for (uint e = start[i]; e < start[i + 1]; e++) {
        uint c = links[e].item >> 1, o = links[e].other & ~FIXED;
        bool b = links[e].item & 1;
        float sign = b ? -1 : 1;
        device const Head &h = heads[c];
        for (uint j = 0; j < h.count; j++) {
            Touch t = touches[c * 4 + j];
            float3 F = t.l;
            float grip;
            if (c >= s.pairs) {
                float3 me = b ? float3(t.rb) : float3(t.ra), it = b ? float3(t.ra) : float3(t.rb);
                F = haul(h, t,
                         sign * (move[i].x.xyz + cross(move[i].r.xyz, me) - move[o].x.xyz - cross(move[o].r.xyz, it)),
                         grip);
            }
            f += sign * F;
            all += length(F);
            float3 me = b ? float3(t.rb) : float3(t.ra), it = b ? float3(t.ra) : float3(t.rb), way = mx + cross(mr, me),
                   n = h.n;
            turned += sign * cross(me, F);
            // What cannot be pushed has no turn of its own to count its side: do it here, and note what it gave.
            if (links[e].other & FIXED) {
                float3 other =
                    0.5 * (move[o].x.xyz + motion[o].v.xyz * s.dt + cross(move[o].r.xyz + motion[o].w.xyz * s.dt, it));
                way -= other;
                out.moved -= sign * dot(F, other);
            }
            float work = sign * dot(F, way), into = sign * dot(n, F) * dot(n, way);
            if (c >= s.pairs)
                out.steel += work;
            else {
                out.hits += into;
                out.slid += work - into;
            }
        }
    }
    float3 g = s.gravity;
    float fall = length(g);
    out.false_work = dot(f, mx) + dot(turned, mr);
    out.weight = mass[i].d.w * fall * s.dt;
    out.false_push = fall > 0 ? dot(f, g / fall) * s.dt : 0;
    owed[i] = float4(f * s.dt, all * s.dt);
    spent[i] = out;
}
kernel void owe_some(constant Step &s [[buffer(0)]], device const float4 *owed [[buffer(1)]],
                     device float2 *some [[buffer(2)]], uint g [[thread_position_in_grid]]) {
    float2 t = 0;
    for (uint i = g * 256; i < min(g * 256 + 256, s.bodies); i++) t += float2(length(owed[i].xyz), owed[i].w);
    some[g] = t;
}
kernel void owe_all(constant Step &s [[buffer(0)]], device const float2 *some [[buffer(1)]],
                    device float2 *book [[buffer(2)]], uint g [[thread_position_in_grid]]) {
    float2 t = 0;
    for (uint i = 0; i < (s.bodies + 255) / 256; i++) t += some[i];
    book[g] += t;
}
static void add_spent(thread Spent &a, Spent b) {
    a.hits += b.hits;
    a.slid += b.slid;
    a.steel += b.steel;
    a.moved += b.moved;
    a.false_work += b.false_work;
    a.false_push += b.false_push;
    a.weight += b.weight;
}
kernel void spend_some(constant Step &s [[buffer(0)]], device const Spent *spent [[buffer(1)]],
                       device Spent *some [[buffer(2)]], uint g [[thread_position_in_grid]]) {
    Spent t{0, 0, 0, 0, 0, 0, 0, 0};
    for (uint i = g * 256; i < min(g * 256 + 256, s.bodies); i++) add_spent(t, spent[i]);
    some[g] = t;
}
kernel void spend_all(constant Step &s [[buffer(0)]], device const Spent *some [[buffer(1)]],
                      device Spent *ledger [[buffer(2)]], uint g [[thread_position_in_grid]]) {
    Spent t = ledger[g];
    for (uint i = 0; i < (s.bodies + 255) / 256; i++) add_spent(t, some[i]);
    ledger[g] = t;
}
kernel void finish(constant Step &s [[buffer(0)]], device const Move *move [[buffer(1)]],
                   device Pose *body [[buffer(2)]], device Motion *motion [[buffer(3)]],
                   device Motion *before [[buffer(4)]], device const uint *owner [[buffer(5)]],
                   device const Mass *mass [[buffer(6)]], device const Move *aim [[buffer(7)]],
                   uint i [[thread_position_in_grid]]) {
    if (owner[i] != i) return;
    float3 r = move[i].r.xyz;
    float a = length(r);
    float4 q = float4(a > 1e-6 ? r * (sin(a / 2) / a) : r / 2, cos(a / 2));
    before[i] = motion[i];
    // Its angular momentum, with what contacts and joints gave it in this step.
    float4 was = body[i].q;
    Mass m = mass[i];
    float3 w = motion[i].w.xyz + (r - aim[i].r.xyz) / s.dt, l = resist(m) * unturn(was, w);
    body[i].p.xyz += move[i].x.xyz;
    body[i].q = normalize(mul(q, body[i].q));
    motion[i].v = float4(move[i].x.xyz / s.dt, 0);
    motion[i].w =
        float4(m.d.w > 0 ? w + slight(r, w) + turn(body[i].q, spin_for(m, slight(-unturn(was, r), l))) : r / s.dt, 0);
}
// Every piece follows its cluster.
kernel void follow(device const Pose *body [[buffer(0)]], device const Motion *motion [[buffer(1)]],
                   device const uint *owner [[buffer(2)]], device const Pose *seat [[buffer(3)]],
                   device Pose *pose [[buffer(4)]], device Motion *speed [[buffer(5)]],
                   uint i [[thread_position_in_grid]]) {
    uint c = owner[i];
    float3 r = turn(body[c].q, seat[i].p.xyz);
    Motion m = motion[c];
    pose[i].p = float4(body[c].p.xyz + r, 0);
    pose[i].q = normalize(mul(body[c].q, seat[i].q));
    speed[i].v = float4(m.v.xyz + cross(m.w.xyz, r), 0);
    speed[i].w = m.w;
}

// ---- What the glue carries. Each piece may shift and turn a little inside its cluster; glued faces resist like
// short square bars. Loads are weight, contact and inertia. Stiffness is relative: stress does not depend on it.
struct Six {
    float4 x, r;
};
// Contact forces per piece, as `knock` found them, added up as whole numbers so that the order of adding cannot matter.
kernel void load(constant Step &s [[buffer(0)]], constant uint *args [[buffer(1)]],
                 device const Head *heads [[buffer(2)]], device const Touch *touches [[buffer(3)]],
                 device const uint *first [[buffer(4)]], device const Mass *own [[buffer(5)]],
                 device const Pose *pose [[buffer(6)]], device const Pose *body [[buffer(7)]],
                 device atomic_int *sum [[buffer(8)]], device const packed_float3 *felt [[buffer(9)]],
                 uint i [[thread_position_in_grid]]) {
    if (i >= args[0] || heads[i].count == 0) return;
    Head h = heads[i];
    for (int side = 0; side < 2; side++) {
        uint p = side ? h.pb : h.pa, c = side ? h.b : h.a;
        if (first[p] == first[p + 1]) continue;
        float3 o = pose[p].p.xyz - body[c].p.xyz, f = 0, m = 0;
        float unit = own[p].d.w * 0.01;
        for (uint j = 0; j < h.count; j++) {
            Touch t = touches[i * 4 + j];
            float3 F = (side ? 1.0 : -1.0) * float3(felt[i * 4 + j]);
            f += F;
            m += cross((side ? float3(t.rb) : float3(t.ra)) - o, F);
        }
        int3 a = int3(clamp(rint(f / unit), -1e8f, 1e8f)), b = int3(clamp(rint(m / unit), -1e8f, 1e8f));
        for (int k = 0; k < 3; k++) {
            atomic_fetch_add_explicit(&sum[p * 6 + k], a[k], memory_order_relaxed);
            atomic_fetch_add_explicit(&sum[p * 6 + 3 + k], b[k], memory_order_relaxed);
        }
    }
}
// Where a bond nearly gives way, whole parts of a building swing far while the rest of the glue feels only the last few
// digits of that. So the gap between two pieces is worked out with the rounding errors of every sum and product added
// back in (Ogita, Rump, Oishi 2005), which only works if the compiler keeps to the order given.
#define EXACT _Pragma("METAL fp math_mode(safe)") _Pragma("METAL fp contract(off)")
static float3 add_to(float3 a, float3 b, thread float3 &lost) {
    EXACT float3 s = a + b, c = s - a;
    lost += (a - (s - c)) + (b - c);
    return s;
}
static float3 add_product(float3 s, float3 a, float3 b, thread float3 &lost) {
    EXACT float3 p = a * b;
    lost += fma(a, b, -p);
    return add_to(s, p, lost);
}
// x + r × a - y - s × b
static float3 gap(float3 x, float3 r, float3 a, float3 y, float3 s, float3 b, float3 lost) {
    EXACT
    float3 d = add_to(x, -y, lost);
    d = add_product(d, r.yzx, a.zxy, lost);
    d = add_product(d, -s.yzx, b.zxy, lost);
    d = add_product(d, -r.zxy, a.yzx, lost);
    d = add_product(d, s.zxy, b.yzx, lost);
    return d + lost;
}
// Resistance to the difference between two pieces: force and moment on `me`.
static void strain(device const Glue &g, bool b, Six me, Six it, thread float3 &f, thread float3 &m) {
    float3 a = b ? float3(g.lb) : float3(g.la), o = b ? float3(g.la) : float3(g.lb);
    float3 F = g.stiff * gap(me.x.xyz, me.r.xyz, a, it.x.xyz, it.r.xyz, o, 0);
    f += F;
    m += cross(a, F) + g.stiff * g.area / 12 * (me.r.xyz - it.r.xyz);
}
#define NET                                                                                                            \
    device const uint *first [[buffer(1)]], device const Link *held [[buffer(2)]],                                     \
        device const Glue *glue [[buffer(3)]], device const uint *alive [[buffer(4)]],                                 \
        device const float *sag [[buffer(5)]], device const Node *nodes [[buffer(6)]]
// Pieces are the first nodes, then comes the ground, which stays at zero; then groups of pieces, groups of groups and
// so on (see `layers.rs`). W, where W Wt undoes the glue's hold on a node's group, the rest standing still, starts at
// `undo`.
constant uint NONE = ~0u;
struct Node {
    uint first, count, undo, slot, parent;
    packed_float3 arm;
};
struct Hold {
    uint other;
    float stiff;
    packed_float3 arm, far;
    float turn[6];
};
struct Layer {
    uint pieces, base, count, up;
};
static bool held_by(device const Node &n) { return n.count > 0; }
static Six pull_on(uint i, device const uint *first, device const Link *held, device const Glue *glue,
                   device const uint *alive, device const float *sag, device const Six *u) {
    float3 f = sag[i] * u[i].x.xyz, m = 0;
    for (uint e = first[i]; e < first[i + 1]; e++) {
        uint k = held[e].item >> 1;
        if (alive[k]) strain(glue[k], held[e].item & 1, u[i], u[held[e].other], f, m);
    }
    return Six{float4(f, 0), float4(m, 0)};
}
kernel void weigh(constant Step &s [[buffer(0)]], device const Node *nodes [[buffer(1)]],
                  device const Mass *own [[buffer(2)]], device const uint *owner [[buffer(3)]],
                  device const Pose *body [[buffer(4)]], device const Motion *motion [[buffer(5)]],
                  device const Motion *before [[buffer(6)]], device const Mass *mass [[buffer(7)]],
                  device const Pose *seat [[buffer(8)]], device const int *sum [[buffer(9)]],
                  device Six *r [[buffer(10)]], uint i [[thread_position_in_grid]]) {
    if (!held_by(nodes[i])) {
        r[i] = Six{0, 0};
        return;
    }
    uint c = owner[i];
    float4 q = body[c].q;
    float m = own[i].d.w, unit = m * 0.01;
    float3 o = turn(q, seat[i].p.xyz);
    float3 f = float3(sum[i * 6], sum[i * 6 + 1], sum[i * 6 + 2]) * unit + m * float3(s.gravity),
           t = float3(sum[i * 6 + 3], sum[i * 6 + 4], sum[i * 6 + 5]) * unit;
    if (mass[c].d.w > 0) {
        float3 w = motion[c].w.xyz, turnup = (w - before[c].w.xyz) / s.dt;
        f -= m * ((motion[c].v.xyz - before[c].v.xyz) / s.dt + cross(turnup, o) + cross(w, cross(w, o)));
        float3x3 Q = frame(q);
        t -= Q * (resist(own[i]) * (transpose(Q) * turnup));
    }
    r[i] = Six{float4(unturn(q, f), 0), float4(unturn(q, t), 0)};
}
// Contacts are solved only so far, so the loads on a free cluster do not quite cancel. What is left over speeds up the
// whole cluster instead of straining it. Likewise only how its pieces lie to each other matters, not where they went
// together: that would grow until the numbers drown. So both are taken out of all free clusters, the drift of `x` if
// `drift`, else the push. Sums are of whole numbers again, in units
// that fit the largest, and what that rounds off is added up in units `FINE` times smaller: good for clusters of
// 200,000.
constant float FINE = 16384;
#define FREE                                                                                                           \
    constant uint &drift [[buffer(0)]], device const Node *nodes [[buffer(1)]],                                        \
        device const uint *owner [[buffer(2)]], device const Mass *mass [[buffer(3)]],                                 \
        device const Pose *seat [[buffer(4)]], device const Mass *own [[buffer(5)]], device Six *x [[buffer(6)]]
static float girth(Mass m) { return sqrt((m.d.x + m.d.y + m.d.z) / m.d.w); }
// Per mass, or squares would run out of range.
static Six push(uint i, uint drift, device const Mass *own, device const Six *x) {
    float k = 1 / own[i].d.w;
    return drift ? Six{x[i].x, float4(resist(own[i]) * k * x[i].r.xyz, 0)} : Six{x[i].x * k, x[i].r * k};
}
kernel void peak(FREE, device atomic_uint *most [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    uint c = owner[i];
    if (!held_by(nodes[i]) || mass[c].d.w == 0) return;
    Six f = push(i, drift, own, x);
    atomic_fetch_max_explicit(&most[c], as_type<uint>(length(f.x.xyz) + length(f.r.xyz) / girth(mass[c])),
                              memory_order_relaxed);
}
kernel void net(FREE, device const float *most [[buffer(7)]], device atomic_int *sum [[buffer(8)]],
                uint i [[thread_position_in_grid]]) {
    uint c = owner[i];
    if (!held_by(nodes[i]) || mass[c].d.w == 0 || !(most[c] > 0)) return;
    Six v = push(i, drift, own, x);
    float unit = mass[c].d.w / own[i].d.w * most[c] * 1e-9;
    float3 f = v.x.xyz / unit, t = (v.r.xyz + cross(seat[i].p.xyz, v.x.xyz)) / (unit * girth(mass[c]));
    for (int k = 0; k < 6; k++) {
        float a = k < 3 ? f[k] : t[k - 3], b = rint(a);
        atomic_fetch_add_explicit(&sum[c * 12 + k], int(b), memory_order_relaxed);
        atomic_fetch_add_explicit(&sum[c * 12 + 6 + k], int(rint((a - b) * FINE)), memory_order_relaxed);
    }
}
kernel void share(FREE, device const float *most [[buffer(7)]], device const int *sum [[buffer(8)]],
                  uint i [[thread_position_in_grid]]) {
    uint c = owner[i];
    if (!held_by(nodes[i]) || mass[c].d.w == 0 || !(most[c] > 0)) return;
    float unit = most[c] * 1e-9, v[6];
    for (int k = 0; k < 6; k++) v[k] = float(sum[c * 12 + k]) + float(sum[c * 12 + 6 + k]) / FINE;
    float3 a = float3(v[0], v[1], v[2]) * unit, none, w;
    solve6(float3x3(1), float3x3(0), resist(mass[c]) * (1 / mass[c].d.w), float3(0),
           float3(v[3], v[4], v[5]) * (unit * girth(mass[c])), none, w);
    a += cross(w, seat[i].p.xyz);
    if (drift) {
        x[i].x.xyz -= a;
        x[i].r.xyz -= w;
    } else {
        x[i].x.xyz -= own[i].d.w * a;
        x[i].r.xyz -= resist(own[i]) * w;
    }
}
// The last step's answer is the first direction to go in: as far as it helps, which is all the way when little has
// changed and not at all when a blow has just passed.
static void recall_one(device const Node *nodes, device Six *u, device const Six *r, device Six *p, device float2 *dots,
                       device Six *low, device Six *z, uint i) {
    p[i] = held_by(nodes[i]) && length(u[i].x) < 1e18 && length(u[i].r) < 1e18 ? u[i] : Six{0, 0};
    u[i] = low[i] = z[i] = Six{0, 0};
    dots[i] = float2(dot(p[i].x, r[i].x) + dot(p[i].r, r[i].r), 0);
}
kernel void recall(device const Node *nodes [[buffer(0)]], device Six *u [[buffer(1)]],
                   device const Six *r [[buffer(2)]], device Six *p [[buffer(3)]], device float2 *dots [[buffer(4)]],
                   device Six *low [[buffer(5)]], device Six *z [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    recall_one(nodes, u, r, p, dots, low, z, i);
}
static void spring_one(uint bodies, device const uint *first, device const Link *held, device const Glue *glue,
                       device const uint *alive, device const float *sag, device const Node *nodes, device const Six *p,
                       device Six *q, device float2 *dots, device const Six *r, uint i) {
    if (i >= bodies) return;
    if (!held_by(nodes[i])) {
        q[i] = Six{0, 0};
        dots[i] = 0;
        return;
    }
    q[i] = pull_on(i, first, held, glue, alive, sag, p);
    dots[i] = float2(dot(p[i].x, q[i].x) + dot(p[i].r, q[i].r), dot(p[i].x, r[i].x) + dot(p[i].r, r[i].r));
}
kernel void spring(constant Step &s [[buffer(0)]], NET, device const Six *p [[buffer(7)]], device Six *q [[buffer(8)]],
                   device float2 *dots [[buffer(9)]], device const Six *r [[buffer(10)]],
                   uint i [[thread_position_in_grid]]) {
    spring_one(s.bodies, first, held, glue, alive, sag, nodes, p, q, dots, r, i);
}
// One sweep down the layers and back up. Going down, each group is solved as if the others stood still, and what that
// leaves is handed to the layer above, where groups move as one; going up, the other way around, so that the whole
// stays symmetric. Neighbors solved side by side overshoot, at most twofold: `EASY` is less than half of 2.
constant float EASY = 0.82;
// W Wt r in two passes, y = Wt r first: rounded or not, that never gives back less than nothing.
static void halve_one(Layer l, device const Node *nodes, device const uint *kin, device const float *halves,
                      device const Six *r, device Six *y, uint id) {
    if (id >= l.count) return;
    uint i = l.base + id;
    device const Node &n = nodes[i];
    if (!held_by(n) || (l.up && n.parent == NONE)) return;
    float s[6] = {0, 0, 0, 0, 0, 0};
    uint wide = n.count * 6;
    device const float *a = halves + n.undo + n.slot * 6;
    for (uint k = 0; k < n.count; k++) {
        Six v = r[kin[n.first + k]];
        for (uint q = 0; q < 6; q++) {
            float x = q < 3 ? v.x[q] : v.r[q - 3];
            device const float *b = a + (k * 6 + q) * wide;
            for (uint j = 0; j < 6; j++) s[j] += b[j] * x;
        }
    }
    y[i] = Six{float4(s[0], s[1], s[2], 0), float4(s[3], s[4], s[5], 0)};
}
kernel void halve(constant Layer &l [[buffer(0)]], device const Node *nodes [[buffer(1)]],
                  device const uint *kin [[buffer(2)]], device const float *halves [[buffer(3)]],
                  device const Six *r [[buffer(4)]], device Six *y [[buffer(5)]], uint id [[thread_position_in_grid]]) {
    halve_one(l, nodes, kin, halves, r, y, id);
}
static Six undo(device const Node &n, device const uint *kin, device const float *halves, device const Six *half_way) {
    float y[6] = {0, 0, 0, 0, 0, 0};
    uint wide = n.count * 6;
    device const float *a = halves + n.undo + n.slot * 6 * wide;
    for (uint k = 0; k < n.count; k++) {
        Six v = half_way[kin[n.first + k]];
        for (uint j = 0; j < 6; j++) {
            device const float *b = a + j * wide + k * 6;
            y[j] += dot(float3(b[0], b[1], b[2]), v.x.xyz) + dot(float3(b[3], b[4], b[5]), v.r.xyz);
        }
    }
    return Six{float4(y[0], y[1], y[2], 0), float4(y[3], y[4], y[5], 0)};
}
// Groups that cannot bend are stiffer than what they stand for, so their answer is somewhat short.
constant float FAR = 1.5;
static Six ride(device const Node &n, device const Six *z) {
    Six e = z[n.parent];
    return Six{float4(e.x.xyz + cross(e.r.xyz, float3(n.arm)), 0) * FAR, e.r * FAR};
}
static Six lifted(uint i, device const Node *nodes, device const Six *z) {
    Six a = z[i];
    if (nodes[i].parent != NONE) {
        Six b = ride(nodes[i], z);
        a.x += b.x;
        a.r += b.r;
    }
    return a;
}
// What the glue holds a node with, if all move by z, and with their parents if `up`.
static Six hold(uint i, bool up, uint pieces, device const uint *first, device const Link *held,
                device const Glue *glue, device const uint *alive, device const float *sag, device const Node *nodes,
                device const uint *starts, device const Hold *holds, device const Six *z) {
    Six me = up ? lifted(i, nodes, z) : z[i];
    float3 f = 0, m = 0;
    if (i < pieces) {
        f = sag[i] * me.x.xyz;
        for (uint e = first[i]; e < first[i + 1]; e++) {
            uint k = held[e].item >> 1, o = held[e].other;
            if (alive[k]) strain(glue[k], held[e].item & 1, me, up ? lifted(o, nodes, z) : z[o], f, m);
        }
    } else
        for (uint e = starts[i]; e < starts[i + 1]; e++) {
            device const Hold &h = holds[e];
            Six it = up ? lifted(h.other, nodes, z) : z[h.other];
            float3 d = me.r.xyz - it.r.xyz;
            float3 F = h.stiff * gap(me.x.xyz, me.r.xyz, h.arm, it.x.xyz, it.r.xyz, h.far, 0);
            f += F;
            m += cross(float3(h.arm), F) + float3(h.turn[0] * d.x + h.turn[3] * d.y + h.turn[4] * d.z,
                                                  h.turn[3] * d.x + h.turn[1] * d.y + h.turn[5] * d.z,
                                                  h.turn[4] * d.x + h.turn[5] * d.y + h.turn[2] * d.z);
        }
    return Six{float4(f, 0), float4(m, 0)};
}
static void calm_one(Layer l, device const Node *nodes, device const uint *kin, device const float *halves,
                     device const Six *y, device Six *z, uint id) {
    if (id >= l.count) return;
    uint i = l.base + id;
    device const Node &n = nodes[i];
    if (!held_by(n)) {
        z[i] = Six{0, 0};
        return;
    }
    Six a = undo(n, kin, halves, y);
    float k = n.parent == NONE ? 1 : EASY;
    z[i] = Six{a.x * k, a.r * k};
}
kernel void calm(constant Layer &l [[buffer(0)]], device const Node *nodes [[buffer(1)]],
                 device const uint *kin [[buffer(2)]], device const float *halves [[buffer(3)]],
                 device const Six *y [[buffer(4)]], device Six *z [[buffer(5)]], uint id [[thread_position_in_grid]]) {
    calm_one(l, nodes, kin, halves, y, z, id);
}
static void leave_one(device const uint *first, device const Link *held, device const Glue *glue,
                      device const uint *alive, device const float *sag, device const Node *nodes, Layer l,
                      device const uint *starts, device const Hold *holds, device const Six *r, device const Six *z,
                      device Six *t, uint id) {
    if (id >= l.count) return;
    uint i = l.base + id;
    if (nodes[i].parent == NONE) {
        t[i] = Six{0, 0};
        return;
    }
    Six h = hold(i, l.up, l.pieces, first, held, glue, alive, sag, nodes, starts, holds, z);
    t[i] = Six{r[i].x - h.x, r[i].r - h.r};
}
kernel void leave(NET, constant Layer &l [[buffer(0)]], device const uint *starts [[buffer(7)]],
                  device const Hold *holds [[buffer(8)]], device const Six *r [[buffer(9)]],
                  device const Six *z [[buffer(10)]], device Six *t [[buffer(11)]],
                  uint id [[thread_position_in_grid]]) {
    leave_one(first, held, glue, alive, sag, nodes, l, starts, holds, r, z, t, id);
}
static void hand_up_one(Layer l, device const Node *nodes, device const uint *kin, device const uint2 *brood,
                        device const Six *t, device Six *r, uint id) {
    if (id >= l.count) return;
    uint p = l.base + id;
    float3 f = 0, m = 0;
    for (uint k = 0; k < brood[p].y; k++) {
        uint i = kin[brood[p].x + k];
        f += t[i].x.xyz;
        m += t[i].r.xyz + cross(float3(nodes[i].arm), t[i].x.xyz);
    }
    r[p] = Six{float4(f, 0), float4(m, 0)};
}
kernel void hand_up(constant Layer &l [[buffer(0)]], device const Node *nodes [[buffer(1)]],
                    device const uint *kin [[buffer(2)]], device const uint2 *brood [[buffer(3)]],
                    device const Six *t [[buffer(4)]], device Six *r [[buffer(5)]],
                    uint id [[thread_position_in_grid]]) {
    hand_up_one(l, nodes, kin, brood, t, r, id);
}
static void calm_up_one(Layer l, device const Node *nodes, device const uint *kin, device const float *halves,
                        device const Six *r, device Six *z, device const Six *y, device float2 *dots,
                        device const Six *q, uint id) {
    if (id >= l.count) return;
    uint i = l.base + id;
    device const Node &n = nodes[i];
    if (n.parent != NONE) {
        Six a = undo(n, kin, halves, y), b = ride(n, z);
        z[i].x += b.x + EASY * a.x;
        z[i].r += b.r + EASY * a.r;
    }
    if (i < l.pieces)
        dots[i] = float2(dot(r[i].x, z[i].x) + dot(r[i].r, z[i].r), dot(q[i].x, z[i].x) + dot(q[i].r, z[i].r));
}
kernel void calm_up(constant Layer &l [[buffer(0)]], device const Node *nodes [[buffer(1)]],
                    device const uint *kin [[buffer(2)]], device const float *halves [[buffer(3)]],
                    device const Six *r [[buffer(4)]], device Six *z [[buffer(5)]], device const Six *y [[buffer(6)]],
                    device float2 *dots [[buffer(7)]], device const Six *q [[buffer(8)]],
                    uint id [[thread_position_in_grid]]) {
    calm_up_one(l, nodes, kin, halves, r, z, y, dots, q, id);
}
kernel void add_up(constant uint &n [[buffer(0)]], device const float2 *x [[buffer(1)]],
                   device float2 *sum [[buffer(2)]], uint b [[thread_position_in_grid]]) {
    if (b * 256 >= n) return;
    float2 s = 0;
    for (uint i = b * 256, e = min(i + 256, n); i < e; i++) s += x[i];
    sum[b] = s;
}
// k: r.z now, p.Ap, r.z before, alpha, beta, energy of the answer so far, how it ended (0 not yet, 1 solved, 2 broken
// down, 3 not a number), rounds, and the first round, if any, in which p.Ap was not above nothing, with p.Ap and p.r
// there: the solve then starts in a new direction. Broken down: r.z below nothing, which cannot be if the glue and the
// sweep are what they should be. What is not a number is told by its bits, since the compiler may take it that there is
// none. r.z is about the energy of the error. Going on after it has sunk below what the numbers can hold would do harm.
// Rounding makes the sweep not quite symmetric. So nothing is taken for granted that would follow if it were: `beta`
// makes the new direction independent of the last by what it is, z.Ap (Notay 2000, flexible conjugate gradients).
static bool none(float x) { return (as_type<uint>(x) & 0x7f800000u) == 0x7f800000u; }
static void settle_rz(float2 s, float2 enough, device float *k, device const uint *all, device uint *now) {
    if (enough.x < 0) {
        k[0] = s.x;
        k[5] = k[6] = k[7] = k[8] = k[9] = k[10] = 0;
        for (uint i = 0; i < 48; i++) now[i] = all[i];
        return;
    }
    float bound = max(enough.x, enough.y * k[5]);
    k[2] = k[0];
    k[0] = s.x;
    if (k[6] == 0) k[6] = none(s.x) || none(s.y) || none(k[5]) ? 3 : s.x < -bound ? 2 : s.x > bound ? 0 : 1;
    if (k[6] > 0)
        for (uint i = 0; i < 48; i += 3) now[i] = 0; // no more threads for the rounds left
    k[4] = k[6] == 0 && k[7] > 1 && k[1] > 0 ? -s.y / k[1] : 0;
}
kernel void keep_rz(constant uint &n [[buffer(0)]], constant float2 &enough [[buffer(1)]],
                    device const float2 *sum [[buffer(2)]], device float *k [[buffer(3)]],
                    device const uint *all [[buffer(4)]], device uint *now [[buffer(5)]],
                    uint b [[thread_position_in_grid]]) {
    if (b > 0) return;
    float2 s = 0;
    for (uint i = 0; i < n; i++) s += sum[i];
    settle_rz(s, enough, k, all, now);
}
static void settle_pq(float2 s, device float *k) {
    k[1] = s.x;
    k[3] = s.x > 0 && k[6] == 0 ? s.y / s.x : 0;
    k[5] += k[3] * s.y;
    if (k[6] == 0) {
        k[7] += 1;
        k[6] = none(s.x) || none(s.y) ? 3 : 0;
        if (k[8] == 0 && (s.x < 0 || (s.x == 0 && s.y != 0))) {
            k[8] = k[7];
            k[9] = s.x;
            k[10] = s.y;
        }
    }
}
kernel void keep_pq(constant uint &n [[buffer(0)]], device const float2 *sum [[buffer(1)]],
                    device float *k [[buffer(2)]], uint b [[thread_position_in_grid]]) {
    if (b > 0) return;
    float2 s = 0;
    for (uint i = 0; i < n; i++) s += sum[i];
    settle_pq(s, k);
}
// `low` is what rounding takes from u.
static void ease_one(uint n, device const float *k, device Six *u, device Six *r, device const Six *p,
                     device const Six *q, device Six *low, uint i) {
    if (i >= n) return;
    float3 a = low[i].x.xyz, b = low[i].r.xyz;
    u[i].x.xyz = add_product(u[i].x.xyz, float3(k[3]), p[i].x.xyz, a);
    u[i].r.xyz = add_product(u[i].r.xyz, float3(k[3]), p[i].r.xyz, b);
    low[i] = Six{float4(a, 0), float4(b, 0)};
    r[i].x -= k[3] * q[i].x;
    r[i].r -= k[3] * q[i].r;
}
kernel void ease(constant uint &n [[buffer(0)]], device const float *k [[buffer(1)]], device Six *u [[buffer(2)]],
                 device Six *r [[buffer(3)]], device const Six *p [[buffer(4)]], device const Six *q [[buffer(5)]],
                 device Six *low [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    ease_one(n, k, u, r, p, q, low, i);
}
static void aim_on_one(uint n, device const float *k, device const Six *z, device Six *p, uint i) {
    if (i >= n) return;
    p[i].x = z[i].x + k[4] * p[i].x;
    p[i].r = z[i].r + k[4] * p[i].r;
}
kernel void aim_on(constant uint &n [[buffer(0)]], device const float *k [[buffer(1)]],
                   device const Six *z [[buffer(2)]], device Six *p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    aim_on_one(n, k, z, p, i);
}
// The connected parts as `Layers::update` writes them.
struct Parts {
    uint parts, blocks;
    device const uint *part, *order, *block, *firsts;
};
static Parts parts_in(device const uint *net, uint n) {
    Parts m;
    m.parts = net[0];
    m.blocks = net[1];
    m.part = net + 4;
    m.order = m.part + n;
    m.block = m.order + n;
    m.firsts = m.block + 2 * m.blocks;
    return m;
}
static float2 share_of(Parts m, float2 enough) { return float2(0.5f * enough.x / max(m.parts, 1u), 0.5f * enough.y); }
static void part_sum_one(Parts m, device const float2 *dots, device float2 *some, uint id) {
    float2 a = 0;
    for (uint i = m.block[id * 2], e = i + m.block[id * 2 + 1]; i < e; i++) a += dots[m.order[i]];
    some[id] = a;
}
static float2 part_all(Parts m, device const float2 *some, uint id) {
    float2 s = 0;
    for (uint b = m.firsts[id]; b < m.firsts[id + 1]; b++) s += some[b];
    return s;
}
static void start_all_one(device float *k) {
    for (uint i = 0; i < 12; i++) k[i] = 0;
    k[7] = 1;
}
// Between two parts nothing acts, so each goes its own way: how far, where to next, and when to stop. One step length
// for all would be a compromise, and the hardest part would set the pace for the others. `kp` holds for each part what
// `k` holds for all (see `settle_rz`). A part stops at its share of half of what is allowed; all have ended when what
// is left in all of them together is allowed, by the same measure as ever.
static void part_rz_one(float2 s, float2 enough, float wide, bool start, device float *k) {
    if (start) {
        k[0] = s.x;
        for (uint i = 1; i < 12; i++) k[i] = 0;
        return;
    }
    if (k[6] != 0) {
        k[4] = 0;
        return;
    }
    float bound = max(enough.x, enough.y * k[5]);
    k[2] = k[0];
    k[0] = s.x;
    k[6] = none(s.x) || none(s.y) || none(k[5]) ? 3 : s.x > bound ? 0 : s.x < -max(bound, wide) ? 2 : 1;
    k[4] = k[6] == 0 && k[7] > 1 && k[1] > 0 ? -s.y / k[1] : 0;
}
static void part_pq_one(float2 s, device float *k) {
    if (k[6] != 0) {
        k[3] = 0;
        return;
    }
    k[1] = s.x;
    k[3] = s.x > 0 ? s.y / s.x : 0;
    k[5] += k[3] * s.y;
    k[7] += 1;
    if (none(s.x) || none(s.y)) k[6] = 3;
    if (k[8] == 0 && (s.x < 0 || (s.x == 0 && s.y != 0))) {
        k[8] = k[7];
        k[9] = s.x;
        k[10] = s.y;
    }
}
// 64 parts: x what is left, energy, p.Ap, how many go on; r how many broke down, how many are no number, and the first
// round with p.Ap not above 0.
static void part_tot_one(uint parts, device const float *kp, device Six *tot, uint id) {
    float4 a = 0, b = 0;
    for (uint i = id * 64, e = min(i + 64, parts); i < e; i++) {
        device const float *k = kp + i * 12;
        a += float4(fabs(k[0]), k[5], k[1], k[6] == 0 ? 1.0f : 0.0f);
        b.x += k[6] == 2 ? 1.0f : 0.0f;
        b.y += k[6] == 3 ? 1.0f : 0.0f;
        if (b.z == 0) b.z = k[8];
    }
    tot[id] = Six{a, b};
}
static void settle_all_one(uint chunks, float enough, float least, device const Six *tot, device float *k) {
    float4 a = 0, b = 0;
    for (uint i = 0; i < chunks; i++) {
        a += tot[i].x;
        b.x += tot[i].r.x;
        b.y += tot[i].r.y;
        if (b.z == 0) b.z = tot[i].r.z;
    }
    k[0] = a.x;
    k[5] = a.y;
    k[1] = a.z;
    if (k[8] == 0) k[8] = b.z;
    float bound = max(enough, least * a.y);
    k[11] = bound;
    k[6] = b.y > 0 || none(a.x) || none(a.y) ? 3 : a.x <= bound ? 1 : a.w > 0 ? 0 : b.x > 0 ? 2 : 1;
    if (k[6] == 0) k[7] += 1;
}
kernel void part_sum(constant uint &n [[buffer(0)]], device const uint *net [[buffer(1)]],
                     device const float2 *dots [[buffer(2)]], device float2 *some [[buffer(3)]],
                     uint id [[thread_position_in_grid]]) {
    Parts m = parts_in(net, n);
    if (id < m.blocks) part_sum_one(m, dots, some, id);
}
// `enough` below nothing: the first sums of a solve.
kernel void part_rz(constant uint &n [[buffer(0)]], constant float2 &enough [[buffer(1)]],
                    device const uint *net [[buffer(2)]], device const float2 *some [[buffer(3)]],
                    device const float *k [[buffer(4)]], device float *kp [[buffer(5)]],
                    uint id [[thread_position_in_grid]]) {
    Parts m = parts_in(net, n);
    if (id < m.parts) part_rz_one(part_all(m, some, id), share_of(m, enough), k[11], enough.x < 0, kp + id * 12);
}
kernel void part_pq(constant uint &n [[buffer(0)]], device const uint *net [[buffer(1)]],
                    device const float2 *some [[buffer(2)]], device float *kp [[buffer(3)]],
                    uint id [[thread_position_in_grid]]) {
    Parts m = parts_in(net, n);
    if (id < m.parts) part_pq_one(part_all(m, some, id), kp + id * 12);
}
kernel void part_tot(device const uint *net [[buffer(0)]], device const float *kp [[buffer(1)]],
                     device Six *tot [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    if (id * 64 < net[0]) part_tot_one(net[0], kp, tot, id);
}
// `now`: no more threads for the rounds left.
kernel void settle_all(constant float2 &enough [[buffer(0)]], device const uint *net [[buffer(1)]],
                       device const Six *tot [[buffer(2)]], device float *k [[buffer(3)]],
                       device uint *now [[buffer(4)]], uint id [[thread_position_in_grid]]) {
    if (id > 0) return;
    settle_all_one((net[0] + 63) / 64, enough.x, enough.y, tot, k);
    if (k[6] != 0)
        for (uint i = 0; i < 60; i += 3) now[i] = 0;
}
kernel void start_all(device float *k [[buffer(0)]], device const uint *all [[buffer(1)]],
                      device uint *now [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    if (id > 0) return;
    start_all_one(k);
    for (uint i = 0; i < 60; i++) now[i] = all[i];
}
kernel void part_ease(constant uint &n [[buffer(0)]], device const uint *net [[buffer(1)]],
                      device const float *kp [[buffer(2)]], device Six *u [[buffer(3)]], device Six *r [[buffer(4)]],
                      device const Six *p [[buffer(5)]], device const Six *q [[buffer(6)]],
                      device Six *low [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    if (i < n) ease_one(n, kp + net[4 + i] * 12, u, r, p, q, low, i);
}
kernel void part_aim(constant uint &n [[buffer(0)]], device const uint *net [[buffer(1)]],
                     device const float *kp [[buffer(2)]], device const Six *z [[buffer(3)]],
                     device Six *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i < n) aim_on_one(n, kp + net[4 + i] * 12, z, p, i);
}
// What is truly left of the load, `r` holding the whole of it. What `ease` carries along is so only up to rounding,
// which adds up over many rounds.
kernel void anew(constant Step &s [[buffer(0)]], NET, device const Six *u [[buffer(7)]],
                 device const Six *low [[buffer(8)]], device Six *r [[buffer(9)]], uint i [[thread_position_in_grid]]) {
    if (i >= s.bodies || !held_by(nodes[i])) return;
    Six a = u[i], c = low[i];
    float3 f = sag[i] * (a.x.xyz + c.x.xyz), m = 0;
    for (uint e = first[i]; e < first[i + 1]; e++) {
        uint k = held[e].item >> 1, o = held[e].other;
        if (!alive[k]) continue;
        device const Glue &g = glue[k];
        bool t = held[e].item & 1;
        float3 la = t ? float3(g.lb) : float3(g.la), lb = t ? float3(g.la) : float3(g.lb);
        Six b = u[o], d = low[o];
        float3 F = g.stiff * gap(a.x.xyz, a.r.xyz, la, b.x.xyz, b.r.xyz, lb,
                                 c.x.xyz + cross(c.r.xyz, la) - d.x.xyz - cross(d.r.xyz, lb));
        f += F;
        m += cross(la, F) + g.stiff * g.area / 12 * ((a.r.xyz - b.r.xyz) + (c.r.xyz - d.r.xyz));
    }
    r[i].x.xyz -= f;
    r[i].r.xyz -= m;
}
// Instead of the sweep, when that has failed: each piece alone, all others standing still. Slow, but it takes nothing
// for granted.
kernel void alone(constant Step &s [[buffer(0)]], NET, device const Six *r [[buffer(7)]], device Six *z [[buffer(8)]],
                  device const Six *q [[buffer(9)]], device float2 *dots [[buffer(10)]],
                  uint i [[thread_position_in_grid]]) {
    if (i >= s.bodies) return;
    if (!held_by(nodes[i])) {
        z[i] = Six{0, 0};
        dots[i] = 0;
        return;
    }
    float3x3 L = float3x3(sag[i]), X = float3x3(0), A = float3x3(0);
    for (uint e = first[i]; e < first[i + 1]; e++) {
        uint b = held[e].item >> 1;
        if (!alive[b]) continue;
        device const Glue &g = glue[b];
        float3 a = held[e].item & 1 ? float3(g.lb) : float3(g.la);
        float k = g.stiff, t = k * g.area / 12;
        L += float3x3(k);
        X += k * float3x3(float3(0, a.z, -a.y), float3(-a.z, 0, a.x), float3(a.y, -a.x, 0));
        A += k * (float3x3(dot(a, a)) - float3x3(a * a.x, a * a.y, a * a.z)) + float3x3(t);
    }
    // In shares of its own stiffness and size, which keeps all numbers near 1.
    float k = L[0][0], w = sqrt((A[0][0] + A[1][1] + A[2][2]) / k);
    float3 x, t;
    solve6(L * (1 / k), X * (1 / (k * w)), A * (1 / (k * w * w)), r[i].x.xyz / k, r[i].r.xyz / (k * w), x, t);
    z[i] = Six{float4(x, 0), float4(t / w, 0)};
    dots[i] = float2(dot(r[i].x, z[i].x) + dot(r[i].r, z[i].r), dot(q[i].x, z[i].x) + dot(q[i].r, z[i].r));
}
// How close each bond is to failing by pulling, pressing, bending or shearing: 1 is failure. A bond acts like a square
// bar.
kernel void test(device const Glue *glue [[buffer(0)]], device const uint *alive [[buffer(1)]],
                 device const Six *u [[buffer(2)]], device float *near [[buffer(3)]],
                 device const Six *low [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    near[i] = 0;
    if (!alive[i]) return;
    device const Glue &g = glue[i];
    float3 F = 0, M = 0, n = g.n;
    Six a = u[g.a], b = u[g.b], c = low[g.a], d = low[g.b];
    F = g.stiff * gap(a.x.xyz, a.r.xyz, g.la, b.x.xyz, b.r.xyz, g.lb,
                      c.x.xyz + cross(c.r.xyz, float3(g.la)) - d.x.xyz - cross(d.r.xyz, float3(g.lb)));
    M = g.stiff * g.area / 12 * ((a.r.xyz - b.r.xyz) + (c.r.xyz - d.r.xyz));
    // n points from a to b: when they are pulled apart, a lags behind.
    float w = sqrt(g.area), pull = -dot(F, n) / g.area, bend = 6 * length(M - n * dot(M, n)) / (g.area * w),
          slip = length(F - n * dot(F, n)) / g.area + 4.8 * abs(dot(M, n)) / (g.area * w);
    near[i] = max3((pull + bend) / g.strength, (bend - pull) * g.press, slip / (g.shear + 0.6 * max(-pull, 0.0f)));
}
// A short knock needs more force than a steady load: a bond fails once its overload, times how long it lasted, reaches
// the material's toughness (Tuler and Butcher). Only the worst bond of a piece fails at once: the load then moves on,
// and cracks run.
kernel void tear(constant Step &s [[buffer(0)]], device const Glue *glue [[buffer(1)]],
                 device uint *alive [[buffer(2)]], device const float *near [[buffer(3)]],
                 device const uint *first [[buffer(4)]], device const Link *held [[buffer(5)]],
                 device const uint *owner [[buffer(6)]], device const Pose *body [[buffer(7)]],
                 device const Pose *pose [[buffer(8)]], device const Motion *speed [[buffer(9)]],
                 device Broke *broke [[buffer(10)]], device Stats &stats [[buffer(11)]],
                 device float *harm [[buffer(12)]], uint i [[thread_position_in_grid]]) {
    if (near[i] <= 1) return;
    harm[i] += (near[i] - 1) * s.dt;
    if (harm[i] < s.tough) return;
    device const Glue &g = glue[i];
    for (int side = 0; side < 2; side++) {
        uint p = side ? g.b : g.a;
        for (uint e = first[p]; e < first[p + 1]; e++) {
            uint k = held[e].item >> 1;
            if (near[k] > near[i] || (near[k] == near[i] && k < i)) return;
        }
    }
    alive[i] = 0;
    float3 r = turn(body[owner[g.a]].q, float3(g.la));
    uint k = atomic_fetch_add_explicit(&stats.broke, 1, memory_order_relaxed);
    broke[k] = Broke{i, pose[g.a].p.xyz + r, speed[g.a].v.xyz + cross(speed[g.a].w.xyz, r), g.area};
}
