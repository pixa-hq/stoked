
// ---- Steel. A reinforced joint whose concrete has cracked is still held by its bars: one at each of four corners of
// the joint. A bar pulls like a stiff spring until it yields, then stretches at the same force, and tears once it has
// stretched too far. Four bars apart from each other also resist bending, and give way to it like a hinge.
struct Tie {
    uint bond;
    float force, stiff, stretch;
    packed_float3 u, v;
}; // force and stiffness of one bar; most it may stretch, m; the corners are at +-u +-v
struct Bars {
    float4 end[4];
}; // how far each far end has crept, in b's axes; w: total stretch, below zero once torn
// One bar's pull for the movement c within the step: `l` is the pull it starts with.
static float3 haul(device const Head &h, Touch t, float3 c, thread float &grip) {
    float3 F = t.kt * c + float3(t.l);
    float len = length(F);
    grip = len > h.most ? h.most / len : 1;
    return F * grip;
}
kernel void tie(constant Step &s [[buffer(0)]], device const Tie *ties [[buffer(1)]], device Bars *bars [[buffer(2)]],
                device const Glue *glue [[buffer(3)]], device const uint *alive [[buffer(4)]],
                device const Pose *pose [[buffer(5)]], device const Pose *body [[buffer(6)]],
                device const uint *owner [[buffer(7)]], device const Mass *mass [[buffer(8)]],
                device Head *heads [[buffer(9)]], device Touch *touches [[buffer(10)]],
                device atomic_uint *degree [[buffer(11)]], uint i [[thread_position_in_grid]]) {
    uint at = s.pairs + i;
    heads[at].count = 0;
    Tie t = ties[i];
    if (alive[t.bond]) return;
    device const Glue &g = glue[t.bond];
    uint ca = owner[g.a], cb = owner[g.b];
    if (ca == cb) return;
    float ma = mass[ca].d.w, mb = mass[cb].d.w;
    if (ma == 0 && mb == 0) return;
    float k0 = (ma == 0 ? mb : mb == 0 ? ma : ma * mb / (ma + mb)) / (s.dt * s.dt), k = min(t.stiff, k0 * s.stiffest);
    float3 oa = pose[g.a].p.xyz - body[ca].p.xyz, ob = pose[g.b].p.xyz - body[cb].p.xyz;
    uint n = 0;
    for (uint c = 0; c < 4; c++) {
        float4 e = bars[i].end[c];
        if (e.w < 0) continue;
        float3 off = (c & 1 ? 1.0 : -1.0) * float3(t.u) + (c & 2 ? 1.0 : -1.0) * float3(t.v),
               ra = oa + turn(body[ca].q, float3(g.la) + off), rb = ob + turn(body[cb].q, float3(g.lb) + off + e.xyz);
        float3 gap = (body[ca].p.xyz - body[cb].p.xyz) + ra - rb;
        float len = length(gap), over = len - t.force / k;
        if (over > 0) {
            float3 creep = gap * (over / len);
            e.xyz += unturn(body[cb].q, creep);
            e.w += over;
            rb += creep;
            gap -= creep;
            if (e.w > t.stretch) e.w = -1;
            bars[i].end[c] = e;
            if (e.w < 0) continue;
        }
        Touch x;
        x.ra = ra;
        x.rb = rb;
        x.kn = x.kt = k;
        x.l = gap * k;
        x.c = 0;
        touches[at * 4 + n++] = x;
    }
    if (n == 0) return;
    Head h{ca, cb, g.a, g.b, 0, n, t.force};
    heads[at] = h;
    if (ma > 0) atomic_fetch_add_explicit(&degree[ca], 1, memory_order_relaxed);
    if (mb > 0) atomic_fetch_add_explicit(&degree[cb], 1, memory_order_relaxed);
}
kernel void tie_link(constant Step &s [[buffer(0)]], device const Head *heads [[buffer(1)]],
                     device const Mass *mass [[buffer(2)]], device const uint *start [[buffer(3)]],
                     device atomic_uint *used [[buffer(4)]], device Link *links [[buffer(5)]],
                     uint id [[thread_position_in_grid]]) {
    uint i = s.pairs + id;
    if (heads[i].count == 0) return;
    uint a = heads[i].a, b = heads[i].b;
    bool fa = mass[a].d.w == 0, fb = mass[b].d.w == 0;
    if (!fa)
        links[start[a] + atomic_fetch_add_explicit(&used[a], 1, memory_order_relaxed)] =
            Link{i * 2, b | (fb ? FIXED : 0)};
    if (!fb)
        links[start[b] + atomic_fetch_add_explicit(&used[b], 1, memory_order_relaxed)] =
            Link{i * 2 + 1, a | (fa ? FIXED : 0)};
}
// What the bars pull on the pieces they end in, for the glue to carry on.
kernel void tie_load(constant Step &s [[buffer(0)]], device const Head *heads [[buffer(1)]],
                     device const Touch *touches [[buffer(2)]], device const Move *move [[buffer(3)]],
                     device const uint *first [[buffer(4)]], device const Mass *own [[buffer(5)]],
                     device const Pose *pose [[buffer(6)]], device const Pose *body [[buffer(7)]],
                     device atomic_int *sum [[buffer(8)]], uint id [[thread_position_in_grid]]) {
    uint i = s.pairs + id;
    if (heads[i].count == 0) return;
    device const Head &h = heads[i];
    Move a = move[h.a], b = move[h.b];
    for (int side = 0; side < 2; side++) {
        uint p = side ? h.pb : h.pa, c = side ? h.b : h.a;
        if (first[p] == first[p + 1] || own[p].d.w == 0) continue;
        float3 o = pose[p].p.xyz - body[c].p.xyz, f = 0, m = 0;
        float unit = own[p].d.w * 0.01, grip;
        for (uint j = 0; j < h.count; j++) {
            Touch t = touches[i * 4 + j];
            float3 F =
                (side ? 1.0 : -1.0) *
                haul(h, t, a.x.xyz + cross(a.r.xyz, float3(t.ra)) - b.x.xyz - cross(b.r.xyz, float3(t.rb)), grip);
            f += F;
            m += cross((side ? float3(t.rb) : float3(t.ra)) - o, F);
        }
        int3 x = int3(clamp(rint(f / unit), -1e8f, 1e8f)), y = int3(clamp(rint(m / unit), -1e8f, 1e8f));
        for (int k = 0; k < 3; k++) {
            atomic_fetch_add_explicit(&sum[p * 6 + k], x[k], memory_order_relaxed);
            atomic_fetch_add_explicit(&sum[p * 6 + 3 + k], y[k], memory_order_relaxed);
        }
    }
}

// ---- Blows. The energy each contact takes out of the motion: its force times how far the pieces closed and slid,
// halfway between the speeds before and after. The force is the one the last solve moved the body with: what the
// contact pushed before that solve, plus its stiffness times the move. (The force stored at the end can be nothing at
// all for a body with many contacts: they stop it by stiffness alone.) Of two bodies the one solved last counts, as it
// saw the other's final move. So this runs after the last solve and before the last `press_on`. Shared by both pieces,
// and all of it to the one that can move if the other cannot. In hundredths of a joule per kilogram, as whole numbers,
// so that the order of adding cannot matter.
struct Toll {
    atomic_uint e;
    atomic_int x, y, z;
};
static bool move_fixed(Mass m) { return m.d.w == 0; }
kernel void knock(constant Step &s [[buffer(0)]], constant uint *args [[buffer(1)]],
                  device const Head *heads [[buffer(2)]], device const Touch *touches [[buffer(3)]],
                  device const Move *move [[buffer(4)]], device const Motion *motion [[buffer(5)]],
                  device const Mass *own [[buffer(6)]], device const Pose *pose [[buffer(7)]],
                  device const Pose *body [[buffer(8)]], device const Shape *shape [[buffer(9)]],
                  device Toll *toll [[buffer(10)]], device const Move *last [[buffer(11)]],
                  device const uchar *color [[buffer(12)]], device packed_float3 *felt [[buffer(13)]],
                  uint i [[thread_position_in_grid]]) {
    if (i >= args[0] || heads[i].count == 0) return;
    device const Head &h = heads[i];
    Move a = move[h.a], b = move[h.b];
    Motion va = motion[h.a], vb = motion[h.b];
    bool fa = move_fixed(own[h.pa]), fb = move_fixed(own[h.pb]), second = fa || (!fb && color[h.b] > color[h.a]);
    Move d = last[second ? h.b : h.a];
    float3 n = h.n;
    float all = 0;
    float3 mid = 0;
    for (uint j = 0; j < h.count; j++) {
        Touch t = touches[i * 4 + j];
        float3 ra = t.ra, rb = t.rb;
        float3 after = a.x.xyz + cross(a.r.xyz, ra) - b.x.xyz - cross(b.r.xyz, rb),
               before = (va.v.xyz + cross(va.w.xyz, ra) - vb.v.xyz - cross(vb.w.xyz, rb)) * s.dt;
        float3 own_move = (second ? -1.0 : 1.0) * (d.x.xyz + cross(d.r.xyz, second ? rb : ra));
        float grip, hold;
        float3 F = press(h, t, after - own_move, s.friction, grip, hold);
        float kt = t.kt * grip, mn = dot(n, own_move);
        F += kt * (own_move - n * mn) + n * (t.kn * hold * mn);
        // For the glue to carry on: no more than what the concrete bears before it crushes.
        float hard = -dot(n, F);
        felt[i * 4 + j] = hard > h.most ? F * (h.most / hard) : F;
        float e = 0.5 * dot(F, before + after);
        all += e;
        mid += e * ra;
    }
    if (!(all > 0)) return;
    mid = mid / all + body[h.a].p.xyz;
    float wa = own[h.pa].d.w, wb = own[h.pb].d.w;
    bool one = wa == 0 || wb == 0;
    for (int side = 0; side < 2; side++) {
        uint p = side ? h.pb : h.pa;
        float w = side ? wb : wa;
        if (w == 0) continue;
        uint e = uint(min(all * (one ? 1.0 : 0.5) / w * 100, 1e6f));
        if (e == 0) continue;
        int3 r = int3(clamp((mid - pose[p].p.xyz) / shape[p].radius, -1.0f, 1.0f) * float(e));
        atomic_fetch_add_explicit(&toll[p].e, e, memory_order_relaxed);
        atomic_fetch_add_explicit(&toll[p].x, r.x, memory_order_relaxed);
        atomic_fetch_add_explicit(&toll[p].y, r.y, memory_order_relaxed);
        atomic_fetch_add_explicit(&toll[p].z, r.z, memory_order_relaxed);
    }
}
