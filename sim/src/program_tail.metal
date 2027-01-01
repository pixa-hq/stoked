
// ---- How the engine runs a program: on the coarse motion grid and on the fine smoke grid.
struct EngineEnv {
    float4 origin;
    float time, dt, frame, coarse_h, fine_h;
    int tiles_x, tiles_y, ages;
    int4 coarse, fine;
    float4 color;
};
static int engine_at(int3 c, int3 n) { return ((c.z + 1) * (n.y + 2) + c.y + 1) * (n.x + 2) + c.x + 1; }
constexpr sampler engine_linear(coord::normalized, filter::linear, address::clamp_to_edge);
// What broken pieces do at q.p.
static void engine_near(thread Point &q, constant EngineEnv &e, texture3d<float> filled, texture3d<float> harm) {
    q.solid = q.broke = q.hit = q.blast = q.crush = 0;
    q.solid_v = 0;
    if (filled.get_width() < 2) return;
    float3 at = (q.p - e.origin.xyz) / (float3(e.coarse.xyz) * e.coarse_h);
    if (any(at < 0) || any(at > 1)) return;
    float4 a = filled.sample(engine_linear, at), b = harm.sample(engine_linear, at);
    q.solid = a.w;
    q.solid_v = a.xyz / max(a.w, 1e-6f);
    q.broke = b.x;
    q.hit = b.y;
    q.blast = b.z;
    q.crush = b.w;
}
static float engine_ok(float x) { return isfinite(x) ? x : 0.0; }

kernel void user_react(constant EngineEnv &e [[buffer(0)]], texture3d<float, access::read> engine_marks [[texture(11)]],
                       constant Params &P [[buffer(1)]], texture3d<float> engine_random [[texture(5)]],
                       texture3d<float> engine_filled [[texture(6)]], texture3d<float> engine_harm [[texture(7)]],
                       device float *smoke [[buffer(2)]], device float *heat [[buffer(3)]],
                       device float *flame [[buffer(4)]], device float *s [[buffer(5)]],
                       device const uchar *solid [[buffer(6)]], device const float *u [[buffer(7)]],
                       device const float *v [[buffer(8)]], device const float *w [[buffer(9)]],
                       device uchar *made [[buffer(10)]], device atomic_uint *faults [[buffer(11)]],
                       uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id), n = e.coarse.xyz;
    int i = engine_at(c, n), row = n.x + 2, slab = row * (n.y + 2);
    int flat = (c.z * n.y + c.y) * n.x + c.x;
    float3 before = float3(smoke[i], heat[i], flame[i]);
    // Looks at what the flow has carried, before the program sees it: that turns what is no number into 0, and the
    // solver would never know. By the bits: with fast math `isfinite` may be taken for always true.
    auto odd = [&](float x) { return (as_type<uint>(x) & 0x7f800000u) == 0x7f800000u; };
    if (odd(u[i]) || odd(v[i]) || odd(w[i]) || odd(before.x) || odd(before.y) || odd(before.z))
        atomic_fetch_add_explicit(faults, 1, memory_order_relaxed);
    if (solid[i]) {
        s[i] = 0;
        made[flat] = 0;
        return;
    }
    Gas g{before.x, before.y, before.z, 0};
    if (engine_marks.get_width() > 1) {
        float2 k = engine_marks.read(id).xy;
        g.dye = k.x;
        g.age = k.y;
    }
    Point q{e.origin.xyz + (float3(c) + 0.5) * e.coarse_h,
            0.5 * float3(u[i] + u[i + 1], v[i] + v[i + row], w[i] + w[i + slab]), e.time, e.dt, e.frame};
    engine_near(q, e, engine_filled, engine_harm);
    EngineProgram{engine_random}.react(g, q, P);
    smoke[i] = max(engine_ok(g.smoke), 0.0);
    heat[i] = engine_ok(g.heat);
    flame[i] = max(engine_ok(g.flame), 0.0);
    s[i] = engine_ok(g.expand);
    // Gas that was here already keeps its tile awake by itself.
    made[flat] = smoke[i] > before.x + 1e-5 || heat[i] > before.y + 1e-3 || flame[i] > before.z + 1e-5;
}
kernel void user_push(constant EngineEnv &e [[buffer(0)]], texture3d<float, access::read> engine_marks [[texture(11)]],
                      constant Params &P [[buffer(1)]], texture3d<float> engine_random [[texture(5)]],
                      texture3d<float> engine_filled [[texture(6)]], texture3d<float> engine_harm [[texture(7)]],
                      constant int &axis [[buffer(2)]], device float *u0 [[buffer(3)]], device float *u1 [[buffer(4)]],
                      device float *u2 [[buffer(5)]], device const float *smoke [[buffer(6)]],
                      device const float *heat [[buffer(7)]], device const float *flame [[buffer(8)]],
                      uint3 id [[thread_position_in_grid]]) {
    // Vectors are not indexed by `axis`: that would keep them in memory.
    int3 way = int3(axis == 0, axis == 1, axis == 2), c = int3(id), n = e.coarse.xyz, hi = min(c, n - 1),
         lo = max(c - way, 0);
    int a = engine_at(hi, n), b = engine_at(lo, n), i = engine_at(c, n), row = n.x + 2, slab = row * (n.y + 2);
    device float *all[3] = {u0, u1, u2};
    int step[3] = {1, row, slab};
    // Velocity on this face: ours exactly, the others averaged from the cells either side.
    float3 v;
    for (int k = 0; k < 3; k++)
        v[k] = k == axis ? all[k][i] : 0.25 * (all[k][a] + all[k][a + step[k]] + all[k][b] + all[k][b + step[k]]);
    float3 off = 0.5 - 0.5 * float3(way);
    Gas g{0.5 * (smoke[a] + smoke[b]), 0.5 * (heat[a] + heat[b]), 0.5 * (flame[a] + flame[b]), 0};
    if (engine_marks.get_width() > 1) {
        float2 k = engine_marks.read(uint3(hi)).xy, l = engine_marks.read(uint3(lo)).xy;
        g.dye = 0.5 * (k.x + l.x);
        // The age of the smoke, not of the clean air beside it.
        g.age = g.smoke > 1e-6 ? 0.5 * (k.y * smoke[a] + l.y * smoke[b]) / g.smoke : 0.0f;
    }
    Point q{e.origin.xyz + (float3(c) + off) * e.coarse_h, v, e.time, e.dt, e.frame};
    engine_near(q, e, engine_filled, engine_harm);
    EngineProgram{engine_random}.push(v, g, q, P);
    // Pieces drag the gas along; pressure then sends it around them and out of their way.
    v = mix(q.solid_v, v, exp(-1200 * e.dt * q.solid));
    // No program may outrun the solver: 1000 cells a second is far past anything visible.
    (axis == 0   ? u0
     : axis == 1 ? u1
                 : u2)[i] = clamp(engine_ok(axis == 0   ? v.x
                                            : axis == 1 ? v.y
                                                        : v.z),
                                  -1000 * e.coarse_h, 1000 * e.coarse_h);
}

// The smoke is kept in 16 bits, three digits, and writing cuts off the rest. What a program adds or takes in a short
// step may be less than the last digit, so that digit is drawn: up or down by chance in proportion, right on average.
// As `fit` in detail.metal does for carrying. What the program left alone stays as it is.
static float4 engine_drawn(float4 x, uint3 c, float time) {
    uint r = c.x * 73856093u ^ c.y * 19349663u ^ c.z * 83492791u ^ as_type<uint>(time) * 2654435761u ^ 4u * 0x9e3779b9u;
    for (int k = 0; k < 4; k++) {
        r = r * 747796405u + 2891336453u;
        uint q = ((r >> ((r >> 28) + 4)) ^ r) * 277803737u;
        q ^= q >> 22;
        float near = float(half(x[k])), off = x[k] - near;
        if (!(x[k] > 0) || off == 0 || near > 60000) continue;
        ushort b = as_type<ushort>(half(near));
        float next = float(as_type<half>(ushort(off > 0 ? b + 1 : b - 1)));
        x[k] = float(q >> 8) / 16777216 * abs(next - near) < abs(off) ? next : near;
    }
    return x;
}
// A source narrower than a coarse cell may lie between the middles that `user_react` asks. So where the fine grid
// sleeps, the fine cells are asked as well, and a coarse cell in which one of them gives something off wakes its tile.
// Runs before `wake`. Only an eighth of them each step, others in the cell beside: a source is found at most eight
// steps late, a long one at once. In the first step all are asked.
kernel void user_seek(constant EngineEnv &e [[buffer(0)]], constant Params &P [[buffer(1)]],
                      texture3d<float> engine_random [[texture(5)]], texture3d<float> engine_filled [[texture(6)]],
                      texture3d<float> engine_harm [[texture(7)]], device const uchar *solid [[buffer(2)]],
                      device const uchar *awake [[buffer(3)]], device uchar *made [[buffer(4)]],
                      texture3d<float> big [[texture(0)]], uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id), m = e.coarse.xyz, n = e.fine.xyz;
    int flat = (c.z * m.y + c.y) * m.x + c.x, ratio = n.x / m.x;
    if (made[flat] || ratio < 2) return;
    int3 a = c * ratio / 8, b = (c * ratio + ratio - 1) / 8;
    if (awake[(a.z * e.tiles_y + a.y) * e.tiles_x + a.x] && awake[(b.z * e.tiles_y + b.y) * e.tiles_x + b.x]) return;
    EngineProgram program{engine_random};
    int step = int(e.time / e.dt + 0.5), every = step < 2 ? 1 : 8;
    for (int k = (step + c.x + 3 * c.y + 5 * c.z) % every; k < ratio * ratio * ratio; k += every) {
        int3 f = c * ratio + int3(k % ratio, k / ratio % ratio, k / (ratio * ratio));
        if (solid[(f.z * n.y + f.y) * n.x + f.x]) continue;
        float3 at = (float3(f) + 0.5) * e.fine_h;
        Gas g{0, 0, 0, 0, 0, 0};
        Point q{e.origin.xyz + at, big.sample(engine_linear, at / (float3(n) * e.fine_h)).xyz, e.time, e.dt, e.frame};
        engine_near(q, e, engine_filled, engine_harm);
        program.react(g, q, P);
        if (engine_ok(g.smoke) > 1e-4 || engine_ok(g.heat) > 1e-3 || engine_ok(g.flame) > 1e-4) {
            made[flat] = 1;
            return;
        }
    }
}
// Runs on the listed tiles: those with gas, those it can reach, and those where a program gave something off.
kernel void user_react_fine(constant EngineEnv &e [[buffer(0)]], constant Params &P [[buffer(1)]],
                            texture3d<float> engine_random [[texture(5)]],
                            texture3d<float> engine_filled [[texture(6)]], texture3d<float> engine_harm [[texture(7)]],
                            device const uchar *solid [[buffer(2)]], device const uchar *awake [[buffer(3)]],
                            device atomic_uint *held [[buffer(4)]], texture3d<float> big [[texture(0)]],
                            texture3d<float, access::read_write> x [[texture(1)]], texture3d<float> age [[texture(10)]],
                            device atomic_uint *fresh [[buffer(8)]], device const uint *list [[buffer(7)]],
                            uint3 group [[threadgroup_position_in_grid]],
                            uint3 inner [[thread_position_in_threadgroup]]) {
    uint t0 = list[group.x];
    uint3 id = uint3(t0, t0 >> 10, t0 >> 20) % 1024 * 8 + inner;
    int3 c = int3(id), n = e.fine.xyz, t = c / 8;
    int tile = (t.z * e.tiles_y + t.y) * e.tiles_x + t.x;
    bool on = awake[tile];
    if (solid[(c.z * n.y + c.y) * n.x + c.x]) return;
    float3 at = (float3(c) + 0.5) * e.fine_h;
    float4 now = on ? x.read(id) : float4(0);
    Gas g{now.x, now.y, now.z, 0, now.w, e.ages ? age.sample(engine_linear, at / (float3(n) * e.fine_h)).x : 0.0f};
    Point q{e.origin.xyz + at, big.sample(engine_linear, at / (float3(n) * e.fine_h)).xyz, e.time, e.dt, e.frame};
    engine_near(q, e, engine_filled, engine_harm);
    EngineProgram{engine_random}.react(g, q, P);
    float4 next = float4(max(engine_ok(g.smoke), 0.0), engine_ok(g.heat), max(engine_ok(g.flame), 0.0),
                         max(engine_ok(g.dye), 0.0));
    if (!on && all(abs(next) < 1e-4)) return;
    if (next.x > 1e-4 || next.z > 1e-4) atomic_store_explicit(&held[tile], 1, memory_order_relaxed);
#ifndef ENGINE_CUT // Shots that carry the old way are compiled without this: a mere `if` already made the compiler
                   // round their own sums otherwise.
    next = engine_drawn(next, id, e.time);
#endif
    x.write(next, id);
    // New smoke makes what is here younger; `dilute` in detail.metal reads this sum.
    if (e.ages && next.x > now.x) {
        int3 m = e.coarse.xyz, b = c / (n / m);
        float room = 2e9 / pow(float(n.x / m.x), 3.0);
        atomic_fetch_add_explicit(&fresh[(b.z * m.y + b.y) * m.x + b.x], uint(min((next.x - now.x) * 16384, room)),
                                  memory_order_relaxed);
    }
}
kernel void user_look(constant EngineEnv &e [[buffer(0)]], texture3d<float> age [[texture(10)]],
                      texture3d<float> engine_churn [[texture(11)]], texture3d<float> engine_hue [[texture(12)]],
                      constant Params &P [[buffer(1)]], texture3d<float> engine_random [[texture(5)]],
                      texture3d<float> engine_filled [[texture(6)]], texture3d<float> engine_harm [[texture(7)]],
                      device half4 *out [[buffer(2)]], device uchar4 *tint [[buffer(3)]],
                      texture3d<float, access::read> x [[texture(0)]], uint3 id [[thread_position_in_grid]]) {
    int i = (id.z * e.fine.y + id.y) * e.fine.x + id.x;
    float4 now = x.read(id);
    // Haze (`rouse` in detail.metal) is smoke that small eddies have evened out: it takes the place of the lumps it was
    // made from, y being their share. The last thousandth is not worth drawing. 0 without `dusty`.
    float3 engine_at = (float3(id) + 0.5) / float3(e.fine.xyz);
    float4 mixed = engine_churn.sample(engine_linear, engine_at);
    float haze = max(mixed.w - 1e-3, 0.0);
    if (haze > 0) {
        now.xw = now.xw * (1 - saturate(mixed.y)) +
                 haze * float2(1, engine_hue.sample(engine_linear, engine_at).x / mixed.w);
    }
    if (now.x < 1e-4 && now.z < 1e-4) {
        out[i] = 0;
        tint[i] = uchar4(saturate(e.color) * 255 + 0.5);
        return;
    }
    Look l{0, 0, e.color.rgb};
    EngineProgram{engine_random}.look(
        l,
        Gas{now.x, now.y, now.z, 0, now.w,
            e.ages ? age.sample(engine_linear, (float3(id) + 0.5) / float3(e.fine.xyz)).x : 0.0f},
        Point{e.origin.xyz + (float3(id) + 0.5) * e.fine_h, 0, e.time, e.dt, e.frame, 0, 0, 0, 0}, P);
    tint[i] = uchar4(uchar3(saturate(select(float3(0), l.color, isfinite(l.color))) * 255 + 0.5), 255);
    out[i] = half4(half(clamp(engine_ok(l.density), 0.0, 1e4)),
                   half3(clamp(select(float3(0), l.glow, isfinite(l.glow)), 0.0, 1e4)));
}

// Smoke a speck leaves on its way, shared among the eight cells around points less than a cell apart. Whole numbers, so
// that the sum does not depend on which speck came first. It joins the gas in the next step, when its tile is awake.
constant float ENGINE_GRAIN = 65536;
static float engine_draw(uint a, uint b, uint c) {
    uint r = a * 73856093u ^ b * 19349663u ^ c * 83492791u;
    for (int k = 0; k < 2; k++) {
        r = r * 747796405u + 2891336453u;
        r = ((r >> ((r >> 28) + 4)) ^ r) * 277803737u;
        r ^= r >> 22;
    }
    return float(r >> 8) / 16777216;
}
static void engine_trail(constant EngineEnv &e, device atomic_uint *trails, device atomic_uint *held, float3 p,
                         float3 way, float amount, float dye) {
    float far = length(way);
    int n = clamp(int(ceil(far / (0.7 * e.fine_h))), 1, 256);
    float each = min(amount * far / (n * e.fine_h * e.fine_h * e.fine_h), 100.0f) * ENGINE_GRAIN;
    if (!isfinite(each) || each <= 0) return;
    for (int k = 0; k < n; k++) {
        float3 at = (p + way * ((k + 0.5) / n) - e.origin.xyz) / e.fine_h - 0.5, f = at - floor(at);
        for (int c = 0; c < 8; c++) {
            int3 o = int3(c & 1, c >> 1 & 1, c >> 2), q = int3(floor(at)) + o;
            if (any(q < 0) || any(q >= e.fine.xyz)) continue;
            float3 w = mix(1 - f, f, float3(o));
            float part = each * w.x * w.y * w.z;
#ifdef ENGINE_CUT
            uint smoke = uint(part + 0.5);
#else
            uint smoke = uint(
                part + engine_draw(as_type<uint>(p.x) + k, as_type<uint>(p.y) + c,
                                   as_type<uint>(p.z))); // a thin trail is less than one grain a cell: right on average
#endif
            if (smoke == 0) continue;
            int i = 2 * ((q.z * e.fine.y + q.y) * e.fine.x + q.x);
            int3 t = q / 8;
            atomic_fetch_add_explicit(&trails[i], smoke, memory_order_relaxed);
            atomic_fetch_add_explicit(&trails[i + 1], uint(smoke * dye), memory_order_relaxed);
            atomic_store_explicit(&held[(t.z * e.tiles_y + t.y) * e.tiles_x + t.x], 1, memory_order_relaxed);
        }
    }
}
// Smoke left behind by specks in the last step joins the rest. Runs on the listed tiles, after `user_react_fine`.
kernel void user_trails(constant EngineEnv &e [[buffer(0)]], device const uchar *solid [[buffer(2)]],
                        device const uchar *awake [[buffer(3)]], device uint *held [[buffer(4)]],
                        device uint *trails [[buffer(5)]], texture3d<float, access::read_write> x [[texture(0)]],
                        device const uint *list [[buffer(7)]], uint3 group [[threadgroup_position_in_grid]],
                        uint3 inner [[thread_position_in_threadgroup]]) {
    uint t0 = list[group.x];
    uint3 id = uint3(t0, t0 >> 10, t0 >> 20) % 1024 * 8 + inner, t = id / 8;
    int tile = (t.z * e.tiles_y + t.y) * e.tiles_x + t.x, i = (id.z * e.fine.y + id.y) * e.fine.x + id.x;
    if (!awake[tile]) return;
    uint smoke = trails[2 * i], dye = trails[2 * i + 1];
    if (smoke == 0) return;
    trails[2 * i] = trails[2 * i + 1] = 0;
    if (solid[i]) return;
    float4 next = x.read(id) + float4(smoke, 0, 0, dye) / ENGINE_GRAIN;
#ifndef ENGINE_CUT
    next = engine_drawn(next, id, e.time);
#endif
    x.write(next, id);
    held[tile] = 1;
}
struct EngineBit {
    float4 p, v, color;
}; // size, age, life in w
kernel void user_bits(constant EngineEnv &e [[buffer(0)]], constant Params &P [[buffer(1)]],
                      texture3d<float> engine_random [[texture(5)]], texture3d<float> engine_filled [[texture(6)]],
                      texture3d<float> engine_harm [[texture(7)]], device EngineBit *bits [[buffer(2)]],
                      device const EngineEvent *events [[buffer(3)]], device atomic_uint *trails [[buffer(4)]],
                      device atomic_uint *held [[buffer(5)]], texture3d<float> big [[texture(0)]],
                      uint i [[thread_position_in_grid]]) {
    EngineBit x = bits[i];
    Bit b{x.p.xyz, x.v.xyz, x.color.xyz, x.p.w, x.v.w, x.color.w};
    Point q{b.p, 0, e.time, e.dt, e.frame, 0, 0, 0, 0};
    EngineProgram program{engine_random, events};
    if (b.age >= b.life) {
        b = Bit{0, 0, 0.9, 0.05, 0, 0};
        q.p = 0;
        if (!program.shed(b, i, q, P)) {
            bits[i].color.w = 0;
            bits[i].v.w = 0;
            return;
        }
        // Spread births over the step, or specks fall in rows.
        b.p += b.v * e.dt * program.chance(i, 99, e.time);
    } else {
        float3 size = float3(e.coarse.xyz) * e.coarse_h, uvw = (b.p - e.origin.xyz) / size;
        q.v = all(uvw >= 0) && all(uvw <= 1) ? big.sample(engine_linear, uvw).xyz : float3(0);
        engine_near(q, e, engine_filled, engine_harm);
        program.fly(b, q.v, q, P);
        float3 way = b.v * e.dt;
        if (b.trail > 0) engine_trail(e, trails, held, b.p, way, b.trail, saturate(b.dye));
        b.p += way;
        b.age += e.dt;
    }
    bool ok = all(isfinite(b.p)) && all(isfinite(b.v));
    bits[i] = EngineBit{float4(b.p, b.size), float4(b.v, b.age), float4(b.color, ok ? b.life : 0.0)};
}
