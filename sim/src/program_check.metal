// ---- Runs a program once more and only counts the answers that are no number, which the real kernels of
// program_tail.metal take as 0. They read what those read and write nothing else. `bad`: react, push, react on the fine
// grid, look, specks.
struct EngineBit {
    float4 p, v, color;
};
// By their bits: a compiler that reckons fast may take every number for finite.
static uint engine_odd(float x) { return (as_type<uint>(x) & 0x7f800000u) == 0x7f800000u; }
static uint engine_odd(float3 v) { return engine_odd(v.x) | engine_odd(v.y) | engine_odd(v.z); }
static void engine_tell(device atomic_uint *bad, int which, uint odd) {
    if (odd) atomic_fetch_add_explicit(&bad[which], 1, memory_order_relaxed);
}

kernel void check_react(constant EngineEnv &e [[buffer(0)]],
                        texture3d<float, access::read> engine_marks [[texture(11)]], constant Params &P [[buffer(1)]],
                        texture3d<float> engine_random [[texture(5)]], texture3d<float> engine_filled [[texture(6)]],
                        texture3d<float> engine_harm [[texture(7)]], device const float *smoke [[buffer(2)]],
                        device const float *heat [[buffer(3)]], device const float *flame [[buffer(4)]],
                        device const uchar *solid [[buffer(5)]], device const float *u [[buffer(6)]],
                        device const float *v [[buffer(7)]], device const float *w [[buffer(8)]],
                        device atomic_uint *bad [[buffer(9)]], uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id), n = e.coarse.xyz;
    int i = engine_at(c, n), row = n.x + 2, slab = row * (n.y + 2);
    if (solid[i]) return;
    Gas g{smoke[i], heat[i], flame[i], 0};
    if (engine_marks.get_width() > 1) {
        float2 k = engine_marks.read(id).xy;
        g.dye = k.x;
        g.age = k.y;
    }
    Point q{e.origin.xyz + (float3(c) + 0.5) * e.coarse_h,
            0.5 * float3(u[i] + u[i + 1], v[i] + v[i + row], w[i] + w[i + slab]), e.time, e.dt, e.frame};
    engine_near(q, e, engine_filled, engine_harm);
    EngineProgram{engine_random}.react(g, q, P);
    engine_tell(bad, 0, engine_odd(float3(g.smoke, g.heat, g.flame)) | engine_odd(g.expand));
}
kernel void check_push(constant EngineEnv &e [[buffer(0)]], texture3d<float, access::read> engine_marks [[texture(11)]],
                       constant Params &P [[buffer(1)]], texture3d<float> engine_random [[texture(5)]],
                       texture3d<float> engine_filled [[texture(6)]], texture3d<float> engine_harm [[texture(7)]],
                       constant int &axis [[buffer(2)]], device const float *u0 [[buffer(3)]],
                       device const float *u1 [[buffer(4)]], device const float *u2 [[buffer(5)]],
                       device const float *smoke [[buffer(6)]], device const float *heat [[buffer(7)]],
                       device const float *flame [[buffer(8)]], device atomic_uint *bad [[buffer(9)]],
                       uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id), n = e.coarse.xyz, hi = c, lo = c;
    hi[axis] = min(c[axis], n[axis] - 1);
    lo[axis] = max(c[axis] - 1, 0);
    int a = engine_at(hi, n), b = engine_at(lo, n), i = engine_at(c, n), row = n.x + 2, slab = row * (n.y + 2);
    device const float *all[3] = {u0, u1, u2};
    int step[3] = {1, row, slab};
    float3 v;
    for (int k = 0; k < 3; k++)
        v[k] = k == axis ? all[k][i] : 0.25 * (all[k][a] + all[k][a + step[k]] + all[k][b] + all[k][b + step[k]]);
    float3 off = 0.5;
    off[axis] = 0;
    Gas g{0.5 * (smoke[a] + smoke[b]), 0.5 * (heat[a] + heat[b]), 0.5 * (flame[a] + flame[b]), 0};
    if (engine_marks.get_width() > 1) {
        float2 k = engine_marks.read(uint3(hi)).xy, l = engine_marks.read(uint3(lo)).xy;
        g.dye = 0.5 * (k.x + l.x);
        g.age = g.smoke > 1e-6 ? 0.5 * (k.y * smoke[a] + l.y * smoke[b]) / g.smoke : 0.0f;
    }
    Point q{e.origin.xyz + (float3(c) + off) * e.coarse_h, v, e.time, e.dt, e.frame};
    engine_near(q, e, engine_filled, engine_harm);
    EngineProgram{engine_random}.push(v, g, q, P);
    // Only this part of the answer is used.
    engine_tell(bad, 1, engine_odd(v[axis]));
}
kernel void check_react_fine(constant EngineEnv &e [[buffer(0)]], constant Params &P [[buffer(1)]],
                             texture3d<float> engine_random [[texture(5)]],
                             texture3d<float> engine_filled [[texture(6)]], texture3d<float> engine_harm [[texture(7)]],
                             device const uchar *solid [[buffer(2)]], device const uchar *awake [[buffer(3)]],
                             texture3d<float> big [[texture(0)]], texture3d<float, access::read> x [[texture(1)]],
                             texture3d<float> age [[texture(10)]], device atomic_uint *bad [[buffer(8)]],
                             device const uint *list [[buffer(7)]], uint3 group [[threadgroup_position_in_grid]],
                             uint3 inner [[thread_position_in_threadgroup]]) {
    uint t0 = list[group.x];
    uint3 id = uint3(t0, t0 >> 10, t0 >> 20) % 1024 * 8 + inner;
    int3 c = int3(id), n = e.fine.xyz, t = c / 8;
    if (solid[(c.z * n.y + c.y) * n.x + c.x]) return;
    float3 at = (float3(c) + 0.5) * e.fine_h;
    float4 now = awake[(t.z * e.tiles_y + t.y) * e.tiles_x + t.x] ? x.read(id) : float4(0);
    Gas g{now.x, now.y, now.z, 0, now.w, e.ages ? age.sample(engine_linear, at / (float3(n) * e.fine_h)).x : 0.0f};
    Point q{e.origin.xyz + at, big.sample(engine_linear, at / (float3(n) * e.fine_h)).xyz, e.time, e.dt, e.frame};
    engine_near(q, e, engine_filled, engine_harm);
    EngineProgram{engine_random}.react(g, q, P);
    engine_tell(bad, 2, engine_odd(float3(g.smoke, g.heat, g.flame)) | engine_odd(g.dye));
}
kernel void check_look(constant EngineEnv &e [[buffer(0)]], texture3d<float> age [[texture(10)]],
                       texture3d<float> engine_churn [[texture(11)]], texture3d<float> engine_hue [[texture(12)]],
                       constant Params &P [[buffer(1)]], texture3d<float> engine_random [[texture(5)]],
                       device atomic_uint *bad [[buffer(2)]], texture3d<float, access::read> x [[texture(0)]],
                       uint3 id [[thread_position_in_grid]]) {
    float4 now = x.read(id);
    float3 engine_at = (float3(id) + 0.5) / float3(e.fine.xyz);
    float4 mixed = engine_churn.sample(engine_linear, engine_at);
    float haze = max(mixed.w - 1e-3, 0.0);
    if (haze > 0) {
        now.xw = now.xw * (1 - saturate(mixed.y)) +
                 haze * float2(1, engine_hue.sample(engine_linear, engine_at).x / mixed.w);
    }
    if (now.x < 1e-4 && now.z < 1e-4) return;
    Look l{0, 0, e.color.rgb};
    EngineProgram{engine_random}.look(
        l,
        Gas{now.x, now.y, now.z, 0, now.w,
            e.ages ? age.sample(engine_linear, (float3(id) + 0.5) / float3(e.fine.xyz)).x : 0.0f},
        Point{e.origin.xyz + (float3(id) + 0.5) * e.fine_h, 0, e.time, e.dt, e.frame, 0, 0, 0, 0}, P);
    engine_tell(bad, 3, engine_odd(l.density) | engine_odd(l.glow) | engine_odd(l.color));
}
kernel void check_bits(constant EngineEnv &e [[buffer(0)]], constant Params &P [[buffer(1)]],
                       texture3d<float> engine_random [[texture(5)]], texture3d<float> engine_filled [[texture(6)]],
                       texture3d<float> engine_harm [[texture(7)]], device const EngineBit *bits [[buffer(2)]],
                       device const EngineEvent *events [[buffer(3)]], device atomic_uint *bad [[buffer(4)]],
                       texture3d<float> big [[texture(0)]], uint i [[thread_position_in_grid]]) {
    EngineBit x = bits[i];
    Bit b{x.p.xyz, x.v.xyz, x.color.xyz, x.p.w, x.v.w, x.color.w};
    Point q{b.p, 0, e.time, e.dt, e.frame, 0, 0, 0, 0};
    EngineProgram program{engine_random, events};
    if (b.age >= b.life) {
        b = Bit{0, 0, 0.9, 0.05, 0, 0};
        q.p = 0;
        if (!program.shed(b, i, q, P)) return;
    } else {
        float3 uvw = (b.p - e.origin.xyz) / (float3(e.coarse.xyz) * e.coarse_h);
        q.v = all(uvw >= 0) && all(uvw <= 1) ? big.sample(engine_linear, uvw).xyz : float3(0);
        engine_near(q, e, engine_filled, engine_harm);
        program.fly(b, q.v, q, P);
    }
    engine_tell(bad, 4, engine_odd(b.p) | engine_odd(b.v) | engine_odd(b.color) | engine_odd(b.size));
}
