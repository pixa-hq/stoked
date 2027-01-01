
struct EngineSea {
    int4 n, nb;
    float4 origin;
    float h, time, dt, frame;
    uint step, count, room;
    int open;
};
static int engine_at(int3 c, int3 n) { return ((c.z + 1) * (n.y + 2) + c.y + 1) * (n.x + 2) + c.x + 1; }
static float3 engine_ok(float3 v, float h) { return clamp(select(float3(0), v, isfinite(v)), -5000 * h, 5000 * h); }
// Distance at the middle of a cell, in cells.
static float engine_wall(device const float *dist, int3 c, int3 n) {
    int i = engine_at(c, n), y = n.x + 2, z = y * (n.y + 2);
    return 0.125 * (dist[i] + dist[i + 1] + dist[i + y] + dist[i + y + 1] + dist[i + z] + dist[i + z + 1] +
                    dist[i + z + y] + dist[i + z + y + 1]);
}
kernel void water_fill(constant EngineSea &e [[buffer(0)]], constant Params &P [[buffer(1)]],
                       device const float *dist [[buffer(2)]], device float4 *out [[buffer(3)]],
                       texture3d<float> engine_random [[texture(5)]], uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id), n = e.n.xyz;
    float3 v = 0;
    Point q{e.origin.xyz + (float3(c) + 0.5) * e.h, 0, e.time, e.dt, e.frame, 0, engine_wall(dist, c, n) * e.h};
    bool on = EngineProgram{engine_random}.fill(v, q, P);
    out[(c.z * n.y + c.y) * n.x + c.x] = float4(engine_ok(v, e.h), on);
}
kernel void water_find(constant EngineSea &e [[buffer(0)]], constant Params &P [[buffer(1)]],
                       device const float *dist [[buffer(2)]], device float4 *list [[buffer(3)]],
                       device atomic_uint *args [[buffer(4)]], device packed_float3 *u [[buffer(5)]],
                       device const uchar *layer [[buffer(6)]], texture3d<float> engine_random [[texture(5)]],
                       uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id), n = e.n.xyz;
    int i = engine_at(c, n);
    float wall = engine_wall(dist, c, n);
    if (wall <= 0) return;
    float3 v = u[i];
    Point q{e.origin.xyz + (float3(c) + 0.5) * e.h, v, e.time, e.dt, e.frame, 0, wall * e.h};
    if (!EngineProgram{engine_random}.pour(v, q, P)) return;
    v = engine_ok(v, e.h);
    for (int a = 0; a < 3; a++)
        if (layer[i * 3 + a] == 0) u[i][a] = v[a];
    list[atomic_fetch_add_explicit(args, 1, memory_order_relaxed)] =
        float4(v, as_type<float>((c.z * n.y + c.y) * n.x + c.x));
}
kernel void water_start(device uint *args [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    args[3] = args[0];
    args[0] = (args[0] + 63) / 64;
    args[1] = args[2] = 1;
}
kernel void water_push(device const uint *live [[buffer(0)]], constant EngineSea &e [[buffer(1)]],
                       constant Params &P [[buffer(2)]], device packed_float3 *u [[buffer(3)]],
                       device const uchar *layer [[buffer(4)]], device const float *rho [[buffer(5)]],
                       device const float *dist [[buffer(6)]], texture3d<float> engine_random [[texture(5)]],
                       uint3 group [[threadgroup_position_in_grid]], uint3 l [[thread_position_in_threadgroup]]) {
    int b = int(live[group.x]);
    int3 n = e.n.xyz, nb = e.nb.xyz, c = int3(b % nb.x, b / nb.x % nb.y, b / (nb.x * nb.y)) * int3(8, 4, 4) + int3(l);
    int i = engine_at(c, n);
    if (layer[i * 3] && layer[i * 3 + 1] && layer[i * 3 + 2]) return;
    // The low faces of a cell, each at its own place, told the cell's own speed.
    float3 v = u[i], out = v;
    float wall = engine_wall(dist, c, n) * e.h;
    for (int a = 0; a < 3; a++) {
        if (layer[i * 3 + a]) continue;
        float3 off = 0.5, w = v;
        off[a] = 0;
        EngineProgram{engine_random}.push(
            w, Point{e.origin.xyz + (float3(c) + off) * e.h, v, e.time, e.dt, e.frame, saturate(rho[i]), wall}, P);
        out[a] = w[a];
    }
    u[i] = engine_ok(out, e.h);
}
