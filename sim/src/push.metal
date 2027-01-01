// Pushes from outside, one for each piece: water now, cloth or rope later. They hold until they are set anew. Only run
// once some are set.
struct Push {
    float4 f, m;
}; // N and N m about the piece's center, along world axes
constant float PUSH_UNIT =
    1e-6; // m/s2, of the whole cluster: sums are whole numbers, so that the order of adding cannot matter
kernel void push_sum(device const Push *push [[buffer(0)]], device const uint *owner [[buffer(1)]],
                     device const Mass *mass [[buffer(2)]], device const Pose *body [[buffer(3)]],
                     device const Pose *seat [[buffer(4)]], device atomic_int *sum [[buffer(5)]],
                     uint i [[thread_position_in_grid]]) {
    uint c = owner[i];
    float3 f = push[i].f.xyz, m = push[i].m.xyz;
    if (mass[c].d.w == 0 || (all(f == 0) && all(m == 0))) return;
    float unit = mass[c].d.w * PUSH_UNIT;
    m += cross(turn(body[c].q, seat[i].p.xyz), f);
    int3 a = int3(clamp(rint(f / unit), -1e9f, 1e9f)), b = int3(clamp(rint(m / (unit * girth(mass[c]))), -1e9f, 1e9f));
    for (int k = 0; k < 3; k++) {
        atomic_fetch_add_explicit(&sum[c * 6 + k], a[k], memory_order_relaxed);
        atomic_fetch_add_explicit(&sum[c * 6 + 3 + k], b[k], memory_order_relaxed);
    }
}
// The step begins with the speed the push has given by its end, and spin likewise: `begin` and all after it then see a
// body that is simply on its way.
kernel void push_on(constant Step &s [[buffer(0)]], device const int *sum [[buffer(1)]],
                    device const uint *owner [[buffer(2)]], device const Mass *mass [[buffer(3)]],
                    device const Pose *body [[buffer(4)]], device Motion *motion [[buffer(5)]],
                    device Motion *gain [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    gain[i].v = 0;
    gain[i].w = 0;
    if (owner[i] != i || mass[i].d.w == 0) return;
    float unit = s.dt * PUSH_UNIT;
    float3 l = float3(sum[i * 6 + 3], sum[i * 6 + 4], sum[i * 6 + 5]) * (unit * mass[i].d.w * girth(mass[i]));
    gain[i].v = float4(float3(sum[i * 6], sum[i * 6 + 1], sum[i * 6 + 2]) * unit, 0);
    gain[i].w = float4(turn(body[i].q, spin_for(mass[i], unturn(body[i].q, l))), 0);
    motion[i].v += gain[i].v;
    motion[i].w += gain[i].w;
}
// `before` is the motion before the step, for the stresses: what a push gave during the step was not there yet.
kernel void push_off(device const Motion *gain [[buffer(0)]], device const uint *owner [[buffer(1)]],
                     device Motion *before [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (owner[i] == i) {
        before[i].v -= gain[i].v;
        before[i].w -= gain[i].w;
    }
}
// The glue carries it from the piece to the rest, as it does with contacts. After `load`, whose units these are.
kernel void push_load(device const Push *push [[buffer(0)]], device const uint *first [[buffer(1)]],
                      device const Mass *own [[buffer(2)]], device int *sum [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    if (first[i] == first[i + 1] || own[i].d.w == 0) return;
    float unit = own[i].d.w * 0.01;
    int3 a = int3(clamp(rint(push[i].f.xyz / unit), -1e8f, 1e8f)),
         b = int3(clamp(rint(push[i].m.xyz / unit), -1e8f, 1e8f));
    for (int k = 0; k < 3; k++) {
        sum[i * 6 + k] += a[k];
        sum[i * 6 + 3 + k] += b[k];
    }
}
