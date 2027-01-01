// Curds: lumps smaller than the smoke's cells. The simulation says how fast the small eddies turn and how far their
// pattern has been carried
// (`churn` in detail.metal); this says where, by now, those eddies have put the smoke. Density is read not at `p` but
// where the smoke came from, after Tessendorf's gridless advection. Nothing is stored or added up, so nothing smears,
// and the pattern rides on the gas.
struct Curds {
    float4 lo, inv;
    float churn, eddy, size, cell;
}; // lo: corner of the box; inv: 1 / its size; size: the largest curds, cell: the smoke's own, meters
constexpr sampler curds_clamp(coord::normalized, filter::linear, address::clamp_to_edge);
constexpr sampler curds_tiled(coord::normalized, filter::linear, address::repeat);
constant float CURDLE = 0.15; // a curd moves smoke by this part of its size; twice that looks like brushed hair
// How far the smoke at `p` was moved by eddies down to `finest` meters.
static float3 curdled(constant Curds &c, texture3d<float> speeds, texture3d<float> ride_a, texture3d<float> ride_b,
                      texture3d<float> noise, float3 p, float finest) {
    float3 uvw = (p - c.lo.xyz) * c.inv.xyz;
    float speed = c.churn * 0.816 * speeds.sample(curds_clamp, uvw).x;
    if (speed < 1e-3) return 0;
    float3 sum = 0;
    float all = 1e-3;
    for (int k = 0; k < 2; k++) {
        float4 r = k == 0 ? ride_a.sample(curds_clamp, uvw) : ride_b.sample(curds_clamp, uvw);
        if (r.w <= 0) continue;
        float3 q = (p + r.xyz) * (5.5 / 64 / c.size) + k * float3(0.37, 0.61, 0.83) + 0.19, n = 0;
        for (float size = c.size; size > finest; size *= 0.5) {
            // An eddy takes smoke along for about a second, and never further than a part of its own size. The smallest
            // come in softly.
            n += min(CURDLE * size, speed * pow(size / c.eddy, 1.0f / 3)) * saturate(size / finest - 1) *
                 noise.sample(curds_tiled, q).xyz;
            q = q * 2.03 + 0.31;
        }
        sum += r.w * n;
        all += r.w * r.w;
    }
    // Where both sets are worn out, stretched into streaks, there are no curds until a fresh set comes in.
    sum /= sqrt(max(all, 0.25f));
    return sum * min(1.0f, 3 * c.cell / max(length(sum), 1e-6f));
}
