#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)

// Fine smoke and fire carried by a coarse flow, plus the small swirls the coarse grid cannot hold.
struct Fine {
    int4 coarse, fine; // cells
    float4 origin;     // xyz, coarse cell size
    float dt, time, swirl, h;
    int reach;
    float mix, settle, spread; // reach: tiles that gas may cross in one step; mix: spreading by eddies too small for
                               // any grid; settle: seconds in which the smallest swirls added to new smoke die down;
                               // spread: m/s at which its lumps widen
    float churn, eddy, most, haze; // churn: strength of eddies that remember; eddy: the largest of them, meters; most:
                                   // fastest they may add, m/s; haze: how much fine dust they shed
};

// By the bits: with fast math `isfinite` may be taken for always true.
static bool sound(float4 v) { return all((as_type<uint4>(v) & 0x7f800000u) != 0x7f800000u); }

constexpr sampler smooth_clamp(coord::normalized, filter::linear, address::clamp_to_edge);
constexpr sampler tiled(coord::normalized, filter::linear, address::repeat);

// Cell-centered velocity, and spin (vorticity magnitude) in alpha.
#define SPEEDS                                                                                                         \
    device const float *u [[buffer(1)]], device const float *v [[buffer(2)]], device const float *w [[buffer(3)]]
static float4 center(constant Fine &f, device const float *u, device const float *v, device const float *w, int3 c) {
    int3 n = f.coarse.xyz;
    int row = n.x + 2, slab = row * (n.y + 2);
    auto mid = [&](int3 c) {
        c = clamp(c, int3(0), n - 1);
        int i = (c.z + 1) * slab + (c.y + 1) * row + c.x + 1;
        return 0.5 * float3(u[i] + u[i + 1], v[i] + v[i + row], w[i] + w[i + slab]);
    };
    float3 x = mid(c + int3(1, 0, 0)) - mid(c - int3(1, 0, 0)), y = mid(c + int3(0, 1, 0)) - mid(c - int3(0, 1, 0)),
           z = mid(c + int3(0, 0, 1)) - mid(c - int3(0, 0, 1));
    return float4(mid(c), length(float3(y.z - z.y, z.x - x.z, x.y - y.x)) / (2 * f.origin.w));
}
kernel void centers(constant Fine &f [[buffer(0)]], SPEEDS, texture3d<float, access::write> out [[texture(0)]],
                    uint3 id [[thread_position_in_grid]]) {
    out.write(center(f, u, v, w, int3(id)), id);
}
// The same, and how many times its volume the gas in a motion cell fills after this step: 1, but where the program lets
// gas swell (`g.expand`) or pieces push air aside.
kernel void centers_swell(constant Fine &f [[buffer(0)]], SPEEDS, texture3d<float, access::write> out [[texture(0)]],
                          texture3d<float, access::write> swell [[texture(1)]], uint3 id [[thread_position_in_grid]]) {
    out.write(center(f, u, v, w, int3(id)), id);
    int3 c = int3(id);
    int row = f.coarse.x + 2, slab = row * (f.coarse.y + 2), i = (c.z + 1) * slab + (c.y + 1) * row + c.x + 1;
    float more = u[i + 1] - u[i] + v[i + row] - v[i] + w[i + slab] - w[i];
    swell.write(exp(clamp(more * f.dt / f.origin.w, -0.7f, 0.7f)), id);
}

// The small swirls are a fixed pattern that rides on the flow. Two overlapping sets of textures on the coarse grid
// say how far the pattern has been carried. Where the ride has stretched it to twice its size, or squeezed it to half,
// it fades out (after Kim et al. 2008). Once that is so for a third of the smoke that needs swirls, the set starts
// afresh, all at once: renewed cell by cell, it would tear. The other set hides the change.
constant float FRESH = 0.06; // seconds a new pattern takes to come in
struct Worn {
    atomic_uint worn[2], all;
    uint times[2];
    float age[2];
    int renew;
    float level[2];
    int turn[2];
};
// 1 where the pattern is as it was made, 0 where it is stretched or squeezed too far.
static float whole(constant Fine &f, texture3d<float> ride, int3 c) {
    int3 top = f.coarse.xyz - 1;
    float3x3 m;
    for (int a = 0; a < 3; a++) {
        int3 e = int3(a == 0, a == 1, a == 2), hi = min(c + e, top), lo = max(c - e, int3(0));
        m[a] = (ride.read(uint3(hi)).xyz - ride.read(uint3(lo)).xyz) / (f.origin.w * max(float(hi[a] - lo[a]), 1.0f));
        m[a][a] += 1;
    }
    // Strain of the ride, 0 for turning alone. Doubling or halving a length gives 1.5 on that axis, or 0.375 the other
    // way.
    float most = 0;
    for (int a = 0; a < 3; a++)
        for (int b = a; b < 3; b++) {
            float g = dot(m[a], m[b]) - (a == b);
            most = max(most, a == b ? max(g / 3, -g / 0.75) : abs(g) / 1.5);
        }
    return saturate(1 - most);
}
kernel void renew(constant Fine &f [[buffer(0)]], device Worn &w [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    uint all = atomic_load_explicit(&w.all, memory_order_relaxed),
         a = atomic_load_explicit(&w.worn[0], memory_order_relaxed),
         b = atomic_load_explicit(&w.worn[1], memory_order_relaxed);
    int k = b > a;
    w.renew = all > 0 && 3 * max(a, b) > all && w.age[1 - k] > 1.5 * FRESH ? k : -1;
    for (int j = 0; j < 2; j++) {
        w.age[j] += f.dt;
        atomic_store_explicit(&w.worn[j], 0, memory_order_relaxed);
    }
    if (w.renew >= 0) {
        w.age[k] = 0;
        w.times[k]++;
    }
    atomic_store_explicit(&w.all, 0, memory_order_relaxed);
}
// The same where the pattern can be seen, with `churn`: the set that starts afresh first fades out, then the new one
// comes in, while the other holds.
constant float FADE = 0.5; // seconds each takes
kernel void renew_softly(constant Fine &f [[buffer(0)]], device Worn &w [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    uint all = atomic_load_explicit(&w.all, memory_order_relaxed),
         a = atomic_load_explicit(&w.worn[0], memory_order_relaxed),
         b = atomic_load_explicit(&w.worn[1], memory_order_relaxed);
    w.renew = -1;
    for (int j = 0; j < 2; j++) {
        w.level[j] = saturate(w.level[j] + w.turn[j] * f.dt / FADE);
        atomic_store_explicit(&w.worn[j], 0, memory_order_relaxed);
        if (w.turn[j] < 0 && w.level[j] <= 0) {
            w.renew = j;
            w.times[j]++;
            w.turn[j] = 1;
        }
    }
    if (all > 0 && 3 * max(a, b) > all && w.level[0] >= 1 && w.level[1] >= 1) w.turn[b > a] = -1;
    atomic_store_explicit(&w.all, 0, memory_order_relaxed);
}
// Both sets go the same way, so it is looked up once.
kernel void carry(constant Fine &f [[buffer(0)]], device const Worn &w [[buffer(1)]],
                  texture3d<float> big [[texture(0)]], texture3d<float> in_a [[texture(1)]],
                  texture3d<float> in_b [[texture(2)]], texture3d<float, access::write> out_a [[texture(3)]],
                  texture3d<float, access::write> out_b [[texture(4)]], uint3 id [[thread_position_in_grid]]) {
    float3 size = float3(f.coarse.xyz) * f.origin.w, p = (float3(id) + 0.5) * f.origin.w;
    float3 half_way = p - big.sample(smooth_clamp, p / size).xyz * (0.5 * f.dt),
           from = p - big.sample(smooth_clamp, half_way / size).xyz * f.dt;
    out_a.write(w.renew == 0 ? float4(0) : float4(in_a.sample(smooth_clamp, from / size).xyz + from - p, 0), id);
    out_b.write(w.renew == 1 ? float4(0) : float4(in_b.sample(smooth_clamp, from / size).xyz + from - p, 0), id);
}
// The same with, in alpha, how much of this set to use.
// Churn: how fast the eddies too small for the motion grid turn, m/s. One more thing the gas carries along (Deardorff
// 1980): shear feeds it, and it passes on to ever smaller eddies and is lost at speed^2 / size. So a cloud shot out in
// a second goes on boiling at every size long after, less and less, also where the big motion has become smooth.
// `wisps` know only the spin of this moment, and die with it.
kernel void rouse(constant Fine &f [[buffer(0)]], device const float *soot [[buffer(1)]],
                  device const uchar *solid [[buffer(2)]], device atomic_uint *faults [[buffer(3)]],
                  texture3d<float> big [[texture(0)]], texture3d<float> in [[texture(1)]],
                  texture3d<float, access::write> out [[texture(2)]], texture3d<float> fine [[texture(3)]],
                  texture3d<float> hue [[texture(4)]], texture3d<float, access::write> hue_out [[texture(5)]],
                  uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id), top = f.coarse.xyz - 1;
    float3 size = float3(f.coarse.xyz) * f.origin.w, p = (float3(id) + 0.5) * f.origin.w;
    float3 from = p - big.sample(smooth_clamp, (p - big.read(id).xyz * (0.5 * f.dt)) / size).xyz * f.dt;
    float4 old = in.sample(smooth_clamp, from / size);
    float was = old.x, shear = 0;
    float3x3 m;
    if (!sound(old)) atomic_fetch_add_explicit(&faults[1], 1, memory_order_relaxed);
    for (int a = 0; a < 3; a++) {
        int3 e = int3(a == 0, a == 1, a == 2), hi = min(c + e, top), lo = max(c - e, int3(0));
        m[a] = (big.read(uint3(hi)).xyz - big.read(uint3(lo)).xyz) / (f.origin.w * max(float(hi[a] - lo[a]), 1.0f));
    }
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) {
            float s = 0.5 * (m[a][b] + m[b][a]);
            shear += 2 * s * s;
        }
    auto at = [&](int3 q) { return ((q.z + 1) * (top.y + 3) + q.y + 1) * (top.x + 3) + q.x + 1; };
    // Beside it, the thickest smoke within two cells: what is thin next to that is an edge, or a gap.
    float thickest = 0;
    for (int z = -2; z <= 2; z++)
        for (int y = -2; y <= 2; y++)
            for (int x = -2; x <= 2; x++) {
                int3 q = clamp(c + int3(x, y, z), int3(0), top);
                thickest = max(thickest, soot[at(q)]);
            }
    // Fresh, 1: fed as fast as it is lost, with eddies down to the smallest. Calm, 0: only what is left turns over, and
    // the small ones went first.
    float made = 0.5 * 0.1 * f.eddy * shear, lost = 0.5 * 0.93 * was * was / f.eddy,
          fresh = min(made / max(lost, 1e-6f), 1.0f);
    fresh = mix(old.z, fresh, 1 - exp(-f.dt * max(was / f.eddy, 0.33f * sqrt(shear))));
    // Haze, for fine dust: smoke the eddies have mixed until it is even. They wear lumps down at the pace turbulence
    // evens out anything it carries (0.93 a turn: variance goes twice as fast as energy, so height as fast) and spread
    // the haze as they do motion (0.1 * speed * size, Deardorff). So lumps, gaps and rims of a cloud fade, more the
    // older it is; `user_look` draws haze in place of as much lumpy smoke.
    float share = min(0.1f * was * f.eddy * f.dt / (f.origin.w * f.origin.w), 0.15f), round = 0, dyes = 0, own;
    float2 kin = hue.sample(smooth_clamp, from / size).xy;
    float dye = kin.x;
    own = dye;
    // Nothing goes through walls: a solid neighbor gives back what it gets.
    for (int k = 0; k < 6; k++) {
        int3 e = int3(k / 2 == 0, k / 2 == 1, k / 2 == 2) * (k & 1 ? 1 : -1);
        float3 there = (from + float3(e) * f.origin.w) / size;
        bool wall = solid[at(clamp(c + e, int3(0), top))];
        round += wall ? old.w : in.sample(smooth_clamp, there).w;
        dyes += wall ? own : hue.sample(smooth_clamp, there).x;
    }
    // Smoke is neither made nor lost: `moved` is what spreading brought here or took away, so rims gain what the core
    // loses.
    float here = soot[at(c)], spread = share * (round - 6 * old.w), moved = kin.y + spread,
          all = max(here + moved, 0.0f), haze = max(old.w + spread, 0.0f);
    // Haze keeps the dye of the smoke it is made from, or dark dust would get pale rims.
    float worn = (1 - exp(-0.93f * f.haze * f.dt * was / f.eddy)) * max(all - haze, 0.0f);
    haze += worn;
    dye += share * (dyes - 6 * own);
    if (worn > 0) {
        float2 sum = 1e-6;
        for (int k = 0; k < 8; k++)
            sum +=
                fine.sample(smooth_clamp, (p + (float3(k & 1, k >> 1 & 1, k >> 2) - 0.5) * 0.5 * f.origin.w) / size).xw;
        dye += worn * sum.y / sum.x;
    }
    if (haze > all) {
        dye *= all / haze;
        haze = all;
    }
    // Where the smoke it came from is gone, it goes too, within seconds: nothing is left hanging when a program lets
    // its smoke fade.
    float kept = solid[at(c)] ? 0.0f
                              : exp(-f.dt * (0.1 + 0.25 * was / f.eddy) *
                                    (1 - saturate(thickest / max(4 * max(haze, abs(moved)), 1e-6f))));
    haze *= kept;
    moved *= kept;
    hue_out.write(float4(max(dye, 0.0f) * kept, moved, 0, 0), id);
    out.write(float4(min((was + 0.5 * f.dt * 0.1 * f.eddy * shear) / (1 + 0.5 * f.dt * 0.93 * was / f.eddy), 100.0f),
                     1 - saturate((here + moved - haze) / max(here, 1e-5f)), fresh, haze),
              id);
}
kernel void weigh(constant Fine &f [[buffer(0)]], device Worn &w [[buffer(1)]], device const float *soot [[buffer(2)]],
                  device const float *heat [[buffer(3)]], device const float *flame [[buffer(4)]],
                  texture3d<float> big [[texture(0)]], texture3d<float> in_a [[texture(1)]],
                  texture3d<float> in_b [[texture(2)]], texture3d<float, access::write> out_a [[texture(3)]],
                  texture3d<float, access::write> out_b [[texture(4)]], device const uchar *near [[buffer(9)]],
                  texture3d<float> churn [[texture(11)]], uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id), n = f.coarse.xyz;
    int i = ((c.z + 1) * (n.y + 2) + c.y + 1) * (n.x + 2) + c.x + 1;
    // Only paths that begin in awake tiles ask for this. With `churn` others do as well.
    if (f.churn <= 0 && soot[i] + heat[i] + flame[i] <= 1e-2) {
        int3 q = c * (f.fine.x / n.x) / 8, m = (f.fine.xyz + 7) / 8;
        if (!near[(q.z * m.y + q.y) * m.x + q.x]) return;
    }
    float left[2] = {whole(f, in_a, c), whole(f, in_b, c)};
    if (soot[i] + heat[i] + flame[i] > 1e-2 &&
        (f.churn > 0 ? churn.read(id).x > 0.05 : big.read(id).w * f.origin.w > 0.1)) {
        for (int k = 0; k < 2; k++)
            if (left[k] < 0.25) atomic_fetch_add_explicit(&w.worn[k], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&w.all, 1, memory_order_relaxed);
    }
    auto ride = [&](float3 at, int k) {
        return float4(at + float(w.times[k] % 64) * float3(5.3, 7.1, 3.7) * f.origin.w,
                      saturate(w.age[k] / FRESH) * (f.churn > 0 ? max(left[k], 0.1f) : left[k]));
    };
    out_a.write(ride(in_a.read(id).xyz, 0), id);
    out_b.write(ride(in_b.read(id).xyz, 1), id);
}

// Smoke grows old: its age moves with it, counted by how much smoke comes from where.
kernel void grow(constant Fine &f [[buffer(0)]], device const float *soot [[buffer(1)]],
                 texture3d<float> big [[texture(0)]], texture3d<float> in [[texture(1)]],
                 texture3d<float, access::write> out [[texture(2)]], uint3 id [[thread_position_in_grid]]) {
    int3 n = f.coarse.xyz;
    float3 size = float3(n) * f.origin.w, p = (float3(id) + 0.5) * f.origin.w;
    float3 from =
               (p - big.sample(smooth_clamp, (p - big.sample(smooth_clamp, p / size).xyz * (0.5 * f.dt)) / size).xyz *
                        f.dt) /
                   f.origin.w -
               0.5,
           part = from - floor(from);
    float all = 0, sum = 0;
    for (int k = 0; k < 8; k++) {
        int3 e = int3(k & 1, k >> 1 & 1, k >> 2), c = int3(floor(from)) + e;
        if (any(c < 0) || any(c >= n)) continue;
        float3 w = mix(1 - part, part, float3(e));
        float s = w.x * w.y * w.z * soot[((c.z + 1) * (n.y + 2) + c.y + 1) * (n.x + 2) + c.x + 1];
        all += s;
        sum += s * in.read(uint3(c)).x;
    }
    out.write(all > 1e-6 ? sum / all + f.dt : 0.0f, id);
}
// Smoke just let out is new. Clean cells take the age of the smoke beside them, so that a rim does not look young.
kernel void dilute(constant Fine &f [[buffer(0)]], device const float *soot [[buffer(1)]],
                   device uint *fresh [[buffer(2)]], texture3d<float> in [[texture(0)]],
                   texture3d<float, access::write> out [[texture(1)]], uint3 id [[thread_position_in_grid]]) {
    int3 n = f.coarse.xyz, c = int3(id);
    int i = (c.z * n.y + c.y) * n.x + c.x;
    auto here = [&](int3 q) { return soot[((q.z + 1) * (n.y + 2) + q.y + 1) * (n.x + 2) + q.x + 1]; };
    float made = float(fresh[i]) / 16384 / pow(float(f.fine.x / n.x), 3.0), age = in.read(id).x;
    fresh[i] = 0;
    if (here(c) > 1e-4)
        age *= 1 - saturate(made / here(c));
    else {
        float all = 0, sum = 0;
        for (int k = 0; k < 6; k++) {
            int3 q = c + int3(k / 2 == 0, k / 2 == 1, k / 2 == 2) * (k & 1 ? 1 : -1);
            if (any(q < 0) || any(q >= n)) continue;
            all += here(q);
            sum += here(q) * in.read(uint3(q)).x;
        }
        age = all > 1e-4 ? sum / all : 0.0f;
    }
    out.write(age, id);
}

// How much of each halving in size is left once the eddies are no longer driven: the small ones die first, so calm
// faces turn smooth.
constant float CALM = 0.8;
// Eddies of every size from `eddy` down to the smoke's own cells, each half as big 0.8 times as fast (Kolmogorov).
static float3 churned(constant Fine &f, float3 v, texture3d<float> noise, texture3d<float> churn,
                      texture3d<float> ride_a, texture3d<float> ride_b, float3 p, float3 uvw, float least) {
    float4 now = churn.sample(smooth_clamp, uvw);
    float speed = f.churn * 0.816 * now.x, less = mix(CALM, 1.0f, min(now.z, 1.0f)); // along each axis
    if (speed < 1e-3) return v;
    float3 sum = 0;
    float all = 1e-3, power = 1e-6;
    for (int k = 0; k < 2; k++) {
        float4 r = k == 0 ? ride_a.sample(smooth_clamp, uvw) : ride_b.sample(smooth_clamp, uvw);
        if (r.w <= 0) continue;
        float3 q = (p + r.xyz) * (5.5 / 64 / f.eddy) + k * float3(0.37, 0.61, 0.83), n = 0;
        float strong = 1, full = 1;
        power = 0;
        for (float size = f.eddy; size >= 2.5 * f.h; size *= 0.5) {
            if (size >= least) {
                n += strong * noise.sample(tiled, q).xyz;
            }
            power += full * full;
            full *= 0.794;
            strong *= 0.794 * less;
            q = q * 2.03 + 0.31;
        }
        sum += r.w * n;
        all += r.w * r.w;
    }
    float3 add = sum / sqrt(all * power) * speed;
    return v + add * min(1.0f, f.most / max(length(add), 1e-6f));
}
// The pattern of the curds, lumps smaller than the smoke's cells (curds.metal), is carried by the large eddies as well,
// or it would slide over the smoke. That wears it faster, and it can be seen: so it has a pair of its own, renewed
// softly.
kernel void carry_curds(constant Fine &f [[buffer(0)]], constant int &set [[buffer(1)]],
                        device const Worn &w [[buffer(2)]], texture3d<float> big [[texture(0)]],
                        texture3d<float> in [[texture(1)]], texture3d<float, access::write> out [[texture(2)]],
                        texture3d<float> noise [[texture(3)]], texture3d<float> ride_a [[texture(8)]],
                        texture3d<float> ride_b [[texture(9)]], texture3d<float> churn [[texture(11)]],
                        uint3 id [[thread_position_in_grid]]) {
    if (w.renew == set) {
        out.write(float4(0), id);
        return;
    }
    float3 size = float3(f.coarse.xyz) * f.origin.w, p = (float3(id) + 0.5) * f.origin.w;
    auto go = [&](float3 x) {
        return churned(f, big.sample(smooth_clamp, x / size).xyz, noise, churn, ride_a, ride_b, x + f.origin.xyz,
                       x / size, 2.5 * f.origin.w);
    };
    float3 from = p - go(p - go(p) * (0.5 * f.dt)) * f.dt;
    out.write(float4(in.sample(smooth_clamp, from / size).xyz + from - p, 0), id);
}
kernel void weigh_curds(constant Fine &f [[buffer(0)]], constant int &set [[buffer(1)]], device Worn &w [[buffer(2)]],
                        device const float *soot [[buffer(3)]], texture3d<float> in [[texture(1)]],
                        texture3d<float, access::write> out [[texture(2)]], texture3d<float> churn [[texture(11)]],
                        uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id), n = f.coarse.xyz;
    float left = whole(f, in, c);
    // Thin haze has none: they would break it into crumbs.
    auto smoke = [&](int3 q) {
        q = clamp(q, int3(0), n - 1);
        return soot[((q.z + 1) * (n.y + 2) + q.y + 1) * (n.x + 2) + q.x + 1];
    };
    float thickest = 1e-5;
    for (int a = 0; a < 3; a++)
        for (int s = -2; s <= 2; s++) thickest = max(thickest, smoke(c + s * int3(a == 0, a == 1, a == 2)));
    float thin = smoothstep(0.05, 0.4, smoke(c) / thickest) * (1 - churn.read(id).y); // y: the share that is haze
    if (soot[((c.z + 1) * (n.y + 2) + c.y + 1) * (n.x + 2) + c.x + 1] > 1e-2 && churn.read(id).x > 0.05) {
        if (left < 0.4) atomic_fetch_add_explicit(&w.worn[set], 1, memory_order_relaxed);
        if (set == 0) atomic_fetch_add_explicit(&w.all, 1, memory_order_relaxed);
    }
    out.write(float4(in.read(id).xyz + float(w.times[set] % 64) * float3(5.3, 7.1, 3.7) * f.origin.w,
                     smoothstep(0.0f, 1.0f, w.level[set]) * left * thin *
                         mix(CALM * CALM * CALM, 1.0f, min(churn.read(id).z, 1.0f))),
              id);
}
#define RIDES                                                                                                          \
    texture3d<float> churn [[texture(11)]], texture3d<float> age [[texture(10)]],                                      \
        texture3d<float> ride_a [[texture(8)]], texture3d<float> ride_b [[texture(9)]]
// The wind with its small swirls. Places on the way of the gas count from the corner of the box: counted from the
// scene's origin, 3 km away, the numbers are 0.2 mm apart, and air slower than that in a step stood still. Only the
// noise is asked by the place in the scene.
static float3 flow(constant Fine &f, texture3d<float> big, texture3d<float> noise, texture3d<float> churn,
                   texture3d<float> age, texture3d<float> ride_a, texture3d<float> ride_b, float3 p) {
    float3 size = float3(f.coarse.xyz) * f.origin.w, uvw = p / size;
    float4 v = big.sample(smooth_clamp, uvw);
    if (f.churn > 0) return churned(f, v.xyz, noise, churn, ride_a, ride_b, p + f.origin.xyz, uvw, 0);
    if (f.swirl <= 0 || v.w < 1e-2) return v.xyz;
    float tile = 1 / (64 * 0.5 * f.origin.w); // two noise texels per coarse cell
    bool fine = f.fine.x >= 4 * f.coarse.x;   // room for a third size
    // Small eddies die first; one twice as big lasts 1.6 times as long.
    float old = f.settle > 0 ? age.sample(smooth_clamp, uvw).x / f.settle : 0.0f, small = exp(-old),
          mid = exp(-old / 1.6), large = fine ? exp(-old / 2.56) : mid;
    if (!fine) mid = small;
    float3 sum = 0;
    float all = 1e-3;
    for (int k = 0; k < 2; k++) {
        float4 r = k == 0 ? ride_a.sample(smooth_clamp, uvw) : ride_b.sample(smooth_clamp, uvw);
        if (r.w <= 0) continue;
        float3 q = (p + f.origin.xyz + r.xyz) * tile + k * float3(0.37, 0.61, 0.83);
        float3 n = large * noise.sample(tiled, q).xyz + 0.56 * mid * noise.sample(tiled, q * 2.03 + 0.31).xyz;
        if (fine) n += 0.31 * small * noise.sample(tiled, q * 4.09 + 0.67).xyz;
        sum += r.w * n;
        all += r.w * r.w;
    }
    // Two unlike patterns laid over each other keep the strength of one.
    return v.xyz + sum / sqrt(max(all, 0.25f)) * min(f.swirl * v.w * f.origin.w, 0.5 * length(v.xyz) + 0.2);
}
static float3 back(constant Fine &f, texture3d<float> big, texture3d<float> noise, texture3d<float> churn,
                   texture3d<float> age, texture3d<float> ride_a, texture3d<float> ride_b, float3 p, float dt) {
    return p - flow(f, big, noise, churn, age, ride_a, ride_b,
                    p - flow(f, big, noise, churn, age, ride_a, ride_b, p) * (0.5 * dt)) *
                   dt;
}

// Work goes only to tiles of 8 cells a side that gas is in or could reach this step.
constant int TILE = 8;
static int3 tiles(constant Fine &f) { return (f.fine.xyz + TILE - 1) / TILE; }
static int tile(constant Fine &f, int3 c) {
    int3 t = c / TILE, n = tiles(f);
    return (t.z * n.y + t.y) * n.x + t.x;
}
// How many tiles away the gas in a tile can get this step, from the fastest flow in and right around it. A group of 64
// threads for each tile shares the cells to look at.
kernel void reach_out(constant Fine &f [[buffer(0)]], device const uint *held [[buffer(2)]],
                      device uchar *far [[buffer(9)]], texture3d<float> big [[texture(0)]],
                      texture3d<float> churn [[texture(11)]], uint3 id [[threadgroup_position_in_grid]],
                      uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint width [[threads_per_simdgroup]]) {
    threadgroup float2 parts[16];
    int3 n = tiles(f), c = int3(id), m = f.coarse.xyz;
    int i = (c.z * n.y + c.y) * n.x + c.x, ratio = f.fine.x / m.x;
    if (!held[i]) {
        if (t == 0) far[i] = 0;
        return;
    }
    int3 lo = max(c * TILE / ratio - 2, 0), hi = min(((c + 1) * TILE - 1) / ratio + 2, m - 1), wide = hi - lo + 1;
    int all = wide.x * wide.y * wide.z;
    float2 most = 0; // speed squared, churn
    for (int k = t; k < all; k += 64) {
        uint3 q = uint3(lo + int3(k % wide.x, k / wide.x % wide.y, k / (wide.x * wide.y)));
        most.x = max(most.x, length_squared(big.read(q).xyz));
        if (f.churn > 0) most.y = max(most.y, churn.read(q).x);
    }
    parts[sg] = float2(simd_max(most.x), simd_max(most.y));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t != 0) return;
    float fast = 0, stirs = 0;
    for (uint k = 0; k < 64 / width; k++) {
        fast = max(fast, parts[k].x);
        stirs = max(stirs, parts[k].y);
    }
    // The sum of all sizes at their peak; without churn swirls add at most half the local speed plus 0.2 m/s, see
    // `flow`. Interpolation needs one cell more.
    float add = f.churn > 0 ? min(5 * f.churn * stirs, f.most) : 0.5 * sqrt(fast) + 0.2;
    far[i] = clamp(int(ceil(((sqrt(fast) + add) * 1.25 * f.dt / f.h + 2) / TILE)), 1, f.reach);
}
// `made` marks the coarse cells where the program just did something; tiles touching one wake too.
// The GPU then lists the tiles to visit, and the passes below run on that list alone. A tile stays listed for
// two steps after it falls asleep, to be wiped in both of the textures that take turns. What is not listed holds
// nothing: LISTED in `wipe` tells the passes over all cells.
constant int LISTED = 128;
kernel void wake(constant Fine &f [[buffer(0)]], device uint *held [[buffer(2)]], device uchar *awake [[buffer(3)]],
                 device const uchar *made [[buffer(5)]], device atomic_uint *args [[buffer(6)]],
                 device uint *list [[buffer(7)]], device uchar *wipe [[buffer(8)]],
                 device const uchar *far [[buffer(9)]], uint3 id [[thread_position_in_grid]]) {
    int3 n = tiles(f), c = int3(id), a = max(c - f.reach, 0), b = min(c + f.reach, n - 1), m = f.coarse.xyz;
    int ratio = f.fine.x / m.x;
    bool on = false;
    int3 lo = max(c * TILE / ratio - 1, 0), hi = min(((c + 1) * TILE - 1) / ratio + 1, m - 1);
    for (int z = lo.z; z <= hi.z && !on; z++)
        for (int y = lo.y; y <= hi.y && !on; y++)
            for (int x = lo.x; x <= hi.x && !on; x++) on = made[(z * m.y + y) * m.x + x] != 0;
    for (int z = a.z; z <= b.z && !on; z++)
        for (int y = a.y; y <= b.y && !on; y++)
            for (int x = a.x; x <= b.x && !on; x++)
                on = far[(z * n.y + y) * n.x + x] >= max3(abs(x - c.x), abs(y - c.y), max(abs(z - c.z), 1));
    int i = (c.z * n.y + c.y) * n.x + c.x;
    awake[i] = on;
    if (on) atomic_store_explicit(&args[3], 1, memory_order_relaxed); // for good: `used`
    int left = wipe[i] & 127;
    bool lists = on || left;
    if (lists) list[atomic_fetch_add_explicit(&args[0], 1, memory_order_relaxed)] = id.x | id.y << 10 | id.z << 20;
    wipe[i] = (on ? 2 : max(left - 1, 0)) | (lists ? LISTED : 0);
}
// Which tiles half a step can lead to from one that is awake: `flow` asks no further than that. Takes the place of what
// `reach_out` left for `wake`.
kernel void near_by(constant Fine &f [[buffer(0)]], device const uchar *awake [[buffer(3)]],
                    device uchar *near [[buffer(9)]], uint3 id [[thread_position_in_grid]]) {
    int far = (f.reach * TILE / 2 + f.fine.x / f.coarse.x + 2 + TILE - 1) / TILE;
    int3 n = tiles(f), c = int3(id), a = max(c - far, 0), b = min(c + far, n - 1);
    bool on = false;
    for (int z = a.z; z <= b.z && !on; z++)
        for (int y = a.y; y <= b.y && !on; y++)
            for (int x = a.x; x <= b.x && !on; x++) on = awake[(z * n.y + y) * n.x + x];
    near[(c.z * n.y + c.y) * n.x + c.x] = on;
}
kernel void start_list(device uint *args [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    args[0] = 0;
    args[1] = 1;
    args[2] = 1;
}
#define TILED                                                                                                          \
    device const uint *list [[buffer(7)]], uint3 group [[threadgroup_position_in_grid]],                               \
        uint3 inner [[thread_position_in_threadgroup]]
static uint3 listed(device const uint *list, uint3 group, uint3 inner) {
    uint t = list[group.x];
    return uint3(t, t >> 10, t >> 20) % 1024 * 8 + inner;
}
kernel void forget(device uint *held [[buffer(2)]], uint i [[thread_position_in_grid]]) { held[i] = 0; }

// Channels: soot, heat, flame.
// `move_first` and `move_second` are the OLD way to carry smoke (`"carry": "old"`): what its correction makes at thin
// rims is cut at 0 and stays above it, so smoke appears from nothing. Only for shots finished with it; `trace` to
// `sharpen` below take their place. To be deleted when the last of those has moved over.
kernel void move_first(constant Fine &f [[buffer(0)]], texture3d<float> big [[texture(0)]],
                       texture3d<float> noise [[texture(1)]], texture3d<float> in [[texture(2)]],
                       texture3d<float, access::write> out [[texture(3)]], device const uchar *awake [[buffer(3)]],
                       RIDES, TILED) {
    uint3 id = listed(list, group, inner);
    if (!awake[tile(f, int3(id))]) {
        out.write(float4(0), id);
        return;
    }
    float3 size = float3(f.fine.xyz) * f.h, p = (float3(id) + 0.5) * f.h;
    out.write(in.sample(smooth_clamp, back(f, big, noise, churn, age, ride_a, ride_b, p, f.dt) / size), id);
}
kernel void move_second(constant Fine &f [[buffer(0)]], device const uchar *solid [[buffer(2)]],
                        device const uchar *awake [[buffer(3)]], texture3d<float> big [[texture(0)]],
                        texture3d<float> noise [[texture(1)]], texture3d<float> in [[texture(2)]],
                        texture3d<float> once [[texture(3)]], texture3d<float, access::write> out [[texture(4)]],
                        device atomic_uint *faults [[buffer(9)]], RIDES, TILED) {
    uint3 id = listed(list, group, inner);
    int3 n = f.fine.xyz, c = int3(id);
    auto wall = [&](int3 e) {
        e = clamp(e, int3(0), n - 1);
        return solid[(e.z * n.y + e.y) * n.x + e.x] != 0;
    };
    if (!awake[tile(f, c)] || wall(c)) {
        out.write(float4(0), id);
        return;
    }
    float3 size = float3(n) * f.h, p = (float3(id) + 0.5) * f.h;
    float3 from = back(f, big, noise, churn, age, ride_a, ride_b, p, f.dt) / f.h,
           to = 2 * (float3(id) + 0.5) - from; // the same path, run forward
    float4 first = once.read(id), now = in.read(id), x = first;
    // Here, for `min`, `max` and `clamp` below may turn it into some number.
    if (!sound(now) || !sound(first) || !sound(float4(from, 0)))
        atomic_fetch_add_explicit(&faults[1], 1, memory_order_relaxed);
    if (wall(int3(floor(from))))
        x = now;
    else if (!wall(int3(floor(to)))) {
        float4 better = first + 0.5 * (now - once.sample(smooth_clamp, to * f.h / size));
        int3 b = clamp(int3(floor(from - 0.5)), int3(0), n - 2);
        float4 lo = INFINITY, hi = -INFINITY;
        for (int k = 0; k < 8; k++) {
            float4 v = in.read(uint3(b + int3(k & 1, k >> 1 & 1, k >> 2)));
            lo = min(lo, v);
            hi = max(hi, v);
        }
        x = select(first, better, better >= lo && better <= hi);
        // Falling back to `first` is safest, and wipes out lumps a few cells wide. With `churn` the better value may
        // pass the range by half of it.
        if (f.churn > 0) {
            float4 room = 0.5 * (hi - lo);
            x = clamp(better, max(lo - room, 0.0f), hi + room);
        }
    }
    // Eddies too small to follow carry gas from thick to thin, faster where the flow is rough. What this cell gains a
    // neighbor loses. The older a cloud, the bigger the eddies that do it: a lump `spread` meters wider each second
    // takes spread^2 * age m2/s.
    if (f.mix > 0 || f.spread > 0) {
        // Square meters per second, as a share of a cell's face in this step.
        auto rough = [&](float3 q) {
            float3 at = q / size;
            return ((f.mix > 0 ? 0.1 * f.mix * f.origin.w * f.origin.w * big.sample(smooth_clamp, at).w : 0.0f) +
                    (f.spread > 0 ? f.spread * f.spread * age.sample(smooth_clamp, at).x : 0.0f)) *
                   f.dt / (f.h * f.h);
        };
        float4 swap = 0;
        float here = rough(p);
        // What is too much for the nearest cells goes to those two away.
        for (int far = 1; far <= (f.spread > 0 ? 2 : 1); far++)
            for (int k = 0; k < 6; k++) {
                int3 e = int3(k / 2 == 0, k / 2 == 1, k / 2 == 2) * (k & 1 ? 1 : -1), o = c + e * far;
                if (any(o < 0) || any(o >= n) || wall(o) || (far == 2 && wall(c + e))) continue;
                float share = 0.5 * (here + rough(p + float3(e * far) * f.h)), near = f.spread > 0 ? 0.08 : 0.15;
                share = far == 1 ? min(share, near) : clamp((share - near) / 4, 0.0f, 0.07f);
                swap += share * (once.read(uint3(o)) - first);
            }
        x = max(x + swap, 0.0f);
    }
    // Air drawn in from outside is clean. The bottom is a floor.
    float3 past = max(0.5 - from, from - float3(n) + 0.5);
    past.z = max(from.z - n.z + 0.5, 0.0);
    x *= 1 - saturate(max3(past.x, past.y, past.z));

    out.write(x, id);
}
// 16 bits hold three digits. Always rounding to the nearest loses every change smaller than half the last digit, and
// slow smoke moves by no more than that a step. So the last digit is drawn: up or down by chance in proportion, which
// is right on average. The chance depends on cell and time alone, so a run repeats exactly.
static float4 fit(constant Fine &f, float4 x, int3 c, uint pass) {
    uint r = uint(c.x) * 73856093u ^ uint(c.y) * 19349663u ^ uint(c.z) * 83492791u ^
             as_type<uint>(f.time) * 2654435761u ^ pass * 0x9e3779b9u;
    float4 y;
    for (int k = 0; k < 4; k++) {
        r = r * 747796405u + 2891336453u;
        uint q = ((r >> ((r >> 28) + 4)) ^ r) * 277803737u;
        q ^= q >> 22;
        float near = float(half(x[k])), off = x[k] - near;
        y[k] = near;
        if (!(x[k] > 0) || off == 0 || near > 60000) continue;
        ushort b = as_type<ushort>(half(near));
        float next = float(as_type<half>(ushort(off > 0 ? b + 1 : b - 1)));
        if (float(q >> 8) / 16777216 * abs(next - near) < abs(off)) y[k] = next;
    }
    return y;
}

// Carrying smoke, heat, flame and dye so that none is made or lost. `trace` finds where each cell's gas comes from,
// `give` and `settle` read it there and keep exact books, `limits` and `sharpen` take the blur of that reading back as
// flows between neighbors. `blend`, before them all, is the mixing of eddies too small to follow.
static bool solid_at(constant Fine &f, device const uchar *solid, int3 c) {
    return solid[(c.z * f.fine.y + c.y) * f.fine.x + c.x] != 0;
}
static int3 along(int a) { return int3(a == 0, a == 1, a == 2); }
struct Cells {
    device const uchar *solid, *awake;
};
static bool shut(constant Fine &f, Cells s, int3 c) {
    return any(c < 0) || any(c >= f.fine.xyz) || solid_at(f, s.solid, c) || !s.awake[tile(f, c)];
}

// Eddies too small to follow carry gas from thick to thin, faster where the flow is rough. What a cell gains a neighbor
// loses. The older a cloud, the bigger the eddies that do it: a lump `spread` meters wider each second takes spread^2 *
// age m2/s.
kernel void blend(constant Fine &f [[buffer(0)]], device const uchar *solid [[buffer(2)]],
                  device const uchar *awake [[buffer(3)]], texture3d<float> big [[texture(0)]],
                  texture3d<float> in [[texture(1)]], texture3d<float, access::write> out [[texture(2)]],
                  texture3d<float> age [[texture(10)]], TILED) {
    uint3 id = listed(list, group, inner);
    int3 c = int3(id);
    Cells s{solid, awake};
    float4 x = in.read(id);
    if (shut(f, s, c)) {
        out.write(x, id);
        return;
    }
    float3 size = float3(f.fine.xyz) * f.h;
    // Square meters per second, as a share of a cell's face in this step.
    auto rough = [&](int3 q) {
        float3 at = (float3(q) + 0.5) * f.h / size;
        return ((f.mix > 0 ? 0.1 * f.mix * f.origin.w * f.origin.w * big.sample(smooth_clamp, at).w : 0.0f) +
                (f.spread > 0 ? f.spread * f.spread * age.sample(smooth_clamp, at).x : 0.0f)) *
               f.dt / (f.h * f.h);
    };
    float4 swap = 0;
    float here = rough(c);
    // What is too much for the nearest cells goes to those two away.
    for (int far = 1; far <= (f.spread > 0 ? 2 : 1); far++)
        for (int k = 0; k < 6; k++) {
            int3 e = along(k / 2) * (k & 1 ? 1 : -1), o = c + e * far;
            if (shut(f, s, o) || (far == 2 && shut(f, s, c + e))) continue;
            float share = 0.5 * (here + rough(o)), near = f.spread > 0 ? 0.08 : 0.15;
            share = far == 1 ? min(share, near) : clamp((share - near) / 4, 0.0f, 0.07f);
            swap += share * (in.read(uint3(o)) - x);
        }
    out.write(fit(f, x + swap, c, 1), id);
}
// How far away, in cells, the gas now in a cell was a step ago, and in w how much of it is not clean air from outside.
// The bottom is a floor. Zero in walls.
kernel void trace(constant Fine &f [[buffer(0)]], device const uchar *solid [[buffer(2)]],
                  device const uchar *awake [[buffer(3)]], texture3d<float> big [[texture(0)]],
                  texture3d<float> noise [[texture(1)]], device uint *given [[buffer(1)]],
                  texture3d<float, access::write> way [[texture(2)]], RIDES, TILED) {
    uint3 id = listed(list, group, inner);
    int3 c = int3(id), n = f.fine.xyz;
    given[(c.z * n.y + c.y) * n.x + c.x] = 0; // for `give`, which comes next
    if (shut(f, Cells{solid, awake}, c)) {
        way.write(float4(0), id);
        return;
    }
    float3 p = (float3(id) + 0.5) * f.h, from = back(f, big, noise, churn, age, ride_a, ride_b, p, f.dt) / f.h;
    // Out of a wall comes nothing: the gas stays.
    if (solid_at(f, solid, clamp(int3(floor(from)), int3(0), n - 1))) {
        way.write(float4(0, 0, 0, 1), id);
        return;
    }
    float3 past = max(0.5 - from, from - float3(n) + 0.5);
    past.z = max(from.z - n.z + 0.5, 0.0);
    way.write(float4(from - float3(id) - 0.5, 1 - saturate(max3(past.x, past.y, past.z))), id);
}
// The eight cells a cell reads from.
struct Read8 {
    int3 b;
    float3 part;
};
static Read8 eight(int3 c, float4 way) {
    float3 q = float3(c) + way.xyz;
    int3 b = int3(floor(q));
    return Read8{b, q - float3(b)};
}
static float weight(Read8 r, int k) {
    float3 w = mix(1 - r.part, r.part, float3(k & 1, k >> 1 & 1, k >> 2));
    return w.x * w.y * w.z;
}
static int3 corner(constant Fine &f, Read8 r, int k) {
    return clamp(r.b + int3(k & 1, k >> 1 & 1, k >> 2), int3(0), f.fine.xyz - 1);
}
constant float ONE = 65536;
// Every cell counts how much of itself is taken by all who read it.
kernel void give(constant Fine &f [[buffer(0)]], device atomic_uint *given [[buffer(1)]],
                 device const uchar *solid [[buffer(2)]], device const uchar *awake [[buffer(3)]],
                 texture3d<float> way [[texture(0)]], TILED) {
    int3 c = int3(listed(list, group, inner));
    if (shut(f, Cells{solid, awake}, c)) return;
    float4 v = way.read(uint3(c));
    Read8 r = eight(c, v);
    for (int k = 0; k < 8; k++) {
        int3 q = corner(f, r, k);
        uint w = uint(rint(weight(r, k) * v.w * ONE));
        if (w) atomic_fetch_add_explicit(&given[(q.z * f.fine.y + q.y) * f.fine.x + q.x], w, memory_order_relaxed);
    }
}
// Reads the gas where it comes from. Gas that swells fills more cells, each as thick as before: the fields are shares
// of the gas. Beyond that every cell must be taken once. Because paths are not exact some are taken more often and some
// less; the difference is settled among the cells of the same block, in proportion to the room each has within the
// range it was read from, so nothing passes the lowest or highest of what was there.
kernel void settle(constant Fine &f [[buffer(0)]], device const uint *given [[buffer(1)]],
                   device const uchar *solid [[buffer(2)]], device const uchar *awake [[buffer(3)]],
                   device atomic_uint *faults [[buffer(9)]], texture3d<float> in [[texture(0)]],
                   texture3d<float> way [[texture(1)]], texture3d<float, access::write> out [[texture(2)]],
                   texture3d<float> swell [[texture(3)]], TILED, uint sg [[simdgroup_index_in_threadgroup]],
                   uint width [[threads_per_simdgroup]]) {
    threadgroup float4 owed[64], ups[64], downs[64];
    uint3 id = listed(list, group, inner);
    int3 c = int3(id), n = f.fine.xyz;
    float4 x = 0, due = 0, lo = 0, hi = 0;
    Cells s{solid, awake};
    // Which motion cell a cell is in: a division of whole numbers would take longer than all the rest.
    float each = float(f.coarse.x) / float(n.x);
    auto grown = [&](int3 q) { return swell.read(uint3((float3(q) + 0.5f) * each)).x; };
    // What a cell gave, 1 for all it should. What flowed out through an open side is gone: nobody took it, and nobody
    // owes it.
    auto gave = [&](int3 q) {
        float all = float(given[(q.z * n.y + q.y) * n.x + q.x]) / (ONE * grown(q));
        if (all < 1 && (any(q.xy < 16) || any(q.xy >= n.xy - 16) || q.z >= n.z - 16)) {
            float3 to = float3(q) + 0.5 - way.read(uint3(q)).xyz;
            if (any(to.xy < 0) || any(to.xy > float2(n.xy)) || to.z > n.z) all = 1;
        }
        return all;
    };
    if (awake[tile(f, c)]) {
        float4 mine = in.read(id);
        // Here, for `min`, `max` and `clamp` below may turn it into some number.
        if (!sound(mine) || !sound(way.read(id))) atomic_fetch_add_explicit(&faults[1], 1, memory_order_relaxed);
        if (!solid_at(f, solid, c)) {
            float4 v = way.read(id);
            Read8 r = eight(c, v);
            lo = INFINITY;
            hi = -INFINITY;
            for (int k = 0; k < 8; k++) {
                int3 q = corner(f, r, k);
                float4 there = in.read(uint3(q));
                float w = weight(r, k) * v.w;
                lo = min(lo, there);
                hi = max(hi, there);
                x += w * there;
                if (any(there != 0)) due += w * (1 / max(gave(q), 0.5f) - 1) * there; // who took it settles it
            }
            lo = min(lo, x);
            hi = max(hi, x);
        }
        if (any(mine != 0))
            due +=
                grown(c) * max(1 - 2 * gave(c), 0.0f) * mine; // hardly anyone took it: the rest is settled where it was
    }
    owed[sg] = float4(simd_sum(due.x), simd_sum(due.y), simd_sum(due.z), simd_sum(due.w));
    float4 u = hi - x, d = x - lo;
    ups[sg] = float4(simd_sum(u.x), simd_sum(u.y), simd_sum(u.z), simd_sum(u.w));
    downs[sg] = float4(simd_sum(d.x), simd_sum(d.y), simd_sum(d.z), simd_sum(d.w));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 all = 0, up = 0, down = 0;
    for (uint k = 0; k < 512 / width; k++) {
        all += owed[k];
        up += ups[k];
        down += downs[k];
    }
    float4 more = min(max(all, 0.0f) / max(up, 1e-20f), 1.0f), less = min(max(-all, 0.0f) / max(down, 1e-20f), 1.0f);
    out.write(fit(f, x + u * more - d * less, c, 2), id);
}
// Reading between cells blurs: along each axis by part * (1 - part) / 2 cells^2 a step, `part` being how far between
// two cells the read falls. The blur is taken back as flows up the slope between neighbors, half of each cell's
// measure, limited so that no cell passes the range it was read from (flux-corrected transport, Boris and Book 1973,
// Zalesak 1979). What leaves one cell enters the next, wherever a flow is cut.
struct Slope {
    float4 out[3], into[3];
    bool even;
}; // through the faces on the far and the near side of each axis; `even`: nothing flows
static float4 uphill(float x, float y, float4 here, float4 there) {
    x -= floor(x);
    y -= floor(y);
    return 0.25f * (x * (1 - x) + y * (1 - y)) * (there - here);
}
// Load a 10x10x10 halo tile of `once` (lossless half4) and `shut` into threadgroup memory for 8x8x8 tiles.
static void load_tile_once(constant Fine &f, Cells s, texture3d<float> once, int3 base, uint tid,
                           threadgroup half4 *s_once, threadgroup uchar *s_shut) {
    for (uint k = tid; k < 1000; k += 512) {
        int lx = int(k % 10u), ly = int((k / 10u) % 10u), lz = int(k / 100u);
        int3 q = base + int3(lx - 1, ly - 1, lz - 1);
        bool sh = shut(f, s, q);
        s_shut[k] = sh ? 1 : 0;
        s_once[k] = sh ? half4(0) : half4(once.read(uint3(q)));
    }
}
static Slope slopes_tiled(int3 c, int idx, float4 first, threadgroup const half4 *s_once,
                          threadgroup const uchar *s_shut, texture3d<float> way) {
    Slope r;
    r.even = true;
    const int off[6] = {1, -1, 10, -10, 100, -100};
    float4 next[6];
    bool flows[6];
    for (int k = 0; k < 6; k++) {
        int j = idx + off[k];
        next[k] = first;
        flows[k] = s_shut[j] == 0;
        if (flows[k]) {
            next[k] = float4(s_once[j]);
            if (any(next[k] != first)) r.even = false;
        }
    }
    if (r.even) return r;
    float3 mine = way.read(uint3(c)).xyz;
    for (int a = 0; a < 3; a++) {
        r.out[a] = flows[2 * a] ? uphill(mine[a], way.read(uint3(c + along(a)))[a], first, next[2 * a]) : float4(0);
        r.into[a] =
            flows[2 * a + 1] ? uphill(way.read(uint3(c - along(a)))[a], mine[a], next[2 * a + 1], first) : float4(0);
    }
    return r;
}
// Where nothing flows no share is written: `sharpen` asks only about flows.
kernel void limits(constant Fine &f [[buffer(0)]], device const uchar *solid [[buffer(2)]],
                   device const uchar *awake [[buffer(3)]], texture3d<float> in [[texture(0)]],
                   texture3d<float> once [[texture(1)]], texture3d<float> way [[texture(2)]],
                   texture3d<float, access::write> up [[texture(3)]],
                   texture3d<float, access::write> down [[texture(4)]], TILED,
                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half4 s_once[1000];
    threadgroup uchar s_shut[1000];
    uint3 id = listed(list, group, inner);
    int3 c = int3(id), base = int3(id - inner);
    Cells s{solid, awake};
    load_tile_once(f, s, once, base, tid, s_once, s_shut);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int idx = (int(inner.z) + 1) * 100 + (int(inner.y) + 1) * 10 + (int(inner.x) + 1);
    if (s_shut[idx]) return;
    float4 gets = 0, gives = 0, first = float4(s_once[idx]), lo = first, hi = first;
    Slope w = slopes_tiled(c, idx, first, s_once, s_shut, way);
    if (w.even) return;
    for (int a = 0; a < 3; a++) {
        float4 out = w.out[a], into = w.into[a];
        gets += max(into, 0.0f) + max(-out, 0.0f);
        gives += max(out, 0.0f) + max(-into, 0.0f);
    }
    Read8 r = eight(c, way.read(id));
    for (int k = 0; k < 8; k++) {
        float4 v = in.read(uint3(corner(f, r, k)));
        lo = min(lo, v);
        hi = max(hi, v);
    }
    // Eight bits are enough for a share, if they never say more than it is.
    up.write(floor(saturate((hi - first) / max(gets, 1e-12f)) * 255) / 255, id);
    down.write(floor(saturate((first - lo) / max(gives, 1e-12f)) * 255) / 255, id);
}
kernel void sharpen(constant Fine &f [[buffer(0)]], device const uchar *solid [[buffer(2)]],
                    device const uchar *awake [[buffer(3)]], texture3d<float> once [[texture(0)]],
                    texture3d<float> way [[texture(1)]], texture3d<float> up [[texture(2)]],
                    texture3d<float> down [[texture(3)]], texture3d<float, access::write> out [[texture(4)]], TILED,
                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half4 s_once[1000];
    threadgroup uchar s_shut[1000];
    uint3 id = listed(list, group, inner);
    int3 c = int3(id), base = int3(id - inner);
    Cells s{solid, awake};
    load_tile_once(f, s, once, base, tid, s_once, s_shut);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int idx = (int(inner.z) + 1) * 100 + (int(inner.y) + 1) * 10 + (int(inner.x) + 1);
    if (s_shut[idx]) {
        out.write(float4(0), id);
        return;
    }
    float4 x = float4(s_once[idx]);
    Slope w = slopes_tiled(c, idx, x, s_once, s_shut, way);
    if (w.even) {
        out.write(max(x, 0.0f), id);
        return;
    }
    float4 rise = up.read(id), fall = down.read(id);
    // A flow goes out of one cell and into the next: the smaller of what the one may give and the other may take.
    for (int a = 0; a < 3; a++) {
        float4 into = w.into[a], leaves = w.out[a];
        if (any(into != 0)) {
            uint3 e = uint3(c - along(a));
            into *= select(min(up.read(e), fall), min(down.read(e), rise), into > 0);
        }
        if (any(leaves != 0)) {
            uint3 e = uint3(c + along(a));
            leaves *= select(min(rise, down.read(e)), min(fall, up.read(e)), leaves > 0);
        }
        x += into - leaves;
    }
    out.write(fit(f, max(x, 0.0f), c, 3), id); // below 0 only by the last digit
}
// How much dye and how old the smoke is, for the next step's motion. `inform` has found the dye.
kernel void mark(constant Fine &f [[buffer(0)]], device const float *dye [[buffer(1)]],
                 texture3d<float> age [[texture(0)]], texture3d<float, access::write> out [[texture(1)]],
                 uint3 id [[thread_position_in_grid]]) {
    int3 n = f.coarse.xyz;
    out.write(float4(dye[(id.z * n.y + id.y) * n.x + id.x], f.settle > 0 || f.spread > 0 ? age.read(id).x : 0.0f, 0, 0),
              id);
}
// Whether all tiles that a motion cell lies in are off the list: then there is no gas in it.
static bool empty(constant Fine &f, device const uchar *wipe, int3 c) {
    int ratio = f.fine.x / f.coarse.x;
    int3 n = tiles(f), a = c * ratio / TILE, b = (c * ratio + ratio - 1) / TILE;
    for (int z = a.z; z <= b.z; z++)
        for (int y = a.y; y <= b.y; y++)
            for (int x = a.x; x <= b.x; x++)
                if (wipe[(z * n.y + y) * n.x + x] & LISTED) return false;
    return true;
}
// Averages of the fine fields replace the coarse ones, so lift and expansion answer to the sharp fire.
kernel void inform(constant Fine &f [[buffer(0)]], device float *soot [[buffer(1)]], device float *heat [[buffer(2)]],
                   device float *flame [[buffer(3)]], device atomic_uint *faults [[buffer(4)]],
                   device const uchar *wipe [[buffer(8)]], device float *dye [[buffer(9)]],
                   texture3d<float> in [[texture(0)]], uint3 id [[thread_position_in_grid]]) {
    int3 n = f.coarse.xyz, c = int3(id);
    int i = ((c.z + 1) * (n.y + 2) + c.y + 1) * (n.x + 2) + c.x + 1;
    if (empty(f, wipe, c)) {
        soot[i] = heat[i] = flame[i] = 0;
        dye[(c.z * n.y + c.y) * n.x + c.x] = 0;
        return;
    }
    // One filtered read between texels averages eight.
    int ratio = f.fine.x / n.x, m = ratio % 2 ? ratio : ratio / 2;
    float4 sum = 0;
    for (int z = 0; z < m; z++)
        for (int y = 0; y < m; y++)
            for (int x = 0; x < m; x++)
                sum += in.sample(smooth_clamp, (float3(c) + (float3(x, y, z) + 0.5) / m) / float3(n));
    sum /= m * m * m;
    soot[i] = sum.x;
    heat[i] = sum.y;
    flame[i] = sum.z;
    dye[(c.z * n.y + c.y) * n.x + c.x] = sum.w;
    // Also what grew too big for the half floats of the fine grid.
    if (!sound(float4(sum.xyz, 0))) atomic_fetch_add_explicit(&faults[1], 1, memory_order_relaxed);
}

// For Blender, which knows nothing of curds: the density with them in it, on a grid `times` finer.
kernel void lay_out(constant int4 &n [[buffer(0)]], device const half4 *shown [[buffer(1)]],
                    texture3d<float, access::write> out [[texture(0)]], uint3 id [[thread_position_in_grid]]) {
    out.write(float(shown[(id.z * n.y + id.y) * n.x + id.x].x), id);
}
kernel void refine(constant int4 &n [[buffer(0)]], constant Curds &curds [[buffer(1)]],
                   constant int &slice [[buffer(2)]], device half *out [[buffer(3)]],
                   texture3d<float> gas [[texture(0)]], texture3d<float> speeds [[texture(1)]],
                   texture3d<float> ride_a [[texture(2)]], texture3d<float> ride_b [[texture(3)]],
                   texture3d<float> noise [[texture(4)]], uint2 at [[thread_position_in_grid]]) {
    int3 m = n.xyz * n.w;
    float3 uvw = (float3(at.x, at.y, slice) + 0.5) / float3(m), size = float3(n.xyz) * curds.cell;
    int i = at.y * m.x + at.x;
    out[i] = 0;
    // Nothing within three cells: nothing to move.
    float near_by = 0;
    for (int k = 0; k < 27; k++)
        near_by =
            max(near_by, gas.sample(smooth_clamp, uvw + (float3(k % 3, k / 3 % 3, k / 9) - 1) * 1.5 / float3(n.xyz)).x);
    if (near_by <= 0) return;
    float3 p = curds.lo.xyz + uvw * size,
           x = (uvw - curdled(curds, speeds, ride_a, ride_b, noise, p, 2.5 * curds.cell / n.w) / size) * float3(n.xyz) -
               0.5,
           c = floor(x), f = x - c, g = 1 - f;
    float3 w0 = g * g * g / 6, w1 = 2.0 / 3 - 0.5 * f * f * (2 - f), w3 = f * f * f / 6, w2 = 1 - w0 - w1 - w3,
           a = w0 + w1, b = w2 + w3, lo = (c - 0.5 + w1 / a) / float3(n.xyz), hi = (c + 1.5 + w3 / b) / float3(n.xyz);
    float sum = 0;
    for (int k = 0; k < 8; k++) {
        bool3 s = bool3(k & 1, k & 2, k & 4);
        float3 w = select(a, b, s);
        sum += w.x * w.y * w.z * gas.sample(smooth_clamp, select(lo, hi, s)).x;
    }
    out[i] = half(sum);
}
