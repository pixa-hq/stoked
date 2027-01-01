// Thin water over ground: depth and flow in every column, seen from above. Meters, seconds.
// `State`: depth, depth times speed along x and y, depth times share of air. Tiles of 16 by 16 cells; only those near
// water run. Second order in space (limited slopes) and time (Heun). Bed steps after Chen and Noelle (2017): still
// water stays still, and thin water runs down steep ground.
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)

struct Sheet {
    int2 n;
    int across, stage;
    float cell, dt, time, clings;
    float aerate, bubbles, foam, stir, eddy, renew, most, whiteness;
    float share;
    uint seed;
    float mixes, uneven, clumps, gusts, gust, skin, rim;
};
constant float G = 9.81, DRY = 1e-5, TENSION = 7.2e-5; // tension over density, m3/s2

static uint mixed(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    return x ^ (x >> 16);
}
static float2 lattice(int3 c, uint s) {
    uint h = mixed(uint(c.x) * 0x8da6b343U ^ uint(c.y) * 0xd8163841U ^ uint(c.z) * 0xcb1ab31fU ^ s);
    return float2(h & 0xffff, h >> 16) / 32767.5 - 1;
}
// Two smooth random numbers around 0, changing over a length of 1.
static float2 noise(float3 p, uint s) {
    float3 b = floor(p), f = p - b;
    int3 c = int3(b);
    f = f * f * f * (f * (f * 6 - 15) + 10);
    float2 v[4];
    for (int k = 0; k < 4; k++) {
        int3 d(k & 1, k >> 1, 0);
        v[k] = mix(lattice(c + d, s), lattice(c + d + int3(0, 0, 1), s), f.z);
    }
    return 1.7 * mix(mix(v[0], v[1], f.x), mix(v[2], v[3], f.x), f.y);
}
static float2 speed(float4 a) {
    float h = a.x;
    return h < DRY ? float2(0) : a.yz * (2 * h / (h * h + max(h * h, 1e-7f)));
}
static float limited(float a, float b) {
    return a * b <= 0 ? 0 : sign(a) * min(1.3f * min(abs(a), abs(b)), 0.5f * abs(a + b));
}
static float2 limited(float2 a, float2 b) { return float2(limited(a.x, b.x), limited(a.y, b.y)); }
// Keeps edges of foam sharp.
static float sharp(float a, float b) {
    return a * b <= 0 ? 0 : sign(a) * min(min(2 * abs(a), 2 * abs(b)), 0.5f * abs(a + b));
}

// Water runs slower near the bed, so it carries more momentum than its mean speed says: this times as much (Chow 1959,
// for a logarithmic profile).
static float carries(constant Sheet &s, float h, float rough) {
    return 1 + min(s.uneven * 6 * G * rough * rough / pow(max(h, 2e-3f), 1 / 3.0f), 0.4f);
}

struct Side {
    float h, w, z, air, foam;
    float2 v;
};
struct Cell {
    float h, w, air, foam;
    float2 v;
};
struct Grid {
    constant Sheet &s;
    device const float4 *state;
    device const float *foam, *bed;
    int at(int2 c) const thread {
        c = clamp(c, int2(0), s.n - 1);
        return c.y * s.n.x + c.x;
    }
    Cell cell(int2 c) const thread {
        int i = at(c);
        float4 a = state[i];
        return Cell{a.x, a.x + bed[i], a.x > DRY ? a.w / a.x : 0, foam[i], speed(a)};
    }
};
// What a cell looks like at its side towards +d (`way` 1) or -d (-1), from it and its two neighbors.
static Side side(Cell a, Cell m, Cell b, float way) {
    float k = 0.5 * way;
    if (m.h < 1e-4) return Side{m.h, m.w, m.w - m.h, m.air, m.foam, m.v};
    // Beside dry ground a slope of the surface would be that of the ground.
    bool edge = a.h < DRY || b.h < DRY;
    float h = m.h + (edge ? 0 : k * limited(m.h - a.h, b.h - m.h)),
          w = m.w + (edge ? 0 : k * limited(m.w - a.w, b.w - m.w));
    return Side{h,
                w,
                w - h,
                m.air + k * sharp(m.air - a.air, b.air - m.air),
                max(0.0f, m.foam + k * sharp(m.foam - a.foam, b.foam - m.foam)),
                m.v + k * limited(m.v - a.v, b.v - m.v)};
}
struct Pass {
    float4 flow;
    float foam;
    float2 push;
}; // through a side: water, its motion along and across, air; push on the cell at the low and the high end
// `l` and `r` with speeds as (through the side, along it). `slip`: how much faster foam goes than the water below.
static Pass pass(Side l, Side r, float gl, float gr, bool wall_l, bool wall_r, float slip, float more) {
    float g = 0.5 * (gl + gr), z = min(max(l.z, r.z), min(l.w, r.w));
    if (wall_r) z = l.w;
    if (wall_l) z = r.w;
    float hl = clamp(l.w - z, 0.0f, l.h), hr = clamp(r.w - z, 0.0f, r.h);
    if (wall_r) hr = 0;
    if (wall_l) hl = 0;
    float ul = l.v.x, ur = r.v.x, cl = sqrt(g * hl), cr = sqrt(g * hr), extra = more * (more - 1);
    float dl = sqrt(extra * ul * ul + g * hl), dr = sqrt(extra * ur * ur + g * hr),
          a = min(more * ul - dl, more * ur - dr), b = max(more * ul + dl, more * ur + dr);
    if (hl <= DRY) a = min(a, ur - 2 * cr);
    if (hr <= DRY) b = max(b, ul + 2 * cl);
    a = min(a, 0.0f);
    b = max(b, 0.0f);
    float2 fl(hl * ul, more * hl * ul * ul + 0.5 * g * hl * hl), fr(hr * ur, more * hr * ur * ur + 0.5 * g * hr * hr),
        f = 0;
    if (b - a > 1e-6) f = (b * fl - a * fr + a * b * (float2(hr, hr * ur) - float2(hl, hl * ul))) / (b - a);
    Pass p;
    bool right = f.x > 0;
    p.flow = float4(f, more * f.x * (right ? l.v.y : r.v.y), f.x * (right ? l.air : r.air));
    float carry = abs(f.x) < 1e-9 ? 0 : (right ? ul : ur) + slip;
    p.foam = carry * (carry > 0 ? l.foam : r.foam);
    p.push = float2(0.5 * (gl - g) * hl * hl + 0.5 * gl * (l.h + hl) * (z - l.z),
                    0.5 * (gr - g) * hr * hr + 0.5 * gr * (r.h + hr) * (z - r.z));
    return p;
}
static float2 swap(float2 v, int a) { return a ? v.yx : v; }

// One stage of a step. Stage 1 also does what slows the water and whitens it.
kernel void step(constant Sheet &s [[buffer(0)]], device const uint *tiles [[buffer(1)]],
                 device const float4 *from [[buffer(2)]], device const float *foam_from [[buffer(3)]],
                 device const float *bed [[buffer(4)]], device const float2 *ground [[buffer(5)]],
                 device const float4 *first [[buffer(6)]], device const float *foam_first [[buffer(7)]],
                 device float4 *to [[buffer(8)]], device float *foam_to [[buffer(9)]], device float *wet [[buffer(10)]],
                 device const float4 *eddies [[buffer(11)]], uint3 group [[threadgroup_position_in_grid]],
                 uint3 l [[thread_position_in_threadgroup]]) {
    int2 c = int2(tiles[group.x] % s.across, tiles[group.x] / s.across) * 16 + int2(l.xy);
    if (any(c >= s.n)) return;
    Grid g{s, from, foam_from, bed};
    int i = g.at(c);
    Cell m = g.cell(c);
    float4 change = 0;
    float foamy = 0, squeeze = 0, dry = 0;
    float gm = ground[i].y;
    bool any_water = m.h > 0;
    for (int a = 0; a < 2; a++) {
        int2 d = a ? int2(0, 1) : int2(1, 0);
        Cell n[5] = {g.cell(c - 2 * d), g.cell(c - d), m, g.cell(c + d), g.cell(c + 2 * d)};
        any_water |= n[1].h > 0 || n[3].h > 0;
        for (int k = 0; k < 5; k++) n[k].v = swap(n[k].v, a);
        int il = g.at(c - d), ir = g.at(c + d);
        for (int e = 0; e < 2; e++) {
            Side l = side(n[e], n[e + 1], n[e + 2], 1), r = side(n[e + 1], n[e + 2], n[e + 3], -1);
            int low = e ? i : il, high = e ? ir : i;
            // Water creeps onto dry ground only once it is deep or fast enough to beat the pull of its skin.
            auto stuck = [&](Side q, float into, int dry) {
                float hold = s.clings * (0.6 + 0.8 * float(mixed(uint(dry) ^ s.seed) & 0xff) / 255);
                return wet[dry] == 0 && q.h > 0 && 0.5 * G * q.h * q.h + q.h * into * into < 0.5 * G * hold * hold;
            };
            float slip = 0.5 * (eddies[low][a + 2] + eddies[high][a + 2]);
            Pass p = pass(l, r, ground[low].y, ground[high].y, l.h <= DRY && stuck(r, max(-r.v.x, 0.0f), low),
                          r.h <= DRY && stuck(l, max(l.v.x, 0.0f), high), slip,
                          0.5 * (carries(s, n[e + 1].h, ground[low].x) + carries(s, n[e + 2].h, ground[high].x)));
            // Turbulence evens out speeds: a viscosity in proportion to the drag of the bed and the depth (Elder 1959).
            if (s.mixes > 0 && n[e + 1].h > DRY && n[e + 2].h > DRY) {
                auto thick = [&](Cell q, float rough) { return rough * length(q.v) * pow(max(q.h, 1e-3f), 5 / 6.0f); };
                float nu =
                    min(s.mixes * 0.5 * sqrt(G) * (thick(n[e + 1], ground[low].x) + thick(n[e + 2], ground[high].x)),
                        0.2 * s.cell * s.cell / s.dt);
                p.flow.yz -= nu / s.cell * min(n[e + 1].h, n[e + 2].h) * (n[e + 2].v - n[e + 1].v);
            }
            float sign = e ? -1 : 1;
            float2 along(p.flow.y + (e ? p.push.x : p.push.y), p.flow.z);
            along = swap(along, a);
            change += sign * float4(p.flow.x, along, p.flow.w);
            foamy += sign * p.foam;
            if (e) {
                Side q = side(n[1], n[2], n[3], -1);
                float pull = 0.5 * gm * (l.h + q.h) * (q.z - l.z);
                change += a ? float4(0, 0, pull, 0) : float4(0, pull, 0, 0);
            }
        }
        squeeze += n[0].v.x - n[4].v.x;
        // Where the front runs over ground that was dry until now.
        if (n[2].v.x > 0 ? wet[g.at(c + 2 * d)] == 0 : wet[g.at(c - 2 * d)] == 0) dry = max(dry, abs(n[2].v.x));
    }
    float k = s.dt / s.cell;
    float4 now = from[i] + k * change;
    float foam = foam_from[i] + k * foamy;
    if (s.stage) {
        now = 0.5 * (first[i] + now);
        foam = 0.5 * (foam_first[i] + foam);
    }
    if (!any_water) {
        to[i] = 0;
        foam_to[i] = 0;
        return;
    }
    now.x = max(now.x, 0.0f);
    foam = max(foam, 0.0f);
    if (now.x < DRY) {
        now.yzw = 0;
        if (now.x < 1e-7) now.x = 0;
        foam = 0;
    } else {
        now.w = clamp(now.w, 0.0f, now.x);
        if (s.stage) {
            float h = now.x;
            float2 v = speed(now);
            float tilt = sqrt(G / gm), fast = length(v) * tilt, rough = ground[i].x;
            v += s.dt * eddies[i].xy * fast; // stirring, in proportion to how fast it goes
            // Manning's law, and the drag of water's own thickness in a film; depth across the slope; taken at the end
            // of the step.
            float deep = max(h / tilt, 2e-4f);
            v /= 1 + s.dt * (G * rough * rough * fast / pow(deep, 4 / 3.0f) + 3e-6 / (deep * deep));
            float most = s.most / max(length(v), 1e-6f);
            if (most < 1) v *= most;
            now.yz = v * h;
            // How hard the water churns: from the drag of the bed, and where fast water runs into slow (the jump in
            // speed over four cells; a weak jump only ripples).
            float churn = sqrt(G) * rough * fast / pow(max(h, 1e-3f), 1 / 6.0f),
                  crash = max(0.0f, squeeze * min(1.0f, h / (2 * s.cell)) - 0.1 * sqrt(G * h));
            // Air enters where churning beats the skin of the water (a rather sharp onset at the Weber number `skin`),
            // and rises out again, sooner from thin water. On steep ground it takes less, and what the bed stirs in
            // fills 0.75 sin^0.75 of the slope (Hager 1991, chutes).
            float air = now.w / h, held = 0.75 * pow(max(0.0f, 1 - 1 / (tilt * tilt)), 0.375f);
            auto enters = [&](float u, float most, float skin) {
                float weber = u * u * h / TENSION / skin;
                return u * weber * weber / (weber * weber + 1) * max(0.0f, most - air);
            };
            float in = s.aerate / max(h, 4e-3f) *
                       (max(enters(churn, held, s.skin), enters(churn, 0.6, 150)) + enters(crash, 0.6, 50) +
                        s.rim * enters(dry, 0.8, 50)),
                  out = s.bubbles / max(h, 2e-3f);
            float next = (air + s.dt * in) / (1 + s.dt * out);
            foam += s.dt * out * next * h; // what comes up floats a while
            now.w = min(next, 0.9f) * h;
            foam /= 1 + s.dt / s.foam;
            if (h > 2e-4) wet[i] = 1;
        }
    }
    to[i] = now;
    foam_to[i] = foam;
}

// Eddies ride along: their pattern hangs on coordinates carried by the water, laid out anew in turns before they smear.
static float2 carried(device const float2 *moved, constant Sheet &s, float2 at) {
    float2 b = floor(at), f = at - b;
    int2 c = int2(b);
    auto v = [&](int2 q) {
        q = clamp(q, int2(0), s.n - 1);
        return moved[q.y * s.n.x + q.x];
    };
    return mix(mix(v(c), v(c + int2(1, 0)), f.x), mix(v(c + int2(0, 1)), v(c + 1), f.x), f.y);
}
// `moved`: how far the water in a cell has come since its pattern was laid out, for two patterns.
kernel void carry(constant Sheet &s [[buffer(0)]], device const uint *tiles [[buffer(1)]],
                  device const float4 *state [[buffer(2)]], device const float2 *a [[buffer(3)]],
                  device const float2 *b [[buffer(4)]], device float2 *a_to [[buffer(5)]],
                  device float2 *b_to [[buffer(6)]], device float4 *eddies [[buffer(7)]],
                  device const float2 *ground [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                  uint3 l [[thread_position_in_threadgroup]]) {
    int2 c = int2(tiles[group.x] % s.across, tiles[group.x] / s.across) * 16 + int2(l.xy);
    if (any(c >= s.n)) return;
    int i = c.y * s.n.x + c.x;
    float2 v = speed(state[i]), back = float2(c) - v * s.dt / s.cell;
    float h = state[i].x;
    float2 m[2] = {carried(a, s, back) + v * s.dt, carried(b, s, back) + v * s.dt};
    float4 sum = 0;
    for (int k = 0; k < 2; k++) {
        float turn = s.time / s.renew + 0.5 * k, phase = fract(turn);
        if (phase * s.renew < s.dt) m[k] = 0;
        float much = sinpi(phase);
        if (h < 1e-3) continue;
        float2 p = (float2(c) + 0.5) * s.cell - m[k];
        // Eddies about four times as wide as the water is deep, and those up to twice as large or small.
        for (int o = 0; o < 4; o++) {
            float wide = s.eddy / float(1 << o), off = log2(wide / clamp(4 * h, s.cell * 4, s.eddy)),
                  w = much * exp(-off * off);
            if (w < 0.02) continue;
            uint seed = s.seed + uint(floor(turn)) * 131 + k * 17 + o;
            float3 q(p / wide, s.time * 1.5 / s.renew);
            // Eddies turn: they neither pile water up nor pull it apart, or each would send out a wave that grows on a
            // slope.
            float spin = noise(q, seed).x;
            float2 e = noise(q * float3(1.7, 1.7, 1) + 31.4, seed + 7);
            float2 n =
                8 * float2(noise(q + float3(0, 0.05, 0), seed).x - spin, spin - noise(q + float3(0.05, 0, 0), seed).x);
            sum += w * float4(n, e);
        }
    }
    a_to[i] = m[0];
    b_to[i] = m[1];
    // Speed near the bed against the whole, from its roughness: how strong eddies are.
    float share = s.stir * sqrt(G) * ground[i].x / pow(max(h, 2e-3f), 1 / 6.0f);
    // The drag of the bed comes in bursts, a patch at a time: that is what new waves grow from.
    float beat = sum.z;
    if (s.gust > 0) beat = noise(float3((float2(c) + 0.5) * s.cell / s.gust, s.time / s.renew), s.seed + 77).x;
    float burst = s.gusts * beat * G * ground[i].x * ground[i].x / pow(max(h, 4e-3f), 4 / 3.0f);
    eddies[i] = float4(sum.xy * share * 4 / s.renew + burst * v, sum.zw * share * length(v) * 0.7);
}

// The fastest signal in each tile, or -1 where it is dry.
kernel void scan(constant Sheet &s [[buffer(0)]], device const uint *tiles [[buffer(1)]],
                 device const float4 *state [[buffer(2)]], device float *fastest [[buffer(3)]],
                 device const float2 *ground [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
                 uint3 l [[thread_position_in_threadgroup]], uint k [[thread_index_in_threadgroup]],
                 threadgroup float *top [[threadgroup(0)]]) {
    int2 c = int2(tiles[group.x] % s.across, tiles[group.x] / s.across) * 16 + int2(l.xy);
    top[k] = -1;
    if (all(c < s.n)) {
        float4 a = state[c.y * s.n.x + c.x];
        if (a.x > 0) {
            float2 v = abs(speed(a));
            float u = max(v.x, v.y), more = carries(s, a.x, ground[c.y * s.n.x + c.x].x);
            top[k] = more * u + sqrt(more * (more - 1) * u * u + G * a.x);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k == 0) {
        float m = -1;
        for (int j = 0; j < 256; j++) m = max(m, top[j]);
        fastest[tiles[group.x]] = m;
    }
}
// Keep a source full.
kernel void feed(constant Sheet &s [[buffer(0)]], device const uint *tiles [[buffer(1)]],
                 device float4 *state [[buffer(2)]], device const float4 *source [[buffer(3)]],
                 uint3 group [[threadgroup_position_in_grid]], uint3 l [[thread_position_in_threadgroup]]) {
    int2 c = int2(tiles[group.x] % s.across, tiles[group.x] / s.across) * 16 + int2(l.xy);
    if (any(c >= s.n)) return;
    int i = c.y * s.n.x + c.x;
    float4 q = source[i];
    if (q.x > 0) state[i] = float4(q.x, q.x * q.yz, state[i].w);
}
// Add up what an open shutter sees: depth, and how white the water is.
kernel void expose(constant Sheet &s [[buffer(0)]], device const uint *tiles [[buffer(1)]],
                   device const float4 *state [[buffer(2)]], device const float *foam [[buffer(3)]],
                   device float2 *seen [[buffer(4)]], device const float2 *moved_a [[buffer(5)]],
                   device const float2 *moved_b [[buffer(6)]], device const float2 *ground [[buffer(7)]],
                   uint3 group [[threadgroup_position_in_grid]], uint3 l [[thread_position_in_threadgroup]]) {
    int2 c = int2(tiles[group.x] % s.across, tiles[group.x] / s.across) * 16 + int2(l.xy);
    if (any(c >= s.n)) return;
    int i = c.y * s.n.x + c.x;
    if (state[i].x <= 0) return;
    float t = s.whiteness * (state[i].w / 4e-3 + foam[i] / 1e-3);
    // Finer than the cells carry: bubbles gather in threads, and eddies dimple the surface by their pressure. Both ride
    // along; `dt` is how far the water is from where the patterns are.
    float2 v = speed(state[i]);
    float h = state[i].x, threads = 0, dimple = 0, sizes = 0;
    if (dot(v, v) > 1e-4)
        for (int k = 0; k < 2; k++) {
            float turn = s.time / s.renew + 0.5 * k, much = sinpi(fract(turn));
            float2 p = (float2(c) + 0.5) * s.cell - (k ? moved_b[i] : moved_a[i]) - v * s.dt;
            for (int o = 0; o < 4; o++) {
                float wide = max(s.eddy / float(1 << o), 2.5f * s.cell);
                float2 n = 0;
                // Drawn out along the flow, as water shears them.
                for (int j = -4; j <= 4; j++)
                    n += 0.3 * noise(float3((p + 0.6 * j * wide * normalize(v)) / wide, s.time / s.renew),
                                     s.seed + uint(floor(turn)) * 131 + k * 17 + o + 900);
                threads += much * (1.36 - 2 * abs(n.x));
                if (o > 0) dimple += much * n.y;
                if (k == 0) sizes += 1;
                if (wide <= 2.5 * s.cell) break;
            }
        }
    // Spread 1 about 0 (measured), so that `clumps` moves white from one place to another and adds none.
    if (sizes > 0) t *= exp(s.clumps * threads / (1.155f * sqrt(sizes)) - 0.5f * s.clumps * s.clumps);
    float rough = ground[i].x, drag = G * rough * rough * dot(v, v) / pow(max(h, 2e-3f), 1 / 3.0f),
          lift = min(s.stir * drag / (2 * G), 0.1 * h);
    seen[i] += s.share * float2(h + lift * dimple, t / (1 + t));
}
