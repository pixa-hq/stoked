#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;

constant float FAR = 1e5;
constant uint SOLID = 1;   // what casts shadows: everything but footage
constant uint STANDIN = 4; // what stands for things in the footage
constant uint BEFORE = 8;  // footage that hides our pieces even where they are nearer
struct Uniforms {
    float4 cam_x, cam_y, cam_z, cam_p; // columns of the camera pose; x.w, y.w lens shift; p.w unused
    float4 lens; // tan(v/2) * aspect, tan(v/2), clamp for indirect light, 1 to skip lamps and ambient
    float4 ambient; // w: 1 if smoke stands in the way of the sky for shaded footage
    uint width, height, samples, first_sample;
    uint lamps, sparks, bounces, frame;
    float4 zenith; // sky color overhead; `ambient` is the horizon
};
static float3 sky(constant Uniforms &u, float3 d) {
    return mix(u.ambient.rgb, u.zenith.rgb, smoothstep(0.0, 0.42, d.z));
}
static float luma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }
// Share of light smoke keeps at each bounce, from how bright a thick cloud of it looks under an even sky (van de Hulst;
// `g`: how much goes on forward).
static float3 kept(float3 color, float g) {
    float3 b = 1.139 + 1.17 * color, s = (b - sqrt(b * b - 4 * 0.139 * (1 - color))) / 0.278, s2 = max(s * s, 6e-4f);
    return (1 - s2) / (1 - g * s2);
}
// FOLLOWED is set by gpu.rs: how the smoke of this picture is lit.
struct Instance {
    float4 r0, r1, r2;
    uint first_index, first_vertex, material, heap;
}; // heap: 1 for heaps; from 2 on, 2 + where the points of a thing that bends start
struct Mat {
    float4 base;
    float4 rm;
    float4 shine;
}; // base.w: share of the light let through that passes between the threads, undyed; shine: for things that are neither
   // heap nor plate color and roughness of the sheen; roughness, metallic, 1 to show the plate; for heaps the width of
   // a grain and of the mesh's finest shape, else the share of light let through; shine.w for heaps: how far light goes
   // inside before it has turned around, 0 if none gets in
struct Plate {
    float4 x, y, z, p, lens;
}; // where the plate was filmed from; lens = its tangents, then its center
struct Lamp {
    float4 p;
    float4 i;
}; // position + radius, intensity
struct Spark {
    float4 a;
    float4 b;
    float4 i;
}; // a.w = cdf up to and including this one, b.w = radius squared, i = intensity
// Corner, 1 if present; 1 / size, cell size; phase; then the box that holds anything visible.
// Its texture holds extinction, then glow in red, green and blue, all per meter.
struct Smoke {
    float4 lo, inv, look, albedo, from, to;
};

constexpr sampler trilinear(coord::normalized, filter::linear, mip_filter::nearest, address::clamp_to_edge);
// Smooth curve through the cells (cubic B-spline), so that cells wider than a pixel never show as blocks.
static float4 smoothly(texture3d<float> t, float3 uvw) {
    float3 n = float3(t.get_width(), t.get_height(), t.get_depth()), x = uvw * n - 0.5, i = floor(x), f = x - i,
           g = 1 - f;
    float3 w0 = g * g * g / 6, w1 = 2.0 / 3 - 0.5 * f * f * (2 - f), w3 = f * f * f / 6, w2 = 1 - w0 - w1 - w3;
    // Eight filtered reads stand in for all 64 cells.
    float3 a = w0 + w1, b = w2 + w3, lo = (i - 0.5 + w1 / a) / n, hi = (i + 1.5 + w3 / b) / n;
    float4 sum = 0;
    for (int k = 0; k < 8; k++) {
        bool3 s = bool3(k & 1, k & 2, k & 4);
        float3 w = select(a, b, s);
        sum += w.x * w.y * w.z * t.sample(trilinear, select(lo, hi, s));
    }
    return sum;
}
// The part of `a + t d`, t in [0, most], that may hold smoke or fire.
static bool crosses(constant Smoke &s, float3 a, float3 d, float most, thread float2 &range) {
    float3 p = (s.from.xyz - a) / d, q = (s.to.xyz - a) / d;
    float3 near = min(p, q), far = max(p, q);
    range = float2(max(max3(near.x, near.y, near.z), 0.0f), min(min3(far.x, far.y, far.z), most));
    return range.x < range.y;
}
// Optical depth between two points, in at most `most` samples.
static float optical(constant Smoke &s, texture3d<float> gas, float3 a, float3 b, float shift, uint most) {
    float2 range;
    float3 d = b - a;
    if (!crosses(s, a, d, 1, range)) return 0;
    float far = (range.y - range.x) * length(d);
    uint n = clamp(uint(far / (2 * s.inv.w)) + 1, 1u, most);
    // Read averages as wide as the step, so long strides miss nothing.
    float sum = 0, wide = clamp(log2(far / (n * s.inv.w)), 0.0f, 4.0f);
    for (uint i = 0; i < n; i++)
        sum +=
            gas.sample(trilinear, (a + d * mix(range.x, range.y, (i + shift) / n) - s.lo.xyz) * s.inv.xyz, level(wide))
                .x;
    return sum / n * far;
}

// Light a ray collects from the smoke itself, split into what the fire gives off (`fire`) and
// what the cloud scatters. This is how a glowing cloud lights the ground beside it.
static float4 cloud(constant Smoke &s, texture3d<float> gas, texture3d<float> light, texture3d<float> tint, float3 a,
                    float3 d, float most, float shift, thread float3 &fire) {
    float2 range;
    fire = 0;
    if (!crosses(s, a, d, most, range)) return float4(0, 0, 0, 1);
    uint n = clamp(uint((range.y - range.x) / (2 * s.inv.w)) + 1, 1u, 24u);
    float step = (range.y - range.x) / n, clear = 1, wide = clamp(log2(step / s.inv.w), 0.0f, 4.0f);
    float3 sum = 0;
    for (uint i = 0; i < n && clear > 0.01; i++) {
        float3 uvw = (a + d * (range.x + (i + shift) * step) - s.lo.xyz) * s.inv.xyz;
        float4 g = gas.sample(trilinear, uvw, level(wide));
        float sigma = g.x, pass = exp(-sigma * step), share = clear * (sigma > 1e-3 ? (1 - pass) / sigma : step);
        fire += share * g.yzw;
        if (sigma > 1e-4) {
            float4 l = light.sample(trilinear, uvw);
            if (l.a > 1e-3)
                sum += share * sigma *
                       (FOLLOWED ? kept(tint.sample(trilinear, uvw).rgb, s.look.x) : tint.sample(trilinear, uvw).rgb) *
                       l.rgb / l.a;
        }
        clear *= pass;
    }
    return float4(sum, clear);
}
// Share of a lamp's light that gets through, looked up from `shade` inside the grid for the first four lamps.
static float dimming(constant Smoke &s, texture3d<float> gas, texture3d<float> shade, float3 p, float3 lamp, uint i,
                     float shift) {
    float3 uvw = (p - s.lo.xyz) * s.inv.xyz;
    if (i < 4 && all(uvw >= 0) && all(uvw <= 1)) return exp(-shade.sample(trilinear, uvw)[i]);
    return exp(-optical(s, gas, p, lamp, shift, 16));
}

// All bodies of smoke, four textures each: gas, shade, light, tint. `lo.w` of the first says how many there are.
constant uint BODIES = 8;
typedef array<texture3d<float>, 4 * BODIES> Air;
static float dimming(constant Smoke *s, thread const Air &air, float3 p, float3 lamp, uint i, float shift) {
    float clear = 1;
    for (uint k = 0; k < uint(s->lo.w) && clear > 1e-4; k++)
        clear *= dimming(s[k], air[4 * k], air[4 * k + 1], p, lamp, i, shift);
    return clear;
}
static float optical(constant Smoke *s, thread const Air &air, float3 a, float3 b, float shift, uint most) {
    float sum = 0;
    for (uint k = 0; k < uint(s->lo.w); k++) sum += optical(s[k], air[4 * k], a, b, shift, most);
    return sum;
}
// How much of a lamp is seen from `p` in body `own` through the other bodies. `own`: which body, then from bit 8 on the
// bodies that reach into its box: what of them lies inside is counted with its own smoke (`join_smoke`), so only what
// stands behind the box counts here.
static float through_others(constant Smoke *s, thread const Air &air, uint own, float3 p, float3 lamp, uint i) {
    float clear = 1;
    uint self = own & 255;
    float3 out = p;
    if (own >> 8) {
        float3 way = lamp - p, far = (select(s[self].lo.xyz, s[self].lo.xyz + 1 / s[self].inv.xyz, way > 0) - p) /
                                     select(way, float3(1e-20f), way == 0);
        out = p + way * clamp(min3(far.x, far.y, far.z), 0.0f, 1.0f);
    }
    for (uint k = 0; k < uint(s->lo.w); k++)
        if (k != self) clear *= dimming(s[k], air[4 * k], air[4 * k + 1], own >> (8 + k) & 1 ? out : p, lamp, i, 0.5);
    return clear;
}
// `cloud` for bodies that overlap along the ray: walked at once, their smoke added up. Each keeps its own steps;
// wherever one of them takes the next one a stretch ends.
static float4 mixed(constant Smoke *s, thread const Air &air, float3 a, float3 d, thread const float2 *range,
                    float shift, thread float3 &fire) {
    uint n = uint(s->lo.w);
    float next[BODIES], step[BODIES], sigma[BODIES], alone[BODIES];
    float3 burns[BODIES], sends[BODIES];
    uint left[BODIES];
    for (uint k = 0; k < n; k++) {
        float far = range[k].y - range[k].x;
        bool in = far > 0;
        left[k] = in ? clamp(uint(far / (2 * s[k].inv.w)) + 1, 1u, 24u) : 0;
        step[k] = in ? far / left[k] : 1;
        next[k] = in ? range[k].x : INFINITY;
        sigma[k] = 0;
        alone[k] = 1;
        burns[k] = 0;
        sends[k] = 0;
    }
    float3 sum = 0;
    float clear = 1, at = 0;
    fire = 0;
    while (clear > 1e-3) {
        float t = INFINITY, thick = 0;
        uint k = 0;
        float3 burn = 0, send = 0;
        for (uint j = 0; j < n; j++) {
            if (next[j] < t) {
                t = next[j];
                k = j;
            }
            thick += sigma[j];
            burn += burns[j];
            send += sends[j];
        }
        if (t == INFINITY) break;
        float far = t - at, pass = exp(-thick * far), share = clear * (thick > 1e-3 ? (1 - pass) / thick : far);
        fire += share * burn;
        sum += share * send;
        clear *= pass;
        at = t;
        sigma[k] = 0;
        burns[k] = 0;
        sends[k] = 0;
        if (left[k] == 0 || alone[k] <= 0.01) {
            next[k] = INFINITY;
            continue;
        }
        float3 uvw = (a + d * (t + shift * step[k]) - s[k].lo.xyz) * s[k].inv.xyz;
        float4 g = air[4 * k].sample(trilinear, uvw, level(clamp(log2(step[k] / s[k].inv.w), 0.0f, 4.0f)));
        sigma[k] = g.x;
        burns[k] = g.yzw;
        if (g.x > 1e-4) {
            float4 l = air[4 * k + 2].sample(trilinear, uvw);
            float3 tint = air[4 * k + 3].sample(trilinear, uvw).rgb;
            if (l.a > 1e-3) sends[k] = g.x * (FOLLOWED ? kept(tint, s[k].look.x) : tint) * l.rgb / l.a;
        }
        alone[k] *= exp(-g.x * step[k]);
        left[k]--;
        next[k] = t + step[k];
    }
    return float4(sum, clear);
}
// Nearest first, each seen through the ones before it; those that overlap all at once.
static float4 clouds(constant Smoke *s, thread const Air &air, float3 a, float3 d, float most, float shift,
                     thread float3 &fire) {
    float4 sum = float4(0, 0, 0, 1);
    fire = 0;
    uint done = 0, n = uint(s->lo.w);
    if (n > 1) {
        float2 range[BODIES];
        bool overlap = false;
        for (uint k = 0; k < n; k++) {
            if (!crosses(s[k], a, d, most, range[k])) range[k] = float2(0);
            for (uint j = 0; j < k; j++)
                if (max(range[j].x, range[k].x) < min(range[j].y, range[k].y)) overlap = true;
        }
        if (overlap) return mixed(s, air, a, d, range, shift, fire);
    }
    for (uint j = 0; j < n && sum.a > 0.01; j++) {
        uint next = n;
        float near = INFINITY;
        for (uint k = 0; k < n; k++) {
            float2 r;
            if (!(done >> k & 1) && crosses(s[k], a, d, most, r) && r.x < near) {
                near = r.x;
                next = k;
            }
        }
        if (next == n) break;
        done |= 1u << next;
        float3 glow;
        float4 one = cloud(s[next], air[4 * next], air[4 * next + 2], air[4 * next + 3], a, d, most, shift, glow);
        fire += sum.a * glow;
        sum = float4(sum.rgb + sum.a * one.rgb, sum.a * one.a);
    }
    return sum;
}

struct Rng {
    uint s;
    float next() {
        s = s * 747796405u + 2891336453u;
        uint w = ((s >> ((s >> 28) + 4u)) ^ s) * 277803737u;
        return float(((w >> 22) ^ w) >> 8) * 0x1p-24f;
    }
    float2 two() {
        float a = next();
        return float2(a, next());
    }
};
static uint hash3(uint a, uint b, uint c) {
    uint h = a * 0x8da6b343u ^ b * 0xd8163841u ^ c * 0xcb1ab31fu;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return h;
}
static void basis(float3 n, thread float3 &t, thread float3 &b) {
    float s = n.z >= 0 ? 1.0 : -1.0, a = -1.0 / (s + n.z), c = n.x * n.y * a;
    t = float3(1 + s * n.x * n.x * a, s * c, -s * n.x);
    b = float3(c, s + n.y * n.y * a, -n.y);
}

// The light that comes to `p` out of direction `d`, followed from bounce to bounce through the smoke by chance: where a
// flight ends, the smoke there keeps its share, sends on what the lamps bring it, and the next flight begins. The
// formula in smoke.metal is made for what a camera sees of a cloud: from below it gives pale clouds more than twice the
// light they have. `low`: what sunless ground sends back under an open sky.
static float3 wander(constant Uniforms &u, constant Smoke *s, thread const Air &air, constant Lamp *lamps,
                     instance_acceleration_structure scene, thread intersector<triangle_data, instancing> &closest,
                     thread intersector<triangle_data, instancing> &any, float3 p, float3 d, float3 low,
                     thread Rng &r) {
    float3 sum = 0, weight = 1;
    uint n = uint(s->lo.w);
    for (int bounce = 0; bounce < 128; bounce++) {
        float2 range[BODIES];
        float from = INFINITY, to = 0;
        for (uint k = 0; k < n; k++) {
            if (!crosses(s[k], p, d, FAR, range[k])) {
                range[k] = float2(0);
                continue;
            }
            from = min(from, range[k].x);
            to = max(to, range[k].y);
        }
        auto hit = closest.intersect(ray(p, d, bounce ? 0.0 : 1e-3, FAR), scene, SOLID | STANDIN);
        float wall = hit.type == intersection_type::none ? FAR : hit.distance, left = -log(max(1 - r.next(), 1e-7f)),
              t = from, g = 0;
        to = min(to, wall);
        float3 color = 0;
        bool met = false;
        float shift = r.next();
        while (t < to) {
            float step = INFINITY, thick = 0;
            float3 tint = 0;
            // Steps of two cells; where a wide look finds nothing, of eight.
            float wide = 0;
            for (uint k = 0; k < n; k++) {
                if (t >= range[k].y) continue;
                if (t < range[k].x) {
                    step = min(step, range[k].x - t + 1e-3f);
                    continue;
                }
                float3 uvw = (p + d * (t + shift * 2 * s[k].inv.w) - s[k].lo.xyz) * s[k].inv.xyz;
                wide += air[4 * k].sample(trilinear, uvw, level(4)).x;
                step = min(step, 2 * s[k].inv.w);
                float here = air[4 * k].sample(trilinear, uvw, level(1)).x;
                if (here <= 0) continue;
                thick += here;
                tint += here * kept(air[4 * k + 3].sample(trilinear, uvw).rgb, s[k].look.x);
                g += here * s[k].look.x;
            }
            if (step == INFINITY) break;
            if (wide <= 0) step *= 4;
            step = min(step, to - t + 1e-4f);
            if (thick * step >= left) {
                t += left / thick;
                color = tint / thick;
                g /= thick;
                met = true;
                break;
            }
            g = 0;
            left -= thick * step;
            t += step;
        }
        if (!met) {
            if (hit.type == intersection_type::none) return sum + weight * (d.z > 0 ? sky(u, d) : low);
            // A wall or the ground gives back a quarter of what reaches it from above.
            float3 at = p + d * wall;
            return sum + weight * low * exp(-optical(s, air, at, at + float3(0, 0, 1e3), r.next(), 12));
        }
        p += d * min(t, to);
        weight *= color;
        if (u.lamps > 0) {
            uint i = min(uint(r.next() * u.lamps), u.lamps - 1);
            float3 way = lamps[i].p.xyz - p;
            float d2 = length_squared(way), far = sqrt(d2), c = dot(way, d) / far, b = 1 + g * g - 2 * g * c;
            float3 f = lamps[i].i.rgb * (float(u.lamps) * (1 - g * g) / (4 * M_PI_F * b * sqrt(b)) /
                                         (d2 + lamps[i].p.w * lamps[i].p.w));
            if (max3(f.x, f.y, f.z) > 1e-6 &&
                any.intersect(ray(p, way / far, 0.0, far * 0.999), scene, SOLID).type == intersection_type::none)
                sum += weight * f * dimming(s, air, p, lamps[i].p.xyz, i, r.next());
        }
        // What is nearly used up seldom goes on, and then counts for the rest.
        float live = max3(weight.x, weight.y, weight.z);
        if (live < 0.3f) {
            if (r.next() * 0.3f >= live) return sum;
            weight *= 0.3f / live;
        }
        float x = r.next(), c = 1 - 2 * x, phi = 2 * M_PI_F * r.next();
        if (abs(g) > 1e-3) {
            float q = (1 - g * g) / (1 - g + 2 * g * (1 - x));
            c = (1 + g * g - q * q) / (2 * g);
        }
        float3 a, b;
        basis(d, a, b);
        float w = sqrt(max(0.0f, 1 - c * c));
        d = normalize(w * cos(phi) * a + w * sin(phi) * b + c * d);
    }
    return sum;
}

struct Surface {
    float3 p, n, v, base;
    float rough, metal;
    float4 sheen;
};

static float3 matte(thread const Surface &s, float3 l) {
    return s.base * ((1 - s.metal) * M_1_PI_F * max(dot(s.n, l), 0.0f));
}
// GGX. Returns f * cos.
static float3 gloss(thread const Surface &s, float3 l) {
    float nl = dot(s.n, l), nv = max(dot(s.n, s.v), 1e-3);
    if (nl <= 0 || dot(s.n, s.v) < 0) return 0;
    float3 h = normalize(s.v + l);
    float nh = saturate(dot(s.n, h)), vh = saturate(dot(s.v, h));
    float a = max(s.rough, 0.05f) * max(s.rough, 0.05f), a2 = a * a;
    float q = nh * nh * (a2 - 1) + 1, d = a2 / (M_PI_F * q * q);
    float vis = 0.5 / (nl * sqrt(nv * nv * (1 - a2) + a2) + nv * sqrt(nl * nl * (1 - a2) + a2));
    float3 f0 = mix(float3(0.04), s.base, s.metal);
    float3 f = f0 + (1 - f0) * pow(1 - vh, 5);
    return f * (d * vis * nl);
}
// Light thrown back by fibers that stand up from cloth, strongest at a flat angle (Estevez and Kulla 2017, with the
// short masking term of Neubelt and Pettineo). f * cos.
static float3 fuzz(thread const Surface &s, float3 l) {
    float nl = dot(s.n, l), nv = dot(s.n, s.v);
    if (nl <= 0 || nv <= 0) return 0;
    float nh = saturate(dot(s.n, normalize(s.v + l))), k = 1 / max(s.sheen.w * s.sheen.w, 0.02f);
    return s.sheen.rgb *
           ((2 + k) * pow(max(1 - nh * nh, 1e-6f), 0.5f * k) / (2 * M_PI_F) / (4 * (nl + nv - nl * nv)) * nl);
}
static float3 bsdf(thread const Surface &s, float3 l) {
    float3 f = matte(s, l) + gloss(s, l);
    if (s.sheen.w > 0) f += fuzz(s, l);
    return f;
}
static float spec_chance(thread const Surface &s) {
    float3 f0 = mix(float3(0.04), s.base, s.metal);
    float f = max3(f0.x, f0.y, f0.z) + 0.3 * pow(1 - saturate(dot(s.n, s.v)), 5);
    float d = max3(s.base.x, s.base.y, s.base.z) * (1 - s.metal);
    if (dot(s.n, s.v) < 0) return 0; // seen from behind: no shine
    return clamp(f / (f + d + 1e-5), 0.1f, 0.95f);
}
static float3 sample_dir(thread const Surface &s, thread Rng &r, thread float &pdf) {
    float3 t, b;
    basis(s.n, t, b);
    float pick = r.next(), ps = spec_chance(s);
    float2 u = r.two();
    float a = max(s.rough, 0.05f) * max(s.rough, 0.05f), a2 = a * a;
    float phi = 2 * M_PI_F * u.y;
    float3 l;
    if (pick < ps) {
        float c = sqrt((1 - u.x) / (1 + (a2 - 1) * u.x)), k = sqrt(max(0.0, 1 - c * c));
        float3 h = t * (k * cos(phi)) + b * (k * sin(phi)) + s.n * c;
        l = reflect(-s.v, h);
    } else {
        float k = sqrt(u.x);
        l = t * (k * cos(phi)) + b * (k * sin(phi)) + s.n * sqrt(1 - u.x);
    }
    float nl = dot(s.n, l);
    if (nl <= 0) {
        pdf = 0;
        return l;
    }
    float3 h = normalize(s.v + l);
    float nh = saturate(dot(s.n, h)), q = nh * nh * (a2 - 1) + 1;
    pdf = ps * a2 / (M_PI_F * q * q) * nh / (4 * max(dot(s.v, h), 1e-4)) + (1 - ps) * nl * M_1_PI_F;
    return l;
}

// ---- Water: a clear body with a bright skin. `id` is its instance, or -1 for none.
struct Wet {
    float4 clear, murk, soak;
    int id;
    float rough;
    int2 pad;
    float4 from;
    int4 cells;
    float4 keeps;
}; // light lost per meter; color of deep water; the share of its light that wet ground keeps, w 1 for a thin sheet,
   // whose foam covers a part of it and has no depth
struct Skin {
    packed_float3 n;
    float foam, deep;
}; // deep: of a thin sheet, meters down to the ground
constant float BUBBLES = 200;              // times light turns per meter where water is full of them
static float fresnel(float c, float eta) { // eta: index on this side over that on the other
    float s2 = eta * eta * (1 - c * c);
    if (s2 >= 1) return 1;
    float t = sqrt(1 - s2), a = (eta * c - t) / (eta * c + t), b = (c - eta * t) / (c + eta * t);
    return 0.5 * (a * a + b * b);
}
// Fine look of a heap at `p`, which moves along with the material: a color factor, and how its surface tilts. Shapes
// from a grain to the finest of the mesh, each only as far as a pixel, `wide` meters across, can show it.
static float4 fine(float3 p, float grain, float gap, float wide) {
    float4 sum = 0;
    float size = max(grain, wide * 0.7f), total = 0;
    // What is too small to see still leaves some unevenness between pixels.
    for (int k = 0; k < 6 && size < gap * 3; k++, size *= 1.9) {
        float3 q = p / size, c = floor(q), f = q - c;
        f = f * f * (3 - 2 * f);
        float4 here = 0;
        for (int i = 0; i < 8; i++) {
            float3 o = float3(i & 1, i >> 1 & 1, i >> 2), w = select(1 - f, f, o > 0);
            int3 g = int3(c + o);
            uint h = hash3(uint(g.x) + k * 977u, uint(g.y), uint(g.z));
            here += w.x * w.y * w.z * (float4(h & 255, h >> 8 & 255, h >> 16 & 255, h >> 24) / 127.5 - 1);
        }
        float share = size < gap ? 1.0 : gap / size;
        sum += here * share;
        total += share * share;
    }
    return total > 0 ? sum / sqrt(total) * 1.5 : 0;
}
struct GrainSkin {
    packed_float3 n, drift;
    float packed;
};

// The flat triangle a ray starts from, and which way it leaves. Such a ray cannot meet that triangle again. Metal says
// it does when the triangle is very long for its width: the distance is then wrong by about length squared over width
// times 2e-8 (1.4 mm for 800 x 9 m), more than any start above the surface that would still leave shadows where things
// touch. So such an answer is passed over and the ray goes on from there.
struct Start {
    uint triangle, instance;
    float3 face;
};
constant uint NOWHERE = ~0u;
template <class Hit> static bool same(Hit h, Start from, float3 way) {
    return h.type != intersection_type::none && h.primitive_id == from.triangle && h.instance_id == from.instance &&
           dot(way, from.face) > 0;
}
template <class Rays>
static auto meet(thread Rays &rays, thread ray &l, instance_acceleration_structure scene, uint mask, Start from) {
    auto h = rays.intersect(l, scene, mask);
    for (uint k = 0; k < 4 && same(h, from, l.direction); k++) {
        l.min_distance = h.distance * 1.00001f + 1e-6f;
        h = rays.intersect(l, scene, mask);
    }
    return h;
}
template <class Rays>
static bool open(thread Rays &rays, ray l, instance_acceleration_structure scene, uint mask, Start from) {
    auto h = meet(rays, l, scene, mask, from);
    return h.type == intersection_type::none || same(h, from, l.direction);
}
// A normal between three others, which may cancel where a drop is smaller than the mesh can show.
static float3 facing(float3 n, float3 ray) {
    float l = length_squared(n);
    return l > 1e-8 ? n / sqrt(l) : -ray;
}
// By its bits: the compiler may assume that numbers are finite.
static bool broken(float3 x) { return any((as_type<uint3>(x) & 0x7f800000u) == 0x7f800000u); }

// How wet the set is at a place, 0 to 1: `from` is the corner of the grid and its cell, `cells` its size and whether
// there is any.
static float soaked_at(constant Wet &wet, device const uchar *soaked, float3 p) {
    if (wet.cells.w == 0) return 0;
    float3 x = (p - wet.from.xyz) / wet.from.w - 0.5;
    int3 c = int3(floor(x)), n = wet.cells.xyz;
    float3 t = x - float3(c);
    float sum = 0;
    if (any(c < 0) || any(c >= n - 1)) return 0;
    for (int k = 0; k < 8; k++) {
        int3 e = int3(k & 1, k >> 1 & 1, k >> 2);
        float3 w = select(1 - t, t, e == 1);
        int3 q = c + e;
        sum += w.x * w.y * w.z * float(soaked[(q.z * n.y + q.y) * n.x + q.x]);
    }
    return sum / 255;
}

kernel void
trace(constant Uniforms &u [[buffer(0)]], device float4 *accum [[buffer(1)]],
      instance_acceleration_structure scene [[buffer(2)]], constant Instance *instances [[buffer(3)]],
      device const packed_float3 *vertices [[buffer(4)]], device const uint *indices [[buffer(5)]],
      constant Mat *materials [[buffer(6)]], constant Lamp *lamps [[buffer(7)]],
      device const Spark *sparks [[buffer(8)]],
      device float4 *guide [[buffer(9)]], // normal sum, squared luminance sum
      constant Smoke *smoke [[buffer(10)]],
      device float4 *cover [[buffer(
          11)]], // samples that hit something and their summed depth, for the nearest thing here and for all behind it
      Air air [[texture(5)]],
      device const packed_float3 *paint [[buffer(12)]], // color of each corner, times its material's
      constant Plate &plate [[buffer(13)]], texture2d<float> footage [[texture(4)]], constant Wet &wet [[buffer(16)]],
      device const Skin *skin [[buffer(17)]], device const uint *skin_index [[buffer(18)]],
      device const GrainSkin *grain_skin [[buffer(14)]],      // of heaps
      device float4 *speckle [[buffer(15)]],                  // fine look of heaps, and how many samples saw one
      device const packed_float3 *bent_points [[buffer(19)]], // of what bends, in the world
      device const packed_float3 *bent_normals [[buffer(20)]],
      constant float4 *haze_box
      [[buffer(21)]], // corners of the box that holds all smoke; w of the first is 1 if there is any
      device const uchar *soaked [[buffer(23)]], // see soaked_at
      device float4 *ahead [[buffer(22)]], // color sum and count of samples that hit something in front of that box
      uint2 id [[thread_position_in_grid]]) {
    float3 speck = 0;
    float heaped = 0;
    uint pixel = id.y * u.width + id.x;
    intersector<triangle_data, instancing> closest;
    closest.assume_geometry_type(geometry_type::triangle);
    closest.force_opacity(forced_opacity::opaque);
    intersector<triangle_data, instancing> any = closest;
    any.accept_any_intersection(true);
    float3 total = 0, normals = 0;
    float squares = 0;
    float depth = 0;
    float4 found = cover[pixel];
    float4 before = 0;
    Rng dice{hash3(pixel, 0x5bd1e995, u.frame)};
    const float2 start = dice.two();
    // How far this pixel's middle ray flies before it meets the box that holds all smoke; 0 if it never does. One
    // answer for all samples, or the rim of the box would show as a line on a wall that crosses it.
    float smoke_from = 0;
    if (haze_box[0].w > 0) {
        float2 c = (float2(id) + 0.5) / float2(u.width, u.height) * 2 - 1;
        float3 way = normalize(u.cam_x.xyz * ((c.x + u.cam_x.w) * u.lens.x) -
                               u.cam_y.xyz * ((c.y - u.cam_y.w) * u.lens.y) - u.cam_z.xyz);
        float3 a = (haze_box[0].xyz - u.cam_p.xyz) / way, b = (haze_box[1].xyz - u.cam_p.xyz) / way, n = min(a, b),
               f = max(a, b);
        float into = max3(n.x, n.y, n.z), out = min3(f.x, f.y, f.z);
        if (into > 0 && into < out) smoke_from = into;
    }
    for (uint k = 0; k < u.samples; k++) {
        Rng r{hash3(pixel, u.first_sample + k, u.frame)};
        // Tent filter, one pixel radius.
        // Samples keep apart from each other (Roberts' R2 sequence), so that thin things come out even.
        float2 e = fract(start + float(u.first_sample + k) * float2(0.7548776662, 0.5698402910)),
               j = select(1 - sqrt(2 - 2 * e), sqrt(2 * e) - 1, e < 0.5);
        float2 spot = float2(id) + 0.5 + j, full = float2(u.width, u.height);
        // The filter reaches half a pixel over the rim of the picture. There a backdrop as large as the picture has
        // ended, and the sky behind it would show as a line of dots: what falls outside is taken from as far inside.
        spot = abs(spot);
        spot = select(spot, 2 * full - spot, spot > full);
        float2 xy = spot / full * 2 - 1;
        float3 d = normalize(u.cam_x.xyz * ((xy.x + u.cam_x.w) * u.lens.x) -
                             u.cam_y.xyz * ((xy.y - u.cam_y.w) * u.lens.y) - u.cam_z.xyz);
        ray q(u.cam_p.xyz, d, 0.0, FAR);
        float3 weight = 1, sum = 0, mirror = 0;
        uint passes = 0;
        bool under = false, first = false;
        Start leaves{NOWHERE, NOWHERE, float3(0)};
        for (uint bounce = 0; bounce <= u.bounces; bounce++) {
            auto hit = meet(closest, q, scene, ~0u, leaves);
            leaves.instance = NOWHERE;
            uint turn = k;
            // Footage with soft edges: where it covers a third of a pixel, a third of the rays stop there and the
            // others go on.
            for (int k = 0; k < 8 && bounce == 0 && passes == 0 && hit.type != intersection_type::none &&
                            int(hit.instance_id) != wet.id;
                 k++) {
                constant Instance &o = instances[hit.instance_id];
                if (o.heap == 1 || materials[o.material].rm.z <= 0) break;
                float3 to = q.origin + q.direction * hit.distance - plate.p.xyz;
                float2 at = float2(dot(to, plate.x.xyz), dot(to, plate.y.xyz)) /
                                (max(-dot(to, plate.z.xyz), 1e-6f) * plate.lens.xy) -
                            plate.lens.zw;
                float cover = footage.sample(trilinear, float2(0.5 + 0.5 * at.x, 0.5 - 0.5 * at.y), level(0)).a;
                // Evenly spread over the samples of a pixel: left to chance, a bright fire behind the edge would show
                // as dots.
                if (cover > 0.999f || fract(start.y + 0.37f * k + float(u.first_sample + turn) * 0.6180339887f) < cover)
                    break;
                q.min_distance = hit.distance * 1.00001f + 1e-4f;
                hit = closest.intersect(q, scene);
            }
            // What the film shows before all pieces is seen instead of a piece that came down nearer.
            if (bounce == 0 && passes == 0 && hit.type != intersection_type::none &&
                int(hit.instance_id) != wet.id && instances[hit.instance_id].heap != 1 &&
                materials[instances[hit.instance_id].material].rm.z <= 0) {
                auto over = closest.intersect(ray(q.origin, q.direction, hit.distance, FAR), scene, BEFORE);
                if (over.type != intersection_type::none) hit = over;
            }
            // A wire or a leaf in front of all smoke must not share one mean depth with what is behind the smoke.
            if (bounce == 0 && passes == 0) first = hit.type != intersection_type::none && hit.distance < smoke_from;
            if (bounce == 0 && passes == 0 && hit.type != intersection_type::none && !first) {
                float deep = hit.distance * -dot(q.direction, u.cam_z.xyz),
                      front = found.x > 0 ? found.y / found.x : FAR;
                if (deep < 0.97 * front)
                    found = float4(1, deep, found.zw + found.xy);
                else if (deep * 0.97 <= front)
                    found.xy += float2(1, deep);
                else
                    found.zw += float2(1, deep);
            }
            if (bounce == 0 && passes == 0)
                depth += hit.type == intersection_type::none ? FAR : hit.distance * -dot(q.direction, u.cam_z.xyz);
            // Glossy surfaces see fire by looking along the reflected ray; matte ones pick
            // points in the fire below. Each part of the light is counted once.
            if (bounce > 0 && smoke->lo.w > 0) {
                float far = hit.type == intersection_type::none ? FAR : hit.distance;
                float3 fire;
                float4 seen = clouds(smoke, air, q.origin, q.direction, far, r.next(), fire);
                float3 add = mirror * fire + weight * seen.rgb;
                weight *= seen.a;
                if (bounce > 1) add *= min(1.0f, u.lens.z / max(max3(add.x, add.y, add.z), 1e-6f));
                sum += add;
            }
            if (under && wet.soak.w > 0) {
                if (hit.type != intersection_type::none && int(hit.instance_id) != wet.id) weight *= wet.soak.rgb;
            } else if (under) {
                // Light is lost along the way, and some of what falls on deep water comes back out.
                float far = hit.type == intersection_type::none ? 1e3 : hit.distance;
                float3 pass = exp(-wet.clear.rgb * far);
                if (u.lens.w == 0) sum += weight * (1 - pass) * wet.murk.rgb * (0.5 * (u.ambient.rgb + u.zenith.rgb));
                weight *= pass;
            }
            bool filmed = false, foamy = false;
            float3 bent = 0, left = 0, milk = 0.95;
            if (hit.type != intersection_type::none && int(hit.instance_id) == wet.id) {
                uint t = hit.primitive_id * 3;
                float2 at = hit.triangle_barycentric_coord;
                device const Skin &a = skin[skin_index[t]], &b = skin[skin_index[t + 1]], &c = skin[skin_index[t + 2]];
                float foam = a.foam * (1 - at.x - at.y) + b.foam * at.x + c.foam * at.y;
                float3 n =
                    facing(float3(a.n) * (1 - at.x - at.y) + float3(b.n) * at.x + float3(c.n) * at.y, q.direction);
                bool inside = dot(n, q.direction) > 0;
                if (inside) n = -n;
                // Evenly spread over the samples of a pixel: left to chance, foam would come out in dabs.
                bool thin = wet.soak.w > 0 && !inside;
                float chance = !thin                        ? 0
                               : bounce == 0 && passes == 0 ? fract(start.x + float(u.first_sample + k) * 0.6180339887f)
                                                            : r.next();
                bool covered = thin && chance < foam;
                chance = (chance - foam) / max(1 - foam, 1e-6f);
                // A thin sheet is as cloudy as it is deep: what does not get through it is thrown back like paint, in
                // sun and shade.
                if (thin && !covered) {
                    float deep = a.deep * (1 - at.x - at.y) + b.deep * at.x + c.deep * at.y;
                    float3 cloudy = 1 - exp(-wet.clear.rgb * deep);
                    float often = max3(cloudy.x, cloudy.y, cloudy.z);
                    if (chance < often) {
                        covered = true;
                        milk = wet.murk.rgb * cloudy / often;
                    } else
                        weight *= (1 - cloudy) / max(1 - often, 1e-3f);
                }
                if (covered) {
                    left = q.origin + q.direction * hit.distance + n * 1e-3;
                    bent = n;
                    foamy = true;
                    under = false;
                    if (bounce == 0 && passes++ == 0) normals += n * 0.3;
                } else {
                    if (passes++ >= 8) break;
                    if (bounce == 0 && passes == 1)
                        normals += n * 0.3; // ripples are finer than pixels: the filter goes more by brightness
                    float3 p = q.origin + q.direction * hit.distance;
                    float eta = inside ? 1.33 : 1 / 1.33, f = fresnel(-dot(n, q.direction), eta);
                    // Lamps are too small to be hit by chance: their glint is added here.
                    if (!inside && u.lens.w == 0)
                        for (uint i = 0; i < u.lamps; i++) {
                            Surface g{p, n, -q.direction, float3(0), wet.rough, 0};
                            float3 to = lamps[i].p.xyz - p;
                            float len = length(to);
                            float3 add = weight * gloss(g, to / len) * 0.5 * lamps[i].i.rgb /
                                         (len * len + lamps[i].p.w * lamps[i].p.w);
                            if (max3(add.x, add.y, add.z) > 1e-4 &&
                                any.intersect(ray(p + n * 1e-3, to / len, 0.0, len * 0.999), scene, SOLID).type ==
                                    intersection_type::none)
                                sum += min(add, u.lens.z);
                        }
                    bool back = r.next() < f;
                    if (!inside && passes == 1) {
                        // The first mirror image is drawn for every ray: left to chance, one ray in thirty would hit
                        // bright sky.
                        back = false;
                        float3 up = reflect(q.direction, n);
                        if (dot(up, n) < 1e-3) up = n;
                        auto there = closest.intersect(ray(p + n * 1e-3, up, 0.0, FAR), scene);
                        if (u.lens.w == 0)
                            sum += weight * f *
                                   (there.type == intersection_type::none
                                        ? sky(u, up)
                                        : (int(there.instance_id) == wet.id ? 0.5 * foam : 0.05) *
                                              (0.5 * (u.ambient.rgb + u.zenith.rgb)));
                        weight *= 1 - f;
                    }
                    float3 d2 = back ? reflect(q.direction, n) : refract(q.direction, n, eta);
                    if (back == false) under = !inside;
                    q = ray(p + d2 * 1e-4 + (back ? n : -n) * 1e-4, normalize(d2), 0.0, FAR);
                    // Bubbles: light wanders among them until it finds a way out or something solid. A thin sheet lets
                    // the rock through, deep white water glows from within, and the skin on top still mirrors the sky.
                    float thick = back || inside ? 0 : foam * BUBBLES;
                    if (thick < 1) {
                        bounce--;
                        continue;
                    }
                    float3 x = q.origin, way = q.direction;
                    bool turned = false, solid = false;
                    float gone = 0;
                    bent = n;
                    for (int k = 0;; k++) {
                        float step = -log(max(r.next(), 1e-6f)) / thick;
                        auto wall = closest.intersect(ray(x, way, 0.0, step), scene);
                        if (wall.type == intersection_type::none) {
                            x += way * step;
                            gone += step;
                            turned = true;
                            if (k >= 40) {
                                x = p;
                                break;
                            } // deep in: what is left comes out about where it went in
                            float z = 1 - 2 * r.next(), phi = 2 * M_PI_F * r.next();
                            way = float3(sqrt(max(0.0, 1 - z * z)) * float2(cos(phi), sin(phi)), z);
                            continue;
                        }
                        gone += wall.distance;
                        if (int(wall.instance_id) != wet.id) {
                            solid = true;
                            break;
                        }
                        uint t3 = wall.primitive_id * 3;
                        float2 a3 = wall.triangle_barycentric_coord;
                        bent = facing(float3(skin[skin_index[t3]].n) * (1 - a3.x - a3.y) +
                                          float3(skin[skin_index[t3 + 1]].n) * a3.x +
                                          float3(skin[skin_index[t3 + 2]].n) * a3.y,
                                      way);
                        if (turned) x += way * wall.distance;
                        break;
                    }
                    weight *= exp(-wet.clear.rgb * gone);
                    if (!turned || solid) {
                        under = !solid;
                        q = ray(x, way, 0.0, FAR);
                        bounce--;
                        continue;
                    }
                    foamy = true;
                    under = false;
                    left = x;
                }
            }
            if (hit.type == intersection_type::none) {
                if (u.lens.w == 0) sum += weight * sky(u, q.direction);
                break;
            }
            Surface s;
            s.v = -q.direction;
            s.sheen = 0;
            float3 out = q.origin + q.direction * hit.distance;
            float clear = 0; // how near a thing must be to cast no shadow here
            bool bends = false, white = false;
            float3 flat = 0; // which way the triangle itself faces, where the light is shaded another way
            if (foamy) {
                out = left;
                s.n = bent;
                s.base = milk;
                s.rough = 1;
                s.metal = 0;
            } else {
                constant Instance &o = instances[hit.instance_id];
                uint t = o.first_index + hit.primitive_id * 3;
                uint3 v(indices[t], indices[t + 1], indices[t + 2]);
                uint soft_from = o.heap > 1 ? o.heap - 2 : 0;
                device const packed_float3 *from = o.heap > 1 ? bent_points + soft_from : vertices + o.first_vertex;
                float3 a = from[v.x], b = from[v.y], c = from[v.z];
                float3 no = cross(b - a, c - a);
                s.n = normalize(float3(dot(o.r0.xyz, no), dot(o.r1.xyz, no), dot(o.r2.xyz, no)));
                if (dot(s.n, s.v) < 0) s.n = -s.n;
                leaves = Start{hit.primitive_id, hit.instance_id, s.n};
                if (bounce == 0 && passes == 0) normals += s.n * (1.0 + o.material * 1e-3);
                constant Mat &m = materials[o.material];
                if (o.heap != 1 && m.rm.z > 0) {
                    float3 to = q.origin + q.direction * hit.distance - plate.p.xyz;
                    float2 at = float2(dot(to, plate.x.xyz), dot(to, plate.y.xyz)) /
                                    (max(-dot(to, plate.z.xyz), 1e-6f) * plate.lens.xy) -
                                plate.lens.zw;
                    // A picture of this very frame fits pixel on pixel; jitter would only blur it.
                    if (plate.x.w > 0 && bounce == 0 && passes == 0) {
                        float2 mid = (float2(id) + 0.5) / float2(u.width, u.height) * 2 - 1;
                        at = float2(mid.x, -mid.y);
                    }
                    float3 seen = footage.sample(trilinear, float2(0.5 + 0.5 * at.x, 0.5 - 0.5 * at.y), level(0)).rgb;
                    if (m.rm.z > 1 && u.lens.w == 0) {
                        // Light that falls here with what we added, over what falls without it. What stands for things
                        // in the footage counts in both, so its shadows, which the film has already, are not cast
                        // twice.
                        s.p = q.origin + q.direction * hit.distance + s.n * 2e-3;
                        s.base = 1;
                        s.rough = 1;
                        s.metal = 0;
                        float3 with = 0, without = 0;
                        for (uint i = 0; i < u.lamps; i++) {
                            float z = 1 - 2 * r.next(), phi = 2 * M_PI_F * r.next(), w = sqrt(max(0.0, 1 - z * z));
                            float3 way = lamps[i].p.xyz - s.p, f = matte(s, normalize(way)) * lamps[i].i.rgb /
                                                                   (length_squared(way) + lamps[i].p.w * lamps[i].p.w);
                            if (max3(f.x, f.y, f.z) < 1e-5) continue;
                            float3 aim = way + float3(w * cos(phi), w * sin(phi), z) * lamps[i].p.w;
                            float len = length(aim);
                            ray l(s.p, aim / len, 0.0, len * 0.999);
                            if (!open(any, l, scene, STANDIN, leaves)) continue;
                            without += f;
                            if (open(any, l, scene, SOLID, leaves))
                                with += smoke->lo.w > 0 ? f * dimming(smoke, air, s.p, lamps[i].p.xyz, i, r.next()) : f;
                        }
                        float z = 1 - 2 * r.next(), phi = 2 * M_PI_F * r.next(), w = sqrt(max(0.0, 1 - z * z));
                        float3 round = mix(u.ambient.rgb, u.zenith.rgb, 0.5) * (0.55 + 0.45 * s.n.z);
                        ray up(s.p, normalize(s.n * 1.001 + float3(w * cos(phi), w * sin(phi), z)), 0.0, FAR);
                        without += round;
                        bool dims = u.ambient.w > 0 && smoke->lo.w > 0;
                        // A wall gets most of its light from the sky, little from the ground: look there as often as
                        // light comes from there, so that without smoke every look gives the same.
                        float3 low = 0.25 * mix(u.ambient.rgb, u.zenith.rgb, 0.75), from = 1;
                        if (dims) {
                            float most = max(luma(u.ambient.rgb), luma(u.zenith.rgb));
                            for (int k = 0; k < 12; k++) {
                                from = up.direction.z > 0 ? sky(u, up.direction) : low;
                                if (r.next() * most <= luma(from)) break;
                                z = 1 - 2 * r.next(), phi = 2 * M_PI_F * r.next(), w = sqrt(max(0.0, 1 - z * z));
                                up.direction = normalize(s.n * 1.001 + float3(w * cos(phi), w * sin(phi), z));
                            }
                        }
                        if (open(any, up, scene, SOLID, leaves) || !open(any, up, scene, STANDIN, leaves)) {
                            // Smoke hides part of the sky and sends light of its own instead; so it does for the
                            // ground, which gives back only what reaches it.
                            if (dims) {
                                if (FOLLOWED) {
                                    float far = FAR;
                                    if (up.direction.z <= 0) {
                                        auto ground = closest.intersect(up, scene, SOLID | STANDIN);
                                        if (ground.type != intersection_type::none) far = ground.distance;
                                    }
                                    float3 fire;
                                    float4 cloud = clouds(smoke, air, up.origin, up.direction, far, r.next(), fire);
                                    if (far < FAR) {
                                        float3 at = up.origin + up.direction * far;
                                        cloud.a *= exp(-optical(smoke, air, at, at + float3(0, 0, 1e3), r.next(), 12));
                                    }
                                    with += round * (cloud.a + cloud.rgb / max(from, 1e-6f));
                                } else
                                    with += round * wander(u, smoke, air, lamps, scene, closest, any, up.origin,
                                                           up.direction, low, r) / max(from, 1e-6f);
                            } else
                                with += round;
                        }
                        seen *= with / max(without, 1e-6f);
                    }
                    float soak = soaked_at(wet, soaked, out);
                    if (soak > 0) {
                        // Water fills the pores: light gets in more easily and comes out less, and a skin of water
                        // mirrors the sky.
                        seen *= mix(float3(1), wet.keeps.xyz, soak);
                        if (bounce == 0 && u.lens.w == 0) {
                            float3 n = s.n, h = normalize(n + 0.2 * (float3(r.next(), r.next(), r.next()) * 2 - 1)),
                                   up = reflect(-s.v, dot(h, s.v) > 0 ? h : n);
                            if (dot(up, n) > 0 && open(any, ray(out + n * 1e-3, up, 0.0, FAR), scene, SOLID, leaves))
                                sum += weight * soak * fresnel(max(dot(n, s.v), 0.0f), 1 / 1.33f) * sky(u, up);
                        }
                    }
                    if (u.lens.w == 0) sum += weight * seen;
                    if (bounce > 0 || u.sparks == 0 ||
                        max3(m.base.x + m.shine.x, m.base.y + m.shine.y, m.base.z + m.shine.z) <= 0)
                        break;
                    // Only what we add to the scene lights it: its own light is in the footage already.
                    filmed = true;
                    s.base = min(seen * m.base.rgb + m.shine.rgb * max3(seen.x, seen.y, seen.z), 0.9f);
                    s.rough = m.rm.x;
                    s.metal = 0;
                }
                float2 at = hit.triangle_barycentric_coord;
                flat = s.n;
                if (!filmed)
                    s.base = m.base.rgb * (float3(paint[o.first_vertex + indices[t]]) * (1 - at.x - at.y) +
                                           float3(paint[o.first_vertex + indices[t + 1]]) * at.x +
                                           float3(paint[o.first_vertex + indices[t + 2]]) * at.y);
                if (!filmed) {
                    s.rough = m.rm.x;
                    s.metal = m.rm.y;
                }
                if (!filmed && o.heap != 1) {
                    float soak = soaked_at(wet, soaked, out);
                    if (soak > 0) {
                        s.base *= mix(float3(1), wet.keeps.xyz, soak);
                        s.rough = mix(s.rough, min(s.rough, 0.25f), soak);
                    }
                }
                if (o.heap > 1) {
                    device const packed_float3 *f = bent_normals + soft_from;
                    float3 n = float3(f[v.x]) * (1 - at.x - at.y) + float3(f[v.y]) * at.x + float3(f[v.z]) * at.y;
                    if (dot(n, flat) < 0) n = -n;
                    // Never facing away from the viewer, which the flat triangle does not.
                    float away = dot(n, s.v);
                    if (away < 0.02f) n += (0.02f - away) * s.v;
                    if (dot(n, n) > 1e-12f) s.n = normalize(n);
                }
                // Light through thin things: now and then, look at what falls on the back.
                if (o.heap != 1 && !filmed && m.rm.w > 0 && r.next() < m.rm.w) {
                    s.n = -s.n;
                    flat = -flat;
                    leaves.face = flat;
                    s.base = mix(s.base, float3(1), m.base.w);
                }
                if (o.heap != 1 && !filmed && max3(m.shine.x, m.shine.y, m.shine.z) > 0) s.sheen = m.shine;
                bends = o.heap != 1;
                if (o.heap == 1 && m.shine.w > 0) {
                    // Snow: light goes in, turns from grain to grain, and comes out somewhere near. Edges glow and
                    // shadows soften by themselves.
                    uint i0 = o.first_vertex + indices[t], i1 = o.first_vertex + indices[t + 1],
                         i2 = o.first_vertex + indices[t + 2];
                    float reach = m.shine.w / max(grain_skin[i0].packed * (1 - at.x - at.y) +
                                                      grain_skin[i1].packed * at.x + grain_skin[i2].packed * at.y,
                                                  0.2f);
                    float3 soft = float3(grain_skin[i0].n) * (1 - at.x - at.y) + float3(grain_skin[i1].n) * at.x +
                                  float3(grain_skin[i2].n) * at.y;
                    float whole = length(soft), broken = clamp(whole - 1, 0.0f, 1.0f);
                    soft = whole > 1e-6 ? soft / whole : s.n;
                    if (dot(soft, s.n) < 0) soft = -soft;
                    if (dot(soft, s.v) > 0.02) s.n = soft;
                    if (bounce == 0 && grain_skin[i0].drift[0] < 1e8f) {
                        // Grains too fine for the mesh: hardly to be seen where the snow lies as it fell, plain where
                        // it broke.
                        float4 look = fine(out - float3(grain_skin[i0].drift), m.rm.z, m.rm.w,
                                           hit.distance * u.lens.y * 2 / u.height);
                        float3 sun = u.lamps > 0 ? normalize(lamps[0].p.xyz - out) : float3(0, 0, 1);
                        float much = mix(0.02f, 0.1f, broken), lit = max(dot(s.n, sun), 0.0f),
                              tilted = max(dot(normalize(s.n + look.xyz * much), sun), 0.0f);
                        speck += float3(clamp((1 + 0.25 * much * look.w) * (0.8 + tilted) / (0.8 + lit), 0.5, 1.5));
                        heaped += 1;
                    }
                    // The color is that of deep snow. How much is lost at each turn follows from it (Kulla and Conty
                    // 2017, for light scattered evenly): a thin crumb, which light soon leaves, takes next to nothing.
                    float3 deep = clamp(s.base, 0.0f, 0.999f),
                           lost = 4.09712 + 4.20863 * deep - sqrt(9.59217 + 41.6808 * deep + 17.7126 * deep * deep);
                    float3 kept = max(1 - lost * lost, 1e-4f);
                    float far = 0;
                    bool left_it = false;
                    s.base = 1;
                    s.rough = 1;
                    s.metal = 0;
                    float3 x = out - flat * 1e-5, a1, b1;
                    basis(s.n, a1, b1);
                    float u1 = r.next(), phi = 2 * M_PI_F * r.next();
                    float3 way = -(sqrt(u1) * (cos(phi) * a1 + sin(phi) * b1) + sqrt(1 - u1) * s.n);
                    if (dot(way, flat) > 0) way = reflect(way, flat);
                    int inside = 1; // crumbs overlap: outside only once every one of them is left
                    for (int k = 0; k < 48; k++) {
                        float step = -log(max(r.next(), 1e-6f)) * reach;
                        auto wall = closest.intersect(ray(x, way, 1e-6, step), scene);
                        far += wall.type == intersection_type::none ? step : wall.distance;
                        if (wall.type != intersection_type::none && wall.instance_id == hit.instance_id) {
                            uint t2 = o.first_index + wall.primitive_id * 3;
                            float2 a2 = wall.triangle_barycentric_coord;
                            uint j0 = o.first_vertex + indices[t2], j1 = o.first_vertex + indices[t2 + 1],
                                 j2 = o.first_vertex + indices[t2 + 2];
                            float3 v0 = vertices[j0], no2 = cross(float3(vertices[j1]) - v0, float3(vertices[j2]) - v0);
                            if (dot(no2, way) < 0) {
                                inside++;
                                x += way * (wall.distance + 1e-5);
                                continue;
                            }
                            if (--inside > 0) {
                                x += way * (wall.distance + 1e-5);
                                continue;
                            }
                            flat = normalize(no2);
                            float3 n2 = float3(grain_skin[j0].n) * (1 - a2.x - a2.y) + float3(grain_skin[j1].n) * a2.x +
                                        float3(grain_skin[j2].n) * a2.y;
                            if (dot(n2, flat) < 0) n2 = -n2;
                            out = x + way * wall.distance;
                            s.n = length_squared(n2) > 1e-8 ? normalize(n2) : flat;
                            left_it = true;
                            leaves.instance = NOWHERE;
                            break;
                        }
                        // Something dark inside takes most of it.
                        if (wall.type != intersection_type::none) {
                            x += way * (wall.distance - 1e-5);
                            weight *= materials[instances[wall.instance_id].material].base.rgb;
                        } else
                            x += way * step;
                        float z = 1 - 2 * r.next(), p2 = 2 * M_PI_F * r.next();
                        way = float3(sqrt(max(0.0, 1 - z * z)) * float2(cos(p2), sin(p2)), z);
                    }
                    // Still inside after so many turns: it comes out about where it went in, which `out` still says.
                    // What is lost until then is fitted to walks of any length.
                    weight *= pow(kept, far / reach) * (left_it ? float3(1) : pow(deep, 4.8));
                    bends = white = true;
                } else if (o.heap == 1) {
                    s.p = q.origin + q.direction * hit.distance;
                    uint i0 = o.first_vertex + indices[t], i1 = o.first_vertex + indices[t + 1],
                         i2 = o.first_vertex + indices[t + 2];
                    float3 soft = normalize(float3(grain_skin[i0].n) * (1 - at.x - at.y) +
                                            float3(grain_skin[i1].n) * at.x + float3(grain_skin[i2].n) * at.y);
                    float3 bent = normalize(s.n + (dot(soft, s.n) < 0 ? -soft : soft));
                    if (dot(bent, s.v) > 0.02) s.n = bent;
                    // Fine shapes show on what lies still; the shutter smears them on chips in flight, which come
                    // without a place. Light goes from grain to grain through a stream, so its chips do not black out
                    // their neighbors: they are lit as one body.
                    if (grain_skin[i0].drift[0] > 1e8f)
                        clear = 5 * m.rm.w;
                    else if (bounce == 0) {
                        float wide = hit.distance * u.lens.y * 2 / u.height;
                        float4 look = fine(s.p - float3(grain_skin[i0].drift), m.rm.z, m.rm.w, wide);
                        float3 sun = u.lamps > 0 ? normalize(lamps[0].p.xyz - s.p) : float3(0, 0, 1);
                        float lit = max(dot(s.n, sun), 0.0f),
                              tilted = max(dot(normalize(s.n + look.xyz * 0.3), sun), 0.0f);
                        speck += float3(clamp((1 + 0.13 * look.w) * (0.35 + tilted) / (0.35 + lit), 0.25, 2.2));
                        heaped += 1;
                    }
                }
            }
            s.p = out + (bends ? flat : s.n) * 2e-4;
            // Widen reflections after the first bounce to suppress fireflies.
            if (bounce > 0) s.rough = max(s.rough, 0.4f);

            float3 direct = 0;
            // Every lamp at the visible surface; one random lamp for bounce light.
            bool all = bounce == 0 || u.lamps < 2;
            uint chosen = all ? 0 : min(uint(r.next() * u.lamps), u.lamps - 1);
            for (uint k2 = 0; k2 < (u.lens.w > 0 || filmed ? 0 : all ? u.lamps : 1); k2++) {
                uint i = all ? k2 : chosen;
                float z = 1 - 2 * r.next(), phi = 2 * M_PI_F * r.next(), w = sqrt(max(0.0, 1 - z * z));
                float3 to = lamps[i].p.xyz - s.p;
                float d2 = length_squared(to) + lamps[i].p.w * lamps[i].p.w;
                Surface lit = s;
                // Between loose grains light also gets around to the side that faces away.
                if (clear > 0) lit.n = normalize(s.n + 0.88 * normalize(to));
                float3 f = bsdf(lit, normalize(to)) * lamps[i].i.rgb * (all ? 1.0 : float(u.lamps)) / d2;
                if (max3(f.x, f.y, f.z) < 1e-5) continue;
                float3 aim = to + float3(w * cos(phi), w * sin(phi), z) * lamps[i].p.w;
                float len = length(aim);
                if (open(any, ray(s.p, aim / len, min(clear, len * 0.5), len * 0.999), scene, SOLID, leaves))
                    direct += smoke->lo.w > 0 ? f * dimming(smoke, air, s.p, lamps[i].p.xyz, i, r.next()) : f;
            }
            if (u.sparks > 0) {
                // Resample eight power-weighted candidates by their unshadowed light here.
                float whole = sparks[u.sparks - 1].a.w, sumw = 0, keep = 0;
                float3 best = 0, aim = 0;
                uint tries = bounce == 0 ? 8 : 2;
                for (uint i = 0; i < tries; i++) {
                    float x = r.next() * whole;
                    uint lo = 0, hi = u.sparks - 1;
                    while (lo < hi) {
                        uint mid = (lo + hi) / 2;
                        if (sparks[mid].a.w < x)
                            lo = mid + 1;
                        else
                            hi = mid;
                    }
                    device const Spark &c = sparks[lo];
                    float power = c.a.w - (lo > 0 ? sparks[lo - 1].a.w : 0.0);
                    float3 to = mix(c.a.xyz, c.b.xyz, r.next()) - s.p;
                    float d2 = length_squared(to) + c.b.w + 1e-4;
                    float3 f = (c.b.w > 0 ? matte(s, normalize(to)) : bsdf(s, normalize(to))) * c.i.rgb / d2;
                    float target = f.x + f.y + f.z, w = target * whole / max(power, 1e-20f);
                    sumw += w;
                    if (w > 0 && r.next() * sumw < w) {
                        best = f;
                        aim = to;
                        keep = target;
                    }
                }
                float len = length(aim);
                if (keep > 0 && len > 1e-3 &&
                    open(any, ray(s.p, aim / len, min(clear, len * 0.5), len * 0.995), scene, SOLID, leaves))
                    direct += best * (sumw / (tries * keep)) *
                              (smoke->lo.w > 0 ? exp(-optical(smoke, air, s.p, s.p + aim, r.next(), 12)) : 1.0f);
            }
            float3 add = weight * direct;
            // Snow keeps nearly all light: what is still under way after the last bounce arrives from all around.
            if (white && bounce == u.bounces) add += weight * 0.4 * (u.ambient.rgb + u.zenith.rgb);
            if (bounce > 0) add *= min(1.0f, u.lens.z / max(max3(add.x, add.y, add.z), 1e-6f));
            sum += add;
            if (filmed) break;

            float pdf;
            float3 l = sample_dir(s, r, pdf);
            if (pdf <= 0) break;
            mirror = weight * gloss(s, l) / pdf;
            weight *= bsdf(s, l) / pdf;
            float live = min(max3(weight.x, weight.y, weight.z), 0.95f);
            if (bounce > 0) {
                if (r.next() >= live) break;
                weight /= live;
                mirror /= live;
            }
            q = ray(s.p, l, clear, FAR);
        }
        if (broken(sum)) sum = 0; // one bad ray must not blacken the picture through the lens glow
        total += sum;
        if (first) before += float4(sum, 1);
        float lum = dot(sum, float3(0.2126, 0.7152, 0.0722));
        squares += lum * lum;
    }
    if (heaped > 0) speckle[pixel] += float4(speck + (u.samples - heaped), u.samples);
    accum[pixel] += float4(total - before.rgb, depth);
    cover[pixel] = found;
    ahead[pixel] += before;
    guide[pixel] += float4(normals, squares);
}

// Pixels only partly covered by a heap get that part of its look.
kernel void speckle(device const float4 *speck [[buffer(0)]], device float4 *picture [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    float4 s = speck[i];
    if (s.w > 0) picture[i].rgb *= s.rgb / s.w;
}

struct Filter {
    uint width, height, step, samples;
};

// Sums to means, variance of the mean, and removal of lone bright pixels.
kernel void resolve(constant Filter &f [[buffer(0)]], device const float4 *accum [[buffer(1)]],
                    device const float4 *guide [[buffer(2)]], device float4 *out [[buffer(3)]],
                    device float4 *normal_depth [[buffer(4)]], device const float4 *ahead [[buffer(5)]],
                    uint2 id [[thread_position_in_grid]]) {
    uint i = id.y * f.width + id.x;
    float n = f.samples;
    // What stands in front of all smoke is kept apart, so each pixel is the mean of the rest. Where nothing else is
    // seen there is nothing to keep apart, and it is smoothed like any other surface.
    auto mean = [&](uint j) { return ahead[j].w >= n ? ahead[j].rgb / n : accum[j].rgb / max(n - ahead[j].w, 1.0f); };
    float3 c = mean(i);
    float around = 0, lums = 0, squares = 0, count = 0;
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++) {
            int2 p = clamp(int2(id) + int2(x, y), int2(0), int2(f.width, f.height) - 1);
            uint j = p.y * f.width + p.x;
            float l = luma(mean(j));
            if (j != i) around = max(around, l);
            lums += l;
            squares += guide[j].w / n;
            count += 1;
        }
    float l = luma(c);
    if (l > around) c *= around / max(l, 1e-8f);
    lums /= count;
    out[i] = float4(c, max(0.0, squares / count - lums * lums) / n);
    float3 nn = guide[i].xyz;
    normal_depth[i] = float4(length(nn) > 0 ? nn / n : float3(0), accum[i].w / n);
}

// Edge-stopping a-trous wavelet. Variance travels in alpha and narrows each pass.
kernel void smooth_pass(constant Filter &f [[buffer(0)]], device const float4 *in [[buffer(1)]],
                        device float4 *out [[buffer(2)]], device const float4 *nd [[buffer(3)]],
                        uint2 id [[thread_position_in_grid]]) {
    const float k[3] = {0.375, 0.25, 0.0625};
    uint i = id.y * f.width + id.x;
    float4 c = in[i], g = nd[i];
    float lc = luma(c.rgb), sigma = 3.0 * sqrt(max(c.w, 0.0f)) + 1e-5;
    // Depth slope, so tilted floors still blur along themselves.
    uint2 r = min(id + 1, uint2(f.width, f.height) - 1);
    uint2 b = uint2(id.x > 0 ? id.x - 1 : 0, id.y > 0 ? id.y - 1 : 0);
    float2 slope = float2(min(abs(nd[id.y * f.width + r.x].w - g.w), abs(nd[id.y * f.width + b.x].w - g.w)),
                          min(abs(nd[r.y * f.width + id.x].w - g.w), abs(nd[b.y * f.width + id.x].w - g.w)));
    float3 sum = 0;
    float var = 0, total = 0;
    for (int y = -2; y <= 2; y++)
        for (int x = -2; x <= 2; x++) {
            int2 p = int2(id) + int2(x, y) * int(f.step);
            if (any(p < 0) || p.x >= int(f.width) || p.y >= int(f.height)) continue;
            uint j = p.y * f.width + p.x;
            float4 s = in[j], h = nd[j];
            float3 dn = g.xyz - h.xyz;
            float reach = dot(slope, float2(abs(x), abs(y))) * f.step + 0.004 * g.w;
            float w = k[abs(x)] * k[abs(y)] *
                      exp(-dot(dn, dn) * 60.0 - abs(g.w - h.w) / reach - abs(luma(s.rgb) - lc) / sigma);
            sum += s.rgb * w;
            var += s.w * w * w;
            total += w;
        }
    out[i] = float4(sum / total, var / (total * total));
}
