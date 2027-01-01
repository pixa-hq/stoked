// Smoke and fire. Two passes: light a coarse grid, then march every pixel once
// through the volume. Both are free of random noise apart from a fixed dither.

struct View {
    uint width, height, samples, smoothed;
    float4 cam_x, cam_y, cam_z, cam_p, lens;
};

static float phase(float c, float g) {
    float k = 1 + g * g - 2 * g * c;
    return (1 - g * g) / (4 * M_PI_F * k * sqrt(k));
}

// Light reaching a point behind smoke of optical depth `t`, counting light that bounced on the way. What we see of a
// cloud is always near its surface, so the depth toward the light is all that is needed. The numbers were fitted to
// real scattering, followed bounce by bounce, in a lumpy cloud of ten colors under a sky and with a sun in front,
// beside and behind: `table_of_cloud_light` in cloud_tests.rs prints both. io/blender/write_vdb.py and SKY_ON_SMOKE in
// final.py were measured against all this.
//
// Skylight. Each further bounce is weaker by the smoke's color and gets through more easily (Wrenninge's octaves).
// Smoke darker than 0.7 comes out darker than real, evenly so; shots are tuned to that. In white clouds the bounces
// never end, and the sum would leave no hollow grey, so they take the fitted curve: light that gets everywhere, but not
// for free. How white is told by the darkest of the three colors, or tan would turn green.
static float whiteness(float3 color) { return smoothstep(0.7, 0.9, min3(color.r, color.g, color.b)); }
constant int BOUNCES = 8;
constant float WEAKER = 0.9, DEEPER = 0.35;
static float3 through(float3 color, float t) {
    float3 sum = 0, k = 1 - color * (0.29 + 0.16 * color);
    float white = 1.6 * exp(-0.115 * t);
    for (int i = 0; i < BOUNCES; i++) {
        sum += k * exp(-t);
        k *= WEAKER * color;
        t *= DEEPER;
    }
    return mix(sum, white, whiteness(color));
}
// A lamp or the sun. A thick cloud sends most of it back within the first few bounces, whatever its color, so the side
// turned away is dark even in the whitest cloud. About one percent gets around, by way of the ground and the cloud's
// flanks, however thick it is. Light that bounced once keeps to its direction: all there is of black smoke, a seventh
// of white. The rest has forgotten it, and gets as much deeper as each bounce sends it on.
static float3 through(float3 color, float t, float c, float g) {
    float3 once = 1 / (1 + 6 * color);
    float around = 0.045 + 0.05 * exp(-0.1 * t);
    // White clouds are as bright as real ones. Darker smoke comes out darker than real, as every shot with it was
    // tuned.
    float3 level = M_PI_F * mix(0.62 * pow(color, 1.25), 1, whiteness(color));
    return level *
           (2.35 * (once * exp(-t) * phase(c, g) + (1 - once) * exp(-t * (1 - g)) * (1 - 0.5 * g) / (4 * M_PI_F)) +
            around / (4 * M_PI_F));
}

// Share of the light around that comes from above; the rest comes back from the ground.
constant float SKY = 0.78;
// What a surface in the shade gives back of the sky's light: paint and concrete reflect a third or so, of light that is
// itself less than half.
constant float INDOORS = 0.12;

// Optical depth toward the sky. Samples crowd near the start: there they tell a crease from a crest.
static float overhead(constant Smoke &s, texture3d<float> gas, float3 p, float3 d, float reach) {
    float sum = 0, from = 0;
    for (int k = 1; k <= 12; k++) {
        float x = k / 12.0, to = reach * x * x * x + 1.2 * s.inv.w * k, step = to - from;
        float3 uvw = (p + d * (0.5 * (from + to)) - s.lo.xyz) * s.inv.xyz;
        if (any(uvw < 0) || any(uvw > 1)) break;
        sum += step * gas.sample(trilinear, uvw, level(clamp(log2(step / s.inv.w), 0.0f, 4.0f))).x;
        from = to;
    }
    return sum;
}

// Optical depth toward a lamp, with half of the samples in the first eighth of the way: near the start they tell a
// crest from the crease beside it, however large the cloud is.
static float toward(constant Smoke &s, texture3d<float> gas, float3 a, float3 b) {
    float2 range;
    float3 d = b - a;
    if (!crosses(s, a, d, 1, range)) return 0;
    float far = (range.y - range.x) * length(d), sum = 0, from = 0;
    for (int k = 1; k <= 32; k++) {
        float x = k / 32.0, to = min(far, far * x * x * x + 0.8 * s.inv.w * k), step = to - from;
        if (step <= 0) break;
        float3 uvw = (a + d * mix(range.x, range.y, 0.5 * (from + to) / far) - s.lo.xyz) * s.inv.xyz;
        sum += step * gas.sample(trilinear, uvw, level(clamp(log2(step / s.inv.w), 0.0f, 4.0f))).x;
        from = to;
    }
    return sum;
}

// Optical depth from every coarse cell to the first four lamps.
kernel void shade_smoke(constant Uniforms &u [[buffer(0)]], constant Smoke &s [[buffer(1)]],
                        constant Lamp *lamps [[buffer(3)]], texture3d<float> gas [[texture(0)]],
                        texture3d<float, access::write> out [[texture(1)]], uint3 id [[thread_position_in_grid]]) {
    float3 p = s.lo.xyz + (float3(id) + 0.5) / float3(out.get_width(), out.get_height(), out.get_depth()) / s.inv.xyz;
    float4 depth = 0;
    for (uint i = 0; i < min(u.lamps, 4u); i++) depth[i] = toward(s, gas, p, lamps[i].p.xyz);
    out.write(depth, id);
}

// Light arriving at each coarse cell and scattered toward the camera. Alpha marks lit cells.
kernel void light_smoke(constant Uniforms &u [[buffer(0)]], constant Smoke &s [[buffer(1)]],
                        instance_acceleration_structure scene [[buffer(2)]], constant Lamp *lamps [[buffer(3)]],
                        device const Spark *sparks [[buffer(4)]], constant float4 &eye [[buffer(5)]],
                        texture3d<float> gas [[texture(0)]], texture3d<float, access::write> out [[texture(1)]],
                        texture3d<float> shade [[texture(2)]], texture3d<float> tint [[texture(3)]],
                        constant Smoke *bodies [[buffer(6)]], constant uint &own [[buffer(7)]], Air air [[texture(5)]],
                        uint3 id [[thread_position_in_grid]]) {
    float3 size = float3(out.get_width(), out.get_height(), out.get_depth());
    float3 uvw = (float3(id) + 0.5) / size;
    if (gas.sample(trilinear, uvw).x * s.inv.w < 5e-5) {
        out.write(float4(0), id);
        return;
    }
    // Light it where its smoke is: beside a wall, the middle of the cell may be inside the wall.
    float3 mid = 0, cells = float3(gas.get_width(), gas.get_height(), gas.get_depth());
    float whole_cell = 0;
    for (int k = 0; k < 8; k++) {
        float3 c = float3(id * 2 + uint3(k & 1, k >> 1 & 1, k >> 2));
        if (!all(c < cells)) continue;
        float w = gas.read(uint3(c)).x;
        mid += w * (c + 0.5) / cells;
        whole_cell += w;
    }
    if (whole_cell > 0) uvw = mid / whole_cell;
    float3 p = s.lo.xyz + uvw / s.inv.xyz, view = normalize(eye.xyz - p);
    intersector<triangle_data, instancing> any;
    any.assume_geometry_type(geometry_type::triangle);
    any.force_opacity(forced_opacity::opaque);
    any.accept_any_intersection(true);
    float g = s.look.x;
    float3 color = tint.sample(trilinear, uvw).rgb;
    // A roof, a floor or a wall in the way of the sky: what comes from there is what that surface gives back, far less
    // than the sky. Smoke inside a building is dark. Footage does not count: near the ground, half of the sky would be
    // gone.
    auto open_to = [&](float3 to) {
        return any.intersect(ray(p, to, 0.0, FAR), scene, SOLID).type == intersection_type::none ? 1.0f : INDOORS;
    };
    // The same for what lies below: it gives back light if the sky reaches it.
    intersector<triangle_data, instancing> first;
    first.assume_geometry_type(geometry_type::triangle);
    first.force_opacity(forced_opacity::opaque);
    auto lit_there = [&](float3 to, float3 ground) {
        auto hit = first.intersect(ray(p, to, 0.0, distance(p, ground)), scene, SOLID);
        float3 at = hit.type == intersection_type::none ? ground : p + to * (hit.distance * 0.999f - 0.01f);
        return any.intersect(ray(at, float3(0, 0, 1), 0.01, FAR), scene, SOLID).type == intersection_type::none
                   ? 1.0f
                   : INDOORS;
    };
    // The ground gives back a quarter of the light that reaches it, less under thick smoke. It fills the undersides and
    // the creases that face down.
    float3 sum = 0;
    for (int k = 0; k < 5; k++) {
        float a = k * (2 * M_PI_F / 5);
        float3 to = float3(0.866 * cos(a), 0.866 * sin(a), -0.5), ground = p + to * (2 * (p.z - s.lo.z) - s.inv.w);
        float3 lit =
            0.25 * through(color, overhead(s, gas, ground, float3(0, 0, 1), 0.6 / s.inv.z)) / through(color, 0);
        sum += lit_there(to, ground) * lit * 0.2 * mix(u.ambient.rgb, u.zenith.rgb, 0.75) *
               through(color, overhead(s, gas, p, to, 0.6 / s.inv.z));
    }
    // Skylight: overhead, a ring halfway down and a ring near the horizon, dimmer the lower, as on an overcast day.
    float reach = 0.6 / s.inv.z;
    sum += open_to(float3(0, 0, 1)) * SKY * 0.16 * u.zenith.rgb *
           through(color, overhead(s, gas, p, float3(0, 0, 1), reach));
    for (int k = 0; k < 11; k++) {
        bool low = k >= 5;
        float a = low ? (k - 4.5) * (M_PI_F / 3) : k * (2 * M_PI_F / 5), up = low ? 0.24 : 0.74;
        float3 to = float3(sqrt(1 - up * up) * float2(cos(a), sin(a)), up);
        sum += open_to(to) * SKY * (low ? 0.32 / 6 : 0.52 / 5) * mix(u.ambient.rgb, u.zenith.rgb, low ? 0.2 : 0.7) *
               through(color, overhead(s, gas, p, to, reach));
    }
    for (uint i = 0; i < u.lamps; i++) {
        float3 to = lamps[i].p.xyz - p;
        float d2 = length_squared(to), d = sqrt(d2);
        if (any.intersect(ray(p, to / d, 0.0, d * 0.999), scene, SOLID).type != intersection_type::none) continue;
        // Other bodies of smoke stand in the way too.
        float others = through_others(bodies, air, own, p, lamps[i].p.xyz, i);
        if (others < 1e-4) continue;
        sum += others * lamps[i].i.rgb / (d2 + lamps[i].p.w * lamps[i].p.w) *
               through(color, i < 4 ? shade.sample(trilinear, uvw)[i] : optical(s, gas, p, lamps[i].p.xyz, 0.5, 16),
                       -dot(to, view) / d, g);
    }
    if (u.sparks > 0) {
        const uint n = 32, tries = 4;
        float whole = sparks[u.sparks - 1].a.w;
        uint seed = hash3(id.x, id.y, id.z);
        float shift = float(seed >> 8) * 0x1p-24f;
        float3 fire = 0;
        for (uint k = 0; k < n; k++) {
            // Of a few picked by strength keep one by what it gives here: a great fire far off must not drown a small
            // one close by.
            float sumw = 0, keep = 0;
            float3 best = 0, at = 0;
            for (uint j = 0; j < tries; j++) {
                float x = (k + (j + shift) / tries) / n * whole;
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
                // This one light stands in for its share of the fire, so it is as wide as that share.
                float r2 = c.b.w * pow(max(whole / (n * max(power, 1e-20f)), 1.0f), 2.0f / 3);
                float3 from = 0.5 * (c.a.xyz + c.b.xyz), f = c.i.rgb / (length_squared(from - p) + r2);
                float target = f.x + f.y + f.z, w = target * whole / max(power, 1e-20f);
                sumw += w;
                if (w > 0 && float(hash3(seed, k, j) >> 8) * 0x1p-24f * sumw < w) {
                    best = f;
                    at = from;
                    keep = target;
                }
            }
            if (keep <= 0) continue;
            float3 to = at - p;
            float d = length(to) + 1e-6;
            // Walls stop the light of a fire as they stop a lamp's.
            if (any.intersect(ray(p, to / d, 0.0, d * 0.995), scene, SOLID).type != intersection_type::none) continue;
            fire +=
                best * (sumw / (tries * keep)) * through(color, optical(s, gas, p, at, 0.5, 8), -dot(to, view) / d, g);
        }
        sum += fire / n;
    }
    out.write(float4(sum, 1), id);
}

// Average over lit neighbours; also spreads light one cell past the smoke's edge.
kernel void spread_light(texture3d<float, access::read> in [[texture(0)]],
                         texture3d<float, access::write> out [[texture(1)]], uint3 id [[thread_position_in_grid]]) {
    int3 top = int3(in.get_width(), in.get_height(), in.get_depth()) - 1;
    float4 sum = 0;
    for (int z = -1; z <= 1; z++)
        for (int y = -1; y <= 1; y++)
            for (int x = -1; x <= 1; x++)
                sum += in.read(uint3(clamp(int3(id) + int3(x, y, z), int3(0), top))) *
                       float(8 >> (abs(x) + abs(y) + abs(z)));
    out.write(sum.a > 0 ? sum / sum.a : float4(0), id);
}

// Smoke in front of the picture. A pixel on the edge of something thin is part object, part
// sky, with smoke between the two, so each part gets the smoke in front of it alone.
kernel void gather(constant View &v [[buffer(0)]], constant Smoke &s [[buffer(1)]],
                   device const float4 *in [[buffer(2)]], device const float4 *cover [[buffer(3)]],
                   device float4 *out [[buffer(4)]], constant Uniforms &u [[buffer(5)]],
                   texture3d<float> gas [[texture(0)]], texture3d<float> light [[texture(1)]],
                   texture3d<float> tint [[texture(3)]], device const float4 *ahead [[buffer(6)]],
                   constant Curds &curds [[buffer(7)]], texture3d<float> curd_speeds [[texture(4)]],
                   texture3d<float> curd_a [[texture(5)]], texture3d<float> curd_b [[texture(6)]],
                   texture3d<float> curd_noise [[texture(7)]], uint2 id [[thread_position_in_grid]]) {
    uint i = id.y * v.width + id.x;
    // What stands in front of all smoke is laid over the picture at the very end.
    float4 over = ahead[i] / v.samples;
    float open = 1 - over.a;
    if (v.smoothed && open <= 0) {
        out[i] = float4(in[i].rgb, 1);
        return;
    } // `resolve` put it in the picture already
    float3 set = in[i].rgb * (v.smoothed ? open : 1.0 / v.samples);
    float2 xy = (float2(id) + 0.5) / float2(v.width, v.height) * 2 - 1;
    float3 d =
        v.cam_x.xyz * ((xy.x + v.cam_x.w) * v.lens.x) - v.cam_y.xyz * ((xy.y - v.cam_y.w) * v.lens.y) - v.cam_z.xyz;
    float stretch = length(d); // `d` is one unit deep along the view axis
    // Two depths where one thing ends in front of another: fire between them shows beside the edge, not half through
    // it.
    float4 hits = cover[i];
    float solid = (hits.x + hits.z) / v.samples, back = hits.z / v.samples;
    float first = hits.x > 0 ? hits.y / hits.x : FAR, near = hits.z > 0 ? hits.w / hits.z : first;
    float3 behind = solid < open ? min(sky(u, d / stretch) * (open - solid), set) : float3(0), front = set - behind;
    float2 range;
    float3 glow = 0, glow_near = 0, glow_first = 0;
    float clear = 1, clear_near = 1, clear_first = 1;
    if (open > 0 && crosses(s, v.cam_p.xyz, d, solid < open ? FAR : near, range)) {
        float step = s.inv.w * 0.6, dt = step / stretch;
        // Interleaved gradient noise hides the steps without shimmering between frames.
        float t = range.x + dt * fract(52.9829189 * fract(dot(float2(id), float2(0.06711056, 0.00583715))));
        bool passed = false, begun = false;
        bool has_mip3 = gas.get_num_mip_levels() > 3;
        for (; t < range.y && clear > 0.004; t += dt) {
            if (!begun && t >= first) {
                begun = true;
                glow_first = glow;
                clear_first = clear;
            }
            if (!passed && t >= near) {
                passed = true;
                glow_near = glow;
                clear_near = clear;
            }
            float3 uvw = (v.cam_p.xyz + d * t - s.lo.xyz) * s.inv.xyz;
            // Empty-space skipping: mip-3 covers 8x8x8 cells (radius >= 4 > 3.6 = 6*dt), mip-2 covers 4x4x4 (3*dt).
            if (has_mip3) {
                float4 far_by = gas.sample(trilinear, uvw, level(3));
                if (max(max3(far_by.x, far_by.y, far_by.z), far_by.w) < 1e-6) {
                    t += 5.0f * dt;
                    continue;
                }
            }
            float4 near_by = gas.sample(trilinear, uvw, level(2));
            if (max(max3(near_by.x, near_by.y, near_by.z), near_by.w) < 1e-6) {
                t += 2.0f * dt;
                continue;
            }
            // Lumps smaller than the cells move the smoke, not the light: what bulges out of the cloud comes into
            // brighter light, what lies in a crease into darker.
            float3 from = curds.churn > 0 ? uvw - curdled(curds, curd_speeds, curd_a, curd_b, curd_noise,
                                                          v.cam_p.xyz + d * t, 5 * v.lens.y / v.height * t) *
                                                      s.inv.xyz
                                          : uvw;
            float4 g = smoothly(gas, from), l = smoothly(light, uvw);
            // Smoke with no light worked out for it is too thin to see; drawn unlit it would be soot.
            float sigma = l.a > 1e-3 ? g.x : 0;
            float3 source = g.yzw + (l.a > 1e-3 ? tint.sample(trilinear, from).rgb * (sigma / l.a) * l.rgb : float3(0));
            float thick = sigma * step, pass = exp(-thick);
            glow += clear * source * step * (thick > 1e-3 ? (1 - pass) / thick : 1);
            clear *= pass;
        }
        if (!begun) {
            glow_first = glow;
            clear_first = clear;
        }
        if (!passed) {
            glow_near = glow;
            clear_near = clear;
        }
    }
    float share = solid > 0 ? back / solid : 0;
    clear_near = mix(clear_first, clear_near, share);
    glow_near = mix(glow_first, glow_near, share);
    out[i] = float4(front * clear_near + glow_near * solid + behind * clear + glow * max(open - solid, 0.0f),
                    mix(clear, clear_near, solid));
}

// For `gather_all`. The light a step of its walk through body `k` sends to the eye, per meter of smoke. What it needs
// beside `light`, six textures to a body: none here.
typedef array<texture3d<float>, 6 * BODIES> Lit;
struct Walk {
    bool inside;
};
static float3 sent_on(constant Uniforms &u, constant Smoke &s, constant Lamp *lamps, thread const Lit &lit, uint k,
                      float3 uvw, float3 p, float3 d, float dt, float thick, float4 l, float3 tint, thread Walk &w) {
    return tint * l.rgb / l.a;
}
