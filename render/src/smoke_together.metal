// Several bodies of smoke in one picture. Where their boxes overlap they are one smoke: laying one over the other would
// be wrong in any order.

// What lies within the box of one body: its own smoke and all others that reach into it, for working out the light
// there. `own`: which body, then from bit 8 on those others.
kernel void join_smoke(constant Smoke *s [[buffer(0)]], constant uint &own [[buffer(1)]], Air air [[texture(0)]],
                       texture3d<float, access::write> gas [[texture(32)]],
                       texture3d<float, access::write> tint [[texture(33)]], uint3 id [[thread_position_in_grid]]) {
    uint self = own & 255;
    constant Smoke &a = s[self];
    float4 sum = air[4 * self].read(id), color = air[4 * self + 3].read(id);
    float3 sent = sum.x * color.rgb;
    float3 p = a.lo.xyz + (float3(id) + 0.5) / float3(gas.get_width(), gas.get_height(), gas.get_depth()) / a.inv.xyz;
    for (uint k = 0; k < BODIES; k++) {
        if (!(own >> (8 + k) & 1)) continue;
        float3 uvw = (p - s[k].lo.xyz) * s[k].inv.xyz;
        if (any(uvw < 0) || any(uvw > 1)) continue;
        float4 more = air[4 * k].sample(trilinear, uvw, level(clamp(log2(a.inv.w / s[k].inv.w), 0.0f, 4.0f)));
        sum += more;
        sent += more.x * air[4 * k + 3].sample(trilinear, uvw).rgb;
    }
    gas.write(sum, id);
    tint.write(float4(sum.x > 0 ? sent / sum.x : color.rgb, 1), id);
}

typedef array<texture3d<float>, 3 * BODIES> Curdling;
// Smoke in front of the picture, as `gather` for one body: here all are walked at once. Each keeps its own steps,
// dither and empty space; wherever one of them takes its next step a stretch of the ray ends, and in a stretch the
// smoke of all adds up.
kernel void gather_all(constant View &v [[buffer(0)]], constant Smoke *s [[buffer(1)]],
                       device const float4 *in [[buffer(2)]], device const float4 *cover [[buffer(3)]],
                       device float4 *out [[buffer(4)]], constant Uniforms &u [[buffer(5)]],
                       device const float4 *ahead [[buffer(6)]], constant Curds *curds [[buffer(7)]],
                       constant Lamp *lamps [[buffer(8)]], Air air [[texture(0)]], Curdling curdling [[texture(32)]],
                       texture3d<float> curd_noise [[texture(56)]], Lit lit [[texture(57)]],
                       uint2 id [[thread_position_in_grid]]) {
    uint i = id.y * v.width + id.x;
    float4 over = ahead[i] / v.samples;
    float open = 1 - over.a;
    if (v.smoothed && open <= 0) {
        out[i] = float4(in[i].rgb, 1);
        return;
    }
    float3 set = in[i].rgb * (v.smoothed ? open : 1.0 / v.samples);
    float2 xy = (float2(id) + 0.5) / float2(v.width, v.height) * 2 - 1;
    float3 d =
        v.cam_x.xyz * ((xy.x + v.cam_x.w) * v.lens.x) - v.cam_y.xyz * ((xy.y - v.cam_y.w) * v.lens.y) - v.cam_z.xyz;
    float stretch = length(d);
    float4 hits = cover[i];
    float solid = (hits.x + hits.z) / v.samples, back = hits.z / v.samples;
    float first = hits.x > 0 ? hits.y / hits.x : FAR, near = hits.z > 0 ? hits.w / hits.z : first;
    float3 behind = solid < open ? min(sky(u, d / stretch) * (open - solid), set) : float3(0), front = set - behind;
    float3 glow = 0, glow_near = 0, glow_first = 0;
    float clear = 1, clear_near = 1, clear_first = 1;
    // Of each body: where its next step begins and its smoke ends, what its last step found, and how much is seen
    // through it alone.
    uint n = uint(s->lo.w);
    float next[BODIES], ends[BODIES], sigma[BODIES], alone[BODIES];
    float3 gives[BODIES];
    Walk walk[BODIES];
    float dither = fract(52.9829189 * fract(dot(float2(id), float2(0.06711056, 0.00583715))));
    for (uint k = 0; k < n; k++) {
        float2 range;
        next[k] = INFINITY;
        ends[k] = 0;
        sigma[k] = 0;
        alone[k] = 1;
        gives[k] = 0;
        walk[k] = Walk();
        if (open > 0 && crosses(s[k], v.cam_p.xyz, d, solid < open ? FAR : near, range)) {
            next[k] = range.x + s[k].inv.w * 0.6 / stretch * dither;
            ends[k] = range.y;
        }
    }
    bool passed = false, begun = false;
    float at = 0;
    while (clear > 1e-4) {
        float t = INFINITY, thick = 0;
        uint k = 0;
        float3 light = 0;
        for (uint j = 0; j < n; j++) {
            if (next[j] < t) {
                t = next[j];
                k = j;
            }
            thick += sigma[j];
            light += gives[j];
        }
        if (t == INFINITY) break;
        if (thick > 0 || max3(light.x, light.y, light.z) > 0) {
            float step = (t - at) * stretch;
            thick *= step;
            float pass = exp(-thick);
            glow += clear * light * step * (thick > 1e-3 ? (1 - pass) / thick : 1);
            clear *= pass;
        }
        at = t;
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
        constant Smoke &b = s[k];
        float dt = b.inv.w * 0.6 / stretch;
        sigma[k] = 0;
        gives[k] = 0;
        // Nothing within reach: on to the next step that finds something.
        float3 uvw = 0;
        bool empty = true;
        while (t < ends[k] && alone[k] > 0.004) {
            uvw = (v.cam_p.xyz + d * t - b.lo.xyz) * b.inv.xyz;
            float4 near_by = air[4 * k].sample(trilinear, uvw, level(2));
            empty = max(max3(near_by.x, near_by.y, near_by.z), near_by.w) < 1e-6;
            if (!empty) break;
            t += dt;
        }
        if (empty) {
            next[k] = INFINITY;
            continue;
        }
        if (t > at) {
            next[k] = t;
            walk[k].inside = false;
            continue;
        }
        float3 p = v.cam_p.xyz + d * t;
        float3 from = curds[k].churn > 0
                          ? uvw - curdled(curds[k], curdling[3 * k], curdling[3 * k + 1], curdling[3 * k + 2],
                                          curd_noise, p, 5 * v.lens.y / v.height * t) *
                                      b.inv.xyz
                          : uvw;
        float4 g = smoothly(air[4 * k], from), l = smoothly(FOLLOWED ? lit[6 * k] : air[4 * k + 2], uvw);
        // Smoke with no light worked out for it is too thin to see; drawn unlit it would be soot.
        float own = l.a > 1e-3 ? g.x : 0, all = own;
        for (uint j = 0; j < n; j++) all += sigma[j];
        gives[k] = g.yzw;
        if (own > 0)
            gives[k] += own * sent_on(u, b, lamps, lit, k, uvw, p, d, dt, all * b.inv.w * 0.6, l,
                                      air[4 * k + 3].sample(trilinear, from).rgb, walk[k]);
        walk[k].inside = own > 0;
        sigma[k] = own;
        alone[k] *= exp(-own * b.inv.w * 0.6);
        next[k] = t + dt;
    }
    if (!begun) {
        glow_first = glow;
        clear_first = clear;
    }
    if (!passed) {
        glow_near = glow;
        clear_near = clear;
    }
    float share = solid > 0 ? back / solid : 0;
    clear_near = mix(clear_first, clear_near, share);
    glow_near = mix(glow_first, glow_near, share);
    out[i] = float4(front * clear_near + glow_near * solid + behind * clear + glow * max(open - solid, 0.0f),
                    mix(clear, clear_near, solid));
}
