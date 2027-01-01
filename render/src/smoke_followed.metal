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

// How smoke is lit. Its color says how bright a thick cloud of it looks under an even sky; `kept` in trace.metal turns
// that into the share of light each bounce keeps, and finals use the same share. Light that bounced once is exact: from
// lamps, sky, ground and fire, through the smoke in between. Light that bounced more often has nearly forgotten where
// it came from and spreads as heat does. So it is solved as diffusion on cells four times as wide: its source is the
// light that arrives unscattered, its loss what the smoke swallows, and a limit on its speed makes it hold in thin
// smoke and in the open too (flux-limited diffusion; Koerner and others 2014). Nothing is fitted: followed_tests.rs
// sets it beside scattering followed bounce by bounce.
constant float GROUND = 0.25; // share of light the ground gives back

// What a surface in the shade gives back of the sky's light: paint and concrete reflect a third or so, of light that is
// itself less than half.
constant float INDOORS = 0.12;

// Optical depth toward the sky. Samples crowd near the start: there they tell a crease from a crest.
// `close`: the part of it that `close_by` finds again.
constant float CLOSE = 4; // cells
static float overhead(constant Smoke &s, texture3d<float> gas, float3 p, float3 d, float reach, thread float &close) {
    float sum = 0, from = 0;
    close = 0;
    for (int k = 1; k <= 12; k++) {
        float x = k / 12.0, to = reach * x * x * x + 1.2 * s.inv.w * k, step = to - from;
        float3 uvw = (p + d * (0.5 * (from + to)) - s.lo.xyz) * s.inv.xyz;
        if (any(uvw < 0) || any(uvw > 1)) break;
        float part = step * gas.sample(trilinear, uvw, level(clamp(log2(step / s.inv.w), 0.0f, 4.0f))).x;
        close += part * clamp((CLOSE * s.inv.w - from) / step, 0.0f, 1.0f);
        sum += part;
        from = to;
    }
    return sum;
}
// Optical depth of the smoke within four cells that way.
static float close_by(constant Smoke &s, texture3d<float> gas, float3 uvw, float3 d) {
    float sum = 0, from = 0;
    for (int k = 0; k < 4; k++) {
        float step = k == 0 ? 0.5f : k == 3 ? 1.5f : 1.0f;
        float3 q = uvw + d * ((from + 0.5f * step) * s.inv.w) * s.inv.xyz;
        if (any(q < 0) || any(q > 1)) break;
        sum += step * gas.sample(trilinear, q, level(max(log2(step), 0.0f))).x;
        from += step;
    }
    return sum * s.inv.w;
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
static float4 to_lamps(constant Uniforms &u, constant Smoke &s, constant Lamp *lamps, texture3d<float> gas,
                       texture3d<float> shade, float3 uvw, float3 p);
// How thick the smoke is on average in a cell twice as wide as its own, `at` its middle. Between cells smoke thins out
// evenly, so a little of it reaches into the empty cell next to the last full one; a low sun spends half of its light
// there.
static float mean_of(texture3d<float> gas, float3 at) {
    float3 off = 0.25f / float3(gas.get_width(), gas.get_height(), gas.get_depth());
    float sum = 0;
    for (int k = 0; k < 8; k++)
        sum += gas.sample(trilinear, at + select(-off, off, bool3(k & 1, k & 2, k & 4)), level(1)).x;
    return sum / 8;
}
kernel void light_smoke(constant Uniforms &u [[buffer(0)]], constant Smoke &s [[buffer(1)]],
                        instance_acceleration_structure scene [[buffer(2)]], constant Lamp *lamps [[buffer(3)]],
                        device const Spark *sparks [[buffer(4)]], constant float4 &eye [[buffer(5)]],
                        texture3d<float> gas [[texture(0)]], texture3d<float, access::write> out [[texture(1)]],
                        texture3d<float> shade [[texture(2)]], texture3d<float> tint [[texture(3)]],
                        constant Smoke *bodies [[buffer(6)]], constant uint &own [[buffer(7)]], Air air [[texture(5)]],
                        texture3d<float, access::write> rest [[texture(37)]],
                        texture3d<float, access::write> seen [[texture(38)]],
                        texture3d<float, access::write> bare [[texture(39)]],
                        texture3d<float, access::write> flow [[texture(40)]],
                        texture3d<float, access::write> sky_far [[texture(41)]],
                        texture3d<float, access::write> sky_way [[texture(42)]], uint3 id [[thread_position_in_grid]]) {
    float3 size = float3(out.get_width(), out.get_height(), out.get_depth());
    float3 uvw = (float3(id) + 0.5) / size;
    float skin =
        mean_of(gas, (2 * float3(id) + 1) / float3(gas.get_width(), gas.get_height(), gas.get_depth())) * s.inv.w;
    if (skin < 5e-5) {
        out.write(float4(0), id);
        rest.write(float4(0), id);
        seen.write(float4(0), id);
        bare.write(float4(0), id);
        flow.write(float4(0), id);
        sky_far.write(float4(0), id);
        sky_way.write(float4(0), id);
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
    float3 color = kept(tint.sample(trilinear, uvw).rgb, g);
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
    auto below = [&](float3 to, float far) {
        auto hit = first.intersect(ray(p, to, 0.0, far), scene, SOLID);
        return p + to * (hit.type == intersection_type::none ? far : hit.distance * 0.999f - 0.01f);
    };
    // `sum`: light that bounced once here and goes to the eye. `all`: light that comes here straight from its source,
    // from all sides; `way`: where it goes.
    float3 sum = 0, all = 0, way = 0;
    const float3 grey(0.2126, 0.7152, 0.0722);
    // Light dies away within the cell, and its middle then has less of it than the cell on average, which later bounces
    // would miss. `uneven`: their ratio, for light that dies away by this much from the middle to the sides, and by
    // `deep` from the open to the middle: nowhere is it stronger than in the open.
    auto uneven = [](float3 x, float deep) {
        x = abs(x);
        x *= min(1.0f, deep / max(x.x + x.y + x.z, 1e-6f));
        x = min(x, 6.0f);
        float3 r = select(sinh(x) / max(x, 1e-6f), 1 + x * x / 6, x < 1e-2f);
        return r.x * r.y * r.z;
    };
    auto arrives = [&](float3 light, float3 from, float more) {
        sum += light * phase(-dot(from, view), g);
        all += more * light;
        way -= from * (more * dot(light, grey));
    };
    // Light from sky and lamps that is scattered within the cell is what goes in through its faces less what comes out.
    // This holds however thin the lit skin is, which one look at the middle would miss. `came(k, side)`: the share of a
    // light that comes from `to` and gets as far as that face.
    float3 heart = (2 * float3(id) + 1) / cells;
    float thick = 2 * skin;
    auto stays = [&](float3 to, float share[6]) {
        float sum = 0;
        for (int k = 0; k < 3; k++) sum += to[k] * (share[2 * k + 1] - share[2 * k]);
        return max(sum, 0.0f) / thick;
    };
    // Light from sky and ground dies away within the skin of dense smoke, which is thinner than these cells. So it is
    // kept as it would be without the smoke close by, with the way most of it comes from and how fast it dies away; the
    // march puts the smoke close by back at every step.
    float3 far_light = 0, far_way = 0, sky_all = 0, sky_flow = 0;
    auto shines = [&](float3 light, float3 from, float reach) {
        float close, deep = overhead(s, gas, p, from, reach, close);
        float3 there = light * exp(close - deep);
        light *= exp(-deep);
        sum += light * phase(-dot(from, view), g);
        sky_all += light;
        sky_flow -= from * dot(light, grey);
        there *= phase(-dot(from, view), g);
        far_light += there;
        far_way += from * dot(there, grey);
    };
    // The ground gives back a quarter of the light of sky and lamps that reaches it. Under thick smoke that is what
    // seeps through the smoke.
    float reach = 0.6 / s.inv.z;
    float3 fade = sqrt(3 * (1 - color) * (1 - color * g));
    for (int k = 0; k < 8; k++) {
        // Three ways steeply down and five nearly level, to the ground far out, where a cloud's own shadow ends. Each
        // for its share of the half below. Eight neighbours look eight different ways, and `spread_light` takes them
        // together: 64 ways for the price of 8.
        bool low = k > 2;
        uint turn = (id.x & 1) | (id.y & 1) << 1 | (id.z & 1) << 2;
        float part = (turn + 0.5) / 8, other = fract(turn * 0.618034);
        float a = (k + other) * (2 * M_PI_F / (low ? 5 : 3)), down = low ? 0.32 * part : 0.32 + 0.68 * part,
              share = low ? 0.32 / 5 : 0.68 / 3;
        float3 to = float3(sqrt(1 - down * down) * float2(cos(a), sin(a)), -down),
               ground = below(to, (p.z - s.lo.z) / down);
        float close, above = overhead(s, gas, ground, float3(0, 0, 1), reach, close);
        float3 lit =
            GROUND * mix(u.ambient.rgb, u.zenith.rgb, 0.947) * exp(-fade * above) / (1 + 0.75 * (1 - g) * above);
        if (any.intersect(ray(ground, float3(0, 0, 1), 0.01, FAR), scene, SOLID).type != intersection_type::none)
            lit *= INDOORS;
        for (uint i = 0; i < min(u.lamps, 4u); i++) {
            float3 away = lamps[i].p.xyz - ground;
            float d2 = length_squared(away), far = sqrt(d2);
            if (away.z <= 0 ||
                any.intersect(ray(ground, away / far, 0.01, far * 0.999), scene, SOLID).type != intersection_type::none)
                continue;
            lit += GROUND / M_PI_F * lamps[i].i.rgb / (d2 + lamps[i].p.w * lamps[i].p.w) * (away.z / far) *
                   exp(-optical(bodies, air, ground, lamps[i].p.xyz, 0.5, 16));
        }
        shines(lit * (2 * M_PI_F * share), to, reach);
    }
    // Skylight: overhead, a ring halfway down and a ring near the horizon, each for its share of the dome.
    for (int k = 0; k < 12; k++) {
        bool low = k > 5;
        float a = low ? (k - 5.5) * (M_PI_F / 3) : k * (2 * M_PI_F / 5), up = k == 0 ? 1.0 : low ? 0.16 : 0.58;
        float3 to = float3(sqrt(1 - up * up) * float2(cos(a), sin(a)), up);
        shines(open_to(to) * sky(u, to) * 2 * M_PI_F * (k == 0 ? 0.16 : low ? 0.32 / 6 : 0.52 / 5), to, reach);
    }
    {
        float3 main_way = far_way / max(length(far_way), 1e-20f);
        float deep = close_by(s, gas, uvw, main_way);
        float dies =
            deep > 0.05 ? clamp(log(dot(far_light, grey) / max(dot(sum, grey), 1e-20f)) / deep, 0.3f, 4.0f) : 1.3f;
        sky_far.write(float4(far_light, 1), id);
        sky_way.write(float4(main_way, dies), id);
        float more = uneven(dies * skin * main_way, dies * deep);
        if (thick > 0.02 && deep > 0.02) {
            float share[6];
            for (int k = 0; k < 6; k++) {
                float3 off = 0;
                off[k / 2] = (k & 1 ? 1 : -1) * s.inv.w * s.inv[k / 2];
                share[k] = exp(-dies * close_by(s, gas, heart + off, main_way));
            }
            // Light from all sides goes in and out alike, and this finds too little; in dense smoke, where it comes
            // from one side, the other does.
            more = max(more, stays(main_way, share) / dies * exp(dies * deep));
        }
        all = more * sky_all;
        way = more * sky_flow;
    }
    // The first four lamps are worked out anew at every step of the march, from what is kept here: how much of each is
    // seen past walls and other smoke.
    float3 others_light = 0;
    float4 open_lamps = 0;
    float4 faces[6] = {1, 1, 1, 1, 1, 1};
    if (u.lamps > 0 && thick > 0.02)
        for (int k = 0; k < 6; k++) {
            float3 off = 0;
            off[k / 2] = (k & 1 ? 1 : -1) * s.inv.w * s.inv[k / 2];
            float3 at = heart + off;
            faces[k] = exp(-to_lamps(u, s, lamps, gas, shade, at, s.lo.xyz + at / s.inv.xyz));
        }
    for (uint i = 0; i < u.lamps; i++) {
        float3 to = lamps[i].p.xyz - p;
        float d2 = length_squared(to), d = sqrt(d2);
        if (any.intersect(ray(p, to / d, 0.0, d * 0.999), scene, SOLID).type != intersection_type::none) continue;
        // Other bodies of smoke stand in the way too.
        float others = through_others(bodies, air, own, p, lamps[i].p.xyz, i);
        if (others < 1e-4) continue;
        float3 before = sum;
        float deep = i < 4 ? shade.sample(trilinear, uvw)[i] : optical(s, gas, p, lamps[i].p.xyz, 0.5, 16);
        float more = uneven(skin * to / d, deep);
        float3 there = others * lamps[i].i.rgb / (d2 + lamps[i].p.w * lamps[i].p.w) * exp(-deep);
        if (i < 4 && thick > 0.02) {
            float share[6];
            for (int k = 0; k < 6; k++) share[k] = faces[k][i];
            more = 0;
            float3 sent = there * exp(min(deep, 40.0f)) * stays(to / d, share);
            all += sent;
            way -= to / d * dot(sent, grey);
        }
        arrives(there, to / d, more);
        if (i < 4)
            open_lamps[i] = others;
        else
            others_light += sum - before;
    }
    if (u.sparks > 0) {
        const uint n = 32, tries = 4;
        float whole = sparks[u.sparks - 1].a.w;
        uint seed = hash3(id.x, id.y, id.z);
        float shift = float(seed >> 8) * 0x1p-24f;
        float3 before = sum;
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
            float deep = optical(s, gas, p, at, 0.5, 8);
            arrives(best * (sumw / (tries * keep) / n) * exp(-deep), to / d, uneven(skin * to / d, deep));
        }
        others_light += sum - before;
    }
    out.write(float4(sum, 1), id);
    rest.write(float4(others_light, 1), id);
    seen.write(open_lamps, id);
    bare.write(float4(color * all, 1) * (skin / s.inv.w),
               id); // what goes on from here per meter, and how thick the smoke is
    flow.write(float4(way / max(dot(all, grey), 1e-20f), 1), id);
}

// ---- Light that bounced more than once ----
// Cells four times as wide as the smoke's, and coarser levels of them down to a handful, one after the other in the
// same buffers. `n.w`: where a level begins.
struct Wide {
    uint4 n;
    float4 h;
};
static uint spot(constant Wide &w, int3 p) { return w.n.w + (p.z * w.n.y + p.y) * w.n.x + p.x; }
static bool within(constant Wide &w, int3 p) { return all(p >= 0) && all(p < int3(w.n.xyz)); }
constant int3 SIDES[6] = {int3(-1, 0, 0), int3(1, 0, 0), int3(0, -1, 0), int3(0, 1, 0), int3(0, 0, -1), int3(0, 0, 1)};
// In the open light moves on at its own strength and no faster. The way out of the last cell of smoke is counted apart,
// so 1 here, not the 2 of a bare surface.
constant float LIMIT = 1;

// Light that bounced twice: from every cell that light reaches straight from its source to every other in sight. It
// dies away over a step or two, which cells do not show; a mean over cells would lose a third of it in dense smoke.
// Fourteen ways, to the faces and corners of a cube, exact for all that changes slowly around.
kernel void bounce_again(constant Smoke &s [[buffer(1)]], instance_acceleration_structure scene [[buffer(2)]],
                         texture3d<float> gas [[texture(0)]], texture3d<float> tint [[texture(1)]],
                         texture3d<float> bare [[texture(2)]], texture3d<float> ways [[texture(3)]],
                         texture3d<float, access::write> second [[texture(4)]],
                         texture3d<float, access::write> sent [[texture(5)]],
                         texture3d<float, access::write> flow [[texture(6)]], uint3 id [[thread_position_in_grid]]) {
    float3 size = float3(bare.get_width(), bare.get_height(), bare.get_depth()), uvw = (float3(id) + 0.5) / size;
    float here = bare.read(id).a, g = s.look.x, h = 2 * s.inv.w;
    intersector<triangle_data, instancing> first;
    first.assume_geometry_type(geometry_type::triangle);
    first.force_opacity(forced_opacity::opaque);
    float3 all = 0, way = 0, whole = float3(gas.get_width(), gas.get_height(), gas.get_depth()),
           at = 2 * (float3(id) + 0.5) / whole, p = s.lo.xyz + at / s.inv.xyz;
    // Just outside of the smoke as well: the march reads between cells, and a dark one there would darken the rim.
    if (here <= 0 && gas.sample(trilinear, at, level(2)).x <= 0) {
        second.write(float4(0), id);
        sent.write(float4(0), id);
        flow.write(float4(0), id);
        return;
    }
    for (int k = 0; k < 14; k++) {
        float3 to =
            k < 6 ? float3(SIDES[k]) : float3(k & 1 ? 1 : -1, k & 2 ? 1 : -1, (k - 6) & 4 ? 1 : -1) * 0.57735027f;
        auto hit = first.intersect(ray(p, to, 0.0, 16 * h), scene, SOLID);
        float end = hit.type == intersection_type::none ? FAR : hit.distance;
        float3 light = 0;
        float clear = 1, from = 0;
        for (int j = 0; j < 7 && clear > 0.01; j++) {
            float step = (j == 0 ? 0.5f : j < 4 ? 1.0f : float(j - 1)) * h, mid = from + 0.5f * step;
            from += step;
            if (mid > end) break;
            float3 q = uvw + to * (mid / h) / size;
            if (any(q < 0) || any(q > 1)) break;
            float4 e = bare.sample(trilinear, q);
            if (e.a <= 0) continue;
            float pass = exp(-e.a * step);
            light += clear * (1 - pass) / e.a * e.rgb * max(1 - 3 * g * dot(ways.sample(trilinear, q).xyz, to), 0.0f);
            clear *= pass;
        }
        light *= k < 6 ? 1.0f / 15 : 3.0f / 40;
        all += light;
        way -= to * dot(light, float3(0.2126, 0.7152, 0.0722));
    }
    second.write(float4(all, 1), id);
    sent.write(float4(kept(tint.sample(trilinear, at).rgb, g) * all, 1) * here, id);
    flow.write(float4(way / max(dot(all, float3(0.2126, 0.7152, 0.0722)), 1e-20f), 1), id);
}
// For tests: what the cells hold.
kernel void tell(texture3d<float, access::read> in [[texture(0)]], device float4 *out [[buffer(0)]],
                 uint3 id [[thread_position_in_grid]]) {
    out[(id.z * in.get_height() + id.y) * in.get_width() + id.x] = in.read(id);
}
// The two together.
kernel void both_lights(texture3d<float, access::read> a [[texture(0)]],
                        texture3d<float, access::read> b [[texture(1)]],
                        texture3d<float, access::write> out [[texture(2)]], uint3 id [[thread_position_in_grid]]) {
    out.write(float4(a.read(id).rgb + b.read(id).rgb, 1), id);
}

// What each wide cell holds: share kept and smoke in `medium`, light to be scattered in `source`, which way it was
// going in `flow`.
kernel void collect_light(constant Wide &w [[buffer(0)]], constant Smoke &s [[buffer(1)]],
                          device float4 *medium [[buffer(2)]], device float4 *source [[buffer(3)]],
                          device float4 *flow [[buffer(4)]], texture3d<float> gas [[texture(0)]],
                          texture3d<float> tint [[texture(1)]], texture3d<float, access::read> bare [[texture(2)]],
                          texture3d<float, access::read> ways [[texture(3)]], uint3 id [[thread_position_in_grid]]) {
    float smoke = 0, much = 0;
    float3 share = 0, light = 0, way = 0;
    uint3 top = uint3(bare.get_width(), bare.get_height(), bare.get_depth());
    float3 cells = float3(gas.get_width(), gas.get_height(), gas.get_depth());
    for (int k = 0; k < 8; k++) {
        uint3 c = id * 2 + uint3(k & 1, k >> 1 & 1, k >> 2);
        if (any(c >= top)) continue;
        float3 uvw = (2 * float3(c) + 1) / cells;
        float d = bare.read(c).a;
        if (d <= 0) continue;
        float3 keeps = kept(tint.sample(trilinear, uvw).rgb, s.look.x), sent = bare.read(c).rgb;
        float m = sent.r + sent.g + sent.b;
        smoke += d;
        share += d * keeps;
        light += sent;
        way += m * ways.read(c).xyz;
        much += m;
    }
    uint i = spot(w, int3(id));
    medium[i] = float4(share / max(smoke, 1e-20f), smoke / 8);
    source[i] = float4(light / 8, much / 8);
    flow[i] = float4(way / max(much, 1e-20f), 0);
}
// How much of the way to the next cell in x, y and z is free of walls: light does not spread through a wall or a floor.
// Only asked where there is smoke.
constant float WALL =
    0.5 * (1 - GROUND) / (1 + GROUND); // what a wall swallows of the light that comes to it, as the open does half
kernel void find_walls(constant Wide &w [[buffer(0)]], constant Smoke &s [[buffer(1)]],
                       device const float4 *medium [[buffer(2)]], device float4 *gaps [[buffer(8)]],
                       instance_acceleration_structure scene [[buffer(9)]], uint3 id [[thread_position_in_grid]]) {
    int3 p = int3(id);
    uint i = spot(w, p);
    float3 open = 1;
    intersector<triangle_data, instancing> any;
    any.assume_geometry_type(geometry_type::triangle);
    any.force_opacity(forced_opacity::opaque);
    any.accept_any_intersection(true);
    for (int k = 0; k < 3; k++) {
        int3 q = p + SIDES[2 * k + 1];
        if (!within(w, q) || medium[i].w + medium[spot(w, q)].w <= 0) continue;
        if (any.intersect(ray(s.lo.xyz + (float3(id) + 0.5) * w.h.x, float3(SIDES[2 * k + 1]), 0.0, w.h.x), scene,
                          SOLID)
                .type != intersection_type::none)
            open[k] = 0;
    }
    gaps[i] = float4(open, 1);
}
static float free_of_walls(device const float4 *gaps, uint i, uint j, int side) {
    return gaps[side & 1 ? i : j][side / 2];
}
// The same for the next coarser level.
kernel void widen(constant Wide &w [[buffer(0)]], constant Wide &fine [[buffer(1)]],
                  device float4 *medium [[buffer(2)]], device float4 *source [[buffer(3)]],
                  device float4 *flow [[buffer(4)]], device float4 *gaps [[buffer(8)]],
                  uint3 id [[thread_position_in_grid]]) {
    float smoke = 0;
    float3 share = 0, way = 0, open = 0, sides = 0;
    float4 light = 0;
    for (int k = 0; k < 8; k++) {
        int3 c = int3(id) * 2 + int3(k & 1, k >> 1 & 1, k >> 2);
        if (!within(fine, c)) continue;
        uint j = spot(fine, c);
        float4 m = medium[j], q = source[j];
        smoke += m.w;
        share += m.w * m.rgb;
        light += q;
        way += q.w * flow[j].xyz;
        float3 outer = float3(k & 1, k >> 1 & 1, k >> 2);
        open += outer * gaps[j].xyz;
        sides += outer;
    }
    uint i = spot(w, int3(id));
    medium[i] = float4(share / max(smoke, 1e-20f), smoke / 8);
    source[i] = light / 8;
    flow[i] = float4(way / max(light.w, 1e-20f), 0);
    gaps[i] = float4(select(open / max(sides, 1), 1, sides == 0), 1);
}
// How easily light spreads in each cell, less where it falls off within the cell. `first`: nothing is known of it yet.
kernel void ease_of(constant Wide &w [[buffer(0)]], constant float2 &how [[buffer(1)]],
                    device const float4 *medium [[buffer(2)]], device const float4 *light [[buffer(5)]],
                    device float4 *ease [[buffer(6)]], device const float4 *gaps [[buffer(8)]],
                    uint3 id [[thread_position_in_grid]]) {
    int3 p = int3(id);
    uint i = spot(w, p);
    float4 m = medium[i];
    float3 fall = 1 / w.h.x;
    if (how.y == 0) {
        float3 sum = 0;
        for (int k = 0; k < 3; k++) {
            int3 a = p + SIDES[2 * k], b = p + SIDES[2 * k + 1];
            bool in_a = within(w, a) && gaps[spot(w, a)][k] > 0.5, in_b = within(w, b) && gaps[i][k] > 0.5;
            float3 d = max(light[in_b ? spot(w, b) : i].rgb, 0) - max(light[in_a ? spot(w, a) : i].rgb, 0);
            d /= w.h.x * max(int(in_a) + int(in_b), 1);
            sum += d * d;
        }
        fall = min(sqrt(sum) / max(light[i].rgb, 1e-12f), 2 / w.h.x); // no steeper than from one cell to the next
    }
    ease[i] = float4(1 / (3 * m.w * (1 - m.rgb * how.x) + LIMIT * fall + w.h.y), 1);
}
// How easily light goes from one cell to the next: as the less easy of the two lets it.
static float3 across(constant Wide &w, float3 a, float3 b) { return 2 * a * b / (a + b) / (w.h.x * w.h.x); }
// What the edge of the box swallows. The bottom is the ground.
static float edge(constant Wide &w, int side) { return (side == 4 ? WALL : 0.5f) / w.h.x; }
// What feeds each cell: light scattered there for the first time, carried on a little the way it was going.
kernel void feed(constant Wide &w [[buffer(0)]], constant float2 &how [[buffer(1)]],
                 device const float4 *source [[buffer(3)]], device const float4 *flow [[buffer(4)]],
                 device const float4 *ease [[buffer(6)]], device float4 *fed [[buffer(7)]],
                 device const float4 *gaps [[buffer(8)]], uint3 id [[thread_position_in_grid]]) {
    int3 p = int3(id);
    uint i = spot(w, p);
    float3 b = source[i].rgb;
    for (int k = 0; k < 6; k++) {
        int3 q = p + SIDES[k];
        if (!within(w, q)) continue;
        uint j = spot(w, q);
        int axis = k / 2;
        float side = k & 1 ? 1 : -1;
        b -= free_of_walls(gaps, i, j, k) * side * 1.5f * how.x * across(w, ease[i].rgb, ease[j].rgb) * w.h.x *
             (source[i].rgb * flow[i][axis] + source[j].rgb * flow[j][axis]);
    }
    fed[i] = float4(b, 0);
}
// Helper overloads taking `Wide` by value so `small_diffuse` can run all coarse levels in one threadgroup.
static inline bool within_v(Wide w, int3 p) { return all(p >= 0) && all(p < int3(w.n.xyz)); }
static inline uint spot_v(Wide w, int3 p) { return w.n.w + uint((p.z * int(w.n.y) + p.y) * int(w.n.x) + p.x); }
static inline float3 across_v(Wide w, float3 a, float3 b) { return 2 * a * b / (a + b) / (w.h.x * w.h.x); }
static inline float edge_v(Wide w, int side) { return (side == 4 ? WALL : 0.5f) / w.h.x; }
static inline void settle_one(Wide w, uint odd, device const float4 *medium, device float4 *light,
                              device const float4 *ease, device const float4 *fed, device const float4 *gaps,
                              uint3 id) {
    uint cx = id.x * 2 + ((id.y + id.z + odd) & 1);
    if (cx >= w.n.x) return;
    int3 p = int3(cx, id.y, id.z);
    uint i = spot_v(w, p);
    float3 in = fed[i].rgb, out = medium[i].w * (1 - medium[i].rgb);
    for (int k = 0; k < 6; k++) {
        int3 q = p + SIDES[k];
        if (!within_v(w, q)) {
            out += edge_v(w, k);
            continue;
        }
        uint j = spot_v(w, q);
        float open = free_of_walls(gaps, i, j, k);
        float3 c = open * across_v(w, ease[i].rgb, ease[j].rgb);
        in += c * light[j].rgb;
        out += c + (1 - open) * WALL / w.h.x;
    }
    light[i] = float4(in / out, 0);
}
static inline void left_over_one(Wide w, Wide fine, device const float4 *medium, device float4 *light,
                                 device float4 *ease, device float4 *fed, device const float4 *gaps, uint3 id) {
    float3 wrong = 0, eased = 0;
    int count = 0;
    for (int k = 0; k < 8; k++) {
        int3 p = int3(id) * 2 + int3(k & 1, k >> 1 & 1, k >> 2);
        if (!within_v(fine, p)) continue;
        uint i = spot_v(fine, p);
        float3 r = fed[i].rgb - medium[i].w * (1 - medium[i].rgb) * light[i].rgb;
        for (int e = 0; e < 6; e++) {
            int3 q = p + SIDES[e];
            if (!within_v(fine, q)) {
                r -= edge_v(fine, e) * light[i].rgb;
                continue;
            }
            uint j = spot_v(fine, q);
            float open = free_of_walls(gaps, i, j, e);
            r += open * across_v(fine, ease[i].rgb, ease[j].rgb) * (light[j].rgb - light[i].rgb) -
                 (1 - open) * WALL / fine.h.x * light[i].rgb;
        }
        wrong += r;
        eased += ease[i].rgb;
        count++;
    }
    uint i = spot_v(w, int3(id));
    fed[i] = float4(wrong / 8, 0);
    ease[i] = float4(eased / count, 1);
    light[i] = 0;
}
static inline float3 between_v(Wide w, device const float4 *light, float3 at) {
    float3 q = clamp(at - 0.5, 0, float3(w.n.xyz) - 1), f = fract(q), sum = 0;
    int3 a = int3(q), top = int3(w.n.xyz) - 1;
    for (int k = 0; k < 8; k++) {
        int3 o = int3(k & 1, k >> 1 & 1, k >> 2);
        float3 g = select(1 - f, f, o == 1);
        sum += g.x * g.y * g.z * light[spot_v(w, min(a + o, top))].rgb;
    }
    return sum;
}
// Every other cell takes the light its neighbours, its feed and its losses leave it. Launched at half width, so no thread is idle.
kernel void settle(constant Wide &w [[buffer(0)]], constant uint &odd [[buffer(1)]],
                   device const float4 *medium [[buffer(2)]], device float4 *light [[buffer(5)]],
                   device const float4 *ease [[buffer(6)]], device const float4 *fed [[buffer(7)]],
                   device const float4 *gaps [[buffer(8)]], uint3 id [[thread_position_in_grid]]) {
    settle_one(w, odd, medium, light, ease, fed, gaps, id);
}
// What is still wrong on a finer level becomes the feed of this one, which looks for the correction.
kernel void left_over(constant Wide &w [[buffer(0)]], constant Wide &fine [[buffer(1)]],
                      device const float4 *medium [[buffer(2)]], device float4 *light [[buffer(5)]],
                      device float4 *ease [[buffer(6)]], device float4 *fed [[buffer(7)]],
                      device const float4 *gaps [[buffer(8)]], uint3 id [[thread_position_in_grid]]) {
    left_over_one(w, fine, medium, light, ease, fed, gaps, id);
}
// Fused V-cycle over all small diffusion levels (<= 2048 cells) in one 256-thread launch.
kernel void small_diffuse(constant Wide *tiers [[buffer(0)]], constant uint &count [[buffer(1)]],
                          device const float4 *medium [[buffer(2)]], device float4 *light [[buffer(5)]],
                          device float4 *ease [[buffer(6)]], device float4 *fed [[buffer(7)]],
                          device const float4 *gaps [[buffer(8)]], uint t [[thread_index_in_threadgroup]],
                          uint threads [[threads_per_threadgroup]]) {
#define DIFF_EACH(NX, NY, NZ, WHAT)                                                                                    \
    {                                                                                                                  \
        uint _nx = (NX), _ny = (NY), _nz = (NZ), _slab = _nx * _ny, _tot = _slab * _nz;                                \
        for (uint _k = t; _k < _tot; _k += threads) {                                                                  \
            uint _z = _k / _slab, _rem = _k - _z * _slab, _y = _rem / _nx;                                             \
            uint3 id = uint3(_rem - _y * _nx, _y, _z);                                                                 \
            WHAT;                                                                                                      \
        }                                                                                                              \
        threadgroup_barrier(mem_flags::mem_device);                                                                    \
    }
    for (uint l = 0; l + 1 < count; l++) {
        Wide w = tiers[l], nxt = tiers[l + 1];
        uint hx = (w.n.x + 1u) / 2u;
        for (uint r = 0; r < 2u; r++) {
            DIFF_EACH(hx, w.n.y, w.n.z, settle_one(w, 0u, medium, light, ease, fed, gaps, id));
            DIFF_EACH(hx, w.n.y, w.n.z, settle_one(w, 1u, medium, light, ease, fed, gaps, id));
        }
        DIFF_EACH(nxt.n.x, nxt.n.y, nxt.n.z, left_over_one(nxt, w, medium, light, ease, fed, gaps, id));
    }
    {
        Wide w = tiers[count - 1u];
        uint hx = (w.n.x + 1u) / 2u;
        for (uint r = 0; r < 8u; r++) {
            DIFF_EACH(hx, w.n.y, w.n.z, settle_one(w, 0u, medium, light, ease, fed, gaps, id));
            DIFF_EACH(hx, w.n.y, w.n.z, settle_one(w, 1u, medium, light, ease, fed, gaps, id));
        }
    }
    for (int l = int(count) - 2; l >= 0; l--) {
        Wide w = tiers[l], coarse = tiers[l + 1];
        uint hx = (w.n.x + 1u) / 2u;
        DIFF_EACH(w.n.x, w.n.y, w.n.z, {
            uint i = spot_v(w, int3(id));
            light[i] = float4(light[i].rgb + between_v(coarse, light, (float3(id) + 0.5) / 2), 0);
        });
        for (uint r = 0; r < 2u; r++) {
            DIFF_EACH(hx, w.n.y, w.n.z, settle_one(w, 0u, medium, light, ease, fed, gaps, id));
            DIFF_EACH(hx, w.n.y, w.n.z, settle_one(w, 1u, medium, light, ease, fed, gaps, id));
        }
    }
#undef DIFF_EACH
}
// Between the cells of a level, `at` in its cells.
static float3 between(constant Wide &w, device const float4 *light, float3 at) {
    float3 q = clamp(at - 0.5, 0, float3(w.n.xyz) - 1), f = fract(q), sum = 0;
    int3 a = int3(q), top = int3(w.n.xyz) - 1;
    for (int k = 0; k < 8; k++) {
        int3 o = int3(k & 1, k >> 1 & 1, k >> 2);
        float3 g = select(1 - f, f, o == 1);
        sum += g.x * g.y * g.z * light[spot(w, min(a + o, top))].rgb;
    }
    return sum;
}
// The same, but nothing from behind a wall: what a wall hides counts as this cell.
static float3 between(constant Wide &w, device const float4 *light, device const float4 *gaps, float3 at) {
    float3 q = clamp(at, 0.5, float3(w.n.xyz) - 0.5), off = fract(q) - 0.5, sum = 0;
    int3 a = min(int3(q), int3(w.n.xyz) - 1), o = select(int3(1), int3(-1), off < 0);
    float3 far = abs(off);
    for (int k = 0; k < 3; k++) {
        int3 b = a;
        b[k] += o[k];
        far[k] *= !within(w, b) ? 0 : o[k] > 0 ? gaps[spot(w, a)][k] : gaps[spot(w, b)][k];
    }
    for (int k = 0; k < 8; k++) {
        int3 e = int3(k & 1, k >> 1 & 1, k >> 2);
        float3 g = select(1 - far, far, e == 1);
        float much = g.x * g.y * g.z;
        if (much > 0) sum += much * light[spot(w, a + e * o)].rgb;
    }
    return sum;
}
// Hand the coarser level's answer up: as a start (`add` 0) or as a correction (1).
kernel void hand_up(constant Wide &w [[buffer(0)]], constant Wide &coarse [[buffer(1)]],
                    constant float &add [[buffer(2)]], device float4 *light [[buffer(5)]],
                    uint3 id [[thread_position_in_grid]]) {
    uint i = spot(w, int3(id));
    light[i] = float4(add * light[i].rgb + between(coarse, light, (float3(id) + 0.5) / 2), 0);
}

// In dense smoke light dies away within a wide cell, and what is seen of it would depend on where the cells happen to
// begin. So the answer goes on to cells half as wide: `begin_fine` takes it over, and `settle_fine` lets it come to
// rest with its neighbours, one half of a chessboard after the other. `turn`: which half, and how far to go: a little
// past what the neighbours ask for (over-relaxation), which carries light across the cloud in far fewer rounds.
kernel void begin_fine(constant Wide &w [[buffer(0)]], device const float4 *light [[buffer(5)]],
                       device const float4 *gaps [[buffer(8)]], texture3d<float, access::write> out [[texture(1)]],
                       uint3 id [[thread_position_in_grid]]) {
    out.write(float4(max(between(w, light, gaps, (float3(id) + 0.5) / 2), 0), 1), id);
}
kernel void settle_fine(constant Wide &w [[buffer(0)]], constant float2 &turn [[buffer(1)]],
                        constant Smoke &s [[buffer(2)]], device const float4 *gaps [[buffer(8)]],
                        texture3d<float, access::read> in [[texture(0)]],
                        texture3d<float, access::write> out [[texture(1)]], texture3d<float> gas [[texture(2)]],
                        texture3d<float> tint [[texture(3)]], texture3d<float, access::read> bare [[texture(4)]],
                        texture3d<float, access::read> ways [[texture(5)]], uint3 id [[thread_position_in_grid]]) {
    float4 now = in.read(id);
    float3 cells = float3(gas.get_width(), gas.get_height(), gas.get_depth());
    int3 p = int3(id), top = int3(in.get_width(), in.get_height(), in.get_depth());
    float4 b_here = bare.read(id);
    float d = b_here.a;
    if (((id.x + id.y + id.z) & 1) != uint(turn.x) || d <= 0) {
        out.write(now, id);
        return;
    }
    float g = s.look.x, h = 0.5f * w.h.x;
    float3 keeps = kept(tint.sample(trilinear, (2 * float3(id) + 1) / cells).rgb, g), source = b_here.rgb,
           way = ways.read(id).xyz;
    float3 gain = source, loss = d * (1 - keeps), hard = 3 * d * (1 - keeps * g) + w.h.y;
    for (int k = 0; k < 6; k++) {
        int3 q = p + SIDES[k];
        if (any(q < 0) || any(q >= top)) {
            loss += (k == 4 ? WALL : 0.5f) / h;
            continue;
        }
        // Walls are known between wide cells.
        int3 a = p / 2, b = q / 2;
        float free = all(a == b) ? 1.0f : free_of_walls(gaps, spot(w, a), spot(w, b), k);
        float3 there = in.read(uint3(q)).rgb, at = (2 * float3(q) + 1) / cells;
        float4 b_there = bare.read(uint3(q));
        float e = b_there.a;
        float3 fall = LIMIT * 2 * abs(there - now.rgb) / max((there + now.rgb) * h, 1e-20f),
               keeps_there = e > 0 ? kept(tint.sample(trilinear, at).rgb, g) : float3(0);
        float3 ours = 1 / (hard + fall), theirs = 1 / (3 * e * (1 - keeps_there * g) + w.h.y + fall),
               ease = free * 2 * ours * theirs / (ours + theirs);
        gain += ease / (h * h) * there;
        loss += ease / (h * h) + (1 - free) * WALL / h;
        if (g != 0) {
            float3 sent = source * way[k / 2];
            if (e > 0) sent += b_there.rgb * ways.read(uint3(q))[k / 2];
            gain -= (k & 1 ? 1.5f : -1.5f) * g / h * ease * sent;
        }
    }
    out.write(float4(max(mix(now.rgb, gain / loss, turn.y), 0), 1), id);
}

// Average over lit neighbours; also spreads light one cell past the smoke's edge. `lit` tells which cells are lit; what
// is averaged is `in`. Then `much` of the light that bounced more than once is added. The march reads all this through
// a smooth curve that flattens peaks, and in grey smoke light peaks just under the surface; so that part is made
// steeper beforehand by what the curve will take away.
kernel void spread_light(constant float &much [[buffer(1)]], texture3d<float, access::read> in [[texture(0)]],
                         texture3d<float, access::write> out [[texture(1)]],
                         texture3d<float, access::read> lit [[texture(2)]],
                         texture3d<float, access::read> later [[texture(3)]], uint3 id [[thread_position_in_grid]]) {
    int3 top = int3(in.get_width(), in.get_height(), in.get_depth()) - 1;
    float4 sum = 0;
    float whole = 0;
    float3 flat = 0;
    for (int z = -1; z <= 1; z++)
        for (int y = -1; y <= 1; y++)
            for (int x = -1; x <= 1; x++) {
                uint3 n = uint3(clamp(int3(id) + int3(x, y, z), int3(0), top));
                int far = abs(x) + abs(y) + abs(z);
                if (much > 0) flat += later.read(n).rgb * float(64 >> (2 * far)); // the curve at the middle of a cell: 1 4 1 each way
                float k = lit.read(n).a * float(8 >> far);
                sum += k * in.read(n);
                whole += k;
            }
    if (whole <= 0) {
        out.write(float4(0), id);
        return;
    }
    sum /= whole;
    if (much > 0) {
        float3 peak = later.read(id).rgb;
        sum.rgb += much * clamp(2 * peak - flat / 216, 0.5f * peak, 2 * peak);
    }
    out.write(sum, id);
}

// Light of the first four lamps at a point on the way through the smoke. In dense smoke all of it lies in a skin
// thinner than the cells in which light is worked out. So walk the first eight cells toward the lamp here, and count on
// the depth kept in those cells only from there: a point in the skin is out in the open by then. `table_of_slabs`
// compares slabs up to 30 deep.
static float4 to_lamps(constant Uniforms &u, constant Smoke &s, constant Lamp *lamps, texture3d<float> gas,
                       texture3d<float> shade, float3 uvw, float3 p) {
    float4 depth = 0;
    for (uint i = 0; i < min(u.lamps, 4u); i++) {
        float3 to = lamps[i].p.xyz - p;
        float d = length(to);
        to /= d;
        float t = 0, from = 0;
        bool out = false;
        for (int k = 0; k < 5 && !out; k++) {
            float step = min((k < 3 ? 0.5f * (k + 1) : float(k - 1)) * s.inv.w, d - from);
            float3 q = uvw + to * (from + 0.5f * step) * s.inv.xyz;
            out = step <= 0 || any(q < 0) || any(q > 1);
            if (!out) {
                t += step * gas.sample(trilinear, q, level(clamp(log2(step / s.inv.w), 0.0f, 4.0f))).x;
                from += step;
            }
        }
        float3 q = uvw + to * from * s.inv.xyz;
        if (!out && from < d && all(q >= 0) && all(q <= 1)) t += shade.sample(trilinear, q)[i];
        depth[i] = t;
    }
    return depth;
}
// Light that has come through `depth` of smoke, over a step of the march that hides `thick` and ends `more` deeper than
// it begins: what is seen of it, for each part of the step that is seen.
static float over_step(float depth, float more, float thick) {
    float a = max(depth - 0.5f * more, 0.0f), q = depth + 0.5f * more - a + thick;
    return (abs(q) > 1e-3f ? (exp(-a) - exp(-a - q)) / q : exp(-a)) / (thick > 1e-3f ? (1 - exp(-thick)) / thick : 1);
}
// Their light sent on toward the eye from one step of the march that hides `thick`. `more`: how much deeper toward each
// lamp the step ends than it begins. Under a low sun the lit skin is thinner than a step, so what the step gives is
// worked out over its length, not at one point.
static float3 from_lamps(constant Uniforms &u, constant Smoke &s, constant Lamp *lamps, float4 open, float4 depth,
                         float4 more, float thick, float3 p, float3 view) {
    float3 sum = 0;
    for (uint i = 0; i < min(u.lamps, 4u); i++) {
        if (open[i] < 1e-4) continue;
        float3 to = lamps[i].p.xyz - p;
        float d2 = length_squared(to);
        to /= sqrt(d2);
        sum += open[i] * lamps[i].i.rgb / (d2 + lamps[i].p.w * lamps[i].p.w) * over_step(depth[i], more[i], thick) *
               phase(-dot(to, view), s.look.x);
    }
    return sum;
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
                   texture3d<float> curd_noise [[texture(7)]], constant Lamp *lamps [[buffer(8)]],
                   texture3d<float> seen [[texture(8)]], texture3d<float> shade [[texture(9)]],
                   texture3d<float> sky_far [[texture(10)]], texture3d<float> sky_way [[texture(11)]],
                   uint2 id [[thread_position_in_grid]]) {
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
        bool passed = false, begun = false, inside = false;
        float4 before = 0;
        float sky_before = 0;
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
                    inside = false;
                    t += 5.0f * dt;
                    continue;
                }
            }
            float4 near_by = gas.sample(trilinear, uvw, level(2));
            if (max(max3(near_by.x, near_by.y, near_by.z), near_by.w) < 1e-6) {
                inside = false;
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
            float3 source = g.yzw;
            if (sigma > 0) {
                float3 p = v.cam_p.xyz + d * t, back = d * (0.5f * dt);
                float4 depth = to_lamps(u, s, lamps, gas, shade, uvw, p);
                float4 more = inside
                                  ? depth - before
                                  : 2 * (depth - to_lamps(u, s, lamps, gas, shade, uvw - back * s.inv.xyz, p - back));
                float4 far_light = sky_far.sample(trilinear, uvw);
                float3 dim_light = 0;
                if (far_light.a > 1e-3 && max3(far_light.r, far_light.g, far_light.b) > 1e-9f) {
                    float4 way = sky_way.sample(trilinear, uvw) / far_light.a;
                    way.xyz /= max(length(way.xyz), 1e-6f);
                    float deep = way.w * close_by(s, gas, uvw, way.xyz);
                    float further = inside ? deep - sky_before
                                           : 2 * (deep - way.w * close_by(s, gas, uvw - back * s.inv.xyz, way.xyz));
                    dim_light = far_light.rgb / far_light.a * over_step(deep, further, sigma * step);
                    sky_before = deep;
                } else
                    sky_before = 0;
                source +=
                    kept(tint.sample(trilinear, from).rgb, s.look.x) * sigma *
                    (l.rgb / l.a + dim_light +
                     from_lamps(u, s, lamps, seen.sample(trilinear, uvw), depth, more, sigma * step, p, -d / stretch));
                before = depth;
            }
            inside = sigma > 0;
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

// For `gather_all`. The light a step of its walk through body `k` sends to the eye, per meter of smoke, as in `gather`.
// `thick`: what all bodies hide in this step. `lit`, six textures to a body: light without the first four lamps, how
// much of each is seen, all smoke in the body's box, how much of it hides each lamp, light from sky and ground, and the
// way it comes from.
typedef array<texture3d<float>, 6 * BODIES> Lit;
struct Walk {
    bool inside;
    float4 before;
    float sky_before;
};
static float3 sent_on(constant Uniforms &u, constant Smoke &s, constant Lamp *lamps, thread const Lit &lit, uint k,
                      float3 uvw, float3 p, float3 d, float dt, float thick, float4 l, float3 tint, thread Walk &w) {
    texture3d<float> gas = lit[6 * k + 2], shade = lit[6 * k + 3];
    float3 back = d * (0.5f * dt), dim_light = 0;
    float4 depth = to_lamps(u, s, lamps, gas, shade, uvw, p);
    float4 more =
        w.inside ? depth - w.before : 2 * (depth - to_lamps(u, s, lamps, gas, shade, uvw - back * s.inv.xyz, p - back));
    float4 far_light = lit[6 * k + 4].sample(trilinear, uvw);
    float sky_now = 0;
    if (far_light.a > 1e-3 && max3(far_light.r, far_light.g, far_light.b) > 1e-9f) {
        float4 way = lit[6 * k + 5].sample(trilinear, uvw) / far_light.a;
        way.xyz /= max(length(way.xyz), 1e-6f);
        sky_now = way.w * close_by(s, gas, uvw, way.xyz);
        float further = w.inside ? sky_now - w.sky_before
                                 : 2 * (sky_now - way.w * close_by(s, gas, uvw - back * s.inv.xyz, way.xyz));
        dim_light = far_light.rgb / far_light.a * over_step(sky_now, further, thick);
    }
    w.before = depth;
    w.sky_before = sky_now;
    return kept(tint, s.look.x) *
           (l.rgb / l.a + dim_light +
            from_lamps(u, s, lamps, lit[6 * k + 1].sample(trilinear, uvw), depth, more, thick, p, -normalize(d)));
}
