/*{
  "min": [-30, -44, 0], "size": [64, 62, 44], "open": [true, true, true, true, false, true],
  "cell": 0.125, "ratio": 4, "steps": 4, "curl": 0.15, "wisps": 0, "churn": 1, "dusty": 0.3, "mix": 0, "settle": 1.7, "spread": 0.05, "marks": true,
  "smoke_color": [0.80, 0.74, 0.66], "forward": 0.2, "bits": 80000, "falling": 60000, "load": 0.05, "follow": {"nest": "/Set/Look/Sticks.0/rides", "crown": "/Set/Look/CoreBody.1/rides", "belly": "/Set/Look/CoreBody.3/rides"},
  "controls": {"start": 5.2, "power": 1.0, "heavy": 1.2, "slope": 1.5, "lift": 8.0, "feed": 1.15, "crown_top": 37.4, "belly_top": 29.7, "struck": 0.006, "strewn": 2.0, "veil": 3.6, "shards": 1.0}
}*/
// T-Tower: charges cut the four legs and the core at half height. Dye is lighter and darker streaks; `flame` marks sooty smoke;
// heat carries smoke up and then fades. Seconds count from the blast.
constant float3 CORE_L = float3(-1.9, 6.4, 19.6), CORE_R = float3(4.3, 6.4, 19.4);
constant int LUMPS = 26;
constant float3 LEG_L = float3(-12.0, 9.5, 19.0), LEG_R = float3(15.7, 9.5, 19.4);

struct Burst { float3 at; float r, first, lasts, gas, smoke, soot, heat; };

static void burst(thread Gas &g, Point at, Burst b, float t, float power) {
    float age = t - b.first; if (age < 0 || age > b.lasts) return;
    // A source that lasts is dust sinking out of the cloud: it starts small and high, inside it, and grows downward.
    bool grows = b.lasts > 1, sinks = grows && b.at.z < 16;
    float grown = grows ? smoothstep(0.0, 1.3, age) : 1.0;
    float many = 0.4 * noise(at.p * 0.25, at.time * 2, 21) + 0.35 * noise(at.p * 0.6, at.time * 3, 22) + 0.3 * noise(at.p * 1.4, at.time * 5, 24) + 0.25 * noise(at.p * 3.0, at.time * 8, 25);
    float rag = 1 + 0.5 * many;
    float in = saturate(ball(at.p, b.at + float3(0, 0, (sinks ? 4.5 : 0.0) * (1 - grown)), b.r * rag * (0.45 + 0.55 * grown)) * 2.0);
    if (in <= 0) return;
    float fade = 1 - age / b.lasts; fade *= fade * (0.25 + 0.75 * grown);
    float lumps = max(0.2, 1 + many);
    g.expand += in * b.gas * fade * lumps * power;
    // Let out until the air holds as much as such dust can: the same amount whatever the cells.
    float fresh = in * b.smoke * (0.25 + 0.75 * fade) * at.dt * max(0.15, lumps) * saturate(1 - g.smoke / 5);
    g.smoke += fresh; g.flame += fresh * b.soot; g.heat += in * b.heat * fade * at.dt;
    // Dust let out for long comes to the surface mixed: no new streaks on an old cloud.
    g.dye += fresh * saturate(0.5 + (grows ? 0.35 : 1.0) * (0.9 * noise(at.p * 0.8, at.time * 5, 9) + 0.6 * noise(at.p * 1.9, at.time * 9, 11)));
}

// Where the next gulp of dust comes from, -1 to 1 each way: it moves on about three times a second.
static float3 gulp(float t, int k) { return clamp(1.8 * float3(noise(float3(t * 2.7, k * 7.0, 0.5), 111), noise(float3(t * 2.7, k * 7.0, 3.5), 112), noise(float3(t * 2.7, k * 7.0, 6.5), 113)), -1.0, 1.0); }

// How fast a piece falls that hung at height `top`.
static float falling(float z, float top) { return sqrt(19.6 * max(0.0, top - z - 1.0)) * smoothstep(3.0, 8.0, z); }
// The core is caked with dust and crumbles as it comes down: it leaves a trail as wide as itself, the thicker the faster it goes.
static void shaken(thread Gas &g, Point at, float3 from, float top, float r, float power) {
    float fast = falling(from.z, top); if (fast <= 0 || distance(at.p, from) > 1.8 * r) return;
    float many = 0.5 * noise(at.p * 0.3, at.time * 2, 101) + 0.4 * noise(at.p * 0.8, at.time * 3, 102) + 0.3 * noise(at.p * 1.9, at.time * 5, 103);
    float in = saturate(2 * ball(at.p, from, r * (1 + 0.5 * many))) * power; if (in <= 0) return;
    float fresh = in * 0.22 * fast * at.dt * max(0.2, 1 + many);
    // High up it is old grime off the steel, dark grey; it is lost in the tan within a second or two.
    g.flame += 0.3 * fresh * smoothstep(26.0, 33.0, at.p.z);
    g.smoke += fresh; g.dye += fresh * saturate(0.5 + 0.7 * noise(at.p * 0.8, at.time * 5, 104)); g.expand += in * 0.05 * fast * max(0.2, 1 + many);
}

// Seconds count from the flash. Each charge drives out lumps of dust, every one with its own way, size and reach, fast at first and
// then ever slower: where lump `i` of the core burst `k` has got to.
static float gone(float t) { return t < 0 ? 0.0 : 1.6 * (1 - exp(-t / 0.05)) + 4.9 * (1 - exp(-t / 0.7)) + 1.2 * smoothstep(0.4, 1.8, t); }
// The charges in the back row blow out over the front ones, a moment later, and mostly up: a third mass that closes the crease between the two from above.
constant float3 CORE_B = float3(1.1, 5.2, 19.6); constant float LATE = 0.17;
static float3 lump(int i, int k, thread float &size) {
    float z = 1 - 2 * (i + 0.5) / LUMPS, a = i * 2.39996 + 0.9 * hash(int3(i, k, 5), 1) + k;
    float3 d = float3(sqrt(1 - z * z) * cos(a), sqrt(1 - z * z) * sin(a), z) + 0.35 * float3(hash(int3(i, k, 5), 2), hash(int3(i, k, 5), 3), hash(int3(i, k, 5), 4));
    // One in nine is a big one: a burst is a large globe or two with small ones about it.
    bool big = hash(int3(i, k, 7), 1) > 0.78;
    size = big ? 1.8 : 0.60 + 0.95 * pow(0.5 + 0.5 * hash(int3(i, k, 5), 5), 2.0);
    // One that comes straight at the camera shows as a round disc, however rough it is: those are small.
    size *= 1 - 0.45 * smoothstep(0.45, 0.9, -normalize(d).y);
    // Outward there is room, the other burst and the tower are in the way of the rest.
    return normalize(d) * (k == 2 ? float3(0.55, 0.8, 0.40) : float3(1.0, 0.9, d.z > 0 ? 0.45 : 1.1)) * (big ? 0.98 : 0.80 + 0.26 * hash(int3(i, k, 5), 6)) * (d.y > 0.3 ? 0.7 : 1.0);
}
// How deep in a lump, 0 to 1, which way it goes, and how far out along it this is.
static float lumps(float3 p, float t, float dt, thread float3 &v, thread float &out) {
    float most = 0;
    float3 bent = p + 0.62 * float3(noise(p * 0.8, 81), noise(p * 0.8, 82), noise(p * 0.8, 83)) + 0.55 * float3(noise(p * 2.1, 84), noise(p * 2.1, 85), noise(p * 2.1, 86)) + 0.30 * float3(noise(p * 4.6, 87), noise(p * 4.6, 88), noise(p * 4.6, 89));
    for (int k = 0; k < 3; k++) { float3 from = k == 0 ? CORE_L : k == 1 ? CORE_R : CORE_B; float late = k == 2 ? LATE : 0; if (t < late) continue; float reach = k == 2 ? 0.74 : 1.0, g0 = reach * gone(t - late - dt), g1 = reach * gone(t - late);
        if (distance(p, from) > g1 + 3) continue;
        for (int i = 0; i < LUMPS; i++) {
            float size; float3 d = lump(i, k, size); if (k < 2 ? d.x * (k == 0 ? 1 : -1) > 0.45 : d.z < 0.05) continue; float far = (0.80 + 0.36 * hash(int3(i, k, 6), 1)) * (1 - 0.16 * abs(d.z)) * (1 - 0.35 * smoothstep(0.5, 1.0, -d.y)); float3 a = from + d * max(g0 * far - 0.5, 0.0), b = from + d * g1 * far;
            float x = tube(bent, a, b, size * (0.48 + 0.69 * g1 / 4));
            if (x > most) { most = x; v = d * (g1 - g0) / dt; out = saturate(dot(p - from, d) / max(g1, 0.1)); }
        } }
    return most;
}

// The heaviest of it is down at three seconds: one billow after another strikes the road and stands before the containers.
static void landing(thread Gas &g, Point at, float t, float feed, float power) {
    if (at.p.z > 16 || at.p.y > 2 || t < 1.7) return;
    for (int i = 0; i < 3; i++) {
        float3 from = i == 0 ? float3(-2.0, -5.0, 6.5) : i == 1 ? float3(-5.0, -6.5, 3.5) : float3(3.5, -6.0, 4.0);
        burst(g, at, Burst{from + gulp(0.8 * t, 18 + i) * float3(3.8, 1.8, 2.4), 3.0, 1.7 + 0.4 * i, 3.4, 0.6f * feed, 6 * feed, 0.0, 0.0}, t, power);
    }
}

// Where the crossbeam has come down in front of the containers it blows up the dust that lies there, and more is pressed out from under the core: it stands before the wreck.
static void blown(thread Gas &g, Point at, float t, float feed, float power) {
    if (at.p.x < 3 || at.p.y > -12 || at.p.z > 9 || t < 6.2) return;
    float up = smoothstep(6.2, 7.3, t);
    for (int i = 0; i < 3; i++) {
        float3 from = i == 0 ? float3(12.5, -27.0, 2.0) : i == 1 ? float3(9.0, -26.0, 2.5) : float3(14.6, -26.0, 1.2);
        burst(g, at, Burst{from + gulp(0.8 * t, 40 + i) * float3(1.8, 1.8, 1.0) - float3(0, 0, 4.5 * (1 - smoothstep(0.0, 1.3, t - 6.2))), i == 2 ? 2.6f : 3.4f, 6.2, 3.2, 0.15f * feed * up, 4.5f * feed * up, 0.0, 0.0}, t, power);
    }
}

// The ground before the tower: how much what strikes it here throws up, 0 to 1. Thick in front of the containers, in patches; it thins out toward the camera.
static float2 strewn(float3 p, float t) {
    float reach = mix(24.0, 40.0, smoothstep(1.8, 4.0, t)), wide = mix(11.0, 14.0, smoothstep(2.0, 5.0, t));
    float n = 0.5 + 0.7 * noise(float3(p.xy * float2(0.28, 0.16), t * 0.8), 121) + 0.6 * noise(float3(p.xy * float2(0.8, 0.5), t * 1.5), 122) + 0.4 * noise(float3(p.xy * 2.0, t * 2.5), 123);
    float x = smoothstep(1.0, 0.35, abs(p.x - 1.0 + 0.10 * p.y) / wide + 0.35 * noise(float3(p.xy * 0.3, 7), 124)) * smoothstep(1.0, 0.2, (-p.y - 1.5) / reach + 0.35 * noise(float3(p.xy * 0.35, 3), 125)) * smoothstep(-2.4, -3.2, p.y);
    return float2(x * saturate(1.6 * n - 0.25), 0.25 + 1.1 * saturate(n));
}

void react(thread Gas &g, Point at, constant Params &P) {
    float t = at.time - (P.start - 1) / 24;
    if (t >= 0 && t < 8.6) {
        const Burst all[] = {
            // The cut core goes on pouring dust, up its face and down in front of the base.
            // It lets go here and there, never for long in one place: from one still source the cloud would swell as a round ball toward the camera.
            {float3(1.4, 5.0, 22.0) + gulp(t, 0) * float3(2.6, 1.0, 2.0), 3.9, 0.45, 3.3, 2.4 * P.feed, 7 * P.feed, 0.0, 1.6}, {float3(1.6, 4.0, 16.5) + gulp(t, 1) * float3(3.4, 1.2, 2.6), 3.8, 0.80, 3.2, 1.3 * P.feed, 7 * P.feed, 0.0, 0.2},
            {float3(1.5, 4.5, 19.0) + gulp(t, 2) * float3(3.8, 1.2, 3.0), 3.4, 0.90, 3.0, 1.6 * P.feed, 6 * P.feed, 0.0, 0.5},
            // The front of the burst sinks as it cools and comes down before the base and the containers.
            {float3(1.6, -5.5, 15.0) + gulp(0.7 * t, 15) * float3(2.6, 1.5, 2.5), 4.6, 1.30, 3.4, 0.5 * P.feed, 6 * P.feed, 0.0, 0.0}, {float3(3.0, -7.0, 10.0) + gulp(0.7 * t, 16) * float3(3.0, 1.5, 2.5), 4.4, 2.00, 3.0, 0.4 * P.feed, 5 * P.feed, 0.0, 0.0},
            // What crumbles off later, inside the cloud and out of sight, keeps it thick.
            {float3(1.2, 1.5, 12.0) + gulp(0.5 * t, 3) * float3(5.0, 1.2, 2.5), 5.6, 1.20, 5.4, 0.45 * P.feed, 5.5 * P.feed, 0.0, 0.0}, {float3(-1.0, -1.5, 7.5) + gulp(0.5 * t, 4) * float3(4.5, 1.5, 1.5), 6.4, 2.00, 6.6, 0.5 * P.feed, 3.5 * P.feed, 0.0, 0.0}, {float3(0.8, -3.0, 14.5) + gulp(0.5 * t, 5) * float3(6.0, 2.0, 3.0), 5.8, 3.30, 5.4, 0.45 * P.feed, 6 * P.feed, 0.0, 0.0},
            // Before the tower comes down on it the cloud has rolled out to the front, over all its width.
            {float3(-3.5, -7.5, 13.0) + gulp(0.5 * t, 6) * float3(3.5, 2.0, 2.5), 6.0, 4.20, 4.4, 0.45 * P.feed, 6 * P.feed, 0.0, 0.0}, {float3(5.5, -8.0, 12.5) + gulp(0.5 * t, 7) * float3(3.5, 2.0, 2.5), 6.0, 4.35, 4.4, 0.45 * P.feed, 6 * P.feed, 0.0, 0.0}, {float3(1.0, -9.5, 15.5) + gulp(0.5 * t, 8) * float3(4.5, 2.0, 2.0), 5.6, 4.70, 4.0, 0.45 * P.feed, 6 * P.feed, 0.0, 0.0},
            // The block under the tower is open between its struts: the dust that fills it comes out left and right, too.
            {float3(-7.5, 0.5, 15.5), 5.4, 2.90, 4.5, 0.35 * P.feed, 5 * P.feed, 0.0, 0.0}, {float3(9.5, 0.5, 16.5), 5.4, 2.40, 6.0, 0.24 * P.feed, 4 * P.feed, 0.0, 0.0},
            // What has come down in front of the containers rolls on over the road and the grass, low and pale.
            {float3(1.0, -8.0, 5.0) + gulp(0.7 * t, 10) * float3(5.0, 2.0, 2.0), 5.5, 3.60, 5.2, 0.0, 1.0 * P.feed, 0.0, 0.0}, {float3(-6.0, -11.0, 4.5) + gulp(0.7 * t, 11) * float3(3.5, 2.0, 1.5), 5.0, 3.90, 4.9, 0.0, 1.0 * P.feed, 0.0, 0.0}, {float3(8.0, -11.0, 4.5) + gulp(0.7 * t, 12) * float3(3.5, 2.0, 1.5), 5.0, 4.20, 4.6, 0.0, 1.0 * P.feed, 0.0, 0.0},
            // The core sweeps up dust with its front as it comes forward and down: seen from the camera it stands before the steel, not behind it.
            {float3(P.crown_x, P.crown_y - 5.5, P.crown_z - 4.0), 5.6, 4.40, 2.6, 0.5 * P.feed, 6 * P.feed, 0.0, 0.4}, {float3(P.crown_x + 0.8, P.crown_y - 6.0, P.crown_z + 0.5), 4.2, 4.90, 2.1, 0.3 * P.feed, 3 * P.feed, 0.0, 0.5},
            // Air rushes in behind it from both sides and carries the dust up the middle.
            {float3(1.4, -5.0, 25.0), 5.5, 5.60, 1.8, 0.8 * P.feed, 4.5 * P.feed, 0.0, 0.7},
            // The steel presses the air under it out to the front, and dust with it.
            {float3(-5.0, -14.0, 9.0) + gulp(0.7 * t, 13) * float3(3.0, 2.0, 2.0), 6.5, 5.20, 3.4, 0.15 * P.feed, 3.0 * P.feed, 0.0, 0.0}, {float3(5.0, -14.0, 9.0) + gulp(0.7 * t, 14) * float3(3.0, 2.0, 2.0), 6.5, 5.30, 3.3, 0.15 * P.feed, 3.0 * P.feed, 0.0, 0.0},
            // As it tips over, the core grinds down on its stump.
            {float3(1.4, 0.5, 21.5), 6.2, 3.40, 6.2, 0.6 * P.feed, 5 * P.feed, 0.0, 0.2}, {float3(1.0, -3.0, 21.0) + gulp(0.5 * t, 9) * float3(3.0, 2.0, 2.0), 6.0, 4.50, 3.1, 0.8 * P.feed, 6 * P.feed, 0.0, 0.9},
            // Its weight comes down on the block, and what fills the block is driven out at both ends.
            {float3(10.0, -4.0, 14.5) + gulp(0.7 * t, 17) * float3(2.5, 1.5, 2.5), 5.6, 5.70, 4.0, 0.1 * P.feed, 4 * P.feed, 0.0, 0.0}, {float3(-10.5, -5.0, 13.5), 6.6, 5.70, 4.0, 0.5 * P.feed, 5 * P.feed, 0.0, 0.0},
            // The air that the falling tower presses ahead of it carries dust along, in front of the steel.
            {float3(P.crown_x - 5, P.crown_y - 8, P.crown_z - 4), 7.0, 6.15, 2.6, 1.1 * P.feed, 5 * P.feed, 0.0, 0.0}, {float3(P.crown_x - 7, P.crown_y - 14, P.crown_z - 6), 8.5, 6.30, 2.6, 2.6 * P.feed, 7 * P.feed, 0.0, 0.0},
            {float3(P.crown_x + 2, P.crown_y - 14, P.crown_z - 7), 7.0, 6.40, 2.4, 2.4 * P.feed, 7 * P.feed, 0.0, 0.0}, {float3(P.crown_x + 8, P.crown_y - 13, P.crown_z - 4), 7.0, 5.90, 1.6, 2.4 * P.feed, 6 * P.feed, 0.0, 0.0}};
        for (int i = 0; i < 29; i++) burst(g, at, all[i], t, P.power);
        landing(g, at, t, P.feed, P.power); blown(g, at, t, P.feed, P.power);
        // From two seconds on the coarse of the burst, broken concrete and dirt, comes down on the road before the containers. Each piece throws up dust, which lies there as a low sheet.
        if (t > 1.75 && at.p.z < 2.5 && at.p.y < -2) { float2 s = strewn(at.p, t); float f = P.strewn * s.x * smoothstep(s.y, 0.3 * s.y, at.p.z) * smoothstep(1.75, 2.1, t) * (0.25 + 0.75 * smoothstep(5.5, 3.6, t)) * at.dt * saturate(1 - g.smoke / 0.25); g.smoke += f; g.dye += 0.45 * f; }
        // In their wake, so above them, and on the side toward which they tip.
        shaken(g, at, float3(P.crown_x, P.crown_y - 2.5, P.crown_z + 3), P.crown_top + 3, 7.2, P.power * mix(0.12, 1.0, smoothstep(5.5, 6.2, t))); shaken(g, at, float3(P.belly_x, P.belly_y - 1.5, P.belly_z + 1.5), P.belly_top + 1.5, 5.6, P.power);
        // The curtain of grains that rains out of the cloud before the face of the tower: in threads.
        if (t > 1.35 && t < 4.2 && at.p.y > 4.2 && at.p.y < 5.9 && at.p.z < 15) { float low = 15 - 17 * smoothstep(1.35, 2.1, t); float f = P.veil * smoothstep(low - 1.5, low + 1.5, at.p.z) * smoothstep(8.5, 5.5, abs(at.p.x - 2.6)) * saturate(0.8 + 0.6 * noise(float3(at.p.x * 0.5, at.p.y, at.p.z * 0.15 + 1.2 * t), 126) + 0.3 * noise(float3(at.p.x * 1.4, at.p.y, at.p.z * 0.3 + 3 * t), 127)) * smoothstep(4.2, 3.0, t) * at.dt * saturate(1 - g.smoke / 1.0); g.smoke += f; g.dye += 0.4 * f; }
        if (t < 1.0) {
            float3 u; float out, x = lumps(at.p + float3(0, 0, 1.6 * t * t), t, at.dt, u, out) * smoothstep(1.0, 0.1, t);
            // Bright dust on the heads of the lumps, darker in the creases and deeper in.
            if (x > 0) { float f = saturate(2 * x) * (t < 0.03 ? 130 : 46) * at.dt * saturate(1 - g.smoke / 5); g.smoke += f; float seam = smoothstep(1.4, 0.3, abs(at.p.x - 1.5)) * smoothstep(21.5, 19.0, at.p.z), low = smoothstep(19.3, 17.2, at.p.z); g.dye += f * saturate(0.05 + 0.75 * out * saturate(4 * x) + 0.6 * noise(at.p * 1.1, 9) + 0.5 * noise(at.p * 2.6, 10) - 0.9 * max(seam, 0.4 * low)); g.flame += f * saturate(0.55 * smoothstep(0.06, 0.02, t) + 0.12 * max(seam, low)); g.heat += 1.2 * x * smoothstep(0.5, 0.15, t) * at.dt; g.expand += 9 * x; }
        }
        // Grey smoke bursts through the sheet all along it, before the dust.
        if (t < 0.03) { float3 q = (at.p - float3(1.5, 5.0, 19.3)) / float3(4.3, 2.0, 2.2); float x = 0.6 * saturate(2.2 - 2.2 * length(q) + 0.9 * noise(at.p * 1.0, 33) + 0.7 * noise(at.p * 2.6, 34)); float f = 60 * x * at.dt * saturate(1 - g.smoke / 5); g.smoke += f; g.flame += 0.5 * f; g.dye += f * saturate(0.5 + 0.8 * noise(at.p * 2.2, 35) + 0.6 * noise(at.p * 5.0, 36)); }
    }
    // However hard the blow, a surface gives up its dust at a certain rate, and air holds only so much of it: one blow of 156 MJ must not fill the box in one frame.
    float hit = min(P.struck * at.hit, 2.0) * at.dt * max(0.0, 1 + 2 * noise(at.p * 0.6, at.time * 2, 3)) * saturate(1 - g.smoke / 2.0);
    g.smoke += hit; g.dye += 0.5 * hit;
    // What gets down to the ground stays there, bit by bit.
    float keep = exp(-(0.02 + 0.45 * smoothstep(4.0, 0.5, at.p.z)) * at.dt);
    g.smoke *= keep; g.dye *= keep; g.flame *= keep;
    g.heat *= exp(-(1.1 + 1.2 * smoothstep(1.6, 2.6, t)) * at.dt);
    // High up the column has drawn in so much air that it is spread thin: what stands behind shows through.
    { float top = smoothstep(24.0, 32.0, at.p.z) * smoothstep(1.8, 3.4, t), left = exp(-(0.6 + 0.5 * smoothstep(5.0, 6.5, t)) * top * at.dt); g.smoke *= left; g.dye *= left; g.flame *= left; }
    // The two bursts push each other aside: air stays between them.
    { float gap = (1 + 4 * smoothstep(0.16, 0.08, t)) * max(smoothstep(0.24, 0.12, t), smoothstep(21.6, 20.0, at.p.z + 0.8 * noise(at.p * 0.7, 92))) * smoothstep(1.1, 0.1, abs(at.p.x - 1.5 + 0.7 * noise(at.p * 0.6, 91))) * smoothstep(0.03, 0.08, t) * smoothstep(0.26, 0.12, t); float left = exp(-6 * gap * at.dt); g.smoke *= left; g.flame *= left; g.dye *= left * exp(-30 * gap * at.dt); }
    // Within a second the pale heads and the dark creases of the burst mix to one even tan.
    { float even = 2.0 * smoothstep(0.38, 0.55, t) * smoothstep(1.9, 1.0, t); g.dye += (0.57 * g.smoke - g.dye) * (1 - exp(-even * at.dt)); }
    // Hot gas and air drawn in keep the whole cloud swelling for a second and a half.
    if (t > 0.38 && t < 2.2) g.expand += 0.35 * smoothstep(0.38, 0.6, t) * smoothstep(2.2, 1.0, t) * min(g.smoke, 1.0) * saturate(1.5 * ball(at.p, float3(1.5, 2.5, 18.0), 10));
    // The smoke of the charges is soon lost in the dust of the core.
    g.flame *= exp(-(28 * smoothstep(0.02, 0.08, t) * smoothstep(3.0, 2.0, t) + 0.5) * at.dt);
}

// A blast does not swell evenly: it goes out in fingers.
static void fingers(thread float3 &v, float3 p, float3 from, float r, float speed, float fine, int k, float share) {
    float3 d = p - from; float far = length(d);
    if (far > r || far < 0.2) return;
    d /= far; float n = noise(d * fine + 7, k) + 0.4 * noise(d * fine * 2.3, k + 1);
    v += (d * speed * smoothstep(0.05, 0.6, n) - v) * share * smoothstep(0.0, 0.3, n) * saturate(2 - 2 * far / r);
}

void push(thread float3 &v, Gas g, Point at, constant Params &P) {
    // Fresh dust is full of coarse grains and sinks. They fall out within seconds; what is left hangs in the air, and nothing runs along the ground.
    v.z += (P.lift * min(g.heat, 1.5) - P.heavy * mix(exp(-max(0.0, g.age - 0.4) / 1.2) * 0.4, 1.0, smoothstep(3.0, 1.6, at.time - (P.start - 1) / 24)) * mix(1.0, 0.2, smoothstep(15.0, 22.0, at.p.z)) * max(0.0, min(g.smoke, 2.0) - 0.4 * g.flame)) * at.dt;
    float t = at.time - (P.start - 1) / 24;
    if (t >= 0 && t < 1.2) {
        float share = 1 - exp(-at.dt * 40);
        { float3 o; float out, x = lumps(at.p, t, at.dt, o, out); if (x > 0) v += (min(1.0, 30 / max(length(o), 1.0)) * o - v) * share * saturate(2 * x) * smoothstep(1.2, 0.5, t); }
    }
    // What rises draws in air, and is slowed by it: soon for a small finger, later for the whole cloud.
    if (v.z > 0) v.z /= 1 + v.z * at.dt / mix(20.0, mix(7.0, 5.0, smoothstep(3.5, 4.8, t)), smoothstep(0.8, 1.8, t) * smoothstep(22.0, 28.0, at.p.z));
    { float side = length(v.xy); v.xy /= 1 + side * at.dt / mix(20.0, 5.0, max(smoothstep(2.0, 5.0, at.p.z), smoothstep(4.0, 12.0, at.p.x))) * smoothstep(0.7, 1.5, t); }
    // What reaches the ground flows on in a flat layer, which draws in little air, down the slope of the grass: toward the front and a little left.
    v.xy += float2(-0.4, -1.0) * P.slope * min(g.smoke * 2, 1.0) * smoothstep(5.0, 1.5, at.p.z) * smoothstep(3.0, -1.0, at.p.y) * smoothstep(16.0, 6.0, at.p.x) * smoothstep(1.5, 2.5, t) * at.dt;
    v += at.dt * min(g.smoke * 4, 1.0) * smoothstep(22.0, 27.0, at.p.z) * smoothstep(2.5, 4.0, t) * 12 * turbulence(at.p, at.time, 5.0) * float3(1.0, 1.0, 0.4);
    // The column over the core draws air in from all sides, which holds it together.
    float neck = smoothstep(19.0, 24.0, at.p.z) * smoothstep(1.8, 2.8, t) * smoothstep(13.0, 8.0, abs(at.p.x - 1.4)) * min(g.smoke * 2, 1.0);
    v.x -= max(mix(1.4, 0.3, smoothstep(3.0, 4.5, t)), 3.0 * smoothstep(5.7, 6.2, t) * smoothstep(8.0, 7.2, t)) * neck * (at.p.x - 1.4) * at.dt; v.x *= exp(-0.8 * neck * at.dt);
    if (t > 0 && t < 0.45) v.x += sign(at.p.x - 1.5) * 30 * exp(-3 * t) * smoothstep(1.6, 0.2, abs(at.p.x - 1.5)) * min(g.smoke, 1.0) * ball(at.p, float3(1.5, 4, 19.5), 7) * at.dt;
    // The burst throws the dust toward the open side, here more and there less, and not for long: one round push that lasts rolls the cloud up into a ring that faces the camera.
    if (t > 0.1) v.y -= 13 * exp(-t * 1.7) * max(0.0, 1 + 1.6 * noise(float3(at.p.x * 0.28, 0.5, at.p.z * 0.28), t * 1.5, 95)) * min(g.smoke, 1.0) * ball(at.p, float3(1.6, 3, 19), 9) * at.dt;
    float fast = min(length(v) / 5.0, 1.6);
    v += at.dt * min(g.smoke * 2, 1.0) * fast * (16 * turbulence(at.p, at.time, 10.0) + 9 * turbulence(at.p, at.time, 4.0) + 18 * saturate(2 * g.flame) * exp(-max(t, 0.0) * 2.5) * turbulence(at.p, at.time, 1.6) + smoothstep(1.6, 0.3, g.smoke) * (8 * turbulence(at.p, at.time, 3.0) + 6 * turbulence(at.p, at.time, 1.0)));
    // What is left of the push keeps billows a few meters wide turning until the fall.
    v += at.dt * min(g.smoke * 2, 1.0) * smoothstep(1.0, 2.2, t) * smoothstep(6.4, 5.0, t) * (2.5 * turbulence(at.p, at.time, 2.2) + 3 * turbulence(at.p, at.time, 4.5));
    // The charges leave the air in the cloud churning: it breaks the smooth heads of the burst into smaller ones while they swell.
    v += at.dt * min(g.smoke * 2, 1.0) * smoothstep(0.3, 0.6, t) * smoothstep(3.2, 1.8, t) * mix(1.0, 0.3, smoothstep(0.8, 1.4, t)) * (14 * turbulence(at.p, at.time, 1.2) + 14 * turbulence(at.p, at.time, 2.6));
    // The core takes the air around it along on its way down, and the cloud with it.
    { float3 p = float3(P.belly_x, P.belly_y, P.belly_z); float fast = falling(p.z, P.belly_top), x = saturate(2 * ball(at.p, p, 5.0)); if (fast > 3 && x > 0) v += (0.4 * fast * float3(0, -0.5, -0.85) - v) * x * (1 - exp(-3 * at.dt)); }
    // What rises draws in air from both sides below: the cloud grows up, not out. By 3.5 s it has cooled and spreads.
    v.x -= 0.9 * smoothstep(0.7, 1.2, t) * smoothstep(3.8, 2.8, t) * smoothstep(9.0, 13.0, at.p.z) * smoothstep(3.0, 9.0, abs(at.p.x - 2.6)) * min(g.smoke * 2, 1.0) * (at.p.x - 2.6) * at.dt;
    // Still air slows what drifts.
    v.xy -= v.xy * 0.12 * smoothstep(1.5, 3.0, t) * at.dt;
}

void look(thread Look &l, Gas g, Point at, constant Params &P) {
    float streak = saturate(g.dye / max(g.smoke, 1e-5)), soot = saturate(g.flame / max(g.smoke, 1e-5));
    // As the coarse grains fall out, what stays up is finer: thinner and paler.
    float now = at.time - (P.start - 1) / 24, age = max(smoothstep(0.2, 1.6, g.age), smoothstep(0.9, 1.8, now)), pale = smoothstep(2.4, 4.4, now);
    // From the fall on the cloud thins into haze.
    float haze = smoothstep(5.0, 7.4, now);
    // Fresh dust has a hard edge. Old dust fades out into haze.
    float late = max(smoothstep(1.5, 4.0, g.age), haze);
    float edge = mix(smoothstep(0.0, 1.0, g.smoke * (0.35 + 1.3 * streak)), saturate(g.smoke * (0.5 + 0.6 * streak)), age);
    l.density = (1.35 - 0.15 * age) * g.smoke * mix(1.0, smoothstep(0.0, 1.2, g.smoke), 0.55 - 0.4 * late) * 1.15;
    l.density *= mix(2.6, 1.0, max(smoothstep(0.2, 1.2, g.age), smoothstep(0.7, 1.4, now))) * mix(1.0, 0.16, haze);
    // The skirt on the ground is thin.
    l.density *= mix(mix(0.05, 0.9, smoothstep(1.7, 2.3, now)), 1.0, smoothstep(0.0, 1.2 + 3.2 * saturate(0.5 + 0.9 * noise(float3(at.p.xy * 0.22, at.time * 0.35), 71) + 0.5 * noise(float3(at.p.xy * 0.7, at.time * 0.6), 72)), at.p.z));
    // Toward the camera the sheet on the road runs out in tongues.
    l.density *= mix(1.0, smoothstep(-42.0, -24.0, at.p.y + 9 * noise(float3(at.p.xy * 0.16, at.time * 0.2), 76) + 5 * noise(float3(at.p.xy * 0.45, at.time * 0.4), 78)), smoothstep(7.0, 2.0, at.p.z));
    // Fresh, it is the red brown of the core's old concrete and rust.
    float3 tan = mix(float3(0.585, 0.512, 0.448), float3(0.92, 0.847, 0.774), smoothstep(0.0, 0.75, streak));
    tan = mix(tan, mix(mix(mix(float3(0.830, 0.757, 0.687), float3(0.900, 0.843, 0.782), pale), mix(float3(0.965, 0.895, 0.825), float3(0.975, 0.912, 0.832), pale), smoothstep(0.2, 0.75, streak)), float3(0.88, 0.827, 0.758), haze), age);
    // Under the falling beam the preview gives thick dust too little of the light that comes in low from the front: by hand, against the film.
    tan = mix(tan, float3(0.985, 0.925, 0.855), 0.85 * smoothstep(16.0, 7.0, at.p.z) * smoothstep(4.9, 5.8, now) * smoothstep(7.5, 6.8, now));
    tan *= 1 - 0.05 * smoothstep(4.5, 7.5, at.time - (P.start - 1) / 24);
    // Low down there is more coarse, brown dust, and less light.
    tan *= mix(float3(0.98, 0.965, 0.95), float3(1), smoothstep(1.0, 20.0, at.p.z));
    // Near the ground, once it has rolled out, the finest is left: pale and nearly grey.
    tan = mix(tan, float3(0.90, 0.85, 0.79), 0.6 * smoothstep(8.0, 1.0, at.p.z + 3 * noise(float3(at.p.xy * 0.25, at.time * 0.3), 75)) * smoothstep(2.6, 4.6, now) * (1 - 0.85 * smoothstep(6.8, 7.8, now)));
    // Between that and the lit upper half lies the brown of the coarse grains, in the shade of what hangs above.
    { float high = at.p.z + 5 * noise(float3(at.p.xy * 0.15, at.p.z * 0.1 - at.time * 0.2), 73) + 2.5 * noise(float3(at.p.xy * 0.4, at.p.z * 0.3), 74);
      tan *= mix(float3(1), float3(0.93, 0.915, 0.90), smoothstep(1.0, 7.0, high) * smoothstep(17.0, 8.0, high) * smoothstep(2.6, 4.2, now) * smoothstep(6.4, 5.0, now)); }
    tan = mix(tan, float3(0.80, 0.762, 0.715), 0.6 * haze);
    // The coarse, brown grains fall out first: where the cloud has thinned out only the finest hangs, which is grey like the sky.
    tan = mix(tan, float3(0.72, 0.725, 0.718), 0.9 * max(0.35 * smoothstep(0.7, 0.1, g.smoke) * smoothstep(3.6, 5.4, now), 0.8 * smoothstep(23.0, 30.0, at.p.z) * smoothstep(5.6, 6.8, now)));
    // What was thrown up off the road is wet earth and grit as well as concrete: greyer than the cloud, and in its shade.
    tan *= mix(float3(1), float3(0.76, 0.755, 0.75), smoothstep(3.0, 1.0, at.p.z) * smoothstep(2.6, 3.4, now) * smoothstep(6.6, 5.4, now));
    // Before the face of the tower, under the cloud, hangs a brown curtain of coarse grains in the shade.
    { float veil = smoothstep(15.5, 12.0, at.p.z + 2.5 * noise(float3(at.p.xy * 0.4, at.time * 0.5), 79)) * smoothstep(3.4, 4.4, at.p.y) * smoothstep(1.4, 1.9, now) * smoothstep(4.6, 3.6, now) * smoothstep(7.5, 5.0, abs(at.p.x - 2.6 + 2 * noise(at.p * 0.5, 80))); tan *= mix(float3(1), float3(0.52, 0.49, 0.475), veil); l.density *= 1 + veil; }
    float3 grey = mix(mix(float3(0.38, 0.378, 0.376), float3(0.56, 0.553, 0.545), smoothstep(0.5, 1.6, now)), float3(0.69, 0.68, 0.67), smoothstep(0.1, 0.8, streak));
    l.color = mix(tan, grey, sqrt(soot));
    // The flash: gone in a frame.
    float flash = 1 - saturate((at.frame - P.start) / 1.4);
    float torch = max(ball(at.p, LEG_L + float3(0.2, -0.6, 1.9), 1.5), ball(at.p, LEG_R + float3(0.2, -0.6, 1.9), 1.7)) * saturate(0.6 + 1.2 * noise(at.p * 1.6, 78));
    l.glow = flash > 0 && torch > 0 ? float3(1.5, 0.42, 0.10) * 0.65 * flash * torch : flash > 0 ? fire_color(saturate(g.heat * 1.4 - 0.4)) * 12 * flash * saturate(soot * 2) * saturate(3 * noise(at.p * 1.2, 77)) : float3(0);
}

// The coarse grains rain out of the hanging cloud from a second after the blast on, and draw threads of dust down to the ground.
Loss lose(Parent w, Point at, constant Params &P) {
    float t = at.time - (P.start - 1) / 24;
    if (w.kind != SMOKE || t < 0.9 || t > 4.5) return Loss{0, 0, 0, 0, 0};
    float rate = 0.14 * smoothstep(0.9, 1.5, t) * smoothstep(4.5, 3.0, t) * smoothstep(24.0, 18.0, at.p.z);
    return Loss{0, rate * w.holds, 0.002, 25, w.dye};
}

bool shed(thread Bit &b, uint i, Point at, constant Params &P) {
    float t = at.time - (P.start - 1) / 24;
    // A bird's nest on the crossbeam is left in the air when the steel drops from under it. The air rushing past takes it apart: sticks and dirt, the
    // more the faster it falls. Small ones are soon carried by the air and stay behind.
    float fell = max(0.0, 47.3 - P.nest_z - 3.0);
    if (i % 40 == 3 && fell > 0 && P.nest_z > 4) {
        if (chance(i, 41, at.time) > 0.035 * P.shards * sqrt(fell) * smoothstep(0.35, 0.75, 0.5 + noise(float3(at.time * 7, 3, 5), 49)) * at.dt) return false;
        b.p = float3(P.nest_x, P.nest_y, P.nest_z) + float3(1.1, 1.1, 0.7) * (float3(chance(i, 42), chance(i, 43), chance(i, 44)) - 0.5);
        b.v = float3(0, 0, -sqrt(19.6 * fell) * (0.55 + 0.4 * chance(i, 50))) + 4.0 * (float3(chance(i, 45), chance(i, 46), chance(i, 47)) - 0.5);
        b.size = 0.004 + 0.07 * pow(chance(i, 48), 7.0); b.color = float3(0.05, 0.043, 0.036); b.life = 6;
        return true;
    }
    // Grit rains out of the underside of the core cloud.
    if (t > 1.1 && t < 4.5 && i % 2 == 0) {
        if (chance(i, 41, at.time) > 0.012 * P.shards) return false;
        b.p = float3(1.6 + 13 * (chance(i, 42) - 0.5), -2 + 7 * (chance(i, 43) - 0.5), 9 + 6 * chance(i, 44));
        b.v = float3(3 * (chance(i, 45) - 0.5), -1 - 2 * chance(i, 48), -5 - 8 * chance(i, 46)); b.size = 0.006 + 0.03 * pow(chance(i, 47), 4.0);
        b.color = i % 6 == 0 ? float3(0.31, 0.27, 0.23) * 0.6 : float3(0.42, 0.35, 0.29); b.life = 4;
        return true;
    }
    // Broken concrete from the face of the core, most the size of a fist, thrown toward the open side. It comes out of the underside of the burst, falls in front
    // of the base and lands on the road from two seconds on.
    if (i % 48 == 5) {
        if (t < 0.35 || t > 0.95 || chance(i, 40, at.time) > 0.015 * P.shards) return false;
        float kind = chance(i, 62), gone = t + 0.1 * chance(i, 63);
        b.p = float3(1.5, 5.0 - 5.0 * gone, 18.5 - 4.9 * gone * gone) + float3(10.0, 3.0, 4.0) * (float3(chance(i, 52), chance(i, 53), chance(i, 54)) - 0.5);
        b.v = float3((kind > 0.5 ? 16 : 7) * (chance(i, 55) - 0.5) * (0.4 + chance(i, 56)), -3 - 13 * chance(i, 57), -9.8 * gone + 3 * (chance(i, 58) - 0.5));
        b.size = 0.022 + 0.09 * pow(chance(i, 59), 4.0); b.life = 8;
        b.color = chance(i, 61) < 0.12 ? float3(0.16, 0.14, 0.12) : chance(i, 61) < 0.17 ? float3(0.40, 0.25, 0.16) : float3(0.42, 0.385, 0.35) * (0.6 + 0.8 * chance(i, 60));
        return true;
    }
    // The sheet hung over the core is torn to shreds.
    if (t >= 0 && t < 0.022 && i % 240 == 1) {
        b.p = float3(1.5, 4.6, 19.7) + float3(8.6, 0.8, 3.6) * (float3(chance(i, 2), chance(i, 3), chance(i, 4)) - 0.5);
        b.v = (b.p - float3(1.5, 7.0, 19.6)) * float3(9, 9, 11) * (0.6 + 1.4 * chance(i, 6)) + 5 * (float3(chance(i, 8), chance(i, 9), chance(i, 10)) - 0.5);
        b.size = 0.015 + 0.05 * pow(chance(i, 5), 3.0); b.color = float3(0.05 + 0.30 * chance(i, 11) * chance(i, 12)); b.life = 2.5; return true;
    }
    if (t < 0 || t > 0.12 || chance(i, 40, at.time) > 0.0006 * P.shards) return false;
    float3 c = chance(i, 1) < 0.5 ? CORE_L : CORE_R;
    // What a charge breaks loose leaves in a few bundles, each its own way and speed, ahead of the dust or so slow that the dust swallows it.
    uint j = 900001 + uint(13 * chance(i, 13) * chance(i, 14)) + (c.x > 0 ? 40 : 0);
    float3 way = normalize(float3(chance(j, 2), chance(j, 3), chance(j, 4)) - float3(0.5, 0.75, 0.42)), stray = float3(chance(i, 2), chance(i, 3), chance(i, 4)) - 0.5;
    float3 d = normalize(way + 0.55 * stray); float r = chance(i, 5);
    b.p = c + d * 0.8; b.v = d * (chance(j, 5) < 0.7 ? 16 + 20 * chance(j, 6) : 3.0) * (0.6 + 0.7 * chance(i, 6)); b.size = 0.008 + 0.075 * pow(r, 7.0);
    b.color = float3(0.05, 0.045, 0.04); b.life = 5;
    return true;
}
void fly(thread Bit &b, float3 air, Point at, constant Params &P) {
    hurl(b, air, at.dt, 2500 * b.size);
    if (b.color.x > 0.3 && b.size < 0.022 && b.p.z > 1) { b.trail = 0.0008 * smoothstep(0.0, 0.3, b.age) * smoothstep(2.5, 1.0, b.age); b.dye = 0.4; }
    if (b.color.x < 0.051 && b.color.y < 0.044 && b.p.z > 24) b.trail = 0.0004 * smoothstep(1.2, 0.2, b.age);
    // A piece that strikes the road throws up a little dust, the bigger the more; what only rolls does not.
    if (b.p.z < b.size && b.v.z < -4 && b.size > 0.022) { b.trail = 0.2 * b.size / max(length(b.v) * at.dt, 0.01); b.dye = 0.5; }
    // What has landed on the road is lost against it a moment later.
    if (b.p.z < b.size && b.v.z < 0) { b.p.z = b.size; b.v *= float3(0.4, 0.4, -0.2); b.life = min(b.life, b.age + 0.35); }
}
