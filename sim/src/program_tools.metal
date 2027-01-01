// ---- Tools any program may use.
static float hash(int3 c, int k) {
    uint h = uint(c.x) * 0x8da6b343u ^ uint(c.y) * 0xd8163841u ^ uint(c.z) * 0xcb1ab31fu ^ uint(k) * 0x9e3779b9u;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return float(h >> 8) / 8388608.0 - 1.0;
}
// Random number in 0..1 for speck `i`; `k` picks an unrelated one, and each birth `when` gives new ones.
static float chance(uint i, int k, float when = 0) { return 0.5 + 0.5 * hash(int3(int(i), int(when * 240), 7), k); }
// Gravity, and drag that pulls a speck toward the speed of the air in `seconds`. Engine moves it by its speed
// afterwards.
static void fall(thread Bit &b, float3 air, float dt, float seconds) {
    b.v = air + (b.v - air) * exp(-dt / seconds) - float3(0, 0, 9.81 * dt);
}
// The same for thrown grit and clods, whose drag grows with the square of their speed relative to the air: big ones
// outrun small ones and draw a streak out. `reach`: meters over which one slows to a third; for earth about 4000 times
// its radius.
static void hurl(thread Bit &b, float3 air, float dt, float reach) {
    float3 v = b.v - air;
    b.v = air + v / (1 + length(v) * dt / reach) - float3(0, 0, 9.81 * dt);
}
// Where to shed specks from: a random break or impact of this step, likelier the larger it is, with the speed of the
// piece. About `rate` specks leave each square meter torn open. False when this speck should wait.
static bool debris(uint i, float rate, Point at, thread float3 &p, thread float3 &v) {
    if (engine_events == nullptr || engine_events[0].p.x < 1) return false;
    uint n = uint(engine_events[0].p.x);
    float total = engine_events[0].p.y;
    if (chance(i, 41, at.time) >= rate * total * at.dt / engine_events[0].p.z) return false;
    float x = chance(i, 42, at.time) * total;
    uint a = 1, b = n;
    while (a < b) {
        uint m = (a + b) / 2;
        if (engine_events[m].p.w < x)
            a = m + 1;
        else
            b = m;
    }
    p = engine_events[a].p.xyz +
        (float3(chance(i, 43, at.time), chance(i, 44, at.time), chance(i, 45, at.time)) - 0.5) * engine_events[a].v.w;
    v = engine_events[a].v.xyz;
    return true;
}
// Smooth noise in -1..1 with features about one meter wide; `k` picks an unrelated field.
// One filtered read of a block of random numbers does the work of eight hashes. It repeats every 128 features.
static float4 engine_noise(float3 p, int k) {
    constexpr sampler blend(coord::normalized, filter::linear, address::repeat);
    float3 c = floor(p), f = p - c;
    return engine_random.sample(
        blend, (c + f * f * (3 - 2 * f) + 0.5 + float3(uint3(k * 37, k * 71, k * 113) & 127)) / 128, level(0));
}
static float noise(float3 p, int k = 0) { return engine_noise(p, k >> 2)[k & 3]; }
// The same, changing over time; t counts independent patterns.
static float noise(float3 p, float t, int k) {
    float i = floor(t), f = t - i;
    return mix(noise(p, k + int(i) * 131), noise(p, k + int(i + 1) * 131), f * f * (3 - 2 * f));
}
// Restless stirring, largest swirls `size` meters wide. Add P.strength * dt * turbulence(...) to velocity.
static float3 turbulence(float3 p, float time, float size) {
    float3 sum = 0;
    for (int o = 0; o < 3; o++) {
        float s = float(1 << o), t = time * 4 * s, i = floor(t), f = t - i;
        float3 q = p * s / size;
        sum += mix(engine_noise(q, o * 7 + int(i) * 33), engine_noise(q, o * 7 + int(i + 1) * 33), f * f * (3 - 2 * f))
                   .xyz;
    }
    return sum;
}
// 1 at the center or axis, 0 at the edge and beyond.
static float ball(float3 p, float3 at, float r) { return saturate(1 - length_squared(p - at) / (r * r)); }
static float tube(float3 p, float3 a, float3 b, float r) {
    float3 d = b - a;
    return ball(p, a + d * saturate(dot(p - a, d) / dot(d, d)), r);
}
// 1 inside a box, falling to 0 over `soft` meters outside it.
static float block(float3 p, float3 lo, float3 hi, float soft) {
    return saturate(1 - length(p - clamp(p, lo, hi)) / soft);
}
// 1 between frames a and b, with ramps of `soft` frames.
static float between(float frame, float a, float b, float soft = 1) {
    return saturate((frame - a) / soft + 1) * saturate((b - frame) / soft);
}
// A ragged cluster of balls that rearranges every other frame.
static float clumps(float3 p, float3 at, float r, int count, int seed, float frame) {
    if (distance(p, at) > 2.0 * r) return 0;
    float best = 0;
    int beat = int(floor(frame / 2));
    for (int i = 0; i < count; i++) {
        int3 id = int3(i, beat, seed);
        float3 c = at + 0.85 * r * float3(hash(id, 1), hash(id, 2), hash(id, 3));
        best = max(best, ball(p, c, r * (0.25 + 0.2 * abs(hash(id, 4)))));
    }
    return best;
}
// Burn fuel at a steady rate: makes heat and smoke, and swells.
static void burn(thread Gas &g, float dt, float seconds, float heat, float smoke, float growth) {
    float used = min(dt / seconds, min(g.flame, 1.0f));
    g.flame = min(g.flame, 1.0f) - used;
    g.heat += heat * used * seconds;
    g.smoke += smoke * used * seconds;
    g.expand += growth * used * seconds / dt;
}
// Color of fire: dull red at 0.1, orange at 0.4, yellow-white from 0.85.
static float3 fire_color(float f) {
    if (f < 0.12) return mix(float3(0), float3(0.25, 0.015, 0), f / 0.12);
    if (f < 0.4) return mix(float3(0.25, 0.015, 0), float3(1, 0.16, 0.015), (f - 0.12) / 0.28);
    return mix(float3(1, 0.16, 0.015), float3(1, 0.62, 0.22), saturate((f - 0.4) / 0.45));
}
// ---- Fire by its physics: a sheet where fuel meets air, as bright as it is hot.
// In this kind of fire `flame`, `smoke` and `dye` are shares of the gas: fuel not yet burnt, soot, and gas already
// burnt. What is left over is air. The motion pass sees no dye, so there burnt gas passes for air.
static float air_in(Gas g) { return saturate(1 - g.flame - g.smoke - g.dye); }
// How hard it burns, 0 to 1 where fuel and air are even. Use it as the density of flame in look(): thin, and dark
// inside.
static float burning(Gas g) { return 2 * min(max(g.flame, 0.0f), air_in(g)); }
// Burn where fuel meets air. `seconds`: how long a good mix lasts; `heat`: what a full share of fuel adds; `soot`:
// share of the fuel that turns to soot where air is short, and is burnt off again where there is plenty; `growth`: how
// many times its volume the burnt gas swells.
static void burn_in_air(thread Gas &g, float dt, float seconds, float heat, float soot, float growth) {
    float air = air_in(g), used = min(max(g.flame, 0.0f), air) * (1 - exp(-dt / seconds));
    float rich = saturate((g.flame - air) / max(g.flame + air, 1e-4f)), made = used * soot * rich;
    float gone = g.smoke * air * saturate(g.heat) * (1 - exp(-dt / seconds));
    g.flame -= used;
    g.smoke += made - gone;
    g.dye += used - made + gone;
    g.heat += heat * (used * (1 - 0.6 * rich) + gone);
    g.expand += growth * used / dt;
}
// Cool as bright gas does, by the fourth power: the hottest fades first and dull red lingers. `seconds` is for heat 1.
static void cool(thread Gas &g, float dt, float seconds) {
    float h = max(g.heat, 0.0f);
    g.heat = h / pow(1 + 3 * h * h * h * dt / seconds, 1.0f / 3);
}
// Light of anything glowing at `kelvin`, by Planck's law, as a camera set for daylight sees it; green is 1 at 2300 K.
// The same as `glow` for sparks in render/src/lib.rs. Brightness runs away with heat (1300 K: 0.0002, 1500 K: 0.002,
// 1800 K: 0.04) while the hue hardly moves: orange, yellow and white come from exposure. So use one multiplier for all
// fire in a shot.
static float3 blackbody(float kelvin) {
    const float3 wave = 14388 / float3(0.605, 0.545, 0.465);
    return (exp(wave / 5500) - 1) / (exp(min(wave / max(kelvin, 1.0f), 80.0f)) - 1) * 801.5;
}
