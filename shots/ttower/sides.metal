/*{
  "min": [-44, -4, 0], "size": [96, 40, 36], "open": [true, true, true, true, false, true],
  "cell": 0.125, "ratio": 4, "steps": 4, "curl": 0.15, "wisps": 0, "churn": 1, "dusty": 0.25, "mix": 0, "settle": 7.0, "spread": 0.05, "marks": true,
  "smoke_color": [0.80, 0.74, 0.66], "forward": 0.2, "bits": 20000,
  "controls": {"start": 5.2, "power": 1.0, "lift": 8.0, "feed": 1.15, "wind": 1.6, "shards": 1.0}
}*/
// What the charges on the four legs leave beside the tower: soot, jets of dust shot out sideways, and two curtains of grey dust that fall from
// the cuts to the ground behind the containers. `flame` marks soot; dye is how pale the dust is: the thin ends of the jets turn white.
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
    g.dye += fresh * saturate(0.35 + 0.5 * noise(at.p * 0.8, at.time * 5, 9) + 0.6 * noise(at.p * 1.9, at.time * 9, 11));
}

// Debris shot out sideways leaves dust along its way: where stream `i` has got to `age` seconds after its start.
static float3 stream(int i, bool left, float age) {
    float a = 0.5 + 0.5 * hash(int3(i, left, 3), 1), b = hash(int3(i, left, 3), 2), c = hash(int3(i, left, 3), 4);
    float far = (left ? 21 : 16) * (i == 0 ? 1.0 : 0.35 + 0.6 * a) * (1 - exp(-age / (left ? 0.24 : 0.34))) + 2.0 * age;
    float3 from = left ? float3(-12.6, 9.2, 18.7) : float3(16.2, 9.2, 19.0);
    // Some of it goes inward, to the core: short, for the core's own dust stands in the way.
    if (i > 5) { far *= left ? 0.42 : 0.5; return from + float3(left ? 1.2 : -1.2, -1.5, -0.6) + far * normalize(float3(left ? 1 : -1, 0.10 * c - 0.15, 0.10 * b)); }
    return from + far * normalize(float3(left ? -1 : 1, 0.12 * c, (i == 0 ? -0.02 : 0.11 * b + 0.03)));
}
static float jets(float3 p, float t, thread float3 &v, float reach) {
    float most = 0;
    p += 0.9 * float3(noise(p * 0.7, 61), noise(p * 0.7, 62), noise(p * 0.7, 63)) + 0.6 * float3(noise(p * 1.7, 64), noise(p * 1.7, 65), noise(p * 1.7, 66)) + 0.3 * float3(noise(p * 4.0, 67), noise(p * 4.0, 68), noise(p * 4.0, 69));
    for (int k = 0; k < 2; k++) { bool left = k == 0; float age = t - (left ? 0.17 : 0.25);
        if (age < 0 || age > 0.9) continue;
        for (int i = 0; i < 9; i++) {
            float3 a = stream(i, left, max(age - 0.012, 0.0)), b = stream(i, left, age);
            float x = tube(p, a, b + (b - a) * 0.2, reach * (1.15 + 0.6 * age) * mix(1.5, 0.3, saturate(distance(a, left ? LEG_L : LEG_R) / (left ? 19.0 : 15.0)))) * exp(-age / 0.13) * (1 - age / 0.9);
            if (x > most) { most = x; v = (b - a) / 0.012; }
        } }
    return most;
}

// The same all around a cut leg: thin fingers of soot, soon stopped.
static float spikes(float3 p, float t, thread float3 &v) {
    p += 0.55 * float3(noise(p * 1.4, 71), noise(p * 1.4, 72), noise(p * 1.4, 73)) + 0.3 * float3(noise(p * 3.7, 74), noise(p * 3.7, 75), noise(p * 3.7, 76));
    float most = 0;
    for (int k = 0; k < 2; k++) { float3 from = k == 0 ? LEG_L : LEG_R;
        if (distance(p, from) > 9 || t > 0.45) continue;
        for (int i = 0; i < 18; i++) {
            float3 d = normalize(float3(hash(int3(i, k, 9), 1), 0.8 * hash(int3(i, k, 9), 2) - 0.25, hash(int3(i, k, 9), 3) + 0.7));
            float far = 4.0 + 2.0 * hash(int3(i, k, 9), 4), e0 = 1 - exp(-max(t - 0.012, 0.0) / 0.07), e1 = 1 - exp(-t / 0.07);
            float3 a = from + d * far * e0, b = from + d * far * e1;
            float x = tube(p, a, b + (b - a) * 0.2, 0.5 + 0.35 * (1 + hash(int3(i, k, 9), 5)) + 1.8 * t) * (1 - t / 0.45);
            if (x > most) { most = x; v = (b - a) / 0.012; }
        } }
    return most;
}

// Where the next gulp of dust comes from, -1 to 1 each way: it moves on about three times a second.
static float3 gulp(float t, int k) { return clamp(1.8 * float3(noise(float3(t * 2.7, k * 7.0, 0.5), 111), noise(float3(t * 2.7, k * 7.0, 3.5), 112), noise(float3(t * 2.7, k * 7.0, 6.5), 113)), -1.0, 1.0); }

// The jet on the right was fine white dust. It hangs as a tongue over the roof of the hall, billows out of itself and drifts on, past the light mast, to the end.
static void tongue(thread Gas &g, Point at, float t, float feed, float power) {
    if (at.p.x < 26 || t < 0.6) return;
    for (int i = 0; i < 4; i++) {
        float3 from = float3(31.0 + 3.6 * i, 13.0, 13.6 + 0.8 * hash(int3(i, 5, 1), 1));
        burst(g, at, Burst{from + gulp(0.8 * t, 30 + i) * float3(2.0, 1.0, 1.0), 1.7f - 0.1f * i, 0.6 + 0.45 * i, 7.0, 0.12f * feed, 1.2f * feed, 0.0, 0.0}, t, power);
    }
}

void react(thread Gas &g, Point at, constant Params &P) {
    float t = at.time - (P.start - 1) / 24;
    if (t >= 0 && t < 8.6) {
        const Burst all[] = {
            {LEG_L, 1.0, 0.00, 0.10, 50, 20, 1.0, 1.5}, {LEG_R, 1.1, 0.00, 0.10, 50, 20, 1.0, 1.5},
            // Never for long in one place: a still source swells as one round ball, and hangs down as a column.
            {float3(20.0, 13.0, 21.0) + gulp(t, 0) * float3(2.8, 1.0, 1.8), 3.2, 0.45, 3.0, 1.4 * P.feed, 6 * P.feed, 0.6, 0.6}, {float3(24.0, 12.5, 18.0) + gulp(t, 1) * float3(2.8, 1.5, 2.2), 3.0, 0.60, 3.2, 1.0 * P.feed, 6 * P.feed, 0.1, 0.2},
            {float3(20.5, 13.0, 14.0) + gulp(t, 2) * float3(3.0, 1.5, 3.2), 3.2, 1.10, 6.4, 0.3 * P.feed, 5 * P.feed, 0.0, 0.0}, {float3(25.0, 13.0, 14.5) + gulp(t, 3) * float3(2.6, 1.5, 2.8), 2.8, 1.40, 6.0, 0.3 * P.feed, 4 * P.feed, 0.0, 0.0},
            {float3(-14.5, 13.5, 20.5) + gulp(t, 4) * float3(2.6, 1.0, 1.8), 3.2, 0.45, 4.5, 1.3 * P.feed, 3.4 * P.feed, 0.6, 0.5}, {float3(-19.0, 13.0, 18.0) + gulp(t, 5) * float3(2.6, 1.5, 2.0), 3.0, 0.60, 4.5, 0.9 * P.feed, 3 * P.feed, 0.1, 0.1}, {float3(-16.5, 14.0, 13.5) + gulp(t, 6) * float3(2.6, 1.5, 3.0), 3.0, 1.10, 4.5, 0.3 * P.feed, 2.2 * P.feed, 0.1, 0.0},
            // What the thrown pieces shed on their way hangs where they flew.
            {float3(-20.5, 12.5, 18.4), 2.8, 0.45, 5.0, 0.55 * P.feed, 2.2 * P.feed, 0.0, 0.0}, {float3(-25.5, 13.0, 19.0), 2.6, 0.55, 4.8, 0.45 * P.feed, 2.0 * P.feed, 0.0, 0.0}, {float3(-29.5, 13.0, 19.3), 2.6, 0.75, 4.2, 0.18 * P.feed, 1.8 * P.feed, 0.0, 0.0},
            {float3(27.0, 12.0, 17.6), 2.8, 0.45, 4.6, 0.5 * P.feed, 2.0 * P.feed, 0.0, 0.0}, {float3(31.0, 13.0, 17.9), 2.7, 0.70, 4.0, 0.2 * P.feed, 1.6 * P.feed, 0.0, 0.0}};
        for (int i = 0; i < 14; i++) burst(g, at, all[i], t, P.power);
        tongue(g, at, t, P.feed, P.power);
        float3 w; float spike = t < 0.45 ? spikes(at.p, t, w) : 0;
        if (spike > 0) { float f = spike * 44 * at.dt; g.smoke += f; g.flame += f * 0.95; g.dye += f * saturate(0.5 + 0.8 * noise(at.p * 1.3, at.time * 9, 14)); g.expand += 5 * spike; }
        float3 v; float jet = jets(at.p, t, v, 1.0);
        if (jet > 0) { float f = jet * 80 * at.dt * max(0.3, 1 + 0.5 * noise(at.p * 0.5, at.time * 6, 31) + 0.4 * noise(at.p * 1.6, at.time * 8, 32)); g.smoke += f; g.flame += f * (0.05 + 0.35 * smoothstep(9.0, 2.0, min(distance(at.p, LEG_L), distance(at.p, LEG_R))) + 0.25 * saturate(noise(at.p * 0.9, 33))); g.dye += f * saturate(0.8 + 0.3 * noise(at.p * 1.5, at.time * 9, 12)); g.expand += 35 * jet; }
    }
    float keep = exp(-0.02 * at.dt);
    g.smoke *= keep; g.dye *= keep; g.flame *= keep;
    g.heat *= exp(-1.6 * at.dt);
    // The jets are thin from the start and are spread out by the air.
    { float left = exp(-mix(0.32, 0.18, smoothstep(1.5, 3.0, t)) * smoothstep(0.4, 0.8, g.dye / max(g.smoke, 1e-5)) * smoothstep(0.8, 1.5, t) * at.dt); g.smoke *= left; g.dye *= left; g.flame *= left; }
    // Only coarse grains fall out of the hanging clouds: a thin curtain, which lands and is gone.
    { float left = exp(-0.12 * smoothstep(11.0, 4.0, at.p.z) * smoothstep(0.8, 1.6, t) * at.dt); g.smoke *= left; g.dye *= left; g.flame *= left; }
    float soot = saturate(g.flame / max(g.smoke, 1e-5));
    g.flame *= exp(-(0.10 + 1.3 * smoothstep(0.08, 0.3, t) * smoothstep(1.5, 0.8, t)) * at.dt);
    // Soot is torn up and gone within a second and a half; the dust stays.
    if (t > 0.35) { float left = exp(-1.9 * soot * exp(-1.2 * t) * at.dt); g.smoke *= left; g.dye *= left; g.flame *= left; }
}

// A blast does not swell evenly: it goes out in fingers.
static void fingers(thread float3 &v, float3 p, float3 from, float r, float speed, float fine, int k, float share) {
    float3 d = p - from; float far = length(d);
    if (far > r || far < 0.2) return;
    d /= far; float n = noise(d * fine + 7, k) + 0.4 * noise(d * fine * 2.3, k + 1);
    v += (d * speed * smoothstep(0.05, 0.6, n) - v) * share * smoothstep(0.0, 0.3, n) * saturate(2 - 2 * far / r);
}

void push(thread float3 &v, Gas g, Point at, constant Params &P) {
    v.z += (P.lift * min(g.heat, 1.5) - 1.3 * exp(-max(0.0, g.age - 0.3) / 1.2) * saturate(1 - 1.5 * g.flame / max(g.smoke, 1e-5)) * smoothstep(0.35, 0.8, at.time - (P.start - 1) / 24) * min(g.smoke, 1.5)) * at.dt;
    float t = at.time - (P.start - 1) / 24;
    if (t >= 0 && t < 1.2) {
        float share = 1 - exp(-at.dt * 40);
        float3 u; float jet = jets(at.p, t, u, 1.2);
        if (t < 0.5) { float3 w; float s = spikes(at.p, t, w); if (s > 0) v += (0.45 * w - v) * share * saturate(2 * s); }
        if (jet > 0) v += (0.35 * u - v) * share * saturate(2 * jet);
    }
    float fast = min(length(v) / 5.0, 1.6);
    v += at.dt * min(g.smoke * 2, 1.0) * fast * (16 * turbulence(at.p, at.time, 10.0) + 9 * turbulence(at.p, at.time, 4.0) + 18 * saturate(2 * g.flame) * exp(-max(t, 0.0) * 2.5) * turbulence(at.p, at.time, 1.6) + smoothstep(1.6, 0.3, g.smoke) * (30 * turbulence(at.p, at.time, 3.0) + 20 * turbulence(at.p, at.time, 1.2)));
    if (v.z > 0) v.z /= 1 + v.z * at.dt / 12;
    // A light wind to the right, stronger higher up. It takes the air along, not only the dust.
    float w1 = P.wind * smoothstep(3.0, 14.0, at.p.z) * smoothstep(0.5, 2.0, t);
    v.x += (w1 - v.x) * 0.8 * smoothstep(0.5, 2.0, t) * at.dt; v.y -= v.y * 0.5 * smoothstep(0.5, 2.0, t) * at.dt;
}

void look(thread Look &l, Gas g, Point at, constant Params &P) {
    float pale = saturate(g.dye / max(g.smoke, 1e-5)), soot = saturate(g.flame / max(g.smoke, 1e-5));
    float now = at.time - (P.start - 1) / 24, old = smoothstep(0.5, 2.5, now);
    l.density = 1.5 * g.smoke * mix(2.6, 0.55, old) * mix(1.0, smoothstep(0.0, 1.2, g.smoke), 0.55 * (1 - old));
    // What fell from the cuts is grey brown, what the jets carried out is tan.
    float3 dust = mix(mix(float3(0.73, 0.70, 0.66), float3(0.76, 0.74, 0.715), smoothstep(6.0, 18.0, at.p.z)), mix(float3(0.84, 0.785, 0.725), float3(0.66, 0.635, 0.605), smoothstep(1.0, 3.0, now)), smoothstep(0.35, 0.65, pale));
    float3 grey = mix(mix(float3(0.38, 0.378, 0.376), float3(0.60, 0.59, 0.575), old), float3(0.69, 0.68, 0.67), smoothstep(0.1, 0.8, pale));
    l.color = mix(dust, grey, mix(sqrt(soot), smoothstep(0.25, 0.9, soot), smoothstep(0.2, 0.9, now)));
    l.color = mix(l.color, float3(0.81, 0.815, 0.81), max(smoothstep(0.45, 0.75, pale), smoothstep(28.0, 31.0, at.p.x) * smoothstep(0.8, 2.0, now)) * smoothstep(22.0, 29.0, at.p.x) * smoothstep(0.3, 1.5, now));
    // The cloud on the right is concrete with soot in it: grey, dark on top, browner below. It stays apart from the tan of the core to the end.
    l.color = mix(l.color, mix(float3(0.62, 0.575, 0.52), float3(0.575, 0.575, 0.57), smoothstep(10.0, 22.0, at.p.z)) * mix(0.9, 1.2, smoothstep(0.1, 0.7, pale)), 0.85 * old * smoothstep(12.0, 16.0, at.p.x) * smoothstep(31.0, 27.0, at.p.x));
    // Thin and pale, it hangs in torn patches.
    l.density *= mix(1.0, 0.9 * smoothstep(0.02, 0.35, g.smoke), old * smoothstep(26.0, 31.0, at.p.x));
    // Left of the tower it is thinner, and brown below like that on the right.
    { float left = smoothstep(-11.0, -14.0, at.p.x); l.density *= mix(1.0, 0.55 * smoothstep(0.02, 0.5, g.smoke), old * left); l.color = mix(l.color, float3(0.70, 0.655, 0.60), 0.6 * old * left * smoothstep(19.0, 11.0, at.p.z)); }
    // The flash: gone in a frame.
    float flash = 1 - saturate((at.frame - P.start) / 1.4);
    float torch = max(ball(at.p, LEG_L + float3(0.2, -0.6, 1.9), 1.5), ball(at.p, LEG_R + float3(0.2, -0.6, 1.9), 1.7)) * saturate(0.6 + 1.2 * noise(at.p * 1.6, 78));
    l.glow = flash > 0 && torch > 0 ? float3(1.5, 0.42, 0.10) * 0.65 * flash * torch : flash > 0 ? fire_color(saturate(g.heat * 1.4 - 0.4)) * 12 * flash * saturate(soot * 2) * saturate(3 * noise(at.p * 1.2, 77)) : float3(0);
}

bool shed(thread Bit &b, uint i, Point at, constant Params &P) {
    float t = at.time - (P.start - 1) / 24;
    if (t < 0 || t > 0.12 || chance(i, 40, at.time) > 0.0005 * P.shards) return false;
    float3 c = chance(i, 1) < 0.5 ? LEG_L : LEG_R;
    float3 d = normalize(float3(chance(i, 2), chance(i, 3), chance(i, 4)) - float3(0.5, 0.75, 0.42));
    float r = chance(i, 5);
    b.p = c + d * 1.2; b.v = d * (6 + 26 * chance(i, 6) * chance(i, 7)); b.size = 0.02 + 0.08 * pow(r, 7.0);
    b.color = float3(0.05, 0.045, 0.04); b.life = 5;
    return true;
}
void fly(thread Bit &b, float3 air, Point at, constant Params &P) {
    hurl(b, air, at.dt, 2500 * b.size);
    if (b.p.z < b.size && b.v.z < 0) { b.p.z = b.size; b.v *= float3(0.4, 0.4, -0.2); }
}
