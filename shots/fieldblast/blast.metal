/*{
  "min": [-41, 135.5, 0], "size": [62, 33, 59], "open": [true, true, true, true, false, true],
  "cell": 0.113, "ratio": 3, "steps": 6, "frames": [-3, 139], "curl": 0.6, "wisps": 0, "mix": 0, "churn": 1,
  "smoke_color": [0.02, 0.02, 0.022], "forward": 0.2, "bits": 180000, "falling": 100000, "load": 0.015,
  "controls": {"x": -10.8, "y": 151.8, "swell": 2.6, "rise": 150, "cool": 7.5, "drag": 45, "thick": 2.4, "fall": 1.6, "settle": 3.5, "threads": 1.0, "veil": 1.0}
}*/
// A buried bomb: gas bursts out of the crater, throws dirt in jets that the air slows and that leave trails, and what is hot goes on rising.
// Broad jets of gas and earth. The first five are the hot gas: it breaks out of the earth 9 to 14 m up and wide at once, so that the cloud is free of the ground. The middle one is the hottest and becomes the tower.
// Then two of cold earth, the first black cone; three thin ones of warm earth, the two arms on the left and the spike on the right; and last the earth that still comes when the gas has burst: the stem.
// The gas blows away what stood there before it, so a stem thrown with the cone is gone after a second.
// AIM: direction (right, away, up) and how far the air lets it go, meters; BODY: seconds in which the air slows it, radius, smoke it leaves, heat it carries: above 0.5 hot gas, below it an arm, 0 cold earth.
constant int JETS = 11;
constant float4 AIM[11] = {float4(0.03,-0.05,1,27.5), float4(0.28,0.08,1,23.5), float4(0.52,-0.05,1,25), float4(-0.2,0.1,1,22.5), float4(0.12,-0.12,1,22), float4(-0.12,-0.1,1,19), float4(0.02,0.05,1,24), float4(-0.62,-0.12,1,33), float4(-0.42,-0.08,1,25), float4(0.52,-0.1,1,31), float4(-0.05,0,1,22)};
constant float4 BODY[11] = {float4(0.3,2.0,5.6,1.4), float4(0.3,2.0,3.6,0.95), float4(0.3,1.7,3.2,0.85), float4(0.28,1.6,2.6,1.0), float4(0.3,2.0,3.4,1.0), float4(0.28,2.4,1.4,0), float4(0.3,2.8,2.0,0), float4(0.3,1.8,1.6,0.25), float4(0.3,1.3,1.3,0.2), float4(0.3,1.1,1.5,0.2), float4(0.35,1.2,9,0)};
// Seconds after the charge when each breaks out; at 0 the first picture is taken. The earth is on its way 0.16 s before, and so is the simulation (`frames`), or the first pictures show a head without its trail.
constant float LATE[11] = {0.0, 0.05, 0.08, 0.06, 0.03, -0.16, -0.16, 0.02, 0.03, 0.08, 0.3};
// Streamers seen in the film: right and away for each meter up, speed, radius of the clods. Others are thrown at random.
constant int SEEN = 11;
constant float4 STREAM[11] = {float4(-0.50,-0.12,92,0.0103), float4(-0.60,-0.08,82,0.01), float4(-0.43,-0.1,88,0.0103), float4(-0.27,0.0,56,0.006), float4(0.01,0.02,80,0.0106), float4(0.15,0.02,80,0.0112), float4(0.6,0.1,56,0.0106), float4(0.74,-0.2,52,0.0105), float4(-0.8,-0.2,50,0.009), float4(-1.15,0.1,46,0.008), float4(-0.66,0.2,54,0.008)};
void jet(int i, thread float3 &aim, thread float &speed, thread float4 &body) { aim = normalize(AIM[i].xyz); body = BODY[i]; speed = AIM[i].w / body.x; }
// Where a jet's head is after t seconds, slowed by the air and pulled down.
float3 head(float3 from, float3 aim, float speed, float slow, float t) {
    float e = 1 - exp(-t / slow);
    return from + aim * speed * slow * e - float3(0, 0, 9.81 * slow * (t - slow * e));
}
// How much of jet i passes p in this step, and how fast it goes there.
float passing(int i, float3 p, float t, float dt, float wide, thread float3 &v, thread float4 &body) {
    t -= LATE[i]; float3 aim; float speed; jet(i, aim, speed, body);
    if (t <= 0) return 0;
    float3 from = float3(at_x, at_y, 0) + float3(aim.x, aim.y, 0) * 1.5;
    float3 a = head(from, aim, speed, body.x, max(t - dt, 0.0f)), b = head(from, aim, speed, body.x, t);
    v = (b - a) / dt;
    // Dirt jets are blunt at the root and thin out to a point, gas jets grow.
    float gone = min(length(b - from) / (speed * body.x), 1.0f);
    float r = body.y * wide * (body.w > 0.5 ? 0.75 + 0.9 * min(t, 0.5f) : 0.12 + 1.15 * (1 - gone));
    if (b.z < 0) return 0;
    return tube(p, a, b, r) * min(1.0f, length(b - a) / r + 0.03) * (body.w > 0.5 ? 1.0 : min(1.0, 2.2 * (1 - gone)));
}
void react(thread Gas &g, Point at, constant Params &P) {
    float t = at.time; at_x = P.x; at_y = P.y;
    float3 p = at.p, c = float3(P.x, P.y, 0);
    float lumps = noise(p * 0.8, t * 6, 3), fine = noise(p * 2.0, t * 9, 7);
    // Ragged heads: the place asked about wobbles, more so further from the crater.
    float3 w = p + min(p.z * 0.06, 0.9) * (0.9 * turbulence(p, 0.3, 2.4) + 0.35 * turbulence(p, 0.7, 0.9));
    if (t < 1.1) for (int i = 0; i < JETS; i++) {
        float3 v; float4 body; float k = passing(i, w, t, at.dt, 1, v, body);
        if (k <= 0) continue;
        bool hot = body.w > 0.5, arm = body.w > 0 && !hot;
        float up = smoothstep(8.5, 14.0, p.z);
        float rough = hot ? saturate(1 + 1.2 * lumps + 0.6 * fine) : saturate(1.0 + 0.9 * fine + 0.5 * lumps);
        float add = body.z * k * rough * (hot ? 1.7 * smoothstep(0.16, 0.36, t) * up * exp(-t / 0.6) : exp(-t / 0.35) * (arm ? smoothstep(7.0, 12.0, p.z) : 1.0f));
        g.smoke += add; g.heat = max(g.heat, body.w * up * smoothstep(0.1, 0.6, k * 3) * exp(-t / 0.8));
        g.dye += add * (hot ? 0.0 : arm ? 0.65 : 0.9);
        if (hot && t < 0.30) g.expand += P.swell * up * k * (1 + 0.8 * lumps);
    }
    // The crater keeps throwing earth for half a second, less and less, in a ring. It is cold and stays down: the foot.
    float2 q = (p.xy - c.xy) / 3.8; float low = 1 - smoothstep(0.5, 2.2, p.z);
    if (t < 1.2 && low > 0) {
        float ring = saturate(1.15 - dot(q, q)) * low * saturate(0.7 + 1.3 * noise(float3(p.xy * 0.9, t * 2), 21));
        float add = 14 * ring * exp(-t / 0.28) * at.dt;
        g.smoke += add; g.dye += 0.9 * add;
        if (t < 0.16) { g.expand += 8 * ring; }
    }
    float keep = min(1.0, 11.0 / max(g.smoke, 1e-6)) * exp(-0.03 * at.dt);
    g.smoke *= keep; g.dye *= keep;
    g.heat *= exp(-at.dt / P.cool);
}
// Grains drop out of thrown dirt; only its fine dust stays in the air. Soot that has cooled below the cloud goes the same way.
Loss lose(Parent w, Point at, constant Params &P) {
    float3 p = at.p, c = float3(P.x, P.y, 0); float t = at.time;
    float warm = w.heat * exp(t / P.cool), cold = (1 - smoothstep(0.12, 0.35, warm)) * smoothstep(0.9, 1.6, t) * (1 - smoothstep(14.0, 20.0, p.z));
    float share = max((0.6 + 1.6 * smoothstep(1.8, 3.2, t)) * cold, smoothstep(0.5, 0.8, w.dye) * saturate(1 - 3 * w.heat)); share = max(share, 0.06f * smoothstep(0.7, 1.4, t));
    float out = max(smoothstep(4.0, 11.0, p.z), smoothstep(6.0, 9.0, length(p.xy - c.xy)));
    share *= 1 - 0.8 * smoothstep(6.0, 9.0, length(p.xy - c.xy)) * smoothstep(9.0, 13.0, p.z);
    if (w.kind != SMOKE) return Loss{0, 0, 0, 0, 0};
    return Loss{0, P.settle * share * mix(0.1f, 0.35f, out) * smoothstep(0.4, 0.9, t) * smoothstep(0.16, 1.0, w.smoke) * w.holds, 0.003, 35, 0};
}
float at_x, at_y;
void push(thread float3 &v, Gas g, Point at, constant Params &P) {
    float t = at.time; at_x = P.x; at_y = P.y;
    if (t < 1.1) for (int i = 0; i < JETS; i++) {
        float3 u; float4 body; float k = passing(i, at.p, t, at.dt, 1.3, u, body);
        if (k > 0) v = mix(v, body.w > 0.5 ? u : (body.w > 0 ? 0.4 : 0.18) * u, 1 - exp(-P.drag * k * at.dt * (body.w > 0.5 ? 3.0 : 0.6)));
    }
    float2 q = (at.p.xy - float2(P.x, P.y)) / 3.4;
    float ring = saturate(1.1 - dot(q, q)) * (1 - smoothstep(0.5, 3.0, at.p.z));
    if (t < 0.8) v.z = mix(v.z, 42 * exp(-t / 0.35), 1 - exp(-12 * ring * at.dt));
    v.z += P.rise * g.heat * at.dt;
    // Cold dirt sinks.
    v.z -= P.fall * (1 - 0.9 * smoothstep(6.0, 9.0, length(at.p.xy - float2(P.x, P.y)))) * (1 + 1.4 * noise(float3(at.p.xy * 0.9, 0), 31)) * min(g.smoke * 2, 1.0) * saturate(1 - 4 * g.heat) * smoothstep(0.5, 1.2, t) * at.dt;
    float fast = min(length(v) / 8.0, 1.5) * min(g.smoke * 2, 1.0) * mix(1.0, 0.35, smoothstep(1.0, 3.0, t));
    v += at.dt * fast * mix(1.0, 0.5, smoothstep(0.6, 1.5, t)) * (14 * turbulence(at.p, t, 7.0) + 26 * turbulence(at.p, t, 2.6) + 40 * turbulence(at.p, t, 1.1));
    // Wind over open ground: hardly any at the foot, all of it from 40 m up.
    v.xy += (float2(3.4 * saturate(at.p.z / 40), 0) - v.xy) * 0.6 * at.dt;
}
void look(thread Look &l, Gas g, Point at, constant Params &P) {
    float dirt = saturate(g.dye / max(g.smoke, 1e-5)) * saturate(1 - 2.5 * g.heat);
    l.density = P.thick * g.smoke;
    l.density = 7 * (1 - exp(-l.density / 7));
    float late = smoothstep(0.6, 2.5, at.time);
    // Fresh soot is black; mixed with air and earth it turns to a warm dark grey.
    l.color = mix(mix(float3(0.0265, 0.0235, 0.0228), float3(0.027, 0.0225, 0.021), smoothstep(1.5, 5.0, at.time)), mix(float3(0.022, 0.019, 0.018), mix(float3(0.030, 0.0235, 0.021), float3(0.050, 0.037, 0.032), 1 - smoothstep(4.0, 9.0, at.p.z)), late), dirt) + (1 - smoothstep(0.08, 0.5, g.smoke)) * dirt * late * mix(float3(0.10, 0.080, 0.068), float3(0.10, 0.092, 0.090), smoothstep(5.0, 10.0, at.p.z));
}
// Thrown earth: clods in bunches. The slow ones of a bunch stay behind, so it draws out into a thread that thins toward its tip;
// each leaves dust on its way up, little beside the axis, or 180,000 of them fill the stem and the underside of the cloud with black. One in eight goes straight up, slowly, and falls back along the stem.
bool shed(thread Bit &b, uint i, Point at, constant Params &P) {
    float t = at.time;
    if (t > -0.09 || chance(i, 40, t) > 0.16 + step(-0.10, t)) return false;
    float which = chance(i, 1), pick = chance(i, 2), far = chance(i, 3), slim = chance(i, 4);
    float3 aim; float speed, clod; bool arm = false;
    bool stem = which > 0.88;
    if (stem) {
        float a = 6.2832 * pick, r = 0.045 * sqrt(chance(i, 5));
        aim = float3(cos(a) * r - 0.04, sin(a) * r, 1); speed = mix(22, 45, chance(i, 6)); clod = mix(0.005, 0.011, slim);
    } else if (which < 0.4) {
        float4 s = STREAM[min(int(pick * SEEN), SEEN - 1)];
        aim = float3(s.xy, 1); speed = s.z; arm = s.w < 0.0104; clod = s.w * mix(0.6, 1.1, slim);
    } else {
        uint k = uint(pick * 45) + 500; float a = float(k) * 2.399963, r = chance(k, 5), lean = 0.03 + 0.62 * pow(r, 0.8);
        aim = float3(cos(a) * lean + 0.03, sin(a) * lean, 1); speed = mix(52, 105, chance(k, 6)) * (1 - 0.35 * r);
        clod = mix(0.004, 0.011, chance(k, 7)) * mix(0.5, 1.2, slim * slim);
    }
    float3 off = float3(chance(i, 11), chance(i, 12), chance(i, 13)) - 0.5;
    aim = normalize(aim) + off * (arm ? 0.045 : 0.03);
    // Few are as fast as the first.
    b.v = aim * speed * (1 - 0.72 * pow(far, 0.6));
    b.p = float3(P.x, P.y, 0.3) + float3(aim.xy * 3.5, 0) + off * (which < 0.4 && !arm ? 0.25 : 0.6);
    b.size = clod; b.color = float3(0.006, 0.005, 0.005); b.life = (stem ? 10.0 : arm ? 6.1 : 3.0) + 2.9 * chance(i, 14);
    return true;
}
// The bunches of the wide streamers. A life above 9.5 s marks the clods of the stem.
bool wide(Bit b) { return b.life > 6 && b.life < 9.5; }
void fly(thread Bit &b, float3 air, Point at, constant Params &P) {
    hurl(b, air, at.dt, 4000 * b.size);
    // Loose earth blows off a clod at first, in puffs; later only a little dust trails behind falling grains.
    float puffs = saturate(0.85 + (wide(b) ? 1.3 : 0.5) * noise(b.p * 0.45, 0, 51) + 0.6 * noise(b.p * 1.3, 0, 52));
    // The wide arms are dark only at their upper end; their pale dust hangs lower as well.
    float high = smoothstep(17.0, 24.0, b.p.z), hangs = smoothstep(4.0, 12.0, b.p.z);
    b.trail = P.threads * (wide(b) ? 0.0003 * high : mix(0.00035, 0.002, max(smoothstep(2.0, 6.0, length(b.p.xy - float2(P.x, P.y))), smoothstep(16.0, 21.0, b.p.z)))) * puffs * exp(-b.age / (wide(b) ? 0.4 : 0.28)) * min(b.size / 0.006, 1.5)
            + P.veil * (wide(b) ? 0.0006 * hangs : 0.0) * smoothstep(5.0, 10.0, length(b.p.xy - float2(P.x, P.y))) * puffs * smoothstep(0.3, 1.0, b.age) * (1 - smoothstep(2.0, 4.5, b.age));
    // Falling back they go on losing a little: the stem, and the streaks under the cloud.
    if (!wide(b)) b.trail += P.veil * (b.life > 9.5 ? 0.0002 : 0.00006) * smoothstep(0.5, 1.0, b.age) * exp(-b.age / 3) * puffs;
    // Only the wide arms and the falling veil are pale earth; the threads are as black as the cloud.
    float side = length(b.p.xy - float2(P.x, P.y));
    b.trail *= wide(b) ? 1.0f : max(1 - smoothstep(5.0, 8.0, side), max(0.6f, smoothstep(4.0, 9.0, b.p.z)));
    b.dye = wide(b) ? 0.75 : 0.0;
    if (b.p.z < 0.05) { b.p.z = 0.05; b.v = 0; b.life = min(b.life, b.age + 0.2); }
}
