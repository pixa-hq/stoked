/*{
  "min": [-34, -19, 0], "size": [68, 38, 64], "open": [true, true, true, true, false, true],
  "cell": 0.17, "ratio": 2, "steps": 6, "curl": 0.6, "wisps": 1.0,
  "marks": true,
  "smoke_color": [0.07, 0.06, 0.05], "forward": 0.2, "bits": 180000,
  "controls": {"x": 0, "y": 0, "wind": 3.4, "swell": 3.5, "rise": 100, "cool": 7.5, "drag": 45, "thick": 3.2, "fall": 1.6, "settle": 3.5, "threads": 1.0, "veil": 1.0, "soot": 0.055}
}*/
// The charge goes off in frame 1, at `x`, `y`.
//   swell, rise    how far the hot cloud blows up, and how hard it climbs
//   cool           seconds in which it cools: longer climbs higher
//   thick          how black it is
//   soot           how much light its smoke scatters: 0.03 is tar, 0.2 grey; thrown earth stays brown
//   threads, veil  dust that flying clods leave behind, and the curtain that falls out of the cloud
//   wind           along x, m/s
// A buried bomb: gas bursts out of the crater, throws dirt in jets that the air slows and that leave trails, and what is hot goes on rising.
// Broad jets of gas and earth. AIM: direction (right, away, up) and how far the air lets it go, meters; BODY: seconds in which the air slows it, radius, smoke it leaves, heat it carries.
constant int JETS = 7;
constant float4 AIM[7] = {float4(0.06,-0.05,1,24), float4(0.36,0.08,1,20), float4(0.6,-0.05,1,19), float4(-0.2,0.1,1,17), float4(0.15,-0.12,1,20), float4(-0.3,-0.1,1,15), float4(0.04,0.05,1,17)};
constant float4 BODY[7] = {float4(0.3,1.6,7,1.15), float4(0.3,1.5,5,0.72), float4(0.3,1.3,5,0.66), float4(0.28,1.2,5,0.5), float4(0.3,1.4,5,0.7), float4(0.28,1.3,2.6,0), float4(0.3,2.5,3.5,0)};
// Seconds after the charge when each breaks out.
constant float LATE[7] = {0.0, 0.06, 0.1, 0.08, 0.04, 0, 0};
// Streamers: right and away for each meter up, speed, radius of the clods. Others are thrown at random.
constant int SEEN = 11;
constant float4 STREAM[11] = {float4(-0.47,-0.12,70,0.0103), float4(-0.52,-0.08,66,0.01), float4(-0.44,-0.1,74,0.0103), float4(-0.27,0.0,56,0.006), float4(0.01,0.02,80,0.011), float4(0.15,0.02,78,0.012), float4(0.6,0.1,56,0.0106), float4(0.74,-0.2,52,0.0105), float4(-0.8,-0.2,50,0.009), float4(-1.15,0.1,46,0.008), float4(-0.66,0.2,54,0.008)};
void jet(int i, thread float3 &aim, thread float &speed, thread float4 &body) { aim = normalize(AIM[i].xyz); body = BODY[i]; speed = AIM[i].w / body.x; }
// Where a jet's head is after t seconds, slowed by the air and pulled down.
float3 head(float3 from, float3 aim, float speed, float slow, float t) {
    float e = 1 - exp(-t / slow);
    return from + aim * speed * slow * e - float3(0, 0, 9.81 * slow * (t - slow * e));
}
// How much of jet i passes p in 1/144 s, and how fast it goes there. Not `in this step`: then the blast would hang on `steps`.
float passing(int i, float3 p, float t, float dt, float wide, thread float3 &v, thread float4 &body) {
    t -= LATE[i]; float3 aim; float speed; jet(i, aim, speed, body);
    if (t <= 0) return 0;
    float3 from = float3(at_x, at_y, 0) + float3(aim.x, aim.y, 0) * 1.5;
    float3 a = head(from, aim, speed, body.x, max(t - dt, 0.0f)), b = head(from, aim, speed, body.x, t);
    v = (b - a) / dt;
    // Dirt jets are blunt at the root and thin out to a point, gas jets grow.
    float gone = min(length(b - from) / (speed * body.x), 1.0f);
    float r = body.y * wide * (body.w > 0 ? 0.75 + 0.9 * min(t, 0.5f) : 0.12 + 1.15 * (1 - gone));
    if (b.z < 0) return 0;
    return tube(p, a, b, r) * min(1.0f, length(v) / (144 * r) + 0.03) * (body.w > 0 ? 1.0 : min(1.0, 2.2 * (1 - gone)));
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
        bool hot = body.w > 0;
        float rough = hot ? saturate(1 + 1.2 * lumps + 0.6 * fine) : saturate(1.0 + 0.9 * fine + 0.5 * lumps);
        float add = body.z * k * rough * (hot ? 1.7 * smoothstep(0.16, 0.36, t) * smoothstep(5.0, 13.0, p.z) * exp(-t / 0.6) : exp(-t / 0.35));
        add *= 144 * at.dt; g.smoke += add; g.heat = max(g.heat, body.w * smoothstep(0.1, 0.6, k * 3) * exp(-t / 0.8));
        g.dye += add * (hot ? 0.0 : 0.9);
        if (hot && t < 0.30) g.expand += P.swell * k * (1 + 0.8 * lumps);
    }
    // The crater keeps throwing earth for half a second, less and less, in a ring.
    float2 q = (p.xy - c.xy) / 4.3; float low = 1 - smoothstep(0.5, 2.2, p.z);
    if (t < 1.2 && low > 0) {
        float ring = saturate(1.15 - dot(q, q)) * low * saturate(0.7 + 1.3 * noise(float3(p.xy * 0.9, t * 2), 21));
        float add = 60 * ring * exp(-t / 0.28) * at.dt;
        g.smoke += add; g.dye += 0.9 * add;
        if (t < 0.16) { g.expand += 22 * ring; g.heat = max(g.heat, 0.5 * ring); }
    }
    // Grains drop out of thrown dirt; only its fine dust stays in the air.
    // Soot that has cooled below the cloud goes the same way.
    float warm = g.heat * exp(t / P.cool), cold = (1 - smoothstep(0.12, 0.35, warm)) * smoothstep(0.9, 1.6, t) * (1 - smoothstep(14.0, 20.0, p.z));
    float share = max(0.45 * cold, smoothstep(0.5, 0.8, g.dye / max(g.smoke, 1e-5)) * saturate(1 - 3 * g.heat));
    // The dust of the wide arms is finer and hangs on to the end.
    share *= 1 - 0.8 * smoothstep(6.0, 9.0, length(p.xy - c.xy)) * smoothstep(9.0, 13.0, p.z);
    float lost = 1 - exp(-P.settle * share * mix(0.10, 1.0, max(smoothstep(4.0, 11.0, p.z), smoothstep(6.0, 9.0, length(p.xy - c.xy)))) * smoothstep(0.4, 0.9, t) * smoothstep(0.16, 1.0, g.smoke) * at.dt);
    g.smoke -= g.smoke * lost; g.dye -= g.dye * lost;
    // What the thin threads leave is soon gone.
    float stray = (1 - smoothstep(0.02, 0.10, g.heat)) * (1 - smoothstep(0.1, 0.6, g.smoke)) * (1 - min(1.0, 2 * g.dye / max(g.smoke, 1e-5))) * smoothstep(0.5, 0.9, t) * (1 - smoothstep(1.6, 2.2, t));
    g.smoke *= exp(-2.2 * stray * at.dt);
    float keep = exp(-0.03 * at.dt);
    g.smoke *= keep; g.dye *= keep;
    g.heat *= exp(-at.dt / P.cool);
}
float at_x, at_y;
void push(thread float3 &v, Gas g, Point at, constant Params &P) {
    float t = at.time; at_x = P.x; at_y = P.y;
    if (t < 1.1) for (int i = 0; i < JETS; i++) {
        float3 u; float4 body; float k = passing(i, at.p, t, at.dt, 1.3, u, body);
        if (k > 0) v = mix(v, body.w > 0 ? u : 0.18 * u, 1 - exp(-P.drag * k * at.dt * (body.w > 0 ? 3.0 : 0.6)));
    }
    float2 q = (at.p.xy - float2(P.x, P.y)) / 3.4;
    float ring = saturate(1.1 - dot(q, q)) * (1 - smoothstep(0.5, 3.0, at.p.z));
    if (t < 0.8) v.z = mix(v.z, 42 * exp(-t / 0.35), 1 - exp(-12 * ring * at.dt));
    v.z += P.rise * g.heat * at.dt;
    // Cold dirt sinks.
    v.z -= P.fall * (1 - 0.9 * smoothstep(6.0, 9.0, length(at.p.xy - float2(P.x, P.y)))) * (1 + 1.4 * noise(float3(at.p.xy * 0.9, 0), 31)) * min(g.smoke * 2, 1.0) * saturate(1 - 4 * g.heat) * smoothstep(0.5, 1.2, t) * at.dt;
    float fast = min(length(v) / 8.0, 1.5) * min(g.smoke * 2, 1.0) * mix(1.0, 0.35, smoothstep(1.0, 3.0, t));
    v += at.dt * fast * (14 * turbulence(at.p, t, 7.0) + 26 * turbulence(at.p, t, 2.6) + 40 * turbulence(at.p, t, 1.1));
    // The wake of thrown clods keeps rolling and tears their trails into rags.
    float wake = saturate(3 * g.dye) * smoothstep(3.0, 7.0, at.p.z) * smoothstep(0.4, 0.9, t) * exp(-t / 1.5);
    v += at.dt * wake * (20 * turbulence(at.p, t, 3.0) + 22 * turbulence(at.p, t, 1.2));
    v.xy += (float2(P.wind, 0) - v.xy) * 0.6 * at.dt;
}
void look(thread Look &l, Gas g, Point at, constant Params &P) {
    float dirt = saturate(g.dye / max(g.smoke, 1e-5)) * saturate(1 - 2.5 * g.heat);
    l.density = P.thick * g.smoke;
    l.density = 7 * (1 - exp(-l.density / 7));
    float late = smoothstep(0.6, 2.5, at.time);
    // Fresh soot is black; mixed with air it turns grey. Earth is brown, and paler where it is thin.
    float3 sooty = P.soot * mix(float3(1.0, 0.92, 0.84), float3(1.9, 1.75, 1.6), smoothstep(1.0, 5.0, at.time));
    float3 earth = mix(float3(0.15, 0.108, 0.072), float3(0.24, 0.185, 0.135), max(late, 1 - smoothstep(0.08, 0.6, g.smoke)));
    l.color = mix(sooty, earth, dirt);
}
// Thrown earth: clods in bunches. The slow ones of a bunch stay behind, so it draws out into a thread that thins toward its tip;
// each leaves dust on its way up, and grains falling back draw the veil below the cloud.
bool shed(thread Bit &b, uint i, Point at, constant Params &P) {
    float t = at.time;
    if (t > 0.07 || chance(i, 40, t) > 0.16 + step(0.06, t)) return false;
    float which = chance(i, 1), pick = chance(i, 2), far = chance(i, 3), slim = chance(i, 4);
    float3 aim; float speed, clod; bool arm = false;
    if (which < 0.4) {
        float4 s = STREAM[min(int(pick * SEEN), SEEN - 1)];
        aim = float3(s.xy, 1); speed = s.z; arm = s.w < 0.0104; clod = s.w * mix(0.6, 1.1, slim);
    } else {
        uint k = uint(pick * 45) + 500; float a = float(k) * 2.399963, r = chance(k, 5), lean = 0.03 + 0.62 * pow(r, 0.8);
        aim = float3(cos(a) * lean + 0.03, sin(a) * lean, 1); speed = mix(52, 105, chance(k, 6)) * (1 - 0.35 * r);
        clod = mix(0.004, 0.011, chance(k, 7)) * mix(0.5, 1.2, slim * slim);
    }
    float3 off = float3(chance(i, 11), chance(i, 12), chance(i, 13)) - 0.5;
    aim = normalize(aim) + off * (arm ? 0.065 : 0.03);
    // Few are as fast as the first.
    b.v = aim * speed * (1 - 0.72 * pow(far, 0.6));
    b.p = float3(P.x, P.y, 0.3) + float3(aim.xy * 3.5, 0) + off * (which < 0.4 && !arm ? 0.25 : 0.6);
    b.size = clod; b.color = float3(0.006, 0.005, 0.005); b.life = (arm ? 6.1 : 3.0) + 2.9 * chance(i, 14);
    return true;
}
// The bunches that leave the thickest trails: those of the wide streamers.
bool wide(Bit b) { return b.life > 6; }
void fly(thread Bit &b, float3 air, Point at, constant Params &P) {
    hurl(b, air, at.dt, 4000 * b.size);
    // Loose earth blows off a clod at first, in puffs; later only a little dust trails behind falling grains.
    float puffs = saturate(0.85 + (wide(b) ? 1.3 : 0.5) * noise(b.p * 0.45, 0, 51) + 0.6 * noise(b.p * 1.3, 0, 52));
    b.trail = P.threads * (wide(b) ? 0.0023 : 0.0022) * puffs * exp(-b.age / (wide(b) ? 0.4 : 0.28)) * min(b.size / 0.006, 1.5)
            + P.veil * (wide(b) ? 0.0010 : 0.0) * smoothstep(5.0, 10.0, length(b.p.xy - float2(P.x, P.y))) * puffs * smoothstep(0.3, 1.0, b.age) * (1 - smoothstep(2.0, 4.5, b.age));
    // Beside the crater nothing hangs low. Only the wide arms and the falling veil are pale earth; the threads are as black as the cloud.
    float side = length(b.p.xy - float2(P.x, P.y));
    b.trail *= wide(b) ? smoothstep(5.0, 13.0, b.p.z) : max(1 - smoothstep(5.0, 8.0, side), smoothstep(4.0, 9.0, b.p.z));
    b.dye = wide(b) ? 0.75 : 0.0;
    if (b.p.z < 0.05) { b.p.z = 0.05; b.v = 0; b.life = min(b.life, b.age + 0.2); }
}
