/*{
  "min": [-68, -46, 0], "size": [144, 105.6, 57.6], "open": [true, true, true, true, false, true],
  "cell": 0.3, "carry": "old", "ratio": 2, "steps": 4, "curl": 0.6, "wisps": 1.6,
  "smoke_color": [0.80, 0.74, 0.66], "forward": 0.3, "bits": 60000,
  "controls": {"torn": 15, "struck": 0.025, "heavy": 4.5, "thick": 8.5, "grit": 25, "blast": 0.38}
}*/
// Concrete dust: thrown off by every break and impact, driven out by the falling floors, heavy enough to roll along the ground.
void react(thread Gas &g, Point at, constant Params &P) {
    float lumps = max(0.0, 1 + 2.5 * noise(at.p * 0.6, at.time * 2, 3));
    // High up only glass and cladding break; crushed concrete is what makes dust.
    float low = mix(0.02, 1.0, 1 - smoothstep(9.0, 19.0, at.p.z));
    float fresh = (P.torn * at.broke + P.struck * at.hit) * low * lumps * at.dt;
    g.expand += at.blast;
    // The dye marks thick and thin streaks as the dust is made. They travel, stretch and fold with it.
    g.dye += fresh * saturate(0.5 + 1.1 * noise(at.p * 0.9, at.time * 5, 9) + 0.7 * noise(at.p * 2.0, at.time * 9, 11));
    // Blast smoke carries little dirt, so it is paler.
    float puff = P.blast * at.blast * lumps * at.dt;
    g.smoke += fresh + puff;
    g.dye += puff * saturate(0.22 + 0.6 * noise(at.p * 0.8, at.time * 4, 15));
    float keep = min(1.0, 6.0 / max(g.smoke, 1e-6)) * exp(-0.05 * at.dt);
    g.smoke *= keep; g.dye *= keep;
}
void push(thread float3 &v, Gas g, Point at, constant Params &P) {
    // Dust makes air heavier, so it falls, meets the ground and runs outward.
    v.z -= P.heavy * min(g.smoke, 3.0) * at.dt;
    // Stirred where things break and where it moves fast, not everywhere all the time.
    float fast = min(length(v) / 6.0, 1.5);
    v += at.dt * min(g.smoke, 1.0) * 1.0 * fast * (12 * turbulence(at.p, at.time, 9.0) + 20 * turbulence(at.p, at.time, 3.5) + 45 * turbulence(at.p, at.time, 1.3));
    v += at.dt * min(at.blast, 40.0) * 3 * turbulence(at.p, at.time * 3, 1.5);
    v.xy += (float2(1.2, -0.4) - v.xy) * 0.05 * at.dt;
}
void look(thread Look &l, Gas g, Point at, constant Params &P) {
    float streak = saturate(g.dye / max(g.smoke, 1e-5));
    l.density = P.thick * g.smoke * smoothstep(0.05, 0.9, g.smoke * (0.4 + 1.3 * streak)) + 0.35 * min(g.smoke, 0.8);
    // Thrown-up dirt is browner than concrete dust.
    l.color = mix(float3(0.636, 0.622, 0.589), float3(0.580, 0.518, 0.437), smoothstep(0.05, 0.6, streak));
}
bool shed(thread Bit &b, uint i, Point at, constant Params &P) {
    float3 p, v;
    if (!debris(i, P.grit, at, p, v) || p.z < 0.05) return false;
    float r = chance(i, 1, at.time);
    b.p = p; b.size = 0.006 + 0.05 * pow(r, 8.0);
    b.v = v + (float3(chance(i, 2, at.time), chance(i, 3, at.time), chance(i, 4, at.time)) - float3(0.5, 0.5, 0.35)) * 8;
    b.color = float3(0.24, 0.22, 0.19); b.life = 4;
    return true;
}
void fly(thread Bit &b, float3 air, Point at, constant Params &P) {
    b.v.z -= 9.81 * at.dt;
    b.v += (air - b.v) * (1 - exp(-at.dt * 0.03 / b.size));
    if (b.p.z < b.size && b.v.z < 0) { b.p.z = b.size; b.v *= float3(0.4, 0.4, -0.25); }
}
