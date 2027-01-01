/*{
  "min": [-68, -46, 0], "size": [144, 105.6, 57.6], "open": [true, true, true, true, false, true],
  "cell": 0.3, "carry": "old", "ratio": 3, "steps": 4, "curl": 0.4, "wisps": 2.0, "mix": 0.06, "settle": 8.0, "spread": 0.04,
  "smoke_color": [0.75, 0.69, 0.60], "forward": 0.2, "bits": 60000,
  "controls": {"feed": 10, "torn": 10, "earth": 3, "pale": 0.2, "heavy": 0, "thick": 3, "grit": 25, "blast": 0.4}
}*/
// Dust of a falling building: floors falling on floors drive out the air between them, and it takes the crushed concrete along.
// The pieces move that air by themselves. `at.crush` says only where dust comes from: added to `g.expand` it would be the same air twice.
void react(thread Gas &g, Point at, constant Params &P) {
    float lumps = max(0.1, 1 + 1.3 * noise(at.p * 0.3, at.time * 1.5, 3) + 0.9 * noise(at.p * 0.9, at.time * 3, 4));
    // The faster floors meet, the more of them turns to powder.
    float hard = smoothstep(1.0, 9.0, length(at.solid_v));
    float fresh = (P.feed * at.crush * hard + P.torn * at.broke) * lumps * at.dt;
    float puff = P.blast * at.blast * max(0.1, lumps) * at.dt;
    g.expand += at.blast;
    // Dye marks pale and dark streaks. Smoke of charges carries little dirt and is paler.
    g.dye += fresh * saturate(0.55 + 0.9 * noise(at.p * 0.7, at.time * 4, 9) + 0.7 * noise(at.p * 1.8, at.time * 8, 11)) + puff * 0.8;
    g.smoke += fresh + puff;
    // Air that rushes over the ground picks up earth, darker than concrete: the foot of the cloud is dark, its top pale.
    float earth = P.earth * smoothstep(4.0, 14.0, length(at.v.xy)) * smoothstep(2.5, 0.5, at.p.z) * lumps * at.dt;
    g.smoke += earth; g.dye += P.pale * earth;
    float keep = min(1.0, 6.0 / max(g.smoke, 1e-6)) * exp(-0.02 * at.dt);
    g.smoke *= keep; g.dye *= keep;
    // Streaks blend within some six seconds; the bank keeps broad patches of light and dark.
    g.dye += ((0.60 + 0.25 * noise(at.p * 0.35, at.time * 0.3, 21)) * g.smoke - g.dye) * (1 - exp(-0.3 * at.dt));
}
void push(thread float3 &v, Gas g, Point at, constant Params &P) {
    // Dust makes air heavier: it falls, meets the ground and rolls outward.
    v.z -= P.heavy * min(g.smoke, 2.5) * at.dt;
    float fast = min(length(v) / 6.0, 1.5);
    v += at.dt * min(g.smoke, 1.0) * fast * (14 * turbulence(at.p, at.time, 9.0) + 12 * turbulence(at.p, at.time, 3.5) + 12 * turbulence(at.p, at.time, 1.6));
    v += at.dt * min(at.blast, 40.0) * 3 * turbulence(at.p, at.time * 3, 1.5);
    v.xy += (float2(1.2, -0.4) - v.xy) * 0.05 * at.dt;
}
void look(thread Look &l, Gas g, Point at, constant Params &P) {
    float streak = saturate(g.dye / max(g.smoke, 1e-5)), old = smoothstep(0.5, 3.0, g.age);
    // Fresh dust has a hard edge, old dust a soft one.
    l.density = P.thick * g.smoke * mix(smoothstep(0.05, 0.7, g.smoke), 1.0, 0.7 * old);
    l.color = mix(float3(0.32, 0.255, 0.19), float3(0.80, 0.735, 0.645), smoothstep(0.1, 0.9, streak)) * mix(0.86, 1.0, old);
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
