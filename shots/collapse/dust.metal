/*{
  "min": [-34, -32, 0], "size": [93, 74, 37], "open": [true, true, true, true, false, true],
  "cell": 0.2, "carry": "old", "ratio": 2, "steps": 4, "curl": 0.5, "wisps": 0.6,
  "smoke_color": [0.80, 0.725, 0.63], "forward": 0.35, "bits": 60000,
  "controls": {"torn": 9, "struck": 0.01, "heavy": 0.5, "thick": 2.2, "grit": 60}
}*/
// Concrete dust: thrown off by every break and impact, dragged by the falling floors, heavy enough to roll along the ground.
void react(thread Gas &g, Point at, constant Params &P) {
    float lumps = max(0.0, 1 + 2.5 * noise(at.p * 0.7, at.time * 2, 3));
    g.smoke += (P.torn * at.broke + P.struck * at.hit) * lumps * at.dt;
    g.smoke = min(g.smoke, 6.0) * exp(-0.06 * at.dt);
}
void push(thread float3 &v, Gas g, Point at, constant Params &P) {
    v.z -= P.heavy * min(g.smoke, 3.0) * at.dt;
    v += at.dt * min(g.smoke, 1.0) * 14 * turbulence(at.p, at.time, 6.0);
    // A light wind.
    v.xy += (float2(1.5, 0.3) - v.xy) * 0.05 * at.dt;
}
void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = P.thick * g.smoke * smoothstep(0.1, 0.55, g.smoke + 0.3 * noise(at.p * 1.6, at.time * 1.5, 9)); }
bool shed(thread Bit &b, uint i, Point at, constant Params &P) {
    float3 p, v;
    if (!debris(i, P.grit, at, p, v) || p.z < 0.05) return false;
    float r = chance(i, 1, at.time);
    b.p = p; b.size = 0.008 + 0.05 * r * r * r * r * r;
    b.v = v + (float3(chance(i, 2, at.time), chance(i, 3, at.time), chance(i, 4, at.time)) - float3(0.5, 0.5, 0.35)) * 9;
    b.color = float3(0.36, 0.34, 0.31); b.life = 5;
    return true;
}
void fly(thread Bit &b, float3 air, Point at, constant Params &P) {
    b.v.z -= 9.81 * at.dt;
    b.v += (air - b.v) * (1 - exp(-at.dt * 0.03 / b.size));
    if (b.p.z < b.size && b.v.z < 0) { b.p.z = b.size; b.v *= float3(0.4, 0.4, -0.25); }
}
