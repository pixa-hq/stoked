/*{
  "min": [-14, -18, 0], "size": [28, 26, 11], "open": [true, true, true, false, false, true],
  "cell": 0.09, "ratio": 4, "steps": 4, "curl": 0.5, "churn": 1,
  "smoke_color": [0.68, 0.60, 0.51], "forward": 0.35, "bits": 60000,
  "controls": {"torn": 1.6, "struck": 0.012, "blast": 0.9, "flash": 0.45, "settle": 0.9, "heavy": 5.0, "roll": 1.0, "thick": 2.6, "grit": 160, "drift": -0.8}
}*/
// Masonry dust: driven out through the hole by the blast, shed by everything that breaks and lands, heavy enough to sink and roll along the ground.
//   torn, struck, blast  how much dust comes from breaking, from landing, and with the gas of a charge
//   flash                how bright the blast lights up from inside; 0 for none
//   heavy                how fast dust sinks; what sinks spreads out along the ground
//   settle               how soon it clears: the share that falls out of the air each second
//   roll                 how much it billows
//   drift                wind along y, m/s: below 0 is toward the camera
void react(thread Gas &g, Point at, constant Params &P) {
    float lumps = max(0.0, 1 + 1.8 * noise(at.p * 0.9, at.time * 3, 3) + 0.8 * noise(at.p * 2.3, at.time * 5, 5));
    float fresh = (P.torn * at.broke + P.struck * at.hit) * lumps * at.dt, puff = P.blast * min(at.blast, 12.0) * lumps * at.dt;
    g.expand += at.blast;
    // `dye` marks the browner dust of the masonry; what the blast brings from inside is greyer.
    g.smoke += fresh + puff; g.dye += 0.9 * fresh + 0.3 * puff;
    // Torn by the same lumps, so that the flash is no smooth ball.
    g.heat = max(g.heat, P.flash * saturate(at.blast / 6) * saturate(lumps - 0.5));
    g.heat *= exp(-at.dt / 0.07);
    float keep = exp(-P.settle * at.dt);
    // Close to a wall the air stands still. There dust would hang for good, so it settles.
    keep *= exp(-1.8 * (1 - smoothstep(0.05, 0.5, length(at.v))) * at.dt);
    g.smoke *= keep; g.dye *= keep;
}
void push(thread float3 &v, Gas g, Point at, constant Params &P) {
    v.z -= P.heavy * min(g.smoke, 2.0) * at.dt;
    // Stirred where it moves fast, not everywhere all the time.
    float fast = min(length(v) / 5.0, 1.5) * min(g.smoke, 1.0) * P.roll;
    v += at.dt * fast * (10 * turbulence(at.p, at.time, 3.5) + 16 * turbulence(at.p, at.time, 1.3));
    v.y += (P.drift - v.y) * 0.25 * saturate(2 * g.smoke) * at.dt;
}
void look(thread Look &l, Gas g, Point at, constant Params &P) {
    float brown = saturate(g.dye / max(g.smoke, 1e-5));
    l.density = P.thick * g.smoke;
    l.color = mix(float3(0.66, 0.60, 0.53), float3(0.68, 0.55, 0.43), brown);
    l.glow = 9 * l.density * fire_color(g.heat) * smoothstep(0.08, 0.6, g.heat);
}
bool shed(thread Bit &b, uint i, Point at, constant Params &P) {
    float3 p, v;
    if (!debris(i, P.grit, at, p, v) || p.z < 0.04) return false;
    float r = chance(i, 1, at.time);
    b.p = p; b.size = 0.004 + 0.022 * r * r * r * r;
    b.v = 1.1 * v + (float3(chance(i, 2, at.time), chance(i, 3, at.time), chance(i, 4, at.time)) - float3(0.5, 0.6, 0.35)) * 7;
    b.color = float3(0.33, 0.27, 0.22); b.life = 5;
    return true;
}
void fly(thread Bit &b, float3 air, Point at, constant Params &P) {
    hurl(b, air, at.dt, 2500 * b.size);
    if (b.p.z < b.size && b.v.z < 0) { b.p.z = b.size; b.v *= float3(0.4, 0.4, -0.25); }
}
