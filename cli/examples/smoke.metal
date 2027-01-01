/*{
  "min": [-2.4, -2.4, 0], "size": [4.8, 4.8, 6.4], "open": [true, true, true, true, false, true],
  "cell": 0.05, "ratio": 2, "steps": 3, "curl": 0.15, "wisps": 1.0,
  "smoke_color": [0.75, 0.72, 0.68],
  "controls": {"rise": 12, "thick": 6}
}*/
// Warm smoke from a small round vent in the ground. It rises, meets the stone above it and flows around.
void react(thread Gas &g, Point at, constant Params &P) {
    float vent = smoothstep(0.45, 0.3, length(at.p.xy)) * smoothstep(0.3, 0.1, at.p.z);
    g.smoke = max(g.smoke, vent);
    g.heat = max(g.heat * exp(-0.4 * at.dt), vent);
}
void push(thread float3 &v, Gas g, Point at, constant Params &P) {
    v.z += P.rise * g.heat * at.dt;
    v += 3 * at.dt * saturate(g.smoke) * turbulence(at.p * 2, at.time, 5);
}
void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = P.thick * g.smoke; }
