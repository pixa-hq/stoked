/*{
  "min": [-240, 2135, 0], "size": [880, 240, 320], "open": [true, true, true, true, false, true],
  "cell": 2.5, "carry": "old", "ratio": 4, "steps": 2, "curl": 0.1, "wisps": 1.5, "mix": 0.2, "settle": 12, "spread": 0.5,
  "frames": [-140, 312],
  "smoke_color": [0.95, 0.95, 0.95], "forward": 0.4,
  "controls": {"rise": 3.5, "feed": 0.35, "thick": 0.07, "stir": 1.0}
}*/
// What the avalanche left hanging behind the ridges on its way down: old powder that still climbs slowly.
// Its top at the start of the shot, meters, from left to right, read off the film.
float top_at(float x) {
    float s = saturate((x + 160) / 560);
    return mix(mix(72.0, 78.0, smoothstep(0.0, 0.45, s)), 112.0, smoothstep(0.45, 1.0, s));
}
void react(thread Gas &g, Point at, constant Params &P) {
    float t = at.time + 5.8, high = top_at(at.p.x) * mix(0.55, 0.8, saturate(t / 6)) * (1 + 0.45 * noise(at.p / 45, 0, 3) + 0.25 * noise(at.p / 18, 0, 4));
    float deep = saturate(1 - abs(at.p.y - 2240) / 75) * smoothstep(-235.0, -170.0, at.p.x);
    float in = saturate((high - at.p.z) / 8) * saturate(2 * deep);
    if (in > 0) g.smoke = mix(g.smoke, max(g.smoke, 1.0), 1 - exp(-(t < 0.6 ? 8.0 : P.feed) * in * at.dt));
    g.smoke *= exp(-0.03 * at.dt);
}
void push(thread float3 &v, Gas g, Point at, constant Params &P) {
    float in = saturate(g.smoke * 2);
    v.z += (P.rise * in - v.z) * 0.8 * in * at.dt;
    v += P.stir * at.dt * in * (5 * turbulence(at.p, at.time * 0.12, 60) + 4 * turbulence(at.p, at.time * 0.25, 22));
}
void look(thread Look &l, Gas g, Point at, constant Params &P) {
    l.density = P.thick * g.smoke;
}
