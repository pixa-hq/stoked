/*{
  "min": [-10, -10, 34], "size": [24, 20, 64], "open": [true, true, true, true, true, true],
  "cell": 0.4, "carry": "old", "ratio": 2, "steps": 3, "curl": 3, "wisps": 0.7, "frames": [18, 230],
  "smoke_color": [0.52, 0.49, 0.46], "forward": 0.3,
  "follow": {"rocket": "/Set/Rocket"},
  "controls": {"thick": 1.3, "fall": 13}
}*/
// Cold vapor pouring down the lower tank: a tight ragged sheath with a collar where it starts.
// A layer of liftoff.metal, fine enough to keep the torn edge.
static float sheath(float3 q, float time) {
    float r = length(q.xy);
    if (r > 10 || q.z < 4 || q.z > 39) return 0;
    float down = smoothstep(37.0, 14.0, q.z), side = 0.5 + 0.5 * q.x / max(r, 0.1);
    float3 ride = float3(q.xy, q.z + 13 * time);
    float torn = 0.8 * noise(ride / float3(2, 2, 5), 21) + 0.5 * noise(ride / float3(0.9, 0.9, 2.2), 22);
    float edge = 5.4 + mix(0.1, 1.1, side) * down + 0.6 * torn;
    float sum = smoothstep(edge + 0.25, edge - 0.25, r) * between(q.z, 9 + 9 * smoothstep(4.0, 7.0, time) + 4 * noise(float3(q.xy / 3, time), 23), 36, 4);
    float collar = tube(float3(r, 0, q.z), float3(5.3, 0, 36.3), float3(5.7 + 1.6 * side, 0, 35.7), 0.6) * smoothstep(-0.3, 0.3, noise(float3(q.xy / 2.5, time * 2), 24) + 0.2);
    return max(sum, collar) * smoothstep(0.9, 2.6, time) * smoothstep(9.0, 6.0, time);
}
void react(thread Gas &g, Point at, constant Params &P) {
    float s = sheath(at.p - float3(P.rocket_x, P.rocket_y, P.rocket_z), at.time);
    g.smoke = max(g.smoke * exp(-3.5 * at.dt), s);
}
void push(thread float3 &v, Gas g, Point at, constant Params &P) {
    float s = sheath(at.p - float3(P.rocket_x, P.rocket_y, P.rocket_z), at.time);
    v = mix(v, float3(0.4, 0, -P.fall), 0.5 * s);
    v += 40 * at.dt * saturate(g.smoke) * turbulence(at.p, at.time, 3);
}
void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = P.thick * g.smoke * smoothstep(0.04, 0.35, g.smoke); }
