/*{
  "min": [0, 0, 0], "size": [448, 192, 128], "open": [true, true, false, false, false, true],
  "cell": 1.0, "ratio": 4, "steps": 3, "curl": 0.15, "wisps": 1.5, "mix": 0.1, "calms": 20, "spread": 0.15, "billows": 0, "billow_size": 20, "churn": 0,
  "controls": {"speed": 40, "heavy": 14, "erode": 0.8, "swell": 0.6, "stir": 1, "rough": 1, "drag": 340, "deep": 28, "puff": 0, "thick": 0.5}
}*/
// `puff` makes gas out of nothing inside the cloud, per second, from x = 50 m on.
// Air loaded with snow pours in at the left end, a slab `deep` meters high, and runs out over flat ground.
void react(thread Gas &g, Point at, constant Params &P) {
    float rag = 1 + P.rough * (0.35 * noise(at.p / 22, at.time * 1.2, 3) + 0.2 * noise(at.p / 9, at.time * 2.5, 5));
    float s = saturate((24 - at.p.x) / 8) * saturate(2.5 * (1 - at.p.z / (P.deep * rag))) * saturate(3 - abs(at.p.y - 96) / 32);
    if (s > 0) g.smoke = mix(g.smoke, max(g.smoke, 1 + 0.4 * P.rough * noise(at.p / 30, at.time, 9)), 1 - exp(-14 * s * at.dt));
    if (g.smoke < 0.01) return;
    float low = exp(-at.p.z / 9), fast = saturate((length(at.v.xy) - 10) / 25), here = saturate(g.smoke * 2);
    float up = P.erode * low * fast * here * max(0.0, 1 + 1.5 * noise(at.p / 50, at.time * 0.6, 11)) * smoothstep(1.8, 0.8, g.smoke);
    g.smoke += up * at.dt; g.expand += P.swell * up + P.puff * saturate(g.smoke * 2) * saturate(at.p.x / 100 - 0.5);
}
void push(thread float3 &v, Gas g, Point at, constant Params &P) {
    float s = saturate((24 - at.p.x) / 8) * saturate(2.5 * (1 - at.p.z / P.deep)) * saturate(3 - abs(at.p.y - 96) / 32);
    if (s > 0) v = mix(v, float3(P.speed, 0, 0) * (1 + 0.3 * P.rough * sin(at.time * 1.9)), 1 - exp(-12 * s * at.dt));
    v.z -= P.heavy * min(g.smoke, 3.0) * at.dt;
    v.xy /= 1 + length(v.xy) * at.dt / P.drag;
    float stirred = saturate(g.smoke * 2) * min(length(v) / 25, 1.5);
    v += P.stir * 0.6 * at.dt * stirred * (26 * turbulence(at.p, at.time * 0.18, 100) + 5 * turbulence(at.p, at.time * 0.4, 30));
}
void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = P.thick * g.smoke * smoothstep(0.02, 0.35, g.smoke); }
