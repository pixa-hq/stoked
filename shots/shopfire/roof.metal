/*{
  "min": [-8, 4.5, 5.5], "size": [18, 9, 7.6], "open": [true, true, true, true, false, true],
  "cell": 0.065, "carry": "old", "ratio": 2, "steps": 2, "curl": 4, "wisps": 1.0, "frames": [-60, 144],
  "smoke_color": [0.52, 0.41, 0.36], "forward": 0.2,
  "controls": {"wind_left": 2.4, "lee": 0.7, "wind_away": 1.2, "rise": 0.95, "gusty": 1.0, "feed": 2.5, "stir": 15, "thick": 9.0, "thin": 0.45, "fire": 38}
}*/
// Smoke over the burnt-through roof behind the front, blown to the left and away from us. Two kinds: a far curtain that glows from
// the fire under it, and a dense cold billow in front of it, marked with dye, that the floodlights show.
// The wind away from us sets the smoke back nearly as fast as it rises, so in the picture it hardly climbs. `rise` is what the heat adds, most over the hole.
// The smoke stood there long before the clip: both kinds are fed all the way up, with lumps that ride the wind.
// It blows harder over the front of the roof than behind the hole, and hardly in the corner by the wall.
static float3 wind(constant Params &P, float y, float x) { float k = mix(mix(1.0, 0.2, smoothstep(3.5, 5.5, x)), P.lee * mix(0.8, 0.4, smoothstep(0.5, 3.5, x)), smoothstep(7.2, 8.8, y)); return float3(-P.wind_left * k, P.wind_away * k, 0.4 * P.wind_away * k + P.rise * mix(0.55, 1.0, smoothstep(-4.5, -2.0, x)) * smoothstep(3.0, 0.5, x)); }
// Lumps about `wide` meters across, carried along.
static float lumps(Point at, float3 w, float wide, int k) { float3 p = at.p - w * at.time; return noise(p / wide, k) + 0.4 * noise(p / (0.45 * wide), k + 40); }
void react(thread Gas &g, Point at, constant Params &P) {
    float3 p = at.p, front = wind(P, 6, 0), back = wind(P, 11, 0), corner = wind(P, 6, 7);
    // The billow ends in bulges at the right, further left the higher up, and its face is all hills and hollows.
    float left = smoothstep(0.0, 0.5, 0.55 * (1.3 - 0.45 * (p.z - 7) - p.x) + 0.9 * lumps(at, front, 2.2, 1)) * smoothstep(0.0, 0.5, p.y - 5.9 + 1.5 * lumps(at, front, 2.4, 5)) * smoothstep(8.4, 7.8, p.y) * smoothstep(-1.0, -0.4, lumps(at, front, 2.0, 8));
    // The curtain gives way from the right as the clip runs.
    float far = smoothstep(0.0, 0.9, mix(8.0, 5.4, smoothstep(-0.5, 5.5, at.time)) + 1.1 * lumps(at, back, 2.0, 2) - p.x) * smoothstep(8.8, 9.6, p.y) * smoothstep(12.6, 11.6, p.y);
    far *= 0.7 + 0.6 * lumps(at, back, 1.6, 4);
    // A thin puff from the corner by the wall, low.
    float right = 0.38 * block(p, float3(6.3, 5.4, 5), float3(8.4, 6.6, 7.6 + 0.5 * (p.x - 6.3)), 0.8) * smoothstep(-0.4, 0.8, lumps(at, corner, 1.0, 3));
    float cold = max(left, right), all = max(cold, max(far, 0.0)), in = (1 - exp(-P.feed * at.dt)) * smoothstep(0.0, 0.2, all);
    g.smoke = mix(g.smoke, all, in); g.dye = mix(g.dye, max(left, 0.35 * right), in);
    // `heat` only carries a shade along: sooty and pale smoke side by side, sootier toward the lower left.
    float shade = 0.7 + 0.75 * mix(lumps(at, back, 1.8, 6), lumps(at, front, 1.7, 7), left) + 0.16 * (p.z - 8) + mix(-0.05 * max(p.x - 1.5, 0.0f), 0.08 * min(p.x + 2.0, 1.5f), left);
    g.heat = mix(g.heat, saturate(shade), in);
    // The fire in the hole under the smoke, hidden by the roof edge.
    float hearth = ball(p, float3(0.1 + 0.6 * noise(float3(at.time, 0, 0), 11), 11.2, 5.9), 1.3);
    // Some of it burns nearer the front, and lights the flank of the billow.
    hearth = max(hearth, 0.5 * ball(p, float3(2.4 + 0.5 * noise(float3(at.time, 9, 0), 13), 8.4, 5.9), 0.9));
    g.flame = hearth * (0.8 + 0.45 * noise(float3(2.5 * at.time, 3, 0), 12)) * mix(0.85, 1.4, smoothstep(0.0, 5.0, at.time));
    g.smoke *= exp(-0.5 * at.dt); g.dye *= exp(-0.5 * at.dt);
}
void push(thread float3 &v, Gas g, Point at, constant Params &P) {
    float3 w = wind(P, at.p.y, at.p.x);
    w *= 1 + P.gusty * noise(float3((at.p.xy - w.xy * at.time) / 3.5, 0.5 * at.time), 21);
    v = mix(v, w, 1 - exp(-1.2 * at.dt));
    v += P.stir * at.dt * saturate(3 * g.smoke) * turbulence(at.p - w * at.time, 0.6 * at.time, 1.6);
}
void look(thread Look &l, Gas g, Point at, constant Params &P) {
    float cold = saturate(g.dye / max(g.smoke, 1e-3));
    l.density = g.smoke * mix(P.thin, P.thick, cold) * mix(smoothstep(0.03, 0.25, g.smoke), smoothstep(0.2, 0.36, g.smoke), cold);
    l.color = mix(l.color * (0.4 + 0.8 * g.heat), float3(0.62, 0.58, 0.61) * mix(0.3, 1.1, g.heat), cold);
    l.glow = P.fire * g.flame * float3(1.0, 0.22, 0.06);
}
