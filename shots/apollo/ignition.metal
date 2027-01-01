/*{
  "min": [-36, -20, 14], "size": [80, 32, 48], "open": [true, true, true, true, false, true],
  "cell": 0.25, "carry": "old", "ratio": 2, "steps": 4, "curl": 5, "wisps": 0.6, "frames": [1, 150],
  "smoke_color": [0.23, 0.175, 0.165], "forward": 0.2,
  "controls": {"kick": 13, "swell": 5, "life": 1.05, "soot": 0.55, "fire": 1.0, "stir": 70, "run": 30}
}*/
// The dirty, fuel-rich start: two fireballs boil up over the deck beside the engines, and fire
// fills the gap under it. A layer of liftoff.metal, on a grid three times finer.
// Film: 6 m tall at frame 8, 12 m at 19 and no bigger after; yellow to 19, orange 23, red 27-31, out by 35.

constant float3 LEFT = float3(0.0, -10, 35.3), RIGHT = float3(9.2, -8.5, 35.0);
static float3 nearest(float3 p) { return p.x < 4.3 ? LEFT : RIGHT; }

// Two lumpy balls of burning fuel, torn by noise so no round edge shows.
static float burst(Point at) {
    float on = between(at.frame, 6, 17, 3);
    if (on <= 0) return 0;
    float r = mix(2.8, 5.0, smoothstep(5.0, 14.0, at.frame));
    float3 q = at.p + 1.1 * float3(noise(at.p / 2.2, at.time * 6, 31), noise(at.p / 2.2, at.time * 6, 32), noise(at.p / 2.2, at.time * 6, 33));
    // A low skirt of soot reaches out along the deck on the left.
    return on * max(max(ball(q, LEFT, r), ball(q, RIGHT, r)), 0.5 * max(tube(q, float3(-6.5, -6, 36), float3(0, -7, 35), 3.4), ball(q, float3(12, -5, 36.5), 3.8)));
}
// Fire off the deflector under the deck; its edge runs out both ways.
static float under(Point at) {
    float front = 7 + 25 * smoothstep(0.1, 0.65, at.time), x = abs(at.p.x);
    return smoothstep(0.03, 0.2, at.time) * smoothstep(front, front - 5, x + 3 * noise(at.p / 3, at.time * 5, 12)) * smoothstep(10.0, 8.0, abs(at.p.y)) * smoothstep(25.0, 23.5, at.p.z);
}

void react(thread Gas &g, Point at, constant Params &P) {
    float s = smoothstep(0.05, 0.45, burst(at));
    // Unburnt fuel first: soot leads, fire follows inside it.
    float lit = smoothstep(6.5, 9.0, at.frame) * smoothstep(0.35, 0.6, burst(at));
    g.flame = max(g.flame, s * lit); g.heat = max(g.heat, 1.6 * s);
    g.smoke += (1.5 + 17 * (1 - lit)) * s * at.dt; g.expand += P.swell * s;
    float u = under(at);
    g.flame = max(g.flame, u); g.smoke = max(g.smoke, 0.5 * u); g.heat = max(g.heat, 1.2 * u);
    burn(g, at.dt, P.life * (at.p.z > 30 ? 1.0 : 0.45), 1.2, at.p.z > 30 ? 1.5 : 0.3, 0.8);
    g.heat *= exp(-1.6 * at.dt);
    g.smoke *= exp(-(0.2 + 0.4 * smoothstep(3.0, 6.0, at.time) + 1.3 * smoothstep(1.4, 2.4, at.time) * smoothstep(9.0, 4.0, at.p.x)) * at.dt);
}
void push(thread float3 &v, Gas g, Point at, constant Params &P) {
    float s = smoothstep(0.05, 0.4, burst(at));
    v = mix(v, P.kick * normalize(at.p - nearest(at.p) + float3(0, 0, 4)), 0.22 * s);
    v.z += 2.5 * g.heat * at.dt;
    v += P.stir * at.dt * saturate(g.flame + 0.15 * g.smoke) * turbulence(at.p, at.time * 1.5, 4);
    // Still air stops it by frame 19; after that it only curls in place and leans toward the tower.
    float still = smoothstep(0.5, 0.8, at.time) * smoothstep(30.0, 32.0, at.p.z);
    v *= exp(-3.5 * still * at.dt);
    v += float3(2.2, 0, 1.6) * smoothstep(1.3, 2.5, at.time) * saturate(g.smoke) * at.dt * 3.5 * still;
    v = mix(v, float3(sign(at.p.x) * P.run * smoothstep(0.0, 6.0, abs(at.p.x)), 0, 1), 0.2 * under(at));
}
void look(thread Look &l, Gas g, Point at, constant Params &P) {
    float f = saturate(g.flame);
    if (at.p.z < 30) {
        // A solid wall of lit gas: the light it gives is set per share of it you look through.
        float hide = 0.35 * saturate(1.6 * f + g.smoke) * smoothstep(1.7, 1.25, at.time);
        float3 ride = float3((abs(at.p.x) - P.run * at.time) / 5, at.p.y / 6, at.p.z / 2.6);
        float fold = 1 + 0.45 * noise(ride, 21) + 0.35 * noise(ride * 2.6, 22);
        float core = smoothstep(9.0, 3.0, abs(at.p.x - 2)) * smoothstep(0.1, 0.35, at.time);
        l.density = hide; l.color = float3(0.42, 0.29, 0.17);
        l.glow = hide * fold * mix(float3(0.36, 0.20, 0.082), float3(1.3, 0.85, 0.62), core * smoothstep(0.7, 1.3, fold));
        return;
    }
    // Cells of fire with dark folds between them; the pattern swells with the ball.
    float grow = mix(0.55, 1.0, smoothstep(0.25, 0.8, at.time));
    float3 cell = (at.p - nearest(at.p)) / grow;
    float fold = 1 - abs(noise(cell / 2.6, at.time * 2.5, 41)) * 1.25 - 0.7 * abs(noise(cell / 1.2, at.time * 4, 42));
    f = saturate(f * (0.75 + 0.8 * fold));
    float cool = smoothstep(0.75, 1.3, at.time), hide = smoothstep(0.03, 0.3, f);
    l.density = P.soot * smoothstep(6.2, 4.0, at.time) * g.smoke * mix(1.0, 0.25, hide) + 0.9 * hide;
    l.color = mix(l.color, float3(0.30, 0.20, 0.155), smoothstep(1.5, 3.5, at.time));
    // Yellow where thick and fresh, orange, then deep red as the fuel runs out.
    float3 c = mix(float3(0.42, 0.045, 0.012), float3(1.0, 0.26, 0.04), smoothstep(0.1, 0.5, f));
    c = mix(c, float3(1.7, 0.80, 0.20), smoothstep(0.5, 0.95, f));
    c = mix(c, c * float3(0.62, 0.30, 0.45) + float3(0.16, 0.02, 0.01), cool);
    l.glow = P.fire * 0.9 * hide * c * smoothstep(1.55, 1.2, at.time);
}
