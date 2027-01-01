/*{
  "min": [-342, 960, 0], "size": [704, 960, 192], "open": [true, true, true, true, false, true],
  "cell": 1.0, "carry": "old", "ratio": 4, "steps": 3, "curl": 0.15, "wisps": 0.7, "mix": 0.1, "settle": 20, "spread": 0, "billows": 1, "billow_size": 20,
  "frames": [-230, 312],
  "smoke_color": [0.92, 0.92, 0.92], "forward": 0.55,
  "controls": {"speed": 62, "feed": 1.0, "heavy": 28, "erode": 0.8, "swell": 0.2, "stir": 0.6, "thick": 1.5, "slam": 9, "wide": 42, "second": 7.8, "dense": 1.4, "slope": 0.65, "drag": 170, "woods": 45, "fall": 1.2}
}*/
// Powder snow avalanche: air loaded with snow pours down a gully, is heavier than clean air, and runs out over the valley.
// Fast air at the ground lifts more snow, which swells the front. `smoke` 1 is air as loaded as at the source.
constant float3 TOP = float3(330, 1822, 62);        // where it enters the picture, behind the near ridge
constant float3 DOWN = float3(-0.71, -0.69, -0.16);
float source(float3 p, float t) {
    float3 d = p - TOP; float a = dot(d, DOWN); d -= a * DOWN;
    float r = length(d * float3(1, 1, 1.25)), rag = 1 + 0.35 * noise(p / 22, t * 1.2, 3) + 0.2 * noise(p / 9, t * 2.5, 5);
    return saturate(2.5 * (1 - r / (27 * rag))) * saturate(1.6 - abs(a) / 18);
}
// What still comes down after the core has passed gets thinner.
float wane(float t) { return mix(1.0, 0.2, smoothstep(1.0, 7.0, t)); }
// Surges: a real avalanche comes in waves.
// The second one is the dense core of the slide: heavier, so it runs out under what came first.
float core(float t, float when) { return smoothstep(when - 0.6, when + 0.4, t) * smoothstep(when + 14.0, when + 10.0, t); }
float surge(float t) { return mix(1.0, 0.72, smoothstep(6.0, 9.0, t)) + 0.30 * sin(t * 1.9 + 0.6) + 0.18 * sin(t * 4.3); }
void react(thread Gas &g, Point at, constant Params &P) {
    float s = source(at.p, at.time);
    if (s > 0) g.smoke = mix(g.smoke, max(g.smoke, P.feed * wane(at.time) * (1 + P.dense * core(at.time, -P.second)) * (1 + 0.4 * noise(at.p / 30, at.time, 9))), 1 - exp(-14 * s * at.dt));
    // Thin snow dust falls out of the air: no veils are left hanging high over the stream.
    g.smoke *= exp(-P.fall * at.dt * smoothstep(0.8, 0.2, g.smoke) * smoothstep(60.0, 90.0, at.p.z) * smoothstep(1.5, 0.0, at.time));
    if (g.smoke < 0.01) return;
    // Snow torn off the ground under the fast front.
    float low = exp(-at.p.z / 9), fast = saturate((length(at.v.xy) - 10) / 25), here = saturate(g.smoke * 2);
    float lumps = max(0.0, 1 + 1.5 * noise(at.p / 50, at.time * 0.6, 11) + 0.3 * noise(at.p / 20, at.time * 1.2, 12));
    float up = P.erode * low * fast * here * lumps * smoothstep(1.8, 0.8, g.smoke);
    g.smoke += up * at.dt; g.expand += P.swell * up;
    // At the mouth the stream drops onto the flat floor, is stopped, and boils up.
    g.expand += P.slam * smoothstep(-1.0, 2.0, at.time) * smoothstep(6.5, 3.5, at.time) * ball(at.p, float3(40, 1480, 5), P.wide) * here * saturate(length(at.v) / 40) * lumps;
}
void push(thread float3 &v, Gas g, Point at, constant Params &P) {
    float s = source(at.p, at.time);
    if (s > 0) v = mix(v, DOWN * P.speed * surge(at.time) * (1 + 0.35 * core(at.time, -P.second)), 1 - exp(-12 * s * at.dt));
    float load = min(g.smoke, 3.0);
    // Packed into the gully the stream hugs the ground; the plumes come once it is out.
    v.z -= P.heavy * load * at.dt * (1 + 0.6 * smoothstep(1600.0, 1680.0, at.p.y));
    // From the mouth the ground drops toward the camera, then levels out.
    v.xy += P.slope * P.heavy * load * float2(0.35, -1.35) * smoothstep(1640.0, 1580.0, at.p.y) * smoothstep(1300.0, 1480.0, at.p.y) * at.dt;
    // Friction on the ground and on the still air ahead: a meter flown costs its share of speed.
    v.xy /= 1 + length(v.xy) * at.dt / P.drag * smoothstep(1640.0, 1560.0, at.p.y);
    // The forest on the left bank brakes it.
    v.xy /= 1 + length(v.xy) * at.dt / P.woods * smoothstep(-90.0, -200.0, at.p.x) * smoothstep(1330.0, 1430.0, at.p.y);
    float stirred = saturate(g.smoke * 2) * min(length(v) / 25, 1.5);
    v += P.stir * mix(0.45, 1.0, smoothstep(-1.0, 2.0, at.time)) * mix(1.0, 0.55, smoothstep(6.0, 9.0, at.time)) * at.dt * stirred * (26 * turbulence(at.p, at.time * 0.18, 100) + 5 * turbulence(at.p, at.time * 0.4, 30));
}
void look(thread Look &l, Gas g, Point at, constant Params &P) {
    l.density = P.thick * g.smoke * smoothstep(0.02, 0.35, g.smoke);
}
