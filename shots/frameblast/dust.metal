/*{
  "min": [-36, -46, 0], "size": [160, 140, 64], "open": [true, true, true, true, false, true],
  "cell": 0.32, "ratio": 4, "steps": 3, "curl": 0.3, "churn": 1, "dusty": 0, "wisps": 0, "billows": 1.0, "billow_size": 6, "mix": 0, "settle": 5, "spread": 0, "marks": true,
  "smoke_color": [0.80, 0.755, 0.70], "forward": 0.3,
  "controls": {"feed": 3, "torn": 4, "veil": 0.08, "high": 0.7, "early": 0.3, "cools": 2.0, "earth": 3.5, "kick": 14, "soil": 1.0, "heavy": 0, "warm": 26, "thick": 3, "puff": 1.0, "flash": 12, "drag": 0.5, "brake": 140, "rise": 8, "breeze": 2.0, "stir": 3.0}
}*/
// Only the charges that flash let out gas this fast, 1/s; smoke that leaks from a cut column afterwards is slower.
static float bang(Point at) { return max(0.0, at.blast - 2.0); }
// Dust of a steel frame coming down on its lowest floors. Floors falling on floors grind and drive out the air between them, and the pieces
// move that air by themselves: nothing here swells but the charges. `dye` marks earth, which is browner.
void react(thread Gas &g, Point at, constant Params &P) {
    float lumps = max(0.05, 1 + 1.3 * noise(at.p * 0.35, at.time * 1.8, 3) + 0.9 * noise(at.p * 1.0, at.time * 3, 4));
    // High up, joints of steel open: bolts and rivets, hardly any dust.
    float low = 1 - smoothstep(12.0, 20.0, at.p.z);
    float fresh = (P.feed * at.crush + P.torn * at.broke * (1 - smoothstep(4.0, 8.0, at.p.z))) * low * lumps * at.dt;
    // Everywhere else a joint that breaks shakes off a little: paint, rust, crumbs of the floor's concrete. It hangs as a thin veil.
    // Floors that crush each other high up, on the wreck of the far end, give dust too, a little less (`high`).
    fresh += (P.veil * at.broke + P.high * P.feed * at.crush) * (1 - low) * at.dt;
    // Bare earth lies on the side of the short front.
    float soil = saturate(P.soil * smoothstep(2.0, 16.0, at.p.y - 0.8 * at.p.x) + 0.15 + 0.35 * noise(at.p * 0.22 + 7, at.time * 0.8, 3));
    // Air that rushes over the ground picks up earth.
    float earth = P.earth * smoothstep(4.0, 14.0, length(at.v.xy)) * (1 - smoothstep(0.5, 2.5, at.p.z)) * lumps * (0.3 + soil) * at.dt;
    // The charges on the lowest columns stand on that ground and kick it up.
    float kick = P.kick * at.blast * (1 - smoothstep(2.0, 6.0, at.p.z)) * lumps * at.dt;
    g.smoke += fresh + earth + kick;
    g.dye += fresh * soil + (earth + kick) * (0.5 + 0.5 * soil);
    // Cutting charges: a flash as short as a picture, then thin white smoke that goes on leaking from the cut.
    g.expand += at.blast;
    g.smoke += P.puff * at.blast * max(0.0, 0.4 + 2.5 * noise(at.p * 1.5, at.time * 4, 6)) * at.dt * step(8.0, at.p.z);
    g.heat += P.flash * bang(at) * max(0.0, 0.5 + 3.0 * noise(at.p * 1.6, 3.0, 2)) * at.dt * step(8.0, at.p.z);
    g.heat *= exp(-at.dt * 200);
}
void push(thread float3 &v, Gas g, Point at, constant Params &P) {
    // Dusty air is heavier than clean air while the dust is thick; when the grit has fallen out, what hangs is warmer than the morning air.
    // It gives that warmth to the air it draws in. Earth from the cold ground has little of it.
    v.z -= P.heavy * min(g.smoke, 2.5) * (1 - smoothstep(0.5 * P.early, 1.5 * P.early, g.age)) * at.dt;
    v.z += P.warm * smoothstep(0.6 * P.early, 2.2 * P.early, g.age) * exp(-g.age / P.cools) * (1 - 0.8 * smoothstep(0.1, 0.45, g.dye / max(g.smoke, 1e-5))) * smoothstep(0.02, 0.4, g.smoke) * at.dt;
    // The cloud spends its push on the air round it and then drifts with a light breeze, to the right in the picture.
    float slow = 1 - exp(-at.dt * P.drag * smoothstep(0.6, 2.0, g.age));
    v.xy += slow * (P.breeze * float2(0.75, -0.66) - v.xy);
    // What rises drags still air along: the faster, the sooner it has spent its push. `rise` is the way that takes, in meters.
    if (v.z > 0) v.z /= 1 + v.z * at.dt / P.rise * smoothstep(7.0, 18.0, at.p.z);
    // Containers, wrecks and brush on the ground hold the front back.
    v.xy /= 1 + length(v.xy) * at.dt / P.brake;
    float fast = min(length(v) / 6.0, 1.5);
    v += at.dt * P.stir * min(g.smoke, 1.0) * fast * (12 * turbulence(at.p, at.time, 9.0) + 12 * turbulence(at.p, at.time, 3.5));
}
void look(thread Look &l, Gas g, Point at, constant Params &P) {
    float soil = saturate(g.dye / max(g.smoke, 1e-5)), old = smoothstep(0.5, 3.5, g.age);
    // Fresh dust is dense and has an edge; old dust has spread and lets light through.
    // No dust shows inside the curtain itself, or it would shine through on the clean side.
    l.density = (1 - smoothstep(0.6, 0.9, at.solid)) * P.thick * g.smoke * mix(mix(0.2, 1.0, smoothstep(0.03, 0.5, g.smoke)), 0.6, old);
    float3 pale = mix(float3(0.73, 0.71, 0.68), float3(0.83, 0.775, 0.70), smoothstep(1.0, 5.0, g.age));
    l.color = mix(pale, mix(float3(0.43, 0.375, 0.335), float3(0.51, 0.46, 0.415), old), soil);
    l.glow = 90 * g.heat * blackbody(2700);
}
