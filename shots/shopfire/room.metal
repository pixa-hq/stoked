/*{
  "min": [-1.3, 0.0, 0], "size": [6.5, 4.8, 2.95], "open": [false, false, true, false, false, true],
  "cell": 0.035, "carry": "old", "ratio": 2, "steps": 4, "curl": 2, "wisps": 0.4, "frames": [-70, 144],
  "smoke_color": [0.40, 0.09, 0.02], "forward": 0.3,
  "controls": {"feed": 7, "burn": 0.22, "hot": 2.6, "sooty": 0.5, "cool": 1.3, "lift": 16, "stir": 2.8, "kelvin": 700,
               "fire": 60, "thick": 2.0, "embers": 6, "soot": 5, "layer": 0.75, "pull": 0.6, "pane": 1.0}
}*/
// The burning shop: rubble alight over the whole floor, flames to the head of the door, dark hot smoke above.
// `flame`, `smoke` and `dye` are shares of the gas: fuel, soot, burnt gas. See `burn_in_air`.

// How hard the floor burns at a spot: strongest a little left of the middle of the door, lower to the right.
static float bed(float3 p, float time) {
    if (p.z > 0.45 || p.y < 0.75) return 0;
    float where = smoothstep(-1.6, -1.2, p.x) * smoothstep(4.9, 4.2, p.x) * smoothstep(0.75, 1.1, p.y) * smoothstep(4.2, 3.4, p.y);
    float hearth = exp(-1.6 * length_squared((p.xy - float2(-0.3, 1.8)) / float2(0.75, 0.9)));
    float tongues = noise(float3(p.xy / 0.42, 0.8 * time), 3) + 0.5 * noise(float3(p.xy / 0.2, 1.3 * time), 4);
    // The part behind the window catches up as the clip runs.
    float right = smoothstep(1.2, 2.2, p.x) * mix(0.55, 1.0, smoothstep(0.3, 4.0, time));
    return where * smoothstep(0.45, 0.15, p.z) * clamp(1.6 * hearth + 0.25 + right * 0.3 + 0.6 * tongues, 0.0, 2.0);
}
// Fire under the ceiling by the broken end of the window: catches in the first two seconds.
static float loft(float3 p, float time) {
    return smoothstep(0.2, 1.8, time) * block(p, float3(2.6, 1.6, 2.45), float3(4.4, 3.2, 2.8), 0.4) * saturate(0.6 + noise(float3(p.xy / 0.5, 2 * time), 7));
}
// The left pane is still in its frame: 1 in the glass, 2 in the still air before it.
static int pane(float3 p) { return p.x < (p.y > 0.33 ? 0.83 : 0.90) || p.x > 2.02 || p.y > 0.45 || p.z < 0.72 ? 0 : p.y > 0.33 ? 1 : 2; }
void react(thread Gas &g, Point at, constant Params &P) {
    float s = max(bed(at.p, at.time), 0.8 * loft(at.p, at.time)), in = 1 - exp(-P.feed * s * at.dt);
    // Fuel gas pushes out what was there.
    g.flame = mix(g.flame, 1.0f, in); g.smoke *= 1 - in; g.dye *= 1 - in; g.heat = max(g.heat, 1.25 * min(1.6f * s, 1.0f)); g.expand += 1.2 * s;
    burn_in_air(g, at.dt, P.burn, P.hot, P.sooty, 0.6);
    cool(g, at.dt, P.cool);
    // Fresh air leaks in everywhere; smoke stays only up under the ceiling, and cools what rises into it.
    // It hangs lowest at the sides, where nothing drives it up.
    float up = smoothstep(0.0, 0.9, at.p.z - mix(0.95, 1.55, exp(-1.3 * pow(at.p.x + 0.3, 2.0f)))) * smoothstep(2.2, 1.7, at.p.x);
    g.heat = mix(g.heat, min(g.heat, mix(0.79, 0.65, smoothstep(1.6, 2.1, at.p.z))), 1 - exp(-16 * up * at.dt));
    if (at.p.x > 2.4 && at.p.z > 1.9) g.heat = min(g.heat, 1.0f);   // the loft is no hearth
    g.dye *= exp(-1.5 * at.dt); g.smoke = mix(g.smoke * exp(-1.0 * at.dt), max(g.smoke, P.layer), 1 - exp(-10 * up * at.dt));
    if (pane(at.p)) g = Gas{1, 0, 0, 0, 0};
}
void push(thread float3 &v, Gas g, Point at, constant Params &P) {
    v.z += P.lift * min(g.heat, 1.4f) * at.dt * smoothstep(2.9, 2.2, at.p.z);
    v += P.stir * at.dt * saturate(g.heat) * turbulence(at.p, at.time, 0.7);
    // Air is drawn in low through the door and feeds the fire.
    v.y += P.pull * smoothstep(1.0, 0.2, at.p.z) * smoothstep(1.2, 0.2, at.p.y) * at.dt * 4;
    v.xy *= exp(-1.5 * at.dt);   // shelves and fallen ceiling: no draft right through the shop
    if (pane(at.p)) v = 0;
}
void look(thread Look &l, Gas g, Point at, constant Params &P) {
    int glass = pane(at.p);
    // Soot baked onto the pane, thicker the higher; it shows the street, faintly.
    if (glass) { l.density = glass == 1 ? P.pane * (1.0 + 15 * smoothstep(0.82, 1.3, at.p.z) + 22 * smoothstep(1.35, 1.9, at.p.z)) : 0; l.color = 0; l.glow = glass == 1 ? l.density * float3(0.003, 0.002, 0.002) : 0; return; }
    float sheet = P.thick * burning(g) + P.embers * bed(at.p, at.time), soot = P.soot * g.smoke;
    l.density = sheet + soot;
    // The fire grows all through the clip; the camera closes down as it does.
    float3 light = P.fire * mix(0.62, 1.2, smoothstep(0.0, 4.5, at.time)) * blackbody(P.kelvin + 1000 * min(g.heat, 1.25f)
        - 120 * smoothstep(0.8, 1.2, at.p.x) * smoothstep(4.0, 0.5, at.time));   // the part behind the window is still catching
    light *= mix(float3(1), float3(1, 0.75, 0.9), smoothstep(0.1, 0.7, g.smoke));   // soot lets red through best
    light /= 1 + light / 12;      // beyond this no camera tells the difference, and our lens would smear it over the wall
    // Seen through the sooty pane it is redder. Our smoke dims all colors alike, so the fire behind it takes the tint.
    if (at.p.x > 0.9 && at.p.x < 2.15) light *= float3(1, 0.7, 0.6);
    l.glow = l.density * light + soot * float3(0.05, 0.012, 0.004);   // soot also catches the light of all the rest
}
