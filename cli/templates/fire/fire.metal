/*{
  "min": [-6.5, -2.6, 0], "size": [13, 7.8, 9.5], "open": [true, true, true, true, false, true],
  "cell": 0.05, "ratio": 2, "steps": 4, "curl": 2.5, "wisps": 0.6, "frames": [-60, 120],
  "smoke_color": [0.16, 0.13, 0.115], "forward": 0.3,
  "controls": {"feed": 9, "burn": 0.25, "hot": 2.6, "sooty": 0.8, "cool": 1.1, "lift": 17, "stir": 3.2, "wind": 1.1,
               "kelvin": 750, "bright": 32, "flame": 2.6, "soot": 16, "grow": 1.0}
}*/
// A room on fire: fuel gas rises from the floor, burns where it meets air, and leaves through windows, door and roof as flame and dark smoke.
// `flame`, `smoke` and `dye` are shares of the gas: fuel, soot, burnt gas. See `burn_in_air` in sim/src/program_tools.metal.
// It burns for 60 frames before the first picture, so that smoke already stands over the roof.
//   feed           how much fuel the floor gives off: more drives flames further out of the windows
//   grow           how much of the full fire is there when the shot begins; it is full after three seconds. 1: from the start
//   sooty, soot    how much of the fuel turns to soot, and how black the smoke is
//   lift, wind     how hard heat rises, and the wind along x, m/s
//   kelvin, bright color of the coolest flame, and how much light fire gives, in the picture and to all around it alike
static float bed(float3 p, float time, constant Params &P) {
    if (p.z > 0.5 || p.y < 0.35 || p.y > 4.3 || abs(p.x) > 3.1) return 0;
    float tongues = noise(float3(p.xy / 0.55, 0.9 * time), 3) + 0.5 * noise(float3(p.xy / 0.22, 1.5 * time), 4);
    float right = mix(0.75, 1.15, smoothstep(-2.0, 1.5, p.x));
    return right * mix(P.grow, 1.0, smoothstep(0.0, 3.0, time)) * smoothstep(0.5, 0.15, p.z) * clamp(0.65 + 0.7 * tongues, 0.0, 1.6);
}
void react(thread Gas &g, Point at, constant Params &P) {
    float s = bed(at.p, at.time, P), in = 1 - exp(-P.feed * s * at.dt);
    // Fuel gas pushes out what was there.
    g.flame = mix(g.flame, 1.0f, in); g.smoke *= 1 - in; g.dye *= 1 - in; g.heat = max(g.heat, 1.2 * min(1.6f * s, 1.0f)); g.expand += 1.4 * s;
    burn_in_air(g, at.dt, P.burn, P.hot, P.sooty, 0.7);
    cool(g, at.dt, P.cool);
    g.dye *= exp(-1.2 * at.dt);
    // Outside soot thins out slowly.
    g.smoke *= exp(-0.05 * at.dt);
}
void push(thread float3 &v, Gas g, Point at, constant Params &P) {
    v.z += P.lift * min(g.heat, 1.4f) * at.dt;
    // Smoke that no longer glows is still warm.
    v.z += 1.6 * saturate(3 * g.smoke) * at.dt;
    v += P.stir * at.dt * saturate(g.heat + g.smoke) * turbulence(at.p, at.time, 0.9);
    // Wind over the roof, hardly any near the ground.
    v.x += (P.wind * smoothstep(1.5, 5.0, at.p.z) - v.x) * 0.5 * smoothstep(2.8, 3.6, at.p.z) * at.dt;
}
void look(thread Look &l, Gas g, Point at, constant Params &P) {
    float sheet = P.flame * burning(g) + 5 * bed(at.p, at.time, P), soot = P.soot * g.smoke;
    float3 light = P.bright * blackbody(P.kelvin + 1000 * min(g.heat, 1.25f));
    // Soot lets red through best.
    light *= mix(float3(1), float3(1, 0.75, 0.6), smoothstep(0.1, 0.7, g.smoke));
    l.density = sheet + soot;
    l.glow = sheet * light + soot * float3(0.02, 0.005, 0.0015);
}
