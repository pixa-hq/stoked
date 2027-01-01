// The finest of what the grains tear loose: it leaves them with their speed, rides the air they stir up, drifts and thins out.
// `powder` in a grains step makes this gas by itself; the engine fills in P.much, how much light a square meter torn open keeps off.
void react(thread Gas &g, Point at, constant Params &P) {
    // It comes off in puffs, not evenly.
    float puffs = max(0.0f, 1 + 1.6f * noise(at.p * 22, at.time * 8, 3) + 0.8f * noise(at.p * 60, at.time * 14, 5));
    g.smoke = min(g.smoke + P.much * at.broke * puffs * at.dt, 3.0f) * exp(-P.fades * at.dt);
}
void push(thread float3 &v, Gas g, Point at, constant Params &P) {
    float there = min(g.smoke, 1.0f);
    // Air beside a tear is dragged along by grains far too few to fill a cell.
    v += (at.solid_v - v) * min(at.broke * at.dt * 0.02f, 0.5f);
    v += at.dt * there * 3 * turbulence(at.p, at.time, 0.12f); v.z -= P.falls * 4 * there * at.dt;
}
void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = 10 * g.smoke; }
