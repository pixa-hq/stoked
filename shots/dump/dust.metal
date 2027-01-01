/*{
  "min": [-3.5, -4, -0.1], "size": [11, 9, 6], "open": [true, true, true, true, false, true],
  "cell": 0.07, "ratio": 2, "steps": 3, "curl": 0.3, "wisps": 0.5, "falling": 60000, "load": 0.0001,
  "smoke_color": [0.31, 0.25, 0.205], "forward": 0.3,
  "controls": {"fines": 0.3, "threads": 1, "thick": 200, "settle": 0.9, "heavy": 1}
}*/
// Fine soil the falling load gives off: every falling grain leaves some along its way, and some that falls out of the stream as threads. It goes down with the stream, rolls out where that lands, and soon settles.
void react(thread Gas &g, Point at, constant Params &P) { g.smoke = min(g.smoke, 3.0) * exp(-P.settle * at.dt); }
Loss lose(Parent w, Point at, constant Params &P) {
    if (w.kind != GRAIN) return Loss{0, 0, 0, 0, 0};
    // Nothing comes off what lies, or slides as one; the faster the air passes a grain, the more.
    float much = w.holds * max(0.0f, length(w.wind) - 1.0f);
    return Loss{P.fines * much, P.threads * much, 0.0002, 0.7, 0};
}
void push(thread float3 &v, Gas g, Point at, constant Params &P) {
    v.z -= P.heavy * min(P.thick * g.smoke, 3.0) * at.dt;
    v += at.dt * min(P.thick * g.smoke, 1.0) * 5 * turbulence(at.p, at.time, 1.2);
}
void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = P.thick * g.smoke; }
