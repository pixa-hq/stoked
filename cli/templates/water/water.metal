/*{
  "min": [-2.0, -4.5, 0], "size": [5.4, 9.0, 2.6], "open": [false, true, true, false, false, true],
  "cell": 0.03, "detail": 2, "pools": ["/Set/Water"],
  "spray": 0.3, "foam": 1.8, "aerate": 0.45, "mist": 0.15, "drop": 0.0022,
  "clear": [1.6, 3.2, 3.4], "murk": [0.030, 0.045, 0.040],
  "controls": {"start": 2.0, "after": 0.35}
}*/
// The water behind the gate falls forward by its own weight; then the channel goes on running from the back.
//   start  how fast the water already runs toward the camera in frame 1, m/s
//   after  depth of what keeps coming in at the back, meters; 0 for none
// More water: make the body `Water` in build_set.py higher or longer. Which way light goes in it: `clear`, meters for red, green, blue.
static bool pour(thread float3 &v, Point at, constant Params &P) {
    if (at.p.y < 4.35 || at.p.x > 2.0 || at.p.z > P.after * (1 + 0.2 * noise(float3(at.p.x * 1.5, at.time * 2, 0)))) return false;
    v = float3(0.2 * noise(float3(at.p.x * 2, at.time * 3, 4), 5), -2.2, 0);
    return true;
}
static void push(thread float3 &v, Point at, constant Params &P) {
    if (at.time < 1.5 * at.dt) v.y = -P.start;
}
