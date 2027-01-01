/*{ "relief": 0,
 "min": [-2.04, 0.525, 0.0], "size": [3.6, 7.2, 1.68], "open": [false, true, true, true, true, true],
 "cell": 0.009, "detail": 2, "lively": 0.85,
 "spray": 3, "foam": 6, "grains": 4000000, "froth": 0.11, "aerate": 1, "arrives": 0.95, "whiteness": 0, "mist": 0.04, "drop": 0.004,
 "clear": [4, 5, 5], "murk": [0.05, 0.05, 0.055], "rests": 12, "wet": [0.66, 0.68, 0.72], "dries": 90,
 "controls": {"start": 0.19, "peak": 0.29, "hold": 0.7, "end": 1.0, "high": 0.31, "speed": 3.6, "floor": 0.96, "ledge": 0.911, "sheet": 0.045, "wander": 0.4,
  "back": 7.2, "left": -1.15, "right": -0.55, "aim": 0.3, "tail": 0.08, "dry": 2.8, "rock": 0.4, "pit": 1, "lumps": 0.6}
}*/
// The wave broke out at sea. What reaches us is its surge: a slab of water crossing the shelf behind the rocks, white already,
// deep for less than a second, then ever less until the ledge has run out. After that only old foam creeps over it.
static float depth(float time, constant Params &P) {
    float up = smoothstep(P.start, P.peak, time), down = 1 - smoothstep(P.hold, P.end, time);
    return P.high * up * mix(P.tail, 1.0, down) * (1 - smoothstep(P.end, P.dry, time));
}
static bool pour(thread float3 &v, Point at, constant Params &P) {
    float3 p = at.p; if (p.y < P.back) return false;
    // Broken water has no flat top and no straight sides. The lumps ride in with it.
    float3 q(p.x, p.y + P.speed * at.time, 0.6 * at.time);
    float lump = 0.6 * noise(q * 4.3, 31) + 0.3 * noise(q * 9.7, 33) + 0.2 * noise(q * 21, 35), ragged = 0.16 * noise(float3(at.time * 2.3, p.y * 3, p.z * 4), 37);
    // Between waves a thin sheet with old foam on it wanders over the whole ledge, thinner towards its ends.
    float ends = smoothstep(P.left - 0.1, P.left + 0.25, p.x + ragged) * smoothstep(0.95, 0.45, p.x + ragged);
    float rest = P.ledge + P.sheet * ends * (p.x > P.right ? 1.3 : 1.0) * (1 + 0.5 * noise(float3(p.x * 3.07, at.time, 0), 21) + P.lumps * lump);
    if (ends > 0 && p.z < rest) { v = float3(0.1 * noise(float3(p.x * 2, at.time, 3), 23), -P.wander, 0); if (p.x > P.right || at.time > P.dry) return true; }
    float sides = smoothstep(P.left - 0.12, P.left + 0.12, p.x + ragged) * smoothstep(P.right + 0.2, P.right - 0.15, p.x + ragged);
    float d = depth(at.time, P) * sides * (1 + 0.35 * noise(float3(p.x * 2.27, at.time * 3, 0)) + P.lumps * lump);
    float top = mix(rest, P.floor + d, smoothstep(0.0, 0.06, d));
    if (sides <= 0 || d <= 0 || p.z > top) return p.z < rest && ends > 0;
    float fast = mix(0.8, P.speed, saturate(d / P.high));
    v = float3(P.aim + 0.3 * noise(float3(p.x * 2, p.z * 4, at.time * 4), 5), -fast * (1 + 0.25 * noise(float3(p.x * 3, p.z * 5, at.time * 5), 9)), 0.15 * noise(float3(p.x * 3, p.z * 5, at.time * 5), 13));
    return true;
}
// The rock is rougher than any cell can show: it holds back what runs close over it, the harder the faster. The gully's floor, below 0.4 m, is full
// of loose stones and wood: `pit` times as rough as the chute.
static void push(thread float3 &v, Point at, constant Params &P) {
    v /= 1 + at.dt * P.rock * mix(P.pit, 1.0, smoothstep(0.25, 0.5, at.p.z)) * length(at.v) * exp(-max(at.wall, 0.0f) / 0.03);
}
