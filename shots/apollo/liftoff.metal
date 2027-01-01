/*{
  "scene": "set.blend", "layers": ["ignition.metal", "frost.metal"], "bits": 30000,
  "min": [-176, -80, 0], "size": [352, 160, 160], "open": [true, true, true, true, false, true],
  "cell": 0.75, "carry": "old", "ratio": 2, "steps": 6, "curl": 2.5, "wisps": 0.4,
  "smoke_color": [0.93, 0.78, 0.44], "forward": 0.4, "haze": 6, "white": [0.957, 0.867, 0.968], "film": 0.7,
  "follow": {"rocket": "/Set/Rocket"},
  "controls": {"speed": 180, "life": 1.0, "boil": 4.5, "fling": 215, "dust": 18, "fire": 4.2, "thickness": 0.065, "stir": 60, "rise": 1.1, "frost": 1.1}
}*/
// Apollo 11: five engines fire through the launcher onto the deflector, and the trench throws
// the fire out both ways. Matched to National Archives reel 255-S-4655.

// Film: glow under the deck at 0.2 s, full thrust near 0.9 s.
static float throttle(float time) { return mix(0.3 * smoothstep(0.05, 0.4, time), 1.0, smoothstep(0.82, 1.05, time)); }

// The exhaust column, from the nozzles down to the deflector. q: from the middle of the nozzle exits.
static float column(float3 q, float z) { return q.z > 0.5 ? 0 : smoothstep(5.9, 4.9, length(q.xy)) * smoothstep(10.0, 14.0, z); }

// The part of it you see: a stiff, hard-edged bar at full brightness for 40 m, fraying only far
// down, and splayed out where it meets the deck. Gas passes at 240 m/s, so nothing in it lingers.
static float plume(float3 q, float z, float time) {
    float down = -q.z;
    if (down < -0.2 || z < 30) return 0;
    float torn = smoothstep(36.0, 80.0, down), a = 240 * time;
    float r = length(q.xy - 0.7 * torn * float2(noise(float3(0, 3, (q.z + a) / 30), 51), noise(float3(7, 0, (q.z + a) / 30), 52)));
    r += (0.12 + 1.3 * torn) * noise(float3(q.xy / 4, (q.z + a) / 22), 53) + (0.10 + 0.7 * torn) * noise(float3(q.xy / 1.8, (q.z + a) / 9), 54);
    float edge = 5.9 + 0.7 * smoothstep(0.0, 10.0, down) - 0.4 * smoothstep(26.0, 40.0, down) + 1.3 * torn + 4.0 * exp((32 - z) / 4) * smoothstep(4.0, 14.0, down);
    return smoothstep(edge + 0.3 + 1.5 * torn, edge - 0.3 - 1.8 * torn, r) * smoothstep(-0.2, 0.15, down);
}

// The two jets the trench makes of it. The left one climbs the ramp; the right one runs out low.
static float jet(float3 p, thread float3 &way) {
    if (abs(p.y) > 14 || p.z > 62) return 0;
    if (p.x > 0) { way = normalize(float3(1, 0, 0.03)); return smoothstep(0.0, 0.5, tube(p, float3(14, 0, 7), float3(118, 0, 10), 9.5)); }
    float3 a = float3(-14, 0, 7), b = float3(-62, 0, 9), c = float3(-98, 0, 25), d = float3(-136, 0, 33);
    float x = tube(p, a, b, 9.5), y = tube(p, b, c, 10), z = tube(p, c, d, 10);
    way = normalize(x > max(y, z) ? b - a : y > z ? c - b : d - c);
    return smoothstep(0.0, 0.5, max3(x, y, z));
}
// Thrust comes in surges that race along the jet.
static float surge(float3 p, float time, float speed) { return 0.5 + 0.5 * noise(float3((abs(p.x) - speed * time) / 26, p.yz / 9), 11); }

// The wall of dust the first shock kicks up over the open trench.
static float curtain(float3 p, float time) {
    float front = 18 + 95 * smoothstep(0.75, 1.6, time);
    return smoothstep(17.0, 24.0, abs(p.x)) * smoothstep(front, front - 15, abs(p.x)) * smoothstep(15.0, 9.0, abs(p.y)) * between(p.z, 15, 24, 5) * smoothstep(2.6, 1.8, time) * smoothstep(-0.3, 0.4, noise(float3(p.x / 7, p.y / 7, time * 4), 42));
}

// Cold vapor, marked with dye so that it stays white: sheets off the tanks, two vents, and the line down the far side of the tower.
static float vapor(float3 p, float3 q, float time) {
    float r = length(q.xy), sum = 0;
    if (r < 7.5 && q.z > 11 && q.z < 74) {
        float tank = 0.6 * between(q.z, 46, 71, 2);   // the lower tank is frost.metal
        float torn = smoothstep(0.0, 0.5, noise(float3(q.xy / 2.2, (q.z + 16 * time) / 6), 21) + 0.4 * noise(float3(q.xy, (q.z + 16 * time) / 2.5), 22));
        sum = 0.35 * smoothstep(6.2, 5.3, r) * tank * torn * smoothstep(1.4, 2.6, time);
    }
    if (r < 14 && q.z > 34 && q.z < 76) sum = max(sum, 0.45 * max(tube(q, float3(5.5, -2, 38.5), float3(7, -3, 39), 1.2), smoothstep(2.0, 4.0, time) * tube(q, float3(5.5, -2, 66), float3(7, -3, 66), 1.2)));
    if (p.x > 28 && p.x < 46 && p.z > 31 && p.z < 116 && abs(p.y) < 8) {
        float down = (114 - p.z) / 80;
        sum = max(sum, 0.8 * smoothstep(0.0, 0.6, tube(p, float3(32.8, 0, 113), float3(36.8, 0, 33), 1.2 + 1.3 * down)) * smoothstep(-0.5, 0.3, noise(float3(p.xy / 3, (p.z + 22 * time) / 9), 23)) * smoothstep(0.8, 3.5, time));
    }
    return sum;
}
static float cold(Gas g) { return saturate(g.dye / max(g.smoke, 1e-3)); }

void react(thread Gas &g, Point at, constant Params &P) {
    float3 q = at.p - float3(P.rocket_x, P.rocket_y, P.rocket_z), way;
    float thrust = throttle(at.time), on = column(q, at.p.z) * thrust, side = jet(at.p, way) * thrust;
    float reach = mix(34.0, 150.0, smoothstep(1.75, 2.9, at.time));
    // Water, dust and scorched concrete near the pad.
    float hot = smoothstep(0.4, 2.5, g.heat), first = exp(-1.3 * max(at.time - 1.5, 0.0)) * thrust;
    g.smoke += P.dust * smoothstep(46.0, 18.0, at.p.z) * smoothstep(0.2, 1.5, g.heat) * (1 - 0.7 * side) * (1 - on) * at.dt;
    // Dust jumps out of the trench along its whole length as the first shock runs down it.
    float dust = 70 * curtain(at.p, at.time) * at.dt;
    // Some of it, at the far left, is water flashing to white steam.
    g.smoke += dust; g.dye += dust * smoothstep(-55.0, -80.0, at.p.x) * smoothstep(0.0, 0.3, noise(at.p / 8 + float3(6 * at.time, 0, 0), 31));
    // Water in the trench flashes to steam; the expanding gas is what throws the clouds outward.
    g.expand += P.boil * (0.1 + 2.0 * first) * side * smoothstep(20.0, 40.0, abs(at.p.x)) * hot;
    g.flame = max(g.flame, smoothstep(reach + 22, reach, abs(at.p.x)) * side * hot * smoothstep(-0.1, 0.7, surge(at.p, at.time, P.fling)) * smoothstep(1.1, 2.0, at.time + 0.8 * smoothstep(50.0, 20.0, abs(at.p.x))));
    // Once the rocket is clear of the deck its exhaust splashes over the top.
    float splash = smoothstep(4.0, 30.0, P.rocket_z - 32) * between(at.p.z, 31, 34, 1) * smoothstep(19.0, 14.0, length(q.xy)) * smoothstep(6.0, 8.0, length(q.xy));
    g.smoke += 7 * splash * at.dt; g.heat = max(g.heat, 1.2 * splash); g.expand += 4 * splash;
    // The first fire dies inside the dust it raises; only at full thrust does it reach the trench ends.
    g.flame *= exp(-70 * smoothstep(reach, reach + 22, abs(at.p.x)) * at.dt);
    // Burns fast in clean air, slower inside the clouds.
    float cloud = smoothstep(95.0, 45.0, at.p.z) * smoothstep(0.1, 0.6, g.smoke) * smoothstep(9.0, 16.0, abs(at.p.x));
    burn(g, at.dt, P.life * mix(0.05, mix(0.2, 0.7, smoothstep(1.6, 3.2, at.time)), cloud), 0, 0.2, 0);
    // The column itself: steady, fading along its length.
    g.flame = max(g.flame, max(on, thrust * plume(q, at.p.z, at.time)) * exp(q.z / 75));
    g.heat = max(g.heat, 6 * on);
    g.expand += 3 * on * smoothstep(-6.0, -4.0, q.z);
    float mist = P.frost * vapor(at.p, q, at.time);
    g.smoke = max(g.smoke, mist); g.dye = max(g.dye, mist);
    // Nothing hangs round the bare column: it drags clean air down with it.
    float round = (1 - plume(q, at.p.z, at.time)) * smoothstep(17.0, 12.0, length(q.xy)) * smoothstep(1.0, -1.0, q.z) * smoothstep(32.0, 37.0, at.p.z);
    g.flame *= exp(-40 * round * at.dt); g.smoke *= exp(-12 * round * at.dt); g.heat *= exp(-12 * round * at.dt);
    g.heat *= exp(-0.45 * at.dt);
    g.smoke *= exp(-(0.02 + 3 * cold(g)) * at.dt); g.dye *= exp(-3 * at.dt);
}
void push(thread float3 &v, Gas g, Point at, constant Params &P) {
    float3 q = at.p - float3(P.rocket_x, P.rocket_y, P.rocket_z), way = 0;
    float thrust = throttle(at.time), on = column(q, at.p.z) * thrust, side = jet(at.p, way) * smoothstep(0.4, 2.0, g.heat) * thrust;
    v.z += P.rise * g.heat * at.dt;
    v += P.stir * at.dt * min(0.05 * g.heat + 0.4 * g.smoke, 1.0) * turbulence(at.p, at.time * 0.5, 26);
    v += P.fling * 4.5 * at.dt * smoothstep(0.1, 0.8, g.smoke) * exp(-1.2 * max(at.time - 1.2, 0.0)) * smoothstep(25.0, 45.0, abs(at.p.x)) * turbulence(at.p, at.time * 2, 11);
    // The splash runs out flat over the deck, furthest to the right.
    float flat = smoothstep(4.0, 30.0, P.rocket_z - 32) * smoothstep(43.0, 34.0, at.p.z) * smoothstep(30.0, 32.0, at.p.z) * smoothstep(5.0, 8.0, length(q.xy)) * smoothstep(42.0, 25.0, length(q.xy)) * smoothstep(0.1, 1.0, g.smoke);
    v.xy = mix(v.xy, normalize(q.xy + float2(5, 0)) * (q.x > 0 ? 58.0 : 34.0), min(6 * flat * at.dt, 1.0));
    // Blown up out of the open trench, the first dust rises as fast as it spreads.
    float up = smoothstep(18.0, 28.0, abs(at.p.x)) * smoothstep(125.0, 100.0, abs(at.p.x)) * smoothstep(48.0, 20.0, at.p.z) * smoothstep(0.5, 0.9, at.time) * smoothstep(2.6, 1.6, at.time);
    v.z += 110 * smoothstep(15.0, 70.0, abs(at.p.x)) * up * saturate(g.smoke) * (0.7 + 0.8 * noise(float3(at.p.x / 13, at.p.y / 9, 3 * at.time), 41)) * at.dt;
    v.z = mix(v.z, (0.25 + 0.75 * smoothstep(20.0, 80.0, abs(at.p.x))) * (38 + 20 * noise(float3(at.p.x / 13, at.p.y / 9, 3 * at.time), 43)), 0.3 * curtain(at.p, at.time));
    // The jets hold their line and their speed; the clouds roll off them.
    float3 shake = turbulence(at.p - way * P.fling * at.time, at.time * 3, 9);
    v = mix(v, way * P.fling * (0.75 + 0.5 * surge(at.p, at.time, P.fling)) + P.fling * 0.2 * shake, 0.4 * side);
    v = mix(v, float3(0, 0, -P.speed), on);
    float mist = saturate(vapor(at.p, q, at.time));
    if (mist > 0.02) v = mix(v, at.p.x > 28 ? float3(1.5, 0, -20) : q.z > 40 && q.x > 5 ? float3(5, -3, -9) : float3(0, 0, -14), 0.5 * mist);
}
void look(thread Look &l, Gas g, Point at, constant Params &P) {
    float3 way, q = at.p - float3(P.rocket_x, P.rocket_y, P.rocket_z);
    float f = g.flame, white = cold(g);
    // The first burst is ragged: thin parts of it are torn away.
    float3 ride = at.p - float3(sign(at.p.x) * 70, 0, 14) * at.time;
    float tear = smoothstep(3.2, 1.9, at.time) * smoothstep(40.0, 85.0, abs(at.p.x)) * (4.5 + 5 * noise(ride / 9, 61) + 3.5 * noise(ride / 4, 62) + 2 * noise(ride / 2, 63));
    g.smoke = max(g.smoke - max(tear, 0.0), 0.0);
    l.density = P.thickness * g.smoke * (1 + 2.5 * white);
    // The first burst is brown dust.
    float early = smoothstep(4.0, 1.5, at.time);
    l.color = mix(mix(float3(0.89, 0.70, 0.36), float3(0.80, 0.67, 0.48), early), l.color, smoothstep(0.5, 3.5, g.heat));
    // Over the deck it is mostly water: cream, not brown.
    l.color = mix(l.color, float3(0.78, 0.71, 0.51), smoothstep(6.0, 8.0, at.time) * smoothstep(75.0, 45.0, abs(at.p.x)) * smoothstep(12.0, 20.0, at.p.z));
    l.color = mix(l.color, mix(float3(0.94, 0.90, 0.84), float3(0.90, 0.80, 0.64), smoothstep(28.0, 31.0, at.p.x)), white);
    float3 hot = mix(float3(1.0, 0.52, 0.17), float3(1.0, 0.78, 0.48), smoothstep(0.25, 0.8, f));
    // White-hot along the jets, violet in the bare column.
    float core = jet(at.p, way) * smoothstep(0.4, 0.9, f);
    hot = mix(hot, float3(1.0, 0.68, 0.72) * 3.8, core);
    float bare = smoothstep(17.0, 14.0, length(q.xy)) * step(q.z, 0.5) * smoothstep(30.0, 33.0, at.p.z) * smoothstep(1.3, 2.0, at.time);
    // Pink-white at the engines, cooling to a clear blue-violet with brighter streaks running down it.
    float down = max(-q.z, 0.0), streak = 1 + (0.15 + 0.5 * smoothstep(32.0, 50.0, down)) * noise(float3(q.xy / 2.2, (q.z + 240 * at.time) / 30), 55);
    float3 violet = mix(float3(0.40, 0.23, 0.40), float3(0.058, 0.052, 0.13), smoothstep(20.0, 50.0, down)) * streak * exp(-down / 130);
    l.glow = P.fire * mix(0.7 * f * hot, 0.24 * plume(q, at.p.z, at.time) * violet, bare);
    // Until full thrust, the fire under the deck belongs to ignition.metal.
    float under = smoothstep(34.0, 26.0, abs(at.p.x)) * smoothstep(33.0, 31.0, at.p.z) * smoothstep(1.7, 1.25, at.time);
    l.glow *= 1 - under; l.density *= 1 - under;
}

// ---- Ice shaken off the cold tanks, and droplets round the stream down the tower.
// Ice lets go a sheet at a time, so chips come in tight bunches that share a birth, a place and a speed.
bool shed(thread Bit &b, uint i, Point at, constant Params &P) {
    float a = chance(i, 1, at.time) - 0.5, c = chance(i, 3, at.time) - 0.5, d = chance(i, 4, at.time) - 0.5, e = chance(i, 5, at.time);
    uint n = 1000000 + i / 14;
    float ba = chance(n, 1, at.time), bh = chance(n, 2, at.time), bc = chance(n, 3, at.time), bd = chance(n, 4, at.time), when = chance(n, 9, at.time);
    if (i < 21000) {            // spray torn off the edge of the tower stream
        if (at.time < 1.8 || when > 0.08 * smoothstep(1.8, 4.0, at.time) * at.dt) return false;
        float down = sqrt(bh), w = 1.0 + 1.3 * down;
        b.p = float3(mix(32.9, 37.0, down) + w + 0.8 * bc, w * (bd * 2 - 1), 113 - 80 * down) + float3(1.1 * a, 1.1 * c, 3.0 * d);
        b.v = float3(0.5 + 3.5 * bc * bc + 0.8 * a, c, -14 - 3 * bd + d);
        b.size = 0.03 + 0.03 * e * e * e; b.life = 0.7 + 0.8 * bd;
        b.color = float3(0.62, 0.55, 0.46);
        return true;
    }
    // Chips off the rocket: a third of them round the fins on the left, the rest down the tanks.
    if (at.time < 1.1 || when > 0.028 * smoothstep(1.1, 2.6, at.time) * smoothstep(11.0, 7.0, at.time) * at.dt) return false;
    bool fins = i % 42 < 14;
    float turn = fins ? PI + 1.6 * (ba - 0.5) : 2 * PI * ba, high = fins ? mix(6.0, 14.0, bh) : bh < 0.7 ? mix(15.0, 39.0, bh / 0.7) : mix(47.0, 66.0, (bh - 0.7) / 0.3);
    float3 out = float3(cos(turn), sin(turn), 0);
    b.p = float3(P.rocket_x, P.rocket_y, P.rocket_z) + out * (5.5 + 0.5 * bc + 0.5 * e) + float3(0.9 * a, 0.9 * c, high + 2.4 * d);
    b.v = out * (0.2 + 1.2 * bc * bc) + float3(0.3 * a, 0.3 * c, 2.36 * max(at.time - 4.29, 0.0) - 7 - 6 * bd + d);
    b.size = 0.04 + 0.06 * pow(e, 4.0); b.life = 1.2 + 0.9 * bd;
    b.color = float3(0.8, 0.76, 0.7);
    return true;
}
void fly(thread Bit &b, float3 air, Point at, constant Params &P) {
    // Solid ice: drops straight, up to about 18 m/s, and hardly feels the wind.
    fall(b, 0.1 * air, at.dt, 1.8);
    if (b.p.z < 32.5 && b.p.x > -30 && b.p.x < 40) b.age = b.life;
}
