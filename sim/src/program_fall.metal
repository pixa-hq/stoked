// ---- What falls out of the smoke. And off the things that move. Compiled only for a program with `lose`.
// A cell gives up what the program says; the loss gathers in the account of its block of coarse cells until it is a
// load, which one speck then carries down and gives back as a trail. So smoke changes place and nothing is lost. Loads
// are whole numbers and the specks are numbered by counting along the grid: the same result every time. Accounts, one a
// block, sixteen numbers: what this step brought (load, dyed load, speed of what fell (three), size, meters it takes to
// give the load back), specks born so far, and the carry.
struct EngineFall {
    float unit, load;
    int cells, most;
    int groups_cells, groups_most;
    int step, block, bodies;
    float since;
}; // block: motion cells along the side of an account
struct EngineLoad {
    float left, back, dye, all;
}; // cubic meters at smoke 1; meters; share; what it began with
constant int ENGINE_GROUP = 4096;
static int3 engine_blocks(constant EngineEnv &e, constant EngineFall &f) {
    return (e.coarse.xyz + f.block - 1) / f.block;
}
// Whole numbers, so that the order of adding does not matter. A cell that gives little adds far less than one to some
// of them: what is left over is drawn, or slow fallout would have no size, no speed and no way to go. They hold one
// step only: some hundred loads at 200 m/s, a grain radius of 1 m or 1000 m of way. `user_due` then moves them into the
// carry of the account, which has room for as much as may wait.
constant float ENGINE_SPEED = 16, ENGINE_SIZE = 64, ENGINE_BACK = 0.015625;
// The carry: whole loads and what is left of one, in units, so that no smoke is lost however long it waits; and the
// sums for the means, in loads.
struct EngineCarry {
    int loads, units;
    float dye, size, back, x, y, z;
};
constant int ENGINE_ACCOUNT = 16, ENGINE_UNITS = 65536;
static int engine_whole(float x, uint2 who, uint salt) { return int(floor(x + engine_draw(who.x, who.y, salt))); }
static void engine_owe(device atomic_int *owed, constant EngineFall &f, int cell, float load, float dye, float3 v,
                       float size, float back, uint2 who) {
    float n = load / f.unit;
    if (!(n > 0)) return;
    device atomic_int *a = owed + ENGINE_ACCOUNT * cell;
    float3 m = clamp(v, -200.0f, 200.0f) * n / ENGINE_SPEED;
    atomic_fetch_add_explicit(&a[0], engine_whole(n, who, 10), memory_order_relaxed);
    atomic_fetch_add_explicit(&a[1], engine_whole(n * dye, who, 11), memory_order_relaxed);
    for (int i = 0; i < 3; i++)
        atomic_fetch_add_explicit(&a[2 + i], engine_whole(m[i], who, 12 + i), memory_order_relaxed);
    atomic_fetch_add_explicit(&a[5], engine_whole(n * clamp(size, 0.0f, 1.0f) * ENGINE_SIZE, who, 15),
                              memory_order_relaxed);
    atomic_fetch_add_explicit(&a[6], engine_whole(n * clamp(back, 0.01f, 1000.0f) * ENGINE_BACK, who, 16),
                              memory_order_relaxed);
}
// Runs on the listed tiles, after `user_trails`.
kernel void user_lose(constant EngineEnv &e [[buffer(0)]], constant Params &P [[buffer(1)]],
                      constant EngineFall &f [[buffer(2)]], texture3d<float> engine_random [[texture(5)]],
                      texture3d<float> engine_filled [[texture(6)]], texture3d<float> engine_harm [[texture(7)]],
                      device const uchar *solid [[buffer(5)]], device const uchar *awake [[buffer(3)]],
                      device atomic_int *owed [[buffer(4)]], device const uint *list [[buffer(7)]],
                      texture3d<float> big [[texture(0)]], texture3d<float, access::read_write> x [[texture(1)]],
                      uint3 group [[threadgroup_position_in_grid]], uint3 inner [[thread_position_in_threadgroup]]) {
    uint t0 = list[group.x];
    uint3 id = uint3(t0, t0 >> 10, t0 >> 20) % 1024 * 8 + inner;
    int3 c = int3(id), n = e.fine.xyz, t = c / 8, m = e.coarse.xyz;
    if (!awake[(t.z * e.tiles_y + t.y) * e.tiles_x + t.x] || solid[(c.z * n.y + c.y) * n.x + c.x]) return;
    float4 now = x.read(id);
    if (now.x < 1e-4) return;
    float room = e.fine_h * e.fine_h * e.fine_h;
    float3 at = (float3(c) + 0.5) * e.fine_h;
    Point q{e.origin.xyz + at, big.sample(engine_linear, at / (float3(n) * e.fine_h)).xyz, e.time, e.dt, e.frame};
    engine_near(q, e, engine_filled, engine_harm);
    Parent w{SMOKE, 0.5f * e.fine_h, now.x * room, now.x, now.w / now.x, now.y, q.v, float3(0)};
    Loss l = EngineProgram{engine_random}.lose(w, q, P);
    float share = saturate(engine_ok(l.grit) * e.dt / w.holds);
    if (!(share > 0)) return;
    // What the 16 bits really lose is what falls.
    float4 next = engine_drawn(float4(now.x * (1 - share), now.y, now.z, now.w * (1 - share)), id, e.time);
    next.xw = float2(half2(next.xw));
    x.write(next, id);
    float lost = max(now.x - next.x, 0.0f) * room;
    if (lost <= 0) return;
    int3 b = c / (n / m) / f.block;
    m = engine_blocks(e, f);
    engine_owe(owed, f, (b.z * m.y + b.y) * m.x + b.x, lost, saturate((now.w - next.w) / (now.x - next.x)), q.v, l.size,
               l.back, uint2((c.z * n.y + c.y) * n.x + c.x, f.step));
}
// Accounts that make a load. The size of a load is drawn, or neighbors in even smoke would all let go at once; and what
// stays small for long goes in the end too.
kernel void user_due(constant EngineEnv &e [[buffer(0)]], constant EngineFall &f [[buffer(2)]],
                     device int *owed [[buffer(4)]], device uchar *flags [[buffer(8)]],
                     uint i [[thread_position_in_grid]]) {
    if (int(i) >= f.cells) {
        flags[i] = 0;
        return;
    }
    device int *o = owed + ENGINE_ACCOUNT * i;
    device EngineCarry &c = *(device EngineCarry *)(o + 8);
    if (o[0] > 0) {
        c.loads += o[0] / ENGINE_UNITS;
        c.units += o[0] % ENGINE_UNITS;
        if (c.units >= ENGINE_UNITS) {
            c.units -= ENGINE_UNITS;
            c.loads++;
        }
        float one = 1.0f / ENGINE_UNITS;
        c.dye += o[1] * one;
        c.x += o[2] * one * ENGINE_SPEED;
        c.y += o[3] * one * ENGINE_SPEED;
        c.z += o[4] * one * ENGINE_SPEED;
        c.size += o[5] * one / ENGINE_SIZE;
        c.back += o[6] * one / ENGINE_BACK;
        for (int k = 0; k < 7; k++) o[k] = 0;
    }
    float load = (c.loads + c.units / float(ENGINE_UNITS)) * f.load;
    flags[i] = load > 0 && (load >= f.load * (0.5f + engine_draw(i, o[7], 1)) ||
                            engine_draw(i, f.step, 2) < 2 * e.dt * load / f.load);
}
kernel void user_spare(constant EngineFall &f [[buffer(2)]], device const EngineLoad *loads [[buffer(3)]],
                       device uchar *flags [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    flags[f.groups_cells * ENGINE_GROUP + i] = int(i) < f.most && !(loads[i].left > 0);
}
kernel void user_tally(device const uchar *flags [[buffer(8)]], device uint *sums [[buffer(9)]],
                       uint i [[thread_position_in_grid]]) {
    uint s = 0;
    for (int k = 0; k < ENGINE_GROUP; k++) s += flags[i * ENGINE_GROUP + k];
    sums[i] = s;
}
// Sums become what comes before each group. After the last of each part stands its total.
kernel void user_rank(constant EngineFall &f [[buffer(2)]], device const uint *sums [[buffer(9)]],
                      device uint *before [[buffer(10)]], uint i [[thread_position_in_grid]]) {
    uint s = 0;
    for (int k = 0; k < f.groups_cells; k++) {
        before[k] = s;
        s += sums[k];
    }
    before[f.groups_cells] = s;
    s = 0;
    for (int k = 0; k < f.groups_most; k++) {
        before[f.groups_cells + 1 + k] = s;
        s += sums[f.groups_cells + k];
    }
    before[f.groups_cells + 1 + f.groups_most] = s;
}
kernel void user_fill(constant EngineEnv &e [[buffer(0)]], constant EngineFall &f [[buffer(2)]],
                      device EngineBit *bits [[buffer(5)]], device EngineLoad *loads [[buffer(3)]],
                      device int *owed [[buffer(4)]], device const uchar *flags [[buffer(8)]],
                      device const uint *before [[buffer(10)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= f.cells || !flags[i]) return;
    int g = i / ENGINE_GROUP;
    uint r = before[g];
    for (int k = g * ENGINE_GROUP; k < int(i); k++) r += flags[k];
    device const uint *free = before + f.groups_cells + 1;
    if (r >= free[f.groups_most]) return; // no speck to spare: it waits
    int a = 0, b = f.groups_most - 1;
    while (a < b) {
        int m = (a + b + 1) / 2;
        if (free[m] <= r)
            a = m;
        else
            b = m - 1;
    }
    device const uchar *part = flags + (f.groups_cells + a) * ENGINE_GROUP;
    uint left = r - free[a];
    int k = 0;
    while (true) {
        if (part[k]) {
            if (left == 0) break;
            left--;
        }
        k++;
    }
    int slot = a * ENGINE_GROUP + k;
    device int *o = owed + ENGINE_ACCOUNT * i;
    device EngineCarry &w = *(device EngineCarry *)(o + 8);
    int3 m = engine_blocks(e, f), c = int3(i % m.x, i / m.x % m.y, i / (m.x * m.y));
    float n = w.loads + w.units / float(ENGINE_UNITS);
    float3 spot = float3(engine_draw(i, f.step, 3), engine_draw(i, f.step, 4), engine_draw(i, f.step, 5));
    loads[slot] = EngineLoad{n * f.load, max(w.back / n, 0.01f), saturate(w.dye / n), n * f.load};
    bits[slot] =
        EngineBit{float4(e.origin.xyz + min((float3(c) + spot) * f.block, float3(e.coarse.xyz) - 0.01f) * e.coarse_h,
                         max(w.size, 0.0f) / n),
                  float4(float3(w.x, w.y, w.z) / n, 0), float4(e.color.rgb, 1e6)};
    w = EngineCarry{0, 0, 0, 0, 0, 0, 0, 0};
    o[7]++;
}
// Pieces, debris, grains and drops: `weight` tells how many a body stands for. What it loses starts behind it, in the
// first free place: its middle is inside something solid.
struct EngineBody {
    float4 p, v, more;
}; // radius; weight; kind, number, cubic meters
kernel void user_strew(constant EngineEnv &e [[buffer(0)]], constant Params &P [[buffer(1)]],
                       constant EngineFall &f [[buffer(2)]], texture3d<float> engine_random [[texture(5)]],
                       texture3d<float> engine_filled [[texture(6)]], texture3d<float> engine_harm [[texture(7)]],
                       device const uchar *solid [[buffer(3)]], device atomic_int *owed [[buffer(4)]],
                       device atomic_uint *trails [[buffer(5)]], device const EngineBody *bodies [[buffer(7)]],
                       device atomic_uint *held [[buffer(8)]], device atomic_uint *ends [[buffer(9)]],
                       texture3d<float> big [[texture(0)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= f.bodies) return;
    EngineBody b = bodies[i];
    float3 v = b.v.xyz, p = b.p.xyz + v * (e.time - e.dt - f.since), size = float3(e.coarse.xyz) * e.coarse_h,
           uvw = (p - e.origin.xyz) / size;
    if (any(uvw < 0) || any(uvw >= 1)) return;
    float3 air = big.sample(engine_linear, uvw).xyz;
    Point q{p, air, e.time, e.dt, e.frame};
    engine_near(q, e, engine_filled, engine_harm);
    Parent w{int(b.more.x), b.p.w, b.more.z, 0, 0, 0, v, v - air};
    Loss l = EngineProgram{engine_random}.lose(w, q, P);
    float dust = max(engine_ok(l.dust), 0.0f) * e.dt * b.v.w, grit = max(engine_ok(l.grit), 0.0f) * e.dt * b.v.w;
    if (!(dust + grit > 0)) return;
    uint who = uint(b.more.y);
    float3 any_way =
               float3(engine_draw(who, f.step, 6), engine_draw(who, f.step, 7), engine_draw(who, f.step, 8)) * 2 - 1,
           back = any_way - w.wind / max(length(w.wind), 1e-3f);
    back /= max(length(back), 1e-3f);
    int3 n = e.fine.xyz, c = 0;
    float3 at = 0;
    bool open = false;
    for (float far = 1; far < 5 && !open; far *= 1.5) {
        at = p + back * b.p.w * far;
        c = int3(floor((at - e.origin.xyz) / e.fine_h));
        if (any(c < 0) || any(c >= n)) break;
        open = !solid[(c.z * n.y + c.y) * n.x + c.x];
    }
    atomic_fetch_add_explicit(&ends[open ? 2 : 3], uint((dust + grit) / f.load * 256 + engine_draw(who, f.step, 9)),
                              memory_order_relaxed);
    if (!open) return;
    float3 way = v * e.dt;
    float len = max(length(way), 1e-6f);
    if (dust > 0) engine_trail(e, trails, held, at, way, dust / len, saturate(l.dye));
    if (grit > 0) {
        int3 m = engine_blocks(e, f), k = c / (n / e.coarse.xyz) / f.block;
        engine_owe(owed, f, (k.z * m.y + k.y) * m.x + k.x, grit, saturate(l.dye), v, l.size, l.back,
                   uint2(who, f.step));
    }
}
// They fall, and give their load back evenly over `back` meters. What reaches the ground or leaves the box with a load
// is counted: landed, gone, in units of a load / 256.
kernel void user_drop(constant EngineEnv &e [[buffer(0)]], constant EngineFall &f [[buffer(2)]],
                      texture3d<float> big [[texture(0)]], device EngineBit *bits [[buffer(9)]],
                      device EngineLoad *loads [[buffer(3)]], device atomic_uint *trails [[buffer(4)]],
                      device atomic_uint *held [[buffer(5)]], device const uchar *solid [[buffer(7)]],
                      device atomic_uint *ends [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= f.most || !(loads[i].left > 0)) return;
    EngineLoad l = loads[i];
    EngineBit x = bits[i];
    float3 size = float3(e.coarse.xyz) * e.coarse_h;
    Bit b{x.p.xyz, x.v.xyz, x.color.xyz, x.p.w, x.v.w, x.color.w};
    float3 uvw = (b.p - e.origin.xyz) / size;
    EngineProgram{big}.hurl(b, big.sample(engine_linear, uvw).xyz, e.dt, max(4000 * b.size, 0.01f));
    float3 way = b.v * e.dt;
    float far = max(length(way), 1e-9f), give = l.all * far / l.back;
    bool last = give >= 0.99f * l.left;
    if (last) give = l.left;
    engine_trail(e, trails, held, b.p, way, give / far, l.dye);
    b.p += way;
    b.age += e.dt;
    l.left = last ? 0 : l.left - give;
    float3 to = (b.p - e.origin.xyz) / e.fine_h;
    int3 c = int3(floor(to)), n = e.fine.xyz;
    bool out = any(c < 0) || any(c >= n);
    if (l.left > 0 && (out || solid[(c.z * n.y + c.y) * n.x + c.x])) {
        atomic_fetch_add_explicit(&ends[out && c.z >= 0 ? 1 : 0], uint(l.left / f.load * 256 + 0.5f),
                                  memory_order_relaxed);
        l.left = 0;
    }
    loads[i] = l;
    bits[i] = EngineBit{float4(b.p, b.size), float4(b.v, b.age), float4(b.color, l.left > 0 ? 1e6 : 0.0)};
}
