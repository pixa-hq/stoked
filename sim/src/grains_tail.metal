struct EngineBed {
    int4 nb;
    float4 origin, gravity;
    float h, dt, mass, pad;
    uint step, count, room, kinds;
};
struct EngineSpot {
    packed_float3 x;
    uint id;
};
struct EngineMotion {
    packed_float3 v, a, b, c;
};
struct EngineTrait {
    uint born;
    float vary, dense;
    uint kind;
};
struct EngineNow {
    float time, dt, frame;
    uint first, starting;
};
kernel void user_grains(constant EngineBed &s [[buffer(0)]], constant EngineNow &now [[buffer(1)]],
                        constant Params &P [[buffer(2)]], device EngineSpot *spot [[buffer(3)]],
                        device EngineMotion *motion [[buffer(4)]], device EngineTrait *trait [[buffer(5)]],
                        device const float *dist [[buffer(6)]], texture3d<float> engine_random [[texture(5)]],
                        uint k [[thread_position_in_grid]]) {
    uint i = now.first + k;
    EngineTrait t = trait[i];
    if (t.born == 0xffffffff || (t.kind & 0x80000000) || (now.starting ? false : t.born > s.step)) return;
    float3 x = float3(spot[i].x), v = float3(motion[i].v);
    int3 c = int3(rint(x)), n = s.nb.xyz * 4;
    Grain g{s.origin.xyz + x * s.h, v, t.vary, t.dense, t.kind & 0xffff, spot[i].id, false};
    Point at{g.p, v, now.time, now.dt, now.frame, dist[(ulong(c.z) * n.y + c.y) * n.x + c.x]};
    EngineProgram program{engine_random};
    if (now.starting) {
        if (!program.emit(g, at, P)) g.gone = true;
    } else
        program.push(g, at, P);
    if (g.gone) {
        trait[i].born = 0xffffffff;
        return;
    }
    if (all(isfinite(g.v))) motion[i].v = packed_float3(g.v);
    if (isfinite(g.bond)) trait[i].vary = max(g.bond, 0.0);
}
