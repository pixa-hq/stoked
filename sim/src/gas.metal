#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)

// Every field shares one layout: (n + 2)^3 with a ghost layer. Cell c lives at c + 1.
struct Dims {
    int3 n;
    float h;
    int open;
}; // one bit per open side, -x +x -y +y -z +z
struct Step {
    float dt, lift, weight, cooling, fade, flame_life, burn_heat, burn_soot, burn_expansion, curl, turbulence, eddy,
        time;
};
struct Field {
    int3 size;
    int axis;
    float calm;
}; // axis 0-2 for a face array, 3 for cells; `calm`: see `fine`

static inline int at(int3 c, int3 n) { return ((c.z + 1) * (n.y + 2) + c.y + 1) * (n.x + 2) + c.x + 1; }
static inline float3 offset(int axis) {
    return float3(axis == 0 ? 0.0 : 0.5, axis == 1 ? 0.0 : 0.5, axis == 2 ? 0.0 : 0.5);
}

// Trilinear sample at p, in cells from the grid corner (value only).
static float pick_val(device const float *f, int3 n, int3 size, float3 p) {
    p = clamp(p, 0.0, float3(size - 1));
    int3 c = min(int3(p), size - 2);
    float3 t = p - float3(c);
    int i = at(c, n), row = n.x + 2, slab = row * (n.y + 2);
    float4 a = float4(f[i], f[i + row], f[i + slab], f[i + slab + row]);
    float4 b = float4(f[i + 1], f[i + row + 1], f[i + slab + 1], f[i + slab + row + 1]);
    float4 x = a + (b - a) * t.x;
    float2 y = x.xz + (x.yw - x.xz) * t.y;
    return y.x + (y.y - y.x) * t.z;
}
// Min/max of the 8 surrounding samples at p (range only, skips trilinear lerp).
static float2 pick_range(device const float *f, int3 n, int3 size, float3 p) {
    p = clamp(p, 0.0, float3(size - 1));
    int3 c = min(int3(p), size - 2);
    int i = at(c, n), row = n.x + 2, slab = row * (n.y + 2);
    float4 a = float4(f[i], f[i + row], f[i + slab], f[i + slab + row]);
    float4 b = float4(f[i + 1], f[i + row + 1], f[i + slab + 1], f[i + slab + row + 1]);
    float4 lo = min(a, b), hi = max(a, b);
    return float2(min(min(lo.x, lo.y), min(lo.z, lo.w)), max(max(hi.x, hi.y), max(hi.z, hi.w)));
}
// 1 inside; falls to 0 one cell beyond the outermost sample `o` on an open side, where the air is still and clean.
static float still(constant Dims &d, float3 p, float3 o) {
    float k = 1;
    for (int a = 0; a < 3; a++) {
        float low = d.open >> (2 * a) & 1 ? o[a] - p[a] : 0.0,
              high = d.open >> (2 * a + 1) & 1 ? p[a] - float(d.n[a]) + o[a] : 0.0;
        k *= 1 - saturate(max(low, high));
    }
    return k;
}
struct Flow {
    device const float *u, *v, *w;
};
static float3 flow(thread const Flow &f, constant Dims &d, float3 p) {
    return float3(pick_val(f.u, d.n, d.n + int3(1, 0, 0), p - float3(0, 0.5, 0.5)),
                  pick_val(f.v, d.n, d.n + int3(0, 1, 0), p - float3(0.5, 0, 0.5)),
                  pick_val(f.w, d.n, d.n + int3(0, 0, 1), p - float3(0.5, 0.5, 0))) /
           d.h;
}
// Flow at a grid point, where trilinear weights reduce to exact averages.
static float3 flow_at(thread const Flow &f, constant Dims &d, int3 c, int axis) {
    // Stay in range at the open sides, as the clamped sampler does.
    int row = d.n.x + 2, slab = row * (d.n.y + 2);
    if (axis == 3) {
        int i = at(c, d.n);
        return 0.5 * float3(f.u[i] + f.u[i + 1], f.v[i] + f.v[i + row], f.w[i] + f.w[i + slab]) / d.h;
    }
    if (c[axis] == 0 || c[axis] == d.n[axis]) return flow(f, d, float3(c) + offset(axis));
    int i = at(c, d.n);
    int s = axis == 0 ? 1 : axis == 1 ? row : slab;
    float3 r;
    r.x = axis == 0 ? f.u[i] : 0.25 * (f.u[i] + f.u[i + 1] + f.u[i - s] + f.u[i - s + 1]);
    r.y = axis == 1 ? f.v[i] : 0.25 * (f.v[i] + f.v[i + row] + f.v[i - s] + f.v[i - s + row]);
    r.z = axis == 2 ? f.w[i] : 0.25 * (f.w[i] + f.w[i + slab] + f.w[i - s] + f.w[i - s + slab]);
    return r / d.h;
}
static float3 back(thread const Flow &f, constant Dims &d, float3 p, float3 here, float dt) {
    return p - flow(f, d, p - here * (0.5 * dt)) * dt;
}

kernel void advect_first(constant Dims &d [[buffer(0)]], constant float &dt [[buffer(1)]],
                         constant Field &q [[buffer(2)]], device const float *u [[buffer(3)]],
                         device const float *v [[buffer(4)]], device const float *w [[buffer(5)]],
                         device const float *in [[buffer(6)]], device float *out [[buffer(7)]],
                         uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id);
    Flow f{u, v, w};
    float3 o = offset(q.axis);
    out[at(c, d.n)] = pick_val(in, d.n, q.size, back(f, d, float3(c) + o, flow_at(f, d, c, q.axis), dt) - o);
}
kernel void advect_second(constant Dims &d [[buffer(0)]], constant float &dt [[buffer(1)]],
                          constant Field &q [[buffer(2)]], device const float *u [[buffer(3)]],
                          device const float *v [[buffer(4)]], device const float *w [[buffer(5)]],
                          device const float *in [[buffer(6)]], device const float *once [[buffer(7)]],
                          device float *out [[buffer(8)]], device const uchar *solid [[buffer(9)]],
                          uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id);
    Flow f{u, v, w};
    float3 o = offset(q.axis), p = float3(c) + o;
    float3 here = flow_at(f, d, c, q.axis);
    int i = at(c, d.n);
    float first = once[i];
    if (here.x == 0.0f && here.y == 0.0f && here.z == 0.0f) {
        out[i] = first;
        return;
    }
    float3 from = back(f, d, p, here, dt);
    float keep = still(d, from, o);
    if (keep < 1) {
        out[i] = first * keep;
        return;
    }
    if (solid[at(clamp(int3(floor(from)), int3(0), d.n - 1), d.n)]) {
        out[i] = first;
        return;
    }
    float3 to = back(f, d, p, here, -dt);
    if (solid[at(clamp(int3(floor(to)), int3(0), d.n - 1), d.n)]) {
        out[i] = first;
        return;
    }
    float2 range = pick_range(in, d.n, q.size, from - o);
    float better = first + 0.5 * (in[i] - pick_val(once, d.n, q.size, to - o));
    out[i] = better < range.x || better > range.y ? first : better;
}
// The same for motion with `billows`. Falling back to `first` is safest, and wipes out eddies a few cells wide; this
// lets the better value go past the range by half of it. A kernel of its own, so that shots without billows stay the
// same to the last bit.
kernel void advect_loose(constant Dims &d [[buffer(0)]], constant float &dt [[buffer(1)]],
                         constant Field &q [[buffer(2)]], device const float *u [[buffer(3)]],
                         device const float *v [[buffer(4)]], device const float *w [[buffer(5)]],
                         device const float *in [[buffer(6)]], device const float *once [[buffer(7)]],
                         device float *out [[buffer(8)]], device const uchar *solid [[buffer(9)]],
                         uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id);
    Flow f{u, v, w};
    float3 o = offset(q.axis), p = float3(c) + o;
    float3 here = flow_at(f, d, c, q.axis), from = back(f, d, p, here, dt);
    int i = at(c, d.n);
    float first = once[i], keep = still(d, from, o);
    if (keep < 1) {
        out[i] = first * keep;
        return;
    }
    if (solid[at(clamp(int3(floor(from)), int3(0), d.n - 1), d.n)]) {
        out[i] = first;
        return;
    }
    float3 to = back(f, d, p, here, -dt);
    if (solid[at(clamp(int3(floor(to)), int3(0), d.n - 1), d.n)]) {
        out[i] = first;
        return;
    }
    float2 range = pick_range(in, d.n, q.size, from - o);
    float better = first + 0.5 * (in[i] - pick_val(once, d.n, q.size, to - o));
    float room = 0.5 * (range.y - range.x);
    out[i] = clamp(better, range.x - room, range.y + room);
}

// What of f only waves of 2 to 3 cells hold: along each axis all of a wave 2 cells long, a quarter of one of 4, a 47th
// of one of 8.
static float fine(device const float *f, int3 c, int3 n, int3 size) {
    int i = at(c, n);
    float sum = 0;
    for (int a = 0; a < 3; a++) {
        int s = a == 0 ? 1 : a == 1 ? n.x + 2 : (n.x + 2) * (n.y + 2), top = size[a] - 1;
        int l = i - min(c[a], 1) * s, ll = i - min(c[a], 2) * s, r = i + min(top - c[a], 1) * s,
            rr = i + min(top - c[a], 2) * s;
        sum += (f[ll] + f[rr] - 4 * (f[l] + f[r]) + 6 * f[i]) / 16;
    }
    return sum / 3;
}
// The same, but a better value past the range is brought back to it instead of thrown away. As safe, and eddies four
// cells wide keep up to a third more of what `advect_second` takes.
kernel void advect_strict(constant Dims &d [[buffer(0)]], constant float &dt [[buffer(1)]],
                          constant Field &q [[buffer(2)]], device const float *u [[buffer(3)]],
                          device const float *v [[buffer(4)]], device const float *w [[buffer(5)]],
                          device const float *in [[buffer(6)]], device const float *once [[buffer(7)]],
                          device float *out [[buffer(8)]], device const uchar *solid [[buffer(9)]],
                          uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id);
    Flow f{u, v, w};
    float3 o = offset(q.axis), p = float3(c) + o;
    float3 here = flow_at(f, d, c, q.axis), from = back(f, d, p, here, dt);
    int i = at(c, d.n);
    float first = once[i], keep = still(d, from, o);
    if (keep < 1) {
        out[i] = first * keep;
        return;
    }
    float kept = first;
    if (!solid[at(clamp(int3(floor(from)), int3(0), d.n - 1), d.n)]) {
        float3 to = back(f, d, p, here, -dt);
        if (!solid[at(clamp(int3(floor(to)), int3(0), d.n - 1), d.n)]) {
            float2 range = pick_range(in, d.n, q.size, from - o);
            float better = first + 0.5 * (in[i] - pick_val(once, d.n, q.size, to - o));
            kept = clamp(better, range.x, range.y);
        }
    }
    // Eddies as small as the cells hand their energy on to smaller ones that this grid does not hold, all of it in
    // about the time they take to turn. Carrying takes it only by its own error, which goes with the length of the
    // step.
    if (q.calm > 0) {
        float x = fine(once, c, d.n, q.size);
        kept -= min(q.calm * abs(x) * dt / d.h, 0.5) * x;
    }
    out[i] = kept;
}

static float advect_axis_second(constant Dims &d, float dt, int axis, int3 size, float calm, int mode, int3 c,
                                thread const Flow &f, device const float *in, device const float *once,
                                device const uchar *solid) {
    float3 o = offset(axis), p = float3(c) + o;
    float3 here = flow_at(f, d, c, axis);
    int i = at(c, d.n);
    float first = once[i];
    float kept = first;
    if (here.x != 0.0f || here.y != 0.0f || here.z != 0.0f) {
        float3 from = back(f, d, p, here, dt);
        float keep = still(d, from, o);
        if (keep < 1) return first * keep;
        if (!solid[at(clamp(int3(floor(from)), int3(0), d.n - 1), d.n)]) {
            float3 to = back(f, d, p, here, -dt);
            if (!solid[at(clamp(int3(floor(to)), int3(0), d.n - 1), d.n)]) {
                float2 range = pick_range(in, d.n, size, from - o);
                float better = first + 0.5 * (in[i] - pick_val(once, d.n, size, to - o));
                if (mode == 0)
                    kept = better < range.x || better > range.y ? first : better;
                else if (mode == 1) {
                    float room = 0.5 * (range.y - range.x);
                    kept = clamp(better, range.x - room, range.y + room);
                } else
                    kept = clamp(better, range.x, range.y);
            }
        }
    }
    if (mode == 2 && calm > 0) {
        float x = fine(once, c, d.n, size);
        kept -= min(calm * abs(x) * dt / d.h, 0.5) * x;
    }
    return kept;
}
// All three velocity axes advected in one pass: reads u, v, w once instead of 3x.
kernel void advect_first_3(constant Dims &d [[buffer(0)]], constant float &dt [[buffer(1)]],
                           device const float *u [[buffer(2)]], device const float *v [[buffer(3)]],
                           device const float *w [[buffer(4)]], device float *ou [[buffer(5)]],
                           device float *ov [[buffer(6)]], device float *ow [[buffer(7)]],
                           uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id);
    int i = at(c, d.n);
    Flow f{u, v, w};
    if (c.y < d.n.y && c.z < d.n.z) {
        float3 here = flow_at(f, d, c, 0);
        if (here.x == 0.0f && here.y == 0.0f && here.z == 0.0f)
            ou[i] = u[i];
        else {
            float3 o = float3(0.0, 0.5, 0.5);
            ou[i] = pick_val(u, d.n, d.n + int3(1, 0, 0), back(f, d, float3(c) + o, here, dt) - o);
        }
    }
    if (c.x < d.n.x && c.z < d.n.z) {
        float3 here = flow_at(f, d, c, 1);
        if (here.x == 0.0f && here.y == 0.0f && here.z == 0.0f)
            ov[i] = v[i];
        else {
            float3 o = float3(0.5, 0.0, 0.5);
            ov[i] = pick_val(v, d.n, d.n + int3(0, 1, 0), back(f, d, float3(c) + o, here, dt) - o);
        }
    }
    if (c.x < d.n.x && c.y < d.n.y) {
        float3 here = flow_at(f, d, c, 2);
        if (here.x == 0.0f && here.y == 0.0f && here.z == 0.0f)
            ow[i] = w[i];
        else {
            float3 o = float3(0.5, 0.5, 0.0);
            ow[i] = pick_val(w, d.n, d.n + int3(0, 0, 1), back(f, d, float3(c) + o, here, dt) - o);
        }
    }
}
struct Advect3 {
    float dt, calm;
    int mode, pad;
};
kernel void advect_second_3(constant Dims &d [[buffer(0)]], constant Advect3 &a [[buffer(1)]],
                            device const float *u [[buffer(2)]], device const float *v [[buffer(3)]],
                            device const float *w [[buffer(4)]], device const float *ou [[buffer(5)]],
                            device const float *ov [[buffer(6)]], device const float *ow [[buffer(7)]],
                            device float *nu [[buffer(8)]], device float *nv [[buffer(9)]],
                            device float *nw [[buffer(10)]], device const uchar *solid [[buffer(11)]],
                            uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id);
    int i = at(c, d.n);
    Flow f{u, v, w};
    if (c.y < d.n.y && c.z < d.n.z)
        nu[i] = advect_axis_second(d, a.dt, 0, d.n + int3(1, 0, 0), a.calm, a.mode, c, f, u, ou, solid);
    if (c.x < d.n.x && c.z < d.n.z)
        nv[i] = advect_axis_second(d, a.dt, 1, d.n + int3(0, 1, 0), a.calm, a.mode, c, f, v, ov, solid);
    if (c.x < d.n.x && c.y < d.n.y)
        nw[i] = advect_axis_second(d, a.dt, 2, d.n + int3(0, 0, 1), a.calm, a.mode, c, f, w, ow, solid);
}

// Soot, heat and flame ride the same path, so trace it once.
kernel void carry_first(constant Dims &d [[buffer(0)]], constant float &dt [[buffer(1)]],
                        device const float *u [[buffer(2)]], device const float *v [[buffer(3)]],
                        device const float *w [[buffer(4)]], device const float *a [[buffer(5)]],
                        device const float *b [[buffer(6)]], device const float *c [[buffer(7)]],
                        device float *x [[buffer(8)]], device float *y [[buffer(9)]], device float *z [[buffer(10)]],
                        uint3 id [[thread_position_in_grid]]) {
    int3 e = int3(id);
    int i = at(e, d.n);
    Flow f{u, v, w};
    float3 here = flow_at(f, d, e, 3);
    if (here.x == 0.0f && here.y == 0.0f && here.z == 0.0f) {
        x[i] = a[i];
        y[i] = b[i];
        z[i] = c[i];
        return;
    }
    float3 q = clamp(back(f, d, float3(e) + 0.5, here, dt) - 0.5, 0.0, float3(d.n - 1));
    int3 cc = min(int3(q), d.n - 2);
    float3 t = q - float3(cc);
    int j = at(cc, d.n), row = d.n.x + 2, slab = row * (d.n.y + 2);
    auto sample = [&](device const float *fld) {
        float4 fa = float4(fld[j], fld[j + row], fld[j + slab], fld[j + slab + row]);
        float4 fb = float4(fld[j + 1], fld[j + row + 1], fld[j + slab + 1], fld[j + slab + row + 1]);
        float4 sx = fa + (fb - fa) * t.x;
        float2 sy = sx.xz + (sx.yw - sx.xz) * t.y;
        return sy.x + (sy.y - sy.x) * t.z;
    };
    x[i] = sample(a);
    y[i] = sample(b);
    z[i] = sample(c);
}
static float3 carry_second_vals(constant Dims &d, float dt, int3 e, int i, device const float *u, device const float *v,
                                device const float *w, device const float *a, device const float *b,
                                device const float *c, device const float *a1, device const float *b1,
                                device const float *c1, device const uchar *solid) {
    Flow f{u, v, w};
    float3 p = float3(e) + 0.5, here = flow_at(f, d, e, 3);
    if (here.x == 0.0f && here.y == 0.0f && here.z == 0.0f) return float3(a1[i], b1[i], c1[i]);
    float3 from = back(f, d, p, here, dt);
    float keep = still(d, from, float3(0.5));
    if (keep < 1) return float3(a1[i], b1[i], c1[i]) * keep;
    if (solid[at(clamp(int3(floor(from)), int3(0), d.n - 1), d.n)]) return float3(a1[i], b1[i], c1[i]);
    float3 to = back(f, d, p, here, -dt);
    if (solid[at(clamp(int3(floor(to)), int3(0), d.n - 1), d.n)]) return float3(a1[i], b1[i], c1[i]);
    int row = d.n.x + 2, slab = row * (d.n.y + 2);
    float3 pf = clamp(from - 0.5, 0.0, float3(d.n - 1));
    int jf = at(min(int3(pf), d.n - 2), d.n);
    float3 pt = clamp(to - 0.5, 0.0, float3(d.n - 1));
    int3 ct = min(int3(pt), d.n - 2);
    float3 tt = pt - float3(ct);
    int jt = at(ct, d.n);
    auto fix = [&](device const float *in, device const float *once) {
        float first = once[i];
        float4 fa = float4(in[jf], in[jf + row], in[jf + slab], in[jf + slab + row]);
        float4 fb = float4(in[jf + 1], in[jf + row + 1], in[jf + slab + 1], in[jf + slab + row + 1]);
        float4 lo = min(fa, fb), hi = max(fa, fb);
        float rmin = min(min(lo.x, lo.y), min(lo.z, lo.w)), rmax = max(max(hi.x, hi.y), max(hi.z, hi.w));
        float4 oa = float4(once[jt], once[jt + row], once[jt + slab], once[jt + slab + row]);
        float4 ob = float4(once[jt + 1], once[jt + row + 1], once[jt + slab + 1], once[jt + slab + row + 1]);
        float4 sx = oa + (ob - oa) * tt.x;
        float2 sy = sx.xz + (sx.yw - sx.xz) * tt.y;
        float better = first + 0.5 * (in[i] - (sy.x + (sy.y - sy.x) * tt.z));
        return better < rmin || better > rmax ? first : better;
    };
    return float3(fix(a, a1), fix(b, b1), fix(c, c1));
}
kernel void carry_second(constant Dims &d [[buffer(0)]], constant float &dt [[buffer(1)]],
                         device const float *u [[buffer(2)]], device const float *v [[buffer(3)]],
                         device const float *w [[buffer(4)]], device const float *a [[buffer(5)]],
                         device const float *b [[buffer(6)]], device const float *c [[buffer(7)]],
                         device const float *a1 [[buffer(8)]], device const float *b1 [[buffer(9)]],
                         device const float *c1 [[buffer(10)]], device float *x [[buffer(11)]],
                         device float *y [[buffer(12)]], device float *z [[buffer(13)]],
                         device const uchar *solid [[buffer(14)]], uint3 id [[thread_position_in_grid]]) {
    int3 e = int3(id);
    int i = at(e, d.n);
    float3 v3 = carry_second_vals(d, dt, e, i, u, v, w, a, b, c, a1, b1, c1, solid);
    x[i] = v3.x;
    y[i] = v3.y;
    z[i] = v3.z;
}
// carry_second and burn in one: soot, heat, flame and solid are read and written once.
kernel void carry_second_burn(constant Dims &d [[buffer(0)]], constant Step &p [[buffer(1)]],
                              device const float *u [[buffer(2)]], device const float *v [[buffer(3)]],
                              device const float *w [[buffer(4)]], device const float *a [[buffer(5)]],
                              device const float *b [[buffer(6)]], device const float *c [[buffer(7)]],
                              device const float *a1 [[buffer(8)]], device const float *b1 [[buffer(9)]],
                              device const float *c1 [[buffer(10)]], device float *soot [[buffer(11)]],
                              device float *heat [[buffer(12)]], device float *flame [[buffer(13)]],
                              device float *s [[buffer(14)]], device const packed_float4 *src [[buffer(15)]],
                              device const uchar *solid [[buffer(16)]], uint3 id [[thread_position_in_grid]]) {
    int3 e = int3(id);
    int i = at(e, d.n);
    float3 v3 = carry_second_vals(d, p.dt, e, i, u, v, w, a, b, c, a1, b1, c1, solid);
    float4 in = src[(e.z * d.n.y + e.y) * d.n.x + e.x]; // soot, heat, flame, expansion
    float start = min(max(v3.z, in.z), 1.0f), burned = min(p.dt / p.flame_life, start), t = burned * p.flame_life;
    flame[i] = start - burned;
    heat[i] = (v3.y + in.y * p.dt + p.burn_heat * t) * exp(-p.cooling * p.dt);
    soot[i] = (v3.x + in.x * p.dt + p.burn_soot * t) * exp(-p.fade * p.dt);
    s[i] = solid[i] ? 0.0 : in.w + p.burn_expansion * t / p.dt;
}

kernel void burn(constant Dims &d [[buffer(0)]], constant Step &p [[buffer(1)]], device float *soot [[buffer(2)]],
                 device float *heat [[buffer(3)]], device float *flame [[buffer(4)]], device float *s [[buffer(5)]],
                 device const packed_float4 *src [[buffer(6)]], device const uchar *solid [[buffer(7)]],
                 uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id);
    int i = at(c, d.n);
    float4 in = src[(c.z * d.n.y + c.y) * d.n.x + c.x]; // soot, heat, flame, expansion
    float start = min(max(flame[i], in.z), 1.0f), burned = min(p.dt / p.flame_life, start), t = burned * p.flame_life;
    flame[i] = start - burned;
    heat[i] = (heat[i] + in.y * p.dt + p.burn_heat * t) * exp(-p.cooling * p.dt);
    soot[i] = (soot[i] + in.x * p.dt + p.burn_soot * t) * exp(-p.fade * p.dt);
    s[i] = solid[i] ? 0.0 : in.w + p.burn_expansion * t / p.dt;
}

kernel void lift(constant Dims &d [[buffer(0)]], constant Step &p [[buffer(1)]], device float *w [[buffer(2)]],
                 device const float *soot [[buffer(3)]], device const float *heat [[buffer(4)]],
                 uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id);
    int up = at(int3(c.xy, min(c.z, d.n.z - 1)), d.n), down = at(int3(c.xy, max(c.z - 1, 0)), d.n);
    w[at(c, d.n)] += p.dt * 0.5 * (p.lift * (heat[up] + heat[down]) - p.weight * (soot[up] + soot[down]));
}
static float eddies(float3 p, float time, int axis) {
    float sum = 0;
    for (uint k = 0; k < 3; k++) {
        float3 q = p * float(1 << k), c = floor(q), f = q - c, w = f * f * (3 - 2 * f);
        float t = time * 4 * float(1 << k), i = floor(t);
        for (int e = 0; e < 16; e++) {
            int4 b = int4(e & 1, e >> 1 & 1, e >> 2 & 1, e >> 3);
            uint h = uint(int(c.x) + b.x) * 0x8da6b343u ^ uint(int(c.y) + b.y) * 0xd8163841u ^
                     uint(int(c.z) + b.z) * 0xcb1ab31fu ^ uint(int(i) + b.w) * 0x165667b1u ^
                     (k * 3 + uint(axis)) * 0x9e3779b9u;
            h ^= h >> 16;
            h *= 0x7feb352du;
            h ^= h >> 15;
            h *= 0x846ca68bu;
            h ^= h >> 16;
            float4 v = select(1 - float4(w, t - i), float4(w, t - i), b == 1);
            sum += v.x * v.y * v.z * v.w * (float(h >> 8) / 8388608.0 - 1.0);
        }
    }
    return sum;
}
kernel void stir(constant Dims &d [[buffer(0)]], constant Step &p [[buffer(1)]], constant Field &q [[buffer(2)]],
                 constant float4 &origin [[buffer(3)]], device float *u [[buffer(4)]],
                 device const float *heat [[buffer(5)]], device const float *flame [[buffer(6)]],
                 uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id), hi = c, lo = c;
    hi[q.axis] = min(hi[q.axis], d.n[q.axis] - 1);
    lo[q.axis] = max(lo[q.axis] - 1, 0);
    int a = at(hi, d.n), b = at(lo, d.n);
    float hot = min(0.5 * (heat[a] + heat[b] + flame[a] + flame[b]), 1.0);
    if (hot > 1e-3)
        u[at(c, d.n)] += p.dt * p.turbulence * hot *
                         eddies((origin.xyz + (float3(c) + offset(q.axis)) * d.h) / p.eddy, p.time, q.axis);
}
// Billows. A big cloud is rough at every size, because where it slides past still air the flow breaks up into eddies,
// each size feeding the next smaller one. The solver starts from smooth air and has only seconds, so left alone it
// makes big smooth balls, however fine its cells. These two kernels push such eddies into the motion itself, where
// weight and pressure roll them up. Their speed follows Kolmogorov: an eddy 8 times smaller is half as fast.
struct Billow {
    float strength, size, dt, time;
};
// How fast the gas slips past what is two eddies away: a cloud's nose shoves the air close by along with it, but not
// that far. Averages over an eddy are compared, not points, or the eddies would drive themselves. The same wind
// everywhere drives nothing.
static float3 drift(thread const Flow &f, constant Dims &d, int3 c, int r) {
    float3 sum = 0;
    for (int k = 0; k < 8; k++)
        sum += flow_at(f, d, clamp(c + r * (2 * int3(k & 1, k >> 1 & 1, k >> 2) - 1), int3(0), d.n - 1), 3);
    return sum / 8;
}
kernel void slip(constant Dims &d [[buffer(0)]], constant Billow &b [[buffer(1)]], device const float *u [[buffer(2)]],
                 device const float *v [[buffer(3)]], device const float *w [[buffer(4)]],
                 device const float *soot [[buffer(5)]], device const float *flame [[buffer(6)]],
                 device float4 *out [[buffer(7)]], uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id);
    int i = at(c, d.n), far = max(int(rint(2 * b.size / d.h)), 1), near = max(int(rint(0.35 * b.size / d.h)), 1);
    float there = saturate(5 * (soot[i] + flame[i])), most = 0, has = 0;
    if (there > 0) {
        Flow f{u, v, w};
        float3 here = drift(f, d, c, near);
        has = length(flow_at(f, d, c, 3) - here) * d.h;
        for (int k = 0; k < 6; k++) {
            int3 e = c;
            e[k / 2] += k & 1 ? far : -far;
            most = max(most, length_squared(drift(f, d, e, near) - here));
        }
    }
    // An eddy that turns as fast as it should gets no further push.
    float slip = sqrt(most) * d.h;
    out[i] = float4(there * slip * saturate(2 - has / (0.25 * slip + 1e-6)), 0, 0, 0);
}
kernel void billow(constant Dims &d [[buffer(0)]], constant Billow &b [[buffer(1)]], constant Field &q [[buffer(2)]],
                   constant float4 &origin [[buffer(3)]], device float *u [[buffer(4)]],
                   device const float4 *slips [[buffer(5)]], texture3d<float> random [[texture(5)]],
                   uint3 id [[thread_position_in_grid]]) {
    constexpr sampler blend(coord::normalized, filter::linear, address::repeat);
    int3 c = int3(id), hi = c, lo = c;
    hi[q.axis] = min(hi[q.axis], d.n[q.axis] - 1);
    lo[q.axis] = max(lo[q.axis] - 1, 0);
    float slip = 0.5 * (slips[at(hi, d.n)].x + slips[at(lo, d.n)].x), sum = 0;
    if (slip < 1e-3) return;
    float3 p = origin.xyz + (float3(c) + offset(q.axis)) * d.h;
    auto noise = [&](float3 x, int k) {
        float3 e = floor(x), f = x - e;
        return random.sample(blend,
                             (e + f * f * (3 - 2 * f) + 0.5 + float3(uint3(k * 37, k * 71, k * 113) & 127)) / 128,
                             level(0))[q.axis];
    };
    int k = 0;
    for (float size = b.size; size >= 2.5 * d.h; size *= 0.5, k++) {
        float speed = 0.2 * slip * pow(size / b.size, 1.0f / 3), rate = speed / size;
        // An eddy lasts about as long as it takes to turn. The pace must not differ between neighbors, or the pattern
        // would tear: mix the two nearest powers of two.
        float pace = log2(rate), low = floor(pace), sway = 0;
        for (int j = 0; j < 2; j++) {
            float t = b.time * exp2(low + j), n = floor(t), f = t - n;
            int one = (k * 7 + (int(low) + j) * 5 + 64) * 13;
            sway +=
                (j == 0 ? 1 - (pace - low) : pace - low) *
                mix(noise(p / size, one + int(n) * 33), noise(p / size, one + int(n + 1) * 33), f * f * (3 - 2 * f));
        }
        sum += speed * rate * sway;
    }
    // No more in one step than the slip itself.
    u[at(c, d.n)] += clamp(12 * b.strength * b.dt * sum, -slip, slip);
}
static float3 center(device const float *u, device const float *v, device const float *w, int3 c, int3 n) {
    c = clamp(c, int3(0), n - 1);
    int i = at(c, n);
    return 0.5 * float3(u[i] + u[i + 1], v[i] + v[i + n.x + 2], w[i] + w[i + (n.x + 2) * (n.y + 2)]);
}
kernel void curl(constant Dims &d [[buffer(0)]], device const float *u [[buffer(1)]],
                 device const float *v [[buffer(2)]], device const float *w [[buffer(3)]],
                 device float4 *out [[buffer(4)]], uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id), n = d.n;
    int row = n.x + 2, slab = row * (n.y + 2);
    int xp = at(int3(min(c.x + 1, n.x - 1), c.y, c.z), n), xm = at(int3(max(c.x - 1, 0), c.y, c.z), n);
    int yp = at(int3(c.x, min(c.y + 1, n.y - 1), c.z), n), ym = at(int3(c.x, max(c.y - 1, 0), c.z), n);
    int zp = at(int3(c.x, c.y, min(c.z + 1, n.z - 1)), n), zm = at(int3(c.x, c.y, max(c.z - 1, 0)), n);
    float inv = 0.25f / d.h;
    float ox = ((w[yp] + w[yp + slab] - w[ym] - w[ym + slab]) - (v[zp] + v[zp + row] - v[zm] - v[zm + row])) * inv;
    float oy = ((u[zp] + u[zp + 1] - u[zm] - u[zm + 1]) - (w[xp] + w[xp + slab] - w[xm] - w[xm + slab])) * inv;
    float oz = ((v[xp] + v[xp + row] - v[xm] - v[xm + row]) - (u[yp] + u[yp + 1] - u[ym] - u[ym + 1])) * inv;
    float3 o = float3(ox, oy, oz);
    out[at(c, n)] = float4(o, length(o));
}
static float3 confine(device const float4 *o, int3 c, constant Dims &d, float k) {
    c = clamp(c, int3(0), d.n - 1);
    auto m = [&](int3 e) { return o[at(clamp(c + e, int3(0), d.n - 1), d.n)].w; };
    float3 g = float3(m(int3(1, 0, 0)) - m(int3(-1, 0, 0)), m(int3(0, 1, 0)) - m(int3(0, -1, 0)),
                      m(int3(0, 0, 1)) - m(int3(0, 0, -1)));
    float l = length(g);
    return l > 0 ? cross(g / l, o[at(c, d.n)].xyz) * (k * d.h) : float3(0);
}
// lift, swirl and set_walls in one: u, v, w are read and written once instead of three times.
kernel void swirl_lift_walls(constant Dims &d [[buffer(0)]], constant Step &p [[buffer(1)]],
                             constant uint &flags [[buffer(2)]], device const float4 *o [[buffer(3)]],
                             device float *u [[buffer(4)]], device float *v [[buffer(5)]],
                             device float *w [[buffer(6)]], device const float *soot [[buffer(7)]],
                             device const float *heat [[buffer(8)]], device const float *wall_u [[buffer(9)]],
                             device const float *wall_v [[buffer(10)]], device const float *wall_w [[buffer(11)]],
                             device const uchar *closed [[buffer(12)]], uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id);
    int i = at(c, d.n);
    uint shut = closed[i];
    bool do_curl = (flags & 1u) != 0, do_lift = (flags & 2u) != 0;
    bool open_u = !(shut & 1u) && c.y < d.n.y && c.z < d.n.z;
    bool open_v = !(shut & 2u) && c.x < d.n.x && c.z < d.n.z;
    bool open_w = !(shut & 4u) && c.x < d.n.x && c.y < d.n.y;
    float3 here = do_curl && (open_u || open_v || open_w) ? confine(o, c, d, p.curl) : float3(0);
    float k = 0.5 * p.dt;
    if (shut & 1u)
        u[i] = wall_u[i];
    else if (do_curl && open_u)
        u[i] += k * (here.x + confine(o, c - int3(1, 0, 0), d, p.curl).x);
    if (shut & 2u)
        v[i] = wall_v[i];
    else if (do_curl && open_v)
        v[i] += k * (here.y + confine(o, c - int3(0, 1, 0), d, p.curl).y);
    if (shut & 4u)
        w[i] = wall_w[i];
    else if (open_w && (do_lift || do_curl)) {
        float val = w[i];
        if (do_lift) {
            int up = at(int3(c.xy, min(c.z, d.n.z - 1)), d.n), down = at(int3(c.xy, max(c.z - 1, 0)), d.n);
            val += p.dt * 0.5 * (p.lift * (heat[up] + heat[down]) - p.weight * (soot[up] + soot[down]));
        }
        if (do_curl) val += k * (here.z + confine(o, c - int3(0, 0, 1), d, p.curl).z);
        w[i] = val;
    }
}
// All three axes at once: neighbors share the confinement force of cell c.
kernel void swirl(constant Dims &d [[buffer(0)]], constant Step &p [[buffer(1)]], device const float4 *o [[buffer(2)]],
                  device float *u [[buffer(3)]], device float *v [[buffer(4)]], device float *w [[buffer(5)]],
                  uint3 id [[thread_position_in_grid]]) {
    int3 c = int3(id);
    int i = at(c, d.n);
    float3 here = confine(o, c, d, p.curl);
    float k = 0.5 * p.dt;
    if (c.y < d.n.y && c.z < d.n.z) u[i] += k * (here.x + confine(o, c - int3(1, 0, 0), d, p.curl).x);
    if (c.x < d.n.x && c.z < d.n.z) v[i] += k * (here.y + confine(o, c - int3(0, 1, 0), d, p.curl).y);
    if (c.x < d.n.x && c.y < d.n.y) w[i] += k * (here.z + confine(o, c - int3(0, 0, 1), d, p.curl).z);
}

// Partial sums, one per SIMD group. Threadgroups are 32 x 4 x 2, so eight each.
#define SUMS device float *dots
#define WHERE                                                                                                          \
    uint3 id [[thread_position_in_grid]], uint3 tg [[threadgroup_position_in_grid]],                                   \
        uint3 tgs [[threadgroups_per_grid]], uint sg [[simdgroup_index_in_threadgroup]]
#define SUM(VALUE) dots[((tg.z * tgs.y + tg.y) * tgs.x + tg.x) * 8 + sg] = simd_sum(VALUE)
// A second sum of the same pass lies behind the first.
#define SUM_TOO(VALUE) dots[((tgs.z + tg.z) * tgs.y + tg.y) * tgs.x * 8 + tg.x * 8 + sg] = simd_sum(VALUE)

// --- Pressure. `links` packs six 5-bit face openings, in sixteenths: -x +x -y +y -z +z.
// Pressure arrays keep the two checkerboard colors in separate halves, so a sweep over one
// color streams only what it uses. Cell x of a row sits at x / 2 in its color's half.
struct Half {
    int row, slab, block;
    Half(int3 n) : row((n.x + 1) / 2 + 2), slab(row * (n.y + 2)), block(slab * (n.z + 2)) {}
    int at(int3 c, int color) const { return color * block + (c.z + 1) * slab + (c.y + 1) * row + c.x + 1; }
    int spot(int3 c) const { return at(int3(c.x >> 1, c.yz), (c.x + c.y + c.z) & 1); }
};
// A cell addressed by color: `i` is its index, `o` the same slot in the other half, `s` the parity of x.
struct Slot {
    int3 c;
    int i, o, s;
};
static inline Slot slot(thread const Half &h, int3 p, int color) {
    int s = (p.y + p.z + color) & 1;
    return {int3(p.x * 2 + s, p.yz), h.at(p, color), h.at(p, 1 - color), s};
}
// For kernels over every cell: both halves stacked along z.
static inline Slot either(thread const Half &h, uint3 id, int3 n) {
    int z = id.z, k = z >= n.z;
    return slot(h, int3(id.x, id.y, z - k * n.z), k);
}

constant uint ALL_OPEN = 0x21084210u; // all six faces 16/16 open
constant uchar ALL_OPEN_U8 = 0x3Fu;
static inline float open(uint k, int f) { return float(k >> (5 * f) & 31u) * 0.0625; }
static inline float total(uint k) {
    if (k == ALL_OPEN) return 6.0f;
    return float((k & 31u) + ((k >> 5) & 31u) + ((k >> 10) & 31u) + ((k >> 15) & 31u) + ((k >> 20) & 31u) +
                 ((k >> 25) & 31u)) *
           0.0625f;
}
static inline float total_u8(uchar m) { return m == ALL_OPEN_U8 ? 6.0f : float(popcount(uint(m))); }
static inline float around(device const float *q, Slot e, thread const Half &h, uint k) {
    if (k == ALL_OPEN)
        return q[e.o + e.s - 1] + q[e.o + e.s] + q[e.o - h.row] + q[e.o + h.row] + q[e.o - h.slab] + q[e.o + h.slab];
    return open(k, 0) * q[e.o + e.s - 1] + open(k, 1) * q[e.o + e.s] + open(k, 2) * q[e.o - h.row] +
           open(k, 3) * q[e.o + h.row] + open(k, 4) * q[e.o - h.slab] + open(k, 5) * q[e.o + h.slab];
}
static inline float around_u8_f(device const float *q, Slot e, thread const Half &h, uchar m) {
    if (m == ALL_OPEN_U8)
        return q[e.o + e.s - 1] + q[e.o + e.s] + q[e.o - h.row] + q[e.o + h.row] + q[e.o - h.slab] + q[e.o + h.slab];
    return ((m & 1u) ? q[e.o + e.s - 1] : 0.0f) + ((m & 2u) ? q[e.o + e.s] : 0.0f) +
           ((m & 4u) ? q[e.o - h.row] : 0.0f) + ((m & 8u) ? q[e.o + h.row] : 0.0f) +
           ((m & 16u) ? q[e.o - h.slab] : 0.0f) + ((m & 32u) ? q[e.o + h.slab] : 0.0f);
}
static inline float around_h(device const half *q, Slot e, thread const Half &h, uint k) {
    if (k == ALL_OPEN)
        return float(q[e.o + e.s - 1]) + float(q[e.o + e.s]) + float(q[e.o - h.row]) + float(q[e.o + h.row]) +
               float(q[e.o - h.slab]) + float(q[e.o + h.slab]);
    return open(k, 0) * float(q[e.o + e.s - 1]) + open(k, 1) * float(q[e.o + e.s]) +
           open(k, 2) * float(q[e.o - h.row]) + open(k, 3) * float(q[e.o + h.row]) +
           open(k, 4) * float(q[e.o - h.slab]) + open(k, 5) * float(q[e.o + h.slab]);
}
static inline float around_u8_h(device const half *q, Slot e, thread const Half &h, uchar m) {
    if (m == ALL_OPEN_U8)
        return float(q[e.o + e.s - 1]) + float(q[e.o + e.s]) + float(q[e.o - h.row]) + float(q[e.o + h.row]) +
               float(q[e.o - h.slab]) + float(q[e.o + h.slab]);
    return ((m & 1u) ? float(q[e.o + e.s - 1]) : 0.0f) + ((m & 2u) ? float(q[e.o + e.s]) : 0.0f) +
           ((m & 4u) ? float(q[e.o - h.row]) : 0.0f) + ((m & 8u) ? float(q[e.o + h.row]) : 0.0f) +
           ((m & 16u) ? float(q[e.o - h.slab]) : 0.0f) + ((m & 32u) ? float(q[e.o + h.slab]) : 0.0f);
}
static inline half to_half_safe(float v) { return half(isfinite(v) ? clamp(v, -65000.0f, 65000.0f) : v); }

// Closed faces take the wall's speed; then b = h^2 (s - div u), and r = b - A q for the warm start.
kernel void set_walls(constant Dims &d [[buffer(0)]], device float *u [[buffer(1)]], device float *v [[buffer(2)]],
                      device float *w [[buffer(3)]], device const float *wall_u [[buffer(4)]],
                      device const float *wall_v [[buffer(5)]], device const float *wall_w [[buffer(6)]],
                      device const uchar *closed [[buffer(7)]], uint3 id [[thread_position_in_grid]]) {
    int i = at(int3(id), d.n);
    uint k = closed[i];
    if (k & 1) u[i] = wall_u[i];
    if (k & 2) v[i] = wall_v[i];
    if (k & 4) w[i] = wall_w[i];
}
kernel void residual_start(constant Dims &d [[buffer(0)]], device const float *u [[buffer(1)]],
                           device const float *v [[buffer(2)]], device const float *w [[buffer(3)]],
                           device const float *s [[buffer(4)]], device const uint *links [[buffer(5)]],
                           device const float *q [[buffer(6)]], device float *r [[buffer(7)]], SUMS [[buffer(8)]],
                           device const uchar *solid [[buffer(9)]], WHERE) {
    Half h(d.n);
    Slot e = either(h, id, d.n);
    int row = d.n.x + 2, slab = row * (d.n.y + 2), i = at(e.c, d.n);
    float b = 0, rv = 0;
    if (e.c.x < d.n.x) {
        float div = (u[i + 1] - u[i] + v[i + row] - v[i] + w[i + slab] - w[i]) / d.h;
        uint k = links[e.i];
        b = solid[i] ? 0.0 : d.h * d.h * (s[i] - div);
        rv = b - (total(k) * q[e.i] - around(q, e, h, k));
        r[e.i] = rv;
    }
    SUM(b * b);
    SUM_TOO(rv * rv);
}
kernel void residual_start_fast(constant Dims &d [[buffer(0)]], device const float *u [[buffer(1)]],
                                device const float *v [[buffer(2)]], device const float *w [[buffer(3)]],
                                device const float *s [[buffer(4)]], device const uchar *open0 [[buffer(5)]],
                                device const float *q [[buffer(6)]], device float *r [[buffer(7)]], SUMS [[buffer(8)]],
                                device const uchar *solid [[buffer(9)]], WHERE) {
    Half h(d.n);
    Slot e = either(h, id, d.n);
    int row = d.n.x + 2, slab = row * (d.n.y + 2), i = at(e.c, d.n);
    float b = 0, rv = 0;
    if (e.c.x < d.n.x) {
        float div = (u[i + 1] - u[i] + v[i + row] - v[i] + w[i + slab] - w[i]) / d.h;
        uchar m = open0[e.i];
        b = solid[i] ? 0.0 : d.h * d.h * (s[i] - div);
        rv = b - (total_u8(m) * q[e.i] - around_u8_f(q, e, h, m));
        r[e.i] = rv;
    }
    SUM(b * b);
    SUM_TOO(rv * rv);
}
// Pieces resist the air within them, so pressure moves it that much less there. Without this the solve would let the
// air that a falling floor pushes out of its way slip straight back through the floor. `rate`: how fast a full cell
// takes air along, times the step. Never quite closed: air sealed in by pieces must have somewhere to go.
kernel void narrow(constant Dims &d [[buffer(0)]], constant float &rate [[buffer(1)]],
                   device const uint *given [[buffer(2)]], device uint *links [[buffer(3)]],
                   texture3d<float, access::read> filled [[texture(6)]], WHERE) {
    Half h(d.n);
    Slot e = either(h, id, d.n);
    if (e.c.x >= d.n.x) return;
    uint k = given[e.i], out = 0;
    float me = filled.read(uint3(e.c)).w;
    for (int f = 0; f < 6; f++) {
        uint was = k >> (5 * f) & 31;
        if (!was) continue;
        int3 c = e.c;
        c[f / 2] += f & 1 ? 1 : -1;
        float share = 0.5 * (me + filled.read(uint3(clamp(c, 0, d.n - 1))).w);
        out |= uint(clamp(rint(was * exp(-rate * share)), 1.0f, float(was))) << (5 * f);
    }
    links[e.i] = out;
}
// A coarse face is as open as the average of the four fine faces it covers.
kernel void widen(constant int3 &n [[buffer(0)]], constant int3 &m [[buffer(1)]], device const uint *fine [[buffer(2)]],
                  device uint *coarse [[buffer(3)]], WHERE) {
    Half h(n), g(m);
    Slot e = either(g, id, m);
    if (e.c.x >= m.x) return;
    uint out = 0;
    for (int f = 0; f < 6; f++) {
        int a = f / 2;
        uint sum = 0;
        for (int q = 0; q < 4; q++) {
            int3 c = e.c * 2;
            c[a] += f & 1;
            c[(a + 1) % 3] += q & 1;
            c[(a + 2) % 3] += q >> 1;
            sum += fine[h.spot(c)] >> (5 * f) & 31;
        }
        out |= sum / 4 << (5 * f);
    }
    coarse[e.i] = out;
}
kernel void subtract(constant Dims &d [[buffer(0)]], constant float &sign [[buffer(1)]], device float *u [[buffer(2)]],
                     device float *v [[buffer(3)]], device float *w [[buffer(4)]], device const float *q [[buffer(5)]],
                     device const uchar *closed [[buffer(6)]], device atomic_uint *peak [[buffer(7)]],
                     device const uint *links [[buffer(8)]], uint3 id [[thread_position_in_grid]]) {
    Half h(d.n);
    int3 c = int3(id);
    int i = at(c, d.n), spot = h.spot(c);
    uint shut = closed[i], fast = 0;
    device float *all[3] = {u, v, w};
    float here = q[spot];
    for (int a = 0; a < 3; a++) {
        // Faces across an axis are one more than cells along it, and no more along the others.
        if (c[(a + 1) % 3] >= d.n[(a + 1) % 3] || c[(a + 2) % 3] >= d.n[(a + 2) % 3]) continue;
        int3 b = c;
        b[a] -= 1;
        int before = h.spot(b);
        float wide = c[a] < d.n[a] ? open(links[spot], 2 * a) : open(links[before], 2 * a + 1), x = all[a][i];
        if (!(shut >> a & 1)) {
            x -= wide * sign * (here - q[before]) / d.h;
            all[a][i] = x;
        }
        // Positive floats sort like their bits, and what is not a number comes above them all: `max` of floats would
        // drop it.
        fast = max(fast, as_type<uint>(x) & 0x7fffffffu);
    }
    fast = simd_max(fast);
    if (simd_is_first()) atomic_fetch_max_explicit(peak, fast, memory_order_relaxed);
}
kernel void subtract_fast(constant Dims &d [[buffer(0)]], constant float &sign [[buffer(1)]],
                          device float *u [[buffer(2)]], device float *v [[buffer(3)]], device float *w [[buffer(4)]],
                          device const float *q [[buffer(5)]], device const uchar *closed [[buffer(6)]],
                          device atomic_uint *peak [[buffer(7)]], uint3 id [[thread_position_in_grid]]) {
    Half h(d.n);
    int3 c = int3(id);
    int i = at(c, d.n), spot = h.spot(c);
    uint shut = closed[i], fast = 0;
    float here = q[spot], inv_h = sign / d.h;
    if (c.y < d.n.y && c.z < d.n.z) {
        float x = u[i];
        if (!(shut & 1u)) {
            x -= inv_h * (here - q[h.spot(c - int3(1, 0, 0))]);
            u[i] = x;
        }
        fast = max(fast, as_type<uint>(x) & 0x7fffffffu);
    }
    if (c.x < d.n.x && c.z < d.n.z) {
        float x = v[i];
        if (!(shut & 2u)) {
            x -= inv_h * (here - q[h.spot(c - int3(0, 1, 0))]);
            v[i] = x;
        }
        fast = max(fast, as_type<uint>(x) & 0x7fffffffu);
    }
    if (c.x < d.n.x && c.y < d.n.y) {
        float x = w[i];
        if (!(shut & 4u)) {
            x -= inv_h * (here - q[h.spot(c - int3(0, 0, 1))]);
            w[i] = x;
        }
        fast = max(fast, as_type<uint>(x) & 0x7fffffffu);
    }
    fast = simd_max(fast);
    if (simd_is_first()) atomic_fetch_max_explicit(peak, fast, memory_order_relaxed);
}

// Carry the pressure's trend forward: a closer first guess costs one pass and saves iterations.
kernel void guess(constant float2 &k [[buffer(0)]], device float *q [[buffer(1)]], device float *old [[buffer(2)]],
                  uint i [[thread_position_in_grid]]) {
    float now = q[i];
    q[i] = k.x * now - k.y * old[i];
    old[i] = now;
}
// How strong the finest waves of the wind are, and those twice as long: the same difference taken over neighbors, and
// over every second one. Real eddies weaken with their size. Where the first is the larger, the wind is noise of the
// grid.
kernel void rough(constant Dims &d [[buffer(0)]], constant int &wide [[buffer(1)]], device const float *u [[buffer(2)]],
                  device const float *v [[buffer(3)]], device const float *w [[buffer(4)]], SUMS [[buffer(5)]], WHERE) {
    int3 c = int3(id), n = d.n;
    int i = at(c, n);
    float sum = 0;
    for (int a = 0; a < 3; a++) {
        if (min(c[a], n[a] - 1 - c[a]) < 4) continue;
        int s = a == 0 ? 1 : a == 1 ? n.x + 2 : (n.x + 2) * (n.y + 2);
        for (int b = 0; b < 3; b++) {
            device const float *f = b == 0 ? u : b == 1 ? v : w;
            float x = f[i - 2 * wide * s] + f[i + 2 * wide * s] - 4 * (f[i - wide * s] + f[i + wide * s]) + 6 * f[i];
            sum += x * x;
        }
    }
    SUM(sum);
}
kernel void still(device uint *peak [[buffer(0)]], uint i [[thread_position_in_grid]]) { *peak = 0; }
kernel void clear(device float *x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] = 0; }
// Mixed-precision (fp16) multigrid preconditioner: storage in `half`, stencil math in `float`.
// Dynamically scaled by RMS of residual so `half` never overflows or underflows.
static inline float mg_inv_scale(device const float *k, int3 n) {
    float r2 = k[3];
    if (!isfinite(r2) || r2 <= 0.0f) return 1.0f;
    float cells = float(n.x) * float(n.y) * float(n.z);
    return rsqrt(max(r2 / cells, 1e-36f));
}
kernel void prepare_mg(constant int3 &n [[buffer(0)]], device const float *k [[buffer(1)]],
                       device const float *r [[buffer(2)]], device const uint *links [[buffer(3)]],
                       device half *mg_b [[buffer(4)]], device half *mg_x [[buffer(5)]],
                       uint3 id [[thread_position_in_grid]]) {
    Half h(n);
    Slot e = either(h, id, n);
    float inv = mg_inv_scale(k, n);
    float rv = r[e.i];
    float sc = isfinite(rv) ? clamp(rv * inv, -65000.0f, 65000.0f) : rv;
    mg_b[e.i] = half(sc);
    if (int(id.z) < n.z) {
        uint lk = links[e.i];
        mg_x[e.i] = half(lk ? (lk == ALL_OPEN ? sc * (1.0f / 6.0f) : sc / total(lk)) : 0.0f);
    } else if (!links[e.i]) {
        // Inside a solid no sweep comes by. What lay here would be added to the pressure in every round, and be there
        // when the solid moves on.
        mg_x[e.i] = 0;
    }
}
kernel void prepare_mg_fast(constant int3 &n [[buffer(0)]], device const float *k [[buffer(1)]],
                            device const float *r [[buffer(2)]], device const uchar *open0 [[buffer(3)]],
                            device half *mg_b [[buffer(4)]], device half *mg_x [[buffer(5)]],
                            uint3 id [[thread_position_in_grid]]) {
    Half h(n);
    Slot e = either(h, id, n);
    float inv = mg_inv_scale(k, n);
    float rv = r[e.i];
    float sc = isfinite(rv) ? clamp(rv * inv, -65000.0f, 65000.0f) : rv;
    mg_b[e.i] = half(sc);
    if (int(id.z) < n.z) {
        uchar m = open0[e.i];
        mg_x[e.i] = half(m ? (m == ALL_OPEN_U8 ? sc * (1.0f / 6.0f) : sc / total_u8(m)) : 0.0f);
    } else if (!open0[e.i]) {
        // Inside a solid no sweep comes by. What lay here would be added to the pressure in every round, and be there
        // when the solid moves on.
        mg_x[e.i] = 0;
    }
}
// Gauss-Seidel on one color. Neighbors all have the other color, so it runs in place.
static void relax_one(int3 n, int color, device half *x, device const half *b, device const uint *links, int3 id) {
    Half h(n);
    Slot e = slot(h, id, color);
    uint k = links[e.i];
    if (k == ALL_OPEN)
        x[e.i] = to_half_safe((float(b[e.i]) + float(x[e.o + e.s - 1]) + float(x[e.o + e.s]) + float(x[e.o - h.row]) +
                               float(x[e.o + h.row]) + float(x[e.o - h.slab]) + float(x[e.o + h.slab])) *
                              (1.0f / 6.0f));
    else if (k)
        x[e.i] = to_half_safe((float(b[e.i]) + around_h(x, e, h, k)) / total(k));
}
static void relax_one_u8(int3 n, int color, device half *x, device const half *b, device const uchar *open0, int3 id) {
    Half h(n);
    Slot e = slot(h, id, color);
    uchar m = open0[e.i];
    if (m == ALL_OPEN_U8)
        x[e.i] = to_half_safe((float(b[e.i]) + float(x[e.o + e.s - 1]) + float(x[e.o + e.s]) + float(x[e.o - h.row]) +
                               float(x[e.o + h.row]) + float(x[e.o - h.slab]) + float(x[e.o + h.slab])) *
                              (1.0f / 6.0f));
    else if (m)
        x[e.i] = to_half_safe((float(b[e.i]) + around_u8_h(x, e, h, m)) / total_u8(m));
}
// First sweep, color 0, of a cycle that starts from zero. Color 1 is overwritten next, unread.
static void relax_first(int3 n, device half *x, device const half *b, device const uint *links, int3 id) {
    int i = Half(n).at(id, 0);
    uint k = links[i];
    x[i] = k ? to_half_safe(k == ALL_OPEN ? float(b[i]) * (1.0f / 6.0f) : float(b[i]) / total(k)) : half(0.0f);
}
// Color 1 was relaxed last, so its residual is exactly zero: visit only color 0.
static void restrict_one(int3 n, device const half *x, device const half *b, device const uint *links,
                         device half *coarse, int3 id) {
    Half h(n);
    float sum = 0;
    for (int m = 0; m < 4; m++) {
        Slot e = slot(h, int3(id.x, id.yz * 2 + int2(m & 1, m >> 1)), 0);
        uint k = links[e.i];
        if (k) sum += float(b[e.i]) - (total(k) * float(x[e.i]) - around_h(x, e, h, k));
    }
    coarse[Half(n / 2).spot(id)] = to_half_safe(0.5f * sum);
}
static void restrict_one_u8(int3 n, device const half *x, device const half *b, device const uchar *open0,
                            device half *coarse, int3 id) {
    Half h(n);
    float sum = 0;
    for (int m = 0; m < 4; m++) {
        Slot e = slot(h, int3(id.x, id.yz * 2 + int2(m & 1, m >> 1)), 0);
        uchar om = open0[e.i];
        if (om) sum += float(b[e.i]) - (total_u8(om) * float(x[e.i]) - around_u8_h(x, e, h, om));
    }
    coarse[Half(n / 2).spot(id)] = to_half_safe(0.5f * sum);
}
// Interpolate the coarse correction linearly. Copying it instead makes the number of
// iterations grow with the grid. Weights shrink with the face openings, so nothing leaks
// through walls. Color 1 is relaxed next without reading its old value: skip it.
static void prolong_one(int3 n, device half *x, device const half *coarse, device const uint *links,
                        device const uint *coarse_links, int3 id) {
    Half h(n), g(n / 2);
    Slot e = slot(h, id, 0);
    if (!links[e.i]) return;
    int3 c = e.c / 2, side = e.c & 1, m = n / 2;
    int middle = g.spot(c);
    uint k = coarse_links[middle];
    float base = float(coarse[middle]), sum = 0;
    float3 w = k == ALL_OPEN ? float3(0.25f) : 0.25 * float3(open(k, side.x), open(k, 2 + side.y), open(k, 4 + side.z));
    bool inner = all(c > 0) && all(c < m - 1);
    for (int j = 0; j < 8; j++) {
        int3 bit = int3(j & 1, j >> 1 & 1, j >> 2);
        int3 q = c + bit * (2 * side - 1);
        float3 v = select(1 - w, w, bit == 1);
        int i = g.spot(q);
        // Outside an open side the pressure is zero; inside a solid there is none, so reuse ours.
        bool outside = !inner && (any(q < 0) || any(q >= m));
        sum += v.x * v.y * v.z * (outside ? 0.0f : coarse_links[i] ? float(coarse[i]) : base);
    }
    x[e.i] = to_half_safe(float(x[e.i]) + sum);
}
static void prolong_one_u8(int3 n, device half *x, device const half *coarse, device const uchar *open0,
                           device const uint *coarse_links, int3 id) {
    Half h(n), g(n / 2);
    Slot e = slot(h, id, 0);
    if (!open0[e.i]) return;
    int3 c = e.c / 2, side = e.c & 1, m = n / 2;
    int middle = g.spot(c);
    uint k = coarse_links[middle];
    float base = float(coarse[middle]), sum = 0;
    float3 w = k == ALL_OPEN ? float3(0.25f) : 0.25 * float3(open(k, side.x), open(k, 2 + side.y), open(k, 4 + side.z));
    bool inner = all(c > 0) && all(c < m - 1);
    for (int j = 0; j < 8; j++) {
        int3 bit = int3(j & 1, j >> 1 & 1, j >> 2);
        int3 q = c + bit * (2 * side - 1);
        float3 v = select(1 - w, w, bit == 1);
        int i = g.spot(q);
        bool outside = !inner && (any(q < 0) || any(q >= m));
        sum += v.x * v.y * v.z * (outside ? 0.0f : coarse_links[i] ? float(coarse[i]) : base);
    }
    x[e.i] = to_half_safe(float(x[e.i]) + sum);
}
kernel void relax(constant int3 &n [[buffer(0)]], constant int &color [[buffer(1)]], device half *x [[buffer(2)]],
                  device const half *b [[buffer(3)]], device const uint *links [[buffer(4)]],
                  uint3 id [[thread_position_in_grid]]) {
    relax_one(n, color, x, b, links, int3(id));
}
kernel void relax_fast(constant int3 &n [[buffer(0)]], constant int &color [[buffer(1)]], device half *x [[buffer(2)]],
                       device const half *b [[buffer(3)]], device const uchar *open0 [[buffer(4)]],
                       uint3 id [[thread_position_in_grid]]) {
    relax_one_u8(n, color, x, b, open0, int3(id));
}
kernel void relax_zero(constant int3 &n [[buffer(0)]], device half *x [[buffer(1)]],
                       device const half *b [[buffer(2)]], device const uint *links [[buffer(3)]],
                       uint3 id [[thread_position_in_grid]]) {
    relax_first(n, x, b, links, int3(id));
}
kernel void restrict_residual(constant int3 &n [[buffer(0)]], device const half *x [[buffer(1)]],
                              device const half *b [[buffer(2)]], device const uint *links [[buffer(3)]],
                              device half *coarse [[buffer(4)]], uint3 id [[thread_position_in_grid]]) {
    restrict_one(n, x, b, links, coarse, int3(id));
}
kernel void restrict_fast(constant int3 &n [[buffer(0)]], device const half *x [[buffer(1)]],
                          device const half *b [[buffer(2)]], device const uchar *open0 [[buffer(3)]],
                          device half *coarse [[buffer(4)]], uint3 id [[thread_position_in_grid]]) {
    restrict_one_u8(n, x, b, open0, coarse, int3(id));
}
kernel void prolong(constant int3 &n [[buffer(0)]], device half *x [[buffer(1)]],
                    device const half *coarse [[buffer(2)]], device const uint *links [[buffer(3)]],
                    device const uint *coarse_links [[buffer(4)]], uint3 id [[thread_position_in_grid]]) {
    prolong_one(n, x, coarse, links, coarse_links, int3(id));
}
kernel void prolong_fast(constant int3 &n [[buffer(0)]], device half *x [[buffer(1)]],
                         device const half *coarse [[buffer(2)]], device const uchar *open0 [[buffer(3)]],
                         device const uint *coarse_links [[buffer(4)]], uint3 id [[thread_position_in_grid]]) {
    prolong_one_u8(n, x, coarse, open0, coarse_links, int3(id));
}
// The same for all the small levels at once, down to the smallest and up again, in one group of threads: there a launch
// takes longer than its work.
struct Tier {
    int3 n;
    int at;
}; // cells, and where the level begins in the arrays
kernel void small_tiers(constant Tier *tiers [[buffer(0)]], constant int4 &plan [[buffer(1)]],
                        device half *xs [[buffer(2)]], device half *bs [[buffer(3)]],
                        device const uint *all_links [[buffer(4)]], device const uchar *open0 [[buffer(5)]],
                        uint t [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    int count = plan.x, sweeps = plan.y, rounds = plan.z, flags = plan.w;
    bool skip_l0 = (flags & 1) != 0, fast_l0 = (flags & 2) != 0;
#define EACH(SIZE, WHAT)                                                                                               \
    {                                                                                                                  \
        int3 m = SIZE;                                                                                                 \
        int row = m.x, slab = row * m.y;                                                                               \
        for (int k = t; k < slab * m.z; k += threads) {                                                                \
            int z = k / slab, rest = k - z * slab, y = rest / row;                                                     \
            int3 id = int3(rest - y * row, y, z);                                                                      \
            WHAT;                                                                                                      \
        }                                                                                                              \
        threadgroup_barrier(mem_flags::mem_device);                                                                    \
    }
#define LEVEL(L)                                                                                                       \
    int3 n = tiers[L].n, half_n = int3((n.x + 1) / 2, n.yz);                                                           \
    device half *x = xs + tiers[L].at, *b = bs + tiers[L].at;                                                          \
    device const uint *links = all_links + tiers[L].at
    for (int l = 0; l < count; l++) {
        LEVEL(l);
        bool u8 = fast_l0 && l == 0;
        if (!(skip_l0 && l == 0)) EACH(half_n, relax_first(n, x, b, links, id));
        if (l + 1 == count) {
            if (u8) {
                for (int i = 0; i < rounds; i++) EACH(half_n, relax_one_u8(n, 1 - (i & 1), x, b, open0, id));
            } else {
                for (int i = 0; i < rounds; i++) EACH(half_n, relax_one(n, 1 - (i & 1), x, b, links, id));
            }
            break;
        }
        if (u8) {
            for (int i = 0; i < 2 * sweeps - 1; i++) EACH(half_n, relax_one_u8(n, 1 - (i & 1), x, b, open0, id));
            EACH(tiers[l + 1].n, restrict_one_u8(n, x, b, open0, bs + tiers[l + 1].at, id));
        } else {
            for (int i = 0; i < 2 * sweeps - 1; i++) EACH(half_n, relax_one(n, 1 - (i & 1), x, b, links, id));
            EACH(tiers[l + 1].n, restrict_one(n, x, b, links, bs + tiers[l + 1].at, id));
        }
    }
    for (int l = count - 2; l >= 0; l--) {
        LEVEL(l);
        if (fast_l0 && l == 0) {
            EACH(half_n, prolong_one_u8(n, x, xs + tiers[l + 1].at, open0, all_links + tiers[l + 1].at, id));
            for (int i = 0; i < 2 * sweeps; i++) EACH(half_n, relax_one_u8(n, 1 - (i & 1), x, b, open0, id));
        } else {
            EACH(half_n, prolong_one(n, x, xs + tiers[l + 1].at, links, all_links + tiers[l + 1].at, id));
            for (int i = 0; i < 2 * sweeps; i++) EACH(half_n, relax_one(n, 1 - (i & 1), x, b, links, id));
        }
    }
}

// Conjugate gradients. Scalars live on the GPU: 0 rz, 1 dAd, 3 |r|^2, 4 |b|^2, 5 z.Ad.
// The preconditioner is not quite symmetric, so each direction is made conjugate to the last explicitly.
kernel void apply(constant int3 &n [[buffer(0)]], device const float *x [[buffer(1)]],
                  device const uint *links [[buffer(2)]], device float *out [[buffer(3)]], SUMS [[buffer(4)]], WHERE) {
    Half h(n);
    Slot e = either(h, id, n);
    uint k = links[e.i];
    float v = total(k) * x[e.i] - around(x, e, h, k);
    out[e.i] = v;
    SUM(v * x[e.i]);
}
kernel void apply_fast(constant int3 &n [[buffer(0)]], device const float *x [[buffer(1)]],
                       device const uchar *open0 [[buffer(2)]], device float *out [[buffer(3)]], SUMS [[buffer(4)]],
                       WHERE) {
    Half h(n);
    Slot e = either(h, id, n);
    uchar m = open0[e.i];
    float v = total_u8(m) * x[e.i] - around_u8_f(x, e, h, m);
    out[e.i] = v;
    SUM(v * x[e.i]);
}
// The first direction is the preconditioned residual itself.
kernel void product_first(constant int3 &n [[buffer(0)]], device const float *r [[buffer(1)]],
                          device const half *z [[buffer(2)]], device float *d [[buffer(3)]], SUMS [[buffer(4)]],
                          WHERE) {
    Half h(n);
    int i = either(h, id, n).i;
    float x = float(z[i]);
    d[i] = x;
    SUM(r[i] * x);
}
kernel void products(constant int3 &n [[buffer(0)]], device const float *r [[buffer(1)]],
                     device const float *ad [[buffer(2)]], device const half *z [[buffer(3)]], SUMS [[buffer(4)]],
                     WHERE) {
    Half h(n);
    int i = either(h, id, n).i;
    float x = float(z[i]);
    SUM(r[i] * x);
    SUM_TOO(ad[i] * x);
}
kernel void advance(constant int3 &n [[buffer(0)]], device const float *k [[buffer(1)]], device float *q [[buffer(2)]],
                    device float *r [[buffer(3)]], device const float *d [[buffer(4)]],
                    device const float *ad [[buffer(5)]], SUMS [[buffer(6)]], WHERE) {
    Half h(n);
    int i = either(h, id, n).i;
    float a = k[1] > 0 ? k[0] / k[1] : 0;
    float next = r[i] - a * ad[i];
    q[i] += a * d[i];
    r[i] = next;
    SUM(next * next);
}
kernel void direction(constant int3 &n [[buffer(0)]], device const float *k [[buffer(1)]],
                      device float *d [[buffer(2)]], device const half *z [[buffer(3)]],
                      uint3 id [[thread_position_in_grid]]) {
    Half h(n);
    int i = either(h, id, n).i;
    d[i] = float(z[i]) - (k[1] > 0 ? k[5] / k[1] : 0) * d[i];
}
// Adds up `count` numbers of `in`, and as many behind them for a second sum: 256 to one, in the same order whoever does
// it.
#define ADDS                                                                                                           \
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],                                \
        uint groups [[simdgroups_per_threadgroup]], threadgroup float *part [[threadgroup(0)]]
static float add_up(device const float *in, uint from, uint count, uint t, uint sg, uint groups,
                    threadgroup float *part) {
    uint i = from + t;
    part[sg] = simd_sum(i < count ? in[i] : 0.0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0;
    if (t == 0)
        for (uint j = 0; j < groups; j++) s += part[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}
kernel void reduce(device const float *in [[buffer(0)]], device float *out [[buffer(1)]],
                   constant uint2 &count [[buffer(2)]], uint3 g [[threadgroup_position_in_grid]],
                   uint3 all [[threadgroups_per_grid]], ADDS) {
    for (uint k = 0; k < count.y; k++) {
        float s = add_up(in + k * count.x, g.x * 256, count.x, t, sg, groups, part);
        if (t == 0) out[k * all.x + g.x] = s;
    }
}
// Few enough for one group: to the end, into the scalars.
kernel void reduce_last(device const float *in [[buffer(0)]], device float *rest [[buffer(1)]],
                        constant uint4 &count [[buffer(2)]], device float *k [[buffer(3)]], ADDS) {
    for (uint j = 0; j < count.y; j++) {
        uint n = count.x;
        device const float *from = in + j * n;
        while (true) {
            uint m = (n + 255) / 256;
            float s = 0;
            for (uint g = 0; g < m; g++) {
                s = add_up(from, g * 256, n, t, sg, groups, part);
                if (t == 0 && m > 1) rest[g] = s;
            }
            if (m == 1) {
                if (t == 0) k[j == 0 ? count.z : count.w] = s;
                break;
            }
            threadgroup_barrier(mem_flags::mem_device);
            from = rest;
            n = m;
        }
    }
}
