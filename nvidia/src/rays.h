// The part of `metal_raytracing` that Stoked's programs use, on OptiX. A ray is followed by `optixTraverse`, which comes back with what it met,
// so programs can ask from anywhere: loops, lambdas, helper functions. No hit or miss programs are run.
#ifndef MK_OPTIX
enum { OPTIX_RAY_FLAG_DISABLE_ANYHIT = 1, OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT = 4 };   // CUDA itself has no rays; no kernel compiled that way asks for one
#endif
namespace metal {
enum class intersection_type { none, triangle, bounding_box };
enum class geometry_type { none = 0, triangle = 1, bounding_box = 2, all = 3 };
enum class forced_opacity { none, opaque, non_opaque };
struct triangle_data {}; struct instancing {};
struct ray {
    float3 origin; float min_distance; float3 direction; float max_distance;
    ray() = default;
    __forceinline__ ray(float3 o, float3 d, float from = 0, float to = INFINITY) : origin(o), min_distance(from), direction(d), max_distance(to) {}
};
struct mk_hit { intersection_type type; float distance; uint primitive_id, geometry_id, instance_id; float2 triangle_barycentric_coord; };
#if defined(MK_OPTIX) && !defined(MK_LAID)
struct mk_met { uint hit, primitive, instance; float distance, u, v; };
// OptiX lays every function that searches into each place that calls it, unless its name begins like this one's. Laid in, the renderer's program takes 60 to 95 s to build and `flag` 32.5 ms a frame at
// 1080p; called, 2 to 4 s and 37.1 ms (L40S, driver 570.133, 29 December 2026). So there are both forms, MK_LAID and this one: forms.rs. They must stay the same in what they answer.
// The answer comes back by value: through a pointer, smoke came out too bright, whatever the stack (`rays_from_smoke_meet_the_walls`). OptiX does not count its stack: see `CALLED` in rays.rs.
extern "C" __noinline__ __device__ mk_met __optix_enabled__mk_follow(unsigned long long scene, float ox, float oy, float oz, float dx, float dy, float dz, float from, float to, uint mask, uint flags) {
    ::optixTraverse(OptixTraversableHandle(scene), ::make_float3(ox, oy, oz), ::make_float3(dx, dy, dz), from, to, 0.0f, OptixVisibilityMask(mask), flags, 0, 0, 0);
    if (!::optixHitObjectIsHit()) return {0, 0, 0, 0.0f, 0.0f, 0.0f};
    return {1, ::optixHitObjectGetPrimitiveIndex(), ::optixHitObjectGetInstanceIndex(), ::optixHitObjectGetRayTmax(), __uint_as_float(::optixHitObjectGetAttribute_0()), __uint_as_float(::optixHitObjectGetAttribute_1())};
}
#endif
template <class... Tags> struct intersector {
    typedef mk_hit result_type;
    uint flags;
    __forceinline__ intersector() : flags(OPTIX_RAY_FLAG_DISABLE_ANYHIT) {}
    __forceinline__ void assume_geometry_type(geometry_type) {}
    __forceinline__ void force_opacity(forced_opacity) {}   // everything is opaque
    __forceinline__ void accept_any_intersection(bool yes) { if (yes) flags |= OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT; else flags &= ~uint(OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT); }
    __forceinline__ mk_hit intersect(const ray &r, instance_acceleration_structure scene, uint mask = ~0u) const {
        mk_hit h; h.type = intersection_type::none; h.distance = r.max_distance; h.primitive_id = h.geometry_id = h.instance_id = 0; h.triangle_barycentric_coord = float2(0.0f);
#ifdef MK_OPTIX
        // Metal lets a ray with a number that is none meet nothing; OptiX leaves open what happens then.
        float3 o = r.origin, d = r.direction; uint odd = 0;
        #define MK_ODD(X) odd |= uint((__float_as_uint(X) & 0x7f800000u) == 0x7f800000u);
        MK_ODD(o.x) MK_ODD(o.y) MK_ODD(o.z) MK_ODD(d.x) MK_ODD(d.y) MK_ODD(d.z) MK_ODD(r.min_distance)
        #undef MK_ODD
        if (odd || !(r.min_distance <= r.max_distance)) return h;
#ifdef MK_LAID
        ::optixTraverse(OptixTraversableHandle(scene.handle), ::make_float3(o.x, o.y, o.z), ::make_float3(d.x, d.y, d.z), r.min_distance, r.max_distance, 0.0f, OptixVisibilityMask(mask & 255), flags, 0, 0, 0);
        if (!::optixHitObjectIsHit()) return h;
        h.type = intersection_type::triangle; h.distance = ::optixHitObjectGetRayTmax(); h.primitive_id = ::optixHitObjectGetPrimitiveIndex(); h.instance_id = ::optixHitObjectGetInstanceIndex();
        h.triangle_barycentric_coord = float2(__uint_as_float(::optixHitObjectGetAttribute_0()), __uint_as_float(::optixHitObjectGetAttribute_1()));
#else
        const mk_met m = __optix_enabled__mk_follow(scene.handle, o.x, o.y, o.z, d.x, d.y, d.z, r.min_distance, r.max_distance, mask & 255, flags);
        if (!m.hit) return h;
        h.type = intersection_type::triangle; h.distance = m.distance; h.primitive_id = m.primitive; h.instance_id = m.instance; h.triangle_barycentric_coord = float2(m.u, m.v);
#endif
#endif
        return h;
    }
};
}
