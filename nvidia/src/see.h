// Only for instruments (probe.rs): pointers that know where their buffer ends and tell who looked where. Stands behind metal.h.
namespace metal {
struct mk_seen { void *p, *e; uint *log; int which; template <class T> __forceinline__ operator T *() const { return (T *)p; } };
// log: [0] accesses out of range, [1] what is asked (1: who touches the bytes [2,3]..[4,5]; 2: what does the thread [6..8] touch; 3: which words do several threads touch), [9] and [10] counts, [14] that anybody looked at all;
// from 32: out of range, 8 words each; from 288: threads, 4 words each; from 1312: accesses, 4 words each; from 8192: zeros, given to who reads outside.
MK bool mk_look(const char *q, uint size, const char *lo, const char *hi, uint *log, int which) {
    bool in = q >= lo && q + size <= hi; if (!log[14]) log[14] = 1;
    uint x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y, z = blockIdx.z * blockDim.z + threadIdx.z;
    if (!in) { uint n = ::atomicAdd(&log[0], 1u); if (n < 32) { uint *r = log + 32 + n * 8; r[0] = which; r[1] = size; *(long long *)(r + 2) = q - lo; r[4] = x; r[5] = y; r[6] = z; } }
    if (log[1] == 1 && q < *(const char **)(log + 4) && q + size > *(const char **)(log + 2)) { uint n = ::atomicAdd(&log[9], 1u); if (n < 256) { uint *r = log + 288 + n * 4; r[0] = x; r[1] = y; r[2] = z; } }
    if (log[1] == 2 && x == log[6] && y == log[7] && z == log[8]) { uint n = ::atomicAdd(&log[10], 1u); if (n < 1024) { uint *r = log + 1312 + n * 4; r[0] = which; r[1] = size; *(long long *)(r + 2) = q - lo; } }
    // 3: who touches the words of [2,3]..[4,5] is noted in a table of the same size at [12,13]; the highest bit says that more than one thread came.
    if (log[1] == 3 && in && q >= *(const char **)(log + 2) && q < *(const char **)(log + 4)) {
        uint *own = *(uint **)(log + 12) + (q - *(const char **)(log + 2)) / 4;
        uint me = ((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * (blockDim.x * blockDim.y * blockDim.z) + (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x + 1 & 0x7fffffffu;
        for (uint k = 0; k < (size + 3) / 4; k++) { uint had = ::atomicCAS(&own[k], 0u, me); if (had != 0 && (had & 0x7fffffffu) != me && !(had >> 31)) ::atomicOr(&own[k], 0x80000000u); }
    }
    return in;
}
template <class T> struct mk_see {
    T *p; const char *lo, *hi; uint *log; int which;
    __forceinline__ mk_see() {}
    __forceinline__ mk_see(T *q) : p(q), lo(0), hi(0), log(0), which(0) {}
    __forceinline__ mk_see(mk_seen s) : p((T *)s.p), lo((const char *)s.p), hi((const char *)s.e), log(s.log), which(s.which) {}
    template <class U> __forceinline__ mk_see(const mk_see<U> &o) : p((T *)o.p), lo(o.lo), hi(o.hi), log(o.log), which(o.which) {}
    __forceinline__ T &at(T *q) const { if (log && !mk_look((const char *)q, sizeof(T), lo, hi, log, which)) return *(T *)(log + 8192); return *q; }
    template <class I> __forceinline__ T &operator[](I i) const { return at(p + i); }
    __forceinline__ T &operator*() const { return at(p); }
    __forceinline__ T *operator->() const { return &at(p); }
    __forceinline__ operator T *() const { return &at(p); }
    template <class I> __forceinline__ mk_see operator+(I i) const { mk_see s = *this; s.p = p + i; return s; }
};
}
