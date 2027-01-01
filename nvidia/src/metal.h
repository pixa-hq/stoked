// The part of the Metal shading language that Stoked's programs use, for CUDA C++ (NVRTC).
// Written for Stoked. `rewrite.rs` puts a program inside `namespace metal`, right after this text.
// MK_SW2 / MK_SW3 / MK_SW4 list the swizzles the program uses; they are defined before this file.
#pragma once
#define device
#define thread
#define constant const
// CUDA's own words are made from `constant` and `device`, which mean something else here.
#undef __constant__
#define __constant__ __attribute__((__constant__))
#undef __device__
#define __device__ __attribute__((__device__))
#define M_PI_F 3.14159274101257324219f
#define M_1_PI_F 0.31830987334251403809f
#define M_PI_2_F 1.57079637050628662109f
#undef INFINITY
#define INFINITY (__int_as_float(0x7f800000))
#undef NAN
#define NAN (__int_as_float(0x7fc00000))
#define MK static __forceinline__
namespace metal {
typedef unsigned char uchar; typedef unsigned short ushort; typedef unsigned int uint; typedef unsigned long long ulong;
using ::size_t;

struct half {
    ushort bits;
    half() = default;
    __forceinline__ half(float v) { asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(v)); }
    __forceinline__ operator float() const { float v; asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(bits)); return v; }
};

template <class T> struct vec2; template <class T> struct vec3; template <class T> struct vec4;
// Some of a vector's numbers, in any order, as a vector of its own. Lies over the numbers themselves.
template <class T, int N, int A, int B> struct Swz2 {
    T d[N];
    __forceinline__ operator vec2<T>() const;
    __forceinline__ Swz2 &operator=(vec2<T> v); __forceinline__ Swz2 &operator=(const Swz2 &v);
    __forceinline__ Swz2 &operator+=(vec2<T> v); __forceinline__ Swz2 &operator-=(vec2<T> v); __forceinline__ Swz2 &operator*=(vec2<T> v); __forceinline__ Swz2 &operator/=(vec2<T> v);
};
template <class T, int N, int A, int B, int C> struct Swz3 {
    T d[N];
    __forceinline__ operator vec3<T>() const;
    __forceinline__ Swz3 &operator=(vec3<T> v); __forceinline__ Swz3 &operator=(const Swz3 &v);
    __forceinline__ Swz3 &operator+=(vec3<T> v); __forceinline__ Swz3 &operator-=(vec3<T> v); __forceinline__ Swz3 &operator*=(vec3<T> v); __forceinline__ Swz3 &operator/=(vec3<T> v);
};
template <class T, int N, int A, int B, int C, int D> struct Swz4 {
    T d[N];
    __forceinline__ operator vec4<T>() const;
    __forceinline__ Swz4 &operator=(vec4<T> v); __forceinline__ Swz4 &operator=(const Swz4 &v);
};
// Plain numbers for vectors of `half`, whose own constructor is one step too far away.
template <bool B, class T> struct mk_if {}; template <class T> struct mk_if<true, T> { typedef T type; };
template <class T, class U> struct mk_num { enum { yes = 0 }; };
template <> struct mk_num<half, int> { enum { yes = 1 }; }; template <> struct mk_num<half, float> { enum { yes = 1 }; }; template <> struct mk_num<half, uint> { enum { yes = 1 }; };

// Lists of swizzles come as X(name, A, B[, C[, D]]) and are cut by how many numbers the vector has.
template <class T, int N, int... I> struct MkPick;
template <class T, int N, int A, int B> struct MkPick<T, N, A, B> { typedef Swz2<T, N, A, B> type; };
template <class T, int N, int A, int B, int C> struct MkPick<T, N, A, B, C> { typedef Swz3<T, N, A, B, C> type; };
template <class T, int N, int A, int B, int C, int D> struct MkPick<T, N, A, B, C, D> { typedef Swz4<T, N, A, B, C, D> type; };
#define MK_S(NAME, ...) typename MkPick<T, MK_N, __VA_ARGS__>::type NAME;

// Indexing picks by comparison wherever it only reads. `d[i]` needs an address, so the whole vector goes through the thread's stack in memory: `noise(p)[k]` did, in every program.
template <class T> struct alignas(2 * sizeof(T)) vec2 {
#define MK_N 2
    union { struct { T x, y; }; struct { T r, g; }; T d[2]; MK_SW2 };
#undef MK_N
    vec2() = default;
    __forceinline__ constexpr vec2(const vec2 &v) : x(v.x), y(v.y) {}
    template <class U, class = typename mk_if<mk_num<T, U>::yes, U>::type> __forceinline__ vec2(U a) : vec2(T(float(a))) {}
    __forceinline__ constexpr vec2(T a) : x(a), y(a) {}
    __forceinline__ constexpr vec2(T a, T b) : x(a), y(b) {}
    template <class U> __forceinline__ explicit vec2(vec2<U> v) : x(T(v.x)), y(T(v.y)) {}
    template <class U, int N, int A, int B> __forceinline__ explicit vec2(const Swz2<U, N, A, B> &v) : x(T(v.d[A])), y(T(v.d[B])) {}
    __forceinline__ vec2 &operator=(const vec2 &v) { x = v.x; y = v.y; return *this; }
    __forceinline__ T &operator[](int i) & { return d[i]; }
    __forceinline__ T operator[](int i) const & { return i == 0 ? x : y; }
    __forceinline__ T operator[](int i) && { return i == 0 ? x : y; }
};
template <class T> struct alignas(4 * sizeof(T)) vec3 {
#define MK_N 3
    union { struct { T x, y, z; }; struct { T r, g, b; }; T d[3]; MK_SW3 };
#undef MK_N
    vec3() = default;
    __forceinline__ constexpr vec3(const vec3 &v) : x(v.x), y(v.y), z(v.z) {}
    template <class U, class = typename mk_if<mk_num<T, U>::yes, U>::type> __forceinline__ vec3(U a) : vec3(T(float(a))) {}
    __forceinline__ constexpr vec3(T a) : x(a), y(a), z(a) {}
    __forceinline__ constexpr vec3(T a, T b, T c) : x(a), y(b), z(c) {}
    __forceinline__ vec3(vec2<T> v, T c) : x(v.x), y(v.y), z(c) {}
    __forceinline__ vec3(T a, vec2<T> v) : x(a), y(v.x), z(v.y) {}
    template <class U> __forceinline__ explicit vec3(vec3<U> v) : x(T(v.x)), y(T(v.y)), z(T(v.z)) {}
    template <class U, int N, int A, int B, int C> __forceinline__ explicit vec3(const Swz3<U, N, A, B, C> &v) : x(T(v.d[A])), y(T(v.d[B])), z(T(v.d[C])) {}
    __forceinline__ vec3 &operator=(const vec3 &v) { x = v.x; y = v.y; z = v.z; return *this; }
    __forceinline__ T &operator[](int i) & { return d[i]; }
    __forceinline__ T operator[](int i) const & { return i == 0 ? x : i == 1 ? y : z; }
    __forceinline__ T operator[](int i) && { return i == 0 ? x : i == 1 ? y : z; }
};
template <class T> struct alignas(4 * sizeof(T)) vec4 {
#define MK_N 4
    union { struct { T x, y, z, w; }; struct { T r, g, b, a; }; T d[4]; MK_SW4 };
#undef MK_N
    vec4() = default;
    __forceinline__ constexpr vec4(const vec4 &v) : x(v.x), y(v.y), z(v.z), w(v.w) {}
    template <class U, class = typename mk_if<mk_num<T, U>::yes, U>::type> __forceinline__ vec4(U a) : vec4(T(float(a))) {}
    __forceinline__ constexpr vec4(T a) : x(a), y(a), z(a), w(a) {}
    __forceinline__ constexpr vec4(T a, T b, T c, T e) : x(a), y(b), z(c), w(e) {}
    __forceinline__ vec4(vec3<T> v, T e) : x(v.x), y(v.y), z(v.z), w(e) {}
    __forceinline__ vec4(T a, vec3<T> v) : x(a), y(v.x), z(v.y), w(v.z) {}
    __forceinline__ vec4(vec2<T> v, T c, T e) : x(v.x), y(v.y), z(c), w(e) {}
    __forceinline__ vec4(T a, T b, vec2<T> v) : x(a), y(b), z(v.x), w(v.y) {}
    __forceinline__ vec4(T a, vec2<T> v, T e) : x(a), y(v.x), z(v.y), w(e) {}
    __forceinline__ vec4(vec2<T> v, vec2<T> u) : x(v.x), y(v.y), z(u.x), w(u.y) {}
    template <class U> __forceinline__ explicit vec4(vec4<U> v) : x(T(v.x)), y(T(v.y)), z(T(v.z)), w(T(v.w)) {}
    __forceinline__ vec4 &operator=(const vec4 &v) { x = v.x; y = v.y; z = v.z; w = v.w; return *this; }
    __forceinline__ T &operator[](int i) & { return d[i]; }
    __forceinline__ T operator[](int i) const & { return i == 0 ? x : i == 1 ? y : i == 2 ? z : w; }
    __forceinline__ T operator[](int i) && { return i == 0 ? x : i == 1 ? y : i == 2 ? z : w; }
};
template <class T, int N, int A, int B> __forceinline__ Swz2<T, N, A, B>::operator vec2<T>() const { return vec2<T>(d[A], d[B]); }
template <class T, int N, int A, int B> __forceinline__ Swz2<T, N, A, B> &Swz2<T, N, A, B>::operator=(vec2<T> v) { d[A] = v.x; d[B] = v.y; return *this; }
template <class T, int N, int A, int B> __forceinline__ Swz2<T, N, A, B> &Swz2<T, N, A, B>::operator=(const Swz2 &v) { T a = v.d[A], b = v.d[B]; d[A] = a; d[B] = b; return *this; }
template <class T, int N, int A, int B, int C> __forceinline__ Swz3<T, N, A, B, C>::operator vec3<T>() const { return vec3<T>(d[A], d[B], d[C]); }
template <class T, int N, int A, int B, int C> __forceinline__ Swz3<T, N, A, B, C> &Swz3<T, N, A, B, C>::operator=(vec3<T> v) { d[A] = v.x; d[B] = v.y; d[C] = v.z; return *this; }
template <class T, int N, int A, int B, int C> __forceinline__ Swz3<T, N, A, B, C> &Swz3<T, N, A, B, C>::operator=(const Swz3 &v) { T a = v.d[A], b = v.d[B], c = v.d[C]; d[A] = a; d[B] = b; d[C] = c; return *this; }
template <class T, int N, int A, int B, int C, int D> __forceinline__ Swz4<T, N, A, B, C, D>::operator vec4<T>() const { return vec4<T>(d[A], d[B], d[C], d[D]); }
template <class T, int N, int A, int B, int C, int D> __forceinline__ Swz4<T, N, A, B, C, D> &Swz4<T, N, A, B, C, D>::operator=(vec4<T> v) { d[A] = v.x; d[B] = v.y; d[C] = v.z; d[D] = v.w; return *this; }
template <class T, int N, int A, int B, int C, int D> __forceinline__ Swz4<T, N, A, B, C, D> &Swz4<T, N, A, B, C, D>::operator=(const Swz4 &v) { return *this = vec4<T>(v); }
#define MK_OP(OP) \
template <class T, int N, int A, int B> __forceinline__ Swz2<T, N, A, B> &Swz2<T, N, A, B>::operator OP(vec2<T> v) { d[A] OP v.x; d[B] OP v.y; return *this; } \
template <class T, int N, int A, int B, int C> __forceinline__ Swz3<T, N, A, B, C> &Swz3<T, N, A, B, C>::operator OP(vec3<T> v) { d[A] OP v.x; d[B] OP v.y; d[C] OP v.z; return *this; }
MK_OP(+=) MK_OP(-=) MK_OP(*=) MK_OP(/=)
#undef MK_OP

#define MK_T(T) typedef vec2<T> T##2; typedef vec3<T> T##3; typedef vec4<T> T##4;
MK_T(float) MK_T(half) MK_T(int) MK_T(uint) MK_T(short) MK_T(ushort) MK_T(char) MK_T(uchar) MK_T(bool)
#undef MK_T

struct packed_float2 {
    float x, y;
    packed_float2() = default;
    __forceinline__ packed_float2(float2 v) : x(v.x), y(v.y) {}
    __forceinline__ packed_float2(float a, float b) : x(a), y(b) {}
    __forceinline__ operator float2() const { return float2(x, y); }
    __forceinline__ float &operator[](int i) { return (&x)[i]; }
    __forceinline__ float operator[](int i) const { return i == 0 ? x : y; }
};
struct packed_float3 {
    float x, y, z;
    packed_float3() = default;
    __forceinline__ packed_float3(float v) : x(v), y(v), z(v) {}
    __forceinline__ packed_float3(float3 v) : x(v.x), y(v.y), z(v.z) {}
    template <int N, int A, int B, int C> __forceinline__ packed_float3(const Swz3<float, N, A, B, C> &v) : x(v.d[A]), y(v.d[B]), z(v.d[C]) {}
    __forceinline__ packed_float3(float a, float b, float c) : x(a), y(b), z(c) {}
    __forceinline__ operator float3() const { return float3(x, y, z); }
    __forceinline__ float &operator[](int i) { return (&x)[i]; }
    __forceinline__ float operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; }
    __forceinline__ packed_float3 &operator+=(float3 v) { x += v.x; y += v.y; z += v.z; return *this; }
    __forceinline__ packed_float3 &operator-=(float3 v) { x -= v.x; y -= v.y; z -= v.z; return *this; }
    __forceinline__ packed_float3 &operator*=(float3 v) { x *= v.x; y *= v.y; z *= v.z; return *this; }
};

struct packed_float4 {
    float x, y, z, w;
    packed_float4() = default;
    __forceinline__ packed_float4(float4 v) : x(v.x), y(v.y), z(v.z), w(v.w) {}
    __forceinline__ packed_float4(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {}
    __forceinline__ operator float4() const { return float4(x, y, z, w); }
    __forceinline__ float &operator[](int i) { return (&x)[i]; }
    __forceinline__ float operator[](int i) const { return i == 0 ? x : i == 1 ? y : i == 2 ? z : w; }
};

// ---- Arithmetic. Plain overloads and no templates, so that swizzles and packed vectors turn into vectors by themselves.
#define MK_BIN(R, V, T, OP) \
MK R##2 operator OP(V##2 a, V##2 b) { return R##2(a.x OP b.x, a.y OP b.y); } \
MK R##2 operator OP(V##2 a, T b) { return R##2(a.x OP b, a.y OP b); } \
MK R##2 operator OP(T a, V##2 b) { return R##2(a OP b.x, a OP b.y); } \
MK R##3 operator OP(V##3 a, V##3 b) { return R##3(a.x OP b.x, a.y OP b.y, a.z OP b.z); } \
MK R##3 operator OP(V##3 a, T b) { return R##3(a.x OP b, a.y OP b, a.z OP b); } \
MK R##3 operator OP(T a, V##3 b) { return R##3(a OP b.x, a OP b.y, a OP b.z); } \
MK R##4 operator OP(V##4 a, V##4 b) { return R##4(a.x OP b.x, a.y OP b.y, a.z OP b.z, a.w OP b.w); } \
MK R##4 operator OP(V##4 a, T b) { return R##4(a.x OP b, a.y OP b, a.z OP b, a.w OP b); } \
MK R##4 operator OP(T a, V##4 b) { return R##4(a OP b.x, a OP b.y, a OP b.z, a OP b.w); }
// By reference: with a plain vector here NVRTC 12.8 trips over what has to be turned into one first (swizzles, packed vectors).
#define MK_SET(V, OP) \
MK V##2 &operator OP##=(V##2 &a, const V##2 &b) { a.x = a.x OP b.x; a.y = a.y OP b.y; return a; } \
MK V##3 &operator OP##=(V##3 &a, const V##3 &b) { a.x = a.x OP b.x; a.y = a.y OP b.y; a.z = a.z OP b.z; return a; } \
MK V##4 &operator OP##=(V##4 &a, const V##4 &b) { a.x = a.x OP b.x; a.y = a.y OP b.y; a.z = a.z OP b.z; a.w = a.w OP b.w; return a; }
#define MK_ONE(V, OP) \
MK V##2 operator OP(V##2 a) { return V##2(OP a.x, OP a.y); } \
MK V##3 operator OP(V##3 a) { return V##3(OP a.x, OP a.y, OP a.z); } \
MK V##4 operator OP(V##4 a) { return V##4(OP a.x, OP a.y, OP a.z, OP a.w); }
#define MK_ARITH(T) MK_BIN(T, T, T, +) MK_BIN(T, T, T, -) MK_BIN(T, T, T, *) MK_BIN(T, T, T, /) MK_SET(T, +) MK_SET(T, -) MK_SET(T, *) MK_SET(T, /) MK_ONE(T, -) \
MK_BIN(bool, T, T, <) MK_BIN(bool, T, T, >) MK_BIN(bool, T, T, <=) MK_BIN(bool, T, T, >=) MK_BIN(bool, T, T, ==) MK_BIN(bool, T, T, !=)
#define MK_WHOLE(T) MK_BIN(T, T, T, %) MK_BIN(T, T, T, &) MK_BIN(T, T, T, |) MK_BIN(T, T, T, ^) MK_BIN(T, T, T, <<) MK_BIN(T, T, T, >>) MK_SET(T, %) MK_SET(T, &) MK_SET(T, |) MK_SET(T, ^) MK_SET(T, <<) MK_SET(T, >>) MK_ONE(T, ~)
MK_ARITH(float) MK_ARITH(int) MK_ARITH(uint) MK_WHOLE(int) MK_WHOLE(uint)
MK_BIN(bool, bool, bool, &&) MK_BIN(bool, bool, bool, ||) MK_BIN(bool, bool, bool, &) MK_BIN(bool, bool, bool, |) MK_BIN(bool, bool, bool, ==) MK_BIN(bool, bool, bool, !=) MK_ONE(bool, !)

// ---- Functions, number by number.
#define MK_F1(NAME, EXPR) MK float NAME(float x) { return EXPR; } \
MK float2 NAME(float2 v) { return float2(NAME(v.x), NAME(v.y)); } MK float3 NAME(float3 v) { return float3(NAME(v.x), NAME(v.y), NAME(v.z)); } MK float4 NAME(float4 v) { return float4(NAME(v.x), NAME(v.y), NAME(v.z), NAME(v.w)); }
MK_F1(sqrt, ::sqrtf(x)) MK_F1(rsqrt, ::rsqrtf(x)) MK_F1(exp, ::expf(x)) MK_F1(exp2, ::exp2f(x)) MK_F1(log, ::logf(x)) MK_F1(log2, ::log2f(x)) MK_F1(log10, ::log10f(x))
MK_F1(sin, ::sinf(x)) MK_F1(cos, ::cosf(x)) MK_F1(tan, ::tanf(x)) MK_F1(asin, ::asinf(x)) MK_F1(acos, ::acosf(x)) MK_F1(atan, ::atanf(x)) MK_F1(sinh, ::sinhf(x)) MK_F1(cosh, ::coshf(x)) MK_F1(tanh, ::tanhf(x))
MK_F1(floor, ::floorf(x)) MK_F1(ceil, ::ceilf(x)) MK_F1(rint, ::rintf(x)) MK_F1(round, ::roundf(x)) MK_F1(trunc, ::truncf(x)) MK_F1(abs, ::fabsf(x)) MK_F1(fabs, ::fabsf(x))
MK_F1(saturate, ::__saturatef(x)) MK_F1(fract, ::fminf(x - ::floorf(x), 0.999999940395355224609375f)) MK_F1(sign, x > 0 ? 1.0f : x < 0 ? -1.0f : 0.0f)
#define MK_E2(T, NAME) MK T##2 NAME(T##2 a, T##2 b) { return T##2(NAME(a.x, b.x), NAME(a.y, b.y)); } MK T##3 NAME(T##3 a, T##3 b) { return T##3(NAME(a.x, b.x), NAME(a.y, b.y), NAME(a.z, b.z)); } \
MK T##4 NAME(T##4 a, T##4 b) { return T##4(NAME(a.x, b.x), NAME(a.y, b.y), NAME(a.z, b.z), NAME(a.w, b.w)); }
#define MK_E3(T, NAME) MK T##2 NAME(T##2 a, T##2 b, T##2 c) { return T##2(NAME(a.x, b.x, c.x), NAME(a.y, b.y, c.y)); } MK T##3 NAME(T##3 a, T##3 b, T##3 c) { return T##3(NAME(a.x, b.x, c.x), NAME(a.y, b.y, c.y), NAME(a.z, b.z, c.z)); } \
MK T##4 NAME(T##4 a, T##4 b, T##4 c) { return T##4(NAME(a.x, b.x, c.x), NAME(a.y, b.y, c.y), NAME(a.z, b.z, c.z), NAME(a.w, b.w, c.w)); }
MK float min(float a, float b) { return ::fminf(a, b); } MK float max(float a, float b) { return ::fmaxf(a, b); }
MK int min(int a, int b) { return a < b ? a : b; } MK int max(int a, int b) { return a > b ? a : b; }
MK uint min(uint a, uint b) { return a < b ? a : b; } MK uint max(uint a, uint b) { return a > b ? a : b; }
MK float clamp(float x, float a, float b) { return ::fminf(::fmaxf(x, a), b); } MK int clamp(int x, int a, int b) { return min(max(x, a), b); } MK uint clamp(uint x, uint a, uint b) { return min(max(x, a), b); }
MK_E2(float, min) MK_E2(float, max) MK_E2(int, min) MK_E2(int, max) MK_E2(uint, min) MK_E2(uint, max) MK_E3(float, clamp) MK_E3(int, clamp) MK_E3(uint, clamp)
MK float pow(float a, float b) { return ::powf(a, b); } MK_E2(float, pow) MK float powr(float a, float b) { return ::powf(a, b); } MK_E2(float, powr)
MK float fmod(float a, float b) { return ::fmodf(a, b); } MK_E2(float, fmod) MK float atan2(float a, float b) { return ::atan2f(a, b); } MK_E2(float, atan2)
MK float step(float a, float x) { return x < a ? 0.0f : 1.0f; } MK_E2(float, step)
MK float copysign(float a, float b) { return ::copysignf(a, b); }
MK float fma(float a, float b, float c) { return ::fmaf(a, b, c); } MK_E3(float, fma)
MK float mix(float a, float b, float t) { return a + (b - a) * t; } MK_E3(float, mix)
MK float smoothstep(float a, float b, float x) { float t = saturate((x - a) / (b - a)); return t * t * (3.0f - 2.0f * t); } MK_E3(float, smoothstep)
MK float min3(float a, float b, float c) { return min(a, min(b, c)); } MK float max3(float a, float b, float c) { return max(a, max(b, c)); } MK_E3(float, min3) MK_E3(float, max3)
MK int min3(int a, int b, int c) { return min(a, min(b, c)); } MK int max3(int a, int b, int c) { return max(a, max(b, c)); } MK uint min3(uint a, uint b, uint c) { return min(a, min(b, c)); } MK uint max3(uint a, uint b, uint c) { return max(a, max(b, c)); }
MK int abs(int a) { return a < 0 ? -a : a; } MK int2 abs(int2 a) { return int2(abs(a.x), abs(a.y)); } MK int3 abs(int3 a) { return int3(abs(a.x), abs(a.y), abs(a.z)); }
MK float sincos(float x, float &c) { float s; ::sincosf(x, &s, &c); return s; }
MK uint popcount(uint x) { return __popc(x); } MK uint clz(uint x) { return __clz(x); } MK uint ctz(uint x) { return x ? __ffs(x) - 1 : 32; }
MK bool isfinite(float x) { return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u; } MK bool isnan(float x) { return (__float_as_uint(x) & 0x7fffffffu) > 0x7f800000u; } MK bool isinf(float x) { return (__float_as_uint(x) & 0x7fffffffu) == 0x7f800000u; }
#define MK_IS(NAME) MK bool2 NAME(float2 v) { return bool2(NAME(v.x), NAME(v.y)); } MK bool3 NAME(float3 v) { return bool3(NAME(v.x), NAME(v.y), NAME(v.z)); } MK bool4 NAME(float4 v) { return bool4(NAME(v.x), NAME(v.y), NAME(v.z), NAME(v.w)); }
MK_IS(isfinite) MK_IS(isnan) MK_IS(isinf)
MK bool any(bool2 v) { return v.x || v.y; } MK bool any(bool3 v) { return v.x || v.y || v.z; } MK bool any(bool4 v) { return v.x || v.y || v.z || v.w; } MK bool any(bool v) { return v; }
MK bool all(bool2 v) { return v.x && v.y; } MK bool all(bool3 v) { return v.x && v.y && v.z; } MK bool all(bool4 v) { return v.x && v.y && v.z && v.w; } MK bool all(bool v) { return v; }
#define MK_SEL(T) MK T select(T a, T b, bool c) { return c ? b : a; } MK T##2 select(T##2 a, T##2 b, bool2 c) { return T##2(c.x ? b.x : a.x, c.y ? b.y : a.y); } \
MK T##3 select(T##3 a, T##3 b, bool3 c) { return T##3(c.x ? b.x : a.x, c.y ? b.y : a.y, c.z ? b.z : a.z); } MK T##4 select(T##4 a, T##4 b, bool4 c) { return T##4(c.x ? b.x : a.x, c.y ? b.y : a.y, c.z ? b.z : a.z, c.w ? b.w : a.w); }
MK_SEL(float) MK_SEL(int) MK_SEL(uint)

// ---- Geometry.
MK float dot(float2 a, float2 b) { return a.x * b.x + a.y * b.y; } MK float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; } MK float dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
MK float3 cross(float3 a, float3 b) { return float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
#define MK_LEN(V) MK float length_squared(V a) { return dot(a, a); } MK float length(V a) { return ::sqrtf(dot(a, a)); } MK float distance(V a, V b) { return length(a - b); } MK float distance_squared(V a, V b) { return length_squared(a - b); } \
MK V normalize(V a) { return a * ::rsqrtf(dot(a, a)); } MK V reflect(V i, V n) { return i - n * (2.0f * dot(n, i)); } \
MK V refract(V i, V n, float eta) { float c = dot(n, i), k = 1.0f - eta * eta * (1.0f - c * c); return k < 0 ? V(0.0f) : i * eta - n * (eta * c + ::sqrtf(k)); }
MK_LEN(float2) MK_LEN(float3) MK_LEN(float4)

struct float3x3 {
    float3 c[3];
    float3x3() = default;
    __forceinline__ explicit float3x3(float v) { c[0] = float3(v, 0, 0); c[1] = float3(0, v, 0); c[2] = float3(0, 0, v); }
    __forceinline__ float3x3(float3 a, float3 b, float3 e) { c[0] = a; c[1] = b; c[2] = e; }
    __forceinline__ float3 &operator[](int i) { return c[i]; }
    __forceinline__ const float3 &operator[](int i) const { return c[i]; }
};
MK float3 operator*(const float3x3 &m, float3 v) { return m.c[0] * v.x + m.c[1] * v.y + m.c[2] * v.z; }
MK float3 operator*(float3 v, const float3x3 &m) { return float3(dot(v, m.c[0]), dot(v, m.c[1]), dot(v, m.c[2])); }
MK float3x3 operator*(const float3x3 &a, const float3x3 &b) { return float3x3(a * b.c[0], a * b.c[1], a * b.c[2]); }
MK float3x3 operator*(const float3x3 &a, float s) { return float3x3(a.c[0] * s, a.c[1] * s, a.c[2] * s); }
MK float3x3 operator*(float s, const float3x3 &a) { return a * s; }
MK float3x3 operator+(const float3x3 &a, const float3x3 &b) { return float3x3(a.c[0] + b.c[0], a.c[1] + b.c[1], a.c[2] + b.c[2]); }
MK float3x3 operator-(const float3x3 &a, const float3x3 &b) { return float3x3(a.c[0] - b.c[0], a.c[1] - b.c[1], a.c[2] - b.c[2]); }
MK float3x3 operator-(const float3x3 &a) { return float3x3(-a.c[0], -a.c[1], -a.c[2]); }
MK float3x3 &operator+=(float3x3 &a, const float3x3 &b) { a = a + b; return a; }
MK float3x3 &operator-=(float3x3 &a, const float3x3 &b) { a = a - b; return a; }
MK float3x3 &operator*=(float3x3 &a, float s) { a = a * s; return a; }
MK float3x3 transpose(const float3x3 &m) { return float3x3(float3(m.c[0].x, m.c[1].x, m.c[2].x), float3(m.c[0].y, m.c[1].y, m.c[2].y), float3(m.c[0].z, m.c[1].z, m.c[2].z)); }
MK float determinant(const float3x3 &m) { return dot(m.c[0], cross(m.c[1], m.c[2])); }

template <class T, class U> __forceinline__ T as_type(U v) { static_assert(sizeof(T) == sizeof(U), "as_type needs equal sizes"); union X { T t; U u; __forceinline__ X() {} } x; x.u = v; return x.t; }
template <> __forceinline__ uint as_type<uint, float>(float v) { return __float_as_uint(v); }
template <> __forceinline__ int as_type<int, float>(float v) { return __float_as_int(v); }
template <> __forceinline__ float as_type<float, uint>(uint v) { return __uint_as_float(v); }
template <> __forceinline__ float as_type<float, int>(int v) { return __int_as_float(v); }
template <> __forceinline__ uint3 as_type<uint3, float3>(float3 v) { return uint3(__float_as_uint(v.x), __float_as_uint(v.y), __float_as_uint(v.z)); }

// ---- Atomics, all relaxed.
enum memory_order { memory_order_relaxed };
template <class T> struct mk_atomic { T v; };
typedef mk_atomic<uint> atomic_uint; typedef mk_atomic<int> atomic_int; typedef mk_atomic<float> atomic_float;
#define MK_ATOM(T) \
MK T atomic_load_explicit(const mk_atomic<T> *p, memory_order) { return *(const volatile T *)&p->v; } \
MK void atomic_store_explicit(mk_atomic<T> *p, T v, memory_order) { *(volatile T *)&p->v = v; } \
MK T atomic_fetch_add_explicit(mk_atomic<T> *p, T v, memory_order) { return ::atomicAdd(&p->v, v); } \
MK T atomic_exchange_explicit(mk_atomic<T> *p, T v, memory_order) { return ::atomicExch(&p->v, v); }
MK_ATOM(uint) MK_ATOM(int) MK_ATOM(float)
#define MK_ATOMI(T) \
MK T atomic_fetch_sub_explicit(mk_atomic<T> *p, T v, memory_order) { return ::atomicSub(&p->v, v); } \
MK T atomic_fetch_max_explicit(mk_atomic<T> *p, T v, memory_order) { return ::atomicMax(&p->v, v); } \
MK T atomic_fetch_min_explicit(mk_atomic<T> *p, T v, memory_order) { return ::atomicMin(&p->v, v); } \
MK T atomic_fetch_or_explicit(mk_atomic<T> *p, T v, memory_order) { return ::atomicOr(&p->v, v); } \
MK T atomic_fetch_and_explicit(mk_atomic<T> *p, T v, memory_order) { return ::atomicAnd(&p->v, v); } \
MK T atomic_fetch_xor_explicit(mk_atomic<T> *p, T v, memory_order) { return ::atomicXor(&p->v, v); }
MK_ATOMI(uint) MK_ATOMI(int)
MK bool atomic_compare_exchange_weak_explicit(atomic_uint *p, uint *want, uint v, memory_order, memory_order) { uint had = ::atomicCAS(&p->v, *want, v); bool ok = had == *want; *want = had; return ok; }

// ---- Groups of threads. A SIMD group is a warp: 32 threads.
enum class mem_flags { mem_none = 0, mem_device = 1, mem_threadgroup = 2, mem_texture = 4 };
MK mem_flags operator|(mem_flags a, mem_flags b) { return mem_flags(int(a) | int(b)); }
#ifndef MK_OPTIX
MK void threadgroup_barrier(mem_flags) { __syncthreads(); }
MK void simdgroup_barrier(mem_flags) { __syncwarp(); }
// All groups of a launch meet: what any thread wrote before is seen by all after. Metal has nothing like it. gate[0] counts who is there, gate[1] the
// meetings so far; both start as zero. Who has waited for more than about 7 s sets gate[2], and from then on nobody waits: better wrong and told than hanging.
// A kernel whose own body names it is launched so that all its groups are on the card at once, or not at all.
#define MK_GRID_BARRIER
MK void grid_barrier(atomic_uint *gate, uint groups) {
    __syncthreads();
    if ((threadIdx.x | threadIdx.y | threadIdx.z) == 0) {
        volatile uint *here = &gate[0].v, *round = &gate[1].v; uint was = *round; long long since = ::clock64();
        __threadfence();
        if (::atomicAdd(&gate[0].v, 1u) == groups - 1) { *here = 0; __threadfence(); *round = was + 1; } else while (*round == was) { if (*(volatile uint *)&gate[2].v) break; if (::clock64() - since > (1ll << 34)) { *(volatile uint *)&gate[2].v = 1; break; } }
        __threadfence();
    }
    __syncthreads();
}
#endif
#ifdef MK_LANES
// Metal's rule: a group operation is among the threads still at work. Those past the edge of the grid never are; one that returns signs out when
// it comes back to the wrapper (mk_leave). An operation starts once every thread of the warp is either there or gone, so all agree on who takes part.
// It must stand where every thread that has not returned comes by: inside an `if` that only some enter, the others would be waited for in vain.
static __shared__ uint mk_lanes[32], mk_come[32], mk_gone[32];
MK uint mk_lane() { uint l; asm("mov.u32 %0, %%laneid;" : "=r"(l)); return l; }
MK uint mk_warp() { return (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) >> 5; }
MK void mk_set_lanes(bool in) {
    uint size = blockDim.x * blockDim.y * blockDim.z, w = mk_warp(), left = size - 32 * w, here = left >= 32 ? ~0u : (1u << left) - 1;
    uint m = __ballot_sync(here, in); if (mk_lane() == 0) { mk_lanes[w] = m; mk_come[w] = mk_gone[w] = 0; }
    __syncthreads();
}
MK void mk_leave() { ::atomicOr(&mk_gone[mk_warp()], 1u << mk_lane()); }
MK uint mk_here() {
    if (__activemask() == ~0u) return ~0u;
    uint w = mk_warp(), all = mk_lanes[w];
    if (__activemask() == all) return all;
    ::atomicOr(&mk_come[w], 1u << mk_lane());
    volatile uint *come = &mk_come[w], *gone = &mk_gone[w];
    while (((*come | *gone) & all) != all) {}
    uint m = all & ~*gone;
    __syncwarp(m); if (mk_lane() == uint(__ffs(m) - 1)) *come = 0;
    __syncwarp(m); return m;
}
MK bool simd_is_first() { uint m = mk_here(); return mk_lane() == uint(__ffs(m) - 1); }
#define MK_FOLD(T, NAME, OP, ZERO) MK T NAME(T v) { uint m = mk_here(); \
    if (m == ~0u) { for (int k = 16; k > 0; k >>= 1) { T o = __shfl_xor_sync(m, v, k); v = OP; } return v; } \
    T s = ZERO; for (uint r = m; r; r &= r - 1) { T o = __shfl_sync(m, v, __ffs(r) - 1); T w = v; v = s; s = OP; v = w; } return s; }
MK_FOLD(float, simd_sum, v + o, 0.0f) MK_FOLD(uint, simd_sum, v + o, 0u) MK_FOLD(int, simd_sum, v + o, 0)
MK_FOLD(float, simd_max, max(v, o), -INFINITY) MK_FOLD(uint, simd_max, max(v, o), 0u) MK_FOLD(int, simd_max, max(v, o), int(0x80000000))
MK_FOLD(float, simd_min, min(v, o), INFINITY) MK_FOLD(uint, simd_min, min(v, o), ~0u) MK_FOLD(int, simd_min, min(v, o), 0x7fffffff)
#define MK_SCAN(T) MK T simd_prefix_exclusive_sum(T v) { uint m = mk_here(), me = mk_lane(); \
    if (m == ~0u) { T x = v; for (int d = 1; d < 32; d <<= 1) { T u = __shfl_up_sync(m, x, d); if (me >= uint(d)) x += u; } T prev = __shfl_up_sync(m, x, 1); return me > 0 ? prev : T(0); } \
    T s = 0; for (uint r = m; r; r &= r - 1) { uint k = __ffs(r) - 1; T o = __shfl_sync(m, v, k); if (k < me) s += o; } return s; } \
MK T simd_prefix_inclusive_sum(T v) { uint m = mk_here(), me = mk_lane(); \
    if (m == ~0u) { T x = v; for (int d = 1; d < 32; d <<= 1) { T u = __shfl_up_sync(m, x, d); if (me >= uint(d)) x += u; } return x; } \
    return simd_prefix_exclusive_sum(v) + v; }
MK_SCAN(uint) MK_SCAN(int) MK_SCAN(float)
#endif

// ---- Textures. A sampler is a number: bits 0-1 how it goes on past the edge, bit 2 whether it reads smaller copies.
enum class access { sample, read, write, read_write };
enum mk_smp : int { mk_edge = 0, mk_repeat = 1, mk_zero = 2, mk_mips = 4 };
struct level { float v; __forceinline__ explicit level(float x) : v(x) {} };
// What the Rust side hands over for each texture. Keep in step with `TexArg` in lib.rs.
struct mk_tex { unsigned long long fetch, surf, smp[3]; uint w, h, d, mips, format, pad; };
enum { MK_R32F = 1, MK_RG32F = 2, MK_RGBA32F = 3, MK_R16F = 4, MK_RG16F = 5, MK_RGBA16F = 6, MK_RGBA8 = 7, MK_RGBA8S = 8 };
MK float4 mk_from(::float4 v) { return float4(v.x, v.y, v.z, v.w); }
// Writes to 16-bit textures round toward zero: with that, fieldblast comes out as on the Mac (SSIM 0.9992, no bias), to nearest it does not
// (0.9970, more smoke). That Apple's cards do so is inferred from the pictures; Metal leaves it to the hardware. `half(x)` rounds to nearest.
MK ushort mk_half(float v) { ushort b; asm("cvt.rz.f16.f32 %0, %1;" : "=h"(b) : "f"(v)); return b; }
MK float mk_unhalf(ushort b) { half h; h.bits = b; return h; }
MK float4 mk_fill(float4 v, uint format) {
    if (format == MK_R32F || format == MK_R16F) return float4(v.x, 0, 0, 1);
    if (format == MK_RG32F || format == MK_RG16F) return float4(v.x, v.y, 0, 1);
    return v;
}
MK void mk_put(const mk_tex &t, float4 v, uint x, uint y, uint z) {
    if (x >= t.w || y >= t.h || z >= t.d) return;
    switch (t.format) {
        case MK_R32F: ::surf3Dwrite(v.x, t.surf, x * 4, y, z); break;
        case MK_RG32F: ::surf3Dwrite(::make_float2(v.x, v.y), t.surf, x * 8, y, z); break;
        case MK_RGBA32F: ::surf3Dwrite(::make_float4(v.x, v.y, v.z, v.w), t.surf, x * 16, y, z); break;
        case MK_R16F: ::surf3Dwrite(mk_half(v.x), t.surf, x * 2, y, z); break;
        case MK_RG16F: ::surf3Dwrite(::make_ushort2(mk_half(v.x), mk_half(v.y)), t.surf, x * 4, y, z); break;
        case MK_RGBA16F: ::surf3Dwrite(::make_ushort4(mk_half(v.x), mk_half(v.y), mk_half(v.z), mk_half(v.w)), t.surf, x * 8, y, z); break;
        case MK_RGBA8: { float4 c = rint(saturate(v) * 255.0f); ::surf3Dwrite(::make_uchar4(uchar(c.x), uchar(c.y), uchar(c.z), uchar(c.w)), t.surf, x * 4, y, z); break; }
    }
}
MK float4 mk_get(const mk_tex &t, uint x, uint y, uint z) {
    if (x >= t.w || y >= t.h || z >= t.d) return float4(0.0f);
    switch (t.format) {
        case MK_R32F: return float4(::surf3Dread<float>(t.surf, x * 4, y, z), 0, 0, 1);
        case MK_RG32F: { ::float2 v = ::surf3Dread<::float2>(t.surf, x * 8, y, z); return float4(v.x, v.y, 0, 1); }
        case MK_RGBA32F: return mk_from(::surf3Dread<::float4>(t.surf, x * 16, y, z));
        case MK_R16F: return float4(mk_unhalf(::surf3Dread<ushort>(t.surf, x * 2, y, z)), 0, 0, 1);
        case MK_RG16F: { ::ushort2 v = ::surf3Dread<::ushort2>(t.surf, x * 4, y, z); return float4(mk_unhalf(v.x), mk_unhalf(v.y), 0, 1); }
        case MK_RGBA16F: { ::ushort4 v = ::surf3Dread<::ushort4>(t.surf, x * 8, y, z); return float4(mk_unhalf(v.x), mk_unhalf(v.y), mk_unhalf(v.z), mk_unhalf(v.w)); }
        case MK_RGBA8: { ::uchar4 v = ::surf3Dread<::uchar4>(t.surf, x * 4, y, z); return float4(v.x, v.y, v.z, v.w) / 255.0f; }
    }
    return float4(0.0f);
}
template <class T, access A = access::sample> struct texture3d {
    mk_tex t;
    __forceinline__ uint get_width(uint l = 0) const { return max(t.w >> l, 1u); }
    __forceinline__ uint get_height(uint l = 0) const { return max(t.h >> l, 1u); }
    __forceinline__ uint get_depth(uint l = 0) const { return max(t.d >> l, 1u); }
    __forceinline__ uint get_num_mip_levels() const { return t.mips; }
    __forceinline__ float4 sample(mk_smp s, float3 p, level l = level(0)) const {
        return mk_fill(mk_from(::tex3DLod<::float4>(t.smp[s & 3], p.x, p.y, p.z, s & mk_mips ? l.v : 0.0f)), t.format);
    }
    __forceinline__ float4 read(uint3 p) const {
        if (A == access::read_write) return mk_get(t, p.x, p.y, p.z);
        return mk_fill(mk_from(::tex3D<::float4>(t.fetch, float(p.x) + 0.5f, float(p.y) + 0.5f, float(p.z) + 0.5f)), t.format);
    }
    __forceinline__ void write(float4 v, uint3 p) const { mk_put(t, v, p.x, p.y, p.z); }
};
template <class T, access A = access::sample> struct texture2d {
    mk_tex t;
    __forceinline__ uint get_width(uint l = 0) const { return max(t.w >> l, 1u); }
    __forceinline__ uint get_height(uint l = 0) const { return max(t.h >> l, 1u); }
    __forceinline__ float4 sample(mk_smp s, float2 p, level l = level(0)) const { return mk_fill(mk_from(::tex2DLod<::float4>(t.smp[s & 3], p.x, p.y, s & mk_mips ? l.v : 0.0f)), t.format); }
    __forceinline__ float4 read(uint2 p) const { return mk_fill(mk_from(::tex2D<::float4>(t.fetch, float(p.x) + 0.5f, float(p.y) + 0.5f)), t.format); }
};
template <class T, size_t N> struct array {
    T v[N];
    __forceinline__ const T &operator[](size_t i) const { return v[i]; }
    __forceinline__ T &operator[](size_t i) { return v[i]; }
    __forceinline__ size_t size() const { return N; }
};

// ---- What the kernels' own wrappers use to hand things over.
struct mk_id {
    uint x, y, z;
    __forceinline__ operator uint() const { return x; } __forceinline__ operator uint2() const { return uint2(x, y); } __forceinline__ operator uint3() const { return uint3(x, y, z); }
};
struct mk_ptr { void *p; template <class T> __forceinline__ operator T *() const { return (T *)p; } };
struct mk_ref { void *p; template <class T> __forceinline__ operator T &() const { return *(T *)p; } };
struct mk_tref { const mk_tex *t; template <class T, access A> __forceinline__ operator texture3d<T, A>() const { return *(const texture3d<T, A> *)t; } template <class T, access A> __forceinline__ operator texture2d<T, A>() const { return *(const texture2d<T, A> *)t; } };
struct instance_acceleration_structure { unsigned long long handle; };
}
