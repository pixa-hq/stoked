// Only for instruments (probe.rs, `wide`): the same program reckoned in double. Memory keeps its layout: what lies in buffers and structs is mk_f,
// a float that turns into a double when read and is rounded when written. Stands behind metal.h, whose own float has become double.
namespace metal {
typedef vec2<double> mk_d2; typedef vec3<double> mk_d3; typedef vec4<double> mk_d4;
template <int N, int A, int B> struct mk_s2 { mk_f d[N]; __forceinline__ operator mk_d2() const { return mk_d2(d[A], d[B]); }
    __forceinline__ mk_s2 &operator=(mk_d2 v) { d[A] = v.x; d[B] = v.y; return *this; } __forceinline__ mk_s2 &operator=(const mk_s2 &v) { return *this = mk_d2(v); }
    __forceinline__ mk_s2 &operator+=(mk_d2 v) { return *this = mk_d2(*this) + v; } __forceinline__ mk_s2 &operator-=(mk_d2 v) { return *this = mk_d2(*this) - v; } __forceinline__ mk_s2 &operator*=(mk_d2 v) { return *this = mk_d2(*this) * v; } __forceinline__ mk_s2 &operator/=(mk_d2 v) { return *this = mk_d2(*this) / v; } };
template <int N, int A, int B, int C> struct mk_s3 { mk_f d[N]; __forceinline__ operator mk_d3() const { return mk_d3(d[A], d[B], d[C]); }
    __forceinline__ mk_s3 &operator=(mk_d3 v) { d[A] = v.x; d[B] = v.y; d[C] = v.z; return *this; } __forceinline__ mk_s3 &operator=(const mk_s3 &v) { return *this = mk_d3(v); }
    __forceinline__ mk_s3 &operator+=(mk_d3 v) { return *this = mk_d3(*this) + v; } __forceinline__ mk_s3 &operator-=(mk_d3 v) { return *this = mk_d3(*this) - v; } __forceinline__ mk_s3 &operator*=(mk_d3 v) { return *this = mk_d3(*this) * v; } __forceinline__ mk_s3 &operator/=(mk_d3 v) { return *this = mk_d3(*this) / v; } };
template <int N, int A, int B, int C, int D> struct mk_s4 { mk_f d[N]; __forceinline__ operator mk_d4() const { return mk_d4(d[A], d[B], d[C], d[D]); } };
template <int N, int A, int B> struct MkPick<mk_f, N, A, B> { typedef mk_s2<N, A, B> type; };
template <int N, int A, int B, int C> struct MkPick<mk_f, N, A, B, C> { typedef mk_s3<N, A, B, C> type; };
template <int N, int A, int B, int C, int D> struct MkPick<mk_f, N, A, B, C, D> { typedef mk_s4<N, A, B, C, D> type; };
#define MK_SETS(NAME, D) \
    __forceinline__ NAME &operator+=(D v) { return *this = NAME(D(*this) + v); } __forceinline__ NAME &operator-=(D v) { return *this = NAME(D(*this) - v); } \
    __forceinline__ NAME &operator*=(D v) { return *this = NAME(D(*this) * v); } __forceinline__ NAME &operator/=(D v) { return *this = NAME(D(*this) / v); }
struct mk_f2 : vec2<mk_f> { mk_f2() = default; template <int N, int A, int B> __forceinline__ mk_f2(const mk_s2<N, A, B> &s) : mk_f2(mk_d2(s)) {} template <int N, int A, int B> __forceinline__ mk_f2(const Swz2<double, N, A, B> &s) : mk_f2(mk_d2(s)) {} __forceinline__ mk_f2(mk_d2 v) { x = v.x; y = v.y; } __forceinline__ mk_f2(double a) { x = a; y = a; } __forceinline__ mk_f2(double a, double b) { x = a; y = b; }
    __forceinline__ operator mk_d2() const { return mk_d2(x, y); } MK_SETS(mk_f2, mk_d2) };
struct mk_f3 : vec3<mk_f> { mk_f3() = default; template <int N, int A, int B, int C> __forceinline__ mk_f3(const mk_s3<N, A, B, C> &s) : mk_f3(mk_d3(s)) {} template <int N, int A, int B, int C> __forceinline__ mk_f3(const Swz3<double, N, A, B, C> &s) : mk_f3(mk_d3(s)) {} __forceinline__ mk_f3(mk_d3 v) { x = v.x; y = v.y; z = v.z; } __forceinline__ mk_f3(double a) { x = a; y = a; z = a; } __forceinline__ mk_f3(double a, double b, double c) { x = a; y = b; z = c; }
    __forceinline__ operator mk_d3() const { return mk_d3(x, y, z); } MK_SETS(mk_f3, mk_d3) };
struct mk_f4 : vec4<mk_f> { mk_f4() = default; template <int N, int A, int B, int C, int D> __forceinline__ mk_f4(const mk_s4<N, A, B, C, D> &s) : mk_f4(mk_d4(s)) {} template <int N, int A, int B, int C, int D> __forceinline__ mk_f4(const Swz4<double, N, A, B, C, D> &s) : mk_f4(mk_d4(s)) {} __forceinline__ mk_f4(mk_d4 v) { x = v.x; y = v.y; z = v.z; w = v.w; } __forceinline__ mk_f4(double a) { x = a; y = a; z = a; w = a; } __forceinline__ mk_f4(double a, double b, double c, double e) { x = a; y = b; z = c; w = e; }
    __forceinline__ mk_f4(mk_d3 v, double e) { x = v.x; y = v.y; z = v.z; w = e; }
    __forceinline__ operator mk_d4() const { return mk_d4(x, y, z, w); } MK_SETS(mk_f4, mk_d4) };
struct packed_float2 { mk_f x, y; packed_float2() = default; __forceinline__ packed_float2(mk_d2 v) : x(v.x), y(v.y) {} __forceinline__ packed_float2(double a, double b) : x(a), y(b) {}
    __forceinline__ operator mk_d2() const { return mk_d2(x, y); } __forceinline__ mk_f &operator[](int i) { return (&x)[i]; } __forceinline__ double operator[](int i) const { return (&x)[i]; } MK_SETS(packed_float2, mk_d2) };
struct packed_float3 { mk_f x, y, z; packed_float3() = default; __forceinline__ packed_float3(double v) : x(v), y(v), z(v) {} __forceinline__ packed_float3(mk_d3 v) : x(v.x), y(v.y), z(v.z) {} __forceinline__ packed_float3(double a, double b, double c) : x(a), y(b), z(c) {}
    template <int N, int A, int B, int C> __forceinline__ packed_float3(const mk_s3<N, A, B, C> &s) : packed_float3(mk_d3(s)) {} template <int N, int A, int B, int C> __forceinline__ packed_float3(const Swz3<double, N, A, B, C> &s) : packed_float3(mk_d3(s)) {}
    __forceinline__ operator mk_d3() const { return mk_d3(x, y, z); } __forceinline__ mk_f &operator[](int i) { return (&x)[i]; } __forceinline__ double operator[](int i) const { return (&x)[i]; } MK_SETS(packed_float3, mk_d3) };
struct packed_float4 { mk_f x, y, z, w; packed_float4() = default; __forceinline__ packed_float4(mk_d4 v) : x(v.x), y(v.y), z(v.z), w(v.w) {} __forceinline__ packed_float4(double a, double b, double c, double d) : x(a), y(b), z(c), w(d) {}
    __forceinline__ operator mk_d4() const { return mk_d4(x, y, z, w); } __forceinline__ mk_f &operator[](int i) { return (&x)[i]; } __forceinline__ double operator[](int i) const { return (&x)[i]; } MK_SETS(packed_float4, mk_d4) };
struct mk_f3x3 { mk_f3 c[3]; mk_f3x3() = default; __forceinline__ mk_f3x3(const double3x3 &m) { c[0] = m.c[0]; c[1] = m.c[1]; c[2] = m.c[2]; } __forceinline__ operator double3x3() const { return double3x3(c[0], c[1], c[2]); }
    __forceinline__ mk_f3 &operator[](int i) { return c[i]; } __forceinline__ const mk_f3 &operator[](int i) const { return c[i]; }
    __forceinline__ mk_f3x3 &operator+=(const double3x3 &m) { return *this = mk_f3x3(double3x3(*this) + m); } };
// The rewriter puts a plus before both ends of `a ? b : c`: a float from memory then counts as a double, and all else stays what it is.
template <class T> __forceinline__ const T &operator+(const T &v) { return v; }
__forceinline__ double operator+(const mk_f &v) { return v.v; }
__forceinline__ mk_d2 operator+(const mk_f2 &v) { return v; } __forceinline__ mk_d3 operator+(const mk_f3 &v) { return v; } __forceinline__ mk_d4 operator+(const mk_f4 &v) { return v; }
__forceinline__ mk_d2 operator+(const packed_float2 &v) { return v; } __forceinline__ mk_d3 operator+(const packed_float3 &v) { return v; } __forceinline__ mk_d4 operator+(const packed_float4 &v) { return v; }
template <int N, int A, int B> __forceinline__ mk_d2 operator+(const mk_s2<N, A, B> &v) { return v; } template <int N, int A, int B, int C> __forceinline__ mk_d3 operator+(const mk_s3<N, A, B, C> &v) { return v; }
template <int N, int A, int B, int C> __forceinline__ mk_d3 operator+(const Swz3<double, N, A, B, C> &v) { return v; } template <int N, int A, int B> __forceinline__ mk_d2 operator+(const Swz2<double, N, A, B> &v) { return v; }
}
