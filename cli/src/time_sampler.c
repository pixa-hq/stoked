// time_sampler.c: where each thread of a program is, every few ms of its own time on the processor. No rights needed: the program signals itself.
//   cc -O2 -shared -fPIC -o sampler.so time_sampler.c -ldl -lrt; SAMPLES=out.bin LD_PRELOAD=./sampler.so program
// Follows frame pointers, best in a program built with -C force-frame-pointers=yes. Threads that wait take no samples; their wait is seen in nsys' list of driver calls.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <link.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>
#define DEEP 48
#define MOST (1u << 20)
typedef struct { uint64_t at; uint32_t thread, n; uint64_t pc[DEEP]; } Sample;
static Sample *all; static atomic_uint used; static int on; static pid_t mine;
static uint64_t born; static uint64_t now(void) { struct timespec t; clock_gettime(CLOCK_REALTIME, &t); return t.tv_sec * 1000000000ull + t.tv_nsec; }
static __thread uintptr_t low, high; static __thread timer_t timer; static __thread int armed;
static uintptr_t text0, text1;   // our program's own code
static int find(struct dl_phdr_info *i, size_t n, void *x) { for (int k = 0; k < i->dlpi_phnum; k++) if (i->dlpi_phdr[k].p_type == PT_LOAD && i->dlpi_phdr[k].p_flags & PF_X) { text0 = i->dlpi_addr + i->dlpi_phdr[k].p_vaddr; text1 = text0 + i->dlpi_phdr[k].p_memsz; } return 1; }
static void hit(int sig, siginfo_t *i, void *u) {
    if (!high) return; unsigned k = atomic_fetch_add(&used, 1); if (k >= MOST) return; Sample *s = &all[k]; ucontext_t *c = u; struct timespec t; clock_gettime(CLOCK_REALTIME, &t);
    uint32_t n = 0; s->pc[n++] = c->uc_mcontext.gregs[REG_RIP]; uintptr_t f = c->uc_mcontext.gregs[REG_RBP], last = c->uc_mcontext.gregs[REG_RSP];
    // Libraries use this register for anything, -8 too: no sum here that can run over.
    while (n < DEEP && f >= last && f >= low && f <= high - 16 && !(f & 7)) { uintptr_t *p = (uintptr_t *)f; if (p[1] < 4096) break; s->pc[n++] = p[1]; last = f + 1; f = p[0]; }
    // Libraries keep no frame pointers. Where the way up was lost, words on the stack that point into our code stand for it; an old one may be among them.
    int ours = 0; for (uint32_t k = 0; k < n; k++) ours |= s->pc[k] >= text0 && s->pc[k] < text1;
    if (!ours) { uintptr_t *p = (uintptr_t *)(c->uc_mcontext.gregs[REG_RSP] & ~7ul), *q = p + 4096; if ((uintptr_t)p >= low) { if ((uintptr_t)q > high) q = (uintptr_t *)high; for (int m = 0; p < q && n < DEEP && m < 16; p++) if (*p >= text0 && *p < text1) { s->pc[n++] = *p; m++; } } }
    s->thread = syscall(SYS_gettid); s->n = n; atomic_thread_fence(memory_order_release); s->at = t.tv_sec * 1000000000ull + t.tv_nsec;
}
static void arm(void) {
    if (!on || armed) return; pthread_attr_t a; void *p; size_t n; if (pthread_getattr_np(pthread_self(), &a)) return; pthread_attr_getstack(&a, &p, &n); pthread_attr_destroy(&a); low = (uintptr_t)p; high = low + n;
    struct sigevent e = {0}; e.sigev_notify = SIGEV_THREAD_ID; e.sigev_signo = SIGPROF; e._sigev_un._tid = syscall(SYS_gettid);
    if (timer_create(CLOCK_THREAD_CPUTIME_ID, &e, &timer)) return; struct itimerspec t = {{0, 2000000}, {0, 2000000}}; timer_settime(timer, 0, &t, NULL); armed = 1;
}
typedef struct { void *(*f)(void *); void *x; } Go;
static void *go(void *p) { Go g = *(Go *)p; free(p); arm(); void *r = g.f(g.x); if (armed) { timer_delete(timer); armed = 0; } high = 0; return r; }
int pthread_create(pthread_t *t, const pthread_attr_t *a, void *(*f)(void *), void *x) {
    static int (*real)(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *); if (!real) real = dlsym(RTLD_NEXT, "pthread_create"); if (!on) return real(t, a, f, x);
    Go *g = malloc(sizeof *g); g->f = f; g->x = x; int r = real(t, a, go, g); if (r) free(g); return r;
}
__attribute__((constructor)) static void begin(void) {
    const char *f = getenv("SAMPLES"), *who = getenv("SAMPLES_OF"); char me[4096] = {0}; if (!f || readlink("/proc/self/exe", me, 4095) < 0 || (who && !strstr(me, who))) return;
    all = mmap(NULL, sizeof(Sample) * (size_t)MOST, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); if (all == MAP_FAILED) return;
    struct sigaction s = {0}; s.sa_sigaction = hit; s.sa_flags = SA_SIGINFO | SA_RESTART; sigaction(SIGPROF, &s, NULL); dl_iterate_phdr(find, NULL); on = 1; mine = getpid(); born = now(); arm();
}
__attribute__((destructor)) static void finish(void) {
    if (!on) return; struct itimerspec none = {0}; if (armed) timer_settime(timer, 0, &none, NULL); on = 0; unsigned n = atomic_load(&used); if (n > MOST) n = MOST; char name[512]; FILE *o = fopen(getenv("SAMPLES"), "wb"); if (!o) return;
    fprintf(o, "%u %d %llu %llu\n", n, getpid(), (unsigned long long)born, (unsigned long long)now()); fwrite(all, sizeof(Sample), n, o); fclose(o); snprintf(name, 512, "%s.maps", getenv("SAMPLES")); FILE *m = fopen("/proc/self/maps", "r"), *w = fopen(name, "w"); size_t k; while (m && w && (k = fread(name, 1, 512, m))) fwrite(name, 1, k, w); if (m) fclose(m); if (w) fclose(w);
}
// A command that ends while OptiX still builds leaves this way, and nsys then loses the end of its list. The file NAME.left says so.
// A child that could not start its program leaves so too: not ours to write.
void _exit(int code) {
    if (on && getpid() == mine) { char name[4096]; finish(); snprintf(name, 4096, "%s.left", getenv("SAMPLES")); FILE *f = fopen(name, "w"); if (f) fclose(f); }
    for (;;) syscall(SYS_exit_group, code);
}
