// ipc_bench.cpp  --  measure the gap between kernel IPC and shared-memory IPC
//
// Build:  g++ -O2 -std=c++17 ipc_bench.cpp -o ipc_bench
// Run:    ./ipc_bench <mode> [iterations] [cpuA] [cpuB]
//   modes: pipe | socket | shm | ring
//   pipe/socket/shm : ping-pong, reports round-trip time (ns)
//   ring            : one-way SPSC ring buffer, reports messages/second
//
// Examples:
//   ./ipc_bench pipe   1000000
//   ./ipc_bench shm    1000000 2 3          # pin the two processes to cores 2 and 3
//   perf stat -e context-switches,cpu-migrations,cache-misses ./ipc_bench pipe 1000000
//   strace -c -f ./ipc_bench pipe 100000
//
// If the machine has only ONE core, set SPIN_YIELD=1 or the spinners starve each other:
//   SPIN_YIELD=1 ./ipc_bench shm 100000

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

using u64 = uint64_t;

static bool g_yield = false;

void __builtin_ia32_pause();

static inline void relax() {
    if (g_yield) { sched_yield(); return; }
#if defined(__x86_64__)
    __builtin_ia32_pause();          // tells the CPU "I'm in a spin loop" (saves power, helps SMT sibling)
#elif defined(__aarch64__)
    asm volatile("yield");
#endif
}

static double now_ns() {
    using namespace std::chrono;
    return duration<double, std::nano>(steady_clock::now().time_since_epoch()).count();
}

static void pin(int cpu) {
    if (cpu < 0) return;
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s);
    if (sched_setaffinity(0, sizeof s, &s) != 0) perror("sched_setaffinity");
}

// ---------- 1. kernel-mediated ping-pong (pipe / unix socket) ----------
// Parent sends a counter, child echoes it back. One iteration = one round trip
// = 2 write() + 2 read() syscalls + 2 wakeups of a sleeping process.

static void bench_fd(bool use_socket, long N, int cpuA, int cpuB) {
    int p2c[2], c2p[2];
    if (use_socket) {
        // socketpair is bidirectional; use one end per process
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, p2c) != 0) { perror("socketpair"); exit(1); }
        c2p[0] = p2c[0]; c2p[1] = p2c[0];   // parent talks on p2c[0]
        // child talks on p2c[1] (set below)
    } else {
        if (pipe(p2c) != 0 || pipe(c2p) != 0) { perror("pipe"); exit(1); }
    }

    pid_t pid = fork();
    if (pid == 0) {                       // child: echo server
        pin(cpuB);
        int rfd = use_socket ? p2c[1] : p2c[0];
        int wfd = use_socket ? p2c[1] : c2p[1];
        u64 v;
        for (long i = 0; i < N; i++) {
            if (read(rfd, &v, 8) != 8) _exit(1);
            if (write(wfd, &v, 8) != 8) _exit(1);
        }
        _exit(0);
    }
    pin(cpuA);
    int wfd = use_socket ? p2c[0] : p2c[1];
    int rfd = use_socket ? p2c[0] : c2p[0];
    u64 v;
    double t0 = now_ns();
    for (long i = 0; i < N; i++) {
        v = i;
        if (write(wfd, &v, 8) != 8) { perror("write"); break; }
        if (read(rfd, &v, 8) != 8)  { perror("read");  break; }
    }
    double t1 = now_ns();
    waitpid(pid, nullptr, 0);
    printf("%-7s round-trip: %9.0f ns   (%ld iterations)\n",
           use_socket ? "socket" : "pipe", (t1 - t0) / N, N);
}

// ---------- 2. shared-memory ping-pong (no syscalls in the loop) ----------
// Each flag lives on its own 64-byte cache line. If both flags shared a line,
// the two cores would fight over it even though they write different variables
// ("false sharing") and the numbers would get several times worse.

struct alignas(64) Flag { std::atomic<u64> v{0}; };
struct Shared { Flag ping; Flag pong; };

static void bench_shm(long N, int cpuA, int cpuB) {
    auto* sh = (Shared*)mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE,
                             MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (sh == MAP_FAILED) { perror("mmap"); exit(1); }
    new (sh) Shared();

    pid_t pid = fork();
    if (pid == 0) {                       // child: spin on ping, answer on pong
        pin(cpuB);
        for (u64 i = 1; i <= (u64)N; i++) {
            while (sh->ping.v.load(std::memory_order_acquire) != i) relax();
            sh->pong.v.store(i, std::memory_order_release);
        }
        _exit(0);
    }
    pin(cpuA);
    double t0 = now_ns();
    for (u64 i = 1; i <= (u64)N; i++) {
        sh->ping.v.store(i, std::memory_order_release);
        while (sh->pong.v.load(std::memory_order_acquire) != i) relax();
    }
    double t1 = now_ns();
    waitpid(pid, nullptr, 0);
    printf("%-7s round-trip: %9.0f ns   (%ld iterations)\n", "shm", (t1 - t0) / N, N);
}

// ---------- 3. SPSC lock-free ring buffer (one-way throughput) ----------
// Single producer, single consumer. head is written only by the producer,
// tail only by the consumer, so no locks or CAS are needed -- just
// acquire/release ordering so the slot contents are visible before the index.

constexpr u64 CAP = 1 << 12;              // power of two so we can mask instead of modulo
struct Ring {
    alignas(64) std::atomic<u64> head{0}; // next slot to write (producer owns)
    alignas(64) std::atomic<u64> tail{0}; // next slot to read  (consumer owns)
    alignas(64) u64 buf[CAP];
};

static void bench_ring(long N, int cpuA, int cpuB) {
    auto* r = (Ring*)mmap(nullptr, sizeof(Ring), PROT_READ | PROT_WRITE,
                          MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (r == MAP_FAILED) { perror("mmap"); exit(1); }
    new (r) Ring();

    pid_t pid = fork();
    if (pid == 0) {                       // child = consumer
        pin(cpuB);
        u64 t = 0, sum = 0;
        for (long i = 0; i < N; i++) {
            while (r->head.load(std::memory_order_acquire) == t) relax();   // empty
            sum += r->buf[t & (CAP - 1)];
            r->tail.store(++t, std::memory_order_release);
        }
        _exit(sum == (u64)N * (N - 1) / 2 ? 0 : 2);   // checksum: catches ordering bugs
    }
    pin(cpuA);                            // parent = producer
    double t0 = now_ns();
    u64 h = 0;
    for (long i = 0; i < N; i++) {
        while (h - r->tail.load(std::memory_order_acquire) == CAP) relax(); // full
        r->buf[h & (CAP - 1)] = i;
        r->head.store(++h, std::memory_order_release);
    }
    int status; waitpid(pid, &status, 0);
    double t1 = now_ns();
    printf("ring    %9.2f M msgs/s  (%.0f ns/msg, %ld msgs, checksum %s)\n",
           N / ((t1 - t0) / 1e3), (t1 - t0) / N, N,
           WEXITSTATUS(status) == 0 ? "OK" : "FAILED");
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s pipe|socket|shm|ring [N] [cpuA] [cpuB]\n", argv[0]); return 1; }
    long N   = argc > 2 ? atol(argv[2]) : 1000000;
    int cpuA = argc > 3 ? atoi(argv[3]) : -1;
    int cpuB = argc > 4 ? atoi(argv[4]) : -1;
    g_yield  = getenv("SPIN_YIELD") != nullptr;

    if      (!strcmp(argv[1], "pipe"))   bench_fd(false, N, cpuA, cpuB);
    else if (!strcmp(argv[1], "socket")) bench_fd(true,  N, cpuA, cpuB);
    else if (!strcmp(argv[1], "shm"))    bench_shm(N, cpuA, cpuB);
    else if (!strcmp(argv[1], "ring"))   bench_ring(N, cpuA, cpuB);
    else { fprintf(stderr, "unknown mode\n"); return 1; }
    return 0;
}
