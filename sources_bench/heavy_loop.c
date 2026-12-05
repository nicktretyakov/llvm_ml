#include <stdint.h>

__attribute__((used))
uint64_t bench_target(uint64_t n) {
    struct Pair { uint64_t a; uint64_t b; } p = {1, 2};
    uint64_t sum = 0;
    for (uint64_t i = 0; i < n; i++) {
        uint64_t inv1 = (p.a * 17) + (p.b * 31);
        uint64_t inv2 = (p.a * 17) + (p.b * 31);
        sum += (inv1 + inv2) ^ i;
    }
    return sum;
}
