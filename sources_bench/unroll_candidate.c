#include <stdint.h>

__attribute__((used))
uint64_t bench_target(uint64_t n) {
    uint64_t x = n;
    for (int k = 0; k < 16; k++) {
        x = (x * 1103515245ULL + 12345ULL) ^ (uint64_t)k;
    }
    return x;
}
