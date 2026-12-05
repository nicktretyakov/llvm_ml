#include <stdint.h>

__attribute__((used))
uint64_t bench_target(uint64_t n) {
    uint64_t acc = 1;
    for (uint64_t i = 1; i <= n; i++) {
        if ((i & 3) == 0) {
            acc += (i * 5) - (i * 2);
        } else if ((i & 1) == 0) {
            acc ^= (i + 7);
        } else {
            acc = (acc * 3) + 1;
        }
    }
    return acc;
}
