#[no_mangle]
pub extern "C" fn bench_target(n: u64) -> u64 {
    let mut total_steps = 0u64;
    for start in 1..=n {
        let mut cur = start;
        while cur > 1 {
            if cur % 2 == 0 {
                cur /= 2;
            } else {
                cur = cur.wrapping_mul(3).wrapping_add(1);
            }
            total_steps += 1;
        }
    }
    total_steps
}
