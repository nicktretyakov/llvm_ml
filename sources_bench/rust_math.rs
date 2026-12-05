#[no_mangle]
pub extern "C" fn bench_target(n: u64) -> u64 {
    let mut acc = 1u64;
    let factor = 42u64;
    for i in 1..=n {
        let tmp = (factor * 3) + 7;
        acc = acc.wrapping_add(tmp ^ i);
    }
    acc
}
