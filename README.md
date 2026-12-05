# llvm-ml-opt

CLI-утилита на чистом Rust для предсказания и применения оптимальных конвейеров проходов LLVM IR (`sroa`, `instcombine`, `licm`, `gvn`, `loop-unroll`) с использованием ансамбля **Random Forest** (`linfa-trees`) и **New Pass Manager** (`inkwell`).

## Требования
* Установленный LLVM (по умолчанию в `Cargo.toml` выбрана фича `llvm17-0`; при необходимости измените на `llvm16-0` или `llvm18-0`).
* `clang` и `rustc` в `PATH` (для автоматической компиляции исходников из `sources_bench/`).

## Быстрый старт

### 1. Обучение модели
```bash
cargo run --release -- train --sources ./sources_bench --model ./rf_ir_model.bin
```

### 2. Сравнительный бенчмарк (-O0, ML-Pipeline, -O1, -O2, -O3)
```bash
cargo run --release -- benchmark ./benchmarks_ir/heavy_loop.bc --func bench_target --arg 1000 --iters 5000
```

### 3. Оптимизация произвольного биткода или текстового IR
```bash
cargo run --release -- optimize ./benchmarks_ir/heavy_loop.bc -o ./optimized.ll
```

### 4. Демонстрационный режим
```bash
cargo run --release -- demo
```
