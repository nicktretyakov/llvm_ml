use clap::{Parser, Subcommand};
use inkwell::context::Context;
use inkwell::execution_engine::JitFunction;
use inkwell::memory_buffer::MemoryBuffer;
use inkwell::module::Module;
use inkwell::passes::PassBuilderOptions;
use inkwell::targets::{CodeModel, InitializationConfig, RelocMode, Target, TargetMachine};
use inkwell::values::{CallSiteValue, FunctionValue, InstructionOpcode};
use inkwell::{IntPredicate, OptimizationLevel};

use linfa::prelude::*;
use linfa_trees::DecisionTree;
use ndarray::{Array1, Array2};
use rand::seq::SliceRandom;
use rand::Rng;
use serde::{Deserialize, Serialize};

use std::collections::{HashMap, HashSet};
use std::convert::TryFrom;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

type BenchFunc = unsafe extern "C" fn(u64) -> u64;

const NUM_FEATURES: usize = 9;
const NUM_PASSES: usize = 5;
const DEFAULT_TREES: usize = 30;

const PASS_NAMES: [&str; NUM_PASSES] = [
    "sroa",        // Замена стековых переменных и структур на SSA-регистры
    "instcombine", // Упрощение и свёртка инструкций
    "licm",        // Вынос инвариантов из циклов
    "gvn",         // Устранение общих подвыражений
    "loop-unroll", // Развёртка циклов
];

// ============================================================================
// 1. ИНТЕРФЕЙС КОМАНДНОЙ СТРОКИ (CLAP)
// ============================================================================

#[derive(Parser)]
#[command(
    name = "llvm-ml-opt",
    version = "0.2.0",
    about = "ML-оптимизатор LLVM IR на базе Random Forest и New Pass Manager"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Обучить модель Random Forest на исходниках (.c/.rs) и биткоде (.bc/.ll)
    Train {
        /// Папка с исходниками .c и .rs для автокомпиляции
        #[arg(long, default_value = "sources_bench")]
        sources: PathBuf,

        /// Папка с готовыми или скомпилированными .bc / .ll файлами
        #[arg(long, default_value = "benchmarks_ir")]
        ir_dir: PathBuf,

        /// Путь для сохранения обученной модели
        #[arg(short, long, default_value = "rf_ir_model.bin")]
        model: PathBuf,

        /// Количество деревьев в ансамбле Random Forest
        #[arg(long, default_value_t = DEFAULT_TREES)]
        trees: usize,
    },

    /// Оптимизировать входной .bc или .ll файл с помощью обученной модели
    Optimize {
        /// Входной файл LLVM IR (.bc или .ll)
        input: PathBuf,

        /// Выходной оптимизированный файл (.bc или .ll)
        #[arg(short, long)]
        output: PathBuf,

        /// Путь к файлу обученной ML-модели
        #[arg(short, long, default_value = "rf_ir_model.bin")]
        model: PathBuf,

        /// Порог уверенности голосования деревьев (от 0.0 до 1.0)
        #[arg(long, default_value_t = 0.5)]
        threshold: f32,
    },

    /// Сравнить скорость и размер биткода ML-конвейера против -O1, -O2 и -O3
    Benchmark {
        /// Входной файл LLVM IR (.bc или .ll)
        input: PathBuf,

        /// Путь к файлу обученной ML-модели
        #[arg(short, long, default_value = "rf_ir_model.bin")]
        model: PathBuf,

        /// Имя целевой функции с сигнатурой fn(u64) -> u64
        #[arg(long, default_value = "bench_target")]
        func: String,

        /// Входной аргумент, передаваемый в функцию при замерах
        #[arg(long, default_value_t = 500)]
        arg: u64,

        /// Количество итераций выполнения для усреднения времени
        #[arg(long, default_value_t = 2000)]
        iters: usize,

        /// Порог уверенности голосования деревьев (от 0.0 до 1.0)
        #[arg(long, default_value_t = 0.5)]
        threshold: f32,
    },

    /// Запустить демонстрацию полного цикла (обучение + JIT-выполнение факториала)
    Demo {
        /// Путь к файлу модели
        #[arg(short, long, default_value = "rf_ir_model.bin")]
        model: PathBuf,
    },
}

// ============================================================================
// 2. RANDOM FOREST НА ЧИСТОМ RUST
// ============================================================================

#[derive(Serialize, Deserialize)]
struct RandomForestBinary {
    trees: Vec<(DecisionTree<f32, usize>, Vec<usize>)>,
}

impl RandomForestBinary {
    fn fit(
        x: &Array2<f32>,
        y: &Array1<usize>,
        n_trees: usize,
        max_depth: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let mut rng = rand::thread_rng();
        let n_samples = x.nrows();
        let n_features = x.ncols();
        let sub_features_count = (n_features as f32).sqrt().ceil() as usize;

        let mut trees = Vec::with_capacity(n_trees);
        let all_feature_indices: Vec<usize> = (0..n_features).collect();

        for _ in 0..n_trees {
            let sample_indices: Vec<usize> = (0..n_samples)
                .map(|_| rng.gen_range(0..n_samples))
                .collect();

            let mut feat_indices: Vec<usize> = all_feature_indices
                .choose_multiple(&mut rng, sub_features_count)
                .cloned()
                .collect();
            feat_indices.sort_unstable();

            let mut sub_x_data = Vec::with_capacity(n_samples * sub_features_count);
            let mut sub_y_data = Vec::with_capacity(n_samples);

            for &row_idx in &sample_indices {
                for &col_idx in &feat_indices {
                    sub_x_data.push(x[[row_idx, col_idx]]);
                }
                sub_y_data.push(y[row_idx]);
            }

            let sub_x = Array2::from_shape_vec((n_samples, sub_features_count), sub_x_data)?;
            let sub_y = Array1::from_vec(sub_y_data);
            let dataset = Dataset::new(sub_x, sub_y);

            let tree = DecisionTree::params()
                .max_depth(Some(max_depth))
                .fit(&dataset)?;

            trees.push((tree, feat_indices));
        }

        Ok(Self { trees })
    }

    fn predict_proba(&self, features: &[f32; NUM_FEATURES]) -> f32 {
        let mut positive_votes = 0usize;
        for (tree, feat_indices) in &self.trees {
            let sub_x_vec: Vec<f32> = feat_indices.iter().map(|&idx| features[idx]).collect();
            let sub_x = Array2::from_shape_vec((1, feat_indices.len()), sub_x_vec).unwrap();
            if tree.predict(&sub_x)[0] == 1 {
                positive_votes += 1;
            }
        }
        positive_votes as f32 / self.trees.len() as f32
    }
}

#[derive(Serialize, Deserialize)]
struct CompilerPassRandomForest {
    forests: Vec<RandomForestBinary>,
}

impl CompilerPassRandomForest {
    fn train(
        features: Vec<[f32; NUM_FEATURES]>,
        labels: Vec<[usize; NUM_PASSES]>,
        n_trees: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let n_samples = features.len();
        let flat_x: Vec<f32> = features.into_iter().flatten().collect();
        let x = Array2::from_shape_vec((n_samples, NUM_FEATURES), flat_x)?;

        let mut forests = Vec::with_capacity(NUM_PASSES);
        for pass_idx in 0..NUM_PASSES {
            let y = Array1::from_vec(labels.iter().map(|l| l[pass_idx]).collect());
            let rf = RandomForestBinary::fit(&x, &y, n_trees, 5)?;
            forests.push(rf);
        }

        Ok(Self { forests })
    }

    fn predict_scores(&self, features: &[f32; NUM_FEATURES]) -> [f32; NUM_PASSES] {
        let mut scores = [0.0; NUM_PASSES];
        for (i, rf) in self.forests.iter().enumerate() {
            scores[i] = rf.predict_proba(features);
        }
        scores
    }

    fn save(&self, path: &Path) -> Result<(), Box<dyn Error>> {
        fs::write(path, bincode::serialize(self)?)?;
        Ok(())
    }

    fn load(path: &Path) -> Result<Self, Box<dyn Error>> {
        if !path.exists() {
            return Err(format!(
                "Файл модели {:?} не найден. Сначала выполните команду `train`.",
                path
            )
            .into());
        }
        Ok(bincode::deserialize(&fs::read(path)?)?)
    }
}

// ============================================================================
// 3. КОМПИЛЯЦИЯ ИСХОДНИКОВ И РАБОТА С ФАЙЛАМИ LLVM IR
// ============================================================================

fn compile_sources_to_bitcode(src_dir: &Path, out_bc_dir: &Path) -> Result<(), Box<dyn Error>> {
    if !src_dir.exists() {
        return Ok(());
    }
    fs::create_dir_all(out_bc_dir)?;

    for entry in fs::read_dir(src_dir)?.flatten() {
        let path = entry.path();
        let ext = match path.extension().and_then(|s| s.to_str()) {
            Some(e) => e,
            None => continue,
        };
        let stem = path.file_stem().unwrap().to_str().unwrap();
        let out_bc = out_bc_dir.join(format!("{}.bc", stem));

        match ext {
            "c" => {
                println!("Компиляция C -> BC: {:?} -> {:?}", path, out_bc);
                let status = Command::new("clang")
                    .args([
                        "-O0",
                        "-Xclang",
                        "-disable-O0-optnone",
                        "-emit-llvm",
                        "-c",
                        path.to_str().unwrap(),
                        "-o",
                        out_bc.to_str().unwrap(),
                    ])
                    .status()?;
                if !status.success() {
                    eprintln!("Предупреждение: clang вернул ошибку для {:?}", path);
                }
            }
            "rs" => {
                println!("Компиляция Rust -> BC: {:?} -> {:?}", path, out_bc);
                let status = Command::new("rustc")
                    .args([
                        "--crate-type=lib",
                        "--emit=llvm-bc",
                        "-C",
                        "opt-level=0",
                        "-C",
                        "no-prepopulate-passes",
                        path.to_str().unwrap(),
                        "-o",
                        out_bc.to_str().unwrap(),
                    ])
                    .status()?;
                if !status.success() {
                    eprintln!("Предупреждение: rustc вернул ошибку для {:?}", path);
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn load_module_from_file<'ctx>(
    context: &'ctx Context,
    path: &Path,
) -> Result<Module<'ctx>, Box<dyn Error>> {
    match path.extension().and_then(|s| s.to_str()) {
        Some("bc") => Module::parse_bitcode_from_path(path, context)
            .map_err(|e| format!("Ошибка парсинга .bc ({:?}): {}", path, e).into()),
        Some("ll") => {
            let mem_buf = MemoryBuffer::create_from_file(path)
                .map_err(|e| format!("Ошибка чтения .ll ({:?}): {}", path, e))?;
            context
                .create_module_from_ir(mem_buf)
                .map_err(|e| format!("Ошибка парсинга .ll ({:?}): {}", path, e).into())
        }
        _ => Err(format!("Неподдерживаемый формат файла: {:?} (ожидается .bc или .ll)", path).into()),
    }
}

fn save_module_to_file(module: &Module, output_path: &Path) -> Result<(), Box<dyn Error>> {
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    match output_path.extension().and_then(|s| s.to_str()) {
        Some("ll") => {
            module
                .print_to_file(output_path)
                .map_err(|e| format!("Ошибка записи .ll файла: {}", e))?;
        }
        _ => {
            if !module.write_bitcode_to_path(output_path) {
                return Err(format!("Не удалось записать биткод в {:?}", output_path).into());
            }
        }
    }
    Ok(())
}

fn discover_ir_files(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                if ext == "bc" || ext == "ll" {
                    files.push(path);
                }
            }
        }
    }
    files
}

// ============================================================================
// 4. NEW PASS MANAGER И АНАЛИЗ 9 ПРИЗНАКОВ LLVM IR
// ============================================================================

fn create_native_target_machine() -> Result<TargetMachine, Box<dyn Error>> {
    let triple = TargetMachine::get_default_triple();
    let target =
        Target::from_triple(&triple).map_err(|e| format!("Ошибка получения Target: {}", e))?;

    let cpu = TargetMachine::get_host_cpu_name();
    let features = TargetMachine::get_host_cpu_features();

    target
        .create_target_machine(
            &triple,
            cpu.to_str().unwrap_or("generic"),
            features.to_str().unwrap_or(""),
            OptimizationLevel::Default,
            RelocMode::Default,
            CodeModel::Default,
        )
        .ok_or_else(|| "Не удалось создать TargetMachine".into())
}

fn apply_optimizations_new_pm(
    module: &Module,
    target_machine: &TargetMachine,
    flags: &[bool; NUM_PASSES],
    verbose: bool,
) -> Result<(), Box<dyn Error>> {
    let mut selected_passes = Vec::new();
    for (idx, &enabled) in flags.iter().enumerate() {
        if enabled {
            selected_passes.push(PASS_NAMES[idx]);
        }
    }

    if selected_passes.is_empty() {
        if verbose {
            println!(" -> Проходы не выбраны (модуль оставлен без изменений).");
        }
        return Ok(());
    }

    let pipeline = selected_passes.join(",");
    if verbose {
        println!(" -> Запуск New Pass Manager: \"{}\"", pipeline);
    }

    let pass_options = PassBuilderOptions::create();
    pass_options.set_loop_unrolling(flags[4]);
    pass_options.set_verify_each(false);

    module
        .run_passes(&pipeline, target_machine, pass_options)
        .map_err(|e| format!("Ошибка выполнения проходов ({}): {}", pipeline, e).into())
}

fn extract_features(module: &Module) -> [f32; NUM_FEATURES] {
    let call_graph = build_call_graph(module);
    let mut memo = HashMap::new();
    let mut visiting = HashSet::new();

    let max_depth = module
        .get_functions()
        .map(|f| {
            let name = f.get_name().to_str().unwrap_or("");
            max_call_depth(&call_graph, name, &mut memo, &mut visiting)
        })
        .max()
        .unwrap_or(0);

    let mut loop_count = 0u32;
    let mut total_cyclomatic = 0u32;

    for func in module.get_functions() {
        if func.count_basic_blocks() == 0 {
            continue;
        }
        let cfg = build_cfg(func);
        loop_count += count_loops(&cfg);
        total_cyclomatic += calculate_cyclomatic_complexity(&cfg);
    }

    let (alloca_cnt, phi_cnt, mem_ops_cnt) = count_detailed_opcodes(module);

    [
        count_instructions(module) as f32,
        count_calls(module) as f32,
        count_basic_blocks(module) as f32,
        max_depth as f32,
        loop_count as f32,
        alloca_cnt as f32,
        phi_cnt as f32,
        mem_ops_cnt as f32,
        total_cyclomatic as f32,
    ]
}

fn count_detailed_opcodes(module: &Module) -> (u32, u32, u32) {
    let mut allocas = 0;
    let mut phis = 0;
    let mut mem_ops = 0;

    for func in module.get_functions() {
        for bb in func.get_basic_blocks() {
            for instr in bb.get_instructions() {
                match instr.get_opcode() {
                    InstructionOpcode::Alloca => allocas += 1,
                    InstructionOpcode::Phi => phis += 1,
                    InstructionOpcode::Load | InstructionOpcode::Store => mem_ops += 1,
                    _ => {}
                }
            }
        }
    }
    (allocas, phis, mem_ops)
}

fn calculate_cyclomatic_complexity(cfg: &HashMap<String, Vec<String>>) -> u32 {
    let nodes = cfg.len() as i32;
    if nodes == 0 {
        return 0;
    }
    let edges: i32 = cfg.values().map(|succs| succs.len() as i32).sum();
    (edges - nodes + 2).max(1) as u32
}

fn build_call_graph(module: &Module) -> HashMap<String, Vec<String>> {
    let mut call_graph = HashMap::new();
    for function in module.get_functions() {
        let mut callees = Vec::new();
        for bb in function.get_basic_blocks() {
            for instr in bb.get_instructions() {
                if let Ok(call_site) = CallSiteValue::try_from(instr) {
                    let called_fn = call_site.get_called_fn_value();
                    if let Ok(name) = called_fn.get_name().to_str() {
                        if !name.is_empty() {
                            callees.push(name.to_string());
                        }
                    }
                }
            }
        }
        let fn_name = function.get_name().to_str().unwrap_or("").to_string();
        call_graph.insert(fn_name, callees);
    }
    call_graph
}

fn max_call_depth(
    call_graph: &HashMap<String, Vec<String>>,
    func: &str,
    memo: &mut HashMap<String, u32>,
    visiting: &mut HashSet<String>,
) -> u32 {
    if let Some(&depth) = memo.get(func) {
        return depth;
    }
    if !visiting.insert(func.to_string()) {
        return 0;
    }

    let depth = call_graph
        .get(func)
        .map(|callees| {
            callees
                .iter()
                .map(|f| max_call_depth(call_graph, f, memo, visiting))
                .max()
                .unwrap_or(0)
        })
        .unwrap_or(0)
        + 1;

    visiting.remove(func);
    memo.insert(func.to_string(), depth);
    depth
}

fn build_cfg(function: FunctionValue) -> HashMap<String, Vec<String>> {
    let mut cfg = HashMap::new();
    for (idx, bb) in function.get_basic_blocks().iter().enumerate() {
        let mut successors = Vec::new();
        if let Some(term) = bb.get_terminator() {
            for i in 0..term.get_num_operands() {
                if let Some(succ) = term.get_operand(i).and_then(|op| op.right()) {
                    let name = succ
                        .get_name()
                        .to_str()
                        .ok()
                        .filter(|s| !s.is_empty())
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| format!("bb_{:?}", succ.as_mut_ptr()));
                    successors.push(name);
                }
            }
        }
        let bb_name = bb
            .get_name()
            .to_str()
            .ok()
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("bb_{:?}_{}", bb.as_mut_ptr(), idx));
        cfg.insert(bb_name, successors);
    }
    cfg
}

fn count_loops(cfg: &HashMap<String, Vec<String>>) -> u32 {
    let mut visited = HashSet::new();
    let mut on_stack = HashSet::new();
    let mut back_edges = 0;

    fn dfs(
        node: &str,
        cfg: &HashMap<String, Vec<String>>,
        visited: &mut HashSet<String>,
        on_stack: &mut HashSet<String>,
        back_edges: &mut u32,
    ) {
        visited.insert(node.to_string());
        on_stack.insert(node.to_string());

        if let Some(succs) = cfg.get(node) {
            for succ in succs {
                if on_stack.contains(succ) {
                    *back_edges += 1;
                } else if !visited.contains(succ) {
                    dfs(succ, cfg, visited, on_stack, back_edges);
                }
            }
        }
        on_stack.remove(node);
    }

    for node in cfg.keys() {
        if !visited.contains(node) {
            dfs(node, cfg, &mut visited, &mut on_stack, &mut back_edges);
        }
    }
    back_edges
}

fn count_instructions(module: &Module) -> u32 {
    module
        .get_functions()
        .map(|f| {
            f.get_basic_blocks()
                .iter()
                .map(|bb| bb.get_instructions().count() as u32)
                .sum::<u32>()
        })
        .sum()
}

fn count_calls(module: &Module) -> u32 {
    module
        .get_functions()
        .map(|f| {
            f.get_basic_blocks()
                .iter()
                .map(|bb| {
                    bb.get_instructions()
                        .filter(|instr| instr.get_opcode() == InstructionOpcode::Call)
                        .count() as u32
                })
                .sum::<u32>()
        })
        .sum()
}

fn count_basic_blocks(module: &Module) -> u32 {
    module.get_functions().map(|f| f.count_basic_blocks()).sum()
}

// ============================================================================
// 5. БЕНЧМАРКИНГ И СБОР ДАТАСЕТА
// ============================================================================

fn build_fallback_ir<'ctx>(context: &'ctx Context, module: &Module<'ctx>, variant: usize) {
    let i64_type = context.i64_type();
    let fn_type = i64_type.fn_type(&[i64_type.into()], false);
    let function = module.add_function("bench_target", fn_type, None);
    let builder = context.create_builder();

    let entry = context.append_basic_block(function, "entry");
    builder.position_at_end(entry);
    let n_param = function.get_nth_param(0).unwrap().into_int_value();

    let use_alloca = (variant % 2) == 0;
    let chain_len = (variant % 4) + 1;
    let has_loop = (variant % 3) != 0;

    if use_alloca {
        let acc_ptr = builder.build_alloca(i64_type, "acc_ptr").unwrap();
        let idx_ptr = builder.build_alloca(i64_type, "idx_ptr").unwrap();
        let inv_ptr = builder.build_alloca(i64_type, "inv_ptr").unwrap();
        builder.build_store(acc_ptr, i64_type.const_int(1, false)).unwrap();
        builder.build_store(idx_ptr, i64_type.const_int(0, false)).unwrap();
        builder.build_store(inv_ptr, i64_type.const_int(7, false)).unwrap();

        if has_loop {
            let cond_bb = context.append_basic_block(function, "cond");
            let body_bb = context.append_basic_block(function, "body");
            let exit_bb = context.append_basic_block(function, "exit");
            builder.build_unconditional_branch(cond_bb).unwrap();

            builder.position_at_end(cond_bb);
            let i_val = builder.build_load(i64_type, idx_ptr, "i").unwrap().into_int_value();
            let cmp = builder.build_int_compare(IntPredicate::ULT, i_val, n_param, "cmp").unwrap();
            builder.build_conditional_branch(cmp, body_bb, exit_bb).unwrap();

            builder.position_at_end(body_bb);
            let mut val = builder.build_load(i64_type, acc_ptr, "val").unwrap().into_int_value();
            let inv = builder.build_load(i64_type, inv_ptr, "inv").unwrap().into_int_value();

            for s in 0..chain_len {
                let c = i64_type.const_int((s + 3) as u64, false);
                let dup1 = builder.build_int_mul(inv, c, "dup1").unwrap();
                let dup2 = builder.build_int_mul(inv, c, "dup2").unwrap();
                let combined = builder.build_int_add(dup1, dup2, "comb").unwrap();
                val = builder.build_xor(val, combined, "xor").unwrap();
            }
            builder.build_store(acc_ptr, val).unwrap();
            let next_i = builder.build_int_add(i_val, i64_type.const_int(1, false), "ni").unwrap();
            builder.build_store(idx_ptr, next_i).unwrap();
            builder.build_unconditional_branch(cond_bb).unwrap();

            builder.position_at_end(exit_bb);
            let res = builder.build_load(i64_type, acc_ptr, "res").unwrap();
            builder.build_return(Some(&res)).unwrap();
        } else {
            let mut val = n_param;
            for _ in 0..(chain_len * 3) {
                val = builder.build_int_add(val, i64_type.const_int(2, false), "add").unwrap();
                builder.build_store(acc_ptr, val).unwrap();
                val = builder.build_load(i64_type, acc_ptr, "ld").unwrap().into_int_value();
            }
            builder.build_return(Some(&val)).unwrap();
        }
    } else {
        let mut val = n_param;
        for s in 0..(chain_len * 2) {
            val = builder.build_int_add(val, i64_type.const_int((s + 1) as u64, false), "add").unwrap();
        }
        builder.build_return(Some(&val)).unwrap();
    }
}

fn benchmark_single_target<F>(
    target_machine: &TargetMachine,
    build_module_fn: F,
) -> Result<([f32; NUM_FEATURES], [usize; NUM_PASSES]), Box<dyn Error>>
where
    F: Fn(&Context) -> Result<Module, Box<dyn Error>>,
{
    let base_ctx = Context::create();
    let base_mod = build_module_fn(&base_ctx)?;
    let features = extract_features(&base_mod);

    let mut best_time_ns = u128::MAX;
    let mut best_combo = [false; NUM_PASSES];

    for mask in 0..(1usize << NUM_PASSES) {
        let mut combo = [false; NUM_PASSES];
        for i in 0..NUM_PASSES {
            combo[i] = ((mask >> i) & 1) == 1;
        }

        let ctx = Context::create();
        let module = build_module_fn(&ctx)?;
        apply_optimizations_new_pm(&module, target_machine, &combo, false)?;

        let ee = module.create_jit_execution_engine(OptimizationLevel::None)?;
        let func: JitFunction<BenchFunc> = unsafe { ee.get_function("bench_target")? };

        for _ in 0..10 {
            unsafe {
                std::hint::black_box(func.call(400));
            }
        }

        let start = Instant::now();
        for _ in 0..400 {
            unsafe {
                std::hint::black_box(func.call(400));
            }
        }
        let elapsed = start.elapsed().as_nanos();

        if elapsed < best_time_ns {
            best_time_ns = elapsed;
            best_combo = combo;
        }
    }

    let mut labels = [0usize; NUM_PASSES];
    for i in 0..NUM_PASSES {
        labels[i] = best_combo[i] as usize;
    }

    Ok((features, labels))
}

fn collect_dataset(
    ir_dir: &Path,
    target_machine: &TargetMachine,
) -> Result<(Vec<[f32; NUM_FEATURES]>, Vec<[usize; NUM_PASSES]>), Box<dyn Error>> {
    let mut dataset_x = Vec::new();
    let mut dataset_y = Vec::new();

    let real_files = discover_ir_files(ir_dir);

    if !real_files.is_empty() {
        println!(
            "Найдено {} биткод-файлов в {:?}. Запуск JIT-бенчмарков (32 комбинации на файл)...",
            real_files.len(),
            ir_dir
        );
        for file_path in real_files {
            println!(" -> Бенчмарк файла: {:?}", file_path);
            match benchmark_single_target(target_machine, |ctx| {
                load_module_from_file(ctx, &file_path)
            }) {
                Ok((x, y)) => {
                    dataset_x.push(x);
                    dataset_y.push(y);
                }
                Err(e) => eprintln!("    Пропуск файла {:?}: {}", file_path, e),
            }
        }
    }

    if dataset_x.len() < 16 {
        let needed = 32 - dataset_x.len();
        println!(
            "Генерация и бенчмаркинг {} дополнительных синтетических IR-модулей...",
            needed
        );
        for variant in 0..needed {
            let (x, y) = benchmark_single_target(target_machine, |ctx| {
                let m = ctx.create_module("synth");
                build_fallback_ir(ctx, &m, variant);
                Ok(m)
            })?;
            dataset_x.push(x);
            dataset_y.push(y);
        }
    }

    Ok((dataset_x, dataset_y))
}

// ============================================================================
// 6. СРАВНИТЕЛЬНЫЙ БЕНЧМАРКИНГ (ML-КОНВЕЙЕР ПРОТИВ -O1, -O2, -O3)
// ============================================================================

struct BenchMetrics {
    label: String,
    bitcode_bytes: usize,
    instruction_count: u32,
    per_call_ns: f64,
    return_val: u64,
}

fn measure_pipeline_variant(
    input_path: &Path,
    func_name: &str,
    arg: u64,
    iters: usize,
    label: &str,
    target_machine: &TargetMachine,
    passes_str: Option<&str>,
    enable_unroll: bool,
) -> Result<BenchMetrics, Box<dyn Error>> {
    let context = Context::create();
    let module = load_module_from_file(&context, input_path)?;

    if let Some(pipeline) = passes_str {
        if !pipeline.is_empty() {
            let pass_options = PassBuilderOptions::create();
            pass_options.set_loop_unrolling(enable_unroll);
            pass_options.set_verify_each(false);
            module
                .run_passes(pipeline, target_machine, pass_options)
                .map_err(|e| format!("Ошибка проходов ({}): {}", pipeline, e))?;
        }
    }

    let bitcode_buf = module.write_bitcode_to_memory();
    let bitcode_bytes = bitcode_buf.as_slice().len();
    let instruction_count = count_instructions(&module);

    let ee = module.create_jit_execution_engine(OptimizationLevel::None)?;
    let func: JitFunction<BenchFunc> = unsafe {
        ee.get_function(func_name).map_err(|e| {
            format!(
                "Функция '{}' не найдена в {:?}: {}",
                func_name, input_path, e
            )
        })?
    };

    let mut last_res = 0;
    for _ in 0..50 {
        last_res = unsafe { std::hint::black_box(func.call(arg)) };
    }

    let start = Instant::now();
    for _ in 0..iters {
        last_res = unsafe { std::hint::black_box(func.call(arg)) };
    }
    let total_time_ns = start.elapsed().as_nanos();
    let per_call_ns = total_time_ns as f64 / iters as f64;

    Ok(BenchMetrics {
        label: label.to_string(),
        bitcode_bytes,
        instruction_count,
        per_call_ns,
        return_val: last_res,
    })
}

fn run_benchmark(
    input_path: &Path,
    model_path: &Path,
    func_name: &str,
    arg: u64,
    iters: usize,
    threshold: f32,
    target_machine: &TargetMachine,
) -> Result<(), Box<dyn Error>> {
    let classifier = CompilerPassRandomForest::load(model_path)?;

    let base_ctx = Context::create();
    let base_mod = load_module_from_file(&base_ctx, input_path)?;
    let features = extract_features(&base_mod);

    let scores = classifier.predict_scores(&features);
    let mut ml_passes = Vec::new();
    for i in 0..NUM_PASSES {
        if scores[i] >= threshold {
            ml_passes.push(PASS_NAMES[i]);
        }
    }
    let ml_pipeline_str = ml_passes.join(",");
    let ml_unroll = scores[4] >= threshold;

    println!("
=== Сравнительный бенчмарк для {:?} ===", input_path);
    println!("Функция: `{}` | Аргумент: {} | Итераций: {}", func_name, arg, iters);
    println!(
        "Предсказанный ML-конвейер: [{}]",
        if ml_pipeline_str.is_empty() {
            "без проходов"
        } else {
            &ml_pipeline_str
        }
    );

    let variants: Vec<(&str, Option<&str>, bool)> = vec![
        ("Baseline (-O0)", None, false),
        ("ML-Pipeline", Some(&ml_pipeline_str), ml_unroll),
        ("Standard -O1", Some("default<O1>"), false),
        ("Standard -O2", Some("default<O2>"), true),
        ("Standard -O3", Some("default<O3>"), true),
    ];

    let mut results = Vec::new();
    for (label, pipeline, unroll) in variants {
        let metrics = measure_pipeline_variant(
            input_path,
            func_name,
            arg,
            iters,
            label,
            target_machine,
            pipeline,
            unroll,
        )?;
        results.push(metrics);
    }

    let baseline_ns = results[0].per_call_ns;
    let baseline_bytes = results[0].bitcode_bytes as f64;

    println!(
        "
{:<16} | {:>11} | {:>10} | {:>12} | {:>10} | {:>10}",
        "Конфигурация", "Биткод (Б)", "Сжатие BC", "Инструкции", "Время/вызов", "Ускорение"
    );
    println!("{}", "-".repeat(82));

    for r in &results {
        let speedup = baseline_ns / r.per_call_ns;
        let size_diff_pct = ((r.bitcode_bytes as f64 - baseline_bytes) / baseline_bytes) * 100.0;

        println!(
            "{:<16} | {:>11} | {:>+9.1}% | {:>12} | {:>9.1} ns | {:>9.2}x",
            r.label,
            r.bitcode_bytes,
            size_diff_pct,
            r.instruction_count,
            r.per_call_ns,
            speedup
        );
    }

    let expected_val = results[0].return_val;
    if results.iter().any(|r| r.return_val != expected_val) {
        eprintln!("
ВНИМАНИЕ: Обнаружено расхождение возвращаемых значений между уровнями оптимизации!");
    } else {
        println!("
Верификация результата: OK (все конвейеры вернули {})", expected_val);
    }

    Ok(())
}

// ============================================================================
// 7. ОБРАБОТЧИКИ КОМАНД TRAIN, OPTIMIZE И DEMO
// ============================================================================

fn run_train(
    sources_dir: &Path,
    ir_dir: &Path,
    model_path: &Path,
    n_trees: usize,
    target_machine: &TargetMachine,
) -> Result<(), Box<dyn Error>> {
    compile_sources_to_bitcode(sources_dir, ir_dir)?;
    let (x_data, y_data) = collect_dataset(ir_dir, target_machine)?;

    println!(
        "Обучение Random Forest ({} деревьев x {} проходов)...",
        n_trees, NUM_PASSES
    );
    let classifier = CompilerPassRandomForest::train(x_data, y_data, n_trees)?;
    classifier.save(model_path)?;
    println!("Модель успешно обучена и сохранена в {:?}", model_path);
    Ok(())
}

fn run_optimize(
    input_path: &Path,
    output_path: &Path,
    model_path: &Path,
    threshold: f32,
    target_machine: &TargetMachine,
) -> Result<(), Box<dyn Error>> {
    let classifier = CompilerPassRandomForest::load(model_path)?;
    let context = Context::create();
    let module = load_module_from_file(&context, input_path)?;

    let features = extract_features(&module);
    println!(
        "Анализ {:?} -> [instr={}, calls={}, bb={}, depth={}, loops={}, alloca={}, phi={}, mem_ops={}, complexity={}]",
        input_path,
        features[0], features[1], features[2], features[3],
        features[4], features[5], features[6], features[7], features[8]
    );

    let scores = classifier.predict_scores(&features);
    let mut chosen_passes = [false; NUM_PASSES];

    println!("Рекомендации Random Forest (порог {:.0}%):", threshold * 100.0);
    for i in 0..NUM_PASSES {
        chosen_passes[i] = scores[i] >= threshold;
        println!(
            "  - {:<12}: {:.0}% ({})",
            PASS_NAMES[i],
            scores[i] * 100.0,
            if chosen_passes[i] { "ВКЛ" } else { "ВЫКЛ" }
        );
    }

    apply_optimizations_new_pm(&module, target_machine, &chosen_passes, true)?;

    let opt_features = extract_features(&module);
    println!(
        "Метрики ПОСЛЕ оптимизации -> [instr={}, alloca={}, phi={}, mem_ops={}]",
        opt_features[0], opt_features[5], opt_features[6], opt_features[7]
    );

    save_module_to_file(&module, output_path)?;
    println!("Оптимизированный модуль сохранён в {:?}", output_path);
    Ok(())
}

fn build_unoptimized_factorial<'ctx>(context: &'ctx Context, module: &Module<'ctx>) {
    let i64_type = context.i64_type();
    let fn_type = i64_type.fn_type(&[i64_type.into()], false);
    let function = module.add_function("factorial", fn_type, None);

    let builder = context.create_builder();
    let entry = context.append_basic_block(function, "entry");
    let loop_cond = context.append_basic_block(function, "loop_cond");
    let loop_body = context.append_basic_block(function, "loop_body");
    let exit_bb = context.append_basic_block(function, "exit");

    builder.position_at_end(entry);
    let n_param = function.get_nth_param(0).unwrap().into_int_value();
    let n_ptr = builder.build_alloca(i64_type, "n_ptr").unwrap();
    let acc_ptr = builder.build_alloca(i64_type, "acc_ptr").unwrap();

    builder.build_store(n_ptr, n_param).unwrap();
    builder.build_store(acc_ptr, i64_type.const_int(1, false)).unwrap();
    builder.build_unconditional_branch(loop_cond).unwrap();

    builder.position_at_end(loop_cond);
    let curr_n = builder.build_load(i64_type, n_ptr, "curr_n").unwrap().into_int_value();
    let cmp = builder.build_int_compare(IntPredicate::UGT, curr_n, i64_type.const_int(1, false), "cmp").unwrap();
    builder.build_conditional_branch(cmp, loop_body, exit_bb).unwrap();

    builder.position_at_end(loop_body);
    let curr_acc = builder.build_load(i64_type, acc_ptr, "curr_acc").unwrap().into_int_value();
    let next_acc = builder.build_int_mul(curr_acc, curr_n, "next_acc").unwrap();
    let next_n = builder.build_int_sub(curr_n, i64_type.const_int(1, false), "next_n").unwrap();
    builder.build_store(acc_ptr, next_acc).unwrap();
    builder.build_store(n_ptr, next_n).unwrap();
    builder.build_unconditional_branch(loop_cond).unwrap();

    builder.position_at_end(exit_bb);
    let res = builder.build_load(i64_type, acc_ptr, "res").unwrap();
    builder.build_return(Some(&res)).unwrap();
}

fn run_demo(model_path: &Path, target_machine: &TargetMachine) -> Result<(), Box<dyn Error>> {
    if !model_path.exists() {
        run_train(
            Path::new("sources_bench"),
            Path::new("benchmarks_ir"),
            model_path,
            DEFAULT_TREES,
            target_machine,
        )?;
    }

    let context = Context::create();
    let module = context.create_module("factorial_module");
    build_unoptimized_factorial(&context, &module);

    let features = extract_features(&module);
    let classifier = CompilerPassRandomForest::load(model_path)?;
    let scores = classifier.predict_scores(&features);

    let mut chosen_passes = [false; NUM_PASSES];
    println!("Голоса Random Forest для факториала:");
    for i in 0..NUM_PASSES {
        chosen_passes[i] = scores[i] > 0.5;
        println!("  - {:<12}: {:.0}%", PASS_NAMES[i], scores[i] * 100.0);
    }

    apply_optimizations_new_pm(&module, target_machine, &chosen_passes, true)?;

    let execution_engine = module.create_jit_execution_engine(OptimizationLevel::None)?;
    let factorial: JitFunction<BenchFunc> = unsafe { execution_engine.get_function("factorial")? };

    let input = 10;
    let result = unsafe { factorial.call(input) };
    println!("JIT результат factorial({}) = {}", input, result);
    Ok(())
}

// ============================================================================
// 8. ТОЧКА ВХОДА
// ============================================================================

fn main() -> Result<(), Box<dyn Error>> {
    Target::initialize_native(&InitializationConfig::default())?;
    let target_machine = create_native_target_machine()?;

    let cli = Cli::parse();

    match cli.command {
        Commands::Train {
            sources,
            ir_dir,
            model,
            trees,
        } => run_train(&sources, &ir_dir, &model, trees, &target_machine)?,

        Commands::Optimize {
            input,
            output,
            model,
            threshold,
        } => run_optimize(&input, &output, &model, threshold, &target_machine)?,

        Commands::Benchmark {
            input,
            model,
            func,
            arg,
            iters,
            threshold,
        } => run_benchmark(&input, &model, &func, arg, iters, threshold, &target_machine)?,

        Commands::Demo { model } => run_demo(&model, &target_machine)?,
    }

    Ok(())
}
