//! Closes the loop: derive real `Permission`s for report Listing 1's
//! `attention_scores(q, k)` kernel from **real, compiler-checked Rust
//! source** (not hand-typed), then feed those real permissions into
//! `raisa-core::KernelBuilder`, compile, and run the kernel through the
//! simulator - exactly the same pipeline `raisa-runtime`'s
//! `attention_head` example runs, except the `Permission::Exclusive`/
//! `Permission::Shared` values below are no longer someone's guess.
//!
//! ```text
//! cargo run -p raisa-frontend --example attention_scores
//! ```

use raisa_core::{DType, KernelBuilder, SchedulerConfig, Shape};
use raisa_runtime::Device;
use raisa_sim::MachineConfig;
use std::collections::HashMap;

/// The kernel author writes this exactly like they'd write any Rust
/// function - by-value `q: Tensor` for the operand that's consumed,
/// by-reference `k: &Tensor` for the one that's borrowed. Nobody writes
/// the word "Exclusive" or "Shared" anywhere in here.
const ATTENTION_SCORES_SOURCE: &str = r#"
    pub struct Tensor(u64);

    pub fn attention_scores(q: Tensor, k: &Tensor) -> Tensor {
        let _ = k;
        q
    }
"#;

fn main() {
    println!("== Deriving report Listing 1's permissions from real, compiled Rust ==\n");

    let permissions = raisa_frontend::infer_permission_map(ATTENTION_SCORES_SOURCE, "attention_scores")
        .expect("the sample signature is valid Rust and rustc is on PATH");

    println!("rustc-derived permissions:");
    for (name, permission) in &permissions {
        println!("  {name}: {permission:?}");
    }
    println!();

    // Feed those real, derived permissions straight into KernelBuilder -
    // this is the same input the hand-typed attention_head example
    // supplies by hand; here it comes from infer_permission_map instead.
    let builder = KernelBuilder::new();
    let q = builder.input(Shape::new(vec![2, 2]), DType::F32, permissions["q"]);
    let k = builder.input(Shape::new(vec![2, 2]), DType::F32, permissions["k"]);
    let scores = q.matmul_transposed(&k).unwrap();
    builder.mark_output(&scores).unwrap();
    let kernel = builder.compile(&SchedulerConfig::default()).unwrap();

    let mut device = Device::new(MachineConfig {
        adc_bits: 16,
        ..Default::default()
    });
    let mut inputs = HashMap::new();
    inputs.insert(q.id(), vec![1.0, 2.0, 3.0, 4.0]);
    inputs.insert(k.id(), vec![5.0, 6.0, 7.0, 8.0]);
    let outputs = device.run_kernel(&kernel, inputs).unwrap();

    println!("result (scores = Q x K^T): {:?}", outputs[&scores.id()]);
    println!("\nEvery Permission value above was derived by actually compiling the");
    println!("signature with rustc and reading its real output - not hand-typed.");
}
