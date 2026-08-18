//! End-to-end demonstration of the whole RustyAIChip software pipeline,
//! built from report Listing 1's `attention_scores` kernel:
//!
//! ```text
//! Rust source (this file)
//!   -> raisa-core (SDK: KernelBuilder/Tensor)
//!   -> raisa-ir (RAIR dataflow graph + lifetime intervals)
//!   -> raisa-scheduler (static SRAM/photonic-bank allocation + RAISA codegen)
//!   -> raisa-isa (the resulting Program)
//!   -> raisa-runtime (Device) -> raisa-sim (Machine)
//!   -> a numeric result
//! ```
//!
//! This is exactly plan.md §14's Phase 0 exit criterion: "a Rust program
//! flows end-to-end through compiler -> RAIR -> scheduler -> RAISA ->
//! simulator and produces a correct result." Run it with:
//!
//! ```text
//! cargo run -p raisa-runtime --example attention_head
//! ```

use raisa_core::{DType, Instruction, KernelBuilder, Permission, SchedulerConfig, Shape};
use raisa_runtime::Device;
use raisa_sim::MachineConfig;
use std::collections::HashMap;

fn main() {
    println!("== RustyAIChip Phase 0 pipeline demo: attention_scores (report Listing 1) ==\n");

    // ---- 1. SDK: build the kernel graph (mirrors report Listing 1) ----
    let builder = KernelBuilder::new();
    let q = builder.input(Shape::new(vec![4, 4]), DType::F16, Permission::Exclusive);
    let k = builder.input(Shape::new(vec![4, 4]), DType::F16, Permission::Shared(0.5));
    let scores = q
        .matmul_transposed(&k)
        .expect("q and k have compatible shapes");
    builder
        .mark_output(&scores)
        .expect("scores is a valid tensor in this graph");

    // ---- 2. Compiler: RAIR -> static scheduler -> RAISA ----
    let config = SchedulerConfig {
        num_sram_banks: 4,
        num_photonic_slots: 2,
        photonic_quant_bits: 8, // report Table 2's activation/weight target
        ..Default::default()
    };
    let kernel = builder
        .compile(&config)
        .expect("kernel fits the configured tile");

    println!("-- Compiled RAISA program ({} instructions) --", kernel.program.len());
    print!("{}", kernel.program);
    println!();

    println!("-- Tensor lifetime intervals (Conjecture 5.1 input) --");
    let mut intervals: Vec<_> = kernel.lifetimes.iter().collect();
    intervals.sort_by_key(|(id, _)| id.0);
    for (id, interval) in intervals {
        println!("  {id}: [{}, {}]", interval.start, interval.end);
    }
    println!();

    // ---- 3. Runtime + simulator: run the compiled program ----
    let mut device = Device::new(MachineConfig {
        adc_bits: 12, // higher than the report's 8-10bit target, to keep this demo's printed numbers close to the exact reference
        ..Default::default()
    });

    let q_data = vec![
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ];
    let k_data = vec![
        1.0, 2.0, 3.0, 4.0, //
        5.0, 6.0, 7.0, 8.0, //
        9.0, 10.0, 11.0, 12.0, //
        13.0, 14.0, 15.0, 16.0,
    ];
    let mut inputs = HashMap::new();
    inputs.insert(q.id(), q_data);
    inputs.insert(k.id(), k_data);

    let outputs = device
        .run_kernel(&kernel, inputs)
        .expect("ownership/lifetime rules are satisfied and every resource fit");

    println!("-- Result: scores = Q x K^T (Q is the identity matrix, so this should ~= K) --");
    let result = &outputs[&scores.id()];
    for row in result.chunks(4) {
        let cells: Vec<String> = row.iter().map(|v| format!("{v:6.2}")).collect();
        println!("  [{}]", cells.join(", "));
    }
    println!();

    println!("-- Machine trace (every instruction's effect, in order) --");
    // `Device` doesn't expose the trace directly (it only knows about
    // `DeviceBackend`), so for this demo we re-run the same program
    // against a bare `raisa_sim::Machine` to print what happened.
    let mut machine = raisa_sim::Machine::new(MachineConfig::default());
    let mut inputs2 = HashMap::new();
    inputs2.insert(
        q.id(),
        vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
    );
    inputs2.insert(
        k.id(),
        vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
        ],
    );
    machine.run(&kernel.program, inputs2).unwrap();
    for line in &machine.trace {
        println!("  {line}");
    }

    let photonic_ops = kernel
        .program
        .instructions
        .iter()
        .filter(|i| matches!(i, Instruction::PhoMatmul { .. }))
        .count();
    println!("\n{photonic_ops} PHO.MATMUL instruction(s) were routed through the simulated photonic tensor core.");
}
