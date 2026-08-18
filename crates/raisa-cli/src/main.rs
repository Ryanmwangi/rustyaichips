//! `raisactl` — a minimal command-line entry point over the RustyAIChip
//! pipeline. This is the report Phase 4 ("developer tooling") / plan.md
//! §5.9 deliverable: a single binary a developer can run without writing
//! any Rust, to compile the built-in demo kernel, check a hardware
//! configuration against report Table 1's tile budget, or run the Phase 1
//! characterization pipeline over its synthetic fixtures.
//!
//! This is deliberately small (no argument-parsing crate, no
//! subcommand framework) - it exists to demonstrate that the library
//! crates compose into something runnable end to end from a single
//! entry point, not to be a production CLI framework. See
//! `crates/raisa-runtime/examples/attention_head.rs` for a more heavily
//! annotated walk through the same pipeline.

use raisa_core::{DType, KernelBuilder, Permission, SchedulerConfig, Shape};
use raisa_runtime::Device;
use raisa_sim::MachineConfig;
use raisa_types::TileBudget;
use std::collections::HashMap;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let command = args.first().map(String::as_str).unwrap_or("help");

    let result = match command {
        "demo" => cmd_demo(),
        "budget" => cmd_budget(),
        "characterize" => cmd_characterize(),
        "help" | "--help" | "-h" => {
            print_usage();
            Ok(())
        }
        other => {
            eprintln!("unknown command: '{other}'\n");
            print_usage();
            std::process::exit(2);
        }
    };

    if let Err(err) = result {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn print_usage() {
    println!(
        "raisactl - RustyAIChip pipeline CLI\n\n\
         USAGE:\n    raisactl <COMMAND>\n\n\
         COMMANDS:\n    \
         demo          compile and run the built-in attention_scores kernel (report Listing 1)\n    \
         budget        check the default SchedulerConfig against report Table 1's TileBudget\n    \
         characterize  fit the Phase 1 drift/precision models from synthetic fixtures\n    \
         help          print this message"
    );
}

/// Build report Listing 1's `attention_scores` kernel over small 4x4
/// tensors (the same kernel `raisa-runtime`'s `attention_head` example
/// uses), returning the compiled kernel plus the tensor ids the caller
/// needs to supply inputs / read the output.
fn build_demo_kernel() -> Result<
    (
        raisa_core::CompiledKernel,
        raisa_types::TensorId,
        raisa_types::TensorId,
        raisa_types::TensorId,
    ),
    Box<dyn std::error::Error>,
> {
    let builder = KernelBuilder::new();
    let q = builder.input(Shape::new(vec![4, 4]), DType::F16, Permission::Exclusive);
    let k = builder.input(Shape::new(vec![4, 4]), DType::F16, Permission::Shared(0.5));
    let scores = q.matmul_transposed(&k)?;
    builder.mark_output(&scores)?;
    let kernel = builder.compile(&SchedulerConfig::default())?;
    Ok((kernel, q.id(), k.id(), scores.id()))
}

fn cmd_demo() -> Result<(), Box<dyn std::error::Error>> {
    let (kernel, q_id, k_id, scores_id) = build_demo_kernel()?;

    println!("compiled {} RAISA instructions\n", kernel.program.len());

    let mut device = Device::new(MachineConfig::default());
    let mut inputs = HashMap::new();
    inputs.insert(q_id, vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    inputs.insert(k_id, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]);

    let outputs = device.run_kernel(&kernel, inputs)?;
    let result = &outputs[&scores_id];
    println!("result (scores = Q x K^T, Q = identity so this should ~= K):");
    for row in result.chunks(4) {
        let cells: Vec<String> = row.iter().map(|v| format!("{v:6.2}")).collect();
        println!("  [{}]", cells.join(", "));
    }
    Ok(())
}

fn cmd_budget() -> Result<(), Box<dyn std::error::Error>> {
    let config = SchedulerConfig::default();
    let budget = TileBudget::default();

    println!("Report Table 1 tile budget:");
    println!("  RustCores/tile:        {}", budget.rust_cores);
    println!("  SRAM/tile:             {} bytes", budget.sram_bytes);
    println!("  Mesh width:            {}", budget.mesh_width);
    println!("  WDM channels:          {}", budget.wdm_channels);
    println!("  Tiles/package:         {}", budget.tiles_per_package());
    println!("  Elements/pulse:        {}", budget.elements_per_pulse());
    println!();
    println!(
        "Scheduler config: {} banks x {} bytes = {} bytes, {} photonic slots",
        config.num_sram_banks,
        config.bank_bytes,
        config.num_sram_banks as u64 * config.bank_bytes,
        config.num_photonic_slots
    );

    match raisa_scheduler::budget::validate_config(&config, &budget) {
        Ok(()) => println!("-> fits the tile budget."),
        Err(e) => println!("-> DOES NOT fit the tile budget: {e}"),
    }
    Ok(())
}

fn cmd_characterize() -> Result<(), Box<dyn std::error::Error>> {
    use raisa_characterization::{fixtures, DriftModel, PrecisionModel};

    let drift_samples = fixtures::synthetic_drift_samples();
    let drift = DriftModel::fit(&drift_samples).ok_or("could not fit a drift model")?;
    println!("Fitted drift model (from SYNTHETIC fixture data - see crate docs):");
    println!("  base_rate_per_second:                 {:.6}", drift.base_rate_per_second);
    println!(
        "  temp_sensitivity_per_second_per_degree: {:.7}",
        drift.temp_sensitivity_per_second_per_degree
    );
    for &temp in &[25.0, 45.0, 65.0, 85.0] {
        let interval = drift.safe_calibration_interval_seconds(0.01, temp, 1.0);
        println!("  safe calibration interval at {temp:.0}C, full duty cycle: {interval:.1}s");
    }

    let precision = PrecisionModel::new(fixtures::synthetic_precision_samples());
    println!();
    for &target_snr in &[30.0, 50.0, 70.0] {
        match precision.recommended_bits_for_snr(target_snr) {
            Some(bits) => println!("  {target_snr:.0} dB SNR target -> recommend {bits}-bit encoding"),
            None => println!("  {target_snr:.0} dB SNR target -> no sampled bit width reaches it"),
        }
    }

    println!();
    let (mut kernel, ..) = build_demo_kernel()?;
    let before = kernel
        .program
        .instructions
        .iter()
        .filter(|i| matches!(i, raisa_isa::Instruction::PhoCalibrate { .. }))
        .count();
    // A deliberately tight error budget and a deliberately slow simulated
    // photonic clock, so this tiny 4x4 demo kernel's single PHO.MATMUL is
    // enough to visibly trigger a calibration insertion - the point here
    // is to demonstrate the mechanism runs, not to pick realistic
    // constants for it (there are no validated real ones - see this
    // crate's module docs).
    raisa_characterization::insert_calibration(&mut kernel.program, &drift, 65.0, 1.0, 0.0001, 1.0);
    let after = kernel
        .program
        .instructions
        .iter()
        .filter(|i| matches!(i, raisa_isa::Instruction::PhoCalibrate { .. }))
        .count();
    println!("PHO.CALIBRATE instructions in the demo kernel at 65C: {before} -> {after} after static insertion");

    Ok(())
}
