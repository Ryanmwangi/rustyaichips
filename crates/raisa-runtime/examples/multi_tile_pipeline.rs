//! Demonstrates the Phase 0 compiler pipeline and the Phase 3 ("integrated
//! package") multi-tile simulation working together: compile report
//! Listing 1's kernel once, run it on tile 0 of a two-tile `Package`, then
//! route its output tensor over the package's simulated RustyLink hop to
//! tile 1 and read it back there.
//!
//! ```text
//! cargo run -p raisa-runtime --example multi_tile_pipeline
//! ```

use raisa_core::{DType, KernelBuilder, Permission, SchedulerConfig, Shape};
use raisa_sim::{MachineConfig, Package};
use std::collections::HashMap;

fn main() {
    println!("== Phase 0 (compiler) + Phase 3 (multi-tile package) demo ==\n");

    // ---- Compile once, as any kernel author would (Phase 0) ----
    let builder = KernelBuilder::new();
    let q = builder.input(Shape::new(vec![2, 2]), DType::F32, Permission::Exclusive);
    let k = builder.input(Shape::new(vec![2, 2]), DType::F32, Permission::Shared(0.5));
    let scores = q.matmul_transposed(&k).unwrap();
    builder.mark_output(&scores).unwrap();
    let kernel = builder.compile(&SchedulerConfig::default()).unwrap();
    println!("compiled {} instructions", kernel.program.len());

    // ---- A two-tile package with a 40-cycle intra-package RustyLink hop (Phase 3) ----
    let mut package = Package::new(2, MachineConfig::default(), 40);

    // Run the compiled kernel on tile 0.
    let mut inputs = HashMap::new();
    inputs.insert(q.id(), vec![1.0, 2.0, 3.0, 4.0]);
    inputs.insert(k.id(), vec![5.0, 6.0, 7.0, 8.0]);
    package
        .tile_mut(0)
        .run(&kernel.program, inputs)
        .expect("ownership/lifetime rules satisfied on tile 0");
    let result_on_tile_0 = package.tile(0).read_tensor(scores.id()).unwrap().to_vec();
    println!("tile 0 result: {result_on_tile_0:?}");
    println!("tile 0 cycles before routing: {}", package.tile(0).cycles);

    // Route the output tensor to tile 1 over the package's fixed-latency
    // RustyLink hop.
    package.route(0, 1, scores.id()).expect("tensor is alive and can be routed");

    let result_on_tile_1 = package.tile(1).read_tensor(scores.id()).unwrap();
    println!("\ntile 1 result after routing: {result_on_tile_1:?}");
    println!("tile 0 cycles after routing: {}", package.tile(0).cycles);
    println!("tile 1 cycles after routing: {}", package.tile(1).cycles);

    assert_eq!(result_on_tile_0, result_on_tile_1, "routing must not change the tensor's value");
    println!("\ntile 0 and tile 1 agree on the routed tensor's value.");
}
