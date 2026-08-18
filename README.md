# RustyAIChip

A software implementation of Tilil Engineering Group's technical report
TR-TEG-2026-RAC-001, *"RustyAIChip: A Rust-Native, Deterministic-Dataflow,
Partly-Photonic Accelerator Architecture for Agentic AI Workloads"* — a
proposal for a Rust-native, deterministic-dataflow, partly-photonic AI
accelerator. **Phase 0** (the compiler/SDK/simulator pipeline) is fully
implemented; **Phases 1–4** (photonic characterization, an electronic-tile
resource budget, multi-tile/multi-package integration, and rack-scale
tooling) each have a software stand-in for the part of that phase that is
representable in code — none of them involve real fabrication, since
there is no fab access in this project. See [`plan.md`](plan.md) for the
full project plan this codebase implements, including a per-phase status
note in §14; `plan.md` §1–§17 summarizes every part of the report this
codebase draws on.

This repository is **not** a fabricated chip, and it is **not** a fork of
`rustc`. It is a complete, working, tested, pure-software model of the
compiler pipeline and runtime the report describes — from an ergonomic
Rust SDK, through an intermediate representation and a static scheduler,
down to an instruction set and a simulator that actually executes it and
enforces the ownership/lifetime rules the hardware is supposed to
guarantee. Read the **[Scope and honesty](#scope-and-honesty)** section
below before assuming any particular claim in the original report is
"done."

## Quick start

```sh
cargo test --workspace                             # 61 tests across 10 crates
cargo run -p raisa-runtime --example attention_head # the full compiler pipeline, end to end
cargo run -p raisa-runtime --example multi_tile_pipeline  # + routed across a 2-tile package
cargo run -p raisa-frontend --example attention_scores    # + Permission derived from real rustc
cargo run -p raisa-cli -- demo                      # the same pipeline via the raisactl CLI
```

The `attention_head` example compiles report Listing 1's `attention_scores`
kernel (`Q @ K^T`), runs it through every stage of the pipeline, and
prints the compiled RAISA program, each tensor's computed lifetime
interval, the numeric result, and a full instruction-by-instruction
execution trace. The `attention_scores` example (in `raisa-frontend`)
runs the same kernel but derives its `Permission` values by actually
compiling a real Rust signature with `rustc` and reading the result,
instead of a human typing `Exclusive`/`Shared` in by hand. `raisactl`
(run `cargo run -p raisa-cli -- help` for the full list) wraps the core
pipeline plus the Phase 1/2 stand-ins into a single command-line entry
point.

## Architecture

```
 Rust application
        │  writes Rust against the SDK
        ▼
 ┌──────────────────┐
 │  raisa-frontend   │  Compiles an ordinary Rust signature with the REAL
 │  (real rustc)     │  rustc, reads its MIR output, derives Permission
 └────────┬──────────┘  (Exclusive/Shared) instead of it being hand-typed.
          │ real, compiler-checked Permission values
          ▼
 ┌─────────────────┐
 │   raisa-core     │  SDK: Tensor, KernelBuilder — report Listing 1's
 │   (the "SDK")    │  developer-facing surface. KernelBuilder::compile()
 └────────┬─────────┘  drives everything below.
          │
          ▼
 ┌─────────────────┐
 │   raisa-ir       │  RAIR: a dataflow graph of tensor/photonic and
 │   ("RAIR")       │  non-linear ops. Graph::finalize() computes a
 └────────┬─────────┘  def-use lifetime interval per tensor.
          │
          ▼
 ┌─────────────────┐
 │ raisa-scheduler  │  Static scheduler (alloc::schedule): interval-graph
 │                  │  coloring assigns SRAM banks + photonic weight-bank
 │                  │  slots from lifetime intervals (Conjecture 5.1).
 │                  │  codegen::lower() emits a RAISA Program.
 └────────┬─────────┘
          │
          ▼
 ┌─────────────────┐
 │   raisa-isa      │  RAISA: the Instruction enum (all 6 report §5.1
 │   ("RAISA")      │  classes) and the Program container.
 └────────┬─────────┘
          │
          ▼
 ┌─────────────────┐      ┌──────────────────┐
 │  raisa-runtime   │─────▶│    raisa-sim     │  Machine: executes a
 │  Device<Machine> │      │  ("the chip")     │  Program, enforces
 │  agent contexts, │      └────────┬─────────┘  ownership/lifetime rules,
 │  KV-cache,       │               │            models the photonic
 │  tool calls      │               │            core's precision budget.
 └──────────────────┘               ▼
                           ┌──────────────────┐
                           │  Package / Rack   │  Phase 3/4: several Machine
                           │  (raisa-sim)      │  tiles/packages, fixed-latency
                           └──────────────────┘  RustyLink hops between them.

 raisa-characterization ──▶ feeds SchedulerConfig::photonic_quant_bits,
 (Phase 1 stand-in)          MachineConfig::adc_bits, and PHO.CALIBRATE
                              placement in a compiled Program.

 raisa-types::TileBudget ──▶ checked against SchedulerConfig by
 (Phase 2 stand-in)           raisa-scheduler::budget.

 raisa-cli (raisactl) ──▶ a CLI over all of the above (Phase 4 tooling).
```

Every arrow above is a real Rust dependency between real crates you can
build and test independently (`cargo test -p raisa-ir`, etc.) — this
diagram is not aspirational.

| Crate | Report section(s) | What it is |
|---|---|---|
| [`raisa-types`](crates/raisa-types) | §5.2 (Def. 5.1), Table 1 | Dependency-free vocabulary: `TensorCapability`, `Permission`, `Residency`, `LifetimeInterval`, `TileBudget`. |
| [`raisa-ir`](crates/raisa-ir) | §10.2 step 2 | RAIR: the dataflow graph `Graph` builder, plus lifetime-interval computation. |
| [`raisa-isa`](crates/raisa-isa) | §5.1 | RAISA: the `Instruction` enum and `Program` container. |
| [`raisa-scheduler`](crates/raisa-scheduler) | §5.3, §10.2 steps 3–4, Table 1 | Static SRAM/photonic-bank allocation (`alloc`), RAISA codegen (`codegen`), Table-1 budget validation (`budget`). |
| [`raisa-frontend`](crates/raisa-frontend) | §2.3, Def. 5.1 | Derives real `Permission`s by compiling an ordinary Rust signature with real `rustc` and reading its MIR output. |
| [`raisa-core`](crates/raisa-core) | Listing 1, §10.1 | The SDK: `Tensor`, `KernelBuilder`. What a kernel author writes against. |
| [`raisa-sim`](crates/raisa-sim) | §6, §7, §8, §9 | The RAISA instruction-set simulator: `Machine`, plus multi-tile `Package`/`Rack`. |
| [`raisa-runtime`](crates/raisa-runtime) | §7, §8, plan.md Interface D | `Device`: loads compiled kernels, manages agent contexts/KV-cache/tool calls, model partitioning. |
| [`raisa-characterization`](crates/raisa-characterization) | §6.3, §6.4, Open Problem 6.1 | Phase 1 stand-in: fits drift/precision models from (synthetic) samples, feeds compiler/sim configs. |
| [`raisa-cli`](crates/raisa-cli) | Phase 4 "developer tooling" | `raisactl`: a command-line entry point over the whole pipeline. |

## How to navigate this codebase

If you are new here, read in this order:

1. **[`plan.md`](plan.md)** — the project plan, including the
   classification of every report claim as existing technology, an
   engineering target, an implementation task, or an open research
   question. This tells you what this codebase is *supposed* to be a
   piece of.
2. **[`crates/raisa-types/src/lib.rs`](crates/raisa-types/src/lib.rs)** —
   five minutes here gives you the vocabulary (`TensorId`, `Permission`,
   `LifetimeInterval`, ...) that every other crate's doc comments assume.
3. **[`crates/raisa-runtime/examples/attention_head.rs`](crates/raisa-runtime/examples/attention_head.rs)**
   — run it (`cargo run -p raisa-runtime --example attention_head`) and
   read it top to bottom. It touches every crate in the pipeline in
   under 100 lines and prints its own intermediate state at each stage.
4. **[`crates/raisa-frontend/examples/attention_scores.rs`](crates/raisa-frontend/examples/attention_scores.rs)**
   — the same kernel, but its `Permission` values come from actually
   compiling a real Rust signature with `rustc` first. Shows exactly
   where the one remaining hand-typed gap in the pipeline was closed.
5. From there, each crate's top-of-file module doc comment (`//!` at the
   top of `src/lib.rs`) explains what that crate is, which report section
   it implements, and — where relevant — exactly what it *doesn't*
   implement and why. Every non-trivial function has a doc comment tying
   it back to a specific part of the report.
6. Tests live in a `#[cfg(test)] mod tests` block at the bottom of each
   `src/lib.rs` (idiomatic Rust). They double as executable examples of
   each crate's API — e.g. `raisa-scheduler`'s tests directly demonstrate
   Conjecture 5.1's bank-reuse claim on a concrete three-tensor graph.

## Scope

Per `plan.md`'s explicit instruction not to treat every report claim as
solved, here is exactly what this codebase does and does not do:

**What's real and fully implemented:**
- The whole compiler pipeline (SDK → RAIR → static scheduler → RAISA)
  runs on real Rust code today, with real tests, for straight-line
  (acyclic) kernels.
- The static scheduler's SRAM/photonic-bank allocator is a genuine
  interval-graph-coloring implementation, not a stub — see
  `raisa-scheduler`'s tests for a worked example of bank reuse.
- The simulator enforces ownership/lifetime rules for real: reading a
  killed or evicted tensor is a hard `Err`, not a comment.
- The simulator's photonic-core numeric model actually quantizes
  activations/weights and re-quantizes through a configurable-bit-width
  ADC pass, so a compiled kernel's result changes measurably with the
  configured precision (see `raisa-sim`'s
  `quantization_error_shrinks_as_bit_width_grows` test).

**What's a deliberate, documented stand-in:**
- **There is no real `rustc_codegen_raisa` backend that compiles a whole
  kernel body automatically.** `raisa-core`'s `KernelBuilder` is a builder
  API that produces the same downstream artifact (a finalized graph with
  lifetime intervals) a real `rustc` backend would, without forking
  `rustc` or hooking its unstable internals — a project on the order of
  months of dedicated compiler-engineering effort in its own right. See
  `raisa-core`'s module docs for the full reasoning.
  - **One specific piece of that gap is closed for real**, though:
    `KernelBuilder::input`'s `Permission` argument used to be something a
    kernel author had to type by hand, with nothing checking it.
    `raisa-frontend` now derives it by actually compiling an ordinary
    Rust function signature with the real, unmodified, stable `rustc`
    (`rustc --emit=mir` — no nightly, no unstable internal APIs) and
    reading whether the compiler treated each parameter as owned or
    borrowed. A genuinely invalid signature now produces a real compiler
    error. What's still a stand-in: this only covers a kernel's
    *signature*, not its body (the actual `matmul_transposed(...)` calls
    are still built via `KernelBuilder`'s explicit method calls, same as
    before), and a `Shared` permission's exact fraction (`π < 1`) is
    still a placeholder, since ordinary Rust's borrow checker doesn't
    count borrows numerically. See `raisa-frontend`'s module docs for the
    full account of what this does and doesn't claim.
- **Lifetime intervals are computed structurally from the graph's
  def-use chains**, not read out of a real borrow checker. For
  straight-line code (all this workspace builds today) this produces the
  same information content a real lifetime analysis would; it says
  nothing about correctness for code a real borrow checker would reject.
- **The photonic noise model is an engineering approximation**, not a
  physically validated one (report §6.3's precision targets, and Open
  Problem 6.1's thermal-drift question, are both explicitly unmeasured in
  the report itself).
- **`NL.ROPE`'s implementation is a simplified placeholder**, not a
  faithful RoPE — it exists to exercise the instruction path and confirm
  shape preservation, not to be numerically correct against a real
  rotary-embedding schedule.

**What Phases 1–4 mean in this codebase** (there is no fab access here,
so none of this is fabrication — see `plan.md` §14 for the phase-by-phase
status):
- **Phase 1** (`raisa-characterization`): `DriftModel`/`PrecisionModel`
  are fit from `fixtures::synthetic_drift_samples()` /
  `synthetic_precision_samples()` — **explicitly synthetic, made-up data**,
  not measurements from any physical device. What's real is the fitting →
  calibration-cadence → `PHO.CALIBRATE`-insertion → config-feedback
  pipeline itself; swap the fixtures for a real test chip's log and
  nothing downstream needs to change.
- **Phase 2** (`raisa_types::TileBudget`, `raisa_scheduler::budget`):
  report Table 1's numbers encoded as data and checked against, not a
  fabricated/validated tile. `photonic_weight_slots` on `TileBudget` is
  flagged in its own doc comment as this workspace's own assumption, since
  Table 1 doesn't give an explicit slot count.
- **Phase 3/4** (`raisa_sim::Package`/`Rack`): several simulated `Machine`
  tiles/packages connected by a fixed-latency hop, matching report §9's
  "no dynamic routing" requirement — not real photonic-interposer or
  fiber integration, since there is nothing physical to integrate.
- **Phase 4 tooling** (`raisa-cli`, `Device::round_robin_tool_calls`,
  `raisa_runtime::partition`, `Machine::summary`): real, if intentionally
  minimal — a CLI, model-layer partitioning, multi-context scheduling, and
  telemetry counters, none of it requiring hardware to exist.

**What's out of scope entirely (and tracked in `plan.md` as such):**
- Real silicon, real optics, real thermal characterization — the actual
  fabrication and measurement work every "software stand-in" above is
  explicitly *not* a substitute for.
- **Open Problem 5.1**: recurrent/autoregressive-decode scheduling (a
  growing KV-cache). `raisa-ir::Graph` only ever builds acyclic,
  straight-line kernels, and `raisa-scheduler` is only validated for that
  case. See `plan.md` §8 and §13.
- Formal verification of the codegen pipeline (report §10.2 step 5).

If you're looking for the list of open research questions this codebase
deliberately does *not* resolve, see `plan.md` §13, "Unknowns That Must
Never Be Treated as Finished Requirements."

## Development

```sh
cargo build --workspace          # build every crate
cargo test --workspace           # run all unit + doc tests (61 today)
cargo clippy --workspace --all-targets   # lint
cargo run -p raisa-runtime --example attention_head       # run the compiler-pipeline demo
cargo run -p raisa-runtime --example multi_tile_pipeline  # + routed across a 2-tile package
cargo run -p raisa-frontend --example attention_scores    # + Permission derived from real rustc
cargo run -p raisa-cli -- demo|budget|characterize         # the CLI over all of the above
```

`raisa-frontend`'s tests and example shell out to `rustc` directly, so
they require a working `rustc` on `PATH` — true for any machine that can
already build this workspace.

Each crate can also be built/tested in isolation with `-p <crate-name>`,
which is usually faster while iterating on one part of the pipeline.

There is no `unsafe` anywhere in this workspace, and none is needed.
