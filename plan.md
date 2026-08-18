# RustyAIChip — Project Plan

Source: Tilil Engineering Group, *RustyAIChip: A Rust-Native, Deterministic-Dataflow,
Partly-Photonic Accelerator Architecture for Agentic AI Workloads*, TR-TEG-2026-RAC-001
(August 2026), plus PM planning brief.

This document turns the technical report into a working plan. It is organized so that
**every requirement is classified**, dependencies between hardware and software are explicit,
and unproven claims are never silently treated as done deals.

---

## 1. What RustyAIChip Is

RustyAIChip is a proposed accelerator for **low-batch, low-latency agentic AI inference**
(LLM decode, tool-calling, long-lived multi-step reasoning), not a fabricated product today.
It fuses three lineages:

1. **Rust's ownership/borrowing/lifetime discipline**, pushed into hardware as a tagged-memory
   model (extends the earlier "Rusty Chip" report, TR-TEG-2026-RC-001).
2. **Deterministic, compiler-scheduled dataflow execution** (Groq LPU lineage) — no caches, no
   speculation, no out-of-order issue; the compiler resolves all timing/routing/memory ahead of time.
3. **A photonic tensor core** for dense matmul (MZI mesh + WDM microring weight banks), with
   electronics reserved for control flow, non-linearities, ownership enforcement, and agent
   orchestration.

The chip is programmed **exclusively in Rust** — no CUDA, no PTX, no separate kernel DSL — via
a restricted `#![no_std] #![forbid(unsafe_code)]` dialect ("Rust/AI") lowered through a custom
`rustc` backend (`rustc_codegen_raisa`) to RAIR (IR) and then RAISA (machine code).

**Framing for the whole project:** RustyAIChip is three interdependent products built at once —
(1) a computer architecture, (2) a Rust compiler/SDK/runtime platform, (3) a physical
electronic-photonic chip. None is independently useful; the job is managing the **contracts
between them** and keeping proven fact separate from conjecture.

---

## 2. Requirement Classification Legend

Every item below is tagged with one of:

- **EXIST** — existing technology/tooling we reuse as-is (Rust, rustc, silicon photonics, etc.)
- **ENG** — engineering requirement/target, achievable with known techniques but unbuilt
- **TASK** — concrete implementation task for our team
- **RESEARCH** — open research question needing experiments before it can be scoped as an ENG/TASK
- **CONJECTURE** — a specific claim in the report asserted but not proven
- **OPEN** — an explicitly flagged open problem in the report
- **DEP** — cross-team dependency / blocking relationship
- **IFACE** — an interface contract that must be jointly specified by two teams

---

## 3. Existing Technology We Build On (EXIST)

- Rust language, `rustc`, Cargo, crate ecosystem
- Rust ownership/borrow-checker/lifetime inference (used **unmodified** as a front end)
- RustBelt/Iris formal semantics of Rust (referenced, not re-derived)
- Silicon photonics fabrication practice (MZI meshes, microring resonators, Ge photodetectors,
  external comb lasers, 2.5D interposer packaging à la CoWoS)
- RV64I-derived scalar ISA encoding (reused to reduce toolchain risk)

We are **not** writing a new language, not writing a new Rust compiler, not inventing photonic
device physics from scratch.

---

## 4. System Architecture (End-to-End Pipeline)

```
Rust application
      │  writes Rust
      ▼
RustyAIChip SDK (raisa-core / raisa-runtime / raisa-types / raisa-model crates)
      │  Tensor types, #[raisa_kernel] attributes, agent/tool-call APIs
      ▼
rustc  (unmodified front end: parse, type-check, borrow-check, lifetime infer)
      ▼
rustc_codegen_raisa  (custom backend, TASK)
      ▼
RAIR — RustyAI Intermediate Representation (dataflow graph, tensor ops + lifetime intervals)
      ▼
Static Scheduler  (interval-graph coloring → SRAM bank / photonic weight-bank / pulse-accurate
                    time-slot assignment; emits a schedule ROM)
      ▼
RAISA machine code (scalar RISC instrs + photonic/dataflow configuration streams)
      ▼
RustyAIChip Hardware
  ├─ RustCores (in-order, 5-stage, scalar/control)
  ├─ Ownership-tagged SRAM banks
  ├─ Ownership/Lifetime MMU
  ├─ Photonic Tensor Core (MZI mesh + WDM microring weight banks)
  ├─ Non-linear/Norm/Softmax unit (fixed-function, table-programmable)
  ├─ Static Dataflow Scheduler hardware (executes the schedule ROM)
  └─ RustyLink (optical, deterministic-latency chip-to-chip/rack interconnect)
```

Single-tile engineering target (illustrative, ENG — not fabricated):
4 RustCores/tile · 24 MiB ownership-tagged SRAM/tile · 64×64 MZI mesh, 32 WDM channels ·
16 tiles/die · 4 dies/package.

---

## 5. Software Scope (Our Team's Primary Ownership)

### 5.1 SDK (TASK)
Rust crates exposing: `Tensor<'a, T, Shape>` with statically-known shapes, `#[raisa_kernel(photonic)]`
/ `#[raisa_kernel(scalar)]` attributes, tensor ops (`matmul_transposed`, etc.), agent-context API
(`CTX.*`), KV-cache API (`CTX.KV_PIN` / `CTX.KV_EVICT`), tool-call API (`TOOLCALL.ISSUE/AWAIT`),
capability/lifetime abstractions, docs, examples, model-integration APIs. Exact crate boundaries
(`raisa-core`, `raisa-runtime`, `raisa-types`, `raisa-model`) are a design task, not fixed yet.

Constraints inherited from the ISA: `no_std`, `forbid(unsafe_code)`, no dynamic allocation in
hot path, no unbounded recursion, statically-known tensor shapes.

### 5.2 Compiler backend `rustc_codegen_raisa` (TASK, IFACE with hardware ISA)
MIR → RAIR lowering. Must understand every RAISA instruction class (§7 below). This is a
**joint spec with hardware** — RAISA semantics cannot be finalized by software alone.

### 5.3 RAIR (TASK)
Dataflow-graph IR: nodes = RAISA tensor/photonic ops, edges = borrow-checker-derived lifetime
intervals. Purely internal; not user-facing, not final machine code.

### 5.4 Static Scheduler (TASK, contains CONJECTURE/OPEN dependencies — see §8)
Assigns: SRAM bank + time window per tensor tile; photonic weight-bank slot + load/calibrate
timing; pulse-accurate execution time-slots; RustyLink communication timing; agent-context
PTC time-slice allocation. Output: schedule ROM.

### 5.5 RAISA Codegen (TASK)
Emits final scalar RISC instructions + photonic/dataflow configuration streams.

### 5.6 Runtime (TASK, boundary with compiler TBD)
Device init, program/weight loading, agent-context lifecycle, KV-cache management, tool-call
dispatch, chip-to-chip communication, diagnostics/telemetry, error handling. Division of labor
between "what the compiler statically resolves" vs. "what the runtime does dynamically" needs
explicit design (the whole architecture's thesis is to minimize the runtime's job, but agent
orchestration off the hot path still needs one — see §10.2/no-std `alloc` carve-out).

### 5.7 RAISA Instruction-Set Simulator (TASK — Phase 0 priority)
Software-only model of: RustCore execution, SRAM, ownership/lifetime tags, tensor capabilities,
photonic ops with precision/noise **approximations**, scheduling, RustyLink, agent contexts,
KV-cache, tool-call yielding. This is the critical enabler for software work to proceed without
physical silicon — highest near-term priority.

### 5.8 Model/Compiler Tooling (TASK)
Transformer operator support (attention, MLP, norm, positional encoding), quantization, weight
loading, KV-cache management, model partitioning across tiles/packages, benchmarking harness.

### 5.9 Developer Tooling (TASK, lower priority)
CLI, diagnostics, profiler/schedule visualizer, memory/photonic-utilization visualization,
optional IDE (e.g. VS Code) extension sitting on top of the SDK — not a new front end.

---

## 6. Hardware Scope (Not Our Team's Implementation, But Contracts We Depend On)

- **Electronic:** RustCores, SRAM, ownership/lifetime MMU, static-scheduler hardware,
  non-linear/norm/softmax unit, ADC/DAC interfaces, power/thermal management. (ENG)
- **Photonic:** 64×64 MZI mesh (Reck/Clements-style universal unitary decomposition), microring
  WDM weight banks (32 channels, ~100 GHz ITU grid), EOMs (25–50 Gbaud target), Ge photodetectors
  + TIAs, ADC readout, external/co-packaged comb laser (no on-die laser gen-1). (ENG, precision
  claims are CONJECTURE — see §9)
- **Packaging/Fab:** electronic die (target 4nm-class logic) and photonic die kept **separate**
  (process mismatch), integrated via passive silicon interposer (CoWoS-style) carrying both
  electrical and optical routing; active thermal stabilization co-located with each weight bank
  (microrings are drift-sensitive). (ENG)
- **RustyLink:** optical, fixed compiler-known latency per hop, no dynamic routing/congestion
  backoff in the hot path; carries ownership-tagged tensor capabilities across hops so tags
  survive chip-to-chip transit. (ENG, IFACE with compiler for latency modeling)

---

## 7. RAISA Instruction Classes (IFACE — joint hardware/compiler spec, TASK to formalize)

1. **Ownership/Lifetime** (inherited from Rusty Chip): `OWN.ACQUIRE`, `OWN.RELEASE`,
   `BORROW.SHARED`, `BORROW.MUT`, `LFT.BEGIN`, `LFT.END`, `KILL`
2. **Scalar/control**: RV64I-derived integer ISA
3. **Static dataflow**: `SCHEDULE.EMIT`, `PULSE.WAIT`, `TILE.ROUTE` — configure the schedule ROM
   at compile/load time; `PULSE.WAIT`'s runtime effect is a counter compare, not arbitration
4. **Tensor/photonic**: `PHO.LOAD_WEIGHTS`, `PHO.MATMUL`, `PHO.DRAIN`, `PHO.CALIBRATE`
5. **Non-linear**: `NL.SOFTMAX`, `NL.LAYERNORM`, `NL.GELU`, `NL.RMSNORM`, `NL.ROPE`
6. **Agentic-context** (new to RustyAIChip): `CTX.SPAWN`, `CTX.SNAPSHOT`, `CTX.KV_PIN`,
   `CTX.KV_EVICT`, `TOOLCALL.ISSUE`, `TOOLCALL.AWAIT`

Core data type: **Tensor Capability** `τ = (addr, shape, owner, κ, π)` — physical location,
static shape, owner (RustCore/PTC id), lifetime token κ, fractional permission π ∈ {1} ∪ (0,1)
(exclusive vs. shared-read-only, per Marshall & Orchard's fractional-uniqueness model). All
tensor instructions take capabilities, not raw addresses; MMU rejects expired/insufficient
capabilities at compile time (static error), not as a runtime fault.

---

## 8. Central Research Bet: Lifetimes → Scheduling (CONJECTURE / OPEN — do not treat as solved)

**Conjecture 5.1** (report): borrow-checker-derived lifetime intervals for tensor capabilities
within one compiled kernel region form a valid interval graph whose minimum coloring gives a
feasible static SRAM/photonic-weight-bank allocation — i.e., Rust's existing (unmodified)
lifetime analysis is sufficient to drive the scheduler for the **acyclic** portion of a kernel
graph.

This is explicitly *not proven*. It additionally requires schedule-**optimality**
(or near-optimality) w.r.t. SRAM capacity — a property the borrow checker was never designed to
guarantee. Must be validated empirically against real kernel graphs before being load-bearing
for the scheduler.

**Open Problem 5.1** (report): extend this to the **recurrent** case — autoregressive decode,
where the KV-cache grows one token per step across an a priori unbounded (but compile-time
context-window-bounded) number of steps. Proposed approach: treat the per-step kernel as a
fixed dataflow template parameterized by a runtime-resolved but statically bounded loop trip
count, with lifetime intervals computed *modulo the recurrence*. **This is unsolved and is the
single most important open problem for making decode-time agentic inference actually work on
this architecture.**

**Planning implication:** the static scheduler's design (§5.4) must proceed on two tracks —
(a) a heuristic fallback scheduler that does *not* depend on Conjecture 5.1 holding, so Phase 0
software isn't blocked, and (b) a research workstream validating/falsifying the conjecture on
real kernel graphs, feeding back into (a).

---

## 9. Photonic Precision & Noise Budget (ENG target, CONJECTURE until measured)

Not FP32-equivalent in the optical domain. Target profile:

| Stage | Target precision | Note |
|---|---|---|
| Activation encoding (DAC→EOM) | 6–8 bit | dominant SNR limiter |
| Weight encoding (ring detuning) | 6–8 bit | thermal drift → periodic recal needed |
| Optical accumulation | analog | shot-noise + crosstalk limited |
| ADC readout | 8–10 bit | followed by electronic re-quantization |
| Post-electronic accumulation | FP16/BF16 | full-precision partial-sum accumulation, electronic |

Best understood as a very-low-bit analog GEMM engine whose output is immediately re-quantized
and accumulated at higher precision electronically — analogous to INT8/INT4/MX quantization
schemes already used in electronic accelerators. **Training is explicitly a secondary target**
in this generation (needs higher-precision gradient accumulation); primary target is inference,
specifically agentic decode.

`PHO.CALIBRATE` scheduling is meant to be static (compiler-inserted on a schedule derived from
characterized thermal drift), consistent with determinism-over-speculation — but this requires
**Open Problem 6.1**: characterizing actual thermal/aging drift time-constant of a microring
weight bank under sustained load, on fabricated test structures, before a provably-safe
(never-stale-beyond-ε) calibration schedule can be derived.

---

## 10. Memory & Ownership Model (ENG/TASK)

- **No HBM/DRAM in the hot path** — SRAM-only, following LPU philosophy. Models exceeding one
  package's aggregate SRAM are sharded across a rack via RustyLink (compiler statically
  partitions layers/experts across packages).
- **Deallocation as kill effect**: explicit `KILL` invalidates all owner/lifetime tags for a
  region — makes stale-tensor reuse (the accelerator analogue of use-after-free, e.g. reading a
  half-evicted KV-cache page) physically inexpressible, not merely runtime-checked.
- **Bank-level, not page-level, granularity**: tiles matched to the PTC's native 64×64×32 shape.
- **No dynamic allocator in the hot path**: all hot-path buffers allocated by the static
  scheduler at compile time; a `#[cold]`-annotated dynamic-allocation path exists only for
  agent-orchestration bookkeeping on scalar RustCores, off the timing-critical region.

---

## 11. Agentic Runtime Primitives (TASK, builds on §7 ISA)

- `CTX.SPAWN` / `CTX.SNAPSHOT` — allocate/checkpoint an agent context's KV-cache + scratch
  tensors as one ownership-tagged region; enables cheap fork/rollback for tree-of-thought /
  best-of-N search *without copying weights* (weights held as shared read-only, π<1, photonic
  weight-bank capabilities across all contexts).
- `CTX.KV_PIN` / `CTX.KV_EVICT` — pin/evict a context's KV-cache pages between SRAM and (for
  idle contexts awaiting a tool) off-chip storage over RustyLink; eviction always goes through
  the `KILL`-tagged path so stale re-fetch is statically rejected.
- `TOOLCALL.ISSUE` / `TOOLCALL.AWAIT` — hardware-recognized yield point: a kernel suspends
  (releasing its PTC time-slice back to the static scheduler for other concurrent contexts)
  while a tool call is in flight, resuming deterministically when the result (an ownership-tagged
  capability) arrives. Intentionally mirrors Rust's async/await, but the "executor" is the
  static scheduler, not a software runtime — all time-slices are **pre-allocated**, not
  runtime-arbitrated.

---

## 12. Interfaces Between Teams (IFACE contracts — must be explicitly owned/versioned)

| # | Interface | Question it answers | Owner(s) |
|---|---|---|---|
| A | SDK ↔ Compiler | How does Rust code express a RustyAIChip computation? | Software |
| B | Compiler ↔ Hardware ISA | What instructions does the compiler emit, and what does hardware guarantee they mean? | Joint — RAISA spec |
| C | Scheduler ↔ Hardware | What can hardware execute, under what timing/resource constraints? | Joint — SRAM/photonic/pulse/comm model |
| D | Runtime ↔ Hardware | How does software actually control a chip? | Joint — device API |
| E | Photonics ↔ Compiler | What operations/precision can the photonic core actually guarantee? | Hardware validates, Compiler consumes |

Interface E is the most schedule-risky: it depends on unbuilt experimental hardware results
(§9), and the compiler's precision-handling code cannot be finalized until it's characterized.

**Interface A update:** the codebase's original SDK (`raisa-core::KernelBuilder`) required a
kernel author to hand-type each tensor's ownership permission (Exclusive/Shared), with nothing
checking it — a real weakness flagged during project review, since it silently reintroduced the
"trust the human, don't verify" failure mode the whole architecture exists to eliminate. This is
now closed for the permission-typing piece specifically: `raisa-frontend` compiles an ordinary
Rust function signature with the real, unmodified, stable `rustc` (via `rustc --emit=mir` — no
nightly, no unstable internal APIs) and derives Exclusive/Shared from whether the real compiler
treated each parameter as owned or borrowed, catching genuinely invalid signatures as real
compile errors. This does **not** close the larger Interface A gap — a full `rustc_codegen_raisa`
backend that also compiles a kernel's *body* automatically remains unimplemented, for the reasons
in `raisa-core`'s module docs — but it removes the single most consequential hand-typed,
unverified input from the pipeline. See `raisa-frontend`'s module docs and README's "Scope and
honesty" section for the full account.

---

## 13. Unknowns That Must Never Be Treated as Finished Requirements

1. **Lifetime scheduling** (Conjecture 5.1) — can Rust lifetimes actually drive efficient SRAM
   allocation? *Status: conjecture, needs validation.*
2. **Recurrent scheduling** (Open Problem 5.1) — can static scheduling handle autoregressive
   decode / growing KV-cache? *Status: open problem.*
3. **Photonic precision** — can the 6–8/8–10 bit budget actually be hit? *Status: engineering
   hypothesis.*
4. **Thermal drift** (Open Problem 6.1) — microring drift rate under sustained load. *Status:
   unknown, needs test chip.*
5. **Calibration cadence** — derived from #4, currently unknown.
6. **Optical loss budget** — does the 64×64 mesh + interposer + fiber stay within laser
   power/photodetector sensitivity budget? *Status: engineering conjecture, needs test-chip
   validation.*
7. **Backend formal correctness** — does "borrow checker accepted this program" ⇒ "emitted
   hardware schedule is race-/use-after-kill-free" all the way to RAISA? *Status: future work,
   not attempted.*
8. **Performance claims** (Conjecture 12.1: comparable-or-better decode latency/variance vs.
   electronic dataflow accelerators, lower energy/MAC) — *Status: engineering projection, not
   measured; explicitly no claimed advantage for training or large-batch prefill.*

Any planning document, roadmap slide, or task ticket that treats these as settled should be
corrected on sight.

---

## 14. Roadmap / Phases

### Phase 0 — Software architecture + simulation (current focus)
- SDK prototype: Tensor types, kernel attributes
- `rustc` integration + initial `rustc_codegen_raisa`
- RAIR definition
- Initial static scheduler (heuristic track, not dependent on Conjecture 5.1)
- RAISA specification (joint with hardware)
- **RAISA instruction-set simulator** (software-only) — top priority, unblocks all downstream
  software work pre-silicon
- Runtime prototype
- Test framework
- Hardware side: define ISA/memory/timing requirements, photonic interfaces, test-chip specs

**Exit criterion:** a Rust program flows end-to-end through compiler → RAIR → scheduler →
RAISA → simulator and produces a correct result.

**Status: implemented.** The full `raisa-types` → `raisa-ir` → `raisa-scheduler` → `raisa-isa`
→ `raisa-sim` → `raisa-runtime` pipeline exists, is tested, and the exit criterion is runnable
today (`cargo run -p raisa-runtime --example attention_head`). See the root README for the
crate-by-crate map and its "Scope and honesty" section for exactly what is and isn't real
(no real `rustc_codegen_raisa` backend; lifetime intervals are structurally derived, not read
from a real borrow checker).

### Phase 1 — Photonic test structures
Small-scale MZI mesh + microring weight-bank test chips validate precision/noise budget (§9)
and begin resolving the thermal-drift open problem (§9/Open Problem 6.1). Software builds
matching simulator models fed by these measurements.

**Status: software stand-in implemented (`raisa-characterization`).** There is no fab access
in this project, so nothing here is a real measurement campaign. What exists is the *analysis
pipeline* such a campaign's data would flow through: `DriftModel`/`PrecisionModel` fit from
sample data, `insert_calibration()` statically placing `PHO.CALIBRATE` from the fitted model
(directly targeting Open Problem 6.1), and `recommended_scheduler_config()`/
`recommended_machine_config()` closing the loop into the compiler/simulator. The sample data
itself (`raisa_characterization::fixtures`) is explicitly synthetic — swapping in a real test
chip's measurement log requires no change downstream of where the samples come from.

### Phase 2 — Electronic tile
RustCores, ownership MMU, static-scheduler hardware, non-linear unit fabricated/validated
independently (reuses Rusty Chip MMU lineage). Software runs against electronic
prototype/simulator.

**Status: software stand-in implemented (`raisa_types::TileBudget` + `raisa_scheduler::budget`).**
No tile is fabricated here; `TileBudget` encodes report Table 1's illustrative resource target
as data, and `budget::validate_config`/`budget::validate_tensor_sizes` check a scheduler
configuration and its compiled tensors against it, so "does this kernel fit the target tile"
has a concrete, checkable answer.

### Phase 3 — Integrated package
Electronic die + photonic die + interposer + laser integrated. Validates photonic + electronic
computation together, compiler-generated instructions, static scheduling, SRAM, ownership,
RustyLink single-hop, thermal behavior.

**Status: software stand-in implemented (`raisa_sim::Package`).** Models the one part of this
phase that's a software question: does an ownership-tagged tensor survive a fixed-latency
RustyLink hop between two independently-simulated tiles, with the MMU re-validating on arrival?
See `cargo run -p raisa-runtime --example multi_tile_pipeline` for the compiler's own output
routed across a two-tile package end to end.

### Phase 4 — Rack-scale system
Multi-package interconnect; production compiler/SDK/runtime; agent framework; KV-cache
management at scale; model partitioning; monitoring; developer tooling; formal-verification
programme initiated. Benchmark against target workloads.

**Status: partially implemented in software.** `raisa_sim::Rack` (multi-package interconnect,
fiber-latency hop distinct from `Package`'s intra-package hop), `raisa_runtime::partition`
(round-robin / least-loaded layer-to-package assignment), `Device::round_robin_tool_calls`
(multiple agent contexts sharing one device), `Machine::summary()` (monitoring/telemetry), and
`raisactl` (a CLI entry point, `raisa-cli`) all exist. Formal verification (report §10.2 step 5)
remains explicit future work — not attempted anywhere in this codebase.

### Dependency shape (not a straight line)
```
ARCHITECTURE
    ├── ISA design ──────────────► SDK design ─► Compiler ─► RAIR ─► Scheduler ─► Simulator
    └── Hardware research (photonic precision, thermal drift, optical loss, timing)
                                                                          │
                                                                          ▼
                                                              feeds Simulator's hardware models
                                                                          │
                                                                          ▼
                                                        Software validation ─► Silicon testing
                                                                          │
                                                                          ▼
                                                        Hardware results ─► update compiler/models
                                                                          │
                                                                          ▼
                                                                  Integrated chip
```

---

## 15. Definition of Done

Not "the compiler compiles." Done means the full chain works and demonstrates, end to end:
correctness, memory safety, deterministic execution, acceptable latency and latency *variance*,
acceptable energy/MAC, validated photonic precision, a reliable calibration cadence, reliable
multi-chip communication, and a usable developer experience — on a real agent workload running
through SDK → rustc → `rustc_codegen_raisa` → RAIR → scheduler → RAISA → real hardware →
photonic computation → agent runtime → correct result.

---


## 17. Immediate Next Actions

*(Last refreshed against the actual codebase; see §14 for the full phase-by-phase status.)*

**Closed since this list was first written:**

1. ~~Stand up the RAISA instruction-set simulator skeleton~~ — **done**: `raisa-sim`, fully
   implemented and tested (`Machine`, plus multi-tile `Package`/`Rack`).
2. ~~Draft the RAISA ISA spec v0~~ — **done**: `raisa-isa` implements all 6 instruction classes
   from §7.
3. ~~Scope an experiment to test Conjecture 5.1 on representative kernel graphs~~ — **done**:
   `raisa-scheduler`'s tests exercise interval-graph-coloring bank reuse on an attention
   `QK^T`-shaped graph; see `raisa-scheduler`'s `schedule_reuses_banks_for_non_overlapping_lifetimes`
   test.

**Still open:**

4. **Build `raisa-model`.** `raisa-core`/`raisa-runtime`/`raisa-types` (the SDK crate boundaries)
   exist and are stable, but the fourth crate this item named — a real transformer-operator /
   quantization / weight-loading / model-partitioning-in-practice library (§5.8) — was never
   built. Kernels today are hand-assembled one op at a time via `KernelBuilder`; there is no
   "load a real model and compile its layers" path yet.
5. **Commission Phase 1 photonic test-structure specs.** Still not done, and cannot be done from
   this codebase — it requires real people and a real fab/lab. `raisa-characterization` (built
   later, see §14) is a software stand-in for the *analysis pipeline* a real measurement campaign's
   data would flow through; it is explicitly not a substitute for commissioning the campaign
   itself.

**New, added as the codebase grew past what this list originally covered:**

6. **Decide whether to pursue a real `rustc_codegen_raisa` backend.** `raisa-frontend` (see §12's
   "Interface A update") closed the specific, previously-flagged weakness where a kernel author
   had to hand-type each tensor's ownership permission with nothing checking it — it derives that
   from real, compiler-checked Rust signatures instead. It deliberately does not attempt the full
   backend (compiling an entire kernel *body* automatically, hooked into `rustc`'s unstable
   internals) — that remains a real, scoped, but substantial follow-on decision for the team to
   make explicitly, not something to assume is either "still needed" or "no longer needed."
7. **Start the formal verification workstream** (report §10.2 step 5) — explicitly out of scope
   everywhere in this codebase and not attempted anywhere. No longer blocked by anything else on
   this list; it can start independently.
