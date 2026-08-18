//! `raisa-sim` — the RAISA instruction-set simulator.
//!
//! This is the Phase 0 deliverable plan.md calls out as the highest-
//! leverage piece of software infrastructure: "This allows the software
//! team to test [the whole pipeline] without having physical hardware."
//! [`Machine`] executes a `raisa_isa::Program` instruction by instruction
//! and models, in software, the parts of a RustyAIChip tile every other
//! crate's correctness depends on:
//!
//! - **Ownership/lifetime enforcement.** Every tensor tracked by
//!   [`Machine`] has an alive/dead flag. `KILL` (and `CTX.KV_EVICT`, which
//!   report §8 says "always [goes] through the KILL-tagged path") clears
//!   it; any later instruction that reads a dead tensor fails with
//!   [`SimError::UseAfterKill`] instead of silently returning garbage —
//!   the simulated version of report §5.2's "physically inexpressible"
//!   guarantee.
//! - **The photonic tensor core's mixed-signal pipeline** (report §6,
//!   Table 2): `PHO.LOAD_WEIGHTS` and `PHO.MATMUL` quantize their operands
//!   through [`numerics::quantize_dequantize`] before the (otherwise
//!   exact) matrix multiply, and `PHO.DRAIN` re-quantizes through a
//!   separate ADC-bit-width pass, so a compiled kernel's *numeric* result
//!   already reflects the precision budget the report targets rather than
//!   silently computing in full `f32` throughout.
//! - **Agentic runtime primitives** (report §8): `CTX.SPAWN`/`SNAPSHOT`,
//!   `CTX.KV_PIN`/`KV_EVICT`, and `TOOLCALL.ISSUE`/`AWAIT` are modeled as
//!   bookkeeping over a small per-context state machine, with every
//!   transition written to [`Machine::trace`] so a caller (or a test) can
//!   see the same "context yields its PTC time-slice" story report Remark
//!   8.1 describes.
//!
//! What this simulator does **not** model: real optical physics, real
//! thermal drift, real RustyLink congestion (there is none, by design —
//! report §9), or multiple tiles/packages. It is a functional and
//! ownership-safety model, not a physical or performance model — see
//! plan.md §13 for the list of hardware claims that remain unvalidated.

pub mod numerics;
pub mod package;

pub use package::{Package, Rack};

use numerics::XorShift64;
use raisa_isa::{CtxId, Instruction, Program, ToolCallId};
use raisa_types::{Shape, SlotId, TensorId};
use std::collections::{HashMap, HashSet};
use std::fmt;

/// Errors the simulator can raise while executing a program. Every variant
/// corresponds to a rule the report says a real hardware MMU or scheduler
/// would enforce statically or via a hardware fault; here they surface as
/// an `Err` from [`Machine::run`].
#[derive(Debug, Clone, PartialEq)]
pub enum SimError {
    /// A tensor was read (as a matmul/non-linear operand, or by the
    /// caller after the program finished) after it was killed, evicted, or
    /// before it was ever acquired. The accelerator-domain analogue of
    /// use-after-free (report §7).
    UseAfterKill(TensorId),
    /// A tensor was read but no data was ever loaded for it — either a
    /// promised kernel input was never supplied to [`Machine::run`], or an
    /// internal bug produced a dangling reference.
    MissingData(TensorId),
    /// `PHO.MATMUL` referenced a weight-bank slot that has no
    /// `PHO.LOAD_WEIGHTS` result in it.
    PhotonicBankEmpty(SlotId),
    /// `PHO.DRAIN` was issued for a tensor with no matching `PHO.MATMUL`
    /// accumulator pending.
    NothingToDrain(TensorId),
    /// A shape was missing from the program's metadata, or a non-linear
    /// op's operand shape was not rank-2 (the only rank this simplified
    /// simulator's numeric kernels support).
    ShapeError(String),
    /// `CTX.SPAWN`/`CTX.SNAPSHOT` targeted a context id already in use.
    ContextAlreadyExists(CtxId),
    /// An instruction referenced a context id that was never spawned.
    UnknownContext(CtxId),
    /// `TOOLCALL.AWAIT` referenced a call that was never issued (or was
    /// already awaited) on that context.
    ToolcallNotIssued { ctx: CtxId, call: ToolCallId },
}

impl fmt::Display for SimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SimError::UseAfterKill(t) => write!(f, "use of {t} after it was killed/evicted (or before it was ever acquired)"),
            SimError::MissingData(t) => write!(f, "no data present for {t}"),
            SimError::PhotonicBankEmpty(slot) => write!(f, "photonic weight-bank slot {} has no weights loaded", slot.0),
            SimError::NothingToDrain(t) => write!(f, "PHO.DRAIN({t}) with no pending PHO.MATMUL accumulator"),
            SimError::ShapeError(msg) => write!(f, "shape error: {msg}"),
            SimError::ContextAlreadyExists(ctx) => write!(f, "context {ctx} already exists"),
            SimError::UnknownContext(ctx) => write!(f, "unknown context {ctx}"),
            SimError::ToolcallNotIssued { ctx, call } => {
                write!(f, "{call} was never issued (or already awaited) on {ctx}")
            }
        }
    }
}

impl std::error::Error for SimError {}

/// Tunable knobs for the simulated tile. Defaults match the engineering
/// targets in report §6.3 / Table 2.
#[derive(Debug, Clone, Copy)]
pub struct MachineConfig {
    /// Bit width used to quantize the ADC readout in `PHO.DRAIN` (report
    /// target: 8-10 bit).
    pub adc_bits: u8,
    /// Seed for the deterministic noise model, so two runs of the same
    /// program produce identical (if not physically accurate) results.
    pub prng_seed: u64,
}

impl Default for MachineConfig {
    fn default() -> Self {
        MachineConfig {
            adc_bits: 9,
            prng_seed: 0xC0FFEE,
        }
    }
}

/// Instruction/resource counters for one [`Machine`], as of whenever
/// [`Machine::summary`] was called. See that method's docs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MachineSummary {
    pub cycles: u64,
    pub photonic_matmuls: u64,
    pub weight_loads: u64,
    pub calibrations: u64,
    pub nonlinear_ops: u64,
    pub tensors_killed: u64,
    pub tool_calls_issued: u64,
    pub tiles_routed_over: u64,
}

/// Per-agent-context bookkeeping (report §8).
#[derive(Debug, Clone, Default)]
struct ContextState {
    kv_pinned: HashSet<TensorId>,
    kv_evicted: HashSet<TensorId>,
    awaiting_calls: HashSet<ToolCallId>,
}

/// A simulated RustyAIChip tile.
pub struct Machine {
    config: MachineConfig,
    /// Electronic-domain value of every live tensor, as a flat row-major
    /// `f32` buffer.
    data: HashMap<TensorId, Vec<f32>>,
    /// Whether each tensor id currently holds a valid (acquired,
    /// not-yet-killed) ownership tag.
    alive: HashMap<TensorId, bool>,
    /// `PHO.LOAD_WEIGHTS` results: which tensor is loaded into each slot,
    /// its (quantized) data, and the bit width it was quantized at.
    weight_banks: HashMap<SlotId, (TensorId, Vec<f32>, u8)>,
    /// How many times each weight-bank slot has been `PHO.CALIBRATE`d —
    /// exposed for diagnostics/tests, not consumed by anything else in
    /// this simplified model (report Open Problem 6.1: the real
    /// calibration cadence this should follow is unmeasured).
    calibrations: HashMap<SlotId, u32>,
    /// Pending `PHO.MATMUL` results awaiting `PHO.DRAIN`.
    accumulators: HashMap<TensorId, Vec<f32>>,
    contexts: HashMap<CtxId, ContextState>,
    issued_calls: HashSet<ToolCallId>,
    /// A monotonically-increasing simulated cycle count, advanced by
    /// `PULSE.WAIT`, `PHO.MATMUL` (one "cycle" per pulse), and
    /// `TILE.ROUTE`'s fixed latency.
    pub cycles: u64,
    prng: XorShift64,
    /// A human-readable log of every instruction's effect, in execution
    /// order — the easiest way for a new developer to see what actually
    /// happened when running an example.
    pub trace: Vec<String>,
}

impl Machine {
    pub fn new(config: MachineConfig) -> Self {
        let seed = config.prng_seed;
        Machine {
            config,
            data: HashMap::new(),
            alive: HashMap::new(),
            weight_banks: HashMap::new(),
            calibrations: HashMap::new(),
            accumulators: HashMap::new(),
            contexts: HashMap::new(),
            issued_calls: HashSet::new(),
            cycles: 0,
            prng: XorShift64::new(seed),
            trace: Vec::new(),
        }
    }

    /// Run `program` to completion against `inputs` (a map from kernel
    /// input tensor id to its flat row-major data). Returns `Err` on the
    /// first instruction that violates an ownership/lifetime/resource
    /// rule; on success, results can be read back with
    /// [`Machine::read_tensor`].
    pub fn run(
        &mut self,
        program: &Program,
        inputs: HashMap<TensorId, Vec<f32>>,
    ) -> Result<(), SimError> {
        self.data.extend(inputs);
        for instr in &program.instructions {
            self.execute_instruction(program, instr)?;
        }
        Ok(())
    }

    /// Read back a tensor's current value. Fails with
    /// [`SimError::UseAfterKill`] if the tensor was never acquired or has
    /// since been killed/evicted — reading a compiled kernel's output
    /// after the program ran is subject to the exact same rule as reading
    /// it mid-kernel.
    pub fn read_tensor(&self, id: TensorId) -> Result<&[f32], SimError> {
        self.require_alive(id)?;
        self.data
            .get(&id)
            .map(Vec::as_slice)
            .ok_or(SimError::MissingData(id))
    }

    pub fn calibration_count(&self, slot: SlotId) -> u32 {
        self.calibrations.get(&slot).copied().unwrap_or(0)
    }

    /// A point-in-time telemetry snapshot: instruction/resource counters
    /// useful for monitoring and benchmarking (plan.md §5.6/§5.9's
    /// "diagnostics/telemetry" and "profiler" deliverables), derived from
    /// [`Machine::trace`] rather than tracked separately, so it can never
    /// drift out of sync with what actually happened.
    pub fn summary(&self) -> MachineSummary {
        let mut summary = MachineSummary {
            cycles: self.cycles,
            ..Default::default()
        };
        for line in &self.trace {
            if line.starts_with("PHO.MATMUL") {
                summary.photonic_matmuls += 1;
            } else if line.starts_with("PHO.LOAD_WEIGHTS") {
                summary.weight_loads += 1;
            } else if line.starts_with("PHO.CALIBRATE") {
                summary.calibrations += 1;
            } else if line.starts_with("non-linear op") || line.starts_with("NL.GELU") {
                summary.nonlinear_ops += 1;
            } else if line.starts_with("KILL") {
                summary.tensors_killed += 1;
            } else if line.contains("yields its PTC time-slice") {
                summary.tool_calls_issued += 1;
            } else if line.contains("routed") && line.contains("RustyLink") {
                summary.tiles_routed_over += 1;
            }
        }
        summary
    }

    fn require_alive(&self, id: TensorId) -> Result<(), SimError> {
        if self.alive.get(&id).copied().unwrap_or(false) {
            Ok(())
        } else {
            Err(SimError::UseAfterKill(id))
        }
    }

    fn require_context(&self, ctx: CtxId) -> Result<(), SimError> {
        if self.contexts.contains_key(&ctx) {
            Ok(())
        } else {
            Err(SimError::UnknownContext(ctx))
        }
    }

    fn shape_rc(program: &Program, id: TensorId) -> Result<(usize, usize), SimError> {
        let shape: &Shape = program
            .shapes
            .get(&id)
            .ok_or_else(|| SimError::ShapeError(format!("no shape recorded for {id}")))?;
        if shape.rank() != 2 {
            return Err(SimError::ShapeError(format!(
                "{id} has rank {} - this simulator only supports rank-2 tensors",
                shape.rank()
            )));
        }
        Ok((shape.0[0], shape.0[1]))
    }

    /// Execute a single instruction against this machine's state.
    ///
    /// [`Machine::run`] is just this called in a loop over a program's
    /// instructions. It is exposed separately for callers - `raisa-runtime`
    /// in particular - that need to issue one-off ownership/agentic-
    /// context instructions (e.g. `CTX.SPAWN`) outside of running a
    /// compiled kernel body. Such instructions never look at `program`'s
    /// shape metadata, so passing `&Program::default()` for them is safe;
    /// only `PHO.*`/`NL.*` instructions require a `program` whose
    /// `shapes` map actually covers the tensors involved.
    pub fn execute_instruction(&mut self, program: &Program, instr: &Instruction) -> Result<(), SimError> {
        match instr {
            // ---- Ownership/Lifetime class ----
            Instruction::OwnAcquire { tensor } => {
                self.alive.insert(*tensor, true);
                self.trace.push(format!("acquired {tensor}"));
            }
            Instruction::OwnRelease { tensor } => {
                self.trace.push(format!("released {tensor} (still alive until LFT.END/KILL)"));
            }
            Instruction::BorrowShared { tensor } => {
                self.require_alive(*tensor)?;
                self.trace.push(format!("borrowed {tensor} (shared)"));
            }
            Instruction::BorrowMut { tensor } => {
                self.require_alive(*tensor)?;
                self.trace.push(format!("borrowed {tensor} (exclusive)"));
            }
            Instruction::LftBegin { tensor } => {
                self.trace.push(format!("lifetime begins for {tensor}"));
            }
            Instruction::LftEnd { tensor } => {
                self.trace.push(format!("lifetime ends for {tensor}"));
            }
            Instruction::Kill { tensor } => {
                self.alive.insert(*tensor, false);
                self.data.remove(tensor);
                self.trace.push(format!("KILL {tensor} - future reads are rejected"));
            }

            // ---- Static dataflow class ----
            Instruction::ScheduleEmit { pulse } => {
                self.cycles = self.cycles.max(*pulse as u64);
            }
            Instruction::PulseWait { cycles } => {
                self.cycles += *cycles as u64;
            }
            Instruction::TileRoute {
                tensor,
                latency_cycles,
            } => {
                self.require_alive(*tensor)?;
                self.cycles += *latency_cycles as u64;
                self.trace.push(format!(
                    "routed {tensor} over RustyLink (+{latency_cycles} cycles, fixed latency)"
                ));
            }

            // ---- Tensor/photonic class ----
            Instruction::PhoLoadWeights {
                bank,
                tensor,
                quant_bits,
            } => {
                self.require_alive(*tensor)?;
                let raw = self
                    .data
                    .get(tensor)
                    .ok_or(SimError::MissingData(*tensor))?;
                let quantized = numerics::quantize_dequantize(raw, *quant_bits, &mut self.prng);
                self.weight_banks
                    .insert(*bank, (*tensor, quantized, *quant_bits));
                self.trace.push(format!(
                    "PHO.LOAD_WEIGHTS: {tensor} tuned into weight bank {} at {quant_bits}-bit precision",
                    bank.0
                ));
            }
            Instruction::PhoCalibrate { bank } => {
                *self.calibrations.entry(*bank).or_insert(0) += 1;
                self.trace
                    .push(format!("PHO.CALIBRATE: weight bank {} recalibrated", bank.0));
            }
            Instruction::PhoMatmul {
                dst,
                activation,
                bank,
                n_pulses,
                rhs_transposed,
            } => {
                self.require_alive(*activation)?;
                let act_raw = self
                    .data
                    .get(activation)
                    .ok_or(SimError::MissingData(*activation))?;
                let (weight_tensor, weight_data, quant_bits) = self
                    .weight_banks
                    .get(bank)
                    .ok_or(SimError::PhotonicBankEmpty(*bank))?
                    .clone();

                let (m, k) = Self::shape_rc(program, *activation)?;
                let (wr, wc) = Self::shape_rc(program, weight_tensor)?;
                let (expected_n, expected_k) = if *rhs_transposed { (wr, wc) } else { (wc, wr) };
                if expected_k != k {
                    return Err(SimError::ShapeError(format!(
                        "PHO.MATMUL: activation {activation} inner dim {k} does not match weight {weight_tensor} inner dim {expected_k}"
                    )));
                }

                let act_quantized = numerics::quantize_dequantize(act_raw, quant_bits, &mut self.prng);
                let result = numerics::matmul(&act_quantized, &weight_data, m, k, expected_n, *rhs_transposed);
                self.accumulators.insert(*dst, result);
                self.cycles += *n_pulses as u64;
                self.trace.push(format!(
                    "PHO.MATMUL: {dst} = {activation} x bank{}[{weight_tensor}] over {n_pulses} pulse(s)",
                    bank.0
                ));
            }
            Instruction::PhoDrain { dst } => {
                let accumulated = self
                    .accumulators
                    .remove(dst)
                    .ok_or(SimError::NothingToDrain(*dst))?;
                let read_back =
                    numerics::quantize_dequantize(&accumulated, self.config.adc_bits, &mut self.prng);
                self.data.insert(*dst, read_back);
                self.trace.push(format!(
                    "PHO.DRAIN: {dst} finalized through {}-bit ADC readout",
                    self.config.adc_bits
                ));
            }

            // ---- Non-linear class ----
            Instruction::NlSoftmax { dst, src } => self.run_nonlinear(program, *dst, *src, numerics::softmax_rows)?,
            Instruction::NlLayerNorm { dst, src } => {
                self.run_nonlinear(program, *dst, *src, numerics::layer_norm_rows)?
            }
            Instruction::NlGelu { dst, src } => {
                self.require_alive(*src)?;
                let data = self.data.get(src).ok_or(SimError::MissingData(*src))?;
                let out = numerics::gelu(data);
                self.data.insert(*dst, out);
                self.trace.push(format!("NL.GELU: {dst} = gelu({src})"));
            }
            Instruction::NlRmsNorm { dst, src } => {
                self.run_nonlinear(program, *dst, *src, numerics::rms_norm_rows)?
            }
            Instruction::NlRope { dst, src } => self.run_nonlinear(program, *dst, *src, numerics::rope_rows)?,

            // ---- Agentic-context class ----
            Instruction::CtxSpawn { ctx } => {
                if self.contexts.contains_key(ctx) {
                    return Err(SimError::ContextAlreadyExists(*ctx));
                }
                self.contexts.insert(*ctx, ContextState::default());
                self.trace.push(format!("CTX.SPAWN: {ctx} created"));
            }
            Instruction::CtxSnapshot { ctx, snapshot_of } => {
                self.require_context(*snapshot_of)?;
                if self.contexts.contains_key(ctx) {
                    return Err(SimError::ContextAlreadyExists(*ctx));
                }
                let cloned = self.contexts[snapshot_of].clone();
                self.contexts.insert(*ctx, cloned);
                self.trace
                    .push(format!("CTX.SNAPSHOT: {ctx} forked from {snapshot_of}"));
            }
            Instruction::CtxKvPin { ctx, tensor } => {
                self.require_context(*ctx)?;
                self.require_alive(*tensor)?;
                let state = self.contexts.get_mut(ctx).unwrap();
                state.kv_evicted.remove(tensor);
                state.kv_pinned.insert(*tensor);
                self.trace
                    .push(format!("CTX.KV_PIN: {tensor} pinned in SRAM for {ctx}"));
            }
            Instruction::CtxKvEvict { ctx, tensor } => {
                self.require_context(*ctx)?;
                let state = self.contexts.get_mut(ctx).unwrap();
                state.kv_pinned.remove(tensor);
                state.kv_evicted.insert(*tensor);
                // Report §8: eviction always goes through the KILL-tagged
                // path, so a stale re-fetch of this exact tensor id is
                // statically rejected.
                self.alive.insert(*tensor, false);
                self.data.remove(tensor);
                self.trace.push(format!(
                    "CTX.KV_EVICT: {tensor} evicted from SRAM for {ctx} (killed)"
                ));
            }
            Instruction::ToolcallIssue { ctx, call } => {
                self.require_context(*ctx)?;
                self.issued_calls.insert(*call);
                self.contexts.get_mut(ctx).unwrap().awaiting_calls.insert(*call);
                self.trace.push(format!(
                    "TOOLCALL.ISSUE: {ctx} yields its PTC time-slice pending {call}"
                ));
            }
            Instruction::ToolcallAwait { ctx, call } => {
                self.require_context(*ctx)?;
                let state = self.contexts.get_mut(ctx).unwrap();
                if !state.awaiting_calls.remove(call) {
                    return Err(SimError::ToolcallNotIssued {
                        ctx: *ctx,
                        call: *call,
                    });
                }
                self.trace
                    .push(format!("TOOLCALL.AWAIT: {ctx} resumes after {call}"));
            }
        }
        Ok(())
    }

    fn run_nonlinear(
        &mut self,
        program: &Program,
        dst: TensorId,
        src: TensorId,
        op: fn(&[f32], usize, usize) -> Vec<f32>,
    ) -> Result<(), SimError> {
        self.require_alive(src)?;
        let (rows, cols) = Self::shape_rc(program, src)?;
        let data = self.data.get(&src).ok_or(SimError::MissingData(src))?;
        let out = op(data, rows, cols);
        self.data.insert(dst, out);
        self.trace.push(format!("non-linear op: {dst} = f({src})"));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use raisa_isa::Instruction::*;
    use raisa_types::Shape;

    /// Hand-assembled program: two 2x2 input tensors, a `PHO.MATMUL`
    /// (rhs_transposed=false, i.e. plain `A x B`), drained into a third
    /// tensor. Bypasses raisa-scheduler entirely so this crate's tests do
    /// not depend on it - only raisa-isa and raisa-types.
    fn small_matmul_program(quant_bits: u8) -> (Program, TensorId, TensorId, TensorId) {
        let a = TensorId(0);
        let b = TensorId(1);
        let c = TensorId(2);
        let mut program = Program::default();
        program.shapes.insert(a, Shape::new(vec![2, 2]));
        program.shapes.insert(b, Shape::new(vec![2, 2]));
        program.shapes.insert(c, Shape::new(vec![2, 2]));

        program.push(OwnAcquire { tensor: a });
        program.push(OwnAcquire { tensor: b });
        program.push(PhoLoadWeights {
            bank: SlotId(0),
            tensor: b,
            quant_bits,
        });
        program.push(PhoMatmul {
            dst: c,
            activation: a,
            bank: SlotId(0),
            n_pulses: 1,
            rhs_transposed: false,
        });
        program.push(PhoDrain { dst: c });
        program.push(OwnAcquire { tensor: c });
        program.push(Kill { tensor: a });
        program.push(Kill { tensor: b });
        (program, a, b, c)
    }

    #[test]
    fn photonic_matmul_is_close_to_reference_at_high_precision() {
        let (program, a, b, c) = small_matmul_program(16);
        let mut machine = Machine::new(MachineConfig {
            adc_bits: 16,
            ..Default::default()
        });
        let mut inputs = HashMap::new();
        inputs.insert(a, vec![1.0, 2.0, 3.0, 4.0]);
        inputs.insert(b, vec![5.0, 6.0, 7.0, 8.0]);
        machine.run(&program, inputs).unwrap();

        // Reference: [1,2;3,4] x [5,6;7,8] = [19,22;43,50]
        let result = machine.read_tensor(c).unwrap();
        let expected = [19.0, 22.0, 43.0, 50.0];
        for (got, want) in result.iter().zip(expected.iter()) {
            assert!(
                (got - want).abs() < 0.5,
                "high-precision photonic matmul should closely match the exact result: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn reading_a_killed_tensor_is_rejected() {
        let (program, a, _b, _c) = small_matmul_program(8);
        let mut machine = Machine::new(MachineConfig::default());
        let mut inputs = HashMap::new();
        inputs.insert(a, vec![1.0, 2.0, 3.0, 4.0]);
        inputs.insert(TensorId(1), vec![5.0, 6.0, 7.0, 8.0]);
        machine.run(&program, inputs).unwrap();

        // `a` was killed by the program itself; reading it now must fail
        // exactly like a real ownership/lifetime MMU would reject a
        // stale-tensor reuse (report section 7).
        assert_eq!(machine.read_tensor(a), Err(SimError::UseAfterKill(a)));
    }

    #[test]
    fn matmul_against_an_unloaded_weight_bank_is_rejected() {
        let a = TensorId(0);
        let mut program = Program::default();
        program.shapes.insert(a, Shape::new(vec![2, 2]));
        program.push(OwnAcquire { tensor: a });
        program.push(PhoMatmul {
            dst: TensorId(1),
            activation: a,
            bank: SlotId(0),
            n_pulses: 1,
            rhs_transposed: false,
        });
        let mut machine = Machine::new(MachineConfig::default());
        let mut inputs = HashMap::new();
        inputs.insert(a, vec![1.0, 2.0, 3.0, 4.0]);
        let err = machine.run(&program, inputs).unwrap_err();
        assert_eq!(err, SimError::PhotonicBankEmpty(SlotId(0)));
    }

    #[test]
    fn kv_evict_kills_the_tensor_so_further_reads_are_rejected() {
        let ctx = CtxId(0);
        let t = TensorId(0);
        let mut program = Program::default();
        program.shapes.insert(t, Shape::new(vec![1, 1]));
        program.push(CtxSpawn { ctx });
        program.push(OwnAcquire { tensor: t });
        program.push(CtxKvEvict { ctx, tensor: t });

        let mut machine = Machine::new(MachineConfig::default());
        let mut inputs = HashMap::new();
        inputs.insert(t, vec![1.0]);
        machine.run(&program, inputs).unwrap();

        // Evicted -> killed -> unreadable, matching report section 8's
        // "eviction always goes through the KILL-tagged path so a stale
        // re-fetch is statically rejected".
        assert_eq!(machine.read_tensor(t), Err(SimError::UseAfterKill(t)));
    }

    #[test]
    fn toolcall_await_without_issue_is_rejected() {
        let ctx = CtxId(0);
        let call = ToolCallId(0);
        let mut program = Program::default();
        program.push(CtxSpawn { ctx });
        program.push(ToolcallAwait { ctx, call });

        let mut machine = Machine::new(MachineConfig::default());
        let err = machine.run(&program, HashMap::new()).unwrap_err();
        assert_eq!(err, SimError::ToolcallNotIssued { ctx, call });
    }

    #[test]
    fn toolcall_issue_then_await_succeeds_and_is_traced() {
        let ctx = CtxId(0);
        let call = ToolCallId(0);
        let mut program = Program::default();
        program.push(CtxSpawn { ctx });
        program.push(ToolcallIssue { ctx, call });
        program.push(ToolcallAwait { ctx, call });

        let mut machine = Machine::new(MachineConfig::default());
        machine.run(&program, HashMap::new()).unwrap();
        assert!(machine.trace.iter().any(|line| line.contains("yields its PTC time-slice")));
        assert!(machine.trace.iter().any(|line| line.contains("resumes after")));
    }

    #[test]
    fn calibrate_increments_a_per_bank_counter() {
        let mut program = Program::default();
        program.push(PhoCalibrate { bank: SlotId(2) });
        program.push(PhoCalibrate { bank: SlotId(2) });
        let mut machine = Machine::new(MachineConfig::default());
        machine.run(&program, HashMap::new()).unwrap();
        assert_eq!(machine.calibration_count(SlotId(2)), 2);
    }

    #[test]
    fn summary_counts_photonic_and_kill_instructions() {
        let (program, ..) = small_matmul_program(8);
        let mut machine = Machine::new(MachineConfig::default());
        let mut inputs = HashMap::new();
        inputs.insert(TensorId(0), vec![1.0, 2.0, 3.0, 4.0]);
        inputs.insert(TensorId(1), vec![5.0, 6.0, 7.0, 8.0]);
        machine.run(&program, inputs).unwrap();

        let summary = machine.summary();
        assert_eq!(summary.photonic_matmuls, 1);
        assert_eq!(summary.weight_loads, 1);
        assert_eq!(summary.tensors_killed, 2);
        assert_eq!(summary.cycles, machine.cycles);
    }
}
