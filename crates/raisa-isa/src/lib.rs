//! `raisa-isa` — RAISA, the RustyAI Instruction Set Architecture.
//!
//! This crate encodes the six instruction classes enumerated in report
//! §5.1 as a single [`Instruction`] enum, plus a [`Program`] container (an
//! ordered instruction stream — the final output of the compilation
//! pipeline, report §10.2 step 4: "RAISA codegen").
//!
//! RAISA is deliberately not Turing-complete in the hot kernel path (report
//! §5): there is no branch/jump instruction here, no unbounded loop. Every
//! `Program` this crate can represent is the straight-line lowering of one
//! acyclic RAIR graph (`raisa-ir`) produced by `raisa-scheduler`.
//!
//! Nothing in this crate *executes* instructions — that is `raisa-sim`'s
//! job. Keeping encoding and execution in separate crates mirrors the real
//! hardware/software boundary: RAISA is a hardware-facing contract (report
//! §5.1: "Interface B" in plan.md §12) that a compiler backend, a
//! simulator, and eventually real silicon must all agree on independently.

use raisa_types::{DType, Shape, SlotId, TensorId};
use std::fmt;

/// Identifies one concurrent agent context (report §8: "agent 'threads'").
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CtxId(pub u32);

impl fmt::Display for CtxId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ctx{}", self.0)
    }
}

/// Identifies one in-flight tool call issued by an agent context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ToolCallId(pub u32);

impl fmt::Display for ToolCallId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "call{}", self.0)
    }
}

/// One RAISA instruction. Variants are grouped and commented by the
/// instruction class they belong to in report §5.1.
#[derive(Debug, Clone, PartialEq)]
pub enum Instruction {
    // ---- 1. Ownership/Lifetime class (inherited & extended from Rusty Chip) ----
    /// Establish an owner tag for a tensor capability.
    OwnAcquire { tensor: TensorId },
    /// Release ownership; does not by itself invalidate the tag (see `Kill`).
    OwnRelease { tensor: TensorId },
    /// Take a shared (`π < 1`) borrow of a tensor.
    BorrowShared { tensor: TensorId },
    /// Take an exclusive (`π = 1`) mutable borrow of a tensor.
    BorrowMut { tensor: TensorId },
    /// Begin a tensor's lifetime window (report Definition 5.1's `κ`).
    LftBegin { tensor: TensorId },
    /// End a tensor's lifetime window.
    LftEnd { tensor: TensorId },
    /// Invalidate all owner/lifetime tags for a region — report §7's
    /// "Deallocation as kill effect", making stale-tensor reuse physically
    /// inexpressible rather than merely runtime-checked.
    Kill { tensor: TensorId },

    // ---- 3. Static dataflow class ----
    /// Configure the schedule ROM: this node executes at the given
    /// pulse-accurate time slot. Does not "run" in the traditional sense —
    /// report §5.1: "instructions that do not execute at runtime in the
    /// traditional sense but instead configure the schedule ROM".
    ScheduleEmit { pulse: u32 },
    /// Hardware counter compare, not arbitration (report §5.1).
    PulseWait { cycles: u32 },
    /// Route a tensor across RustyLink with a fixed, compiler-known
    /// latency (report §9: "no dynamic routing, no congestion-dependent
    /// backoff").
    TileRoute {
        tensor: TensorId,
        latency_cycles: u32,
    },

    // ---- 4. Tensor/photonic class ----
    /// Tune a microring weight bank to hold `tensor`, quantized to
    /// `quant_bits` (report §6.2, §6.3 activation/weight encoding).
    PhoLoadWeights {
        bank: SlotId,
        tensor: TensorId,
        quant_bits: u8,
    },
    /// Periodic re-calibration of a weight bank, statically scheduled by
    /// the compiler from a characterized thermal-drift time constant
    /// (report §6.4). NOTE: the actual drift time constant is Open
    /// Problem 6.1 in the report — unmeasured. See plan.md §9/§13.
    PhoCalibrate { bank: SlotId },
    /// Stream `activation` through the mesh against the weights already
    /// loaded in `bank`, accumulating into `dst` over `n_pulses` photonic
    /// clock pulses. `rhs_transposed` records whether the weight operand
    /// should be read as `(N,K)` (the attention `QK^T` pattern) rather
    /// than the plain `(K,N)` GEMM layout — RAISA has no separate
    /// "transposed matmul" opcode, so the codegen that emits this
    /// instruction folds the distinction into this flag instead.
    PhoMatmul {
        dst: TensorId,
        activation: TensorId,
        bank: SlotId,
        n_pulses: u32,
        rhs_transposed: bool,
    },
    /// Flush the ADC/accumulator, finalizing `dst` in the electronic
    /// domain (report §6.3: "Post-electronic accumulation ... FP16/BF16").
    PhoDrain { dst: TensorId },

    // ---- 5. Non-linear class (fixed-function, table-programmable) ----
    NlSoftmax { dst: TensorId, src: TensorId },
    NlLayerNorm { dst: TensorId, src: TensorId },
    NlGelu { dst: TensorId, src: TensorId },
    NlRmsNorm { dst: TensorId, src: TensorId },
    NlRope { dst: TensorId, src: TensorId },

    // ---- 6. Agentic-context class (new to RustyAIChip) ----
    /// Allocate a new agent context's KV-cache/scratch region as one
    /// ownership-tagged region with its own lifetime (report §8).
    CtxSpawn { ctx: CtxId },
    /// Checkpoint an agent context for cheap fork/rollback (tree-of-thought
    /// / best-of-n search, report §8).
    CtxSnapshot { ctx: CtxId, snapshot_of: CtxId },
    /// Pin a context's KV-cache pages in fast on-chip SRAM.
    CtxKvPin { ctx: CtxId, tensor: TensorId },
    /// Evict a context's KV-cache pages to off-chip storage over
    /// RustyLink; always routed through the `Kill`-tagged path so a stale
    /// re-fetch is statically rejected (report §8).
    CtxKvEvict { ctx: CtxId, tensor: TensorId },
    /// Hardware-recognized yield point: suspend `ctx`, releasing its PTC
    /// time-slice back to the static scheduler while a tool call is in
    /// flight (report §8, Remark 8.1).
    ToolcallIssue { ctx: CtxId, call: ToolCallId },
    /// Resume `ctx` deterministically once `call`'s result capability is
    /// available.
    ToolcallAwait { ctx: CtxId, call: ToolCallId },
}

impl fmt::Display for Instruction {
    /// A human-readable assembly-style rendering, in the spirit of report
    /// Listing 2's `PHO.*` encoding table — useful for a new developer
    /// dumping a `Program` while learning the pipeline.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Instruction::OwnAcquire { tensor } => write!(f, "OWN.ACQUIRE   {tensor}"),
            Instruction::OwnRelease { tensor } => write!(f, "OWN.RELEASE   {tensor}"),
            Instruction::BorrowShared { tensor } => write!(f, "BORROW.SHARED {tensor}"),
            Instruction::BorrowMut { tensor } => write!(f, "BORROW.MUT    {tensor}"),
            Instruction::LftBegin { tensor } => write!(f, "LFT.BEGIN     {tensor}"),
            Instruction::LftEnd { tensor } => write!(f, "LFT.END       {tensor}"),
            Instruction::Kill { tensor } => write!(f, "KILL          {tensor}"),
            Instruction::ScheduleEmit { pulse } => write!(f, "SCHEDULE.EMIT pulse={pulse}"),
            Instruction::PulseWait { cycles } => write!(f, "PULSE.WAIT    cycles={cycles}"),
            Instruction::TileRoute {
                tensor,
                latency_cycles,
            } => write!(f, "TILE.ROUTE    {tensor}, latency={latency_cycles}"),
            Instruction::PhoLoadWeights {
                bank,
                tensor,
                quant_bits,
            } => write!(
                f,
                "PHO.LOAD_WEIGHTS bank={}, {tensor}, quant={quant_bits}bit",
                bank.0
            ),
            Instruction::PhoCalibrate { bank } => write!(f, "PHO.CALIBRATE bank={}", bank.0),
            Instruction::PhoMatmul {
                dst,
                activation,
                bank,
                n_pulses,
                rhs_transposed,
            } => write!(
                f,
                "PHO.MATMUL    {dst}, {activation}, bank={}, pulses={n_pulses}, rhs_transposed={rhs_transposed}",
                bank.0
            ),
            Instruction::PhoDrain { dst } => write!(f, "PHO.DRAIN     {dst}"),
            Instruction::NlSoftmax { dst, src } => write!(f, "NL.SOFTMAX    {dst}, {src}"),
            Instruction::NlLayerNorm { dst, src } => write!(f, "NL.LAYERNORM  {dst}, {src}"),
            Instruction::NlGelu { dst, src } => write!(f, "NL.GELU       {dst}, {src}"),
            Instruction::NlRmsNorm { dst, src } => write!(f, "NL.RMSNORM    {dst}, {src}"),
            Instruction::NlRope { dst, src } => write!(f, "NL.ROPE       {dst}, {src}"),
            Instruction::CtxSpawn { ctx } => write!(f, "CTX.SPAWN     {ctx}"),
            Instruction::CtxSnapshot { ctx, snapshot_of } => {
                write!(f, "CTX.SNAPSHOT  {ctx} <- {snapshot_of}")
            }
            Instruction::CtxKvPin { ctx, tensor } => write!(f, "CTX.KV_PIN    {ctx}, {tensor}"),
            Instruction::CtxKvEvict { ctx, tensor } => write!(f, "CTX.KV_EVICT  {ctx}, {tensor}"),
            Instruction::ToolcallIssue { ctx, call } => {
                write!(f, "TOOLCALL.ISSUE {ctx}, {call}")
            }
            Instruction::ToolcallAwait { ctx, call } => {
                write!(f, "TOOLCALL.AWAIT {ctx}, {call}")
            }
        }
    }
}

/// A complete, ordered RAISA instruction stream: the final output of
/// `raisa-scheduler`'s codegen and the input `raisa-sim` executes.
#[derive(Debug, Clone, Default)]
pub struct Program {
    pub instructions: Vec<Instruction>,
    /// Output dtype recorded per tensor id that the program produces, so
    /// the simulator and callers know how to interpret raw result buffers.
    /// (A real backend would carry this in a richer symbol table; kept
    /// minimal here since it is all `raisa-sim` needs.)
    pub dtypes: std::collections::HashMap<TensorId, DType>,
    /// Statically-known shape recorded per tensor id — RAISA kernels only
    /// ever operate on statically-known shapes (report §5), so this is
    /// always fully populated for every tensor the program touches.
    /// `raisa-sim` needs this to know how to reshape flat buffers for
    /// matmul/softmax/etc.
    pub shapes: std::collections::HashMap<TensorId, Shape>,
}

impl Program {
    pub fn push(&mut self, instr: Instruction) {
        self.instructions.push(instr);
    }

    pub fn len(&self) -> usize {
        self.instructions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.instructions.is_empty()
    }
}

impl fmt::Display for Program {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, instr) in self.instructions.iter().enumerate() {
            writeln!(f, "{i:>4}: {instr}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn program_display_renders_one_line_per_instruction() {
        let mut p = Program::default();
        p.push(Instruction::OwnAcquire {
            tensor: TensorId(0),
        });
        p.push(Instruction::PhoDrain {
            dst: TensorId(1),
        });
        let rendered = p.to_string();
        assert_eq!(rendered.lines().count(), 2);
        assert!(rendered.contains("OWN.ACQUIRE"));
        assert!(rendered.contains("PHO.DRAIN"));
    }
}
