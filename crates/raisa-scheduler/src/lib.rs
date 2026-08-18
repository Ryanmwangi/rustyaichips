//! `raisa-scheduler` — the static scheduler and RAISA code generator.
//!
//! This crate is the software realization of report §5.3 ("Static
//! Scheduling as Borrow-Checker Output") and §10.2 steps 3–4 ("Static
//! scheduling pass" and "RAISA codegen"). It does two jobs, kept in two
//! modules:
//!
//! - [`alloc`] takes a finalized `raisa_ir::Graph` (with lifetime intervals
//!   already computed) and assigns each tensor a physical SRAM bank — and,
//!   for tensors used as photonic matmul weights, a photonic weight-bank
//!   slot — using **interval-graph coloring**: sort tensors by when they
//!   become live, and greedily reuse any resource slot whose previous
//!   occupant's interval has already ended. This is a direct, testable
//!   implementation of **Conjecture 5.1**'s claim that borrow-checker-
//!   derived lifetime intervals are sufficient to drive a feasible static
//!   allocation.
//! - [`codegen`] walks the graph in schedule order and lowers it to a
//!   `raisa_isa::Program`, inserting the ownership/lifetime instructions
//!   (`OWN.*`, `BORROW.*`, `LFT.*`, `KILL`) and static-dataflow bookkeeping
//!   (`SCHEDULE.EMIT`, `PULSE.WAIT`) around the tensor/photonic and
//!   non-linear instructions the graph already specifies.
//! - [`budget`] is the Phase 2 ("electronic tile") check: it confirms a
//!   [`SchedulerConfig`] and the tensors it was used to schedule actually
//!   fit inside a `raisa_types::TileBudget` (report Table 1), instead of
//!   just trusting that whatever bank/slot counts were configured are
//!   physically realizable.
//!
//! ## Honesty about scope
//!
//! [`alloc::schedule`] only ever sees **acyclic, straight-line** graphs,
//! because that is all `raisa-ir::Graph` can build. It therefore validates
//! Conjecture 5.1 only for the non-recurrent case the report itself
//! restricts the conjecture to — it says nothing about **Open Problem
//! 5.1** (autoregressive decode with a growing KV-cache), which remains
//! unimplemented and is tracked in plan.md §8. When the allocator runs out
//! of banks or slots it returns `Err`, not a silently-wrong schedule — a
//! real system would need a spill strategy (or a decision to reject the
//! kernel) here, which report §10.2 step 3 calls "a heuristic fallback";
//! this crate takes the simpler, honest position of failing loudly instead
//! of guessing.

use raisa_ir::{Graph, OpKind};
use raisa_isa::{Instruction, Program};
use raisa_types::{BankId, LifetimeInterval, SlotId, TensorId};
use std::collections::HashMap;
use std::fmt;

/// Resource limits for one tile, matching the illustrative budget in report
/// Table 1 in spirit (that table's SRAM figure is 24 MiB and isn't
/// expressed in banks; we expose bank/slot *counts* instead since that is
/// the unit the allocator actually reasons about).
#[derive(Debug, Clone, Copy)]
pub struct SchedulerConfig {
    pub num_sram_banks: u32,
    pub num_photonic_slots: u32,
    /// Bytes of storage one SRAM bank provides. Combined with
    /// `num_sram_banks`, this is what [`budget::validate_config`] checks
    /// against a `raisa_types::TileBudget`'s total SRAM figure, and what
    /// [`budget::validate_tensor_sizes`] checks each individual tensor's
    /// footprint against.
    pub bank_bytes: u64,
    /// Bits used to encode activations/weights going into the photonic
    /// core (report §6.3 target: 6-8 bit). Threaded through to `codegen`
    /// so `PHO.LOAD_WEIGHTS` records the precision it was scheduled at.
    pub photonic_quant_bits: u8,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        SchedulerConfig {
            num_sram_banks: 8,
            num_photonic_slots: 4,
            // 8 banks x 3 MiB = 24 MiB, matching TileBudget::default()'s
            // Table 1 SRAM figure exactly, so the two defaults agree with
            // each other out of the box.
            bank_bytes: 3 * 1024 * 1024,
            photonic_quant_bits: 8,
        }
    }
}

/// Errors the static scheduler can raise. Both variants mean "this kernel,
/// as written, does not fit the configured tile" — the RustyAIChip
/// analogue of a GPU kernel failing to compile for lack of registers.
#[derive(Debug, Clone, PartialEq)]
pub enum SchedulerError {
    SramBanksExhausted {
        tensor: TensorId,
        num_banks: u32,
    },
    PhotonicSlotsExhausted {
        tensor: TensorId,
        num_slots: u32,
    },
    /// [`raisa_ir::Graph::finalize`] was never called on the input graph.
    GraphNotFinalized,
}

impl fmt::Display for SchedulerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SchedulerError::SramBanksExhausted { tensor, num_banks } => write!(
                f,
                "no free SRAM bank for {tensor} (tile has only {num_banks} banks) - kernel needs more concurrently-live tensors than this tile's SRAM can hold"
            ),
            SchedulerError::PhotonicSlotsExhausted { tensor, num_slots } => write!(
                f,
                "no free photonic weight-bank slot for {tensor} (tile has only {num_slots} slots)"
            ),
            SchedulerError::GraphNotFinalized => {
                write!(f, "graph.finalize() must be called before scheduling")
            }
        }
    }
}

impl std::error::Error for SchedulerError {}

/// The output of [`alloc::schedule`]: a physical placement for every
/// tensor in the graph.
#[derive(Debug, Clone, Default)]
pub struct Schedule {
    /// Every tensor's assigned SRAM bank.
    pub bank_of: HashMap<TensorId, BankId>,
    /// The subset of tensors used as photonic-matmul weight operands, and
    /// the weight-bank slot they were assigned.
    pub slot_of: HashMap<TensorId, SlotId>,
}

pub mod alloc {
    //! Interval-graph-coloring resource allocation (Conjecture 5.1).
    use super::*;

    /// Greedily color a set of `(TensorId, LifetimeInterval)` pairs onto
    /// `num_resources` numbered slots: process tensors in order of when
    /// they become live, and reuse the lowest-numbered slot whose current
    /// occupant's interval has already ended. This is the textbook
    /// linear-scan interval-graph coloring algorithm (the same family of
    /// algorithm used for compiler register allocation), which is exactly
    /// what Conjecture 5.1 claims lifetime intervals are sufficient to
    /// drive.
    fn color_intervals(
        mut items: Vec<(TensorId, LifetimeInterval)>,
        num_resources: u32,
    ) -> Result<HashMap<TensorId, u32>, TensorId> {
        // Sort by start-of-life, breaking ties by tensor id for
        // determinism (two tensors created at the same step, e.g. both
        // kernel inputs, would otherwise be ordered arbitrarily).
        items.sort_by_key(|(id, interval)| (interval.start, id.0));

        // `busy_until[r]` is the end step of the interval currently
        // occupying resource `r`, or `None` if free.
        let mut busy_until: Vec<Option<u32>> = vec![None; num_resources as usize];
        let mut assignment = HashMap::with_capacity(items.len());

        for (id, interval) in items {
            let free_slot = busy_until.iter().position(|busy| match busy {
                None => true,
                Some(end) => *end < interval.start,
            });
            match free_slot {
                Some(slot) => {
                    busy_until[slot] = Some(interval.end);
                    assignment.insert(id, slot as u32);
                }
                None => return Err(id),
            }
        }
        Ok(assignment)
    }

    /// Assign SRAM banks to every tensor in the graph, and photonic
    /// weight-bank slots to every tensor used as a matmul's weight operand
    /// (the second operand — the one `codegen` will `PHO.LOAD_WEIGHTS`).
    pub fn schedule(graph: &Graph, config: &SchedulerConfig) -> Result<Schedule, SchedulerError> {
        let lifetimes = graph
            .lifetimes()
            .map_err(|_| SchedulerError::GraphNotFinalized)?;

        let sram_items: Vec<(TensorId, LifetimeInterval)> = lifetimes
            .iter()
            .map(|(&id, &interval)| (id, interval))
            .collect();
        let bank_assignment = color_intervals(sram_items, config.num_sram_banks).map_err(|id| {
            SchedulerError::SramBanksExhausted {
                tensor: id,
                num_banks: config.num_sram_banks,
            }
        })?;
        let bank_of = bank_assignment
            .into_iter()
            .map(|(id, idx)| (id, BankId(idx)))
            .collect();

        // Weight operands: the second input of every photonic op, per the
        // convention `codegen` also uses (report Listing 1: `k` is the
        // operand loaded into the weight bank via PHO.LOAD_WEIGHTS).
        let mut weight_ids: Vec<TensorId> = graph
            .nodes
            .iter()
            .filter(|n| n.kind.is_photonic())
            .map(|n| n.inputs[1])
            .collect();
        weight_ids.sort_by_key(|id| id.0);
        weight_ids.dedup();
        let weight_items: Vec<(TensorId, LifetimeInterval)> = weight_ids
            .iter()
            .map(|&id| (id, lifetimes[&id]))
            .collect();
        let slot_assignment =
            color_intervals(weight_items, config.num_photonic_slots).map_err(|id| {
                SchedulerError::PhotonicSlotsExhausted {
                    tensor: id,
                    num_slots: config.num_photonic_slots,
                }
            })?;
        let slot_of = slot_assignment
            .into_iter()
            .map(|(id, idx)| (id, SlotId(idx)))
            .collect();

        Ok(Schedule { bank_of, slot_of })
    }
}

pub mod codegen {
    //! Lowering a scheduled RAIR graph to a RAISA [`Program`] (report
    //! §10.2 step 4).
    use super::*;

    /// How many elements the photonic tensor core issues per pulse: a
    /// 64-wide spatial mesh times 32 WDM channels (report §6.2). Used to
    /// compute `n_pulses` for `PHO.MATMUL`.
    const PTC_ELEMENTS_PER_PULSE: usize = 64 * 32;

    /// Lower `graph` (already scheduled by [`alloc::schedule`]) into a
    /// RAISA `Program`.
    ///
    /// The emitted instruction order per node is:
    /// 1. `OWN.ACQUIRE` + `LFT.BEGIN` for any input first seen here (only
    ///    applies to kernel inputs, emitted once up front).
    /// 2. The op itself:
    ///    - photonic: `BORROW.SHARED` (activation) + `PHO.LOAD_WEIGHTS` +
    ///      `PHO.MATMUL` + `PHO.DRAIN`.
    ///    - non-linear: the matching `NL.*` instruction.
    /// 3. `OWN.ACQUIRE` + `LFT.BEGIN` for the freshly-created output.
    /// 4. For every input tensor whose lifetime interval ends at this
    ///    step, `LFT.END` + `KILL` — unless it is one of the kernel's
    ///    declared outputs, which must survive past the kernel.
    ///
    /// `SCHEDULE.EMIT`/`PULSE.WAIT` bookkeeping brackets every node,
    /// standing in for the pulse-accurate time slot the report says these
    /// instructions configure rather than execute (§5.1 class 3).
    pub fn lower(graph: &Graph, schedule: &Schedule, config: &SchedulerConfig) -> Program {
        let lifetimes = graph
            .lifetimes()
            .expect("codegen::lower requires a finalized, already-scheduled graph");
        let mut program = Program::default();
        let mut acquired: std::collections::HashSet<TensorId> = std::collections::HashSet::new();

        // Kernel inputs are all live from step 0; acquire them up front,
        // in id order for determinism.
        let mut input_ids: Vec<TensorId> = graph
            .tensors()
            .keys()
            .copied()
            .filter(|id| !graph.nodes.iter().any(|n| n.output == *id))
            .collect();
        input_ids.sort_by_key(|id| id.0);
        for id in input_ids {
            program.push(Instruction::OwnAcquire { tensor: id });
            program.push(Instruction::LftBegin { tensor: id });
            record_dtype(&mut program, graph, id);
            acquired.insert(id);
        }

        for node in &graph.nodes {
            program.push(Instruction::ScheduleEmit { pulse: node.step });

            if node.kind.is_photonic() {
                let activation = node.inputs[0];
                let weights = node.inputs[1];
                let slot = schedule.slot_of[&weights];
                let out_shape = &graph.tensors()[&node.output].shape;
                let n_pulses = out_shape
                    .num_elements()
                    .div_ceil(PTC_ELEMENTS_PER_PULSE)
                    .max(1) as u32;

                program.push(Instruction::BorrowShared { tensor: activation });
                program.push(Instruction::PhoLoadWeights {
                    bank: slot,
                    tensor: weights,
                    quant_bits: config.photonic_quant_bits,
                });
                program.push(Instruction::PhoMatmul {
                    dst: node.output,
                    activation,
                    bank: slot,
                    n_pulses,
                    rhs_transposed: matches!(node.kind, OpKind::MatMulTransposed),
                });
                program.push(Instruction::PhoDrain { dst: node.output });
            } else {
                let src = node.inputs[0];
                let dst = node.output;
                program.push(match node.kind {
                    OpKind::Softmax => Instruction::NlSoftmax { dst, src },
                    OpKind::LayerNorm => Instruction::NlLayerNorm { dst, src },
                    OpKind::Gelu => Instruction::NlGelu { dst, src },
                    OpKind::RmsNorm => Instruction::NlRmsNorm { dst, src },
                    OpKind::Rope => Instruction::NlRope { dst, src },
                    OpKind::MatMul | OpKind::MatMulTransposed => {
                        unreachable!("handled by the is_photonic() branch above")
                    }
                });
            }

            program.push(Instruction::PulseWait { cycles: 1 });

            // The output tensor now exists: acquire it.
            program.push(Instruction::OwnAcquire {
                tensor: node.output,
            });
            program.push(Instruction::LftBegin {
                tensor: node.output,
            });
            record_dtype(&mut program, graph, node.output);
            acquired.insert(node.output);

            // Kill any input whose interval ends exactly here, unless it's
            // a declared kernel output.
            for &input in &node.inputs {
                let interval = lifetimes[&input];
                if interval.end == node.step && !graph.outputs().contains(&input) {
                    program.push(Instruction::LftEnd { tensor: input });
                    program.push(Instruction::Kill { tensor: input });
                }
            }
        }

        program
    }

    fn record_dtype(program: &mut Program, graph: &Graph, id: TensorId) {
        if let Some(cap) = graph.tensors().get(&id) {
            program.dtypes.insert(id, cap.dtype);
            program.shapes.insert(id, cap.shape.clone());
        }
    }
}

pub mod budget {
    //! Phase 2 ("electronic tile fabricated and validated independently",
    //! report Roadmap §13) software stand-in: with no real tile to
    //! fabricate in this workspace, this module instead checks a
    //! [`SchedulerConfig`] — and the tensors it was used to schedule —
    //! against a [`raisa_types::TileBudget`] (report Table 1), so "does
    //! this design point fit the target tile" has a concrete, checkable
    //! answer.
    use super::*;
    use raisa_types::TileBudget;

    #[derive(Debug, Clone, PartialEq)]
    pub enum BudgetError {
        /// The scheduler was configured to use more SRAM than the tile
        /// budget provides (`num_sram_banks * bank_bytes > budget.sram_bytes`).
        ConfigExceedsSram { requested_bytes: u64, budget_bytes: u64 },
        /// The scheduler was configured with more photonic weight-bank
        /// slots than the tile budget declares available.
        ConfigExceedsPhotonicSlots { requested: u32, budget: u32 },
        /// One tensor's byte footprint (`shape.num_elements() *
        /// dtype.size_bytes()`) exceeds a single SRAM bank's capacity —
        /// caught even when the *count* of concurrently-live tensors was
        /// otherwise schedulable.
        TensorExceedsBankCapacity {
            tensor: TensorId,
            tensor_bytes: u64,
            bank_bytes: u64,
        },
    }

    impl fmt::Display for BudgetError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                BudgetError::ConfigExceedsSram { requested_bytes, budget_bytes } => write!(
                    f,
                    "scheduler config requests {requested_bytes} bytes of SRAM, but the tile budget only provides {budget_bytes}"
                ),
                BudgetError::ConfigExceedsPhotonicSlots { requested, budget } => write!(
                    f,
                    "scheduler config requests {requested} photonic weight-bank slots, but the tile budget only provides {budget}"
                ),
                BudgetError::TensorExceedsBankCapacity { tensor, tensor_bytes, bank_bytes } => write!(
                    f,
                    "{tensor} needs {tensor_bytes} bytes, which does not fit in one {bank_bytes}-byte SRAM bank"
                ),
            }
        }
    }

    impl std::error::Error for BudgetError {}

    /// Check that `config`'s total requested SRAM (`num_sram_banks *
    /// bank_bytes`) and photonic slot count both fit within `budget`.
    /// This is independent of any particular kernel - it validates the
    /// *design point*, not a specific compiled program.
    pub fn validate_config(config: &SchedulerConfig, budget: &TileBudget) -> Result<(), BudgetError> {
        let requested_bytes = config.num_sram_banks as u64 * config.bank_bytes;
        if requested_bytes > budget.sram_bytes {
            return Err(BudgetError::ConfigExceedsSram {
                requested_bytes,
                budget_bytes: budget.sram_bytes,
            });
        }
        if config.num_photonic_slots > budget.photonic_weight_slots {
            return Err(BudgetError::ConfigExceedsPhotonicSlots {
                requested: config.num_photonic_slots,
                budget: budget.photonic_weight_slots,
            });
        }
        Ok(())
    }

    /// Check that every tensor in `graph` fits within one SRAM bank of
    /// `config`'s declared `bank_bytes` size. A kernel can pass
    /// [`alloc::schedule`] (enough *banks* for the concurrently-live
    /// tensor count) while still failing this check (one tensor too big
    /// for a single bank) - the two checks catch different failure modes.
    pub fn validate_tensor_sizes(graph: &Graph, config: &SchedulerConfig) -> Result<(), BudgetError> {
        for (&id, cap) in graph.tensors() {
            let tensor_bytes = cap.shape.num_elements() as u64 * cap.dtype.size_bytes();
            if tensor_bytes > config.bank_bytes {
                return Err(BudgetError::TensorExceedsBankCapacity {
                    tensor: id,
                    tensor_bytes,
                    bank_bytes: config.bank_bytes,
                });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use raisa_ir::Graph;
    use raisa_types::{DType, Permission, Shape};

    fn attention_scores_graph() -> Graph {
        let mut g = Graph::new();
        let q = g.input(Shape::new(vec![128, 64]), DType::F16, Permission::Exclusive);
        let k = g.input(Shape::new(vec![128, 64]), DType::F16, Permission::Shared(0.5));
        let scores = g.matmul_transposed(q, k).unwrap();
        g.mark_output(scores).unwrap();
        g.finalize();
        g
    }

    #[test]
    fn schedule_reuses_banks_for_non_overlapping_lifetimes() {
        // a: live [0,1] (killed when b is computed)
        // b: live [1,2] (killed when c is computed) - overlaps a at step 1
        // c: live [2,2] (the kernel output) - does NOT overlap a, so a's
        //    bank can be reused for c once a is dead.
        // Two banks are therefore enough for three tensors: a and c share
        // one bank, b gets the other. This is the concrete behavior
        // Conjecture 5.1 predicts should be possible from lifetime
        // intervals alone.
        let mut g = Graph::new();
        let a = g.input(Shape::new(vec![2, 2]), DType::F32, Permission::Exclusive);
        let b = g.gelu(a).unwrap();
        let c = g.gelu(b).unwrap();
        g.mark_output(c).unwrap();
        g.finalize();

        let config = SchedulerConfig {
            num_sram_banks: 2,
            ..Default::default()
        };
        let schedule = alloc::schedule(&g, &config).expect("two banks should suffice for three tensors with reusable lifetimes");
        assert_eq!(schedule.bank_of.len(), 3);
        assert_eq!(
            schedule.bank_of[&a.id], schedule.bank_of[&c.id],
            "a's bank should have been reused for c, since a is dead before c is born"
        );
        assert_ne!(schedule.bank_of[&a.id], schedule.bank_of[&b.id]);
    }

    #[test]
    fn schedule_fails_loudly_when_banks_are_exhausted() {
        // Two tensors alive at the same time cannot share one bank.
        let mut g = Graph::new();
        let a = g.input(Shape::new(vec![2, 2]), DType::F32, Permission::Exclusive);
        let b = g.input(Shape::new(vec![2, 2]), DType::F32, Permission::Exclusive);
        let c = g.matmul(a, b).unwrap();
        g.mark_output(c).unwrap();
        g.finalize();

        let config = SchedulerConfig {
            num_sram_banks: 1,
            ..Default::default()
        };
        let err = alloc::schedule(&g, &config).unwrap_err();
        assert!(matches!(err, SchedulerError::SramBanksExhausted { .. }));
    }

    #[test]
    fn codegen_emits_photonic_sequence_for_matmul_transposed() {
        let g = attention_scores_graph();
        let config = SchedulerConfig::default();
        let schedule = alloc::schedule(&g, &config).unwrap();
        let program = codegen::lower(&g, &schedule, &config);

        let kinds: Vec<&str> = program
            .instructions
            .iter()
            .map(|i| match i {
                Instruction::PhoLoadWeights { .. } => "load",
                Instruction::PhoMatmul { .. } => "matmul",
                Instruction::PhoDrain { .. } => "drain",
                _ => "other",
            })
            .filter(|k| *k != "other")
            .collect();
        assert_eq!(kinds, vec!["load", "matmul", "drain"]);
    }

    #[test]
    fn codegen_kills_dead_inputs_but_preserves_declared_outputs() {
        let g = attention_scores_graph();
        let config = SchedulerConfig::default();
        let schedule = alloc::schedule(&g, &config).unwrap();
        let program = codegen::lower(&g, &schedule, &config);

        let killed: Vec<TensorId> = program
            .instructions
            .iter()
            .filter_map(|i| match i {
                Instruction::Kill { tensor } => Some(*tensor),
                _ => None,
            })
            .collect();
        // q and k (inputs) are consumed by the single matmul and should be
        // killed; the output (marked as a graph output) must not be.
        assert_eq!(killed.len(), 2);
        for &id in g.outputs() {
            assert!(!killed.contains(&id));
        }
    }

    #[test]
    fn default_config_fits_default_tile_budget() {
        // The default SchedulerConfig (8 banks x 3 MiB) and the default
        // TileBudget (24 MiB, report Table 1) were deliberately chosen to
        // agree exactly.
        let config = SchedulerConfig::default();
        let tile_budget = raisa_types::TileBudget::default();
        assert!(budget::validate_config(&config, &tile_budget).is_ok());
    }

    #[test]
    fn oversized_sram_request_is_rejected_by_budget_check() {
        let config = SchedulerConfig {
            num_sram_banks: 100, // 100 * 3MiB is far more than Table 1's 24 MiB
            ..Default::default()
        };
        let tile_budget = raisa_types::TileBudget::default();
        assert!(matches!(
            budget::validate_config(&config, &tile_budget),
            Err(budget::BudgetError::ConfigExceedsSram { .. })
        ));
    }

    #[test]
    fn a_tensor_too_large_for_one_bank_is_rejected() {
        let mut g = Graph::new();
        // 2048 x 2048 f32 = 16 MiB, larger than the default 3 MiB bank.
        let _huge = g.input(Shape::new(vec![2048, 2048]), DType::F32, Permission::Exclusive);
        g.finalize();

        let config = SchedulerConfig::default();
        assert!(matches!(
            budget::validate_tensor_sizes(&g, &config),
            Err(budget::BudgetError::TensorExceedsBankCapacity { .. })
        ));
    }

    #[test]
    fn attention_scores_kernel_fits_the_default_tile_budget() {
        let g = attention_scores_graph();
        let config = SchedulerConfig::default();
        let tile_budget = raisa_types::TileBudget::default();
        assert!(budget::validate_config(&config, &tile_budget).is_ok());
        assert!(budget::validate_tensor_sizes(&g, &config).is_ok());
    }
}
