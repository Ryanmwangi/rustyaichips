//! `raisa-types` — foundational, dependency-free types shared by every other
//! crate in the RustyAIChip workspace.
//!
//! Everything in this crate is a direct software encoding of concepts from
//! TR-TEG-2026-RAC-001:
//!
//! - [`TensorCapability`] implements **Definition 5.1** ("Tensor Capability"),
//!   the `(addr, shape, owner, κ, π)` descriptor that every RAISA tensor
//!   instruction operates on instead of a raw address (report §5.2).
//! - [`Permission`] encodes the fractional-uniqueness permission `π ∈ {1} ∪
//!   (0, 1)` from the same definition (exclusive vs. shared-read-only access).
//! - [`Residency`] encodes where a tensor physically lives: an SRAM bank, a
//!   photonic weight-bank slot, or in-flight on the RustyLink interconnect
//!   (report §3, Principle 1: "residency class").
//! - [`LifetimeId`] stands in for the lifetime token `κ` that, in a real
//!   system, would come from `rustc`'s borrow-checker lifetime inference
//!   (report §2.3, §5.3). This workspace does not hook into real `rustc`
//!   internals (see the root README for why); `raisa-ir` computes an
//!   equivalent def-use-based lifetime interval for each tensor and stores it
//!   here under the same name so the rest of the pipeline is agnostic to
//!   where the interval actually came from.
//!
//! None of the types here know how to *do* anything (build graphs, schedule,
//! or execute) — that logic lives in `raisa-ir`, `raisa-scheduler`,
//! `raisa-isa` and `raisa-sim` respectively. Keeping this crate free of that
//! logic (and of any dependency on the others) is deliberate: it is the one
//! vocabulary every other crate agrees on.

use std::fmt;

/// Identifies a single tensor value across the whole compiled kernel.
///
/// Analogous to an SSA value id. Assigned by `raisa-ir` when a tensor is
/// created (as a kernel input or as the output of an operation) and used as
/// the key everywhere else in the pipeline (scheduler bank assignment,
/// RAISA operands, simulator storage).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TensorId(pub u32);

impl fmt::Display for TensorId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%t{}", self.0)
    }
}

/// A lifetime token `κ` (report Definition 5.1).
///
/// In production RustyAIChip this is derived from `rustc`'s lifetime
/// inference; here it is an opaque id minted once per tensor by
/// `raisa-ir::Graph` and paired with a concrete [`LifetimeInterval`] once the
/// graph is finalized.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LifetimeId(pub u32);

/// The `[start, end]` static-schedule step interval a tensor is live for,
/// inclusive on both ends, measured in dataflow-graph node order (not wall
/// clock cycles — the scheduler is what turns this into pulse-accurate
/// timing, report §5.3 / §6.4).
///
/// This is the concrete artifact that **Conjecture 5.1** claims can drive a
/// feasible static SRAM/photonic-weight-bank allocation when treated as
/// classic interval-graph coloring. See `raisa-scheduler` for the allocator
/// that consumes these intervals, and plan.md §8 for why this remains a
/// conjecture rather than a proven property of Rust's borrow checker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LifetimeInterval {
    pub start: u32,
    pub end: u32,
}

impl LifetimeInterval {
    /// Two intervals overlap (and therefore cannot share the same SRAM bank
    /// or photonic weight-bank slot) iff neither ends before the other
    /// begins.
    pub fn overlaps(&self, other: &LifetimeInterval) -> bool {
        self.start <= other.end && other.start <= self.end
    }
}

/// Identifies the RustCore or photonic tensor core (PTC) that owns a tensor
/// capability (report Definition 5.1: `owner is a RustCore or PTC
/// identifier`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Owner {
    /// One of the tile's scalar/control RustCores, identified by index.
    RustCore(u8),
    /// The tile's shared photonic tensor core.
    Ptc,
    /// Host-side agent-orchestration code running off the hot dataflow path
    /// (report §7: "a restricted, `#[cold]`-annotated dynamic allocation
    /// path exists only for agent-orchestration bookkeeping").
    Host,
}

/// The fractional permission `π` from Definition 5.1.
///
/// `π = 1` is exclusive (read-write) access; `π < 1` is shared read-only
/// access, following the fractional-uniqueness model of Marshall & Orchard
/// cited in the report. We represent `π = 1` as its own variant rather than
/// `Shared(1.0)` so exclusivity can be checked exactly instead of by float
/// comparison.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Permission {
    Exclusive,
    /// `0.0 < fraction < 1.0`.
    Shared(f32),
}

impl Permission {
    pub fn is_exclusive(&self) -> bool {
        matches!(self, Permission::Exclusive)
    }

    /// Whether this permission is sufficient to satisfy a write access.
    /// Only exclusive (`π = 1`) capabilities may be written — this is the
    /// hardware-MMU rule from report §5.2: "the hardware ownership/lifetime
    /// MMU rejects ... a `PHO.MATMUL` write into a buffer held at `π < 1`".
    pub fn allows_write(&self) -> bool {
        self.is_exclusive()
    }
}

/// Where a tensor capability's data physically lives (report §3, Principle
/// 1: "residency class").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Residency {
    /// A specific on-chip SRAM bank, assigned by the static scheduler.
    Sram(BankId),
    /// A specific photonic microring weight-bank slot, assigned by the
    /// static scheduler when a tensor is loaded as PTC weights.
    PhotonicWeightBank(SlotId),
    /// In flight on the RustyLink interconnect between tiles/packages.
    InFlightOnInterconnect,
    /// Not yet placed — the state of every tensor before the static
    /// scheduler runs.
    Unplaced,
}

/// Identifies one SRAM bank within a tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BankId(pub u32);

/// Identifies one photonic microring weight-bank slot within a tile's PTC.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SlotId(pub u32);

/// The statically-known shape of a tensor. RAISA kernels only ever operate
/// on statically-known shapes (report §5: "loops over statically-bounded
/// tensor shapes are unrolled"), so this is a plain `Vec<usize>` of
/// dimension extents rather than anything dynamic.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Shape(pub Vec<usize>);

impl Shape {
    pub fn new(dims: impl Into<Vec<usize>>) -> Self {
        Shape(dims.into())
    }

    /// Total element count, i.e. the product of all dimension extents.
    pub fn num_elements(&self) -> usize {
        self.0.iter().product()
    }

    pub fn rank(&self) -> usize {
        self.0.len()
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "(")?;
        for (i, d) in self.0.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{d}")?;
        }
        write!(f, ")")
    }
}

/// The element datatype of a tensor. RustyAIChip's photonic core targets
/// low-bit-width formats (report §6.3); the electronic side accumulates at
/// higher precision. This enum only lists what the rest of this workspace
/// actually manipulates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F16,
    Bf16,
    F32,
}

impl DType {
    /// Bytes occupied by one element — used by `raisa-scheduler`'s budget
    /// validation to turn a tensor's shape into an SRAM footprint.
    pub fn size_bytes(&self) -> u64 {
        match self {
            DType::F16 | DType::Bf16 => 2,
            DType::F32 => 4,
        }
    }
}

/// A hardware-resident tensor descriptor: **Definition 5.1** verbatim.
///
/// Every RAISA tensor/photonic instruction takes a `TensorCapability` (or
/// rather, in our encoding, the [`TensorId`] that indexes one) as an
/// operand instead of a raw address — this is what makes buffer overflows
/// and stale-tensor reuse statically rejectable rather than merely
/// runtime-checked (report §5.2, §7).
#[derive(Debug, Clone, PartialEq)]
pub struct TensorCapability {
    pub id: TensorId,
    pub shape: Shape,
    pub dtype: DType,
    pub owner: Owner,
    pub lifetime: LifetimeId,
    pub permission: Permission,
    pub residency: Residency,
}

impl TensorCapability {
    /// Convenience constructor used by `raisa-ir` when a tensor is first
    /// created; residency starts `Unplaced` because only the static
    /// scheduler (not the graph builder) decides where a tensor lives.
    pub fn new(
        id: TensorId,
        shape: Shape,
        dtype: DType,
        owner: Owner,
        lifetime: LifetimeId,
        permission: Permission,
    ) -> Self {
        TensorCapability {
            id,
            shape,
            dtype,
            owner,
            lifetime,
            permission,
            residency: Residency::Unplaced,
        }
    }
}

/// A tile's hardware resource budget — a direct encoding of report **Table
/// 1** ("Illustrative single-tile resource budget (engineering target, not
/// fabricated)"). This is the Phase 2 ("electronic tile") software
/// stand-in this workspace uses: rather than fabricating and measuring a
/// real tile, [`TileBudget`] lets the rest of the pipeline (in particular
/// `raisa-scheduler`'s budget validation) check a compiled kernel against
/// the *declared* target capacity, so "does this kernel fit a RustyAIChip
/// tile" has a concrete, checkable answer even before Phase 2 hardware
/// exists.
///
/// Every field defaults to Table 1's own numbers; override them to model a
/// smaller/larger tile design point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TileBudget {
    /// Table 1: "RustCores per tile — 4".
    pub rust_cores: u32,
    /// Table 1: "SRAM per tile — 24 MiB". Stored in bytes.
    pub sram_bytes: u64,
    /// Table 1: "Photonic Tensor Core — 64 x 64 MZI mesh". The mesh's
    /// spatial width, i.e. how many co-propagating optical channels one
    /// weight-bank slot can hold at once (report §6.2).
    pub mesh_width: u32,
    /// Table 1: "... 32 WDM channels".
    pub wdm_channels: u32,
    /// Table 1: "Tiles per die — 16".
    pub tiles_per_die: u32,
    /// Table 1: "Dies per package (chiplet) — 4".
    pub dies_per_package: u32,
    /// How many photonic microring weight-bank slots one tile's PTC
    /// exposes. **Not** an explicit figure in report Table 1 (the table
    /// describes the mesh/WDM geometry but not a discrete slot count) —
    /// this is this workspace's own engineering assumption, kept as a
    /// field on `TileBudget` (rather than hard-coded in the scheduler) so
    /// it stays visible as exactly that: an assumption, overridable once a
    /// real Phase 1/2 design point picks a real number.
    pub photonic_weight_slots: u32,
}

impl Default for TileBudget {
    /// Report Table 1's illustrative engineering target, verbatim.
    fn default() -> Self {
        TileBudget {
            rust_cores: 4,
            sram_bytes: 24 * 1024 * 1024,
            mesh_width: 64,
            wdm_channels: 32,
            tiles_per_die: 16,
            dies_per_package: 4,
            photonic_weight_slots: 8,
        }
    }
}

impl TileBudget {
    /// Total tiles in one package: `tiles_per_die * dies_per_package`
    /// (report Table 1 + §11.1's chiplet plan).
    pub fn tiles_per_package(&self) -> u32 {
        self.tiles_per_die * self.dies_per_package
    }

    /// The maximum number of elements one photonic weight-bank slot can
    /// hold loaded simultaneously: the mesh width times the WDM channel
    /// count (report §6.2: "a 64-wide spatial mesh x 32-wide WDM gives
    /// 2048-wide parallel MAC issue per photonic clock").
    pub fn elements_per_pulse(&self) -> u32 {
        self.mesh_width * self.wdm_channels
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_num_elements_is_product_of_dims() {
        let s = Shape::new(vec![128, 64]);
        assert_eq!(s.num_elements(), 128 * 64);
        assert_eq!(s.rank(), 2);
    }

    #[test]
    fn overlapping_intervals_are_detected_symmetrically() {
        let a = LifetimeInterval { start: 0, end: 5 };
        let b = LifetimeInterval { start: 5, end: 9 };
        let c = LifetimeInterval { start: 6, end: 9 };
        assert!(a.overlaps(&b) && b.overlaps(&a), "touching at a boundary step still counts as overlapping (both are live during step 5)");
        assert!(!a.overlaps(&c) && !c.overlaps(&a), "disjoint intervals must not overlap");
    }

    #[test]
    fn only_exclusive_permission_allows_writes() {
        assert!(Permission::Exclusive.allows_write());
        assert!(!Permission::Shared(0.5).allows_write());
    }

    #[test]
    fn default_tile_budget_matches_report_table_1() {
        let budget = TileBudget::default();
        assert_eq!(budget.rust_cores, 4);
        assert_eq!(budget.sram_bytes, 24 * 1024 * 1024);
        assert_eq!(budget.mesh_width, 64);
        assert_eq!(budget.wdm_channels, 32);
        assert_eq!(budget.tiles_per_package(), 16 * 4);
        assert_eq!(budget.elements_per_pulse(), 64 * 32);
    }

    #[test]
    fn dtype_byte_sizes_are_correct() {
        assert_eq!(DType::F16.size_bytes(), 2);
        assert_eq!(DType::Bf16.size_bytes(), 2);
        assert_eq!(DType::F32.size_bytes(), 4);
    }
}
