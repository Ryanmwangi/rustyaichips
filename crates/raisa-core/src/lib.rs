//! `raisa-core` — the RustyAIChip SDK.
//!
//! This is the crate a kernel author actually depends on. It provides the
//! fluent [`Tensor`] API and [`KernelBuilder`] that report Listing 1's
//! example kernel is written against:
//!
//! ```text
//! #[raisa_kernel(photonic)]
//! fn attention_scores<'k>(
//!     q: Tensor<'k, f16, (128, 64)>, // owned, exclusive
//!     k: Tensor<'k, f16, (128, 64)>, // borrowed, shared
//! ) -> Tensor<'k, f16, (128, 128)> {
//!     q.matmul_transposed(&k)
//! }
//! ```
//!
//! The equivalent, runnable code against this crate is:
//!
//! ```
//! use raisa_core::{KernelBuilder, DType, Permission, Shape};
//!
//! let builder = KernelBuilder::new();
//! let q = builder.input(Shape::new(vec![128, 64]), DType::F16, Permission::Exclusive);
//! let k = builder.input(Shape::new(vec![128, 64]), DType::F16, Permission::Shared(0.5));
//! let scores = q.matmul_transposed(&k).unwrap();
//! builder.mark_output(&scores).unwrap();
//!
//! let compiled = builder.compile(&Default::default()).unwrap();
//! assert!(!compiled.program.is_empty());
//! ```
//!
//! ## What `#[raisa_kernel(photonic)]` would really do, and why it isn't here
//!
//! In production RustyAIChip, `#[raisa_kernel(photonic)]` is a `rustc`
//! attribute that `rustc_codegen_raisa` recognizes while lowering MIR: the
//! function's ordinary Rust body (using ordinary `Tensor<'a, T, Shape>`
//! method calls) is compiled the normal way, and the backend reads real
//! borrow-checker lifetime data for its parameters and locals directly out
//! of `rustc`.
//!
//! Building that — a real `rustc` codegen backend, hooked into
//! `rustc_codegen_raisa`, that intercepts MIR — is a project on the order
//! of months of dedicated compiler-engineering effort against unstable
//! `rustc` internals, not something any codebase can respondibly claim to
//! deliver as one part of a larger software stack. **This crate provides
//! the same downstream artifact** (a finalized `raisa_ir::Graph` with
//! computed lifetime intervals) **through an explicit builder API
//! instead**, so every crate downstream of the front end — `raisa-ir`,
//! `raisa-scheduler`, `raisa-isa`, `raisa-sim`, `raisa-runtime` — can be
//! fully implemented and exercised today.
//!
//! `KernelBuilder::input`'s `Permission` argument is the one piece of
//! information a real `#[raisa_kernel]` macro would infer automatically
//! from whether a parameter is taken by value (`Permission::Exclusive`)
//! or by shared reference (`Permission::Shared`) — the example above
//! still has the kernel author state it directly, as a plain argument.
//! **That specific gap now has a real, non-hand-typed alternative**: the
//! sibling crate `raisa-frontend` derives it by actually compiling an
//! ordinary Rust function signature with the real, unmodified `rustc`
//! and reading whether each parameter was by-value or by-reference out
//! of the compiler's own output — see `raisa-frontend`'s module docs and
//! its `examples/attention_scores.rs` for the full loop (real signature
//! in, real `Permission`s out, straight into `KernelBuilder::input`
//! exactly as here). It does not touch the larger gap: a full
//! `rustc_codegen_raisa` backend that also compiles a kernel's *body*
//! automatically is still not implemented, for the reasons below.
//!
//! See the root README's "Scope and honesty" section for the full picture
//! of what is and is not implemented in this workspace.

use raisa_ir::Graph;
use raisa_isa::Program;
use raisa_scheduler::{alloc, codegen, SchedulerError};
use raisa_types::{LifetimeInterval, TensorId};
use std::cell::RefCell;
use std::fmt;
use std::rc::Rc;

// Re-exported so a kernel author only ever needs `use raisa_core::*` (or
// the specific names above) rather than also depending on raisa-types,
// raisa-ir, raisa-isa and raisa-scheduler directly.
pub use raisa_ir::IrError;
pub use raisa_isa::Instruction;
pub use raisa_scheduler::SchedulerConfig;
pub use raisa_types::{DType, Permission, Shape};

/// Errors a kernel author can hit while building or compiling a kernel.
/// Wraps the lower-level errors from `raisa-ir` and `raisa-scheduler` so
/// this crate is the only one most callers need to `match` on.
#[derive(Debug)]
pub enum CoreError {
    Ir(IrError),
    Scheduler(SchedulerError),
    /// Two `Tensor`s built from different `KernelBuilder`s were combined
    /// in one operation. Each `Tensor` carries a handle into a specific
    /// `raisa_ir::Graph`; mixing graphs would silently produce a tensor id
    /// that means something different in each one.
    CrossGraphOperand,
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CoreError::Ir(e) => write!(f, "{e}"),
            CoreError::Scheduler(e) => write!(f, "{e}"),
            CoreError::CrossGraphOperand => {
                write!(f, "operands belong to different KernelBuilder graphs")
            }
        }
    }
}

impl std::error::Error for CoreError {}

impl From<IrError> for CoreError {
    fn from(e: IrError) -> Self {
        CoreError::Ir(e)
    }
}

impl From<SchedulerError> for CoreError {
    fn from(e: SchedulerError) -> Self {
        CoreError::Scheduler(e)
    }
}

/// A tensor value inside one kernel under construction.
///
/// Plays the role of report Listing 1's `raisa_core::Tensor<'a, T, Shape>`.
/// Cloning a `Tensor` is cheap (it is a handle: a shared pointer to the
/// underlying graph plus a tensor id), matching how the real type is a
/// lightweight capability rather than an owner of bulk tensor data — the
/// data itself only exists once the compiled kernel actually runs, in
/// `raisa-sim`.
#[derive(Clone)]
pub struct Tensor {
    graph: Rc<RefCell<Graph>>,
    handle: raisa_ir::TensorHandle,
}

impl Tensor {
    pub fn id(&self) -> TensorId {
        self.handle.id
    }

    pub fn dtype(&self) -> DType {
        self.handle.dtype
    }

    pub fn shape(&self) -> Shape {
        self.graph.borrow().tensors()[&self.handle.id].shape.clone()
    }

    /// Every binary op must check both operands were built by the same
    /// `KernelBuilder` before touching the shared `Graph`.
    fn check_same_graph(&self, other: &Tensor) -> Result<(), CoreError> {
        if Rc::ptr_eq(&self.graph, &other.graph) {
            Ok(())
        } else {
            Err(CoreError::CrossGraphOperand)
        }
    }

    /// `A(M,K) x B(K,N) -> C(M,N)`, routed through the photonic tensor core.
    pub fn matmul(&self, other: &Tensor) -> Result<Tensor, CoreError> {
        self.check_same_graph(other)?;
        let out = self
            .graph
            .borrow_mut()
            .matmul(self.handle, other.handle)?;
        Ok(Tensor {
            graph: self.graph.clone(),
            handle: out,
        })
    }

    /// `A(M,K) x B(N,K)^T -> C(M,N)` — report Listing 1's `attention_scores`.
    pub fn matmul_transposed(&self, other: &Tensor) -> Result<Tensor, CoreError> {
        self.check_same_graph(other)?;
        let out = self
            .graph
            .borrow_mut()
            .matmul_transposed(self.handle, other.handle)?;
        Ok(Tensor {
            graph: self.graph.clone(),
            handle: out,
        })
    }

    pub fn softmax(&self) -> Result<Tensor, CoreError> {
        self.unary(Graph::softmax)
    }

    pub fn layer_norm(&self) -> Result<Tensor, CoreError> {
        self.unary(Graph::layer_norm)
    }

    pub fn gelu(&self) -> Result<Tensor, CoreError> {
        self.unary(Graph::gelu)
    }

    pub fn rms_norm(&self) -> Result<Tensor, CoreError> {
        self.unary(Graph::rms_norm)
    }

    pub fn rope(&self) -> Result<Tensor, CoreError> {
        self.unary(Graph::rope)
    }

    fn unary(
        &self,
        op: impl FnOnce(&mut Graph, raisa_ir::TensorHandle) -> Result<raisa_ir::TensorHandle, IrError>,
    ) -> Result<Tensor, CoreError> {
        let out = op(&mut self.graph.borrow_mut(), self.handle)?;
        Ok(Tensor {
            graph: self.graph.clone(),
            handle: out,
        })
    }
}

/// Builds one kernel's RAIR graph and drives it through the rest of the
/// compilation pipeline. Roughly: "the compiler, from a kernel author's
/// point of view."
pub struct KernelBuilder {
    graph: Rc<RefCell<Graph>>,
}

impl Default for KernelBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelBuilder {
    pub fn new() -> Self {
        KernelBuilder {
            graph: Rc::new(RefCell::new(Graph::new())),
        }
    }

    /// Declare a kernel input tensor. `permission` is `Exclusive` for a
    /// tensor moved into the kernel by value, or `Shared(fraction)` for
    /// one taken by reference (report Definition 5.1's `π`).
    pub fn input(&self, shape: Shape, dtype: DType, permission: Permission) -> Tensor {
        let handle = self.graph.borrow_mut().input(shape, dtype, permission);
        Tensor {
            graph: self.graph.clone(),
            handle,
        }
    }

    /// Mark `t` as one of this kernel's return values, keeping it alive
    /// through the end of the compiled program instead of being killed as
    /// soon as its last in-kernel use ends.
    pub fn mark_output(&self, t: &Tensor) -> Result<(), CoreError> {
        Ok(self.graph.borrow_mut().mark_output(t.handle)?)
    }

    /// Run the rest of the compilation pipeline over this kernel's graph:
    /// finalize lifetime intervals, validate, statically schedule (report
    /// §5.3), and lower to RAISA (report §10.2 steps 3-4).
    pub fn compile(&self, config: &SchedulerConfig) -> Result<CompiledKernel, CoreError> {
        self.graph.borrow_mut().finalize();
        let graph = self.graph.borrow();
        graph.validate()?;
        let schedule = alloc::schedule(&graph, config)?;
        let program = codegen::lower(&graph, &schedule, config);
        let outputs = graph.outputs().to_vec();
        let lifetimes = graph.lifetimes()?.clone();
        Ok(CompiledKernel {
            program,
            outputs,
            lifetimes,
        })
    }
}

/// The final artifact of compiling one kernel: a RAISA program ready to
/// hand to `raisa-sim` (or, eventually, real hardware), plus the metadata
/// callers need to interpret it.
#[derive(Debug, Clone)]
pub struct CompiledKernel {
    pub program: Program,
    /// Which tensor ids are this kernel's return values.
    pub outputs: Vec<TensorId>,
    /// Every tensor's computed lifetime interval, kept around for
    /// diagnostics/visualization tooling.
    pub lifetimes: std::collections::HashMap<TensorId, LifetimeInterval>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_scores_kernel_compiles_end_to_end() {
        let builder = KernelBuilder::new();
        let q = builder.input(Shape::new(vec![128, 64]), DType::F16, Permission::Exclusive);
        let k = builder.input(Shape::new(vec![128, 64]), DType::F16, Permission::Shared(0.5));
        let scores = q.matmul_transposed(&k).unwrap();
        assert_eq!(scores.shape(), Shape::new(vec![128, 128]));
        builder.mark_output(&scores).unwrap();

        let compiled = builder.compile(&SchedulerConfig::default()).unwrap();
        assert_eq!(compiled.outputs, vec![scores.id()]);
        assert!(compiled
            .program
            .instructions
            .iter()
            .any(|i| matches!(i, Instruction::PhoMatmul { .. })));
    }

    #[test]
    fn operands_from_different_builders_are_rejected() {
        let builder_a = KernelBuilder::new();
        let builder_b = KernelBuilder::new();
        let a = builder_a.input(Shape::new(vec![2, 2]), DType::F32, Permission::Exclusive);
        let b = builder_b.input(Shape::new(vec![2, 2]), DType::F32, Permission::Exclusive);
        assert!(matches!(a.matmul(&b), Err(CoreError::CrossGraphOperand)));
    }

    #[test]
    fn a_full_transformer_style_block_compiles() {
        // q @ k^T -> softmax -> @ v -> layer_norm, exercising every op
        // category (photonic matmuls + electronic non-linear units) in one
        // kernel, matching report §3 Principle 3's intended split.
        let builder = KernelBuilder::new();
        let q = builder.input(Shape::new(vec![128, 64]), DType::F16, Permission::Exclusive);
        let k = builder.input(Shape::new(vec![128, 64]), DType::F16, Permission::Shared(0.5));
        let v = builder.input(Shape::new(vec![128, 64]), DType::F16, Permission::Shared(0.5));

        let scores = q.matmul_transposed(&k).unwrap();
        let weights = scores.softmax().unwrap();
        let context = weights.matmul(&v).unwrap();
        let out = context.layer_norm().unwrap();
        builder.mark_output(&out).unwrap();

        let compiled = builder
            .compile(&SchedulerConfig {
                num_sram_banks: 8,
                num_photonic_slots: 4,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(out.shape(), Shape::new(vec![128, 64]));
        assert_eq!(compiled.outputs, vec![out.id()]);
    }
}
