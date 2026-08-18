//! `raisa-ir` — RAIR, the RustyAI Intermediate Representation.
//!
//! RAIR is described in report §10.2 (compilation pipeline step 2) as
//! "a dataflow-graph IR whose nodes are RAISA tensor/photonic operations and
//! whose edges carry the borrow-checker-derived lifetime intervals of
//! Conjecture 5.1." That is exactly what [`Graph`] is: a straight-line
//! sequence of [`Node`]s (tensor/photonic and non-linear operations, report
//! §5.1 items 4 and 5), each consuming and producing [`raisa_types::TensorId`]s,
//! plus a per-tensor [`raisa_types::LifetimeInterval`] computed by
//! [`Graph::finalize`].
//!
//! ## A note on where the lifetime intervals come from
//!
//! In production RustyAIChip, `rustc_codegen_raisa` reads real lifetime
//! information straight out of `rustc`'s (unmodified) borrow checker while
//! lowering MIR (report §2.3, §10.2 step 1–2). This workspace does not fork
//! or hook into `rustc`'s internals — writing a real `rustc_codegen_raisa`
//! backend is a multi-month systems effort in its own right (see the
//! "Scope and honesty" section of the root README).
//!
//! Instead, [`Graph::finalize`] computes an *equivalent* interval directly
//! from the dataflow graph's def-use chains: a tensor's lifetime is
//! `[creation step, last use step]`, which is precisely what a borrow
//! checker's liveness analysis would report for a value used only in
//! straight-line code with no re-borrowing. This lets every downstream
//! crate (`raisa-scheduler`, `raisa-isa`, `raisa-sim`) — and Conjecture
//! 5.1's central claim that such intervals drive a feasible static
//! schedule — be exercised faithfully today. Swapping this module out for
//! one fed by real `rustc` MIR lifetime data later would not require
//! changing any downstream crate, because they only ever consume
//! [`LifetimeInterval`] values, never how they were computed.
//!
//! RAIR intentionally does **not** yet model the recurrent/looped case
//! (autoregressive decode with a growing KV-cache) — that is Open Problem
//! 5.1 in the report and is tracked, unsolved, in plan.md §8. Every graph
//! built here is acyclic straight-line code, matching the scope Conjecture
//! 5.1 itself is stated for.

use raisa_types::{
    DType, LifetimeId, LifetimeInterval, Owner, Permission, Shape, TensorCapability, TensorId,
};
use std::collections::HashMap;
use std::fmt;

/// Identifies one operation node in the graph, in build order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId(pub u32);

/// The operation an RAIR node performs. Mirrors report §5.1's instruction
/// classes 4 ("Tensor/photonic") and 5 ("Non-linear") — the two classes
/// that ever appear inside a compiled kernel's dataflow body. Ownership/
/// lifetime instructions (class 1) and static-dataflow instructions (class
/// 3) are not graph nodes: they are inserted by `raisa-scheduler` around
/// tensor lifetimes when lowering to RAISA, exactly as the report frames
/// them ("configure the schedule ROM", not user-visible dataflow).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpKind {
    /// `A(M,K) x B(K,N) -> C(M,N)`, routed through the photonic tensor core.
    MatMul,
    /// `A(M,K) x B(N,K)^T -> C(M,N)` — the attention `QK^T` pattern from
    /// report Listing 1.
    MatMulTransposed,
    /// Shape-preserving, routed through the electronic non-linear unit.
    Softmax,
    LayerNorm,
    Gelu,
    RmsNorm,
    Rope,
}

impl OpKind {
    /// True for ops routed through the photonic tensor core (report §3,
    /// Principle 3), false for ops routed through the electronic
    /// non-linear/norm/softmax unit.
    pub fn is_photonic(&self) -> bool {
        matches!(self, OpKind::MatMul | OpKind::MatMulTransposed)
    }
}

impl fmt::Display for OpKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            OpKind::MatMul => "matmul",
            OpKind::MatMulTransposed => "matmul_transposed",
            OpKind::Softmax => "softmax",
            OpKind::LayerNorm => "layer_norm",
            OpKind::Gelu => "gelu",
            OpKind::RmsNorm => "rms_norm",
            OpKind::Rope => "rope",
        };
        write!(f, "{s}")
    }
}

/// One RAIR dataflow node: `output = kind(inputs...)`.
#[derive(Debug, Clone)]
pub struct Node {
    pub id: NodeId,
    pub kind: OpKind,
    pub inputs: Vec<TensorId>,
    pub output: TensorId,
    /// This node's position in build order. Used as the "step" axis for
    /// lifetime-interval computation; the scheduler (not this crate) turns
    /// step order into pulse-accurate cycle timing.
    pub step: u32,
}

/// Errors raised while building or validating a RAIR graph.
#[derive(Debug, Clone, PartialEq)]
pub enum IrError {
    /// The two operand shapes are not compatible with the requested op,
    /// e.g. a matmul whose inner dimensions disagree.
    ShapeMismatch {
        op: OpKind,
        lhs: Shape,
        rhs: Shape,
    },
    /// An operand's permission is insufficient for how it is being used —
    /// the software analogue of the hardware MMU rejection described in
    /// report §5.2.
    PermissionDenied { tensor: TensorId, reason: &'static str },
    /// A tensor handle was used that this graph did not create (e.g. one
    /// built by a different `Graph`).
    UnknownTensor(TensorId),
    /// `finalize`/`validate` was called out of order.
    NotFinalized,
}

impl fmt::Display for IrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IrError::ShapeMismatch { op, lhs, rhs } => {
                write!(f, "shape mismatch in {op}: lhs={lhs}, rhs={rhs}")
            }
            IrError::PermissionDenied { tensor, reason } => {
                write!(f, "permission denied for {tensor}: {reason}")
            }
            IrError::UnknownTensor(t) => write!(f, "unknown tensor {t}"),
            IrError::NotFinalized => write!(f, "graph has not been finalized yet"),
        }
    }
}

impl std::error::Error for IrError {}

/// A handle to a tensor produced (or accepted as input) by a [`Graph`].
///
/// This is the ergonomic, `Copy`-able value that `raisa-core`'s kernel
/// builder API hands back to kernel authors — it plays the role of
/// `raisa_core::Tensor<'a, T, Shape>` from report Listing 1, minus the
/// compile-time shape/lifetime checking that real `rustc` integration would
/// add (see `raisa-core`'s module docs for how the SDK layers ergonomics on
/// top of this).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorHandle {
    pub id: TensorId,
    pub dtype: DType,
}

/// A straight-line RAIR dataflow graph under construction.
///
/// Every tensor a `Graph` creates (whether a kernel input or an op's
/// output) is assigned a fresh [`TensorId`] and appears as the `output` of
/// **at most one** node — this is the single-writer/affine-move discipline
/// from report §2.3 ("Move semantics ⇒ single-writer buffer discipline"),
/// enforced here simply by construction: there is no API to mutate an
/// existing tensor in place, only to produce a new one.
pub struct Graph {
    pub nodes: Vec<Node>,
    tensors: HashMap<TensorId, TensorCapability>,
    /// Step at which each tensor was created (0 for kernel inputs, else the
    /// step of the node that produced it).
    created_at: HashMap<TensorId, u32>,
    /// Tensors explicitly marked as kernel outputs via [`Graph::mark_output`];
    /// kept alive through the end of the kernel (report's `PHO.DRAIN`
    /// pattern) regardless of whether anything downstream reads them.
    outputs: Vec<TensorId>,
    next_tensor_id: u32,
    next_lifetime_id: u32,
    lifetimes: Option<HashMap<TensorId, LifetimeInterval>>,
}

impl Default for Graph {
    fn default() -> Self {
        Self::new()
    }
}

impl Graph {
    pub fn new() -> Self {
        Graph {
            nodes: Vec::new(),
            tensors: HashMap::new(),
            created_at: HashMap::new(),
            outputs: Vec::new(),
            next_tensor_id: 0,
            next_lifetime_id: 0,
            lifetimes: None,
        }
    }

    fn fresh_tensor_id(&mut self) -> TensorId {
        let id = TensorId(self.next_tensor_id);
        self.next_tensor_id += 1;
        id
    }

    fn fresh_lifetime_id(&mut self) -> LifetimeId {
        let id = LifetimeId(self.next_lifetime_id);
        self.next_lifetime_id += 1;
        id
    }

    /// Declare a kernel input tensor, created at step 0, owned by the host
    /// (it comes from outside the kernel) with the given permission — the
    /// RAIR equivalent of a `Tensor<'k, T, Shape>` parameter in report
    /// Listing 1 (`q: ... // owned, exclusive` / `k: ... // borrowed,
    /// shared`).
    pub fn input(&mut self, shape: Shape, dtype: DType, permission: Permission) -> TensorHandle {
        let id = self.fresh_tensor_id();
        let lifetime = self.fresh_lifetime_id();
        let cap = TensorCapability::new(id, shape, dtype, Owner::Host, lifetime, permission);
        self.tensors.insert(id, cap);
        self.created_at.insert(id, 0);
        TensorHandle { id, dtype }
    }

    /// Mark a tensor as one of this kernel's outputs, keeping it alive
    /// (for lifetime-interval purposes) through the final step of the
    /// kernel even if no later node reads it — it must still survive to be
    /// drained/returned to the caller.
    pub fn mark_output(&mut self, t: TensorHandle) -> Result<(), IrError> {
        if !self.tensors.contains_key(&t.id) {
            return Err(IrError::UnknownTensor(t.id));
        }
        self.outputs.push(t.id);
        Ok(())
    }

    fn shape_of(&self, id: TensorId) -> Result<&Shape, IrError> {
        self.tensors
            .get(&id)
            .map(|c| &c.shape)
            .ok_or(IrError::UnknownTensor(id))
    }

    /// Internal helper: register a new op node and its freshly-created
    /// output tensor. `output_owner` follows report §3 Principle 3
    /// (photonic ops are PTC-owned results; non-linear ops are owned by the
    /// electronic side, modeled here as `RustCore(0)`).
    fn push_op(
        &mut self,
        kind: OpKind,
        inputs: Vec<TensorId>,
        output_shape: Shape,
        output_dtype: DType,
    ) -> TensorHandle {
        let step = (self.nodes.len() + 1) as u32;
        let out_id = self.fresh_tensor_id();
        let lifetime = self.fresh_lifetime_id();
        let owner = if kind.is_photonic() {
            Owner::Ptc
        } else {
            Owner::RustCore(0)
        };
        // Every op produces a brand-new, exclusively-owned tensor — RAIR
        // never mutates an operand in place.
        let cap = TensorCapability::new(out_id, output_shape, output_dtype, owner, lifetime, Permission::Exclusive);
        self.tensors.insert(out_id, cap);
        self.created_at.insert(out_id, step);
        self.nodes.push(Node {
            id: NodeId(self.nodes.len() as u32),
            kind,
            inputs,
            output: out_id,
            step,
        });
        TensorHandle {
            id: out_id,
            dtype: output_dtype,
        }
    }

    /// `A(M,K) x B(K,N) -> C(M,N)`.
    pub fn matmul(&mut self, a: TensorHandle, b: TensorHandle) -> Result<TensorHandle, IrError> {
        let (m, k) = self.dims2(a.id)?;
        let (k2, n) = self.dims2(b.id)?;
        if k != k2 {
            return Err(IrError::ShapeMismatch {
                op: OpKind::MatMul,
                lhs: self.shape_of(a.id)?.clone(),
                rhs: self.shape_of(b.id)?.clone(),
            });
        }
        Ok(self.push_op(OpKind::MatMul, vec![a.id, b.id], Shape::new(vec![m, n]), a.dtype))
    }

    /// `A(M,K) x B(N,K)^T -> C(M,N)` — report Listing 1's `attention_scores`.
    pub fn matmul_transposed(
        &mut self,
        a: TensorHandle,
        b: TensorHandle,
    ) -> Result<TensorHandle, IrError> {
        let (m, k) = self.dims2(a.id)?;
        let (n, k2) = self.dims2(b.id)?;
        if k != k2 {
            return Err(IrError::ShapeMismatch {
                op: OpKind::MatMulTransposed,
                lhs: self.shape_of(a.id)?.clone(),
                rhs: self.shape_of(b.id)?.clone(),
            });
        }
        Ok(self.push_op(
            OpKind::MatMulTransposed,
            vec![a.id, b.id],
            Shape::new(vec![m, n]),
            a.dtype,
        ))
    }

    fn dims2(&self, id: TensorId) -> Result<(usize, usize), IrError> {
        let shape = self.shape_of(id)?;
        if shape.rank() != 2 {
            return Err(IrError::PermissionDenied {
                tensor: id,
                reason: "only rank-2 tensors are supported by this simplified matmul lowering",
            });
        }
        Ok((shape.0[0], shape.0[1]))
    }

    /// Shape-preserving elementwise/normalization op, routed through the
    /// electronic non-linear unit (report §5.1 class 5).
    fn push_nonlinear(&mut self, kind: OpKind, x: TensorHandle) -> Result<TensorHandle, IrError> {
        let shape = self.shape_of(x.id)?.clone();
        Ok(self.push_op(kind, vec![x.id], shape, x.dtype))
    }

    pub fn softmax(&mut self, x: TensorHandle) -> Result<TensorHandle, IrError> {
        self.push_nonlinear(OpKind::Softmax, x)
    }

    pub fn layer_norm(&mut self, x: TensorHandle) -> Result<TensorHandle, IrError> {
        self.push_nonlinear(OpKind::LayerNorm, x)
    }

    pub fn gelu(&mut self, x: TensorHandle) -> Result<TensorHandle, IrError> {
        self.push_nonlinear(OpKind::Gelu, x)
    }

    pub fn rms_norm(&mut self, x: TensorHandle) -> Result<TensorHandle, IrError> {
        self.push_nonlinear(OpKind::RmsNorm, x)
    }

    pub fn rope(&mut self, x: TensorHandle) -> Result<TensorHandle, IrError> {
        self.push_nonlinear(OpKind::Rope, x)
    }

    /// Read-only access to every tensor capability created so far, keyed by
    /// id. Used by `raisa-scheduler` to look up shapes/permissions when
    /// assigning banks.
    pub fn tensors(&self) -> &HashMap<TensorId, TensorCapability> {
        &self.tensors
    }

    pub fn outputs(&self) -> &[TensorId] {
        &self.outputs
    }

    /// Total number of steps in this graph (i.e. the step index the final
    /// node ran at), used by [`Graph::finalize`] to keep output tensors
    /// alive through the end of the kernel.
    fn last_step(&self) -> u32 {
        self.nodes.len() as u32
    }

    /// Compute a `[creation step, last-use step]` [`LifetimeInterval`] for
    /// every tensor in the graph — the software stand-in for real
    /// borrow-checker lifetime inference described in this module's docs.
    /// Must be called before [`Graph::lifetimes`], [`Graph::validate`], or
    /// handing the graph to `raisa-scheduler`.
    pub fn finalize(&mut self) {
        let mut lifetimes = HashMap::with_capacity(self.tensors.len());
        for (&id, &created) in &self.created_at {
            let mut end = created;
            for node in &self.nodes {
                if node.inputs.contains(&id) {
                    end = end.max(node.step);
                }
            }
            if self.outputs.contains(&id) {
                end = end.max(self.last_step());
            }
            lifetimes.insert(id, LifetimeInterval { start: created, end });
        }
        self.lifetimes = Some(lifetimes);
    }

    /// The lifetime interval computed by [`Graph::finalize`]. Returns
    /// `Err(IrError::NotFinalized)` if called first.
    pub fn lifetimes(&self) -> Result<&HashMap<TensorId, LifetimeInterval>, IrError> {
        self.lifetimes.as_ref().ok_or(IrError::NotFinalized)
    }

    /// Structural + permission validation, standing in for what a real
    /// hardware ownership/lifetime MMU checks statically at compile time
    /// (report §5.2). Two checks are performed:
    ///
    /// 1. **Single-writer**: every [`TensorId`] is the `output` of at most
    ///    one node. This is enforced by construction (there is no mutation
    ///    API), so this check is a defensive assertion rather than
    ///    something that can currently fail — kept because it documents
    ///    the invariant the rest of the pipeline relies on.
    /// 2. **Known operands**: every node's inputs reference tensors this
    ///    graph actually created.
    pub fn validate(&self) -> Result<(), IrError> {
        let mut writer_of: HashMap<TensorId, NodeId> = HashMap::new();
        for node in &self.nodes {
            if writer_of.insert(node.output, node.id).is_some() {
                // Unreachable via the public API today (see doc comment),
                // but if a future op ever grows a way to alias an existing
                // TensorId this turns that bug into a hard error instead of
                // silent data corruption.
                return Err(IrError::PermissionDenied {
                    tensor: node.output,
                    reason: "tensor written by more than one node (violates single-writer discipline)",
                });
            }
            for &input in &node.inputs {
                if !self.tensors.contains_key(&input) {
                    return Err(IrError::UnknownTensor(input));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use raisa_types::DType;

    /// Builds report Listing 1's `attention_scores` kernel: `Q(128,64)` and
    /// `K(128,64)` (owned exclusive / borrowed shared respectively) go
    /// through `matmul_transposed` to produce `scores(128,128)`.
    fn build_attention_scores() -> Graph {
        let mut g = Graph::new();
        let q = g.input(Shape::new(vec![128, 64]), DType::F16, Permission::Exclusive);
        let k = g.input(Shape::new(vec![128, 64]), DType::F16, Permission::Shared(0.5));
        let scores = g.matmul_transposed(q, k).unwrap();
        g.mark_output(scores).unwrap();
        g
    }

    #[test]
    fn attention_scores_has_expected_output_shape() {
        let g = build_attention_scores();
        let out_id = g.outputs()[0];
        let cap = &g.tensors()[&out_id];
        assert_eq!(cap.shape, Shape::new(vec![128, 128]));
    }

    #[test]
    fn mismatched_inner_dims_are_rejected() {
        let mut g = Graph::new();
        let a = g.input(Shape::new(vec![4, 8]), DType::F32, Permission::Exclusive);
        let b = g.input(Shape::new(vec![9, 8]), DType::F32, Permission::Exclusive);
        // a is (4,8), b is (9,8): matmul (not transposed) requires a's inner
        // dim (8) to match b's outer dim (9) - mismatch.
        assert!(matches!(g.matmul(a, b), Err(IrError::ShapeMismatch { .. })));
    }

    #[test]
    fn finalize_computes_tight_lifetime_intervals() {
        let mut g = build_attention_scores();
        g.finalize();
        let lifetimes = g.lifetimes().unwrap();
        // q and k are both created at step 0 and both last used by the
        // single matmul_transposed node at step 1.
        for &id in g.tensors().keys() {
            if g.outputs().contains(&id) {
                continue;
            }
            let interval = lifetimes[&id];
            assert_eq!(interval, LifetimeInterval { start: 0, end: 1 });
        }
        // the output tensor is created at step 1 and, because it is marked
        // as a kernel output, stays alive through the graph's last step.
        let out_id = g.outputs()[0];
        assert_eq!(lifetimes[&out_id], LifetimeInterval { start: 1, end: 1 });
    }

    #[test]
    fn validate_accepts_well_formed_graph() {
        let g = build_attention_scores();
        assert!(g.validate().is_ok());
    }
}
