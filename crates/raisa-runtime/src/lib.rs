//! `raisa-runtime` — the device runtime.
//!
//! Everything below `raisa-sim`'s `Machine` is "the chip"; everything in
//! this crate is "the software that runs alongside a program to manage
//! agent contexts, KV-caches, and tool calls" (report §8, plan.md §5.6).
//! Concretely this crate is the concrete form **Interface D** from
//! plan.md §12 ("Runtime ↔ Hardware: how does software actually control a
//! chip?") takes in code: a small [`Device`] type that loads
//! `raisa_core::CompiledKernel`s and exposes agent-context lifecycle
//! methods, backed by anything implementing [`DeviceBackend`].
//!
//! [`DeviceBackend`] exists specifically so this crate does not hard-code
//! `raisa_sim::Machine` as *the* implementation: today the only backend is
//! the simulator, but the report's own roadmap (Phases 1-4) is about
//! replacing simulated components with real silicon one piece at a time.
//! A future backend that talks to real hardware over some transport only
//! has to implement this same three-method trait; nothing in [`Device`]'s
//! agent-context/KV-cache/tool-call logic would need to change.
//!
//! ## Known limitation: single active kernel per device
//!
//! `raisa_types::TensorId`s are only unique *within* one
//! `raisa_core::KernelBuilder`'s graph (each builder starts counting from
//! zero - see `raisa-ir`'s module docs). Running two independently
//! compiled kernels against the same long-lived [`Device`] can therefore
//! collide (kernel B's tensor 0 overwrites kernel A's tensor 0 in the
//! backend's storage). A production runtime would namespace tensor ids
//! per loaded kernel or per agent context. This workspace's Phase 0 scope
//! (plan.md §15, "Definition of Done") only requires demonstrating the
//! full pipeline end-to-end for one kernel at a time, which does not need
//! that namespacing yet; it is recorded here rather than silently
//! papered over.

use raisa_core::CompiledKernel;
use raisa_isa::{CtxId, Instruction, Program, ToolCallId};
use raisa_sim::{Machine, MachineConfig, SimError};
use raisa_types::TensorId;
use std::collections::HashMap;
use std::fmt;

/// Errors surfaced by [`Device`]. Currently a thin wrapper around
/// [`SimError`]; kept as its own type so callers depending only on
/// `raisa-runtime` don't need a direct `raisa-sim` dependency just to
/// name the error type.
#[derive(Debug, Clone, PartialEq)]
pub enum RuntimeError {
    Backend(SimError),
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RuntimeError::Backend(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for RuntimeError {}

impl From<SimError> for RuntimeError {
    fn from(e: SimError) -> Self {
        RuntimeError::Backend(e)
    }
}

/// Whatever actually executes RAISA instructions. `raisa_sim::Machine` is
/// the only implementation in this workspace; see the module docs for why
/// this is a trait rather than `Device` hard-coding `Machine` directly.
pub trait DeviceBackend {
    /// Run a full compiled program (report §10.2 step 4's output) against
    /// the given kernel-input data.
    fn run_program(
        &mut self,
        program: &Program,
        inputs: HashMap<TensorId, Vec<f32>>,
    ) -> Result<(), RuntimeError>;

    /// Execute one instruction outside the context of a full kernel
    /// program - used for agent-context/KV-cache/tool-call bookkeeping
    /// instructions, which never need a kernel's shape metadata.
    fn dispatch(&mut self, instr: &Instruction) -> Result<(), RuntimeError>;

    /// Read back a tensor's current value.
    fn read(&self, id: TensorId) -> Result<Vec<f32>, RuntimeError>;
}

impl DeviceBackend for Machine {
    fn run_program(
        &mut self,
        program: &Program,
        inputs: HashMap<TensorId, Vec<f32>>,
    ) -> Result<(), RuntimeError> {
        self.run(program, inputs).map_err(Into::into)
    }

    fn dispatch(&mut self, instr: &Instruction) -> Result<(), RuntimeError> {
        // Agent-context/ownership/dataflow instructions never touch shape
        // metadata (see raisa-sim::Machine::execute_instruction's docs),
        // so an empty Program is a safe stand-in here.
        self.execute_instruction(&Program::default(), instr)
            .map_err(Into::into)
    }

    fn read(&self, id: TensorId) -> Result<Vec<f32>, RuntimeError> {
        self.read_tensor(id).map(|s| s.to_vec()).map_err(Into::into)
    }
}

/// A running RustyAIChip device: a backend (by default, the simulator)
/// plus the id allocation needed to hand out fresh [`CtxId`]/[`ToolCallId`]
/// values as a kernel author's application spawns agent contexts and
/// issues tool calls.
pub struct Device<B: DeviceBackend = Machine> {
    backend: B,
    next_ctx: u32,
    next_call: u32,
}

impl Device<Machine> {
    /// Create a device backed by the software simulator.
    pub fn new(config: MachineConfig) -> Self {
        Device {
            backend: Machine::new(config),
            next_ctx: 0,
            next_call: 0,
        }
    }
}

impl<B: DeviceBackend> Device<B> {
    /// Create a device around a custom backend - the extension point a
    /// future real-hardware `DeviceBackend` would use.
    pub fn with_backend(backend: B) -> Self {
        Device {
            backend,
            next_ctx: 0,
            next_call: 0,
        }
    }

    /// Run a compiled kernel (report §10.2's final pipeline output)
    /// against `inputs`, returning every one of the kernel's declared
    /// output tensors.
    pub fn run_kernel(
        &mut self,
        kernel: &CompiledKernel,
        inputs: HashMap<TensorId, Vec<f32>>,
    ) -> Result<HashMap<TensorId, Vec<f32>>, RuntimeError> {
        self.backend.run_program(&kernel.program, inputs)?;
        let mut outputs = HashMap::with_capacity(kernel.outputs.len());
        for &id in &kernel.outputs {
            outputs.insert(id, self.backend.read(id)?);
        }
        Ok(outputs)
    }

    pub fn read_tensor(&self, id: TensorId) -> Result<Vec<f32>, RuntimeError> {
        self.backend.read(id)
    }

    /// Allocate and spawn a new agent context (report §8: `CTX.SPAWN`) -
    /// its own KV-cache/scratch region with its own lifetime.
    pub fn spawn_context(&mut self) -> Result<CtxId, RuntimeError> {
        let ctx = CtxId(self.next_ctx);
        self.next_ctx += 1;
        self.backend.dispatch(&Instruction::CtxSpawn { ctx })?;
        Ok(ctx)
    }

    /// Fork a new context from an existing one's current state (report
    /// §8: `CTX.SNAPSHOT`) - cheap rollback/branching for tree-of-thought
    /// or best-of-n agent search, without copying model weights.
    pub fn snapshot_context(&mut self, of: CtxId) -> Result<CtxId, RuntimeError> {
        let ctx = CtxId(self.next_ctx);
        self.next_ctx += 1;
        self.backend
            .dispatch(&Instruction::CtxSnapshot { ctx, snapshot_of: of })?;
        Ok(ctx)
    }

    /// Pin a context's KV-cache tensor in fast on-chip SRAM.
    pub fn kv_pin(&mut self, ctx: CtxId, tensor: TensorId) -> Result<(), RuntimeError> {
        self.backend.dispatch(&Instruction::CtxKvPin { ctx, tensor })
    }

    /// Evict a context's KV-cache tensor to off-chip storage. Per report
    /// §8 this always goes through the `KILL`-tagged path, so the
    /// evicted tensor id becomes permanently unreadable afterward - a
    /// real re-fetch would arrive as a *new* tensor capability, not a
    /// revival of the old one.
    pub fn kv_evict(&mut self, ctx: CtxId, tensor: TensorId) -> Result<(), RuntimeError> {
        self.backend
            .dispatch(&Instruction::CtxKvEvict { ctx, tensor })
    }

    /// Issue a tool call on behalf of `ctx` (report §8 / Remark 8.1:
    /// `TOOLCALL.ISSUE`), yielding its PTC time-slice back to the static
    /// scheduler for other concurrent contexts. Returns a handle to pass
    /// to [`Device::await_tool_call`] once the tool's result is ready.
    pub fn issue_tool_call(&mut self, ctx: CtxId) -> Result<ToolCallId, RuntimeError> {
        let call = ToolCallId(self.next_call);
        self.next_call += 1;
        self.backend
            .dispatch(&Instruction::ToolcallIssue { ctx, call })?;
        Ok(call)
    }

    /// Resume `ctx` deterministically now that `call`'s result is
    /// available (report §8: `TOOLCALL.AWAIT`), making `result` readable
    /// as `into`.
    ///
    /// A real chip receives the tool result over RustyLink as an
    /// ownership-tagged capability that the destination tile's MMU
    /// re-validates on arrival (report §9); this simulated runtime models
    /// that same "the result becomes a freshly-acquired tensor" step, but
    /// the actual bytes are supplied directly by the caller since there is
    /// no real external tool or network transport in this workspace.
    pub fn await_tool_call(
        &mut self,
        ctx: CtxId,
        call: ToolCallId,
        into: TensorId,
        result: Vec<f32>,
    ) -> Result<(), RuntimeError> {
        self.backend
            .dispatch(&Instruction::ToolcallAwait { ctx, call })?;
        let mut program = Program::default();
        program.push(Instruction::OwnAcquire { tensor: into });
        program.push(Instruction::LftBegin { tensor: into });
        let mut inputs = HashMap::new();
        inputs.insert(into, result);
        self.backend.run_program(&program, inputs)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use raisa_core::{DType, KernelBuilder, Permission, SchedulerConfig, Shape};

    #[test]
    fn running_a_compiled_attention_kernel_produces_readable_output() {
        let builder = KernelBuilder::new();
        let q = builder.input(Shape::new(vec![2, 2]), DType::F32, Permission::Exclusive);
        let k = builder.input(Shape::new(vec![2, 2]), DType::F32, Permission::Shared(0.5));
        let scores = q.matmul_transposed(&k).unwrap();
        builder.mark_output(&scores).unwrap();
        let kernel = builder.compile(&SchedulerConfig::default()).unwrap();

        let mut device = Device::new(MachineConfig {
            adc_bits: 16,
            ..Default::default()
        });
        let mut inputs = HashMap::new();
        inputs.insert(q.id(), vec![1.0, 2.0, 3.0, 4.0]);
        inputs.insert(k.id(), vec![5.0, 6.0, 7.0, 8.0]);

        let outputs = device.run_kernel(&kernel, inputs).unwrap();
        let result = &outputs[&scores.id()];
        // A(2,2) x B(2,2)^T reference: [1,2;3,4] x [5,6;7,8]^T = [17,23;39,53]
        let expected = [17.0, 23.0, 39.0, 53.0];
        for (got, want) in result.iter().zip(expected.iter()) {
            assert!((got - want).abs() < 0.5);
        }
    }

    #[test]
    fn agent_context_and_tool_call_lifecycle() {
        let mut device = Device::new(MachineConfig::default());
        let ctx = device.spawn_context().unwrap();

        let call = device.issue_tool_call(ctx).unwrap();
        let result_tensor = TensorId(1000); // an id not used by any kernel in this test
        device
            .await_tool_call(ctx, call, result_tensor, vec![42.0])
            .unwrap();

        let readback = device.read_tensor(result_tensor).unwrap();
        assert_eq!(readback, vec![42.0]);

        // Awaiting the same call again must fail: it was already resolved.
        let err = device.await_tool_call(ctx, call, result_tensor, vec![0.0]);
        assert!(err.is_err());
    }

    #[test]
    fn snapshot_forks_a_context_without_error() {
        let mut device = Device::new(MachineConfig::default());
        let root = device.spawn_context().unwrap();
        let branch = device.snapshot_context(root).unwrap();
        assert_ne!(root, branch);
    }

    #[test]
    fn kv_pin_then_evict_kills_the_tensor() {
        let mut device = Device::new(MachineConfig::default());
        let ctx = device.spawn_context().unwrap();
        let call = device.issue_tool_call(ctx).unwrap();
        let tensor = TensorId(7);
        device.await_tool_call(ctx, call, tensor, vec![1.0]).unwrap();

        device.kv_pin(ctx, tensor).unwrap();
        assert_eq!(device.read_tensor(tensor).unwrap(), vec![1.0]);

        device.kv_evict(ctx, tensor).unwrap();
        assert!(device.read_tensor(tensor).is_err());
    }
}
