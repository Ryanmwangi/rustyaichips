//! `raisa-frontend` — derive real, compiler-checked tensor permissions
//! from ordinary Rust, instead of a kernel author typing them by hand.
//!
//! ## The gap this closes
//!
//! `raisa-core::KernelBuilder::input` takes a `Permission` (Exclusive or
//! Shared) as an explicit argument, because this workspace does not hook
//! into a real `rustc` compiler backend (see `raisa-core`'s module docs
//! for the full reasoning, and the root README's "Scope and honesty"
//! section). That meant a kernel author had to correctly *know and type*
//! whether each tensor was owned or borrowed, with nothing checking their
//! answer - the exact weakness discussed at length in this project's
//! design conversation: report Definition 5.1 says a tensor's permission
//! `π` comes from whether it's owned or borrowed, and in real Rust that
//! fact is exactly what taking a parameter *by value* (`q: Tensor`)
//! versus *by reference* (`k: &Tensor`) already means - it is not
//! supposed to be separate information a person restates by hand.
//!
//! This crate closes that specific gap, without attempting a full
//! `rustc_codegen_raisa` backend (see the "why not the whole backend"
//! section below):
//!
//! 1. Take a real, ordinary Rust function signature - written using
//!    normal by-value/by-reference syntax, the same way any Rust
//!    function is written.
//! 2. Compile it with the **real, unmodified, stable `rustc`** (via
//!    `rustc --emit=mir`, a normal command-line flag - no nightly, no
//!    unstable internal APIs, nothing "hacky").
//! 3. Read the compiler's own MIR output (its literal internal notes,
//!    printed back out - see [`mir`]) to see, per parameter, whether the
//!    real compiler treated it as owned or as a reference.
//! 4. Turn that into a [`raisa_types::Permission`] automatically.
//!
//! If step 2 fails, that's a **real compile error from the real
//! compiler** - not a made-up validation. That is a genuine safety
//! property this crate has that the plain `KernelBuilder` path does not.
//!
//! ## Why not the whole `rustc_codegen_raisa` backend
//!
//! The report's full architecture (§10.2) wants a real backend hooked
//! into `rustc`'s unstable internals, so the *entire* kernel body -  not
//! just its signature - is compiled and lowered automatically. That is a
//! substantially larger undertaking (see `raisa-core`'s docs), requires
//! a nightly toolchain and its internal, frequently-changing APIs, and
//! was judged, in the project's own planning conversation, to be
//! disproportionate to what was actually missing. What was actually
//! missing was narrower: **the one piece of information a kernel author
//! had to assert by hand instead of it being derived automatically**.
//! This crate closes exactly that gap, using the compiler's ordinary,
//! stable, always-available `--emit=mir` flag - not its private internals
//! - which is why it doesn't need a nightly toolchain at all.
//!
//! ## What this does *not* claim
//!
//! - It does not derive a `Shared` permission's exact fraction `π < 1`
//!   from anything real - ordinary Rust's borrow checker enforces
//!   "shared XOR mutable" but does not count *how many* shared borrows
//!   exist at the type level, so there is no real number to read here.
//!   Every inferred shared permission uses a fixed placeholder fraction
//!   (`0.5`), exactly as the hand-typed path did.
//! - It does not compile or analyze the kernel body's *ops* (its
//!   `matmul_transposed(...)` calls, etc.) - only the function
//!   *signature*'s parameter types. Building the RAIR graph from those
//!   ops is still `raisa-core::KernelBuilder`'s job, same as before -
//!   this crate only replaces where the `Permission` values that
//!   `KernelBuilder::input` needs come from.
//! - The placeholder `Tensor`-shaped type a caller's snippet defines must
//!   have at least one real field, matching real `raisa_core::Tensor`
//!   (which wraps an `Rc` and an id). A zero-sized `struct Tensor;` has
//!   only one possible value, so the compiler optimizes it away entirely
//!   and its debug info stops pointing at a real local - this is a real,
//!   observed quirk of reading real compiler output (see this crate's
//!   tests), not an arbitrary restriction.
//! - The Rust snippet compiled here must be self-contained (it can
//!   define its own placeholder `Tensor`-shaped type). It is not, today,
//!   compiled against the real `raisa-core` crate's actual `Tensor` type
//!   (that would mean passing `--extern` flags pointing at a prebuilt
//!   `.rlib`, a small further integration step, not a conceptual one -
//!   the by-value/by-reference distinction this crate reads does not
//!   depend on which concrete type is used).

pub mod mir;

use raisa_types::Permission;
use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

/// Errors from [`infer_parameter_permissions`].
#[derive(Debug)]
pub enum FrontendError {
    /// Writing the temporary source file failed.
    Io(std::io::Error),
    /// The real `rustc` rejected the source. This is a **real compiler
    /// error**, not a synthetic one - it means the snippet is not valid
    /// Rust. The full compiler diagnostic text is included.
    CompileFailed(String),
    /// `rustc` succeeded but its MIR output didn't contain the requested
    /// function - almost always means the function name was misspelled,
    /// or the snippet defines it with different visibility/generics than
    /// expected.
    FunctionNotFound(String),
}

impl fmt::Display for FrontendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FrontendError::Io(e) => write!(f, "I/O error: {e}"),
            FrontendError::CompileFailed(stderr) => {
                write!(f, "rustc rejected the kernel signature:\n{stderr}")
            }
            FrontendError::FunctionNotFound(name) => {
                write!(f, "function '{name}' not found in the compiled MIR output")
            }
        }
    }
}

impl std::error::Error for FrontendError {}

impl From<std::io::Error> for FrontendError {
    fn from(e: std::io::Error) -> Self {
        FrontendError::Io(e)
    }
}

/// One kernel parameter's real, compiler-derived permission.
#[derive(Debug, Clone, PartialEq)]
pub struct ParameterPermission {
    pub name: String,
    pub permission: Permission,
    /// Diagnostic only (see module docs): whether the real compiler ever
    /// emitted a `drop` for this parameter's local. An `Exclusive`
    /// (by-value) parameter that is never dropped was fully moved
    /// elsewhere (e.g. straight into the return value) before its scope
    /// ended - still genuinely owned/exclusive, just worth knowing.
    pub was_dropped: bool,
}

static UNIQUE: AtomicU64 = AtomicU64::new(0);

fn unique_temp_path(extension: &str) -> PathBuf {
    let n = UNIQUE.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("raisa_frontend_{pid}_{n}.{extension}"))
}

/// Compile `rust_source` (a complete, self-contained Rust snippet - see
/// module docs) with the real `rustc`, and read back, for every parameter
/// of `function_name`, whether the real compiler treated it as owned
/// (-> [`Permission::Exclusive`]) or borrowed (-> [`Permission::Shared`]).
///
/// Requires a working `rustc` on `PATH` (true for any machine that can
/// already build this workspace with `cargo`).
pub fn infer_parameter_permissions(
    rust_source: &str,
    function_name: &str,
) -> Result<Vec<ParameterPermission>, FrontendError> {
    let source_path = unique_temp_path("rs");
    let mir_path = unique_temp_path("mir");
    std::fs::write(&source_path, rust_source)?;

    let run = Command::new("rustc")
        .args(["--edition", "2021", "--crate-type", "lib", "--emit=mir"])
        .arg("-o")
        .arg(&mir_path)
        .arg(&source_path)
        .output();

    let result = (|| -> Result<Vec<ParameterPermission>, FrontendError> {
        let output = run?;
        if !output.status.success() {
            return Err(FrontendError::CompileFailed(
                String::from_utf8_lossy(&output.stderr).into_owned(),
            ));
        }

        let mir_text = std::fs::read_to_string(&mir_path)?;
        let parsed = mir::parse_function(&mir_text, function_name)
            .ok_or_else(|| FrontendError::FunctionNotFound(function_name.to_string()))?;

        let mut results = Vec::with_capacity(parsed.parameters.len());
        for param in &parsed.parameters {
            let name = parsed
                .debug_names
                .get(&param.local)
                .cloned()
                .unwrap_or_else(|| format!("_{}", param.local));
            let permission = if param.is_reference() {
                Permission::Shared(0.5)
            } else {
                Permission::Exclusive
            };
            results.push(ParameterPermission {
                name,
                permission,
                was_dropped: parsed.dropped_locals.contains(&param.local),
            });
        }
        Ok(results)
    })();

    let _ = std::fs::remove_file(&source_path);
    let _ = std::fs::remove_file(&mir_path);
    result
}

/// Convenience: [`infer_parameter_permissions`], but return just the
/// requested single parameter's permission by name.
pub fn infer_single_permission(
    rust_source: &str,
    function_name: &str,
    parameter_name: &str,
) -> Result<Permission, FrontendError> {
    let all = infer_parameter_permissions(rust_source, function_name)?;
    all.into_iter()
        .find(|p| p.name == parameter_name)
        .map(|p| p.permission)
        .ok_or_else(|| FrontendError::FunctionNotFound(format!("{function_name}::{parameter_name}")))
}

/// Convenience: run [`infer_parameter_permissions`] and return the
/// results keyed by parameter name.
pub fn infer_permission_map(
    rust_source: &str,
    function_name: &str,
) -> Result<HashMap<String, Permission>, FrontendError> {
    Ok(infer_parameter_permissions(rust_source, function_name)?
        .into_iter()
        .map(|p| (p.name, p.permission))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Report Listing 1's own example: `q` owned/exclusive, `k`
    /// borrowed/shared - except here nobody types "exclusive" or
    /// "shared" anywhere. It's derived by actually compiling this exact
    /// signature with the real compiler.
    // NOTE: the placeholder `Tensor` type here has a real field, matching
    // the real `raisa_core::Tensor` (which wraps an `Rc` and an id) - a
    // zero-sized `struct Tensor;` gets optimized away by the compiler
    // entirely (there being only one possible value of a zero-sized
    // type), which changes what its MIR looks like in a way that isn't
    // representative of any real tensor type.
    const ATTENTION_SCORES_SIGNATURE: &str = r#"
        pub struct Tensor(u64);

        pub fn attention_scores(q: Tensor, k: &Tensor) -> Tensor {
            let _ = k;
            q
        }
    "#;

    #[test]
    fn derives_exclusive_for_by_value_and_shared_for_by_reference() {
        let permissions = infer_parameter_permissions(ATTENTION_SCORES_SIGNATURE, "attention_scores")
            .expect("valid Rust should compile with the real rustc");

        assert_eq!(permissions.len(), 2);
        let q = permissions.iter().find(|p| p.name == "q").unwrap();
        let k = permissions.iter().find(|p| p.name == "k").unwrap();
        assert_eq!(q.permission, Permission::Exclusive);
        assert_eq!(k.permission, Permission::Shared(0.5));
    }

    #[test]
    fn a_genuinely_invalid_rust_snippet_is_rejected_by_the_real_compiler() {
        let broken = "pub fn attention_scores(q: DoesNotExist) -> DoesNotExist { q }";
        let err = infer_parameter_permissions(broken, "attention_scores").unwrap_err();
        match err {
            FrontendError::CompileFailed(stderr) => {
                assert!(stderr.contains("DoesNotExist") || stderr.contains("error"));
            }
            other => panic!("expected a real compile failure, got {other:?}"),
        }
    }

    #[test]
    fn missing_function_is_reported_clearly() {
        let err = infer_parameter_permissions(ATTENTION_SCORES_SIGNATURE, "not_the_right_name")
            .unwrap_err();
        assert!(matches!(err, FrontendError::FunctionNotFound(_)));
    }

    #[test]
    fn mixed_multi_parameter_kernel_is_derived_correctly() {
        let source = r#"
            pub struct Tensor(u64);
            pub fn mlp_block(x: Tensor, w1: &Tensor, w2: &Tensor, bias: Tensor) -> Tensor {
                let _ = (&w1, &w2);
                let _ = bias;
                x
            }
        "#;
        let map = infer_permission_map(source, "mlp_block").unwrap();
        assert_eq!(map["x"], Permission::Exclusive);
        assert_eq!(map["w1"], Permission::Shared(0.5));
        assert_eq!(map["w2"], Permission::Shared(0.5));
        assert_eq!(map["bias"], Permission::Exclusive);
    }

    #[test]
    fn infer_single_permission_looks_up_one_name() {
        let permission =
            infer_single_permission(ATTENTION_SCORES_SIGNATURE, "attention_scores", "k").unwrap();
        assert_eq!(permission, Permission::Shared(0.5));
    }
}
