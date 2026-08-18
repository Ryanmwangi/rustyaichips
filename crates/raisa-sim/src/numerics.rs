//! Numeric building blocks for the simulator: a tiny deterministic PRNG, a
//! quantize/dequantize round-trip standing in for the photonic core's
//! analog encode/accumulate/ADC pipeline (report §6.3, Table 2), and plain
//! electronic implementations of the non-linear ops (report §5.1 class 5).
//!
//! Everything here operates on flat, row-major `Vec<f32>` buffers plus a
//! `(rows, cols)` shape, since that is all a rank-2 RustyAIChip tensor ever
//! is in this workspace (see `raisa-ir`'s `dims2` for the same
//! simplification on the compiler side).

/// A minimal xorshift64 PRNG. Not cryptographically anything - it exists
/// purely so the simulator's noise model is deterministic and reproducible
/// from a seed, without pulling in an external `rand` dependency for a
/// handful of calls.
pub struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    pub fn new(seed: u64) -> Self {
        // xorshift is undefined at state 0, so nudge it away from zero.
        XorShift64 {
            state: seed.max(1),
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Roughly uniform in `[-1.0, 1.0]`.
    fn next_signed_unit(&mut self) -> f32 {
        let bits = self.next_u64() % 2_000_001;
        (bits as f32 / 1_000_000.0) - 1.0
    }
}

/// Simulate one pass through the photonic core's mixed-signal pipeline for
/// one tensor: quantize every value to `bits`-wide symmetric levels
/// spanning the buffer's own dynamic range, then add a small amount of
/// noise proportional to one quantization step.
///
/// This is an **engineering approximation**, not a validated physical
/// model — report §6.3 states the 6-8 bit activation/weight and 8-10 bit
/// ADC targets as engineering goals, and Open Problem 6.1 notes the actual
/// thermal-drift/noise behavior of a microring weight bank is unmeasured.
/// The quarter-quantization-step noise amplitude used below is a
/// placeholder chosen only so that increasing `bits` visibly reduces
/// error in tests — it should not be read as a prediction of real
/// hardware SNR. See plan.md §9 and §13 item 3.
pub fn quantize_dequantize(data: &[f32], bits: u8, prng: &mut XorShift64) -> Vec<f32> {
    if data.is_empty() {
        return Vec::new();
    }
    let max_abs = data
        .iter()
        .fold(0f32, |m, &v| m.max(v.abs()))
        .max(1e-6_f32);
    let levels = (1u32 << bits.min(24)) as f32;
    let step = (2.0 * max_abs) / levels;
    data.iter()
        .map(|&v| {
            let quantized = (v / step).round() * step;
            let noise = prng.next_signed_unit() * step * 0.25;
            quantized + noise
        })
        .collect()
}

/// Row-major `A(m,k) x B(k,n) -> C(m,n)`, or, if `rhs_transposed`, `A(m,k)
/// x B(n,k)^T -> C(m,n)`.
pub fn matmul(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    rhs_transposed: bool,
) -> Vec<f32> {
    let mut out = vec![0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0f32;
            for kk in 0..k {
                let a_val = a[i * k + kk];
                let b_val = if rhs_transposed {
                    b[j * k + kk]
                } else {
                    b[kk * n + j]
                };
                sum += a_val * b_val;
            }
            out[i * n + j] = sum;
        }
    }
    out
}

/// Softmax over the last dimension of a `(rows, cols)` tensor.
pub fn softmax_rows(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0f32; data.len()];
    for r in 0..rows {
        let row = &data[r * cols..(r + 1) * cols];
        let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = row.iter().map(|&v| (v - max).exp()).collect();
        let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
        for c in 0..cols {
            out[r * cols + c] = exps[c] / sum;
        }
    }
    out
}

/// Layer normalization over the last dimension, zero-mean/unit-variance
/// with a small epsilon for stability. Simplified: this workspace does not
/// model the learnable affine (gamma/beta) parameters real LayerNorm has,
/// since `raisa-core`'s `Tensor::layer_norm` takes no weight operand.
pub fn layer_norm_rows(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    const EPS: f32 = 1e-5;
    let mut out = vec![0f32; data.len()];
    for r in 0..rows {
        let row = &data[r * cols..(r + 1) * cols];
        let mean = row.iter().sum::<f32>() / cols as f32;
        let var = row.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / cols as f32;
        let denom = (var + EPS).sqrt();
        for c in 0..cols {
            out[r * cols + c] = (row[c] - mean) / denom;
        }
    }
    out
}

/// RMSNorm over the last dimension (no learnable scale, same caveat as
/// [`layer_norm_rows`]).
pub fn rms_norm_rows(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    const EPS: f32 = 1e-6;
    let mut out = vec![0f32; data.len()];
    for r in 0..rows {
        let row = &data[r * cols..(r + 1) * cols];
        let ms = row.iter().map(|&v| v * v).sum::<f32>() / cols as f32;
        let denom = (ms + EPS).sqrt();
        for c in 0..cols {
            out[r * cols + c] = row[c] / denom;
        }
    }
    out
}

/// GELU, using the same tanh approximation commonly used in electronic
/// accelerators (report Remark 6.1 draws exactly this analogy between the
/// photonic core's low-bit outputs and existing quantized-inference
/// practice).
pub fn gelu(data: &[f32]) -> Vec<f32> {
    const SQRT_2_OVER_PI: f32 = 0.7978845608;
    data.iter()
        .map(|&x| 0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044715 * x.powi(3))).tanh()))
        .collect()
}

/// A simplified rotary position embedding: rotate each adjacent pair of
/// columns in a row by an angle proportional to the row index (treating
/// the row axis as the sequence-position axis). This is **not** a
/// faithful implementation of RoPE's per-frequency rotation schedule — it
/// exists only to exercise `NL.ROPE`'s instruction path and confirm
/// shape-preservation; a real implementation needs the per-channel
/// frequency table RoPE is defined over.
pub fn rope_rows(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = data.to_vec();
    for r in 0..rows {
        let theta = r as f32 * 0.01;
        let (sin, cos) = theta.sin_cos();
        let mut c = 0;
        while c + 1 < cols {
            let x0 = data[r * cols + c];
            let x1 = data[r * cols + c + 1];
            out[r * cols + c] = x0 * cos - x1 * sin;
            out[r * cols + c + 1] = x0 * sin + x1 * cos;
            c += 2;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantization_error_shrinks_as_bit_width_grows() {
        let data: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) / 4.0).collect();
        let mut prng_low = XorShift64::new(42);
        let mut prng_high = XorShift64::new(42);
        let low = quantize_dequantize(&data, 3, &mut prng_low);
        let high = quantize_dequantize(&data, 12, &mut prng_high);
        let err = |q: &[f32]| -> f32 {
            data.iter()
                .zip(q.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                / data.len() as f32
        };
        assert!(
            err(&high) < err(&low),
            "12-bit quantization should be markedly more accurate than 3-bit"
        );
    }

    #[test]
    fn softmax_rows_sum_to_one() {
        let data = vec![1.0, 2.0, 3.0, 0.0, 0.0, 0.0];
        let out = softmax_rows(&data, 2, 3);
        for row in out.chunks(3) {
            let sum: f32 = row.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn matmul_transposed_matches_reference() {
        // A(2,2) x B(2,2)^T, hand-computed reference.
        let a = vec![1.0, 2.0, 3.0, 4.0];
        let b = vec![5.0, 6.0, 7.0, 8.0]; // rows: (5,6), (7,8)
        let out = matmul(&a, &b, 2, 2, 2, true);
        // row0 . row0 = 1*5+2*6=17, row0 . row1 = 1*7+2*8=23
        // row1 . row0 = 3*5+4*6=39, row1 . row1 = 3*7+4*8=53
        assert_eq!(out, vec![17.0, 23.0, 39.0, 53.0]);
    }
}
