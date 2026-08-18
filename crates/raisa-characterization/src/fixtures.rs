//! **Synthetic, made-up measurement data** standing in for a real Phase 1
//! test-chip campaign. See the crate root's module docs for why this
//! exists and what it does and does not demonstrate.

use crate::{DriftSample, PrecisionSample};

/// Synthetic thermal-drift measurements generated from a made-up
/// ground-truth rate model `rate(T) = 0.0005 + 0.00002*T` (drift fraction
/// per second), sampled noiselessly at four temperatures and five elapsed
/// times. **Not measured from any physical device** - report Open Problem
/// 6.1 states this is presently unknown and requires real test-chip
/// validation.
pub fn synthetic_drift_samples() -> Vec<DriftSample> {
    const TEMPERATURES_C: [f32; 4] = [25.0, 45.0, 65.0, 85.0];
    const ELAPSED_SECONDS: [f32; 5] = [0.0, 60.0, 120.0, 300.0, 600.0];

    let mut samples = Vec::with_capacity(TEMPERATURES_C.len() * ELAPSED_SECONDS.len());
    for &temperature_c in &TEMPERATURES_C {
        let synthetic_rate = 0.0005 + 0.00002 * temperature_c;
        for &elapsed_seconds in &ELAPSED_SECONDS {
            samples.push(DriftSample {
                temperature_c,
                elapsed_seconds,
                measured_error_fraction: synthetic_rate * elapsed_seconds,
            });
        }
    }
    samples
}

/// Synthetic precision/SNR measurements following the standard "~6.02 dB
/// per bit" idealized quantization rule of thumb
/// (`SNR ≈ 6.02*bits + 1.76`), for bit widths 4 through 16. **Not measured
/// from any physical device** - a real photonic pipeline's actual SNR
/// curve would deviate from this idealized rule exactly because of the
/// shot-noise/crosstalk effects report Table 2 calls out, which is the
/// point of running a real Phase 1 campaign in the first place.
pub fn synthetic_precision_samples() -> Vec<PrecisionSample> {
    (4..=16u8)
        .map(|bits| PrecisionSample {
            bits,
            measured_snr_db: 6.02 * bits as f32 + 1.76,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drift_fixture_has_zero_error_at_zero_elapsed_time() {
        for sample in synthetic_drift_samples() {
            if sample.elapsed_seconds == 0.0 {
                assert_eq!(sample.measured_error_fraction, 0.0);
            }
        }
    }

    #[test]
    fn precision_fixture_is_monotonically_increasing_in_bits() {
        let samples = synthetic_precision_samples();
        for pair in samples.windows(2) {
            assert!(pair[1].measured_snr_db > pair[0].measured_snr_db);
        }
    }
}
