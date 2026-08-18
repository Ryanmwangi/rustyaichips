//! `raisa-characterization` — the Phase 1 ("photonic test structures")
//! software stand-in.
//!
//! Report Roadmap Phase 1 is: "Photonic test structures (MZI mesh,
//! microring weight bank) fabricated as small-scale test chips to
//! validate the precision/noise budget of Section 6 and the thermal-drift
//! open problem." This workspace has no fab access, so there is no real
//! test chip to run a measurement campaign against. What this crate
//! provides instead is the *analysis pipeline* a real campaign's data
//! would flow through: fit a model from measurement samples, derive a
//! calibration cadence and a precision recommendation from it, and feed
//! both back into the compiler/simulator configuration types
//! (`raisa_scheduler::SchedulerConfig`, `raisa_sim::MachineConfig`) and
//! into a compiled program's `PHO.CALIBRATE` placement.
//!
//! **Every sample in [`fixtures`] is synthetic**, generated from a made-up
//! (but qualitatively plausible) ground-truth formula, not measured from
//! any physical device. This is stated as plainly as possible because the
//! whole point of this crate is to demonstrate the *shape* of the
//! feedback loop plan.md describes ("hardware measurements should feed
//! back into compiler assumptions") without ever letting that
//! demonstration be mistaken for validated hardware data. Swapping
//! [`fixtures::synthetic_drift_samples`] for a function that parses a real
//! test chip's measurement log requires no change to [`DriftModel`],
//! [`PrecisionModel`], or anything downstream of them - only to where the
//! `Vec<DriftSample>` comes from.
//!
//! This directly targets **Open Problem 6.1** from the report: "derive a
//! provably-safe (never-stale-beyond-ε) static calibration schedule as a
//! function of ambient temperature range and duty cycle." [`DriftModel`]
//! is exactly that function - fit from (synthetic) data instead of
//! symbolic first principles, which is how a real characterization
//! campaign would actually produce one.

use raisa_isa::{Instruction, Program};
use raisa_types::SlotId;
use std::collections::HashMap;

pub mod fixtures;

/// One thermal-drift measurement: how far a microring weight bank's
/// effective precision had drifted after `elapsed_seconds` of sustained
/// `PHO.MATMUL` load at `temperature_c` ambient temperature. Mirrors what
/// report Open Problem 6.1 asks a Phase 1 test chip to produce.
#[derive(Debug, Clone, Copy)]
pub struct DriftSample {
    pub temperature_c: f32,
    pub elapsed_seconds: f32,
    /// Fractional deviation from the as-calibrated response (0.02 = 2%
    /// drift).
    pub measured_error_fraction: f32,
}

/// A fitted linear drift-rate model: `rate(T) = base_rate_per_second +
/// temp_sensitivity_per_second_per_degree * T`, so that expected drift
/// after `t` seconds at temperature `T` is `rate(T) * t`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriftModel {
    pub base_rate_per_second: f32,
    pub temp_sensitivity_per_second_per_degree: f32,
}

impl DriftModel {
    /// Least-squares fit of `error_fraction ≈ a * elapsed_seconds + b *
    /// (elapsed_seconds * temperature_c)` (no intercept - by construction
    /// a weight bank at `elapsed_seconds = 0` has zero drift). This is an
    /// ordinary 2-parameter linear regression solved via the normal
    /// equations' closed-form 2x2 solution.
    ///
    /// Returns `None` if `samples` is empty or degenerate (all points at
    /// `elapsed_seconds = 0`, which carries no rate information).
    pub fn fit(samples: &[DriftSample]) -> Option<DriftModel> {
        if samples.is_empty() {
            return None;
        }
        // Features: x1 = elapsed_seconds, x2 = elapsed_seconds * temperature_c.
        let (mut s_x1x1, mut s_x1x2, mut s_x2x2, mut s_x1y, mut s_x2y) =
            (0f64, 0f64, 0f64, 0f64, 0f64);
        for sample in samples {
            let x1 = sample.elapsed_seconds as f64;
            let x2 = (sample.elapsed_seconds * sample.temperature_c) as f64;
            let y = sample.measured_error_fraction as f64;
            s_x1x1 += x1 * x1;
            s_x1x2 += x1 * x2;
            s_x2x2 += x2 * x2;
            s_x1y += x1 * y;
            s_x2y += x2 * y;
        }
        // Solve [s_x1x1 s_x1x2; s_x1x2 s_x2x2] [a;b] = [s_x1y; s_x2y] via
        // Cramer's rule.
        let det = s_x1x1 * s_x2x2 - s_x1x2 * s_x1x2;
        if det.abs() < 1e-12 {
            return None; // degenerate (e.g. every sample at elapsed=0, or a single temperature)
        }
        let a = (s_x1y * s_x2x2 - s_x1x2 * s_x2y) / det;
        let b = (s_x1x1 * s_x2y - s_x1x2 * s_x1y) / det;
        Some(DriftModel {
            base_rate_per_second: a as f32,
            temp_sensitivity_per_second_per_degree: b as f32,
        })
    }

    /// Expected drift-per-second at a given ambient temperature.
    pub fn rate_at(&self, temperature_c: f32) -> f32 {
        self.base_rate_per_second + self.temp_sensitivity_per_second_per_degree * temperature_c
    }

    /// The report Open Problem 6.1 quantity: the longest a weight bank can
    /// run at `temperature_c` and `duty_cycle` (fraction of wall-clock
    /// time actually issuing `PHO.MATMUL`) before drift is expected to
    /// exceed `max_allowed_error`, in wall-clock seconds.
    pub fn safe_calibration_interval_seconds(
        &self,
        max_allowed_error: f32,
        temperature_c: f32,
        duty_cycle: f32,
    ) -> f32 {
        let rate = self.rate_at(temperature_c).max(1e-9);
        let duty_cycle = duty_cycle.clamp(1e-6, 1.0);
        (max_allowed_error / rate) / duty_cycle
    }
}

/// One precision/noise measurement: the SNR a weight bank achieved when
/// its activations/weights were quantized to `bits`. Mirrors the report
/// §6.3 / Table 2 precision budget.
#[derive(Debug, Clone, Copy)]
pub struct PrecisionSample {
    pub bits: u8,
    pub measured_snr_db: f32,
}

/// A precision/noise model: just the sorted sample table plus a lookup.
/// Deliberately not a parametric fit (unlike [`DriftModel`]) - SNR vs.
/// bit-width for a real mixed-signal photonic pipeline is not expected to
/// be a clean closed form, so this model stays honest about only knowing
/// what it was told at the sampled bit widths.
#[derive(Debug, Clone)]
pub struct PrecisionModel {
    samples: Vec<PrecisionSample>,
}

impl PrecisionModel {
    pub fn new(mut samples: Vec<PrecisionSample>) -> Self {
        samples.sort_by_key(|s| s.bits);
        PrecisionModel { samples }
    }

    /// The smallest bit width whose measured SNR meets or exceeds
    /// `target_snr_db`, or `None` if no sampled bit width reaches it.
    pub fn recommended_bits_for_snr(&self, target_snr_db: f32) -> Option<u8> {
        self.samples
            .iter()
            .find(|s| s.measured_snr_db >= target_snr_db)
            .map(|s| s.bits)
    }
}

/// Fold [`PrecisionModel`]'s recommendation into a scheduler config's
/// `photonic_quant_bits` (report §6.3's activation/weight encoding
/// target). Leaves `base` unchanged if no sampled bit width meets
/// `target_snr_db`.
pub fn recommended_scheduler_config(
    precision: &PrecisionModel,
    target_snr_db: f32,
    mut base: raisa_scheduler::SchedulerConfig,
) -> raisa_scheduler::SchedulerConfig {
    if let Some(bits) = precision.recommended_bits_for_snr(target_snr_db) {
        base.photonic_quant_bits = bits;
    }
    base
}

/// Fold [`PrecisionModel`]'s recommendation into a simulator config's
/// `adc_bits`. Report Table 2 targets the ADC one to two bits above the
/// activation/weight encoding (8-10 bit ADC vs. 6-8 bit encoding), so this
/// adds one bit on top of the recommended encoding width.
pub fn recommended_machine_config(
    precision: &PrecisionModel,
    target_snr_db: f32,
    mut base: raisa_sim::MachineConfig,
) -> raisa_sim::MachineConfig {
    if let Some(bits) = precision.recommended_bits_for_snr(target_snr_db) {
        base.adc_bits = bits.saturating_add(1);
    }
    base
}

/// Statically insert `PHO.CALIBRATE` instructions into an already-compiled
/// `program`, immediately before whichever `PHO.MATMUL` would otherwise
/// push a weight bank's cumulative active time past
/// `drift.safe_calibration_interval_seconds(...)` - report §6.4: "The
/// compiler statically inserts `PHO.CALIBRATE` instructions on a schedule
/// derived from the target process's characterized thermal-drift time
/// constant, rather than relying on a runtime feedback loop." Each
/// weight-bank slot is tracked independently, since different slots hold
/// different weights loaded (and therefore recalibrated) at different
/// points in the program.
///
/// `seconds_per_pulse` converts a `PHO.MATMUL`'s `n_pulses` into elapsed
/// active seconds - an engineering-target photonic clock rate, not a
/// measured one (see this crate's module docs).
pub fn insert_calibration(
    program: &mut Program,
    drift: &DriftModel,
    temperature_c: f32,
    duty_cycle: f32,
    max_allowed_error: f32,
    seconds_per_pulse: f32,
) {
    let safe_interval =
        drift.safe_calibration_interval_seconds(max_allowed_error, temperature_c, duty_cycle);
    let mut elapsed_since_calibration: HashMap<SlotId, f32> = HashMap::new();
    let mut rewritten = Vec::with_capacity(program.instructions.len());

    for instr in program.instructions.drain(..) {
        if let Instruction::PhoMatmul { bank, n_pulses, .. } = &instr {
            let this_op_seconds = *n_pulses as f32 * seconds_per_pulse;
            let elapsed = elapsed_since_calibration.entry(*bank).or_insert(0.0);
            if *elapsed + this_op_seconds > safe_interval {
                rewritten.push(Instruction::PhoCalibrate { bank: *bank });
                *elapsed = 0.0;
            }
            *elapsed += this_op_seconds;
        }
        rewritten.push(instr);
    }
    program.instructions = rewritten;
}

#[cfg(test)]
mod tests {
    use super::*;
    use raisa_types::SlotId as Slot;

    #[test]
    fn drift_model_recovers_synthetic_ground_truth() {
        // fixtures::synthetic_drift_samples() is generated from
        // rate(T) = 0.0005 + 0.00002*T with zero measurement noise, so a
        // linear fit should recover those coefficients almost exactly.
        let samples = fixtures::synthetic_drift_samples();
        let model = DriftModel::fit(&samples).expect("non-degenerate synthetic fixture");
        assert!((model.base_rate_per_second - 0.0005).abs() < 1e-4);
        assert!((model.temp_sensitivity_per_second_per_degree - 0.00002).abs() < 1e-5);
    }

    #[test]
    fn safe_calibration_interval_shrinks_as_temperature_rises() {
        let samples = fixtures::synthetic_drift_samples();
        let model = DriftModel::fit(&samples).unwrap();
        let cool = model.safe_calibration_interval_seconds(0.01, 25.0, 1.0);
        let hot = model.safe_calibration_interval_seconds(0.01, 85.0, 1.0);
        assert!(
            hot < cool,
            "a hotter weight bank should need recalibration more often: cool={cool}, hot={hot}"
        );
    }

    #[test]
    fn lower_duty_cycle_extends_the_wall_clock_calibration_interval() {
        let samples = fixtures::synthetic_drift_samples();
        let model = DriftModel::fit(&samples).unwrap();
        let full_duty = model.safe_calibration_interval_seconds(0.01, 50.0, 1.0);
        let half_duty = model.safe_calibration_interval_seconds(0.01, 50.0, 0.5);
        assert!(half_duty > full_duty, "idling half the time should roughly double the wall-clock interval");
    }

    #[test]
    fn precision_model_recommends_more_bits_for_higher_snr_targets() {
        let model = PrecisionModel::new(fixtures::synthetic_precision_samples());
        let low = model.recommended_bits_for_snr(30.0).unwrap();
        let high = model.recommended_bits_for_snr(70.0).unwrap();
        assert!(high > low);
    }

    #[test]
    fn precision_model_returns_none_above_the_sampled_range() {
        let model = PrecisionModel::new(fixtures::synthetic_precision_samples());
        assert_eq!(model.recommended_bits_for_snr(10_000.0), None);
    }

    #[test]
    fn insert_calibration_adds_calibrate_before_matmuls_when_interval_is_tiny() {
        let mut program = Program::default();
        program.push(Instruction::PhoLoadWeights {
            bank: Slot(0),
            tensor: raisa_types::TensorId(0),
            quant_bits: 8,
        });
        program.push(Instruction::PhoMatmul {
            dst: raisa_types::TensorId(1),
            activation: raisa_types::TensorId(0),
            bank: Slot(0),
            n_pulses: 10,
            rhs_transposed: false,
        });

        let drift = DriftModel {
            base_rate_per_second: 1.0, // deliberately huge -> tiny safe interval
            temp_sensitivity_per_second_per_degree: 0.0,
        };
        insert_calibration(&mut program, &drift, 25.0, 1.0, 0.001, 1.0);

        let has_calibrate = program
            .instructions
            .iter()
            .any(|i| matches!(i, Instruction::PhoCalibrate { .. }));
        assert!(has_calibrate);
    }

    #[test]
    fn insert_calibration_adds_nothing_when_interval_is_generous() {
        let mut program = Program::default();
        program.push(Instruction::PhoMatmul {
            dst: raisa_types::TensorId(1),
            activation: raisa_types::TensorId(0),
            bank: Slot(0),
            n_pulses: 1,
            rhs_transposed: false,
        });

        let drift = DriftModel {
            base_rate_per_second: 1e-9,
            temp_sensitivity_per_second_per_degree: 0.0,
        };
        insert_calibration(&mut program, &drift, 25.0, 1.0, 1.0, 1.0);

        let has_calibrate = program
            .instructions
            .iter()
            .any(|i| matches!(i, Instruction::PhoCalibrate { .. }));
        assert!(!has_calibrate);
    }
}
