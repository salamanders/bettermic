import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

FLEET_DIR = Path(__file__).resolve().parent.parent / "capture" / "fleet"
if str(FLEET_DIR) not in sys.path:
    sys.path.insert(0, str(FLEET_DIR))
import hw_fleet_bench as bench


class TestHwFleetBench(unittest.TestCase):
    def test_build_probes_strictly_inaudible_ultrasound(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            meta = bench.build_probes(out)
            self.assertLess(meta["silentUsAudibleLeakageDb"], -100.0)
            wav, sr = sf.read(str(out / "probe_silent_us_zc.wav"), dtype="float64")
            self.assertEqual(sr, 48000)
            self.assertEqual(len(wav), 48000)
            self.assertTrue((out / "probe_hw_char.wav").is_file())
            self.assertTrue((out / "hw_sweep_ref.wav").is_file())

    def test_band_gcc_phat_analytic_envelope_immune_to_carrier_phase_flip(self):
        sr = 48000
        ref = bench.make_bandlimited_zc(
            19183, sr=sr, f_lo=18500.0, f_hi=22000.0, taper_hz=300.0, fade_ms=25.0, strict_highpass_hz=18200.0
        )
        # Embed an INVERTED-PHASE copy (simulates 180-deg reflection / carrier phase shift) at exact sample 7321
        # PLUS loud out-of-band 1 kHz room noise to verify band masking rejects out-of-band energy.
        true_lag = 7321
        rng = np.random.default_rng(42)
        seg = 0.05 * np.sin(2.0 * np.pi * 1000.0 * np.arange(sr) / sr) + rng.normal(0.0, 1e-4, sr)
        seg[true_lag : true_lag + len(ref)] += -0.25 * ref  # 180-deg phase flip!

        # Real-valued band_gcc_phat on a phase-flipped narrowband 20 kHz carrier hops by ~half-cycle (+/-25 us = 1.2 samples),
        # whereas analytic_envelope locks squarely onto true_lag within <0.1 samples (<2 us)!
        lag_env, snr_env = bench.band_gcc_phat(seg, ref, sr, 18500.0, 22000.0, analytic_envelope=True)
        self.assertGreater(snr_env, 100.0)
        self.assertAlmostEqual(lag_env, float(true_lag), delta=0.1)

    def test_band_gcc_phat_use_abs_catches_inverted_polarity(self):
        sr = 48000
        ref = bench.make_bandlimited_zc(7199, sr=sr, f_lo=300.0, f_hi=16000.0)
        true_lag = 5432
        rng = np.random.default_rng(7)
        seg = rng.normal(0.0, 1e-4, sr)
        seg[true_lag : true_lag + len(ref)] += -0.4 * ref
        # Positive-only argmax misses the inverted true arrival; use_abs=True recovers it exactly.
        lag_abs, snr_abs = bench.band_gcc_phat(seg, ref, sr, 300.0, 16000.0, use_abs=True)
        self.assertGreater(snr_abs, 50.0)
        self.assertAlmostEqual(lag_abs, float(true_lag), delta=0.2)

    def test_farina_deconvolve_measures_linear_and_thd(self):
        sr = 48000
        dur = 1.5
        n_sw = int(round(dur * sr))
        t = np.arange(n_sw, dtype=np.float64) / sr
        f0, f1 = 50.0, 23500.0
        k = dur / np.log(f1 / f0)
        sw = 0.5 * np.sin(2.0 * np.pi * f0 * k * (np.exp(t / k) - 1.0))

        # Inject 2% (-34 dB) 2nd-harmonic distortion into a delayed recording
        delay = 2400
        seg = np.zeros(n_sw + 6000, dtype=np.float64)
        seg[delay : delay + n_sw] = sw + 0.04 * (sw ** 2)

        res = bench.farina_deconvolve(seg, sw, sr, f0, f1)
        self.assertLessEqual(abs(res["pkSample"] - delay), 2)
        self.assertGreater(res["thdDb"], -45.0)
        self.assertLess(res["thdDb"], -20.0)
        self.assertAlmostEqual(res["bandsRel1kDb"]["1000"], 0.0, places=2)

    def test_quiet_spectrum_audit_catches_coil_whine_spur(self):
        sr = 48000
        rng = np.random.default_rng(7)
        t = np.arange(3 * sr, dtype=np.float64) / sr
        # Quiet white noise + synthetic 8200 Hz switching charger whine spur
        sig = rng.normal(0.0, 1e-4, len(t)) + 2e-4 * np.sin(2.0 * np.pi * 8200.0 * t)
        audit = bench.quiet_spectrum_audit(sig, sr)
        self.assertAlmostEqual(audit["spurHz"], 8200.0, delta=2.0)
        self.assertGreater(audit["spurPromDb"], 25.0)
        self.assertLess(audit["ultrasoundDbfs"], -70.0)


if __name__ == "__main__":
    unittest.main()
