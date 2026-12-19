#!/usr/bin/env python3
"""Fast CPU unit tests for t4_separate.py (zero live mics/GPU required)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "processing"))
import t4_separate as t4


class TestT4Separate(unittest.TestCase):
    def test_warp_rir_time_axis_identity_and_stretch(self) -> None:
        anchor = 100
        ir = np.zeros((2000, 2), dtype=np.float64)
        ir[anchor, 0] = 1.0
        ir[anchor + 1000, 0] = 0.8
        ir[anchor + 500, 1] = -0.6

        same = t4.warp_rir_time_axis(ir, alpha=1.0, anchor_idx=anchor)
        np.testing.assert_allclose(same, ir, atol=1e-12)

        alpha = 1.005
        warped = t4.warp_rir_time_axis(ir, alpha=alpha, anchor_idx=anchor)
        self.assertAlmostEqual(warped[anchor, 0], 1.0, places=3)

        # Find stretched reflection peak near anchor + 1005 on ch0 and anchor + 502.5 on ch1.
        pk0 = int(np.argmax(np.abs(warped[anchor + 50 :, 0]))) + anchor + 50
        self.assertEqual(pk0, anchor + 1005)
        pk1_win = np.abs(warped[anchor + 495 : anchor + 510, 1])
        pk1 = int(np.argmax(pk1_win)) + anchor + 495
        self.assertIn(pk1, (anchor + 502, anchor + 503))

    def test_si_sdr_and_bss_nsrc_sir_sdr_with_lag(self) -> None:
        rng = np.random.default_rng(7)
        n = 24000
        s_t = rng.standard_normal(n)
        s_i1 = rng.standard_normal(n)
        s_i2 = rng.standard_normal(n)
        # Mix with interferers 20 dB below target (two equal interferers -> total -20 dB).
        s_i_sum = (s_i1 + s_i2) / np.sqrt(2.0)
        mix = 1.5 * s_t + 0.1 * s_i_sum
        # Shift estimate by +17 samples to verify lag alignment.
        est = np.concatenate([np.zeros(17), mix[:-17]])

        # 1.5 / 0.1 = 15x amplitude -> expected SIR/SI-SDR ~ 20 * log10(15) = 23.52 dB.
        expected_db = float(20.0 * np.log10(1.5 / 0.1))

        val_si = t4.si_sdr(est, s_t, sr=48000)
        self.assertAlmostEqual(val_si, expected_db, delta=1.0)

        sir2, sdr2 = t4.bss_nsrc_sir_sdr(est, s_t, [s_i1, s_i2], max_lag_samp=100)
        self.assertAlmostEqual(sir2, expected_db, delta=1.0)
        self.assertAlmostEqual(sdr2, expected_db, delta=1.0)

        sir1, _ = t4.bss_nsrc_sir_sdr(est, s_t, [s_i_sum], max_lag_samp=100)
        self.assertAlmostEqual(sir1, expected_db, delta=1.0)

    def test_spectral_balance_db_reflects_band_energy(self) -> None:
        sr = 48000
        t = np.arange(sr, dtype=np.float64) / sr
        body = np.sin(2.0 * np.pi * 500.0 * t)
        bass = 0.5 * np.sin(2.0 * np.pi * 200.0 * t)
        harsh = 0.1 * np.sin(2.0 * np.pi * 6000.0 * t)
        bal = t4.spectral_balance_db(body + bass + harsh, sr=sr, max_sec=1.0)
        self.assertAlmostEqual(bal["bass100_300"], -6.0, delta=0.5)
        self.assertAlmostEqual(bal["harsh4k_10k"], -20.0, delta=0.5)
        self.assertLess(bal["mid1k_4k"], -40.0)

    def test_compute_hybrid_lcmv_weights_nulls_and_das_low(self) -> None:
        torch.manual_seed(42)
        sr = 48000
        F, M = 129, 6
        freqs = torch.linspace(0.0, sr / 2.0, F)
        rng = np.random.default_rng(123)
        pos = torch.tensor(rng.uniform(-0.8, 0.8, size=(M,)), dtype=torch.float32)

        def make_steer(delay_s_per_m: float) -> torch.Tensor:
            phase = -2.0 * np.pi * freqs[:, None] * (pos[None, :] * delay_s_per_m)
            h = torch.complex(torch.cos(phase), torch.sin(phase))
            return h / torch.linalg.norm(h, dim=-1, keepdim=True)

        h_t = make_steer(0.0010)
        h_i = make_steer(-0.0017)
        Rn = torch.eye(M, dtype=torch.complex64).unsqueeze(0).repeat(F, 1, 1) * 0.05

        w = t4.compute_hybrid_lcmv_weights(h_t, [h_i], Rn, sr=sr, f_bass_hz=300.0, bass_mode="das")
        self.assertEqual(w.shape, (F, M))
        self.assertTrue(torch.isfinite(w.real).all())

        gain_t = torch.einsum("fm,fm->f", w.conj(), h_t)
        gain_i = torch.einsum("fm,fm->f", w.conj(), h_i)
        hi_mask = freqs >= 1500.0
        self.assertLess(float(torch.max(torch.abs(gain_t[hi_mask] - 1.0))), 0.08)
        self.assertLess(float(torch.median(torch.abs(gain_i[hi_mask]))), 0.05)

        lo_mask = freqs <= 150.0
        cos_lo = torch.abs(torch.einsum("fm,fm->f", w.conj(), h_t))[lo_mask] / (
            torch.linalg.norm(w[lo_mask], dim=-1) + 1e-12
        )
        self.assertGreater(float(torch.min(cos_lo)), 0.99)

        with self.assertRaises(ValueError):
            t4.compute_hybrid_lcmv_weights(h_t, [h_i], Rn, sr=sr, bass_mode="invalid")

    def test_apply_nbeam_wiener_suppresses_inactive_beam(self) -> None:
        F, T = 65, 50
        active = torch.ones((F, T), dtype=torch.complex64) * 2.0
        quiet = torch.ones((F, T), dtype=torch.complex64) * 0.1
        pn = [torch.full((F,), 1e-4, dtype=torch.float32), torch.full((F,), 1e-4, dtype=torch.float32)]

        out_a, out_b = t4.apply_nbeam_wiener([active, quiet], pn, use_silence_gate=True, sr=48000, n_fft=128)
        self.assertEqual(out_a.shape, (F, T))
        self.assertTrue(torch.isfinite(out_a.real).all())
        self.assertTrue(torch.isfinite(out_b.real).all())
        # Active beam stays close to original; quiet beam is strongly attenuated.
        self.assertGreater(float(torch.mean(torch.abs(out_a))), 1.5)
        self.assertLess(float(torch.mean(torch.abs(out_b))), 0.02)

    def test_hybrid_lcmv_auxiva_split_crossover_and_shape(self) -> None:
        torch.manual_seed(9)
        F, T = 65, 40
        sr, n_fft = 48000, 128
        b0 = torch.complex(torch.randn(F, T), torch.randn(F, T))
        b1 = torch.complex(torch.randn(F, T), torch.randn(F, T))
        out0, out1 = t4.hybrid_lcmv_auxiva_split(
            [b0, b1], sr=sr, n_fft=n_fft, f_lcmv_max=1200.0, f_iva_min=1500.0, n_iter=3
        )
        self.assertEqual(out0.shape, (F, T))
        self.assertEqual(out1.shape, (F, T))
        self.assertTrue(torch.isfinite(out0.real).all())
        self.assertTrue(torch.isfinite(out1.real).all())

        freqs = torch.linspace(0.0, sr / 2.0, F)
        lo_mask = freqs <= 1200.0
        torch.testing.assert_close(out0[lo_mask], b0[lo_mask], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(out1[lo_mask], b1[lo_mask], atol=1e-6, rtol=1e-6)

    def test_resample_clock_aligned_and_studio_detin_eq(self) -> None:
        x = np.arange(100, dtype=np.float64)[:, None]
        y = t4.resample_clock_aligned(x, t_start_samp=10.25, sro_ratio=1.0, n_out=20)
        np.testing.assert_allclose(y[:, 0], np.arange(20, dtype=np.float64) + 10.25, atol=1e-9)

        sr = 48000
        t = np.arange(sr // 2, dtype=np.float64) / sr
        sig = 0.2 * np.sin(2.0 * np.pi * 400.0 * t) + 0.2 * np.sin(2.0 * np.pi * 8000.0 * t)
        eq = t4.studio_detin_eq(sig, sr=sr)
        self.assertEqual(eq.shape, sig.shape)
        self.assertTrue(np.isfinite(eq).all())
        self.assertAlmostEqual(float(np.max(np.abs(eq))), 0.84, places=5)


if __name__ == "__main__":
    unittest.main()
