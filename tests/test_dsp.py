import math
import unittest

import numpy as np

from sigcap.dsp import analyze_harmonics, apply_soft_filter, compute_stats, compute_trend


class TestDsp(unittest.TestCase):
    def test_stats_harmonics_phase_and_peaks_accuracy(self) -> None:
        fs = 10_000.0
        n = 20_000  # 2.0 s = 100 cycles @ 50 Hz
        t = np.arange(n, dtype=np.float64) / fs
        f1 = 50.0
        phi1 = math.radians(-30.0)
        phi3 = math.radians(45.0)

        v = 230.0 * math.sqrt(2) * np.cos(2 * math.pi * f1 * t) + 4.6 * math.sqrt(2) * np.cos(2 * math.pi * 3 * f1 * t)
        i = (
            1.0 * math.sqrt(2) * np.cos(2 * math.pi * f1 * t + phi1)
            + 0.2 * math.sqrt(2) * np.cos(2 * math.pi * 2 * f1 * t)
            + 0.6 * math.sqrt(2) * np.cos(2 * math.pi * 3 * f1 * t + phi3)
        )

        st = compute_stats(v, i, fs)
        self.assertLess(abs(st["voltage"]["rms"] - math.hypot(230.0, 4.6)), 0.05)
        self.assertLess(abs(st["current"]["rms"] - math.hypot(1.0, 0.2, 0.6)), 0.002)
        self.assertLess(abs(st["mains_freq_hz"] - 50.0), 0.01)

        harm = analyze_harmonics(v, i, fs, max_harmonic=15)
        self.assertLess(abs(harm["fundamental_hz"] - 50.0), 0.01)
        self.assertEqual(harm["cycles"], 100)
        self.assertLess(abs(harm["thd_v_pct"] - 2.0), 0.1)
        self.assertLess(abs(harm["thd_i_pct"] - math.hypot(0.2, 0.6) * 100.0), 0.1)
        self.assertLess(abs(harm["thd_i_odd_pct"] - 60.0), 0.1)
        self.assertLess(abs(harm["thd_i_even_pct"] - 20.0), 0.1)
        self.assertLess(abs(harm["displacement_pf"] - math.cos(phi1)), 0.002)

        h1, h2, h3 = harm["harmonics"][0], harm["harmonics"][1], harm["harmonics"][2]
        self.assertLess(abs(h1["phase_deg"] - (-30.0)), 0.2)
        self.assertLess(abs(h2["i_rms"] - 0.2), 0.002)
        self.assertLess(abs(h3["phase_deg"] - 45.0), 0.2)
        self.assertEqual(harm["peaks_i"][0]["tag"], "H1")
        self.assertEqual(harm["peaks_i"][1]["tag"], "H3")

    def test_soft_filter_suppresses_chopper_and_preserves_mains(self) -> None:
        fs = 80_000.0
        n = 16_000  # 0.2 s
        t = np.arange(n, dtype=np.float64) / fs
        v = 230.0 * math.sqrt(2) * np.sin(2 * math.pi * 50.0 * t)
        i = 1.0 * math.sqrt(2) * np.sin(2 * math.pi * 50.0 * t) + 0.5 * np.sin(2 * math.pi * 30_600.0 * t)

        vf, if_ = apply_soft_filter(v, i, fs, lpf_hz=10_000.0, notch_hz=30_600.0)
        # Exact 8 full 50 Hz cycles (1600 samples/cycle @ 80 kSPS) away from filter edges
        s = slice(1600, n - 1600)
        self.assertLess(abs(float(np.sqrt(np.mean(vf[s] ** 2))) - 230.0), 0.1)
        self.assertLess(abs(float(np.sqrt(np.mean(if_[s] ** 2))) - 1.0), 0.01)

    def test_cycle_locked_trend_eliminates_ripple(self) -> None:
        fs = 10_000.0
        n = 10_000
        t = np.arange(n, dtype=np.float64) / fs
        v = 230.0 * math.sqrt(2) * np.sin(2 * math.pi * 50.0 * t)
        i = 2.0 * math.sqrt(2) * np.sin(2 * math.pi * 50.0 * t)
        pts = compute_trend(v, i, fs, 1700000000.0, interval_ms=50.0, cycle_lock=True)
        self.assertGreaterEqual(len(pts), 10)
        p_vals = [p["real_power_w"] for p in pts]
        self.assertLess(max(p_vals) - min(p_vals), 0.2)
        self.assertLess(abs(sum(p_vals) / len(p_vals) - 460.0), 0.2)
