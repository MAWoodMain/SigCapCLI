import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sigcap.cli import main
from sigcap.io import load_npz, save_csv, save_npz
from sigcap.protocol import BinaryHeader, CaptureData, SIGCAP_BIN_MAGIC


def _make_capture(n: int = 4000, fs: float = 10_000.0) -> CaptureData:
    t = np.arange(n, dtype=np.float64) / fs
    v_v = 230.0 * math.sqrt(2) * np.sin(2 * math.pi * 50.0 * t)
    i_a = 0.5 * math.sqrt(2) * np.sin(2 * math.pi * 50.0 * t) + 0.25 * math.sqrt(2) * np.sin(2 * math.pi * 150.0 * t)
    v_vpv = 2.0 / 481.0
    i_vpa = 0.0408333333
    lsb = 5.12 / 65536.0
    v_codes = np.round(32768.0 + (v_v * v_vpv) / lsb).astype(np.uint16)
    i_codes = np.round(32768.0 + (i_a * i_vpa) / lsb).astype(np.uint16)
    hdr = BinaryHeader(
        magic=SIGCAP_BIN_MAGIC,
        header_bytes=68,
        format_version=2,
        sample_count=n,
        requested_rate_hz=int(fs),
        achieved_rate_hz=int(fs),
        dropped_samples=0,
        iv_skew_ns=0,
        i_range_reg=4,
        v_range_reg=4,
        capture_mode=3,
        flags=1,
        cal_version=1,
        i_zero_code=32768.0,
        i_v_per_a=i_vpa,
        i_polarity=1.0,
        v_zero_code=32768.0,
        v_v_per_v=v_vpv,
        v_polarity=1.0,
        payload_crc32=0,
        header_crc32=0,
    )
    return CaptureData(
        header=hdr,
        i_codes=i_codes,
        v_codes=v_codes,
        start_time_s=1700000000.0,
        sample_rate_hz=fs,
        eff_osr=34,
        dropped_samples=0,
        crc_verified=True,
        source="test",
    )


class TestCliAndIo(unittest.TestCase):
    def test_npz_and_csv_roundtrip_and_cli_analyze(self) -> None:
        cap = _make_capture()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            npz_path = save_npz(tmp_path / "lamp.npz", cap)
            reloaded = load_npz(npz_path)
            self.assertEqual(reloaded.sample_count, cap.sample_count)
            self.assertEqual(reloaded.eff_osr, 34)
            np.testing.assert_array_equal(reloaded.i_codes, cap.i_codes)
            np.testing.assert_array_equal(reloaded.v_codes, cap.v_codes)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main(["analyze", str(npz_path), "--json"])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertTrue(out["ok"])
            self.assertLess(abs(out["stats"]["voltage"]["rms"] - 230.0), 0.5)
            self.assertLess(abs(out["harmonics"]["thd_i_pct"] - 50.0), 1.0)
            self.assertEqual(out["harmonics"]["peaks_i"][0]["tag"], "H1")
            self.assertEqual(out["harmonics"]["peaks_i"][1]["tag"], "H3")

            csv_path = save_csv(tmp_path / "lamp.csv", cap)
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = main(["analyze", str(csv_path), "--json"])
            self.assertEqual(rc2, 0)
            out2 = json.loads(buf2.getvalue())
            self.assertTrue(out2["ok"])
            self.assertLess(abs(out2["stats"]["voltage"]["rms"] - 230.0), 0.5)
