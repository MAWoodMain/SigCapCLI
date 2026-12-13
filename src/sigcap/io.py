"""Lossless NPZ and CSV/TSV/JSON I/O for SigCap captures and trend tables."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .protocol import BinaryHeader, CaptureData, SIGCAP_BIN_MAGIC


def _fmt_iso_utc(epoch_s: float) -> str:
    dt = datetime.fromtimestamp(epoch_s, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def save_npz(path: str | Path, cap: CaptureData, *, compressed: bool = False) -> Path:
    """Save lossless compact uint16 capture + full metadata to a .npz archive."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema": 1,
        "start_time_s": cap.start_time_s,
        "sample_rate_hz": cap.sample_rate_hz,
        "eff_osr": cap.eff_osr,
        "dropped_samples": cap.dropped_samples,
        "gap_indices": list(cap.gap_indices),
        "crc_verified": cap.crc_verified,
        "source": cap.source,
        "header": cap.header.to_dict(),
    }
    saver = np.savez_compressed if compressed else np.savez
    saver(
        out,
        i_codes=cap.i_codes.astype(np.uint16, copy=False),
        v_codes=cap.v_codes.astype(np.uint16, copy=False),
        metadata_json=np.array(json.dumps(meta)),
    )
    return out


def load_npz(path: str | Path) -> CaptureData:
    """Load a CaptureData archive saved by save_npz()."""
    with np.load(path, allow_pickle=False) as z:
        i_codes = np.asarray(z["i_codes"], dtype=np.uint16)
        v_codes = np.asarray(z["v_codes"], dtype=np.uint16)
        meta = json.loads(str(z["metadata_json"].item()))
    hd = meta["header"]
    hdr = BinaryHeader(
        magic=SIGCAP_BIN_MAGIC,
        header_bytes=68,
        format_version=int(hd.get("format_version", 2)),
        sample_count=int(v_codes.size),
        requested_rate_hz=int(hd.get("requested_rate_hz", meta["sample_rate_hz"])),
        achieved_rate_hz=int(hd.get("achieved_rate_hz", meta["sample_rate_hz"])),
        dropped_samples=int(meta.get("dropped_samples", 0)),
        iv_skew_ns=int(hd.get("iv_skew_ns", 0)),
        i_range_reg=int(hd.get("i_range_reg", 4)),
        v_range_reg=int(hd.get("v_range_reg", 4)),
        capture_mode=int(hd.get("capture_mode", 3)),
        flags=1 if hd.get("cal_valid") else 0,
        cal_version=int(hd.get("cal_version", 1)),
        i_zero_code=float(hd.get("i_zero_code", 32768.0)),
        i_v_per_a=float(hd.get("i_v_per_a", 0.0408333333)),
        i_polarity=float(hd.get("i_polarity", 1.0)),
        v_zero_code=float(hd.get("v_zero_code", 32768.0)),
        v_v_per_v=float(hd.get("v_v_per_v", 2.0 / 481.0)),
        v_polarity=float(hd.get("v_polarity", 1.0)),
        payload_crc32=0,
        header_crc32=0,
    )
    return CaptureData(
        header=hdr,
        i_codes=i_codes,
        v_codes=v_codes,
        start_time_s=float(meta.get("start_time_s", 0.0)),
        sample_rate_hz=float(meta["sample_rate_hz"]),
        eff_osr=int(meta.get("eff_osr", 1)),
        dropped_samples=int(meta.get("dropped_samples", 0)),
        gap_indices=tuple(int(g) for g in meta.get("gap_indices", [])),
        crc_verified=bool(meta.get("crc_verified", True)),
        source=str(meta.get("source", "file")),
    )


def save_csv(
    path: str | Path,
    cap: CaptureData,
    *,
    v_override: np.ndarray | None = None,
    i_override: np.ndarray | None = None,
    delimiter: str = ",",
    include_abs_time: bool = True,
    include_codes: bool = False,
    include_metadata: bool = True,
) -> Path:
    """Write waveform capture as CSV or TSV with optional microsecond UTC timestamps."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    v = v_override if v_override is not None else cap.v_volts()
    i = i_override if i_override is not None else cap.i_amps()
    p = v * i
    fs = cap.sample_rate_hz
    t0 = cap.start_time_s
    n = cap.sample_count

    with out.open("w", encoding="utf-8", newline="") as f:
        if include_metadata:
            f.write(
                f"# SigCap capture samples={n} rate_hz={fs:.3f} osr={cap.eff_osr} "
                f"dropped={cap.dropped_samples} start_utc={_fmt_iso_utc(t0) if t0 > 0 else 'N/A'}\n"
            )
        cols = ["index", "time_s"]
        if include_abs_time and t0 > 0:
            cols.append("timestamp_iso")
        cols.extend(["v_volts", "i_amps", "power_w"])
        if include_codes:
            cols.extend(["v_code", "i_code"])

        writer = csv.writer(f, delimiter=delimiter)
        writer.writerow(cols)

        has_abs = include_abs_time and t0 > 0
        inv_fs = 1.0 / fs if fs > 0 else 0.0
        for k in range(n):
            t_rel = k * inv_fs
            row: list[Any] = [k, f"{t_rel:.6f}"]
            if has_abs:
                row.append(_fmt_iso_utc(t0 + t_rel))
            row.extend([f"{v[k]:.4f}", f"{i[k]:.6f}", f"{p[k]:.4f}"])
            if include_codes:
                row.extend([int(cap.v_codes[k]), int(cap.i_codes[k])])
            writer.writerow(row)
    return out


def load_csv_waveform(path: str | Path) -> tuple[np.ndarray, np.ndarray, float]:
    """Load (v_volts, i_amps, fs_hz) from a SigCap CSV/TSV file for offline analysis."""
    p = Path(path)
    fs_meta: float | None = None
    lines: list[str] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                for tok in line[1:].split():
                    if tok.startswith(("rate_hz=", "ach_hz=")):
                        try:
                            fs_meta = float(tok.split("=", 1)[1])
                        except ValueError:
                            pass
                continue
            if line.strip():
                lines.append(line)

    if len(lines) < 2:
        raise ValueError(f"CSV file {p} has no waveform rows")

    first = lines[0]
    delim = "\t" if "\t" in first else (";" if ";" in first else ",")
    reader = csv.DictReader(lines, delimiter=delim)
    v_list: list[float] = []
    i_list: list[float] = []
    t_list: list[float] = []
    time_key: str | None = None
    time_scale = 1.0
    if reader.fieldnames:
        for fn in reader.fieldnames:
            if fn == "time_s":
                time_key, time_scale = fn, 1.0
            elif fn == "time_ms":
                time_key, time_scale = fn, 1e-3
            elif fn == "time_us":
                time_key, time_scale = fn, 1e-6

    for row in reader:
        if "v_volts" not in row or "i_amps" not in row:
            raise ValueError(f"CSV file {p} must contain 'v_volts' and 'i_amps' columns")
        v_list.append(float(row["v_volts"]))
        i_list.append(float(row["i_amps"]))
        if time_key and row.get(time_key):
            t_list.append(float(row[time_key]) * time_scale)

    v_arr = np.array(v_list, dtype=np.float64)
    i_arr = np.array(i_list, dtype=np.float64)
    if fs_meta is None and len(t_list) >= 2:
        dt = (t_list[-1] - t_list[0]) / (len(t_list) - 1)
        if dt > 0:
            fs_meta = 1.0 / dt
    if fs_meta is None or fs_meta <= 0:
        raise ValueError("Could not determine sample rate from CSV metadata or time column (pass --rate)")
    return v_arr, i_arr, fs_meta


def save_trend_csv(path: str | Path, points: list[dict[str, Any]], *, delimiter: str = ",") -> Path:
    """Write aggregated trend points to CSV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter=delimiter)
        writer.writerow(["rel_time_s", "timestamp_iso", "samples", "v_rms", "i_rms", "real_power_w", "apparent_va", "power_factor"])
        for pt in points:
            writer.writerow(
                [
                    f"{pt['rel_time_s']:.4f}",
                    _fmt_iso_utc(pt["epoch_s"]) if pt["epoch_s"] > 0 else "",
                    pt["samples"],
                    f"{pt['v_rms']:.4f}",
                    f"{pt['i_rms']:.6f}",
                    f"{pt['real_power_w']:.4f}",
                    f"{pt['apparent_va']:.4f}",
                    f"{pt['power_factor']:.4f}",
                ]
            )
    return out
