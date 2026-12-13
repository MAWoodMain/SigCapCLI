"""Headless CLI for SigCap hardware (human-friendly tables + strict JSON for scripting/agents)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .dsp import (
    analyze_harmonics,
    apply_soft_filter,
    compute_stats,
    compute_trend,
)
from .io import load_csv_waveform, load_npz, save_csv, save_npz, save_trend_csv
from .protocol import CaptureData, ProtocolError
from .transport import HttpClient, SigCapError, connect, discover_devices


def _emit_json(obj: Any) -> None:
    sys.stdout.write(json.dumps(obj, indent=2, sort_keys=False) + "\n")
    sys.stdout.flush()


def _fmt_i(amps: float) -> str:
    a = abs(amps)
    if 0 < a < 1e-3:
        return f"{amps * 1e6:.1f} uA"
    if 0 < a < 1.0:
        return f"{amps * 1000.0:.2f} mA"
    return f"{amps:.3f} A"


def _fmt_freq(hz: float) -> str:
    if hz >= 1000.0:
        return f"{hz / 1000.0:.3f} kHz"
    return f"{hz:.2f} Hz"


def _print_stats_summary(stats: dict[str, Any], harmonics: dict[str, Any] | None = None) -> None:
    v = stats["voltage"]
    i = stats["current"]
    f_str = f"{stats['mains_freq_hz']:.3f} Hz ({stats['freq_cycles']} cyc)" if stats["mains_freq_hz"] else "N/A"
    print(
        f"Samples: {stats['sample_count']:,} @ {stats['sample_rate_hz'] / 1000:.1f} kSPS "
        f"({stats['duration_s']:.3f} s)"
    )
    print(
        f"Voltage: {v['rms']:.2f} Vrms (AC {v['ac_rms']:.2f} V, DC {v['mean']:+.2f} V, "
        f"Pk {v['min']:.1f}/{v['max']:+.1f} V, CF {v['crest_factor']:.2f}x)"
    )
    print(
        f"Current: {_fmt_i(i['rms'])} rms (AC {_fmt_i(i['ac_rms'])}, DC {_fmt_i(i['mean'])}, "
        f"Pk {_fmt_i(i['min'])}/{_fmt_i(i['max'])}, CF {i['crest_factor']:.2f}x)"
    )
    print(
        f"Power:   P={stats['real_power_w']:.3f} W · S={stats['apparent_power_va']:.3f} VA · "
        f"Q={stats['reactive_power_var']:.3f} var · PF={stats['power_factor']:.3f} · Freq={f_str}"
    )
    print(f"Energy:  {stats['energy_j']:.4f} J · I2t={stats['i2t_a2s']:.6g} A^2s")

    if harmonics:
        f1 = harmonics["fundamental_hz"]
        thd_v = harmonics["thd_v_pct"]
        thd_i = harmonics["thd_i_pct"]
        dpf = harmonics["displacement_pf"]
        df = harmonics["distortion_factor"]
        print(
            f"\nHarmonics: f1={f'{f1:.2f} Hz' if f1 else 'N/A'} ({harmonics['cycles']} cyc) · "
            f"THD_V={f'{thd_v:.2f}%' if thd_v is not None else 'N/A'} · "
            f"THD_I={f'{thd_i:.1f}%' if thd_i is not None else 'N/A'} · "
            f"DPF={f'{dpf:.3f}' if dpf is not None else 'N/A'} · "
            f"DF={f'{df:.3f}' if df is not None else 'N/A'}"
        )
        rows = harmonics.get("harmonics", [])
        if rows:
            print(f"{'H':>3}  {'FREQ':>10}  {'V RMS':>9}  {'I RMS':>10}  {'%H1_I':>7}  {'ANG(I-V)':>9}  {'P (W)':>8}")
            for r in rows:
                ang = f"{r['phase_deg']:+.1f} deg" if r["phase_deg"] is not None else "---"
                print(
                    f"H{r['order']:<2}  {_fmt_freq(r['freq_hz']):>10}  {r['v_rms']:>8.2f}V  "
                    f"{_fmt_i(r['i_rms']):>10}  {r['i_pct_h1']:>6.1f}%  {ang:>9}  {r['power_w']:>+8.3f}"
                )
        peaks = harmonics.get("peaks_i", [])
        if peaks:
            print(f"\nTop Current Spectral Peaks (FFT {harmonics['n_fft']}-pt, {harmonics['bin_hz']:.2f} Hz/bin):")
            print(f"{'#':>2}  {'FREQ':>10}  {'MAG RMS':>10}  {'dBc':>7}  {'TAG'}")
            for pk in peaks[:10]:
                print(
                    f"{pk['rank']:>2}  {_fmt_freq(pk['freq_hz']):>10}  {_fmt_i(pk['mag_rms']):>10}  "
                    f"{pk['dbc']:>7.1f}  {pk['tag']}"
                )


def _save_capture_outputs(
    cap: CaptureData,
    v: np.ndarray,
    i: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, str]:
    written: dict[str, str] = {}
    if getattr(args, "out", None):
        p = Path(args.out)
        ext = p.suffix.lower()
        if ext == ".npz":
            save_npz(p, cap, compressed=getattr(args, "compress", False))
        elif ext == ".tsv":
            save_csv(
                p,
                cap,
                v_override=v,
                i_override=i,
                delimiter="\t",
                include_abs_time=not getattr(args, "no_abs_time", False),
                include_codes=getattr(args, "include_codes", False),
            )
        else:
            save_csv(
                p,
                cap,
                v_override=v,
                i_override=i,
                delimiter=",",
                include_abs_time=not getattr(args, "no_abs_time", False),
                include_codes=getattr(args, "include_codes", False),
            )
        written["waveform"] = str(p.resolve())

    if getattr(args, "trend_out", None):
        tp = Path(args.trend_out)
        pts = compute_trend(
            v,
            i,
            cap.sample_rate_hz,
            cap.start_time_s,
            interval_ms=getattr(args, "trend_interval_ms", 100.0),
            cycle_lock=not getattr(args, "no_cycle_lock", False),
        )
        save_trend_csv(tp, pts)
        written["trend"] = str(tp.resolve())
    return written


def _analyze_arrays(
    v: np.ndarray,
    i: np.ndarray,
    fs_hz: float,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any] | None]:
    if getattr(args, "filter", False):
        lpf = getattr(args, "lpf_hz", 10_000.0)
        v, i = apply_soft_filter(v, i, fs_hz, lpf_hz=lpf if lpf > 0 else None)
    stats = compute_stats(v, i, fs_hz)
    harmonics = None
    if getattr(args, "harmonics", False):
        f1_arg = getattr(args, "fundamental", None)
        harmonics = analyze_harmonics(
            v,
            i,
            fs_hz,
            fundamental_hz=f1_arg,
            max_harmonic=getattr(args, "max_harmonic", 25),
            top_peaks=getattr(args, "top_peaks", 15),
        )
    return v, i, stats, harmonics


def _cmd_discover(args: argparse.Namespace) -> int:
    devices = discover_devices(probe_mdns=not args.no_mdns)
    if args.json:
        _emit_json({"ok": True, "count": len(devices), "devices": [d.to_dict() for d in devices]})
        return 0
    if not devices:
        print("No SigCap devices found over USB or mDNS.")
        return 0
    for d in devices:
        print(f"[{d.transport.upper():7s}] {d.target:<18s} {d.description}")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    client = connect(host=args.host, port=args.port, use_usb=args.usb, timeout=args.timeout)
    try:
        st = client.status()
    finally:
        client.close()
    if args.json:
        _emit_json(st)
        return 0
    w = st.get("wifi", {})
    adc = st.get("adc", {})
    cal = st.get("calibration", {})
    print(f"Board:   {st.get('board')} {st.get('rev')} · FW v{st.get('fw_version')} ({st.get('idf_version')})")
    print(f"MAC:     {st.get('mac')} · Power: {st.get('power_source')} · Temp: {st.get('temp_c', 0):.1f} C")
    print(f"Wi-Fi:   {w.get('mode', '?').upper()} · SSID={w.get('ssid') or '-'} · IP={w.get('ip')} · {w.get('mdns_name')} ({w.get('rssi')} dBm)")
    print(f"ADC:     I={adc.get('i_range_name')} · V={adc.get('v_range_name')}")
    print(f"Cal:     valid={cal.get('valid')} · i_zero={cal.get('i_zero_code')} · v_zero={cal.get('v_zero_code')}")
    return 0


def _cmd_record(args: argparse.Namespace) -> int:
    client = connect(host=args.host, port=args.port, use_usb=args.usb, timeout=args.timeout)
    show_prog = not args.quiet and not args.json and sys.stderr.isatty()

    def _prog(samples: int, drops: int, sec: float) -> None:
        if show_prog:
            sys.stderr.write(f"\rRecording: {sec:6.2f} s · {samples:,} pairs · drops={drops}   ")
            sys.stderr.flush()

    try:
        cap = client.record(
            duration_s=args.duration if args.samples is None else None,
            max_samples=args.samples,
            rate_hz=args.rate,
            osr=args.osr,
            on_progress=_prog,
        )
    finally:
        if show_prog:
            sys.stderr.write("\n")
        client.close()

    v, i, stats, harmonics = _analyze_arrays(cap.v_volts(), cap.i_amps(), cap.sample_rate_hz, args)
    files = _save_capture_outputs(cap, v, i, args)

    result: dict[str, Any] = {
        "ok": True,
        "target": client.label,
        "transport": client.kind,
        "eff_osr": cap.eff_osr,
        "dropped_samples": cap.dropped_samples,
        "gap_events": len(cap.gap_indices),
        "crc_verified": cap.crc_verified,
        "filtered": bool(args.filter),
        "files": files,
        "stats": stats,
    }
    if harmonics is not None:
        result["harmonics"] = harmonics

    if args.json:
        _emit_json(result)
    else:
        print(
            f"Target:  {client.label} ({client.kind}) · OSR {cap.eff_osr}x · "
            f"Drops: {cap.dropped_samples} ({len(cap.gap_indices)} gaps)"
        )
        _print_stats_summary(stats, harmonics)
        for k, path in files.items():
            print(f"Saved {k}: {path}")

    if args.fail_on_drop and cap.dropped_samples > 0:
        if not args.json:
            sys.stderr.write(f"Error: {cap.dropped_samples} sample(s) dropped (--fail-on-drop).\n")
        return 2
    return 0


def _cmd_capture(args: argparse.Namespace) -> int:
    client = connect(host=args.host, port=args.port, use_usb=args.usb, timeout=args.timeout)
    try:
        cap = client.capture(count=args.count, rate_hz=args.rate, osr=args.osr)
    finally:
        client.close()

    v, i, stats, harmonics = _analyze_arrays(cap.v_volts(), cap.i_amps(), cap.sample_rate_hz, args)
    files = _save_capture_outputs(cap, v, i, args)

    result: dict[str, Any] = {
        "ok": True,
        "target": client.label,
        "transport": client.kind,
        "eff_osr": cap.eff_osr,
        "dropped_samples": cap.dropped_samples,
        "crc_verified": cap.crc_verified,
        "filtered": bool(args.filter),
        "files": files,
        "stats": stats,
    }
    if harmonics is not None:
        result["harmonics"] = harmonics

    if args.json:
        _emit_json(result)
    else:
        print(f"Target:  {client.label} ({client.kind}) · OSR {cap.eff_osr}x · Drops: {cap.dropped_samples}")
        _print_stats_summary(stats, harmonics)
        for k, path in files.items():
            print(f"Saved {k}: {path}")

    if args.fail_on_drop and cap.dropped_samples > 0:
        return 2
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    p = Path(args.file)
    if not p.exists():
        raise SigCapError(f"File not found: {p}")

    if p.suffix.lower() == ".npz":
        cap = load_npz(p)
        v = cap.v_volts()
        i = cap.i_amps()
        fs_hz = args.rate if args.rate is not None else cap.sample_rate_hz
        meta = {
            "file": str(p.resolve()),
            "eff_osr": cap.eff_osr,
            "dropped_samples": cap.dropped_samples,
            "gap_events": len(cap.gap_indices),
        }
    else:
        v, i, fs_csv = load_csv_waveform(p)
        fs_hz = args.rate if args.rate is not None else fs_csv
        meta = {"file": str(p.resolve())}

    args.harmonics = True  # offline analyze always includes harmonics & peaks unless disabled
    _, _, stats, harmonics = _analyze_arrays(v, i, fs_hz, args)
    result = {"ok": True, **meta, "filtered": bool(args.filter), "stats": stats, "harmonics": harmonics}
    if args.json:
        _emit_json(result)
    else:
        print(f"File:    {p}")
        _print_stats_summary(stats, harmonics)
    return 0


def _cmd_monitor(args: argparse.Namespace) -> int:
    client = connect(host=args.host, port=args.port, use_usb=args.usb, timeout=args.timeout)
    if not isinstance(client, HttpClient):
        client.close()
        raise SigCapError("`sigcap monitor` requires a Wi-Fi/HTTP connection (--host <ip|mdns>).")

    interval_s = max(0.05, float(args.interval))
    count_limit = args.count
    emitted = 0
    acc_v: list[np.ndarray] = []
    acc_i: list[np.ndarray] = []
    acc_n = 0
    acc_drops = 0

    if not args.json:
        print(f"{'TIME':>8}  {'V RMS':>8}  {'I RMS':>10}  {'POWER':>9}  {'VA':>8}  {'PF':>6}  {'FREQ':>9}  {'DRP':>4}")

    try:
        for hdr, chdr, ic, vc, eosr in client.iter_stream(rate_hz=args.rate, osr=args.osr):
            fs = float(hdr.achieved_rate_hz or args.rate)
            target_n = max(16, int(round(interval_s * fs)))
            lsb_i = hdr.i_span_volts / 65536.0
            lsb_v = hdr.v_span_volts / 65536.0
            sc_i = hdr.i_polarity / hdr.i_v_per_a if hdr.i_v_per_a else 0.0
            sc_v = hdr.v_polarity / hdr.v_v_per_v if hdr.v_v_per_v else 0.0
            i_a = (ic.astype(np.float64) - hdr.i_zero_code) * (lsb_i * sc_i)
            v_v = (vc.astype(np.float64) - hdr.v_zero_code) * (lsb_v * sc_v)
            acc_v.append(v_v)
            acc_i.append(i_a)
            acc_n += ic.size
            acc_drops += int(chdr.dropped)

            if acc_n >= target_n:
                v_blk = np.concatenate(acc_v)
                i_blk = np.concatenate(acc_i)
                acc_v.clear()
                acc_i.clear()
                st = compute_stats(v_blk, i_blk, fs)
                now_s = time.time()
                row = {
                    "epoch_s": now_s,
                    "samples": acc_n,
                    "rate_hz": fs,
                    "eff_osr": eosr,
                    "dropped": acc_drops,
                    "v_rms": st["voltage"]["rms"],
                    "i_rms": st["current"]["rms"],
                    "real_power_w": st["real_power_w"],
                    "apparent_va": st["apparent_power_va"],
                    "power_factor": st["power_factor"],
                    "mains_freq_hz": st["mains_freq_hz"],
                }
                if args.json:
                    sys.stdout.write(json.dumps(row) + "\n")
                    sys.stdout.flush()
                else:
                    t_str = time.strftime("%H:%M:%S", time.localtime(now_s))
                    f_str = f"{row['mains_freq_hz']:.3f} Hz" if row["mains_freq_hz"] else "---"
                    print(
                        f"{t_str:>8}  {row['v_rms']:>7.2f}V  {_fmt_i(row['i_rms']):>10}  "
                        f"{row['real_power_w']:>8.2f}W  {row['apparent_va']:>7.2f}  "
                        f"{row['power_factor']:>6.3f}  {f_str:>9}  {acc_drops:>4}",
                        flush=True,
                    )
                acc_n = 0
                acc_drops = 0
                emitted += 1
                if count_limit is not None and emitted >= count_limit:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        client.close()
    return 0


def _cmd_wifi(args: argparse.Namespace) -> int:
    client = connect(host=args.host, port=args.port, use_usb=args.usb, timeout=args.timeout)
    try:
        if args.wifi_action == "status":
            res = client.wifi_status()
        elif args.wifi_action == "scan":
            res = client.wifi_scan()
        elif args.wifi_action == "set":
            res = client.wifi_set(
                ssid=args.ssid,
                password=args.password,
                hostname=args.hostname,
                autoconnect=args.autoconnect,
                tx_power_dbm=args.tx_power,
                connect=not args.no_connect,
            )
        elif args.wifi_action == "clear":
            res = client.wifi_clear()
        else:
            raise SigCapError(f"Unknown wifi action: {args.wifi_action}")
    finally:
        client.close()

    if args.json:
        _emit_json(res)
    else:
        print(json.dumps(res, indent=2))
    return 0


def _cmd_adc(args: argparse.Namespace) -> int:
    client = connect(host=args.host, port=args.port, use_usb=args.usb, timeout=args.timeout)
    try:
        if args.adc_action == "regs":
            res = client.adc_regs()
        elif args.adc_action == "read":
            res = client.adc_read(n=args.samples)
        elif args.adc_action == "config":
            res = client.adc_config(
                i_range=args.i_range,
                v_range=args.v_range,
                clear_alarms=args.clear_alarms,
                reset_defaults=args.reset_defaults,
            )
        elif args.adc_action == "clear-alarms":
            res = client.adc_config(clear_alarms=True)
        else:
            raise SigCapError(f"Unknown adc action: {args.adc_action}")
    finally:
        client.close()

    if args.json:
        _emit_json(res)
    else:
        print(json.dumps(res, indent=2))
    return 0


def _cmd_cal(args: argparse.Namespace) -> int:
    client = connect(host=args.host, port=args.port, use_usb=args.usb, timeout=args.timeout)
    try:
        if args.cal_action == "get":
            res = client.cal_get()
        elif args.cal_action == "zero":
            res = client.cal_zero(channel=args.channel)
        elif args.cal_action == "reset":
            res = client.cal_reset()
        elif args.cal_action == "set":
            res = client.cal_set(
                i_zero_code=args.i_zero,
                i_v_per_a=args.i_v_per_a,
                i_polarity=args.i_polarity,
                v_zero_code=args.v_zero,
                v_v_per_v=args.v_v_per_v,
                v_polarity=args.v_polarity,
            )
        else:
            raise SigCapError(f"Unknown cal action: {args.cal_action}")
    finally:
        client.close()

    if args.json:
        _emit_json(res)
    else:
        print(json.dumps(res, indent=2))
    return 0


def _cmd_selftest(args: argparse.Namespace) -> int:
    client = connect(host=args.host, port=args.port, use_usb=args.usb, timeout=args.timeout)
    try:
        res = client.selftest()
    finally:
        client.close()
    if args.json:
        _emit_json(res)
    else:
        print(json.dumps(res, indent=2))
    return 0 if res.get("failed", 0) == 0 and res.get("ok", True) else 2


def _cmd_reboot(args: argparse.Namespace) -> int:
    client = connect(host=args.host, port=args.port, use_usb=args.usb, timeout=args.timeout)
    try:
        res = client.reboot()
    finally:
        client.close()
    if args.json:
        _emit_json(res)
    else:
        print("Device rebooting.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--host", default=None, help="Device IP or mDNS hostname (or set SIGCAP_HOST)")
    common.add_argument("--port", default=None, help="USB serial port e.g. /dev/ttyACM0 (or set SIGCAP_PORT)")
    common.add_argument("--usb", action="store_true", help="Auto-select first attached SigCap USB port")
    common.add_argument("--timeout", type=float, default=10.0, help="Transport timeout in seconds (default: 10)")
    common.add_argument("--json", action="store_true", help="Emit machine-readable JSON on stdout")
    common.add_argument("-q", "--quiet", action="store_true", help="Suppress stderr progress messages")

    parser = argparse.ArgumentParser(
        prog="sigcap",
        description="Headless CLI & SDK for SigCap isolated AC waveform & power capture hardware.",
        parents=[common],
    )
    parser.add_argument("-V", "--version", action="version", version=f"sigcap {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # discover
    p_disc = sub.add_parser("discover", parents=[common], help="Discover SigCap devices over USB and mDNS")
    p_disc.add_argument("--no-mdns", action="store_true", help="Skip mDNS discovery")
    p_disc.set_defaults(func=_cmd_discover)

    # status
    p_stat = sub.add_parser("status", parents=[common], help="Query board, Wi-Fi, ADC, and calibration status")
    p_stat.set_defaults(func=_cmd_status)

    # Shared DSP / export flags for record & capture
    cap_opts = argparse.ArgumentParser(add_help=False)
    cap_opts.add_argument("-r", "--rate", type=int, default=80000, help="Sample rate per channel in Hz (default: 80000)")
    cap_opts.add_argument("--osr", type=int, default=0, help="Hardware oversampling: 0=auto, 1=off, 2..64=explicit")
    cap_opts.add_argument("-o", "--out", default=None, help="Save raw waveform to .npz, .csv, or .tsv")
    cap_opts.add_argument("--compress", action="store_true", help="Use compressed NPZ when saving .npz")
    cap_opts.add_argument("--include-codes", action="store_true", help="Include raw uint16 ADC codes in CSV/TSV")
    cap_opts.add_argument("--no-abs-time", action="store_true", help="Omit ISO UTC timestamp column in CSV/TSV")
    cap_opts.add_argument("--trend-out", default=None, help="Also save aggregated RMS/Power trend CSV")
    cap_opts.add_argument("--trend-interval-ms", type=float, default=100.0, help="Trend interval in ms (default: 100)")
    cap_opts.add_argument("--no-cycle-lock", action="store_true", help="Use fixed ms trend intervals instead of AC cycle lock")
    cap_opts.add_argument("--filter", action="store_true", help="Apply zero-phase chopper notch + 10 kHz Butterworth LPF")
    cap_opts.add_argument("--lpf-hz", type=float, default=10000.0, help="LPF cutoff Hz when --filter is set (0 to disable)")
    cap_opts.add_argument("--harmonics", action="store_true", help="Compute harmonic analyzer (H1..H25, THD, phase) & peak table")
    cap_opts.add_argument("--fundamental", type=float, default=None, help="Lock fundamental Hz (default: auto-detect)")
    cap_opts.add_argument("--max-harmonic", type=int, default=25, help="Max harmonic order (default: 25)")
    cap_opts.add_argument("--top-peaks", type=int, default=15, help="Number of spectral peaks (default: 15)")
    cap_opts.add_argument("--fail-on-drop", action="store_true", help="Exit with code 2 if any samples were dropped")

    # record (gapless continuous stream)
    p_rec = sub.add_parser("record", parents=[common, cap_opts], help="Record gapless continuous raw waveforms")
    p_rec.add_argument("-d", "--duration", type=float, default=2.0, help="Recording duration in seconds (default: 2.0)")
    p_rec.add_argument("-n", "--samples", type=int, default=None, help="Exact sample pairs to record (overrides --duration)")
    p_rec.set_defaults(func=_cmd_record)

    # capture (single-shot block)
    p_cap = sub.add_parser("capture", parents=[common, cap_opts], help="Acquire a single synchronous block capture")
    p_cap.add_argument("-n", "--count", type=int, default=4096, help="Sample pairs to capture (64..262144, default: 4096)")
    p_cap.set_defaults(func=_cmd_capture)

    # analyze (offline file analysis)
    p_an = sub.add_parser("analyze", parents=[common], help="Offline stats, harmonic & peak analysis on a .npz or .csv file")
    p_an.add_argument("file", help="Path to a SigCap .npz or .csv/.tsv capture file")
    p_an.add_argument("-r", "--rate", type=float, default=None, help="Override sample rate in Hz")
    p_an.add_argument("--filter", action="store_true", help="Apply zero-phase chopper notch + LPF before analysis")
    p_an.add_argument("--lpf-hz", type=float, default=10000.0, help="LPF cutoff Hz when --filter is set")
    p_an.add_argument("--fundamental", type=float, default=None, help="Lock fundamental Hz (default: auto-detect)")
    p_an.add_argument("--max-harmonic", type=int, default=25, help="Max harmonic order (default: 25)")
    p_an.add_argument("--top-peaks", type=int, default=15, help="Number of spectral peaks (default: 15)")
    p_an.set_defaults(func=_cmd_analyze)

    # monitor (live NDJSON / table stream)
    p_mon = sub.add_parser("monitor", parents=[common], help="Stream live Vrms/Irms/Power/Freq telemetry (NDJSON with --json)")
    p_mon.add_argument("-i", "--interval", type=float, default=0.5, help="Reporting interval in seconds (default: 0.5)")
    p_mon.add_argument("-r", "--rate", type=int, default=10000, help="Underlying stream sample rate in Hz (default: 10000)")
    p_mon.add_argument("--osr", type=int, default=0, help="Hardware oversampling ratio (default: 0 auto)")
    p_mon.add_argument("-c", "--count", type=int, default=None, help="Stop after N intervals (default: run until Ctrl+C)")
    p_mon.set_defaults(func=_cmd_monitor)

    # wifi
    p_wifi = sub.add_parser("wifi", parents=[common], help="Manage Wi-Fi credentials, scan, and station status")
    wsub = p_wifi.add_subparsers(dest="wifi_action", required=True)
    wsub.add_parser("status", parents=[common], help="Get current Wi-Fi status")
    wsub.add_parser("scan", parents=[common], help="Scan nearby 2.4 GHz Wi-Fi APs")
    p_wset = wsub.add_parser("set", parents=[common], help="Save Wi-Fi credentials to NVS and connect")
    p_wset.add_argument("--ssid", default=None, help="Wi-Fi SSID")
    p_wset.add_argument("--password", default=None, help="Wi-Fi password")
    p_wset.add_argument("--hostname", default=None, help="mDNS hostname (without .local)")
    p_wset.add_argument("--tx-power", type=int, default=None, help="TX power in dBm (2..20)")
    p_wset.add_argument("--autoconnect", action=argparse.BooleanOptionalAction, default=True, help="Auto-connect on boot (default: true)")
    p_wset.add_argument("--no-connect", action="store_true", help="Save to NVS without reconnecting immediately")
    wsub.add_parser("clear", parents=[common], help="Erase saved Wi-Fi credentials from NVS")
    p_wifi.set_defaults(func=_cmd_wifi)

    # adc
    p_adc = sub.add_parser("adc", parents=[common], help="Inspect ADC registers, ranges, and alarms")
    asub = p_adc.add_subparsers(dest="adc_action", required=True)
    asub.add_parser("regs", parents=[common], help="Dump ADS8681W registers and AVDD alarm flags")
    p_aread = asub.add_parser("read", parents=[common], help="Take N immediate spot ADC readings")
    p_aread.add_argument("-n", "--samples", type=int, default=5, help="Number of spot readings (1..64)")
    p_acfg = asub.add_parser("config", parents=[common], help="Configure ADC input ranges or reset defaults")
    p_acfg.add_argument("--i-range", type=int, default=None, help="Current ADC RANGE_SEL register (0..4, 8..11)")
    p_acfg.add_argument("--v-range", type=int, default=None, help="Voltage ADC RANGE_SEL register (0..4, 8..11)")
    p_acfg.add_argument("--clear-alarms", action="store_true", help="Clear latched AVDD alarms")
    p_acfg.add_argument("--reset-defaults", action="store_true", help="Reset both ADCs to default +/-2.56V range")
    asub.add_parser("clear-alarms", parents=[common], help="Clear latched AVDD droop alarms on both ADCs")
    p_adc.set_defaults(func=_cmd_adc)

    # cal
    p_cal = sub.add_parser("cal", parents=[common], help="Read, zero-calibrate, set, or reset NVS calibration")
    csub = p_cal.add_subparsers(dest="cal_action", required=True)
    csub.add_parser("get", parents=[common], help="Read active calibration constants")
    p_cz = csub.add_parser("zero", parents=[common], help="Zero-offset calibrate unloaded channel(s) and save to NVS")
    p_cz.add_argument("--channel", choices=["i", "v", "both"], default="both", help="Channel to zero (default: both)")
    p_cs = csub.add_parser("set", parents=[common], help="Write manual calibration constants (HTTP)")
    p_cs.add_argument("--i-zero", type=float, default=None)
    p_cs.add_argument("--i-v-per-a", type=float, default=None)
    p_cs.add_argument("--i-polarity", type=float, default=None)
    p_cs.add_argument("--v-zero", type=float, default=None)
    p_cs.add_argument("--v-v-per-v", type=float, default=None)
    p_cs.add_argument("--v-polarity", type=float, default=None)
    csub.add_parser("reset", parents=[common], help="Reset calibration to nominal hardware constants")
    p_cal.set_defaults(func=_cmd_cal)

    # selftest & reboot
    p_st = sub.add_parser("selftest", parents=[common], help="Run full hardware self-test suite (T1-T11)")
    p_st.set_defaults(func=_cmd_selftest)

    p_rb = sub.add_parser("reboot", parents=[common], help="Reboot the SigCap board")
    p_rb.set_defaults(func=_cmd_reboot)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (SigCapError, ProtocolError, ValueError, OSError) as exc:
        if getattr(args, "json", False):
            _emit_json({"ok": False, "error": type(exc).__name__, "message": str(exc)})
        else:
            sys.stderr.write(f"Error: {exc}\n")
        return 2 if isinstance(exc, ProtocolError) else 1


if __name__ == "__main__":
    raise SystemExit(main())
