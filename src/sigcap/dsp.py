"""Headless NumPy DSP: statistics, soft filtering, harmonic analyzer, and spectral peak table."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

AMC3330_CHOPPER_HZ = 630_600.0
AMC3302_CHOPPER_HZ = 618_800.0


def fold_alias_freq(tone_hz: float, fs_hz: float) -> float:
    """Fold a tone frequency into [0 .. fs_hz / 2] (Nyquist alias)."""
    if fs_hz <= 0:
        return 0.0
    rem = abs(tone_hz) % fs_hz
    return fs_hz - rem if rem > fs_hz * 0.5 else rem


def _design_notch_biquad(f0_hz: float, fs_hz: float, q: float = 10.0) -> tuple[float, float, float, float, float] | None:
    if not (0.0 < f0_hz < fs_hz * 0.49) or q <= 0:
        return None
    w0 = 2.0 * math.pi * f0_hz / fs_hz
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)
    a0 = 1.0 + alpha
    return (1.0 / a0, -2.0 * cos_w0 / a0, 1.0 / a0, -2.0 * cos_w0 / a0, (1.0 - alpha) / a0)


def _design_butterworth_lpf(fc_hz: float, fs_hz: float) -> tuple[float, float, float, float, float] | None:
    if not (0.0 < fc_hz < fs_hz * 0.49):
        return None
    w0 = 2.0 * math.pi * fc_hz / fs_hz
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / math.sqrt(2.0)
    a0 = 1.0 + alpha
    b0 = (1.0 - cos_w0) * 0.5 / a0
    b1 = (1.0 - cos_w0) / a0
    b2 = b0
    a1 = -2.0 * cos_w0 / a0
    a2 = (1.0 - alpha) / a0
    return (b0, b1, b2, a1, a2)


def _apply_biquad_1d(x: np.ndarray, coeffs: tuple[float, float, float, float, float]) -> np.ndarray:
    """Apply Direct Form II Transposed biquad IIR filter to 1D float64 array."""
    b0, b1, b2, a1, a2 = coeffs
    n = x.size
    y = np.empty(n, dtype=np.float64)
    if n == 0:
        return y
    # Steady-state DC initialization avoids startup step transients
    x0 = float(x[0])
    z1 = x0 * (b1 - a1 * b0 + b2 - a2 * b0)
    z2 = x0 * (b2 - a2 * b0)
    for k in range(n):
        xk = float(x[k])
        yk = b0 * xk + z1
        z1 = b1 * xk - a1 * yk + z2
        z2 = b2 * xk - a2 * yk
        y[k] = yk
    return y


def filtfilt_biquad(x: np.ndarray, coeffs: tuple[float, float, float, float, float]) -> np.ndarray:
    """Zero-phase forward-backward biquad filter (matches SigCapSW WebApp filtfilt)."""
    if x.size < 4:
        return x.astype(np.float64, copy=True)
    fwd = _apply_biquad_1d(x, coeffs)
    rev = _apply_biquad_1d(fwd[::-1], coeffs)
    return rev[::-1].copy()


def apply_soft_filter(
    v: np.ndarray,
    i: np.ndarray,
    fs_hz: float,
    *,
    lpf_hz: float | None = 10_000.0,
    notch_hz: float | None = 30_600.0,
    notch2_hz: float | None = 18_800.0,
    notch_q: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply zero-phase chopper notch(es) and 4th-order Butterworth LPF to V and I."""
    vf = v.astype(np.float64, copy=True)
    if_ = i.astype(np.float64, copy=True)
    for nf in (notch_hz, notch2_hz):
        if nf is not None and 0 < nf < fs_hz * 0.49:
            c = _design_notch_biquad(nf, fs_hz, notch_q)
            if c is not None:
                vf = filtfilt_biquad(vf, c)
                if_ = filtfilt_biquad(if_, c)
    if lpf_hz is not None and 0 < lpf_hz < fs_hz * 0.49:
        c = _design_butterworth_lpf(lpf_hz, fs_hz)
        if c is not None:
            vf = filtfilt_biquad(vf, c)
            if_ = filtfilt_biquad(if_, c)
    return vf, if_


def _ols_period(crossings: np.ndarray) -> float | None:
    m = crossings.size
    if m < 2:
        return None
    if m == 2:
        dt = float(crossings[1] - crossings[0])
        return dt if dt > 0 else None
    idx = np.arange(m, dtype=np.float64) - (m - 1) * 0.5
    mean_t = float(np.mean(crossings))
    den = float(np.dot(idx, idx))
    num = float(np.dot(idx, crossings - mean_t))
    if den <= 0 or num <= 0:
        return None
    return num / den


def _find_crossings(sig: np.ndarray, hyst: float, rising: bool) -> np.ndarray:
    crossings: list[float] = []
    armed = False
    n = sig.size
    if rising:
        for k in range(1, n):
            prev = float(sig[k - 1])
            cur = float(sig[k])
            if prev < -hyst:
                armed = True
            if armed and prev <= 0.0 < cur:
                crossings.append((k - 1) + (-prev) / (cur - prev))
                armed = False
    else:
        for k in range(1, n):
            prev = float(sig[k - 1])
            cur = float(sig[k])
            if prev > hyst:
                armed = True
            if armed and prev >= 0.0 > cur:
                crossings.append((k - 1) + prev / (prev - cur))
                armed = False
    return np.array(crossings, dtype=np.float64)


def estimate_mains_frequency(v_volts: np.ndarray, fs_hz: float) -> tuple[float | None, int]:
    """Estimate AC fundamental frequency via FFT-lowpassed zero-crossing OLS regression."""
    n = v_volts.size
    if n < 16 or fs_hz <= 0:
        return None, 0
    centered = v_volts.astype(np.float64) - float(np.mean(v_volts))
    ac_rms = float(np.sqrt(np.mean(centered * centered)))
    if ac_rms <= 5.0:
        return None, 0

    # Fast FFT brick-wall LPF at 500 Hz to suppress chopper & high-frequency switching noise
    if fs_hz >= 1500 and n >= 64:
        spec = np.fft.rfft(centered)
        freqs = np.fft.rfftfreq(n, d=1.0 / fs_hz)
        spec[freqs > 500.0] = 0.0
        sig = np.fft.irfft(spec, n=n)
    else:
        sig = centered

    hyst = ac_rms * 0.2
    rise = _find_crossings(sig, hyst, True)
    fall = _find_crossings(sig, hyst, False)
    t_rise = _ols_period(rise)
    t_fall = _ols_period(fall)

    if t_rise is not None and t_fall is not None:
        period = 0.5 * (t_rise + t_fall)
        cycles = max(rise.size - 1, fall.size - 1)
    elif t_rise is not None:
        period = t_rise
        cycles = rise.size - 1
    elif t_fall is not None:
        period = t_fall
        cycles = fall.size - 1
    else:
        return None, 0

    if period <= 0:
        return None, 0
    freq_hz = fs_hz / period
    if not math.isfinite(freq_hz) or freq_hz < 5.0 or freq_hz > fs_hz * 0.45:
        return None, 0
    return freq_hz, int(cycles)


def _channel_stats(x: np.ndarray) -> dict[str, float]:
    if x.size == 0:
        return {
            "rms": 0.0,
            "ac_rms": 0.0,
            "mean": 0.0,
            "min": 0.0,
            "max": 0.0,
            "pk_pk": 0.0,
            "crest_factor": 0.0,
        }
    mean = float(np.mean(x))
    rms = float(np.sqrt(np.mean(x * x)))
    ac = x - mean
    ac_rms = float(np.sqrt(np.mean(ac * ac)))
    xmin = float(np.min(x))
    xmax = float(np.max(x))
    pk = max(abs(xmin), abs(xmax))
    cf = pk / rms if rms > 1e-12 else 0.0
    return {
        "rms": rms,
        "ac_rms": ac_rms,
        "mean": mean,
        "min": xmin,
        "max": xmax,
        "pk_pk": xmax - xmin,
        "crest_factor": cf,
    }


def compute_stats(v_volts: np.ndarray, i_amps: np.ndarray, fs_hz: float) -> dict[str, Any]:
    """Compute comprehensive electrical waveform & power statistics."""
    n = min(v_volts.size, i_amps.size)
    v = v_volts[:n].astype(np.float64, copy=False)
    i = i_amps[:n].astype(np.float64, copy=False)
    dur = n / fs_hz if fs_hz > 0 else 0.0
    v_st = _channel_stats(v)
    i_st = _channel_stats(i)

    inst_p = v * i if n > 0 else np.zeros(1, dtype=np.float64)
    p_real = float(np.mean(inst_p)) if n > 0 else 0.0
    s_app = v_st["rms"] * i_st["rms"]
    q_var = math.sqrt(max(0.0, s_app * s_app - p_real * p_real))
    pf = max(-1.0, min(1.0, p_real / s_app)) if s_app > 1e-9 else 0.0
    energy_j = p_real * dur
    i2t = float(np.sum(i * i) / fs_hz) if (n > 0 and fs_hz > 0) else 0.0
    freq_hz, cycles = estimate_mains_frequency(v, fs_hz)

    return {
        "sample_count": int(n),
        "sample_rate_hz": float(fs_hz),
        "duration_s": float(dur),
        "voltage": v_st,
        "current": i_st,
        "real_power_w": p_real,
        "apparent_power_va": s_app,
        "reactive_power_var": q_var,
        "power_factor": pf,
        "peak_pos_power_w": float(np.max(inst_p)) if n > 0 else 0.0,
        "peak_neg_power_w": float(np.min(inst_p)) if n > 0 else 0.0,
        "energy_j": energy_j,
        "i2t_a2s": i2t,
        "mains_freq_hz": freq_hz,
        "freq_cycles": cycles,
    }


def _classify_peak(freq_hz: float, f1: float | None, fs_hz: float, bin_hz: float) -> tuple[str, str]:
    if f1 is not None and f1 > 1.0:
        if freq_hz < f1 * 0.85:
            return "SUB", "sub"
        nearest_h = round(freq_hz / f1)
        if 1 <= nearest_h <= 40:
            target = nearest_h * f1
            tol = min(f1 * 0.22, max(bin_hz * 1.6, target * 0.005))
            if abs(freq_hz - target) <= tol:
                return f"H{nearest_h}", ("fund" if nearest_h == 1 else "harm")

    chop1 = fold_alias_freq(AMC3302_CHOPPER_HZ, fs_hz)
    chop2 = fold_alias_freq(AMC3330_CHOPPER_HZ, fs_hz)
    chop_tol = max(bin_hz * 3.0, 600.0)
    if (
        (chop1 > 200.0 and abs(freq_hz - chop1) <= chop_tol)
        or (chop2 > 200.0 and abs(freq_hz - chop2) <= chop_tol)
        or (fs_hz > 62_000.0 and abs(freq_hz - 30_600.0) <= chop_tol)
    ):
        return "CHOP", "chop"
    return "INTER", "inter"


def find_spectral_peaks(
    x: np.ndarray,
    fs_hz: float,
    *,
    fundamental_hz: float | None = None,
    top_n: int = 15,
    max_fft_n: int = 65_536,
) -> tuple[list[dict[str, Any]], int, float]:
    """Find top-N Hann-windowed FFT peaks with parabolic sub-bin interpolation."""
    n_avail = x.size
    n_fft = 1
    cap = min(n_avail, max_fft_n)
    while n_fft * 2 <= cap:
        n_fft *= 2
    if n_fft < 16 or fs_hz <= 0:
        return [], 0, 0.0

    off = (n_avail - n_fft) // 2
    seg = x[off : off + n_fft].astype(np.float64, copy=False)
    seg = seg - float(np.mean(seg))
    win = np.hanning(n_fft)
    w_sum = float(np.sum(win))
    spec = np.fft.rfft(seg * win)
    mag = (np.abs(spec) * (2.0 / w_sum)) / math.sqrt(2.0)
    mag[0] = 0.0
    mag_db = 20.0 * np.log10(np.maximum(mag, 1e-9))
    bin_hz = fs_hz / n_fft

    bins = mag.size
    if bins < 4:
        return [], n_fft, bin_hz

    mid = mag[1:-1]
    left = mag[:-2]
    right = mag[2:]
    is_peak = (mid > 0.0) & (mid >= left) & (mid >= right) & ((mid > left) | (mid > right))
    peak_bins = np.nonzero(is_peak)[0] + 1

    cands: list[tuple[float, int, float, float]] = []
    for k_np in peak_bins:
        k = int(k_np)
        delta = 0.0
        interp_db = float(mag_db[k])
        if k >= 2 and mag[k - 1] > 0.0 and mag[k + 1] > 0.0:
            y_l = float(mag_db[k - 1])
            y_c = float(mag_db[k])
            y_r = float(mag_db[k + 1])
            denom = y_l - 2.0 * y_c + y_r
            if math.isfinite(denom) and denom < -1e-9:
                delta = max(-0.5, min(0.5, 0.5 * (y_l - y_r) / denom))
                boost = max(0.0, min(1.6, -0.25 * (y_l - y_r) * delta))
                interp_db = y_c + boost
        freq_hz = max(0.0, (k + delta) * bin_hz)
        mag_rms = 10.0 ** (interp_db / 20.0)
        cands.append((mag_rms, k, freq_hz, interp_db))

    cands.sort(key=lambda t: t[0], reverse=True)

    picked: list[dict[str, Any]] = []
    picked_bins: list[int] = []
    ref_db = cands[0][3] if cands else 0.0
    for mag_rms, k, freq_hz, interp_db in cands:
        if len(picked) >= top_n:
            break
        dbc = 0.0 if not picked else (interp_db - ref_db)
        if picked and dbc < -85.0:
            break
        if any(abs(k - pb) < 3 for pb in picked_bins):
            continue
        tag, tag_kind = _classify_peak(freq_hz, fundamental_hz, fs_hz, bin_hz)
        picked_bins.append(k)
        picked.append(
            {
                "rank": len(picked) + 1,
                "freq_hz": freq_hz,
                "mag_rms": mag_rms,
                "mag_db": interp_db,
                "dbc": dbc,
                "tag": tag,
                "tag_kind": tag_kind,
            }
        )

    return picked, n_fft, bin_hz


def _wrap_deg_180(deg: float) -> float:
    d = ((deg + 180.0) % 360.0 + 360.0) % 360.0 - 180.0
    return 180.0 if d <= -180.0 else d


def analyze_harmonics(
    v_volts: np.ndarray,
    i_amps: np.ndarray,
    fs_hz: float,
    *,
    fundamental_hz: float | None = None,
    max_harmonic: int = 25,
    top_peaks: int = 15,
    max_samples: int = 65_536,
) -> dict[str, Any]:
    """Compute exact integer-cycle harmonic table (THD, phase, DPF, DF) + Top-N spectral peaks."""
    n = min(v_volts.size, i_amps.size)
    v = v_volts[:n].astype(np.float64, copy=False)
    i = i_amps[:n].astype(np.float64, copy=False)

    f1 = fundamental_hz
    f1_source = "manual" if f1 is not None else "none"
    if f1 is None:
        est_f, _ = estimate_mains_frequency(v, fs_hz)
        if est_f is not None and est_f >= 10.0:
            f1 = est_f
            f1_source = "auto-v"
        else:
            pks_i, _, _ = find_spectral_peaks(i, fs_hz, top_n=1, max_fft_n=max_samples)
            if pks_i and pks_i[0]["freq_hz"] >= 10.0:
                f1 = float(pks_i[0]["freq_hz"])
                f1_source = "auto-i"

    peaks_i, n_fft, bin_hz = find_spectral_peaks(i, fs_hz, fundamental_hz=f1, top_n=top_peaks, max_fft_n=max_samples)
    peaks_v, _, _ = find_spectral_peaks(v, fs_hz, fundamental_hz=f1, top_n=top_peaks, max_fft_n=max_samples)

    harmonics: list[dict[str, Any]] = []
    cycles_used = 0
    thd_v_pct: float | None = None
    thd_i_pct: float | None = None
    thd_i_odd_pct: float | None = None
    thd_i_even_pct: float | None = None
    dpf: float | None = None
    df: float | None = None

    if f1 is not None and 1.0 < f1 < fs_hz * 0.45 and n >= 16:
        use_n = min(n, max_samples)
        cycles_avail = int(math.floor((use_n * f1) / fs_hz))
        if cycles_avail >= 1:
            cycles_used = cycles_avail
            m_exact = min(use_n, max(8, round((cycles_avail * fs_hz) / f1)))
            off = (n - m_exact) // 2
            vc = v[off : off + m_exact] - float(np.mean(v[off : off + m_exact]))
            ic = i[off : off + m_exact] - float(np.mean(i[off : off + m_exact]))
            i_ac_rms = float(np.sqrt(np.mean(ic * ic)))

            k_idx = np.arange(m_exact, dtype=np.float64)
            max_h = min(max_harmonic, int(math.floor((fs_hz * 0.48) / f1)))
            scale = (2.0 / m_exact) / math.sqrt(2.0)

            v1 = 0.0
            i1 = 0.0
            v_harm_sq = 0.0
            i_harm_sq = 0.0
            i_odd_sq = 0.0
            i_even_sq = 0.0

            for h in range(1, max_h + 1):
                fh = h * f1
                basis = np.exp(-2j * math.pi * (fh / fs_hz) * k_idx)
                cv = complex(np.dot(vc, basis)) * scale
                ci = complex(np.dot(ic, basis)) * scale
                v_rms = abs(cv)
                i_rms = abs(ci)

                phase_deg: float | None = None
                if v_rms > 1e-9 and i_rms > 1e-9:
                    phase_rad = math.atan2(ci.imag, ci.real) - math.atan2(cv.imag, cv.real)
                    phase_deg = _wrap_deg_180(math.degrees(phase_rad))
                    power_w = v_rms * i_rms * math.cos(phase_rad)
                else:
                    power_w = 0.0

                if h == 1:
                    v1 = v_rms
                    i1 = i_rms
                    if phase_deg is not None:
                        dpf = math.cos(math.radians(phase_deg))
                    if i_ac_rms > 1e-9 and i1 > 0.0:
                        df = min(1.0, i1 / i_ac_rms)
                else:
                    v_harm_sq += v_rms * v_rms
                    i_harm_sq += i_rms * i_rms
                    if h % 2 == 1:
                        i_odd_sq += i_rms * i_rms
                    else:
                        i_even_sq += i_rms * i_rms

                harmonics.append(
                    {
                        "order": h,
                        "freq_hz": fh,
                        "v_rms": v_rms,
                        "v_pct_h1": (v_rms / v1 * 100.0) if v1 > 1e-12 else 0.0,
                        "i_rms": i_rms,
                        "i_pct_h1": (i_rms / i1 * 100.0) if i1 > 1e-12 else 0.0,
                        "phase_deg": phase_deg,
                        "power_w": power_w,
                    }
                )

            if v1 > 1.0:
                thd_v_pct = math.sqrt(v_harm_sq) / v1 * 100.0
            if i1 > 0.002:
                thd_i_pct = math.sqrt(i_harm_sq) / i1 * 100.0
                thd_i_odd_pct = math.sqrt(i_odd_sq) / i1 * 100.0
                thd_i_even_pct = math.sqrt(i_even_sq) / i1 * 100.0

    return {
        "fundamental_hz": f1,
        "fundamental_source": f1_source,
        "cycles": cycles_used,
        "n_fft": n_fft,
        "bin_hz": bin_hz,
        "thd_v_pct": thd_v_pct,
        "thd_i_pct": thd_i_pct,
        "thd_i_odd_pct": thd_i_odd_pct,
        "thd_i_even_pct": thd_i_even_pct,
        "displacement_pf": dpf,
        "distortion_factor": df,
        "harmonics": harmonics,
        "peaks_i": peaks_i,
        "peaks_v": peaks_v,
    }


def compute_trend(
    v_volts: np.ndarray,
    i_amps: np.ndarray,
    fs_hz: float,
    start_time_s: float,
    *,
    interval_ms: float = 100.0,
    cycle_lock: bool = True,
) -> list[dict[str, Any]]:
    """Aggregate Vrms, Irms, Power, PF into fixed-time or cycle-locked trend points."""
    n = min(v_volts.size, i_amps.size)
    if n < 2 or fs_hz <= 0:
        return []

    v = v_volts[:n].astype(np.float64, copy=False)
    i = i_amps[:n].astype(np.float64, copy=False)
    target_n = max(2, int(round(fs_hz * interval_ms / 1000.0)))

    boundaries: list[int] = [0]
    if cycle_lock:
        vc = v - float(np.mean(v))
        ac_rms = float(np.sqrt(np.mean(vc * vc)))
        if ac_rms > 5.0:
            crossings = _find_crossings(vc, ac_rms * 0.25, rising=True)
            if crossings.size >= 2:
                boundaries = [int(round(crossings[0]))]
                for c in crossings[1:]:
                    idx = int(round(c))
                    if idx - boundaries[-1] >= target_n:
                        boundaries.append(idx)

    if len(boundaries) < 2:
        boundaries = list(range(0, n, target_n))
        if boundaries[-1] < n:
            boundaries.append(n)

    points: list[dict[str, Any]] = []
    for k in range(len(boundaries) - 1):
        a, b = boundaries[k], boundaries[k + 1]
        if b - a < 2:
            continue
        vs = v[a:b]
        is_ = i[a:b]
        v_rms = float(np.sqrt(np.mean(vs * vs)))
        i_rms = float(np.sqrt(np.mean(is_ * is_)))
        p_w = float(np.mean(vs * is_))
        s_va = v_rms * i_rms
        pf = max(-1.0, min(1.0, p_w / s_va)) if s_va > 1e-9 else 0.0
        t_rel_s = b / fs_hz
        points.append(
            {
                "rel_time_s": t_rel_s,
                "epoch_s": start_time_s + t_rel_s,
                "samples": b - a,
                "v_rms": v_rms,
                "i_rms": i_rms,
                "real_power_w": p_w,
                "apparent_va": s_va,
                "power_factor": pf,
            }
        )
    return points
