# SigCapCLI — AI Agent & Automation Guide

This document defines the recommended workflow, conventions, JSON schemas, and safety rules for AI agents and automated pipelines operating SigCap hardware via `sigcap` (`sigcap-cli`).

## 1. Core Conventions for Agents

1. **Always pass `--json`** on every subcommand.
   - `stdout` contains **only** valid JSON (or newline-delimited JSON in `sigcap monitor --json`).
   - Progress output goes strictly to `stderr` (and is automatically suppressed when `stderr` is not a TTY or when `-q` / `--quiet` is passed).
2. **Target selection**:
   - Prefer setting `SIGCAP_HOST=<ip-or-mdns>` (e.g. `10.0.3.187` or `sigcap-8c08.local`) or passing `--host <ip|mdns>` for full gapless streaming (`record`, `monitor`).
   - Use `--usb` (or `--port /dev/ttyACM0` / `SIGCAP_PORT`) for initial Wi-Fi provisioning or when no network is available. Note that USB supports single-block captures up to `262,144` pairs (PSRAM limit), while Wi-Fi HTTP supports unbounded gapless streaming.
3. **Check exit codes**:
   - `0`: Success (`"ok": true` in JSON).
   - `1`: Transport, connection, CLI argument, or device error (`"ok": false`, `"error"`, `"message"`).
   - `2`: Data integrity failure — CRC-32 mismatch, dropped samples when `--fail-on-drop` is set, or hardware self-test failure.
4. **Never leak secrets**: Never log, commit, or echo Wi-Fi passwords passed to `sigcap wifi set`.

---

## 2. Standard Agent Workflow

### Step 1 — Discover & Check Hardware Health
```bash
sigcap discover --json
sigcap status --host <host> --json
```
Verify before capturing:
- `ok == true`
- `wifi.connected == true` (when using network)
- `calibration.valid`: if `false`, the board is using nominal constants and current may have a ~10–20 mA DC offset (safe to measure AC RMS / harmonics; note it in reports).
- Optionally check ADC alarms: `sigcap adc regs --host <host> --json` (check `current.active_vdd_low`, `voltage.active_vdd_low`).

### Step 2 — Choose Sample Rate & Hardware OSR
SigCapFW automatically selects the maximum 0-drop Core-1 boxcar oversampling ratio (`--osr 0`, default) for the chosen output rate:

| Rate (`-r`) | Auto OSR | Unloaded `I_ac` (Raw / Flt) | Bandwidth (Nyquist) | Data Rate (raw u16) | Best Use Case |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `5000` | `64×` | `6.7 / 6.7 mA` | 2.5 kHz | 20 KB/s | Ultra-low-noise power/harmonics (up to H50) |
| `10000` | `36×` | `8.6 / 8.6 mA` | 5.0 kHz | 40 KB/s | Default sweet spot for appliances & NILM trends |
| `20000` | `18×` | `12.9 / 12.9 mA` | 10 kHz | 80 KB/s | Balanced waveform + mid-band switching harmonics |
| `40000` | `9×` | `18.2 / 11.2 mA` | 20 kHz | 160 KB/s | Fast transients / inrush / SMPS harmonics |
| `80000` | `4×` | `30.3 / 13.8 mA` | 40 kHz | 320 KB/s | Balanced NILM signature capture (low storage) |
| `100000` | `3×` | `29.6 / 11.0 mA` | 50 kHz | 400 KB/s | Low filtered noise up to 50 kHz Nyquist |
| `250000` | `1×` | `68.0 / 12.2 mA` | 125 kHz | 1.0 MB/s | **Cleanest wideband** (`0–120 kHz` spur-free; REV A `629.3 kHz` carrier folds to `120.7 kHz`) |
| `300000` | `1×` | `68.0 / ~13 mA` | 150 kHz | 1.2 MB/s | Wideband SMPS/ballast harmonics (`629.3 kHz` folds to `29.3 kHz`) |
| `320000` | `1×` | `68.0 / 24.6 mA` | 160 kHz | 1.28 MB/s | Max 0-drop gapless streaming (10.24 Mbps sustained) |

### Step 3 — Record Raw Data (Always Save `.npz` When Iterating)
Prefer saving lossless `.npz` (`4 bytes/sample pair`) so you can run multiple analyses or custom Python scripts without re-capturing:
```bash
sigcap record --host <host> -d 5 -r 10000 --harmonics --fail-on-drop -o capture.npz --json
```
- Pass `--fail-on-drop` whenever gapless continuity matters (exit code `2` if `dropped_samples > 0`).
- Pass `--filter` only if you want the zero-phase chopper notch + 10 kHz Butterworth LPF applied during stats/CSV export (`.npz` **always** stores untouched raw `uint16` ADC codes so filtering stays non-destructive).

### Step 4 — Offline Analysis & Custom Python Post-Processing
Re-analyze saved `.npz` or `.csv` files without touching the hardware:
```bash
sigcap analyze capture.npz --max-harmonic 25 --top-peaks 15 --json
sigcap analyze capture.npz --filter --lpf-hz 5000 --json
```
Or inspect samples directly in Python:
```python
from sigcap import load_npz, compute_stats, analyze_harmonics

cap = load_npz("capture.npz")
v, i, fs = cap.v_volts(), cap.i_amps(), cap.sample_rate_hz
# Slice any sub-window (e.g. an inrush transient from t=1.0s to t=1.2s)
a, b = int(1.0 * fs), int(1.2 * fs)
stats = compute_stats(v[a:b], i[a:b], fs)
harm = analyze_harmonics(v[a:b], i[a:b], fs, max_harmonic=25)
```

### Step 5 — Continuous Monitoring (Long-Running Loops)
Use `sigcap monitor --json` for streaming NDJSON telemetry (1 JSON object per line, flushed immediately):
```bash
sigcap monitor --host <host> -i 1.0 -r 10000 -c 60 --json
```

---

## 3. JSON Output Schemas

### `sigcap record --harmonics --json` / `sigcap analyze --json`
```json
{
  "ok": true,
  "target": "http://10.0.3.187",
  "transport": "network",
  "eff_osr": 34,
  "dropped_samples": 0,
  "gap_events": 0,
  "crc_verified": true,
  "filtered": false,
  "files": { "waveform": "/abs/path/capture.npz" },
  "stats": {
    "sample_count": 50000,
    "sample_rate_hz": 10000.0,
    "duration_s": 5.0,
    "voltage": { "rms": 241.5, "ac_rms": 241.5, "mean": 0.3, "min": -330.1, "max": 330.4, "pk_pk": 660.5, "crest_factor": 1.37 },
    "current": { "rms": 0.048, "ac_rms": 0.046, "mean": -0.014, "min": -0.201, "max": 0.174, "pk_pk": 0.375, "crest_factor": 4.19 },
    "real_power_w": 6.02,
    "apparent_power_va": 11.47,
    "reactive_power_var": 9.76,
    "power_factor": 0.525,
    "peak_pos_power_w": 59.1,
    "peak_neg_power_w": -13.7,
    "energy_j": 30.1,
    "i2t_a2s": 0.0115,
    "mains_freq_hz": 50.05,
    "freq_cycles": 249
  },
  "harmonics": {
    "fundamental_hz": 50.05,
    "fundamental_source": "auto-v",
    "cycles": 250,
    "n_fft": 32768,
    "bin_hz": 0.305,
    "thd_v_pct": 2.96,
    "thd_i_pct": 113.5,
    "thd_i_odd_pct": 113.4,
    "thd_i_even_pct": 1.1,
    "displacement_pf": 0.931,
    "distortion_factor": 0.591,
    "harmonics": [
      { "order": 1, "freq_hz": 50.05, "v_rms": 241.97, "v_pct_h1": 100.0, "i_rms": 0.0267, "i_pct_h1": 100.0, "phase_deg": 21.4, "power_w": 6.01 }
    ],
    "peaks_i": [
      { "rank": 1, "freq_hz": 50.05, "mag_rms": 0.0267, "mag_db": -31.5, "dbc": 0.0, "tag": "H1", "tag_kind": "fund" }
    ],
    "peaks_v": []
  }
}
```

### `sigcap monitor --json` (one line per interval)
```json
{"epoch_s": 1700000000.5, "samples": 5000, "rate_hz": 10000.0, "eff_osr": 34, "dropped": 0, "v_rms": 241.5, "i_rms": 0.048, "real_power_w": 6.02, "apparent_va": 11.47, "power_factor": 0.525, "mains_freq_hz": 50.05}
```

---

## 4. Safety & Troubleshooting Rules

- **HTTP `409 Conflict` (`ADC busy`)**: Another client (such as the SigCapSW web app or another `sigcap record` process) is actively holding the Core-1 ADC lock. Stop the other stream before retrying; do not spin-retry rapidly.
- **Calibration safety**: Never run `sigcap cal zero --channel i` while a load is drawing current, or `--channel v` while mains voltage is applied — zero-offset calibration assumes zero input on the selected channel(s).
- **Wi-Fi provisioning**: `sigcap wifi set` defaults `--autoconnect` to `true` so credentials survive reboots. Only pass `--no-autoconnect` if explicitly requested.
- **Electrical interpretation tips**:
  - Electronic CFL/LED/SMPS loads without active PFC naturally show high `crest_factor` (3–5×), low `power_factor` (0.45–0.65), high odd-harmonic `thd_i_pct` (>80%), and high `displacement_pf` (>0.9). This is normal load physics, not a sensor defect.
  - `tag: "CHOP"` in `peaks_i`/`peaks_v` identifies the AMC3302/AMC3330 isolated amplifier chopper tone (~30.6 kHz or its Nyquist alias at lower sample rates).
  - On REV A hardware, a narrowband `~629.3 kHz` carrier from the isolated front-end aliases to `10.7 kHz` at `160/320 kSPS`, `29.3 kHz` at `200/300 kSPS`, and `120.7 kHz` at `250 kSPS` — prefer `250 kSPS` for the cleanest wideband spectrum (`0–120 kHz` spur-free) or `80/100 kSPS` with Auto OSR for low-noise NILM.
