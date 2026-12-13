# SigCapCLI (`sigcap-cli`)

Headless command-line tool and Python SDK for **SigCap** isolated dual-channel AC waveform & power capture hardware.

- **Hardware:** [MAWoodMain/SigCapHW](https://github.com/MAWoodMain/SigCapHW) (REV A — ESP32-S3 + dual ADS8681W + AMC3330/AMC3302)
- **Firmware:** [MAWoodMain/SigCapFW](https://github.com/MAWoodMain/SigCapFW) (v0.6.0+ gapless Core-1 IRAM-polled streaming up to 320 kSPS + OSR)
- **Web App:** [MAWoodMain/SigCapSW](https://github.com/MAWoodMain/SigCapSW) (interactive browser recorder)
- **AI Agent & Automation Guide:** [AGENTS.md](AGENTS.md)

Designed for headless bench testing, automated NILM data collection, CI verification, and AI agent integration (`--json` everywhere, strict exit codes, compact lossless `.npz` archives, microsecond-timestamped CSV/TSV export, and offline harmonic/peak analysis).

---

## Installation

Requires Python 3.10+ (`numpy` and `pyserial` are the only runtime dependencies).

```bash
# Install directly from GitHub
pip install git+https://github.com/MAWoodMain/SigCapCLI.git

# Or install editable from a local clone
git clone https://github.com/MAWoodMain/SigCapCLI.git
cd SigCapCLI
pip install -e .
```

Verify installation:

```bash
sigcap --version
```

---

## Target Selection

Every hardware command accepts target flags (before or after the subcommand) or environment variables:

| Method | Example | Notes |
| :--- | :--- | :--- |
| Flag (Wi-Fi/LAN) | `sigcap status --host 10.0.3.187` | Supports IP or mDNS (`sigcap-8c08.local`). Required for long gapless streaming. |
| Flag (USB-C) | `sigcap status --usb` or `--port /dev/ttyACM0` | Auto-picks Espressif USB Serial/JTAG (`VID 0x303A`). |
| Environment | `export SIGCAP_HOST=10.0.3.187` or `SIGCAP_PORT=/dev/ttyACM0` | Ideal for shell sessions, CI, and agents. |
| Auto-discovery | `sigcap status` (no flags) | Falls back to first attached USB device, then mDNS (`avahi-browse`). |

Global flags available on all commands:
- `--json` — Emit deterministic machine-readable JSON on `stdout` (progress goes to `stderr`).
- `-q`, `--quiet` — Suppress stderr progress bar.
- `--timeout <sec>` — Transport timeout (default `10.0`).

---

## CLI Command Reference

| Command | Purpose |
| :--- | :--- |
| `sigcap discover` | List attached USB-C SigCap ports and mDNS `_http._tcp` SigCap units. |
| `sigcap status` | Query board rev, FW version, die temp, power source, Wi-Fi, ADC ranges, and calibration. |
| `sigcap record` | **Gapless continuous raw streaming** (`/api/stream/continuous`) for `-d <sec>` or `-n <samples>`. |
| `sigcap capture` | Single synchronous block capture (64–262,144 pairs; works over both HTTP and USB). |
| `sigcap analyze <file>` | Offline stats, harmonic analyzer (`H1–H25`, THD, phase, DPF/DF), and spectral peak table on `.npz` or `.csv`. |
| `sigcap monitor` | Live streaming telemetry table or NDJSON (`--json`) at `-i <sec>` intervals. |
| `sigcap wifi <status\|scan\|set\|clear>` | Inspect, scan, provision (with `autoconnect` default ON), or clear Wi-Fi credentials in NVS. |
| `sigcap adc <regs\|read\|config\|clear-alarms>` | Dump ADS8681W registers, spot-read samples, change input ranges, or clear AVDD droop latches. |
| `sigcap cal <get\|zero\|set\|reset>` | Inspect, zero-offset calibrate (`--channel i\|v\|both`), write manual constants, or reset NVS calibration. |
| `sigcap selftest` | Run firmware self-test suite (T1–T11). |
| `sigcap reboot` | Reboot the SigCap board cleanly. |

---

## Common Usage Examples

### 1. Discover & Check Status
```bash
sigcap discover --json
export SIGCAP_HOST=10.0.3.187
sigcap status --json
```

### 2. Gapless Recording with Harmonics & Lossless Archive
```bash
# Record 5 seconds @ 10 kSPS (36x auto OSR, ~8.6 mA noise floor), fail if any sample drops
sigcap record -d 5 -r 10000 --harmonics --fail-on-drop -o lamp_5s.npz

# High-speed wideband capture @ 250 kSPS (0-120 kHz clean Nyquist) or 320 kSPS (max gapless)
sigcap record -d 5 -r 250000 --harmonics --fail-on-drop -o wideband_5s.npz --json
```

### 3. Export CSV (with Microsecond UTC Timestamps) & Cycle-Locked Trend
```bash
sigcap record -d 2 -r 80000 --filter -o wave.csv --trend-out trend.csv --trend-interval-ms 100
```
- Pass `--include-codes` to include raw `uint16` ADC codes (`v_code`, `i_code`).
- Pass `--no-abs-time` to omit `timestamp_iso`.
- Use `.tsv` extension for tab-separated output, or `.npz` + `--compress` for compressed NumPy archives.

### 4. Offline Analysis of Saved Recordings
```bash
sigcap analyze lamp_5s.npz
sigcap analyze lamp_5s.npz --filter --max-harmonic 25 --top-peaks 15 --json
sigcap analyze wave.csv --json
```

### 5. Live Telemetry Monitor (NDJSON Stream)
```bash
# Human table
sigcap monitor -i 0.5 -r 10000

# Pipe newline-delimited JSON into jq, log files, or agent loops
sigcap monitor -i 1.0 -c 30 --json | tee telemetry.jsonl
```

### 6. Headless Provisioning & Calibration
```bash
# Provision Wi-Fi over USB-C (autoconnect defaults ON)
sigcap wifi set --usb --ssid "MyNetwork" --password "secret" --hostname sigcap-lab

# Zero-offset calibrate unloaded current channel and clear latched AVDD droop flag
sigcap cal zero --channel i --json
sigcap adc clear-alarms --json
```

---

## Sample Rate & Hardware Oversampling Reference

With `--osr 0` (default), SigCapFW automatically applies the highest zero-drop Core-1 boxcar oversampling ratio:

| Sample Rate (`-r`) | Auto OSR | Unloaded `I_ac` (Raw / Soft-Flt) | Nyquist Bandwidth | Raw Storage (`.npz`) |
| :--- | :--- | :--- | :--- | :--- |
| `5000` Hz | `64×` | `6.7 mA` / `6.7 mA` | 2.5 kHz | 1.2 MB/min |
| `10000` Hz | `36×` | `8.6 mA` / `8.6 mA` | 5.0 kHz | 2.4 MB/min |
| `20000` Hz | `18×` | `12.9 mA` / `12.9 mA` | 10 kHz | 4.8 MB/min |
| `40000` Hz | `9×` | `18.2 mA` / `11.2 mA` | 20 kHz | 9.6 MB/min |
| `50000` Hz | `7×` | `21.2 mA` / `10.8 mA` | 25 kHz | 12.0 MB/min |
| `80000` Hz | `4×` | `30.3 mA` / `13.8 mA` | 40 kHz | 19.2 MB/min |
| `100000` Hz | `3×` | `29.6 mA` / `11.0 mA` | 50 kHz | 24.0 MB/min |
| `120000` Hz | `2×` | `51.5 mA` / `12.3 mA` | 60 kHz | 28.8 MB/min |
| `200000` Hz | `1×` | `68.0 mA` / `13.2 mA` | 100 kHz | 48.0 MB/min |
| `250000` Hz | `1×` | `68.0 mA` / `12.2 mA` | 125 kHz (`0–120 kHz` clean) | 60.0 MB/min |
| `300000` Hz | `1×` | `68.0 mA` / `~13 mA` | 150 kHz | 72.0 MB/min |
| `320000` Hz | `1×` | `68.0 mA` / `24.6 mA` | 160 kHz (max gapless) | 76.8 MB/min |

---

## File Formats

### Lossless `.npz` Archive (Recommended for Archiving & Python)
Stores raw `uint16` ADC codes (`4 bytes/sample pair`, identical to hardware wire format) plus full calibration and capture metadata:
- `i_codes`: `uint16` array of shape `(N,)`
- `v_codes`: `uint16` array of shape `(N,)`
- `metadata_json`: JSON string containing `sample_rate_hz`, `start_time_s`, `eff_osr`, `dropped_samples`, `gap_indices`, and full `BinaryHeader` calibration/range constants.

### CSV / TSV Waveform Export
Starts with a `# SigCap capture ...` metadata comment, followed by columns:
`index,time_s,timestamp_iso,v_volts,i_amps,power_w` (plus optional `v_code,i_code`).

---

## Exit Codes

- `0` — Command succeeded.
- `1` — Transport, connection, argument, or device error.
- `2` — Data integrity error (header/payload CRC-32 mismatch, dropped samples when `--fail-on-drop` is set, or self-test failure).

---

## Python SDK

```python
from sigcap import (
    connect,
    compute_stats,
    analyze_harmonics,
    apply_soft_filter,
    save_npz,
    load_npz,
)

# Record 3 seconds over Wi-Fi
client = connect(host="10.0.3.187")
cap = client.record(duration_s=3.0, rate_hz=10_000, osr=0)
client.close()

# Save lossless compact archive
save_npz("bench_run.npz", cap)

# Compute stats & harmonics (raw or soft-filtered)
v, i = cap.v_volts(), cap.i_amps()
vf, if_ = apply_soft_filter(v, i, cap.sample_rate_hz, lpf_hz=10_000.0)
stats = compute_stats(vf, if_, cap.sample_rate_hz)
harm = analyze_harmonics(vf, if_, cap.sample_rate_hz, max_harmonic=25)

print(f"V={stats['voltage']['rms']:.2f} V  I={stats['current']['rms']*1000:.2f} mA  P={stats['real_power_w']:.2f} W")
print(f"THD_I={harm['thd_i_pct']:.1f}%  DPF={harm['displacement_pf']:.3f}")
```

---

## Development & Testing

```bash
python3 -m unittest discover -s tests -v
```
