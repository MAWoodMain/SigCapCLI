# SigCap CLI & Python SDK (`sigcap-cli`)

Headless command-line tool and Python library for [SigCap](https://github.com/MAWoodMain/SigCapHW) isolated dual-channel AC waveform & power capture hardware ([SigCapFW](https://github.com/MAWoodMain/SigCapFW) / [SigCapSW](https://github.com/MAWoodMain/SigCapSW)).

Designed for headless bench automation, NILM data collection pipelines, CI checks, and agentic workflows (`--json` everywhere, strict exit codes, lossless `.npz` / `.csv` exports, and offline analysis).

## Install

```bash
pip install -e /home/matt/code/SigCapCLI
# or once pushed to GitHub:
# pip install git+https://github.com/MAWoodMain/SigCapCLI.git
```

## Quick Start

```bash
# Discover attached USB and mDNS SigCap units
sigcap discover --json

# Set default target via env var (or pass --host / --port / --usb on any command)
export SIGCAP_HOST=10.0.3.187

# Inspect hardware status
sigcap status --json

# Record 5 seconds of gapless 10 kSPS (34x OSR) raw waveform + harmonics + lossless NPZ
sigcap record -d 5 -r 10000 --harmonics --fail-on-drop -o lamp_5s.npz --json

# Export directly to CSV with microsecond UTC timestamps + cycle-locked trend CSV
sigcap record -d 2 -r 80000 --filter -o wave.csv --trend-out trend.csv

# Offline harmonic & spectral peak analysis on a saved recording
sigcap analyze lamp_5s.npz --json

# Live NDJSON telemetry monitor (1 JSON line every 0.5 s)
sigcap monitor -i 0.5 -c 10 --json

# Headless Wi-Fi provisioning over USB-C (autoconnect defaults ON)
sigcap wifi set --usb --ssid "MyWiFi" --password "secret"

# Zero-offset calibration (unloaded) & AVDD alarm clear
sigcap cal zero --channel both --json
sigcap adc clear-alarms --json
```

## Exit Codes

- `0` — Success
- `1` — Transport, CLI, or device error
- `2` — Data integrity error (CRC-32 mismatch, dropped samples with `--fail-on-drop`, or self-test failure)

## Python SDK Example

```python
from sigcap import connect, compute_stats, analyze_harmonics, save_npz

client = connect(host="10.0.3.187")
cap = client.record(duration_s=2.0, rate_hz=10_000, osr=0)
stats = compute_stats(cap.v_volts(), cap.i_amps(), cap.sample_rate_hz)
harm = analyze_harmonics(cap.v_volts(), cap.i_amps(), cap.sample_rate_hz)
save_npz("capture.npz", cap)
print(stats["real_power_w"], harm["thd_i_pct"])
```
