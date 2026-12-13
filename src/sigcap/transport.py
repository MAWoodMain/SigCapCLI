"""HTTP (Wi-Fi/LAN) and USB Serial/JTAG transports for SigCap hardware."""

from __future__ import annotations

import base64
import http.client
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Iterator

import numpy as np

from .protocol import (
    BinaryHeader,
    CaptureData,
    ContinuousStreamDecoder,
    ProtocolError,
    StreamChunkHeader,
    decode_usb_b64_frame,
    parse_binary_capture,
)

ESPRESSIF_VID = 0x303A


class SigCapError(RuntimeError):
    """Base error for SigCap transport or device failures."""


def normalize_host(host: str) -> str:
    cleaned = host.strip()
    if cleaned.startswith(("http://", "https://")):
        return cleaned.rstrip("/")
    return f"http://{cleaned.rstrip('/')}"


@dataclass(slots=True)
class DiscoveredDevice:
    transport: str  # "usb" or "network"
    target: str
    description: str
    extra: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "transport": self.transport,
            "target": self.target,
            "description": self.description,
            **self.extra,
        }


def discover_usb_ports() -> list[DiscoveredDevice]:
    """Find attached Espressif USB Serial/JTAG ports (VID 0x303A)."""
    try:
        from serial.tools import list_ports
    except ImportError:
        return []
    found: list[DiscoveredDevice] = []
    for p in list_ports.comports():
        if p.vid == ESPRESSIF_VID or (p.description and "jtag/serial" in p.description.lower()):
            found.append(
                DiscoveredDevice(
                    transport="usb",
                    target=p.device,
                    description=p.description or "Espressif USB Serial/JTAG",
                    extra={
                        "vid": f"0x{p.vid:04X}" if p.vid else None,
                        "pid": f"0x{p.pid:04X}" if p.pid else None,
                        "serial_number": p.serial_number,
                    },
                )
            )
    return found


def discover_mdns_hosts(timeout_s: float = 2.0) -> list[DiscoveredDevice]:
    """Discover SigCap units advertised via mDNS (_http._tcp) when avahi-browse is installed."""
    avahi = shutil.which("avahi-browse")
    if not avahi:
        return []
    try:
        proc = subprocess.run(
            [avahi, "-rtp", "_http._tcp"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except Exception:
        return []

    seen: set[str] = set()
    found: list[DiscoveredDevice] = []
    for line in proc.stdout.splitlines():
        if not line.startswith("="):
            continue
        parts = line.split(";")
        if len(parts) < 9:
            continue
        name = parts[3]
        hostname = parts[6]
        address = parts[7]
        port = parts[8]
        if "sigcap" not in name.lower() and "sigcap" not in hostname.lower():
            continue
        if ":" in address:  # skip IPv6 link-local duplicates
            continue
        key = f"{hostname}|{address}"
        if key in seen:
            continue
        seen.add(key)
        found.append(
            DiscoveredDevice(
                transport="network",
                target=address,
                description=f"{hostname} (port {port})",
                extra={"hostname": hostname, "ip": address, "port": int(port) if port.isdigit() else 80},
            )
        )
    return found


def discover_devices(probe_mdns: bool = True) -> list[DiscoveredDevice]:
    devices = discover_usb_ports()
    if probe_mdns:
        devices.extend(discover_mdns_hosts())
    return devices


class HttpClient:
    """Direct HTTP client for SigCap Wi-Fi / LAN REST & binary streaming API."""

    def __init__(self, host: str, timeout: float = 10.0) -> None:
        self.base_url = normalize_host(host)
        self.timeout = timeout
        parsed = urllib.parse.urlparse(self.base_url)
        self._netloc_host = parsed.hostname or host
        self._netloc_port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._scheme = parsed.scheme or "http"

    @property
    def kind(self) -> str:
        return "network"

    @property
    def label(self) -> str:
        return self.base_url

    def close(self) -> None:
        return None

    def _json_request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                parsed = json.loads(raw) if raw.strip() else {}
                if isinstance(parsed, dict) and parsed.get("ok") is False:
                    raise SigCapError(parsed.get("message") or parsed.get("error") or f"Device error on {path}")
                return parsed
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            try:
                err_obj = json.loads(detail)
                msg = err_obj.get("message") or err_obj.get("error") or detail
            except Exception:
                msg = detail or str(e)
            raise SigCapError(f"HTTP {e.code} on {method} {path}: {msg}") from e
        except urllib.error.URLError as e:
            raise SigCapError(f"Connection failed to {self.base_url}: {e.reason}") from e

    def status(self) -> dict[str, Any]:
        return self._json_request("GET", "/api/status")

    def wifi_status(self) -> dict[str, Any]:
        return self._json_request("GET", "/api/wifi")

    def wifi_scan(self) -> dict[str, Any]:
        return self._json_request("GET", "/api/wifi/scan", timeout=max(self.timeout, 15.0))

    def wifi_set(
        self,
        *,
        ssid: str | None = None,
        password: str | None = None,
        hostname: str | None = None,
        autoconnect: bool | None = True,
        tx_power_dbm: int | None = None,
        connect: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"connect": connect}
        if ssid is not None:
            payload["ssid"] = ssid
        if password is not None:
            payload["password"] = password
        if hostname is not None:
            payload["hostname"] = hostname
        if autoconnect is not None:
            payload["autoconnect"] = autoconnect
        if tx_power_dbm is not None:
            payload["tx_power_dbm"] = tx_power_dbm
        return self._json_request("POST", "/api/wifi", payload)

    def wifi_clear(self) -> dict[str, Any]:
        return self._json_request("DELETE", "/api/wifi")

    def adc_regs(self) -> dict[str, Any]:
        return self._json_request("GET", "/api/adc/regs")

    def adc_read(self, n: int = 5) -> dict[str, Any]:
        return self._json_request("GET", f"/api/adc/read?n={max(1, min(64, int(n)))}")

    def adc_config(
        self,
        *,
        i_range: int | None = None,
        v_range: int | None = None,
        clear_alarms: bool = False,
        reset_defaults: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if reset_defaults:
            payload["reset_defaults"] = True
        else:
            if i_range is not None:
                payload["i_range"] = int(i_range)
            if v_range is not None:
                payload["v_range"] = int(v_range)
            if clear_alarms:
                payload["clear_alarms"] = True
        return self._json_request("POST", "/api/adc/config", payload)

    def cal_get(self) -> dict[str, Any]:
        return self._json_request("GET", "/api/cal")

    def cal_zero(self, channel: str = "both") -> dict[str, Any]:
        return self._json_request("POST", "/api/cal", {"action": "zero", "channel": channel})

    def cal_reset(self) -> dict[str, Any]:
        return self._json_request("POST", "/api/cal", {"action": "reset"})

    def cal_set(self, **kwargs: Any) -> dict[str, Any]:
        payload = {"action": "set", **{k: v for k, v in kwargs.items() if v is not None}}
        return self._json_request("POST", "/api/cal", payload)

    def selftest(self) -> dict[str, Any]:
        return self._json_request("POST", "/api/selftest", {}, timeout=max(self.timeout, 30.0))

    def reboot(self) -> dict[str, Any]:
        return self._json_request("POST", "/api/reboot", {})

    def capture(
        self,
        *,
        count: int = 4096,
        rate_hz: int = 80000,
        osr: int = 0,
        sclk_hz: int = 26666667,
        mode: str = "ll",
    ) -> CaptureData:
        """Acquire a single synchronous block via /api/capture/stream."""
        q = urllib.parse.urlencode(
            {
                "count": int(count),
                "rate_hz": int(rate_hz),
                "mode": mode,
                "sclk_hz": int(sclk_hz),
                "osr": int(osr),
            }
        )
        url = f"{self.base_url}/api/capture/stream?{q}"
        req = urllib.request.Request(url, method="GET")
        est_s = (count / max(1000, rate_hz or 200000)) if rate_hz > 0 else 0.5
        t_out = max(self.timeout, est_s + 10.0)
        try:
            with urllib.request.urlopen(req, timeout=t_out) as resp:
                raw = resp.read()
                end_time_s = time.time()
                osr_hdr = resp.headers.get("X-SigCap-OSR")
                eff_osr = int(osr_hdr) if osr_hdr and osr_hdr.isdigit() else 1
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            raise SigCapError(f"HTTP {e.code} capture failed: {detail}") from e
        except urllib.error.URLError as e:
            raise SigCapError(f"Capture request failed: {e.reason}") from e

        cap = parse_binary_capture(raw, eff_osr=eff_osr, source="network")
        cap.start_time_s = end_time_s - cap.duration_s
        return cap

    def iter_stream(
        self,
        *,
        rate_hz: int = 80000,
        osr: int = 0,
        chunk: int | None = None,
        sclk_hz: int = 26666667,
    ) -> Iterator[tuple[BinaryHeader, StreamChunkHeader, np.ndarray, np.ndarray, int]]:
        """Yield (stream_hdr, chunk_hdr, i_codes, v_codes, eff_osr) continuously over HTTP."""
        rate_clamped = max(500, min(320000, int(rate_hz)))
        chunk_pairs = chunk if chunk is not None else max(64, min(8192, round(rate_clamped * 0.04)))
        q = urllib.parse.urlencode(
            {
                "rate_hz": rate_clamped,
                "chunk": int(chunk_pairs),
                "sclk_hz": int(sclk_hz),
                "osr": int(osr),
            }
        )
        path = f"/api/stream/continuous?{q}"
        conn_cls = http.client.HTTPSConnection if self._scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(self._netloc_host, self._netloc_port, timeout=max(self.timeout, 10.0))
        try:
            conn.request("GET", path, headers={"Accept": "application/octet-stream"})
            resp = conn.getresponse()
            if resp.status != 200:
                body = resp.read().decode("utf-8", errors="replace")
                raise SigCapError(f"HTTP {resp.status} stream failed: {body}")
            osr_hdr = resp.getheader("X-SigCap-OSR")
            eff_osr = int(osr_hdr) if osr_hdr and osr_hdr.isdigit() else 1

            decoder = ContinuousStreamDecoder()
            while True:
                data = resp.read1(65536) if hasattr(resp, "read1") else resp.read(16384)
                if not data:
                    break
                for chdr, ic, vc in decoder.feed(data):
                    assert decoder.header is not None
                    yield decoder.header, chdr, ic, vc, eff_osr
        except (OSError, http.client.HTTPException) as e:
            raise SigCapError(f"Stream connection error: {e}") from e
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def record(
        self,
        *,
        duration_s: float | None = 5.0,
        max_samples: int | None = None,
        rate_hz: int = 80000,
        osr: int = 0,
        chunk: int | None = None,
        on_progress: Callable[[int, int, float], None] | None = None,
    ) -> CaptureData:
        """Record gapless continuous raw waveform data for `duration_s` seconds or `max_samples` pairs."""
        if duration_s is None and max_samples is None:
            duration_s = 5.0

        stream_hdr: BinaryHeader | None = None
        eff_osr = 1
        i_chunks: list[np.ndarray] = []
        v_chunks: list[np.ndarray] = []
        total_samples = 0
        total_drops = 0
        gap_indices: list[int] = []
        start_time_s: float | None = None
        target_samples = max_samples
        last_prog_t = 0.0

        for hdr, chdr, ic, vc, eosr in self.iter_stream(rate_hz=rate_hz, osr=osr, chunk=chunk):
            if stream_hdr is None:
                stream_hdr = hdr
                eff_osr = eosr
                fs = float(hdr.achieved_rate_hz or hdr.requested_rate_hz or rate_hz)
                if target_samples is None and duration_s is not None:
                    target_samples = max(1, int(round(duration_s * fs)))
                start_time_s = time.time() - (ic.size / fs)

            if chdr.dropped > 0:
                total_drops += int(chdr.dropped)
                gap_indices.append(total_samples)

            remaining = (target_samples - total_samples) if target_samples is not None else ic.size
            if remaining < ic.size:
                ic = ic[:remaining].copy()
                vc = vc[:remaining].copy()

            if ic.size > 0:
                i_chunks.append(ic)
                v_chunks.append(vc)
                total_samples += int(ic.size)

            now = time.monotonic()
            if on_progress and (now - last_prog_t >= 0.2 or (target_samples and total_samples >= target_samples)):
                last_prog_t = now
                fs_now = float(hdr.achieved_rate_hz or rate_hz)
                on_progress(total_samples, total_drops, total_samples / fs_now)

            if target_samples is not None and total_samples >= target_samples:
                break

        if stream_hdr is None or total_samples == 0:
            raise SigCapError("Stream ended before any samples were received")

        i_all = np.concatenate(i_chunks)
        v_all = np.concatenate(v_chunks)
        fs = float(stream_hdr.achieved_rate_hz or stream_hdr.requested_rate_hz or rate_hz)
        stream_hdr.sample_count = total_samples
        stream_hdr.dropped_samples = total_drops
        return CaptureData(
            header=stream_hdr,
            i_codes=i_all,
            v_codes=v_all,
            start_time_s=start_time_s or (time.time() - total_samples / fs),
            sample_rate_hz=fs,
            eff_osr=eff_osr,
            dropped_samples=total_drops,
            gap_indices=tuple(gap_indices),
            crc_verified=True,
            source="network",
        )


class SerialClient:
    """USB Serial/JTAG client talking to SigCap's `api ...` console commands."""

    def __init__(self, port: str, baudrate: int = 115200, timeout: float = 10.0) -> None:
        import serial

        self.port = port
        self.timeout = timeout
        self._ser = serial.Serial(port, baudrate=baudrate, timeout=0.25)
        time.sleep(0.1)
        self._ser.reset_input_buffer()
        # Quiet ESP-IDF logs so JSON responses stay clean
        try:
            self._send_json_cmd("api log quiet", timeout=2.0)
        except Exception:
            pass

    @property
    def kind(self) -> str:
        return "usb"

    @property
    def label(self) -> str:
        return self.port

    def close(self) -> None:
        try:
            self._ser.close()
        except Exception:
            pass

    def _write_cmd(self, cmd: str) -> None:
        self._ser.reset_input_buffer()
        self._ser.write((cmd.strip() + "\n").encode("utf-8"))
        self._ser.flush()

    def _send_json_cmd(self, cmd: str, timeout: float | None = None) -> dict[str, Any]:
        self._write_cmd(cmd)
        deadline = time.monotonic() + (timeout or self.timeout)
        while time.monotonic() < deadline:
            raw = self._ser.readline()
            if not raw:
                continue
            line = raw.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                if obj.get("ok") is False:
                    raise SigCapError(obj.get("message") or obj.get("error") or f"USB command failed: {cmd}")
                return obj
        raise SigCapError(f"Timed out waiting for JSON response on {self.port} for `{cmd}`")

    def status(self) -> dict[str, Any]:
        return self._send_json_cmd("api status")

    def wifi_status(self) -> dict[str, Any]:
        return self._send_json_cmd("api wifi get")

    def wifi_scan(self) -> dict[str, Any]:
        return self._send_json_cmd("api wifi scan", timeout=max(self.timeout, 15.0))

    def wifi_set(
        self,
        *,
        ssid: str | None = None,
        password: str | None = None,
        hostname: str | None = None,
        autoconnect: bool | None = True,
        tx_power_dbm: int | None = None,
        connect: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"connect": connect}
        if ssid is not None:
            payload["ssid"] = ssid
        if password is not None:
            payload["password"] = password
        if hostname is not None:
            payload["hostname"] = hostname
        if autoconnect is not None:
            payload["autoconnect"] = autoconnect
        if tx_power_dbm is not None:
            payload["tx_power_dbm"] = tx_power_dbm
        b64 = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
        return self._send_json_cmd(f"api wifi b64 {b64}", timeout=max(self.timeout, 15.0))

    def wifi_clear(self) -> dict[str, Any]:
        return self._send_json_cmd("api wifi clear")

    def adc_regs(self) -> dict[str, Any]:
        return self._send_json_cmd("api adc regs")

    def adc_read(self, n: int = 5) -> dict[str, Any]:
        return self._send_json_cmd(f"api adc read {max(1, min(64, int(n)))}")

    def adc_config(
        self,
        *,
        i_range: int | None = None,
        v_range: int | None = None,
        clear_alarms: bool = False,
        reset_defaults: bool = False,
    ) -> dict[str, Any]:
        if reset_defaults:
            return self._send_json_cmd("api adc config reset")
        if clear_alarms and i_range is None and v_range is None:
            return self._send_json_cmd("api adc clear_alarms")
        cur = self.adc_regs()
        ir = i_range if i_range is not None else int(cur["current"]["range_sel"])
        vr = v_range if v_range is not None else int(cur["voltage"]["range_sel"])
        res = self._send_json_cmd(f"api adc config {ir} {vr}")
        if clear_alarms:
            res = self._send_json_cmd("api adc clear_alarms")
        return res

    def cal_get(self) -> dict[str, Any]:
        return self._send_json_cmd("api cal get")

    def cal_zero(self, channel: str = "both") -> dict[str, Any]:
        return self._send_json_cmd(f"api cal zero {channel}")

    def cal_reset(self) -> dict[str, Any]:
        return self._send_json_cmd("api cal reset")

    def cal_set(self, **kwargs: Any) -> dict[str, Any]:
        raise SigCapError("Manual span calibration over USB is not supported by firmware; connect over Wi-Fi/HTTP or use `cal zero`")

    def selftest(self) -> dict[str, Any]:
        return self._send_json_cmd("api selftest", timeout=max(self.timeout, 30.0))

    def reboot(self) -> dict[str, Any]:
        self._write_cmd("reboot")
        return {"ok": True, "rebooting": True}

    def capture(
        self,
        *,
        count: int = 4096,
        rate_hz: int = 80000,
        osr: int = 0,
        sclk_hz: int = 26666667,
        mode: str = "ll",
    ) -> CaptureData:
        sclk_mhz = max(1, round(sclk_hz / 1_000_000))
        cmd = f"api capture -n {int(count)} -r {int(rate_hz)} -m {mode} -s {sclk_mhz} -f b64"
        self._write_cmd(cmd)
        lines: list[str] = []
        est_s = (count / max(1000, rate_hz or 200000)) + (count * 6 / 10000) + 12.0
        deadline = time.monotonic() + max(self.timeout, est_s)
        saw_end = False
        while time.monotonic() < deadline:
            raw = self._ser.readline()
            if not raw:
                continue
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            lines.append(line)
            if line == "END_SIGCAP_B64":
                saw_end = True
                break
        if not saw_end:
            raise SigCapError(f"Timed out waiting for USB capture frame on {self.port}")
        end_time_s = time.time()
        blob = decode_usb_b64_frame(lines)
        cap = parse_binary_capture(blob, eff_osr=1, source="usb")
        cap.start_time_s = end_time_s - cap.duration_s
        return cap

    def record(
        self,
        *,
        duration_s: float | None = 5.0,
        max_samples: int | None = None,
        rate_hz: int = 80000,
        osr: int = 0,
        chunk: int | None = None,
        on_progress: Callable[[int, int, float], None] | None = None,
    ) -> CaptureData:
        """Record a finite block over USB (PSRAM max 262,144 pairs)."""
        fs = max(500, int(rate_hz))
        n = max_samples if max_samples is not None else int(round((duration_s or 1.0) * fs))
        if n > 262144:
            raise SigCapError(
                f"USB single-block capture supports up to 262,144 sample pairs ({262144 / fs:.2f}s @ {fs} Hz). "
                "For longer gapless recordings, connect over Wi-Fi (--host <ip>)."
            )
        cap = self.capture(count=max(64, n), rate_hz=fs, osr=osr)
        if on_progress:
            on_progress(cap.sample_count, cap.dropped_samples, cap.duration_s)
        return cap


def connect(
    *,
    host: str | None = None,
    port: str | None = None,
    use_usb: bool = False,
    timeout: float = 10.0,
) -> HttpClient | SerialClient:
    """Connect to a SigCap device via explicit host/port, env vars, or automatic USB fallback."""
    eff_host = host or os.environ.get("SIGCAP_HOST")
    eff_port = port or os.environ.get("SIGCAP_PORT")

    if use_usb or (eff_port and not host):
        target_port = eff_port
        if not target_port:
            usb = discover_usb_ports()
            if not usb:
                raise SigCapError("No SigCap USB device found (VID 0x303A). Specify --port or --host.")
            target_port = usb[0].target
        return SerialClient(target_port, timeout=timeout)

    if eff_host:
        return HttpClient(eff_host, timeout=timeout)

    # Auto-fallback: check attached USB first, then mDNS
    usb = discover_usb_ports()
    if usb:
        return SerialClient(usb[0].target, timeout=timeout)
    mdns = discover_mdns_hosts(timeout_s=1.5)
    if mdns:
        return HttpClient(mdns[0].target, timeout=timeout)
    raise SigCapError(
        "No target specified and no SigCap device auto-discovered. "
        "Pass --host <ip|mdns>, --port <dev>, or set SIGCAP_HOST / SIGCAP_PORT."
    )
