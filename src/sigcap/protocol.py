"""SigCap binary wire protocol, ADS8681W scaling, and continuous stream framing."""

from __future__ import annotations

import base64
import struct
import zlib
from dataclasses import dataclass

import numpy as np

SIGCAP_BIN_MAGIC = 0x50434753  # b"SGCP" little-endian
SIGCAP_CHUNK_MAGIC = 0x4B484353  # b"SCHK" little-endian
SIGCAP_BIN_VERSION = 1
SIGCAP_STREAM_VERSION = 2

HEADER_STRUCT = struct.Struct("<IHHIIIIiHHBBHffffffII")
HEADER_BYTES = HEADER_STRUCT.size  # 68 bytes
CHUNK_STRUCT = struct.Struct("<IIHHI")
CHUNK_BYTES = CHUNK_STRUCT.size  # 16 bytes

VREF_VOLTS = 4.096

# ADS8681W RANGE_SEL[3:0] -> (name, full-scale span in volts, bipolar)
ADS8681W_RANGES: dict[int, tuple[str, float, bool]] = {
    0: ("+/-12.288V (3*VREF)", 6.0 * VREF_VOLTS, True),
    1: ("+/-10.240V (2.5*VREF)", 5.0 * VREF_VOLTS, True),
    2: ("+/-6.144V (1.5*VREF)", 3.0 * VREF_VOLTS, True),
    3: ("+/-5.120V (1.25*VREF)", 2.5 * VREF_VOLTS, True),
    4: ("+/-2.560V (0.625*VREF)", 1.25 * VREF_VOLTS, True),
    8: ("0..12.288V (3*VREF)", 3.0 * VREF_VOLTS, False),
    9: ("0..10.240V (2.5*VREF)", 2.5 * VREF_VOLTS, False),
    10: ("0..6.144V (1.5*VREF)", 1.5 * VREF_VOLTS, False),
    11: ("0..5.120V (1.25*VREF)", 1.25 * VREF_VOLTS, False),
}


class ProtocolError(ValueError):
    """Raised when a SigCap binary header, CRC-32, or stream chunk is malformed."""


def range_span_volts(range_reg: int) -> float:
    """Return full-scale voltage span for ADS8681W RANGE_SEL[3:0]."""
    entry = ADS8681W_RANGES.get(int(range_reg) & 0x0F)
    if entry is not None:
        return entry[1]
    return 1.25 * VREF_VOLTS  # default +/-2.560 V -> 5.120 V span


def range_name(range_reg: int) -> str:
    """Return human-readable range label for ADS8681W RANGE_SEL[3:0]."""
    entry = ADS8681W_RANGES.get(int(range_reg) & 0x0F)
    return entry[0] if entry is not None else f"reg={range_reg}"


def crc32_ieee(data: bytes | bytearray | memoryview, init: int = 0) -> int:
    """Standard IEEE 802.3 CRC-32 matching firmware sigcap_crc32()."""
    return zlib.crc32(data, init) & 0xFFFFFFFF


@dataclass(slots=True)
class BinaryHeader:
    magic: int
    header_bytes: int
    format_version: int
    sample_count: int
    requested_rate_hz: int
    achieved_rate_hz: int
    dropped_samples: int
    iv_skew_ns: int
    i_range_reg: int
    v_range_reg: int
    capture_mode: int
    flags: int
    cal_version: int
    i_zero_code: float
    i_v_per_a: float
    i_polarity: float
    v_zero_code: float
    v_v_per_v: float
    v_polarity: float
    payload_crc32: int
    header_crc32: int

    @property
    def cal_valid(self) -> bool:
        return bool(self.flags & 0x01)

    @property
    def osr_active(self) -> bool:
        return bool(self.flags & 0x02)

    @property
    def i_span_volts(self) -> float:
        return range_span_volts(self.i_range_reg)

    @property
    def v_span_volts(self) -> float:
        return range_span_volts(self.v_range_reg)

    def to_dict(self) -> dict[str, object]:
        return {
            "format_version": self.format_version,
            "sample_count": self.sample_count,
            "requested_rate_hz": self.requested_rate_hz,
            "achieved_rate_hz": self.achieved_rate_hz,
            "dropped_samples": self.dropped_samples,
            "iv_skew_ns": self.iv_skew_ns,
            "i_range_reg": self.i_range_reg,
            "i_range_name": range_name(self.i_range_reg),
            "v_range_reg": self.v_range_reg,
            "v_range_name": range_name(self.v_range_reg),
            "capture_mode": self.capture_mode,
            "cal_valid": self.cal_valid,
            "cal_version": self.cal_version,
            "i_zero_code": self.i_zero_code,
            "i_v_per_a": self.i_v_per_a,
            "i_polarity": self.i_polarity,
            "v_zero_code": self.v_zero_code,
            "v_v_per_v": self.v_v_per_v,
            "v_polarity": self.v_polarity,
        }


@dataclass(slots=True)
class StreamChunkHeader:
    magic: int
    seq: int
    sample_count: int
    dropped: int
    achieved_hz: int


@dataclass(slots=True)
class CaptureData:
    """Decoded dual-channel waveform capture (both raw u16 codes and calibrated engineering units)."""

    header: BinaryHeader
    i_codes: np.ndarray  # uint16, shape (N,)
    v_codes: np.ndarray  # uint16, shape (N,)
    start_time_s: float  # Unix epoch seconds of sample 0
    sample_rate_hz: float
    eff_osr: int = 1
    dropped_samples: int = 0
    gap_indices: tuple[int, ...] = ()
    crc_verified: bool = True
    source: str = "http"

    @property
    def sample_count(self) -> int:
        return int(self.v_codes.size)

    @property
    def duration_s(self) -> float:
        return self.sample_count / self.sample_rate_hz if self.sample_rate_hz > 0 else 0.0

    def i_adc_mv(self) -> np.ndarray:
        lsb_mv = (self.header.i_span_volts / 65536.0) * 1000.0
        return (self.i_codes.astype(np.float64) - 32768.0) * lsb_mv

    def v_adc_mv(self) -> np.ndarray:
        lsb_mv = (self.header.v_span_volts / 65536.0) * 1000.0
        return (self.v_codes.astype(np.float64) - 32768.0) * lsb_mv

    def i_amps(self) -> np.ndarray:
        lsb_v = self.header.i_span_volts / 65536.0
        scale = (self.header.i_polarity / self.header.i_v_per_a) if self.header.i_v_per_a != 0 else 0.0
        return (self.i_codes.astype(np.float64) - self.header.i_zero_code) * (lsb_v * scale)

    def v_volts(self) -> np.ndarray:
        lsb_v = self.header.v_span_volts / 65536.0
        scale = (self.header.v_polarity / self.header.v_v_per_v) if self.header.v_v_per_v != 0 else 0.0
        return (self.v_codes.astype(np.float64) - self.header.v_zero_code) * (lsb_v * scale)


def parse_header(raw: bytes | bytearray | memoryview, verify_crc: bool = True) -> BinaryHeader:
    """Parse and CRC-validate a 68-byte SigCap SGCP binary header."""
    if len(raw) < HEADER_BYTES:
        raise ProtocolError(f"Header truncated: got {len(raw)} bytes, need {HEADER_BYTES}")
    fields = HEADER_STRUCT.unpack_from(raw, 0)
    hdr = BinaryHeader(*fields)
    if hdr.magic != SIGCAP_BIN_MAGIC:
        raise ProtocolError(f"Bad header magic: 0x{hdr.magic:08X} (expected 0x{SIGCAP_BIN_MAGIC:08X})")
    if hdr.header_bytes < HEADER_BYTES:
        raise ProtocolError(f"Invalid header_bytes={hdr.header_bytes}")
    if verify_crc:
        calc = crc32_ieee(memoryview(raw)[: HEADER_BYTES - 4])
        if calc != hdr.header_crc32:
            raise ProtocolError(
                f"Header CRC-32 mismatch: got 0x{calc:08X}, expected 0x{hdr.header_crc32:08X}"
            )
    return hdr


def parse_binary_capture(
    raw: bytes | bytearray | memoryview,
    *,
    start_time_s: float = 0.0,
    eff_osr: int = 1,
    source: str = "http",
    verify_crc: bool = True,
) -> CaptureData:
    """Parse a complete framed binary block capture (68-byte SGCP header + N*4 sample bytes)."""
    mv = memoryview(raw)
    hdr = parse_header(mv, verify_crc=verify_crc)
    payload_off = hdr.header_bytes
    payload_len = hdr.sample_count * 4
    if len(mv) < payload_off + payload_len:
        raise ProtocolError(
            f"Payload truncated: got {len(mv) - payload_off} bytes, need {payload_len}"
        )
    payload = mv[payload_off : payload_off + payload_len]
    crc_ok = True
    if verify_crc and hdr.payload_crc32 != 0:
        calc = crc32_ieee(payload)
        if calc != hdr.payload_crc32:
            raise ProtocolError(
                f"Payload CRC-32 mismatch: got 0x{calc:08X}, expected 0x{hdr.payload_crc32:08X}"
            )
    pairs = np.frombuffer(payload, dtype="<u2").reshape(-1, 2)
    i_codes = pairs[:, 0].copy()
    v_codes = pairs[:, 1].copy()
    fs = float(hdr.achieved_rate_hz or hdr.requested_rate_hz or 80000)
    gaps = (0,) if hdr.dropped_samples > 0 else ()
    return CaptureData(
        header=hdr,
        i_codes=i_codes,
        v_codes=v_codes,
        start_time_s=start_time_s,
        sample_rate_hz=fs,
        eff_osr=eff_osr,
        dropped_samples=hdr.dropped_samples,
        gap_indices=gaps,
        crc_verified=crc_ok,
        source=source,
    )


def decode_usb_b64_frame(lines: list[str] | str) -> bytes:
    """Extract and decode a BEGIN_SIGCAP_B64 ... END_SIGCAP_B64 framed block from USB CLI output."""
    text_lines = lines.splitlines() if isinstance(lines, str) else lines
    inside = False
    b64_parts: list[str] = []
    for raw_line in text_lines:
        line = raw_line.strip()
        if line == "BEGIN_SIGCAP_B64":
            inside = True
            b64_parts.clear()
            continue
        if line == "END_SIGCAP_B64":
            if not inside:
                raise ProtocolError("Saw END_SIGCAP_B64 without BEGIN_SIGCAP_B64")
            return base64.b64decode("".join(b64_parts))
        if inside and line:
            b64_parts.append(line)
    raise ProtocolError("Incomplete or missing BEGIN_SIGCAP_B64 / END_SIGCAP_B64 frame")


class ContinuousStreamDecoder:
    """Incremental parser for /api/stream/continuous (68-byte SGCP prologue + SCHK chunks)."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self.header: BinaryHeader | None = None

    def feed(self, data: bytes | bytearray | memoryview) -> list[tuple[StreamChunkHeader, np.ndarray, np.ndarray]]:
        """Feed arbitrary TCP bytes and return all complete (chunk_hdr, i_codes, v_codes) tuples."""
        self._buf.extend(data)
        out: list[tuple[StreamChunkHeader, np.ndarray, np.ndarray]] = []

        if self.header is None:
            if len(self._buf) < HEADER_BYTES:
                return out
            hdr = parse_header(self._buf, verify_crc=True)
            if len(self._buf) < hdr.header_bytes:
                return out
            self.header = hdr
            del self._buf[: hdr.header_bytes]

        while len(self._buf) >= CHUNK_BYTES:
            magic, seq, count, dropped, ach_hz = CHUNK_STRUCT.unpack_from(self._buf, 0)
            if magic != SIGCAP_CHUNK_MAGIC:
                raise ProtocolError(
                    f"Stream chunk sync lost: got magic 0x{magic:08X} (expected 0x{SIGCAP_CHUNK_MAGIC:08X})"
                )
            frame_len = CHUNK_BYTES + count * 4
            if len(self._buf) < frame_len:
                break
            pairs = np.frombuffer(self._buf, dtype="<u2", count=count * 2, offset=CHUNK_BYTES).reshape(-1, 2)
            i_codes = pairs[:, 0].copy()
            v_codes = pairs[:, 1].copy()
            del pairs
            del self._buf[:frame_len]
            out.append((StreamChunkHeader(magic, seq, count, dropped, ach_hz), i_codes, v_codes))

        return out
