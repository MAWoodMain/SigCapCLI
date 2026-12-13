"""SigCap Python SDK and headless CLI for isolated AC waveform & power capture."""

from .dsp import (
    analyze_harmonics,
    apply_soft_filter,
    compute_stats,
    compute_trend,
    estimate_mains_frequency,
    find_spectral_peaks,
)
from .io import load_csv_waveform, load_npz, save_csv, save_npz, save_trend_csv
from .protocol import (
    ADS8681W_RANGES,
    BinaryHeader,
    CaptureData,
    ContinuousStreamDecoder,
    ProtocolError,
    StreamChunkHeader,
    parse_binary_capture,
    parse_header,
    range_name,
    range_span_volts,
)
from .transport import (
    DiscoveredDevice,
    HttpClient,
    SerialClient,
    SigCapError,
    connect,
    discover_devices,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ADS8681W_RANGES",
    "BinaryHeader",
    "CaptureData",
    "ContinuousStreamDecoder",
    "DiscoveredDevice",
    "HttpClient",
    "ProtocolError",
    "SerialClient",
    "SigCapError",
    "StreamChunkHeader",
    "analyze_harmonics",
    "apply_soft_filter",
    "compute_stats",
    "compute_trend",
    "connect",
    "discover_devices",
    "estimate_mains_frequency",
    "find_spectral_peaks",
    "load_csv_waveform",
    "load_npz",
    "parse_binary_capture",
    "parse_header",
    "range_name",
    "range_span_volts",
    "save_csv",
    "save_npz",
    "save_trend_csv",
]
