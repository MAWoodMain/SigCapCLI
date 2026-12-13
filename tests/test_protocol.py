import base64
import struct
import unittest

import numpy as np

from sigcap.protocol import (
    CHUNK_STRUCT,
    HEADER_BYTES,
    HEADER_STRUCT,
    SIGCAP_BIN_MAGIC,
    SIGCAP_CHUNK_MAGIC,
    ContinuousStreamDecoder,
    ProtocolError,
    crc32_ieee,
    decode_usb_b64_frame,
    parse_binary_capture,
)


def _make_header_bytes(
    *,
    version: int = 1,
    count: int = 4,
    rate_hz: int = 80000,
    payload: bytes = b"",
    dropped: int = 0,
    bad_hdr_crc: bool = False,
) -> bytes:
    payload_crc = crc32_ieee(payload) if payload else 0
    partial = HEADER_STRUCT.pack(
        SIGCAP_BIN_MAGIC,
        HEADER_BYTES,
        version,
        count,
        rate_hz,
        rate_hz,
        dropped,
        0,
        4,
        4,
        3,
        1,
        1,
        32768.0,
        0.0408333333,
        1.0,
        32768.0,
        2.0 / 481.0,
        1.0,
        payload_crc,
        0,
    )
    hcrc = crc32_ieee(partial[:-4])
    if bad_hdr_crc:
        hcrc ^= 0x12345678
    return partial[:-4] + struct.pack("<I", hcrc)


class TestProtocol(unittest.TestCase):
    def test_parse_binary_capture_and_crc(self) -> None:
        pairs = np.array([[32768, 32768], [33768, 40000], [31768, 25000], [32768, 32768]], dtype="<u2")
        payload = pairs.tobytes()
        raw = _make_header_bytes(count=4, payload=payload) + payload

        cap = parse_binary_capture(raw, start_time_s=1700000000.0)
        self.assertEqual(cap.sample_count, 4)
        self.assertTrue(cap.crc_verified)
        self.assertTrue(cap.header.cal_valid)
        np.testing.assert_array_equal(cap.i_codes, pairs[:, 0])
        np.testing.assert_array_equal(cap.v_codes, pairs[:, 1])
        self.assertLess(abs(cap.v_volts()[0]), 1e-6)
        self.assertLess(abs(cap.i_amps()[0]), 1e-6)

        bad = bytearray(raw)
        bad[-1] ^= 0xFF
        with self.assertRaisesRegex(ProtocolError, "Payload CRC-32"):
            parse_binary_capture(bad)

        bad_hdr = _make_header_bytes(count=4, payload=payload, bad_hdr_crc=True) + payload
        with self.assertRaisesRegex(ProtocolError, "Header CRC-32"):
            parse_binary_capture(bad_hdr)

    def test_continuous_stream_decoder_arbitrary_tcp_splits(self) -> None:
        hdr_bytes = _make_header_bytes(version=2, count=0, rate_hz=10000)
        c1_pairs = np.array([[32768, 33000], [32770, 33100], [32772, 33200]], dtype="<u2")
        c2_pairs = np.array([[32760, 32500], [32758, 32400]], dtype="<u2")
        c1 = CHUNK_STRUCT.pack(SIGCAP_CHUNK_MAGIC, 1, 3, 0, 10000) + c1_pairs.tobytes()
        c2 = CHUNK_STRUCT.pack(SIGCAP_CHUNK_MAGIC, 2, 2, 5, 10000) + c2_pairs.tobytes()
        wire = hdr_bytes + c1 + c2

        dec = ContinuousStreamDecoder()
        chunks = []
        for off in range(0, len(wire), 7):
            chunks.extend(dec.feed(wire[off : off + 7]))

        self.assertIsNotNone(dec.header)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0][0].seq, 1)
        self.assertEqual(chunks[0][0].dropped, 0)
        self.assertEqual(chunks[1][0].seq, 2)
        self.assertEqual(chunks[1][0].dropped, 5)
        np.testing.assert_array_equal(chunks[0][1], c1_pairs[:, 0])
        np.testing.assert_array_equal(chunks[1][2], c2_pairs[:, 1])

    def test_usb_b64_decoder(self) -> None:
        payload = b"hello sigcap binary"
        b64 = base64.b64encode(payload).decode("ascii")
        lines = ["I (123) log noise", "BEGIN_SIGCAP_B64", b64[:10], b64[10:], "END_SIGCAP_B64", "ok"]
        self.assertEqual(decode_usb_b64_frame(lines), payload)
