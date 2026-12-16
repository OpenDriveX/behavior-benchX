# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Pure-Python TFRecord + minimal Waymo Scenario protobuf wire decoder.

Replaces ``tensorflow`` + ``waymo-open-dataset-tf-2-11-0`` for extracting lane
connectivity (``scenario_id``, ``map_features[].id``, ``lane.entry_lanes``,
``lane.exit_lanes``) directly from raw Waymo Open Motion Dataset TFRecord files.

Wire schema (verified against waymo-open-dataset scenario.proto & map.proto):
  Scenario:
    field 5 (wire 2, string): scenario_id
    field 8 (wire 2, message): repeated MapFeature map_features
  MapFeature:
    field 1 (wire 0, varint): id
    field 3 (wire 2, message): LaneCenter lane
  LaneCenter:
    field 9  (wire 2 packed varint or wire 0 varint): repeated int64 entry_lanes
    field 10 (wire 2 packed varint or wire 0 varint): repeated int64 exit_lanes
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from pathlib import Path


_CRC32C_POLY = 0x82F63B78
_CRC32C_MASK_DELTA = 0xA282EAD8


def _make_crc32c_table() -> tuple[int, ...]:
    table: list[int] = []
    for i in range(256):
        crc = i
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ _CRC32C_POLY
            else:
                crc >>= 1
        table.append(crc)
    return tuple(table)


_CRC32C_TABLE = _make_crc32c_table()
_C_CRC32C = None
_C_PARSE_CONN = None
_C_EXTRACT_TFRECORD = None
_C_BINDINGS_CHECKED = False


def _load_c_bindings():
    global _C_CRC32C, _C_PARSE_CONN, _C_EXTRACT_TFRECORD, _C_BINDINGS_CHECKED
    if not _C_BINDINGS_CHECKED:
        _C_BINDINGS_CHECKED = True
        try:
            from pufferlib.ocean.drive import binding as _drive_binding

            _C_CRC32C = getattr(_drive_binding, "crc32c_bytes", None)
            _C_PARSE_CONN = getattr(_drive_binding, "parse_scenario_connectivity_bytes", None)
            _C_EXTRACT_TFRECORD = getattr(_drive_binding, "extract_tfrecord_connectivity_file", None)
        except Exception:
            _C_CRC32C = None
            _C_PARSE_CONN = None
            _C_EXTRACT_TFRECORD = None


def _get_c_crc32c():
    _load_c_bindings()
    return _C_CRC32C


def _crc32c_python(data: bytes | bytearray | memoryview) -> int:
    crc = 0xFFFFFFFF
    table = _CRC32C_TABLE
    for b in data:
        crc = table[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def crc32c(data: bytes | bytearray | memoryview) -> int:
    """Compute standard CRC32C (Castagnoli) checksum."""
    fn = _get_c_crc32c()
    if fn is not None:
        try:
            return fn(data)
        except (TypeError, BufferError):
            pass
    return _crc32c_python(data)


def masked_crc32c(data: bytes | memoryview) -> int:
    """Compute TensorFlow TFRecord masked CRC32C checksum."""
    crc = crc32c(data)
    return ((((crc >> 15) | (crc << 17)) & 0xFFFFFFFF) + _CRC32C_MASK_DELTA) & 0xFFFFFFFF


def iter_tfrecord(path: str | Path, verify_crc: bool = True) -> Iterator[bytes]:
    """Yield raw payload bytes from each record in an uncompressed TFRecord file.

    When ``verify_crc`` is True (default), validates both the masked CRC32C of the
    uint64 record length and the masked CRC32C of the payload bytes, raising
    ``ValueError`` on corruption.
    """
    with open(path, "rb") as f:
        record_idx = 0
        while True:
            header = f.read(12)
            if not header:
                break
            if len(header) < 12:
                raise EOFError(f"Truncated TFRecord header in {path}")
            length, len_crc = struct.unpack("<QI", header)
            if verify_crc:
                expected_len_crc = masked_crc32c(header[:8])
                if len_crc != expected_len_crc:
                    raise ValueError(
                        f"TFRecord length CRC32C mismatch at record {record_idx} in {path}: "
                        f"got 0x{len_crc:08x}, expected 0x{expected_len_crc:08x}"
                    )
            payload = f.read(length)
            if len(payload) < length:
                raise EOFError(f"Truncated TFRecord payload in {path}")
            footer = f.read(4)
            if len(footer) < 4:
                raise EOFError(f"Truncated TFRecord footer in {path}")
            if verify_crc:
                (data_crc,) = struct.unpack("<I", footer)
                expected_data_crc = masked_crc32c(payload)
                if data_crc != expected_data_crc:
                    raise ValueError(
                        f"TFRecord payload CRC32C mismatch at record {record_idx} in {path}: "
                        f"got 0x{data_crc:08x}, expected 0x{expected_data_crc:08x}"
                    )
            record_idx += 1
            yield payload


def _read_varint(buf: bytes | memoryview, pos: int, end: int) -> tuple[int, int]:
    if pos < end:
        b = buf[pos]
        if b < 0x80:
            return b, pos + 1
    result = 0
    for i in range(10):
        if pos >= end:
            break
        b = buf[pos]
        pos += 1
        if i == 9 and (b & 0x80):
            raise ValueError("Malformed varint (>10 bytes) in protobuf payload")
        result |= (b & 0x7F) << (i * 7)
        if b < 0x80:
            return result & 0xFFFFFFFFFFFFFFFF, pos
    raise ValueError("Truncated varint in protobuf payload")


def _to_int64(val: int) -> int:
    if val >= (1 << 63):
        return val - (1 << 64)
    return val


def _skip_field(buf: bytes | memoryview, pos: int, end: int, wire_type: int) -> int:
    if wire_type == 0:  # varint
        for _ in range(10):
            if pos >= end:
                break
            b = buf[pos]
            pos += 1
            if b < 0x80:
                return pos
        raise ValueError("Truncated or malformed varint in protobuf payload")
    if wire_type == 1:  # 64-bit
        return pos + 8
    if wire_type == 2:  # length-delimited
        length, pos = _read_varint(buf, pos, end)
        return pos + length
    if wire_type == 5:  # 32-bit
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire type: {wire_type}")


def _parse_packed_int64(buf: bytes | memoryview, pos: int, end: int, out: list[int]) -> None:
    append = out.append
    while pos < end:
        b = buf[pos]
        pos += 1
        if b < 0x80:
            append(b)
            continue
        result = b & 0x7F
        for i in range(1, 10):
            if pos >= end:
                raise ValueError("Truncated varint in protobuf payload")
            b = buf[pos]
            pos += 1
            if i == 9 and (b & 0x80):
                raise ValueError("Malformed varint (>10 bytes) in protobuf payload")
            result |= (b & 0x7F) << (i * 7)
            if b < 0x80:
                result &= 0xFFFFFFFFFFFFFFFF
                append(result - (1 << 64) if result >= (1 << 63) else result)
                break
        else:
            raise ValueError("Malformed varint (>10 bytes) in protobuf payload")


def _parse_lane_center(buf: bytes | memoryview, pos: int, end: int) -> tuple[list[int], list[int]]:
    entry_lanes: list[int] = []
    exit_lanes: list[int] = []
    while pos < end:
        b = buf[pos]
        if b < 0x80:
            tag = b
            pos += 1
        else:
            tag, pos = _read_varint(buf, pos, end)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 9:  # entry_lanes
            if wire_type == 2:
                length, pos = _read_varint(buf, pos, end)
                _parse_packed_int64(buf, pos, pos + length, entry_lanes)
                pos += length
            elif wire_type == 0:
                val, pos = _read_varint(buf, pos, end)
                entry_lanes.append(_to_int64(val))
            else:
                pos = _skip_field(buf, pos, end, wire_type)
        elif field_num == 10:  # exit_lanes
            if wire_type == 2:
                length, pos = _read_varint(buf, pos, end)
                _parse_packed_int64(buf, pos, pos + length, exit_lanes)
                pos += length
            elif wire_type == 0:
                val, pos = _read_varint(buf, pos, end)
                exit_lanes.append(_to_int64(val))
            else:
                pos = _skip_field(buf, pos, end, wire_type)
        else:
            pos = _skip_field(buf, pos, end, wire_type)
    return entry_lanes, exit_lanes


def _parse_map_feature(buf: bytes | memoryview, pos: int, end: int) -> tuple[int | None, list[int] | None, list[int] | None]:
    feature_id: int | None = None
    entry_lanes: list[int] | None = None
    exit_lanes: list[int] | None = None
    while pos < end:
        b = buf[pos]
        if b < 0x80:
            tag = b
            pos += 1
        else:
            tag, pos = _read_varint(buf, pos, end)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 1 and wire_type == 0:
            val, pos = _read_varint(buf, pos, end)
            feature_id = _to_int64(val)
        elif field_num == 3 and wire_type == 2:
            length, pos = _read_varint(buf, pos, end)
            entry_lanes, exit_lanes = _parse_lane_center(buf, pos, pos + length)
            pos += length
        else:
            pos = _skip_field(buf, pos, end, wire_type)
    return feature_id, entry_lanes, exit_lanes


def _parse_scenario_connectivity_python(raw_bytes: bytes) -> tuple[str, dict[int, dict[str, list[int]]]]:
    """Pure-Python reference decoder for Waymo Scenario protobuf lane connectivity."""
    buf: bytes | memoryview = raw_bytes if isinstance(raw_bytes, bytes) else memoryview(raw_bytes)
    pos = 0
    end = len(buf)
    scenario_id = ""
    connectivity: dict[int, dict[str, list[int]]] = {}

    while pos < end:
        b = buf[pos]
        if b < 0x80:
            tag = b
            pos += 1
        else:
            tag, pos = _read_varint(buf, pos, end)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 5 and wire_type == 2:
            length, pos = _read_varint(buf, pos, end)
            scenario_id = bytes(buf[pos : pos + length]).decode("utf-8")
            pos += length
        elif field_num == 8 and wire_type == 2:
            length, pos = _read_varint(buf, pos, end)
            fid, entry_lanes, exit_lanes = _parse_map_feature(buf, pos, pos + length)
            pos += length
            if fid is not None and entry_lanes is not None and exit_lanes is not None:
                connectivity[fid] = {
                    "entry_lanes": entry_lanes,
                    "exit_lanes": exit_lanes,
                }
        else:
            pos = _skip_field(buf, pos, end, wire_type)

    return scenario_id, connectivity


def parse_scenario_connectivity(raw_bytes: bytes) -> tuple[str, dict[int, dict[str, list[int]]]]:
    """Parse a serialized Waymo Scenario protobuf and return ``(scenario_id, connectivity)``."""
    _load_c_bindings()
    if _C_PARSE_CONN is not None:
        try:
            return _C_PARSE_CONN(raw_bytes)
        except (TypeError, BufferError):
            pass
    return _parse_scenario_connectivity_python(raw_bytes)


def extract_connectivity_from_tfrecord(tfrecord_path: str | Path) -> dict[str, dict[int, dict[str, list[int]]]]:
    """Extract ``scenario_id -> {lane_id: {entry_lanes, exit_lanes}}`` from a TFRecord file."""
    _load_c_bindings()
    if _C_EXTRACT_TFRECORD is not None:
        return _C_EXTRACT_TFRECORD(str(tfrecord_path), True)
    result: dict[str, dict[int, dict[str, list[int]]]] = {}
    for raw in iter_tfrecord(tfrecord_path):
        sid, conn = parse_scenario_connectivity(raw)
        if conn:
            result[sid] = conn
    return result
