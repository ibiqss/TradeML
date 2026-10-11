"""Safe, deterministic storage for registered raw-control engine inputs."""

from __future__ import annotations

from collections.abc import Mapping
import csv
import hashlib
import io
import json
import math
import stat
import zipfile

import numpy as np
import pandas as pd

from analysis.strategy_factory.backtrader_reference_strategy import hash_engine_inputs


SCHEMA_VERSION = "registered_control_engine_frames_v2"
LIFECYCLE_SCHEMA_VERSION = "registered_control_engine_frames_v3"
_NUMERIC_COLUMNS = ("open", "high", "low", "close", "volume", "setup", "oi6", "shock")
_BOOLEAN_COLUMNS = ("context_available",)
_COLUMNS = (*_NUMERIC_COLUMNS, *_BOOLEAN_COLUMNS)
_CSV_HEADER = ("timestamp", *_COLUMNS)
_INDEX_UNITS = frozenset({"s", "ms", "us", "ns"})
_MAX_SYMBOLS = 64
_MAX_ROWS_PER_SYMBOL = 1_000_000
_MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
_MAX_EXPANDED_BYTES = 256 * 1024 * 1024
_MAX_MANIFEST_BYTES = 1024 * 1024


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _symbol_bytes(symbol: object) -> bytes:
    if not isinstance(symbol, str) or not symbol or symbol != symbol.strip():
        raise ValueError("engine frame symbol must be non-empty trimmed text")
    try:
        encoded = symbol.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("engine frame symbol is not valid UTF-8 text") from exc
    if len(encoded) > 256:
        raise ValueError("engine frame symbol exceeds the supported length")
    return encoded


def _frame_csv_bytes(frame: pd.DataFrame) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(_CSV_HEADER)
    columns = [
        pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
        for column in _NUMERIC_COLUMNS
    ]
    context_available = (
        frame["context_available"].to_numpy(dtype=np.bool_)
        if "context_available" in frame.columns
        else np.ones(len(frame), dtype=np.bool_)
    )
    for position, stamp in enumerate(frame.index):
        row = [stamp.strftime("%Y-%m-%dT%H:%M:%SZ")]
        row.extend(format(float(values[position]), ".17g") for values in columns)
        row.append("true" if context_available[position] else "false")
        writer.writerow(row)
    return output.getvalue().encode("utf-8")


def _zip_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = (stat.S_IFREG | 0o644) << 16
    info.internal_attr = 0
    info.extra = b""
    info.comment = b""
    return info


def _read_member_bounded(
    archive: zipfile.ZipFile, info: zipfile.ZipInfo, *, max_bytes: int
) -> bytes:
    if info.file_size > max_bytes:
        raise ValueError("engine frame archive exceeds the expanded-size limit")
    chunks: list[bytes] = []
    actual_size = 0
    with archive.open(info, mode="r") as stream:
        while True:
            chunk = stream.read(min(64 * 1024, info.file_size - actual_size + 1))
            if not chunk:
                break
            actual_size += len(chunk)
            if actual_size > info.file_size or actual_size > max_bytes:
                raise ValueError("engine frame member expanded beyond its declared size")
            chunks.append(chunk)
    if actual_size != info.file_size:
        raise ValueError("engine frame member size does not match its ZIP metadata")
    return b"".join(chunks)


def serialize_engine_frames(frames: Mapping[str, pd.DataFrame]) -> bytes:
    """Serialize validated engine frames as a deterministic ZIP of CSV files."""
    if not isinstance(frames, Mapping) or not frames:
        raise ValueError("non-empty engine frame mapping required")

    items = list(frames.items())
    for symbol, frame in items:
        _symbol_bytes(symbol)
        if not isinstance(frame, pd.DataFrame):
            raise ValueError(f"{symbol}: engine frame must be a DataFrame")
        if not frame.columns.is_unique:
            raise ValueError(f"{symbol}: engine frame columns must be unique")
        missing = [column for column in _NUMERIC_COLUMNS if column not in frame.columns]
        if missing:
            raise ValueError(f"{symbol}: engine frame missing columns: {missing}")
        unit = getattr(frame.index, "unit", None)
        if unit not in _INDEX_UNITS:
            raise ValueError(f"{symbol}: unsupported DatetimeIndex storage unit")
        if len(frame) > _MAX_ROWS_PER_SYMBOL:
            raise ValueError(f"{symbol}: engine frame exceeds the row limit")
    if len(items) > _MAX_SYMBOLS:
        raise ValueError("engine frame mapping exceeds the symbol limit")

    # The engine validator owns the finite-value, setup, UTC, candle-order,
    # hourly-normalization, and continuity contract.
    engine_input_hash = hash_engine_inputs(frames)
    lifecycle = any("rule_lifecycle_inputs" in frame.attrs for _, frame in items)
    ordered = sorted(items, key=lambda item: item[0])
    projected_size = sum(len(frame) * 225 for _, frame in ordered)
    if projected_size > _MAX_EXPANDED_BYTES:
        raise ValueError("engine frame archive exceeds the expanded-size limit")

    entries: list[tuple[str, bytes]] = []
    registrations = []
    for position, (symbol, frame) in enumerate(ordered):
        member = f"frames/{position:06d}.csv"
        content = _frame_csv_bytes(frame)
        if len(content) > _MAX_EXPANDED_BYTES:
            raise ValueError("engine frame archive exceeds the expanded-size limit")
        registrations.append(
            {
                "index_unit": frame.index.unit,
                "member": member,
                "rows": len(frame),
                "sha256": hashlib.sha256(content).hexdigest(),
                "symbol": symbol,
            }
        )
        entries.append((member, content))
        if lifecycle:
            from research.execution.rule_lifecycle_inputs import engine_metadata
            metadata = _canonical_json(engine_metadata(frame) or {})
            metadata_member = f"metadata/{position:06d}.json"
            registrations[-1].update(metadata_member=metadata_member,
                                     metadata_sha256=hashlib.sha256(metadata).hexdigest())
            entries.append((metadata_member, metadata))

    manifest = _canonical_json(
        {
            "engine_input_hash": engine_input_hash,
            "schema_version": LIFECYCLE_SCHEMA_VERSION if lifecycle else SCHEMA_VERSION,
            "symbols": registrations,
        }
    )
    if len(manifest) + sum(len(content) for _, content in entries) > _MAX_EXPANDED_BYTES:
        raise ValueError("engine frame archive exceeds the expanded-size limit")

    output = io.BytesIO()
    with zipfile.ZipFile(
        output, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as archive:
        archive.comment = b""
        archive.writestr(_zip_info("manifest.json"), manifest, compresslevel=9)
        for member, content in entries:
            archive.writestr(_zip_info(member), content, compresslevel=9)
    payload = output.getvalue()
    if len(payload) > _MAX_ARCHIVE_BYTES:
        raise ValueError("engine frame archive exceeds the compressed-size limit")
    return payload


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key in engine frame manifest")
        result[key] = value
    return result


def _parse_manifest(content: bytes) -> dict[str, object]:
    try:
        manifest = json.loads(content.decode("utf-8"), object_pairs_hook=_unique_json_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("malformed engine frame manifest") from exc
    if not isinstance(manifest, dict) or _canonical_json(manifest) != content:
        raise ValueError("engine frame manifest is not canonical JSON")
    if set(manifest) != {"engine_input_hash", "schema_version", "symbols"}:
        raise ValueError("engine frame manifest fields do not match the schema")
    if manifest["schema_version"] not in {SCHEMA_VERSION, LIFECYCLE_SCHEMA_VERSION}:
        raise ValueError("unsupported engine frame schema version")
    lifecycle = manifest["schema_version"] == LIFECYCLE_SCHEMA_VERSION
    digest = manifest["engine_input_hash"]
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid engine input hash in manifest")
    symbols = manifest["symbols"]
    if not isinstance(symbols, list) or not symbols or len(symbols) > _MAX_SYMBOLS:
        raise ValueError("invalid registered symbols in manifest")
    previous = None
    for position, record in enumerate(symbols):
        if not isinstance(record, dict) or set(record) != {
            "index_unit", "member", "rows", "sha256", "symbol"
        } | ({"metadata_member", "metadata_sha256"} if lifecycle else set()):
            raise ValueError("invalid registered symbol record")
        symbol = record["symbol"]
        _symbol_bytes(symbol)
        if previous is not None and symbol <= previous:
            raise ValueError("registered symbols must be unique and sorted")
        previous = symbol
        if record["member"] != f"frames/{position:06d}.csv":
            raise ValueError("unexpected engine frame member name")
        if record["index_unit"] not in _INDEX_UNITS:
            raise ValueError("unsupported DatetimeIndex storage unit in manifest")
        rows = record["rows"]
        if type(rows) is not int or rows < 1 or rows > _MAX_ROWS_PER_SYMBOL:
            raise ValueError("invalid registered engine frame row count")
        checksum = record["sha256"]
        if not isinstance(checksum, str) or len(checksum) != 64 or any(c not in "0123456789abcdef" for c in checksum):
            raise ValueError("invalid engine frame checksum in manifest")
        if lifecycle:
            if record["metadata_member"] != f"metadata/{position:06d}.json":
                raise ValueError("unexpected lifecycle metadata member name")
            checksum = record["metadata_sha256"]
            if not isinstance(checksum, str) or len(checksum) != 64 or any(c not in "0123456789abcdef" for c in checksum):
                raise ValueError("invalid lifecycle metadata checksum")
    return manifest


def _parse_csv(content: bytes, *, symbol: str, rows: int, unit: str) -> pd.DataFrame:
    try:
        text = content.decode("utf-8")
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        header = next(reader)
    except (UnicodeDecodeError, csv.Error, StopIteration) as exc:
        raise ValueError(f"{symbol}: malformed engine frame CSV") from exc
    if tuple(header) != _CSV_HEADER:
        raise ValueError(f"{symbol}: engine frame CSV columns do not match the schema")

    stamps: list[pd.Timestamp] = []
    values: list[list[float]] = [[] for _ in _NUMERIC_COLUMNS]
    context_available: list[bool] = []
    try:
        for row in reader:
            if len(row) != len(_CSV_HEADER) or len(stamps) >= rows:
                raise ValueError(f"{symbol}: malformed engine frame row")
            stamp = pd.Timestamp(row[0])
            if stamp.tzinfo is None or stamp.utcoffset() != pd.Timedelta(0):
                raise ValueError(f"{symbol}: engine frame timestamps must be UTC")
            stamp = stamp.tz_convert("UTC")
            if row[0] != stamp.strftime("%Y-%m-%dT%H:%M:%SZ"):
                raise ValueError(f"{symbol}: engine frame timestamp is not canonical UTC text")
            stamps.append(stamp)
            for column_index, token in enumerate(row[1:-1]):
                number = float(token)
                if not math.isfinite(number) or token != format(number, ".17g"):
                    raise ValueError(f"{symbol}: malformed or non-finite numeric value")
                values[column_index].append(number)
            if row[-1] not in {"true", "false"}:
                raise ValueError(f"{symbol}: invalid context_available value")
            context_available.append(row[-1] == "true")
    except (csv.Error, OverflowError, TypeError, ValueError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith(f"{symbol}:"):
            raise
        raise ValueError(f"{symbol}: malformed engine frame CSV row") from exc

    if len(stamps) != rows:
        raise ValueError(f"{symbol}: registered engine frame row count mismatch")
    try:
        index = pd.DatetimeIndex(stamps).tz_convert("UTC").as_unit(unit)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{symbol}: invalid engine frame timestamp index") from exc
    frame = pd.DataFrame(
        {
            **{
                column: np.asarray(column_values, dtype=np.float64)
                for column, column_values in zip(_NUMERIC_COLUMNS, values, strict=True)
            },
            "context_available": np.asarray(context_available, dtype=np.bool_),
        },
        index=index,
    )
    if _frame_csv_bytes(frame) != content:
        raise ValueError(f"{symbol}: engine frame CSV is not canonical")
    return frame


def deserialize_engine_frames(payload: bytes) -> dict[str, pd.DataFrame]:
    """Read a bounded, strictly checked archive of engine frames without pickle."""
    if not isinstance(payload, bytes) or not payload:
        raise ValueError("engine frame payload must be non-empty bytes")
    if len(payload) > _MAX_ARCHIVE_BYTES:
        raise ValueError("engine frame archive exceeds the compressed-size limit")
    try:
        archive = zipfile.ZipFile(io.BytesIO(payload), mode="r")
    except (zipfile.BadZipFile, OSError, EOFError) as exc:
        raise ValueError("malformed engine frame ZIP archive") from exc

    with archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        if archive.comment or len(names) < 2 or len(names) > 2 * _MAX_SYMBOLS + 1:
            raise ValueError("invalid engine frame ZIP member set")
        if len(names) != len(set(names)):
            raise ValueError("duplicate engine frame ZIP member")
        expanded_size = 0
        for info in infos:
            mode = stat.S_IFMT(info.external_attr >> 16)
            if (
                info.filename != info.orig_filename
                or info.is_dir()
                or mode not in (0, stat.S_IFREG)
                or info.flag_bits & 0x1
                or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                or info.file_size < 0
                or info.compress_size < 0
            ):
                raise ValueError("invalid engine frame ZIP member metadata")
            expanded_size += info.file_size
        if expanded_size > _MAX_EXPANDED_BYTES:
            raise ValueError("engine frame archive exceeds the expanded-size limit")
        if names.count("manifest.json") != 1:
            raise ValueError("engine frame archive must contain one manifest")

        try:
            manifest_info = next(info for info in infos if info.filename == "manifest.json")
            manifest_bytes = _read_member_bounded(
                archive, manifest_info, max_bytes=_MAX_MANIFEST_BYTES
            )
            actual_expanded_size = len(manifest_bytes)
            manifest = _parse_manifest(manifest_bytes)
            registrations = manifest["symbols"]
            expected_names = {"manifest.json", *(record["member"] for record in registrations)}
            if manifest["schema_version"] == LIFECYCLE_SCHEMA_VERSION:
                expected_names.update(record["metadata_member"] for record in registrations)
            if set(names) != expected_names:
                raise ValueError("engine frame ZIP members do not match the manifest")

            frames: dict[str, pd.DataFrame] = {}
            for record in registrations:
                symbol = record["symbol"]
                member_info = next(info for info in infos if info.filename == record["member"])
                content = _read_member_bounded(
                    archive,
                    member_info,
                    max_bytes=_MAX_EXPANDED_BYTES - actual_expanded_size,
                )
                actual_expanded_size += len(content)
                if hashlib.sha256(content).hexdigest() != record["sha256"]:
                    raise ValueError(f"{symbol}: engine frame member checksum mismatch")
                frames[symbol] = _parse_csv(
                    content,
                    symbol=symbol,
                    rows=record["rows"],
                    unit=record["index_unit"],
                )
                if manifest["schema_version"] == LIFECYCLE_SCHEMA_VERSION:
                    metadata_info = next(info for info in infos if info.filename == record["metadata_member"])
                    metadata_bytes = _read_member_bounded(archive, metadata_info,
                        max_bytes=_MAX_EXPANDED_BYTES - actual_expanded_size)
                    actual_expanded_size += len(metadata_bytes)
                    if hashlib.sha256(metadata_bytes).hexdigest() != record["metadata_sha256"]:
                        raise ValueError(f"{symbol}: lifecycle metadata checksum mismatch")
                    try:
                        metadata = json.loads(metadata_bytes.decode("utf-8"), object_pairs_hook=_unique_json_object)
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise ValueError(f"{symbol}: malformed lifecycle metadata") from exc
                    if (not isinstance(metadata, dict) or _canonical_json(metadata) != metadata_bytes
                            or (metadata and set(metadata) not in ({"rule_lifecycle_inputs"},
                                {"rule_lifecycle_inputs", "signal_policies", "portfolio_program_hash"}))):
                        raise ValueError(f"{symbol}: non-canonical or unknown lifecycle metadata fields")
                    from research.strategies.rule_program import freeze, _ShallowCopyDict
                    if "rule_lifecycle_inputs" in metadata:
                        metadata["rule_lifecycle_inputs"] = freeze(metadata["rule_lifecycle_inputs"])
                    if "signal_policies" in metadata:
                        metadata["signal_policies"] = _ShallowCopyDict(metadata["signal_policies"])
                    frames[symbol].attrs.update(metadata)
        except (zipfile.BadZipFile, RuntimeError, EOFError, OSError) as exc:
            raise ValueError("malformed engine frame ZIP member") from exc

    actual_hash = hash_engine_inputs(frames)
    if actual_hash != manifest["engine_input_hash"]:
        raise ValueError("engine input hash does not match the registered manifest")
    if manifest["schema_version"] == LIFECYCLE_SCHEMA_VERSION and not any("rule_lifecycle_inputs" in frame.attrs for frame in frames.values()):
        raise ValueError("v3 frame archive must contain explicit lifecycle inputs")
    return frames
