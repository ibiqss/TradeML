from __future__ import annotations

import hashlib
import io
import json
import warnings
import zipfile

import numpy as np
import pandas as pd
import pytest

from analysis.strategy_factory.backtrader_reference_strategy import hash_engine_inputs
from analysis.strategy_factory.registered_control_frames import (
    SCHEMA_VERSION,
    deserialize_engine_frames,
    serialize_engine_frames,
)


def _bars(symbol_seed: int = 0, rows: int = 16, unit: str = "ns") -> pd.DataFrame:
    index = pd.date_range("2025-01-01", periods=rows, freq="h", tz="UTC").as_unit(unit)
    open_price = 100.0 + symbol_seed + np.arange(rows, dtype=np.float64)
    close = open_price + 0.25
    return pd.DataFrame(
        {
            "open": open_price,
            "high": close + 1.0,
            "low": open_price - 1.0,
            "close": close,
            "volume": 100.0 + np.arange(rows, dtype=np.float64),
            "setup": np.where(np.arange(rows) % 5 == 0, 1, 0),
            "oi6": np.linspace(-0.2, 0.2, rows),
            "shock": np.linspace(0.1, 1.0, rows),
            "ignored_column": np.arange(rows),
        },
        index=index,
    )


def _entries(payload: bytes) -> list[tuple[str, bytes]]:
    with zipfile.ZipFile(io.BytesIO(payload), "r") as archive:
        return [(info.filename, archive.read(info)) for info in archive.infolist()]


def _pack(entries: list[tuple[str, bytes]]) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in entries:
            archive.writestr(name, content)
    return output.getvalue()


def _manifest(entries: list[tuple[str, bytes]]) -> dict:
    return json.loads(dict(entries)["manifest.json"])


def _replace_manifest(entries: list[tuple[str, bytes]], manifest: dict) -> list[tuple[str, bytes]]:
    encoded = json.dumps(
        manifest, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return [(name, encoded if name == "manifest.json" else content) for name, content in entries]


def test_multisymbol_roundtrip_preserves_engine_hash_columns_and_datetime_units():
    frames = {"ETH": _bars(20, unit="us"), "BTC": _bars(0, unit="s")}
    before_hash = hash_engine_inputs(frames)

    restored = deserialize_engine_frames(serialize_engine_frames(frames))

    assert list(restored) == ["BTC", "ETH"]
    assert hash_engine_inputs(restored) == before_hash
    assert {symbol: frame.index.unit for symbol, frame in restored.items()} == {
        "BTC": "s",
        "ETH": "us",
    }
    assert all(
        list(frame.columns)
        == [
            "open", "high", "low", "close", "volume", "setup", "oi6", "shock",
            "context_available",
        ]
        for frame in restored.values()
    )


def test_context_availability_mask_roundtrips_and_is_in_v2_codec_hash():
    frame = _bars()
    frame["context_available"] = True
    frame.loc[frame.index[[2, 7]], "context_available"] = False
    frames = {"BTC": frame}
    payload = serialize_engine_frames(frames)
    restored = deserialize_engine_frames(payload)

    assert SCHEMA_VERSION == "registered_control_engine_frames_v2"
    assert restored["BTC"]["context_available"].dtype == bool
    assert restored["BTC"]["context_available"].tolist() == frame[
        "context_available"
    ].tolist()
    assert hash_engine_inputs(restored) == hash_engine_inputs(frames)

    available = frame.copy()
    available["context_available"] = True
    assert hash_engine_inputs({"BTC": available}) != hash_engine_inputs(frames)


def test_legacy_frame_roundtrip_materializes_all_available_context():
    restored = deserialize_engine_frames(
        serialize_engine_frames({"BTC": _bars()})
    )

    assert restored["BTC"]["context_available"].tolist() == [True] * len(
        restored["BTC"]
    )


def test_serialization_bytes_are_deterministic_across_mapping_order():
    btc, eth = _bars(), _bars(50, unit="ms")

    first = serialize_engine_frames({"BTC": btc, "ETH": eth})
    second = serialize_engine_frames({"ETH": eth, "BTC": btc})

    assert first == second


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_roundtrip_preserves_each_supported_datetime_storage_unit(unit: str):
    frames = {"SOL": _bars(7, unit=unit)}

    restored = deserialize_engine_frames(serialize_engine_frames(frames))

    assert restored["SOL"].index.unit == unit
    assert restored["SOL"].index.asi8.tolist() == frames["SOL"].index.asi8.tolist()
    assert hash_engine_inputs(restored) == hash_engine_inputs(frames)


def test_tampered_member_fails_checksum_validation():
    entries = _entries(serialize_engine_frames({"BTC": _bars()}))
    member, content = entries[1]
    tampered = [(name, content + b"\n" if name == member else data) for name, data in entries]

    with pytest.raises(ValueError, match="checksum"):
        deserialize_engine_frames(_pack(tampered))


@pytest.mark.parametrize("mutation", ["missing", "extra_traversal", "duplicate"])
def test_missing_extra_or_duplicate_members_fail_closed(mutation: str):
    entries = _entries(serialize_engine_frames({"BTC": _bars()}))
    if mutation == "missing":
        entries = [entry for entry in entries if entry[0] != "frames/000000.csv"]
    elif mutation == "extra_traversal":
        entries.append(("../outside.csv", b"not allowed"))
    else:
        entries.append(next(entry for entry in entries if entry[0] == "frames/000000.csv"))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        payload = _pack(entries)
    with pytest.raises(ValueError):
        deserialize_engine_frames(payload)


def test_malformed_csv_rows_fail_even_when_member_checksum_is_updated():
    entries = _entries(serialize_engine_frames({"BTC": _bars()}))
    manifest = _manifest(entries)
    member = manifest["symbols"][0]["member"]
    content = dict(entries)[member].decode("utf-8")
    lines = content.splitlines()
    cells = lines[1].split(",")
    cells[0] = "not-a-utc-timestamp"
    lines[1] = ",".join(cells)
    corrupted = ("\n".join(lines) + "\n").encode("utf-8")
    manifest["symbols"][0]["sha256"] = hashlib.sha256(corrupted).hexdigest()
    altered = [(name, corrupted if name == member else data) for name, data in entries]
    altered = _replace_manifest(altered, manifest)

    with pytest.raises(ValueError, match="CSV|timestamp"):
        deserialize_engine_frames(_pack(altered))


def test_valid_member_edit_fails_registered_engine_hash_check():
    entries = _entries(serialize_engine_frames({"BTC": _bars()}))
    manifest = _manifest(entries)
    member = manifest["symbols"][0]["member"]
    content = dict(entries)[member].decode("utf-8")
    lines = content.splitlines()
    cells = lines[1].split(",")
    cells[1] = format(float(cells[1]) + 1.0, ".17g")
    lines[1] = ",".join(cells)
    changed = ("\n".join(lines) + "\n").encode("utf-8")
    manifest["symbols"][0]["sha256"] = hashlib.sha256(changed).hexdigest()
    altered = [(name, changed if name == member else data) for name, data in entries]
    altered = _replace_manifest(altered, manifest)

    with pytest.raises(ValueError, match="engine input hash"):
        deserialize_engine_frames(_pack(altered))


@pytest.mark.parametrize("invalid", ["nan", "non_utc", "gap"])
def test_serialization_rejects_frames_outside_engine_input_contract(invalid: str):
    frame = _bars()
    if invalid == "nan":
        frame.loc[frame.index[3], "oi6"] = np.nan
    elif invalid == "non_utc":
        frame.index = frame.index.tz_convert("Europe/Istanbul")
    else:
        frame = frame.drop(frame.index[3])

    with pytest.raises(ValueError):
        serialize_engine_frames({"BTC": frame})
