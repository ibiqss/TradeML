"""Durable pre-run claims for research_registration_v2 experiments.

Receipts live in an isolated v2 namespace. A single atomically replaced
manifest makes each claim durable before the caller starts its trial; an
immutable outcome journal and execution seal bind every claim to its terminal
result. An OS lock serializes writers, enforces the locked budget, and recovers
only recognized atomic-write leftovers after a process crash.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import math
import os
import re
import stat
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from analysis.pipeline_contracts import TrialReceipt


STORE_PARTS = ("analysis", "research_protocol", "trial_receipts_v2")
REGISTRATION_PARTS = ("analysis", "research_protocol", "registrations")
REGISTRATION_NAME = "registration.json"
MANIFEST_NAME = "receipts.json"
OUTCOMES_NAME = "outcomes.json"
SEAL_NAME = "seal.json"
LOCK_NAME = "claims.lock"
STORE_SCHEMA = "trial_receipt_store_v2"
OUTCOME_STORE_SCHEMA = "trial_outcome_store_v1"
OUTCOME_SCHEMA = "trial_outcome_v1"
LEGACY_SEAL_SCHEMA = "trial_receipt_seal_v1"
SEAL_SCHEMA = "trial_receipt_seal_v2"
FIXED_CANDIDATE_EXPERIMENT_MODE = "fixed_candidate_prospective_observation"

_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_EXPERIMENT_ID_RE = re.compile(r"^[a-z0-9_-]{1,100}$")
_STAGING_RE = re.compile(r"^\.(?:receipts|outcomes|seal)\.json\.[0-9a-f]{32}\.tmp$")
_ARTIFACT_STAGING_RE = re.compile(r"^\.artifact\.[0-9a-f]{32}\.tmp$")
_RECEIPT_FIELDS = frozenset(
    {
        "schema_version",
        "experiment_id",
        "registration_hash",
        "trial_id",
        "ordinal",
        "strategy_identity_hash",
        "parameter_hash",
        "candidate_family",
        "evaluated_periods",
        "claimed_at",
        "receipt_hash",
    }
)
_MANIFEST_FIELDS = frozenset(
    {"schema_version", "experiment_id", "registration_hash", "receipts", "manifest_hash"}
)
_LEGACY_SEAL_FIELDS = frozenset(
    {"schema_version", "experiment_id", "registration_hash", "receipts", "seal_hash"}
)
_SEAL_FIELDS = frozenset(
    {"schema_version", "experiment_id", "registration_hash", "receipts", "outcomes", "seal_hash"}
)
_OUTCOME_STORE_FIELDS = frozenset(
    {"schema_version", "experiment_id", "registration_hash", "outcomes", "outcomes_hash"}
)
_OUTCOME_FIELDS = frozenset(
    {
        "schema_version", "trial_id", "receipt_hash", "status", "started_at",
        "finished_at", "result_artifact", "recorded_at", "outcome_hash",
    }
)

_LOCAL_LOCKS: dict[str, threading.Lock] = {}
_LOCAL_LOCKS_GUARD = threading.Lock()


class ArtifactIntegrityError(ValueError):
    """A referenced artifact failed path, file, or digest integrity checks."""


def _assert_json_value(value: Any, label: str = "value") -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} contains a non-finite number")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _assert_json_value(item, f"{label}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{label} object keys must be strings")
            _assert_json_value(item, f"{label}.{key}")
        return
    raise ValueError(f"{label} is not JSON-compatible")


def _canonical_json(value: Any) -> str:
    _assert_json_value(value)
    try:
        return json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("value cannot be encoded as canonical JSON") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _json_copy(value: Any) -> Any:
    return json.loads(_canonical_json(value))


def _nonempty_text(value: Any, label: str, *, maximum: int = 256) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > maximum
        or any(ord(character) < 32 or ord(character) == 127 for character in value)
    ):
        raise ValueError(f"{label} must be a non-empty printable string")
    return value


def _plan_periods(plan: dict[str, Any]) -> tuple[list[dict[str, Any]], tuple[str, ...]]:
    periods = plan.get("evaluated_periods")
    if not isinstance(periods, list) or not periods:
        raise ValueError("registration plan requires non-empty evaluated_periods")
    expected_fields = {"period_id", "start", "end", "previously_seen"}
    period_ids: list[str] = []
    for index, period in enumerate(periods):
        if not isinstance(period, dict) or set(period) != expected_fields:
            raise ValueError(
                f"registration evaluated_periods[{index}] must contain period_id/start/end/previously_seen"
            )
        period_id = _nonempty_text(period.get("period_id"), f"evaluated_periods[{index}].period_id")
        if period_id != period_id.strip():
            raise ValueError(f"evaluated_periods[{index}].period_id must not have outer whitespace")
        for field in ("start", "end"):
            value = _nonempty_text(period.get(field), f"evaluated_periods[{index}].{field}")
            if value != value.strip():
                raise ValueError(f"evaluated_periods[{index}].{field} must not have outer whitespace")
        if type(period.get("previously_seen")) is not bool:
            raise ValueError(f"evaluated_periods[{index}].previously_seen must be a boolean")
        period_ids.append(period_id)
    if len(set(period_ids)) != len(period_ids):
        raise ValueError("registration plan period_id values must be unique")
    return _json_copy(periods), tuple(period_ids)


def _timestamp(value: Any, label: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be an ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{label} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{label} must include a timezone")
    return parsed.astimezone(timezone.utc)


def _registration_context(
    registration: dict[str, Any],
) -> tuple[str, str, int, list[dict[str, Any]], tuple[str, ...], datetime]:
    if not isinstance(registration, dict):
        raise ValueError("registration must be an object")
    if registration.get("schema_version") != "research_registration_v2":
        raise ValueError("research_registration_v2 required")
    plan = registration.get("plan")
    if not isinstance(plan, dict):
        raise ValueError("registration plan must be an object")

    experiment_id = plan.get("experiment_id")
    if not isinstance(experiment_id, str) or not _EXPERIMENT_ID_RE.fullmatch(experiment_id):
        raise ValueError("registration has an invalid experiment_id")
    selection = plan.get("selection")
    if not isinstance(selection, dict):
        raise ValueError("registration plan selection must be an object")
    max_trials = selection.get("max_trials")
    if type(max_trials) is not int or max_trials < 1:
        raise ValueError("registration plan requires a positive integer max_trials")

    registration_hash = registration.get("registration_hash")
    if not isinstance(registration_hash, str) or not _HASH_RE.fullmatch(registration_hash):
        raise ValueError("registration_hash must be a lowercase SHA-256 digest")
    unsigned_registration = {key: value for key, value in registration.items() if key != "registration_hash"}
    if _digest(unsigned_registration) != registration_hash:
        raise ValueError("registration hash mismatch")
    if "plan_hash" in registration and registration["plan_hash"] != _digest(plan):
        raise ValueError("registration plan hash mismatch")
    registered_at = _timestamp(registration.get("registered_at"), "registration registered_at")
    if registered_at > datetime.now(timezone.utc):
        raise ValueError("registration registered_at is in the future")
    plan_periods, period_ids = _plan_periods(plan)
    return experiment_id, registration_hash, max_trials, plan_periods, period_ids, registered_at


def _observation_window(plan: dict[str, Any] | None) -> tuple[datetime, datetime] | None:
    if not isinstance(plan, dict) or plan.get("experiment_mode") != FIXED_CANDIDATE_EXPERIMENT_MODE:
        return None
    contract = plan.get("forward_observation_contract")
    if not isinstance(contract, dict):
        raise ValueError("fixed-candidate forward observation contract is required")
    observation_start = _timestamp(contract.get("observation_start"), "observation_start")
    observation_end = _timestamp(
        contract.get("observation_end_exclusive"), "observation_end_exclusive"
    )
    if observation_start >= observation_end:
        raise ValueError("prospective observation window must have a positive duration")
    return observation_start, observation_end


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("JSON object contains a duplicate key")
        value[key] = item
    return value


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant is not allowed: {value}")


def _read_json_file(path: Path, label: str, *, include_bytes: bool = False) -> Any:
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"{label} cannot be opened safely") from exc
    try:
        info = os.fstat(descriptor)
        if _is_reparse_point(info) or not stat.S_ISREG(info.st_mode) or getattr(info, "st_nlink", 1) != 1:
            raise ValueError(f"{label} is not a regular single-link file")
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            try:
                raw = handle.read()
                value = json.loads(
                    raw.decode("utf-8"),
                    object_pairs_hook=_reject_duplicate_keys,
                    parse_constant=_reject_json_constant,
                )
            except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
                raise ValueError(f"{label} is malformed JSON") from exc
            return (value, raw) if include_bytes else value
    except OSError as exc:
        raise ValueError(f"{label} cannot be read") from exc
    finally:
        os.close(descriptor)


def _read_root_relative_bytes(root_path: Path, parts: tuple[str, ...], label: str) -> bytes:
    """Open a root-relative file through stable directory/file handles."""

    if os.name == "nt":
        import ctypes
        import msvcrt
        import ntpath
        from ctypes import wintypes

        class FileAttributeTagInfo(ctypes.Structure):
            _fields_ = (("FileAttributes", wintypes.DWORD), ("ReparseTag", wintypes.DWORD))

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        create_file = kernel32.CreateFileW
        create_file.argtypes = (
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        )
        create_file.restype = wintypes.HANDLE
        get_info = kernel32.GetFileInformationByHandleEx
        get_info.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
        get_info.restype = wintypes.BOOL
        get_final_path = kernel32.GetFinalPathNameByHandleW
        get_final_path.argtypes = (wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD)
        get_final_path.restype = wintypes.DWORD
        close_handle = kernel32.CloseHandle
        close_handle.argtypes = (wintypes.HANDLE,)
        close_handle.restype = wintypes.BOOL

        path = str(root_path.joinpath(*parts))
        # The final handle path proves where the opened file actually resides,
        # even if an ancestor was swapped for a junction between preflight and
        # open. Sharing only with readers also prevents content replacement
        # while the bytes are being hashed and decoded.
        handle = create_file(
            path,
            0x80000000,  # GENERIC_READ
            0x00000001,  # FILE_SHARE_READ
            None,
            3,  # OPEN_EXISTING
            0x00200000,  # FILE_FLAG_OPEN_REPARSE_POINT
            None,
        )
        invalid_handle = ctypes.c_void_p(-1).value
        if handle == invalid_handle:
            error_code = ctypes.get_last_error()
            if error_code in {2, 3}:  # ERROR_FILE_NOT_FOUND / ERROR_PATH_NOT_FOUND
                raise FileNotFoundError(error_code, f"{label} does not exist", path)
            raise ValueError(f"{label} cannot be opened safely")
        descriptor: int | None = None
        try:
            attributes = FileAttributeTagInfo()
            if not get_info(handle, 9, ctypes.byref(attributes), ctypes.sizeof(attributes)):
                raise ValueError(f"{label} metadata cannot be checked safely")
            if attributes.FileAttributes & 0x400:  # FILE_ATTRIBUTE_REPARSE_POINT
                raise ValueError(f"{label} is a reparse point")

            final_buffer = ctypes.create_unicode_buffer(32768)
            final_length = get_final_path(handle, final_buffer, len(final_buffer), 0)
            if not final_length or final_length >= len(final_buffer):
                raise ValueError(f"{label} final path cannot be verified")

            def normalize_windows_path(value: str) -> str:
                if value.startswith("\\\\?\\UNC\\"):
                    value = "\\\\" + value[8:]
                elif value.startswith("\\\\?\\"):
                    value = value[4:]
                return ntpath.normcase(ntpath.normpath(value))

            expected_path = normalize_windows_path(path)
            opened_path = normalize_windows_path(final_buffer.value)
            if opened_path != expected_path:
                raise ValueError(f"{label} path changed or escapes root")

            descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
            handle = None  # ownership moved to the file descriptor
            info = os.fstat(descriptor)
            if (
                _is_reparse_point(info)
                or not stat.S_ISREG(info.st_mode)
                or getattr(info, "st_nlink", 1) != 1
            ):
                raise ValueError(f"{label} is not a regular single-link file")
            with os.fdopen(descriptor, "rb") as stream:
                descriptor = None
                return stream.read()
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise ValueError(f"{label} cannot be opened or read safely") from exc
        finally:
            if descriptor is not None:
                os.close(descriptor)
            if handle is not None:
                close_handle(handle)

    if (
        not hasattr(os, "O_NOFOLLOW")
        or not hasattr(os, "O_DIRECTORY")
        or os.open not in getattr(os, "supports_dir_fd", set())
    ):
        raise ValueError(f"{label} cannot be opened safely on this platform")
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    file_flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    directory_fd: int | None = None
    file_fd: int | None = None
    try:
        directory_fd = os.open(root_path, directory_flags)
        for component in parts[:-1]:
            next_fd = os.open(component, directory_flags, dir_fd=directory_fd)
            info = os.fstat(next_fd)
            if _is_reparse_point(info) or not stat.S_ISDIR(info.st_mode):
                os.close(next_fd)
                raise ValueError(f"{label} has an unsafe directory component")
            os.close(directory_fd)
            directory_fd = next_fd
        file_fd = os.open(parts[-1], file_flags, dir_fd=directory_fd)
        info = os.fstat(file_fd)
        if (
            _is_reparse_point(info)
            or not stat.S_ISREG(info.st_mode)
            or getattr(info, "st_nlink", 1) != 1
        ):
            raise ValueError(f"{label} is not a regular single-link file")
        with os.fdopen(file_fd, "rb") as stream:
            file_fd = None
            return stream.read()
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError(f"{label} cannot be opened or read safely") from exc
    finally:
        if file_fd is not None:
            os.close(file_fd)
        if directory_fd is not None:
            os.close(directory_fd)


def _canonical_artifact_parts(relative_path: str) -> tuple[str, ...]:
    """Return path components for a portable, canonical root-relative path."""

    if (
        not isinstance(relative_path, str)
        or not relative_path
        or relative_path.startswith("/")
        or "\\" in relative_path
        or ":" in relative_path
    ):
        raise ValueError("artifact path must be a canonical root-relative path")
    parts = tuple(relative_path.split("/"))
    if any(not part or part in {".", ".."} for part in parts):
        raise ValueError("artifact path must be a canonical root-relative path")
    for part in parts:
        if (
            any(ord(character) < 32 or character in '<>"|?*' for character in part)
            or part.endswith((".", " "))
            or part.split(".", 1)[0].upper() in {
                "CON", "PRN", "AUX", "NUL",
                *(f"COM{number}" for number in range(1, 10)),
                *(f"LPT{number}" for number in range(1, 10)),
            }
        ):
            raise ValueError("artifact path contains a non-canonical component")
    try:
        relative_path.encode("utf-16-le")
    except UnicodeEncodeError as exc:
        raise ValueError("artifact path contains invalid Unicode") from exc
    return parts


def _windows_handle_api():
    """Load the native relative-handle operations used by the Windows writer."""

    import ctypes
    from ctypes import wintypes

    class UnicodeString(ctypes.Structure):
        _fields_ = (
            ("Length", wintypes.USHORT),
            ("MaximumLength", wintypes.USHORT),
            ("Buffer", wintypes.LPWSTR),
        )

    class ObjectAttributes(ctypes.Structure):
        _fields_ = (
            ("Length", wintypes.ULONG),
            ("RootDirectory", wintypes.HANDLE),
            ("ObjectName", ctypes.POINTER(UnicodeString)),
            ("Attributes", wintypes.ULONG),
            ("SecurityDescriptor", wintypes.LPVOID),
            ("SecurityQualityOfService", wintypes.LPVOID),
        )

    class IoStatusUnion(ctypes.Union):
        _fields_ = (("Status", wintypes.LONG), ("Pointer", wintypes.LPVOID))

    class IoStatusBlock(ctypes.Structure):
        _fields_ = (("Status", IoStatusUnion), ("Information", ctypes.c_size_t))

    class FileAttributeTagInfo(ctypes.Structure):
        _fields_ = (("FileAttributes", wintypes.DWORD), ("ReparseTag", wintypes.DWORD))

    class FileRenameInfo(ctypes.Structure):
        _fields_ = (
            ("ReplaceIfExists", wintypes.BOOLEAN),
            ("RootDirectory", wintypes.HANDLE),
            ("FileNameLength", wintypes.DWORD),
            ("FileName", wintypes.WCHAR * 1),
        )

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create_file = kernel32.CreateFileW
    create_file.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    )
    create_file.restype = wintypes.HANDLE
    get_info = kernel32.GetFileInformationByHandleEx
    get_info.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    get_info.restype = wintypes.BOOL
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = (wintypes.HANDLE,)
    close_handle.restype = wintypes.BOOL
    flush_file = kernel32.FlushFileBuffers
    flush_file.argtypes = (wintypes.HANDLE,)
    flush_file.restype = wintypes.BOOL
    write_file = kernel32.WriteFile
    write_file.argtypes = (
        wintypes.HANDLE, wintypes.LPCVOID, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID,
    )
    write_file.restype = wintypes.BOOL

    ntdll = ctypes.WinDLL("ntdll")
    nt_create_file = ntdll.NtCreateFile
    nt_create_file.argtypes = (
        ctypes.POINTER(wintypes.HANDLE), wintypes.ULONG,
        ctypes.POINTER(ObjectAttributes), ctypes.POINTER(IoStatusBlock),
        ctypes.POINTER(ctypes.c_longlong), wintypes.ULONG, wintypes.ULONG,
        wintypes.ULONG, wintypes.ULONG, wintypes.LPVOID, wintypes.ULONG,
    )
    nt_create_file.restype = wintypes.LONG
    nt_set_info = ntdll.NtSetInformationFile
    nt_set_info.argtypes = (
        wintypes.HANDLE, ctypes.POINTER(IoStatusBlock), wintypes.LPVOID,
        wintypes.ULONG, wintypes.ULONG,
    )
    nt_set_info.restype = wintypes.LONG
    status_to_error = ntdll.RtlNtStatusToDosError
    status_to_error.argtypes = (wintypes.ULONG,)
    status_to_error.restype = wintypes.ULONG

    return {
        "ctypes": ctypes,
        "wintypes": wintypes,
        "UnicodeString": UnicodeString,
        "ObjectAttributes": ObjectAttributes,
        "IoStatusBlock": IoStatusBlock,
        "FileAttributeTagInfo": FileAttributeTagInfo,
        "FileRenameInfo": FileRenameInfo,
        "create_file": create_file,
        "get_info": get_info,
        "close_handle": close_handle,
        "flush_file": flush_file,
        "write_file": write_file,
        "nt_create_file": nt_create_file,
        "nt_set_info": nt_set_info,
        "status_to_error": status_to_error,
    }


def _windows_check_handle(handle: Any, label: str, *, directory: bool) -> None:
    api = _windows_handle_api()
    ctypes = api["ctypes"]
    attributes = api["FileAttributeTagInfo"]()
    if not api["get_info"](handle, 9, ctypes.byref(attributes), ctypes.sizeof(attributes)):
        raise ValueError(f"{label} metadata cannot be checked safely")
    if attributes.FileAttributes & 0x400:  # FILE_ATTRIBUTE_REPARSE_POINT
        raise ValueError(f"{label} contains a reparse point")
    is_directory = bool(attributes.FileAttributes & 0x10)  # FILE_ATTRIBUTE_DIRECTORY
    if is_directory != directory:
        raise ValueError(f"{label} has an unexpected file type")


def _windows_nt_failure(status: int, label: str) -> None:
    api = _windows_handle_api()
    code = int(api["status_to_error"](status & 0xFFFFFFFF))
    if (status & 0xFFFFFFFF) == 0xC0000035:  # STATUS_OBJECT_NAME_COLLISION
        raise FileExistsError(code, f"{label} already exists")
    raise OSError(code, f"{label} could not be opened or published safely")


def _windows_open_relative(
    parent_handle: Any,
    component: str,
    *,
    directory: bool,
    disposition: int,
) -> Any:
    api = _windows_handle_api()
    ctypes = api["ctypes"]
    wintypes = api["wintypes"]
    name_buffer = ctypes.create_unicode_buffer(component)
    name = api["UnicodeString"](
        len(component.encode("utf-16-le")),
        len(component.encode("utf-16-le")) + ctypes.sizeof(wintypes.WCHAR),
        ctypes.cast(name_buffer, wintypes.LPWSTR),
    )
    attributes = api["ObjectAttributes"]()
    attributes.Length = ctypes.sizeof(attributes)
    attributes.RootDirectory = parent_handle
    attributes.ObjectName = ctypes.pointer(name)
    attributes.Attributes = 0x40  # OBJ_CASE_INSENSITIVE
    io_status = api["IoStatusBlock"]()
    handle = wintypes.HANDLE()
    if directory:
        access = 0x20 | 0x80 | 0x100000  # FILE_TRAVERSE | READ_ATTRIBUTES | SYNCHRONIZE
        options = 0x1 | 0x20 | 0x00200000  # DIRECTORY | SYNCHRONOUS | OPEN_REPARSE_POINT
        file_attributes = 0x10  # FILE_ATTRIBUTE_DIRECTORY
    else:
        access = 0x2 | 0x80 | 0x10000 | 0x100000  # WRITE_DATA | READ_ATTRIBUTES | DELETE | SYNCHRONIZE
        options = 0x40 | 0x20 | 0x00200000  # NON_DIRECTORY | SYNCHRONOUS | OPEN_REPARSE_POINT
        file_attributes = 0x80  # FILE_ATTRIBUTE_NORMAL
    status = int(
        api["nt_create_file"](
            ctypes.byref(handle), access, ctypes.byref(attributes), ctypes.byref(io_status),
            None, file_attributes, 0x3 if directory else 0x1, disposition, options, None, 0,
        )
    )
    if status < 0:
        _windows_nt_failure(status, "root-relative artifact component")
    try:
        _windows_check_handle(
            handle,
            "artifact directory component" if directory else "artifact staging file",
            directory=directory,
        )
    except BaseException:
        api["close_handle"](handle)
        raise
    return handle


def _open_root_relative_parent(
    root_path: Path,
    parent_parts: tuple[str, ...],
    *,
    create: bool = True,
) -> Any:
    """Securely create/open parents and retain the complete verified handle chain."""

    if os.name == "nt":
        api = _windows_handle_api()
        ctypes = api["ctypes"]
        invalid_handle = ctypes.c_void_p(-1).value
        root_handle = api["create_file"](
            str(root_path), 0x20 | 0x80 | 0x100000, 0x3, None, 3,
            0x02000000 | 0x00200000, None,
        )
        if root_handle == invalid_handle:
            raise ValueError("artifact root cannot be opened safely")
        chain = [root_handle]
        try:
            _windows_check_handle(root_handle, "artifact root", directory=True)
            for component in parent_parts:
                next_handle = _windows_open_relative(
                    chain[-1],
                    component,
                    directory=True,
                    disposition=3 if create else 1,  # FILE_OPEN_IF / FILE_OPEN
                )
                chain.append(next_handle)
            return chain
        except BaseException:
            for handle in reversed(chain):
                api["close_handle"](handle)
            raise

    required = (os.open, os.link, os.unlink, os.mkdir)
    if (
        not hasattr(os, "O_NOFOLLOW")
        or not hasattr(os, "O_DIRECTORY")
        or any(operation not in getattr(os, "supports_dir_fd", set()) for operation in required)
    ):
        raise ValueError("root-relative artifact publication is not supported safely on this platform")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    chain = [os.open(root_path, flags)]
    try:
        info = os.fstat(chain[0])
        if _is_reparse_point(info) or not stat.S_ISDIR(info.st_mode):
            raise ValueError("artifact root is not a plain directory")
        for component in parent_parts:
            try:
                next_fd = os.open(component, flags, dir_fd=chain[-1])
            except FileNotFoundError:
                if not create:
                    raise
                try:
                    os.mkdir(component, 0o700, dir_fd=chain[-1])
                except FileExistsError:
                    pass
                next_fd = os.open(component, flags, dir_fd=chain[-1])
            info = os.fstat(next_fd)
            if _is_reparse_point(info) or not stat.S_ISDIR(info.st_mode):
                os.close(next_fd)
                raise ValueError("artifact path contains an unsafe directory component")
            chain.append(next_fd)
        return chain
    except BaseException:
        for descriptor in reversed(chain):
            os.close(descriptor)
        raise


def _windows_publish_at_directory(parent_handle: Any, leaf: str, payload: bytes) -> None:
    api = _windows_handle_api()
    ctypes = api["ctypes"]
    wintypes = api["wintypes"]
    temporary = f".artifact.{uuid.uuid4().hex}.tmp"
    handle = _windows_open_relative(parent_handle, temporary, directory=False, disposition=2)
    renamed = False
    try:
        offset = 0
        while offset < len(payload):
            chunk = payload[offset:offset + 1024 * 1024]
            buffer = ctypes.create_string_buffer(chunk, len(chunk))
            written = wintypes.DWORD()
            if not api["write_file"](handle, buffer, len(chunk), ctypes.byref(written), None):
                raise ctypes.WinError(ctypes.get_last_error())
            if written.value == 0:
                raise OSError("short write while publishing artifact")
            offset += written.value
        if not api["flush_file"](handle):
            raise ctypes.WinError(ctypes.get_last_error())

        name_bytes = leaf.encode("utf-16-le")
        rename_info_type = api["FileRenameInfo"]
        rename_info = rename_info_type()
        rename_info.ReplaceIfExists = 0
        rename_info.RootDirectory = parent_handle
        rename_info.FileNameLength = len(name_bytes)
        name_offset = rename_info_type.FileName.offset
        raw_info = ctypes.create_string_buffer(name_offset + len(name_bytes))
        ctypes.memmove(ctypes.addressof(raw_info), ctypes.addressof(rename_info), name_offset)
        ctypes.memmove(ctypes.addressof(raw_info) + name_offset, name_bytes, len(name_bytes))
        io_status = api["IoStatusBlock"]()
        status = int(api["nt_set_info"](handle, ctypes.byref(io_status), raw_info, len(raw_info), 10))
        if status < 0:
            _windows_nt_failure(status, "artifact target")
        renamed = True
    finally:
        if not renamed:
            delete_flag = wintypes.BOOLEAN(1)
            io_status = api["IoStatusBlock"]()
            api["nt_set_info"](handle, ctypes.byref(io_status), ctypes.byref(delete_flag), ctypes.sizeof(delete_flag), 13)
        api["close_handle"](handle)


def _read_fd_for_payload(descriptor: int, expected_size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = expected_size + 1
    while remaining:
        chunk = os.read(descriptor, min(1024 * 1024, remaining))
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _recover_linked_artifact_staging(directory_fd: int, leaf: str, payload: bytes) -> bool:
    """Remove verified crash leftovers for an existing matching artifact."""

    try:
        target_info = os.stat(leaf, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False

    if _is_reparse_point(target_info) or not stat.S_ISREG(target_info.st_mode):
        return True

    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    try:
        target_fd = os.open(leaf, flags, dir_fd=directory_fd)
    except OSError:
        return True
    try:
        opened_target = os.fstat(target_fd)
        if (
            _is_reparse_point(opened_target)
            or not stat.S_ISREG(opened_target.st_mode)
            or (opened_target.st_dev, opened_target.st_ino)
            != (target_info.st_dev, target_info.st_ino)
            or opened_target.st_size != len(payload)
            or _read_fd_for_payload(target_fd, len(payload)) != payload
        ):
            return True
        target_identity = (opened_target.st_dev, opened_target.st_ino)
    finally:
        os.close(target_fd)

    removed = False
    for name in os.listdir(directory_fd):
        if _ARTIFACT_STAGING_RE.fullmatch(name) is None:
            continue
        try:
            entry_info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except FileNotFoundError:
            continue
        if (
            _is_reparse_point(entry_info)
            or not stat.S_ISREG(entry_info.st_mode)
            or (entry_info.st_dev, entry_info.st_ino) != target_identity
            or entry_info.st_size != len(payload)
        ):
            continue
        try:
            entry_fd = os.open(name, flags, dir_fd=directory_fd)
        except OSError:
            continue
        try:
            opened_entry = os.fstat(entry_fd)
            if (
                _is_reparse_point(opened_entry)
                or not stat.S_ISREG(opened_entry.st_mode)
                or (opened_entry.st_dev, opened_entry.st_ino) != target_identity
                or opened_entry.st_size != len(payload)
                or _read_fd_for_payload(entry_fd, len(payload)) != payload
            ):
                continue
        finally:
            os.close(entry_fd)

        try:
            current_info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except FileNotFoundError:
            continue
        if (
            _is_reparse_point(current_info)
            or not stat.S_ISREG(current_info.st_mode)
            or (current_info.st_dev, current_info.st_ino) != target_identity
        ):
            continue
        os.unlink(name, dir_fd=directory_fd)
        removed = True

    if removed:
        os.fsync(directory_fd)
    return True


def recover_root_relative_artifact_publication(
    root: os.PathLike[str] | str,
    relative_path: str,
) -> bool:
    """Repair a POSIX link+unlink crash before a caller reads its immutable target.

    Recovery removes only a recognized staging hard link proven to identify the
    same regular-file inode and bytes as the requested target. It never creates
    directories, writes/replaces the target, or follows a redirect.
    """

    parts = _canonical_artifact_parts(relative_path)
    if any(part.lower().startswith(".env") or part.lower() == ".ssh" for part in parts):
        raise ValueError("artifact path cannot reference a secret path")
    if os.name == "nt":
        # Windows publication is an atomic handle-relative rename, so there is
        # no linked temporary name to reconcile.
        return False

    root_path = _root_directory(root)
    try:
        parent_chain = _open_root_relative_parent(root_path, parts[:-1], create=False)
    except FileNotFoundError:
        return False
    directory_fd = parent_chain[-1]
    try:
        try:
            target_info = os.stat(parts[-1], dir_fd=directory_fd, follow_symlinks=False)
        except FileNotFoundError:
            return False
        if (
            _is_reparse_point(target_info)
            or not stat.S_ISREG(target_info.st_mode)
            or getattr(target_info, "st_nlink", 1) < 2
        ):
            return False

        descriptor = os.open(
            parts[-1],
            os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0),
            dir_fd=directory_fd,
        )
        try:
            opened = os.fstat(descriptor)
            if (
                _is_reparse_point(opened)
                or not stat.S_ISREG(opened.st_mode)
                or (opened.st_dev, opened.st_ino) != (target_info.st_dev, target_info.st_ino)
            ):
                raise ArtifactIntegrityError("artifact target changed during publication recovery")
            payload = _read_fd_for_payload(descriptor, opened.st_size)
        finally:
            os.close(descriptor)

        _recover_linked_artifact_staging(directory_fd, parts[-1], payload)
        after = os.stat(parts[-1], dir_fd=directory_fd, follow_symlinks=False)
        if (
            _is_reparse_point(after)
            or not stat.S_ISREG(after.st_mode)
            or (after.st_dev, after.st_ino) != (target_info.st_dev, target_info.st_ino)
        ):
            raise ArtifactIntegrityError("artifact target changed during publication recovery")
        return getattr(after, "st_nlink", 1) == 1
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise ArtifactIntegrityError("artifact publication recovery failed integrity checks") from exc
    finally:
        for descriptor in reversed(parent_chain):
            os.close(descriptor)


def _publish_at_verified_directory(parent: Any, leaf: str, payload: bytes) -> None:
    """Publish complete bytes by a no-replace operation relative to a verified parent handle."""

    if os.name == "nt":
        _windows_publish_at_directory(parent[-1], leaf, payload)
        return

    temporary = f".artifact.{uuid.uuid4().hex}.tmp"
    directory_fd = parent[-1]
    if _recover_linked_artifact_staging(directory_fd, leaf, payload):
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), leaf)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    descriptor: int | None = None
    try:
        descriptor = os.open(temporary, flags, 0o600, dir_fd=directory_fd)
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("short write while publishing artifact")
            view = view[written:]
        os.fsync(descriptor)
        os.link(temporary, leaf, src_dir_fd=directory_fd, dst_dir_fd=directory_fd, follow_symlinks=False)
        os.unlink(temporary, dir_fd=directory_fd)
        os.fsync(directory_fd)
    finally:
        if descriptor is not None:
            os.close(descriptor)
        try:
            os.unlink(temporary, dir_fd=parent[-1])
        except FileNotFoundError:
            pass


def publish_root_relative_artifact(
    root: os.PathLike[str] | str,
    relative_path: str,
    payload: bytes,
) -> dict[str, str]:
    """Durably publish immutable bytes beneath root without replacing an entry.

    Missing parent directories are created relative to verified directory
    handles. The returned reference is read back through the canonical path;
    an existing target raises ``FileExistsError``.
    """

    parts = _canonical_artifact_parts(relative_path)
    if any(part.lower().startswith(".env") or part.lower() == ".ssh" for part in parts):
        raise ValueError("artifact path cannot reference a secret path")
    if not isinstance(payload, bytes):
        raise TypeError("artifact payload must be bytes")
    root_path = _root_directory(root)
    parent_chain = _open_root_relative_parent(root_path, parts[:-1])
    try:
        _publish_at_verified_directory(parent_chain, parts[-1], payload)
        reference, published_bytes = read_root_relative_artifact(root_path, relative_path)
        if published_bytes != payload:
            raise ValueError("published artifact does not match the requested bytes")
    finally:
        if os.name == "nt":
            close_handle = _windows_handle_api()["close_handle"]
            for handle in reversed(parent_chain):
                close_handle(handle)
        else:
            for descriptor in reversed(parent_chain):
                os.close(descriptor)
    return reference


def _load_canonical_registration(
    root: os.PathLike[str] | str,
    registration: dict[str, Any],
) -> tuple[dict[str, Any], tuple[str, str, int, list[dict[str, Any]], tuple[str, ...], datetime]]:
    # Detach from caller-owned mutable data before locating or trusting it.
    supplied = _json_copy(registration)
    context = _registration_context(supplied)
    experiment_id = context[0]
    root_path = _root_directory(root)
    directory = _directory_under_root(
        root_path,
        (*REGISTRATION_PARTS, experiment_id),
        create=False,
    )
    if directory is None:
        raise ValueError("canonical registration is missing")
    path = directory / REGISTRATION_NAME
    if _regular_file_info(path, allow_missing=True) is None:
        raise ValueError("canonical registration is missing")
    canonical = _read_json_file(path, "canonical registration")
    if not isinstance(canonical, dict):
        raise ValueError("canonical registration must be an object")
    canonical_context = _registration_context(canonical)
    if _canonical_json(canonical) != _canonical_json(supplied):
        raise ValueError("registration does not match canonical registration")
    if canonical_context[:3] != context[:3] or canonical_context[4:] != context[4:]:
        raise ValueError("registration does not match canonical registration")
    return canonical, canonical_context


def _is_reparse_point(info: os.stat_result) -> bool:
    if stat.S_ISLNK(info.st_mode):
        return True
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return os.name == "nt" and bool(getattr(info, "st_file_attributes", 0) & reparse_flag)


def _lstat(path: Path) -> os.stat_result | None:
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def _check_plain_directory(path: Path, *, create: bool) -> bool:
    info = _lstat(path)
    if info is None:
        if not create:
            return False
        try:
            path.mkdir()
        except FileExistsError:
            pass
        info = _lstat(path)
        if info is None:
            raise ValueError(f"store directory disappeared while creating it: {path.name}")
    if _is_reparse_point(info):
        raise ValueError(f"symlink or reparse point is not allowed: {path.name}")
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"receipt store component is not a directory: {path.name}")
    return True


def _root_directory(root: os.PathLike[str] | str) -> Path:
    root_path = Path(root).absolute()
    root_info = _lstat(root_path)
    if root_info is None or _is_reparse_point(root_info) or not stat.S_ISDIR(root_info.st_mode):
        raise ValueError("root must be an existing, non-symlink directory")
    try:
        root_path = root_path.resolve(strict=True)
    except OSError as exc:
        raise ValueError("root cannot be resolved") from exc
    return root_path


def _directory_under_root(
    root_path: Path,
    components: tuple[str, ...],
    *,
    create: bool,
) -> Path | None:
    current = root_path
    for component in components:
        current = current / component
        if not _check_plain_directory(current, create=create):
            return None
        try:
            resolved = current.resolve(strict=True)
            resolved.relative_to(root_path)
        except (OSError, ValueError) as exc:
            raise ValueError("receipt store path escapes root") from exc
        current = resolved
    return current


def _store_directory(root: os.PathLike[str] | str, experiment_id: str, *, create: bool) -> Path | None:
    return _directory_under_root(
        _root_directory(root),
        (*STORE_PARTS, experiment_id),
        create=create,
    )


def _regular_file_info(path: Path, *, allow_missing: bool) -> os.stat_result | None:
    info = _lstat(path)
    if info is None:
        if allow_missing:
            return None
        raise ValueError(f"required receipt store file is missing: {path.name}")
    if _is_reparse_point(info):
        raise ValueError(f"symlink or reparse point is not allowed: {path.name}")
    if not stat.S_ISREG(info.st_mode) or getattr(info, "st_nlink", 1) != 1:
        raise ValueError(f"receipt store entry is not a regular single-link file: {path.name}")
    return info


def _root_verified_bytes(
    root_path: Path,
    reference: Any,
    *,
    label: str,
) -> tuple[Path, bytes]:
    """Read exact hash-bound bytes through a root-contained stable handle."""
    if not isinstance(reference, dict) or set(reference) != {"path", "sha256"}:
        raise ValueError(f"{label} requires exactly path and sha256")
    relative = reference.get("path")
    expected_hash = reference.get("sha256")
    if (
        not isinstance(relative, str)
        or not relative
        or not isinstance(expected_hash, str)
        or not _HASH_RE.fullmatch(expected_hash)
    ):
        raise ValueError(f"{label} reference is malformed")
    try:
        root_path = _root_directory(root_path)
        if "\\" in relative or relative.startswith("/") or ":" in relative.split("/", 1)[0]:
            raise ArtifactIntegrityError(f"{label} path is not root-relative")
        parts = tuple(relative.split("/"))
        if not parts or any(part in {"", ".", ".."} for part in parts):
            raise ArtifactIntegrityError(f"{label} path is not root-relative")
        if any(part.lower().startswith(".env") or part.lower() == ".ssh" for part in parts):
            raise ArtifactIntegrityError(f"{label} cannot reference a secret path")

        current = root_path
        for part in parts[:-1]:
            current = current / part
            info = _lstat(current)
            if info is None or _is_reparse_point(info) or not stat.S_ISDIR(info.st_mode):
                raise ArtifactIntegrityError(f"{label} path has a missing or unsafe directory component")
            current.resolve(strict=True).relative_to(root_path)

        path = current / parts[-1]
        _regular_file_info(path, allow_missing=False)
        path.resolve(strict=True).relative_to(root_path)
        raw = _read_root_relative_bytes(root_path, parts, label)
        if hashlib.sha256(raw).hexdigest() != expected_hash:
            raise ArtifactIntegrityError(f"{label} SHA-256 mismatch")
        return path, raw
    except ArtifactIntegrityError:
        raise
    except ValueError as exc:
        raise ArtifactIntegrityError(str(exc)) from exc
    except (OSError, RuntimeError) as exc:
        raise ArtifactIntegrityError(f"{label} path or bytes failed integrity verification") from exc


def read_root_relative_artifact(
    root: os.PathLike[str] | str,
    relative_path: str,
) -> tuple[dict[str, str], bytes]:
    """Read a canonical, non-secret root-relative artifact and hash its exact bytes."""

    parts = _canonical_artifact_parts(relative_path)
    if any(part.lower().startswith(".env") or part.lower() == ".ssh" for part in parts):
        raise ValueError("artifact path cannot reference a secret path")
    root_path = _root_directory(root)
    current = root_path
    for part in parts[:-1]:
        current = current / part
        info = _lstat(current)
        if info is None:
            raise FileNotFoundError(errno.ENOENT, "artifact does not exist", str(current))
        if _is_reparse_point(info) or not stat.S_ISDIR(info.st_mode):
            raise ValueError("artifact path contains an unsafe directory component")
        try:
            current.resolve(strict=True).relative_to(root_path)
        except (OSError, ValueError) as exc:
            raise ValueError("artifact path escapes root") from exc
    leaf_path = current / parts[-1]
    leaf_info = _lstat(leaf_path)
    if leaf_info is None:
        raise FileNotFoundError(errno.ENOENT, "artifact does not exist", str(leaf_path))
    if (
        _is_reparse_point(leaf_info)
        or not stat.S_ISREG(leaf_info.st_mode)
        or getattr(leaf_info, "st_nlink", 1) != 1
    ):
        raise ValueError("artifact is not a regular single-link file")
    try:
        leaf_path.resolve(strict=True).relative_to(root_path)
    except (OSError, ValueError) as exc:
        raise ValueError("artifact path escapes root") from exc
    raw = _read_root_relative_bytes(root_path, parts, "root-relative artifact")
    reference = {"path": relative_path, "sha256": hashlib.sha256(raw).hexdigest()}
    return reference, raw


def _root_json_artifact(
    root_path: Path,
    reference: Any,
    *,
    label: str,
) -> tuple[Path, dict[str, Any]]:
    """Read a hash-bound JSON artifact without following path reparse points."""

    path, raw = _root_verified_bytes(root_path, reference, label=label)
    try:
        payload = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ValueError(f"{label} is malformed JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    return path, payload


def _local_lock_for(path: Path) -> threading.Lock:
    key = os.path.normcase(str(path))
    with _LOCAL_LOCKS_GUARD:
        lock = _LOCAL_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _LOCAL_LOCKS[key] = lock
        return lock


def _lock_fd(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        deadline = time.monotonic() + 30.0
        while True:
            os.lseek(fd, 0, os.SEEK_SET)
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                return
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise ValueError("timed out waiting for the trial claim lock") from exc
                time.sleep(0.025)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX)


def _unlock_fd(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)


@contextlib.contextmanager
def _store_lock(
    directory: Path,
    *,
    create: bool = True,
    recover_staging: bool = False,
) -> Iterator[None]:
    lock_path = directory / LOCK_NAME
    local_lock = _local_lock_for(lock_path)
    local_lock.acquire()
    descriptor: int | None = None
    locked = False
    try:
        lock_info = _regular_file_info(lock_path, allow_missing=True)
        if lock_info is None and not create:
            raise ValueError("trial receipts have not been sealed")
        flags = os.O_RDWR | getattr(os, "O_BINARY", 0)
        if create:
            flags |= os.O_CREAT
        flags |= getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(lock_path, flags, 0o600)
        info = os.fstat(descriptor)
        if _is_reparse_point(info) or not stat.S_ISREG(info.st_mode) or getattr(info, "st_nlink", 1) != 1:
            raise ValueError("claim lock is not a regular single-link file")

        # Windows byte-range locks require the locked byte to exist. Concurrent
        # initializers write the same byte before acquiring the OS lock.
        if info.st_size == 0:
            if not create:
                raise ValueError("claim lock file is malformed")
            os.lseek(descriptor, 0, os.SEEK_SET)
            os.write(descriptor, b"\0")
            os.fsync(descriptor)
        _lock_fd(descriptor)
        locked = True
        os.lseek(descriptor, 0, os.SEEK_SET)
        if os.fstat(descriptor).st_size != 1 or os.read(descriptor, 1) != b"\0":
            raise ValueError("claim lock file is malformed")
        _regular_file_info(lock_path, allow_missing=False)
        if recover_staging:
            _recover_orphan_staging(directory)
        yield
    finally:
        if descriptor is not None:
            try:
                if locked:
                    _unlock_fd(descriptor)
            finally:
                os.close(descriptor)
        local_lock.release()


@contextlib.contextmanager
def trial_dispatch_lock(
    root: os.PathLike[str] | str,
    registration: dict[str, Any],
    trial_id: str,
) -> Iterator[None]:
    """Serialize one runner trial without nesting the receipt-store lock."""

    experiment_id = _registration_context(_json_copy(registration))[0]
    trial_id = _nonempty_text(trial_id, "trial_id")
    trial_digest = hashlib.sha256(trial_id.encode("utf-8")).hexdigest()
    root_path = _root_directory(root)
    directory = _directory_under_root(
        root_path,
        (
            "analysis",
            "research_protocol",
            "trial_dispatch_locks",
            experiment_id,
            trial_digest,
        ),
        create=True,
    )
    if directory is None:
        raise ValueError("trial dispatch lock directory could not be created")
    with _store_lock(directory):
        yield


def _check_store_entries(directory: Path) -> None:
    allowed = {LOCK_NAME, MANIFEST_NAME, OUTCOMES_NAME, SEAL_NAME}
    try:
        entries = list(os.scandir(directory))
    except OSError as exc:
        raise ValueError("receipt store directory is not readable") from exc
    for entry in entries:
        path = directory / entry.name
        info = _lstat(path)
        if info is None:
            raise ValueError("receipt store changed during inspection")
        if _is_reparse_point(info):
            raise ValueError(f"symlink or reparse point is not allowed: {entry.name}")
        if entry.name not in allowed and _STAGING_RE.fullmatch(entry.name) is None:
            raise ValueError(f"unexpected file in receipt store: {entry.name}")
        _regular_file_info(path, allow_missing=False)


def _recover_orphan_staging(directory: Path) -> None:
    """Remove recognized atomic-write leftovers after a process crash."""

    try:
        entries = list(os.scandir(directory))
    except OSError as exc:
        raise ValueError("receipt store directory is not readable") from exc
    for entry in entries:
        if _STAGING_RE.fullmatch(entry.name) is None:
            continue
        path = directory / entry.name
        info = _regular_file_info(path, allow_missing=False)
        if info is None:
            raise ValueError("receipt staging file disappeared during recovery")
        try:
            path.unlink()
        except OSError as exc:
            raise ValueError("orphan receipt staging file could not be recovered") from exc


def _validate_timestamp(value: Any) -> datetime:
    return _timestamp(value, "receipt claimed_at")


def _validate_receipt(
    receipt: Any,
    *,
    experiment_id: str,
    registration_hash: str,
    registered_at: datetime,
    expected_period_ids: tuple[str, ...],
    observation_start: datetime | None = None,
) -> dict[str, Any]:
    if not isinstance(receipt, dict) or set(receipt) != _RECEIPT_FIELDS:
        raise ValueError("malformed trial receipt fields")
    if receipt.get("experiment_id") != experiment_id:
        raise ValueError("trial receipt experiment identity mismatch")
    if receipt.get("registration_hash") != registration_hash:
        raise ValueError("trial receipt registration identity mismatch")
    periods = receipt.get("evaluated_periods")
    if (
        not isinstance(periods, list)
        or not periods
        or any(not isinstance(item, str) or not item.strip() for item in periods)
        or len(set(periods)) != len(periods)
    ):
        raise ValueError("evaluated_periods must be a non-empty list of unique period_id strings")
    if tuple(periods) != expected_period_ids:
        raise ValueError("trial receipt period_ids do not match the registered plan")
    claimed_at = _validate_timestamp(receipt.get("claimed_at"))
    if claimed_at < registered_at:
        raise ValueError("trial receipt claimed_at precedes registration registered_at")
    if observation_start is not None and claimed_at >= observation_start:
        raise ValueError("fixed-candidate trial receipt must be claimed before observation_start")
    try:
        contract_receipt = TrialReceipt.from_dict(receipt)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid trial receipt contract: {exc}") from exc
    canonical_receipt = contract_receipt.to_dict()
    if canonical_receipt != receipt:
        raise ValueError("trial receipt is not in canonical contract form")
    return canonical_receipt


def _validate_receipts(
    receipts: Any,
    *,
    experiment_id: str,
    registration_hash: str,
    registered_at: datetime,
    max_trials: int,
    expected_period_ids: tuple[str, ...],
    observation_start: datetime | None = None,
) -> list[dict[str, Any]]:
    if not isinstance(receipts, list):
        raise ValueError("receipt set must be a list")
    if len(receipts) > max_trials:
        raise ValueError("persisted trial receipts exceed the registered budget")
    seen_ids: set[str] = set()
    validated: list[dict[str, Any]] = []
    for expected_ordinal, receipt in enumerate(receipts, start=1):
        canonical = _validate_receipt(
            receipt,
            experiment_id=experiment_id,
            registration_hash=registration_hash,
            registered_at=registered_at,
            expected_period_ids=expected_period_ids,
            observation_start=observation_start,
        )
        if canonical["ordinal"] != expected_ordinal:
            raise ValueError("persisted trial receipt ordinals are not contiguous")
        if canonical["trial_id"] in seen_ids:
            raise ValueError("duplicate trial_id in receipt manifest")
        seen_ids.add(canonical["trial_id"])
        validated.append(canonical)
    return validated


def _read_manifest(
    directory: Path,
    *,
    experiment_id: str,
    registration_hash: str,
    registered_at: datetime,
    max_trials: int,
    expected_period_ids: tuple[str, ...],
    plan: dict[str, Any] | None = None,
    artifact_bytes: dict[str, bytes] | None = None,
) -> list[dict[str, Any]]:
    observation_window = _observation_window(plan)
    _check_store_entries(directory)
    manifest_path = directory / MANIFEST_NAME
    if _regular_file_info(manifest_path, allow_missing=True) is None:
        return []
    if artifact_bytes is None:
        manifest = _read_json_file(manifest_path, "receipt manifest")
    else:
        manifest, artifact_bytes[MANIFEST_NAME] = _read_json_file(
            manifest_path, "receipt manifest", include_bytes=True
        )

    if not isinstance(manifest, dict) or set(manifest) != _MANIFEST_FIELDS:
        raise ValueError("receipt manifest fields are malformed")
    if manifest.get("schema_version") != STORE_SCHEMA:
        raise ValueError("unsupported trial receipt store schema")
    if manifest.get("experiment_id") != experiment_id:
        raise ValueError("receipt manifest experiment identity mismatch")
    if manifest.get("registration_hash") != registration_hash:
        raise ValueError("receipt manifest registration identity mismatch")
    manifest_hash = manifest.get("manifest_hash")
    if not isinstance(manifest_hash, str) or not _HASH_RE.fullmatch(manifest_hash):
        raise ValueError("manifest_hash must be a lowercase SHA-256 digest")
    unsigned_manifest = {key: value for key, value in manifest.items() if key != "manifest_hash"}
    if _digest(unsigned_manifest) != manifest_hash:
        raise ValueError("receipt manifest hash mismatch")

    return _validate_receipts(
        manifest.get("receipts"),
        experiment_id=experiment_id,
        registration_hash=registration_hash,
        registered_at=registered_at,
        max_trials=max_trials,
        expected_period_ids=expected_period_ids,
        observation_start=observation_window[0] if observation_window is not None else None,
    )


def _read_seal(
    directory: Path,
    *,
    experiment_id: str,
    registration_hash: str,
    registered_at: datetime,
    max_trials: int,
    expected_period_ids: tuple[str, ...],
    plan: dict[str, Any] | None = None,
    artifact_bytes: dict[str, bytes] | None = None,
) -> dict[str, Any] | None:
    observation_window = _observation_window(plan)
    seal_path = directory / SEAL_NAME
    if _regular_file_info(seal_path, allow_missing=True) is None:
        return None
    if artifact_bytes is None:
        seal = _read_json_file(seal_path, "trial receipt seal")
    else:
        seal, artifact_bytes[SEAL_NAME] = _read_json_file(
            seal_path, "trial receipt seal", include_bytes=True
        )
    if not isinstance(seal, dict):
        raise ValueError("trial receipt seal fields are malformed")
    schema = seal.get("schema_version")
    legacy = schema == LEGACY_SEAL_SCHEMA and set(seal) == _LEGACY_SEAL_FIELDS
    if not legacy and (schema != SEAL_SCHEMA or set(seal) != _SEAL_FIELDS):
        raise ValueError("trial receipt seal fields are malformed")
    if schema not in {LEGACY_SEAL_SCHEMA, SEAL_SCHEMA}:
        raise ValueError("unsupported trial receipt seal schema")
    if seal.get("experiment_id") != experiment_id:
        raise ValueError("trial receipt seal experiment identity mismatch")
    if seal.get("registration_hash") != registration_hash:
        raise ValueError("trial receipt seal registration identity mismatch")
    seal_hash = seal.get("seal_hash")
    if not isinstance(seal_hash, str) or not _HASH_RE.fullmatch(seal_hash):
        raise ValueError("seal_hash must be a lowercase SHA-256 digest")
    unsigned_seal = {key: value for key, value in seal.items() if key != "seal_hash"}
    if _digest(unsigned_seal) != seal_hash:
        raise ValueError("trial receipt seal hash mismatch")
    seal["receipts"] = _validate_receipts(
        seal.get("receipts"),
        experiment_id=experiment_id,
        registration_hash=registration_hash,
        registered_at=registered_at,
        max_trials=max_trials,
        expected_period_ids=expected_period_ids,
        observation_start=observation_window[0] if observation_window is not None else None,
    )
    if legacy:
        # Historical claim-only seals remain readable, but are never treated
        # as terminal execution evidence and cannot be upgraded in place.
        seal["outcomes"] = []
        seal["legacy_claim_only"] = True
    return seal


def _check_sealed_manifest(
    receipts: list[dict[str, Any]],
    outcomes: list[dict[str, Any]],
    seal: dict[str, Any] | None,
) -> None:
    if seal is None:
        return
    _check_sealed_receipts(receipts, seal)
    if seal.get("legacy_claim_only"):
        if outcomes:
            raise ValueError("legacy claim-only seal conflicts with a terminal outcome store")
        return
    if not receipts:
        raise ValueError("terminal trial seal cannot contain an empty claim set")
    receipt_ids = {item["trial_id"] for item in receipts}
    outcome_ids = {item["trial_id"] for item in outcomes}
    if len(outcomes) != len(receipts) or outcome_ids != receipt_ids:
        raise ValueError("terminal trial seal requires exactly one outcome for every claim")
    if outcomes != seal.get("outcomes"):
        raise ValueError("terminal outcome store does not match the sealed result set")


def _check_sealed_receipts(
    receipts: list[dict[str, Any]],
    seal: dict[str, Any] | None,
) -> None:
    if seal is not None and receipts != seal["receipts"]:
        raise ValueError("receipt manifest does not match the sealed receipt set")


def _durable_move(source: Path, target: Path, *, replace_existing: bool) -> None:
    if os.name == "nt":
        import ctypes

        move_file = ctypes.WinDLL("kernel32", use_last_error=True).MoveFileExW
        move_file.argtypes = (ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32)
        move_file.restype = ctypes.c_int
        flags = 0x00000008  # MOVEFILE_WRITE_THROUGH
        if replace_existing:
            flags |= 0x00000001  # MOVEFILE_REPLACE_EXISTING
        if not move_file(str(source), str(target), flags):
            error_code = ctypes.get_last_error()
            raise OSError(error_code, "MoveFileExW failed", str(target))
        return

    if replace_existing:
        os.replace(source, target)
    else:
        # All store writers hold the same OS lock, so this atomic rename commits
        # a new seal without the crash window introduced by link-then-unlink.
        os.rename(source, target)
    directory_fd = os.open(target.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _write_document(
    directory: Path,
    *,
    name: str,
    document: dict[str, Any],
    replace_existing: bool,
    label: str,
) -> None:
    payload = (_canonical_json(document) + "\n").encode("utf-8")

    target = directory / name
    existing = _regular_file_info(target, allow_missing=True)
    if existing is not None and not replace_existing:
        raise ValueError(f"{label} is already present")
    temporary = directory / f".{name}.{uuid.uuid4().hex}.tmp"
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    descriptor: int | None = None
    try:
        descriptor = os.open(temporary, flags, 0o600)
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("short write while committing trial receipt manifest")
            view = view[written:]
        os.fsync(descriptor)
        os.close(descriptor)
        descriptor = None
        _regular_file_info(target, allow_missing=True)
        _regular_file_info(temporary, allow_missing=False)
        _durable_move(temporary, target, replace_existing=replace_existing)
    except OSError as exc:
        raise ValueError(f"{label} could not be committed durably") from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)
        # Remove only this call's uncommitted staging file after ordinary errors.
        if _lstat(temporary) is not None:
            info = _regular_file_info(temporary, allow_missing=False)
            if info is not None:
                temporary.unlink()


def _write_manifest(
    directory: Path,
    *,
    experiment_id: str,
    registration_hash: str,
    receipts: list[dict[str, Any]],
) -> None:
    manifest: dict[str, Any] = {
        "schema_version": STORE_SCHEMA,
        "experiment_id": experiment_id,
        "registration_hash": registration_hash,
        "receipts": receipts,
    }
    manifest["manifest_hash"] = _digest(manifest)
    _write_document(
        directory,
        name=MANIFEST_NAME,
        document=manifest,
        replace_existing=True,
        label="trial receipt manifest",
    )


_DEFERRED_RESULTS = threading.local()


@contextlib.contextmanager
def _defer_result_validation():
    """Collect registered-result replays found while a store lock is held.

    Read-only callers run them after releasing the lock: a replay takes minutes, and every other
    process reading or claiming in the same store would otherwise time out on the lock. The result
    copies were read (hash-verified) under the lock; their execution artifacts are content-addressed.
    """
    previous = getattr(_DEFERRED_RESULTS, "queue", None)
    queue: list[tuple[Any, ...]] = []
    _DEFERRED_RESULTS.queue = queue
    try:
        yield queue
    finally:
        _DEFERRED_RESULTS.queue = previous


def _run_deferred_results(queue: list[tuple[Any, ...]]) -> None:
    from analysis.strategy_factory.research_governance import validate_registered_trial_result
    for root_path, result, receipt, plan in queue:
        validate_registered_trial_result(root_path, result, receipt, plan)


def _validate_outcome(
    root_path: Path,
    outcome: Any,
    *,
    receipt_by_id: dict[str, dict[str, Any]],
    plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(outcome, dict) or set(outcome) != _OUTCOME_FIELDS:
        raise ValueError("malformed terminal trial outcome fields")
    if outcome.get("schema_version") != OUTCOME_SCHEMA:
        raise ValueError("unsupported terminal trial outcome schema")
    trial_id = outcome.get("trial_id")
    receipt = receipt_by_id.get(trial_id) if isinstance(trial_id, str) else None
    if receipt is None or outcome.get("receipt_hash") != receipt["receipt_hash"]:
        raise ValueError("terminal outcome does not match a durable trial receipt")
    status = outcome.get("status")
    observation_window = _observation_window(plan)
    supported_statuses = {"PASS", "FAIL", "ERROR", "RESEARCH_MORE", "CAPABILITY_REQUIRED"}
    if observation_window is not None:
        supported_statuses.add("OBSERVATION_COMPLETE")
    if not isinstance(status, str) or status not in supported_statuses:
        raise ValueError("terminal trial outcome status is unsupported")

    started_at = _timestamp(outcome.get("started_at"), "trial outcome started_at")
    recorded_at = _timestamp(outcome.get("recorded_at"), "trial outcome recorded_at")
    claimed_at = _timestamp(receipt["claimed_at"], "receipt claimed_at")
    if started_at < claimed_at:
        raise ValueError("trial outcome starts before its durable claim")
    finished_value = outcome.get("finished_at")
    artifact_ref = outcome.get("result_artifact")
    _, result = _root_json_artifact(root_path, artifact_ref, label="terminal trial result artifact")
    completed_research_more = False
    if status == "RESEARCH_MORE" and finished_value is not None and plan is not None:
        from analysis.strategy_factory import research_governance as gov

        registered_lane = (
            plan.get("schema_version") == "research_plan_v2"
            and (
                gov._is_registered_long_execution_plan(plan)
                or gov._is_registered_short_execution_plan(plan)
                or plan.get("execution", {}).get("adapter") == "declarative_shared_engine_v1"
                    or (plan.get("candidate_id") == "LONG_FROZEN_CORE_69K"
                        and plan.get("candidate_version") == "long_69k_risk_overlay_v3")
            )
        )
        score = result.get("train_score")
        observations_ref = result.get("train_observations_artifact")
        execution_artifacts = result.get("execution_artifacts")
        completed_research_more = (
            registered_lane
            and isinstance(score, (int, float))
            and not isinstance(score, bool)
            and math.isfinite(float(score))
            and isinstance(observations_ref, dict)
            and set(observations_ref) == {"path", "sha256"}
            and isinstance(execution_artifacts, dict)
            and bool(execution_artifacts)
            and result.get("score_window") == "train_only"
        )
        if not completed_research_more:
            raise ValueError(
                "completed RESEARCH_MORE requires a registered v2 LONG/SHORT result "
                "with finite train score, train observations, execution artifacts, and train_only score window"
            )
    if status in {"PASS", "FAIL", "OBSERVATION_COMPLETE"} or completed_research_more:
        if finished_value is None:
            label = "OBSERVATION_COMPLETE" if status == "OBSERVATION_COMPLETE" else "PASS/FAIL"
            raise ValueError(f"completed {label} trial outcome requires finished_at")
        finished_at = _timestamp(finished_value, "trial outcome finished_at")
        if finished_at < started_at or recorded_at < finished_at:
            raise ValueError("trial outcome chronology is invalid")
        if status == "OBSERVATION_COMPLETE":
            assert observation_window is not None
            observation_start, observation_end = observation_window
            if started_at >= observation_start:
                raise ValueError("OBSERVATION_COMPLETE must start before observation_start")
            if finished_at < observation_end:
                raise ValueError("OBSERVATION_COMPLETE must finish at or after observation_end_exclusive")
    else:
        if finished_value is not None:
            raise ValueError("incomplete trial outcome must not claim a completed fit")
        if recorded_at < started_at:
            raise ValueError("trial outcome chronology is invalid")

    for key, expected in (
        ("artifact_kind", "trial_result"),
        ("trial_id", trial_id),
        ("receipt_hash", receipt["receipt_hash"]),
        ("status", status),
        ("started_at", outcome.get("started_at")),
        ("finished_at", finished_value),
    ):
        if result.get(key) != expected:
            raise ValueError(f"terminal trial result artifact disagrees in {key}")

    if plan is not None:
        from analysis.strategy_factory.research_governance import (
            _is_registered_long_execution_plan,
            _is_registered_short_execution_plan,
            validate_registered_trial_result,
        )

        if (
            "trial_specs" in plan
            or _is_registered_long_execution_plan(plan)
            or _is_registered_short_execution_plan(plan)
        ):
            queue = getattr(_DEFERRED_RESULTS, "queue", None)
            if queue is not None:
                queue.append((root_path, result, _json_copy(receipt), plan))
            else:
                validate_registered_trial_result(root_path, result, receipt, plan)

    unsigned = {key: value for key, value in outcome.items() if key != "outcome_hash"}
    expected_hash = _digest(unsigned)
    if outcome.get("outcome_hash") != expected_hash:
        raise ValueError("terminal trial outcome hash mismatch")
    return _json_copy(outcome)


def _read_outcomes(
    root: os.PathLike[str] | str,
    directory: Path,
    *,
    experiment_id: str,
    registration_hash: str,
    receipts: list[dict[str, Any]],
    plan: dict[str, Any] | None = None,
    artifact_bytes: dict[str, bytes] | None = None,
) -> list[dict[str, Any]]:
    root_path = _root_directory(root)
    path = directory / OUTCOMES_NAME
    if _regular_file_info(path, allow_missing=True) is None:
        return []
    if artifact_bytes is None:
        document = _read_json_file(path, "terminal trial outcome store")
    else:
        document, artifact_bytes[OUTCOMES_NAME] = _read_json_file(
            path, "terminal trial outcome store", include_bytes=True
        )
    if not isinstance(document, dict) or set(document) != _OUTCOME_STORE_FIELDS:
        raise ValueError("terminal trial outcome store fields are malformed")
    if (
        document.get("schema_version") != OUTCOME_STORE_SCHEMA
        or document.get("experiment_id") != experiment_id
        or document.get("registration_hash") != registration_hash
    ):
        raise ValueError("terminal trial outcome store identity mismatch")
    outcomes = document.get("outcomes")
    if not isinstance(outcomes, list):
        raise ValueError("terminal trial outcome set must be a list")
    outcomes_hash = document.get("outcomes_hash")
    if not isinstance(outcomes_hash, str) or not _HASH_RE.fullmatch(outcomes_hash):
        raise ValueError("outcomes_hash must be a lowercase SHA-256 digest")
    unsigned_store = {key: value for key, value in document.items() if key != "outcomes_hash"}
    if _digest(unsigned_store) != outcomes_hash:
        raise ValueError("terminal trial outcome store hash mismatch")

    receipt_by_id = {receipt["trial_id"]: receipt for receipt in receipts}
    if len(receipt_by_id) != len(receipts):
        raise ValueError("duplicate trial IDs in durable receipt set")
    validated = [
        _validate_outcome(root_path, outcome, receipt_by_id=receipt_by_id, plan=plan)
        for outcome in outcomes
    ]
    ids = [outcome["trial_id"] for outcome in validated]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate terminal trial outcomes")
    receipt_order = {receipt["trial_id"]: receipt["ordinal"] for receipt in receipts}
    if ids != sorted(ids, key=lambda trial_id: receipt_order[trial_id]):
        raise ValueError("terminal trial outcomes are not in receipt order")
    return validated


def _write_outcomes(
    directory: Path,
    *,
    experiment_id: str,
    registration_hash: str,
    outcomes: list[dict[str, Any]],
) -> None:
    document: dict[str, Any] = {
        "schema_version": OUTCOME_STORE_SCHEMA,
        "experiment_id": experiment_id,
        "registration_hash": registration_hash,
        "outcomes": outcomes,
    }
    document["outcomes_hash"] = _digest(document)
    _write_document(
        directory,
        name=OUTCOMES_NAME,
        document=document,
        replace_existing=True,
        label="terminal trial outcome store",
    )


def record_trial_outcome(
    root: os.PathLike[str] | str,
    registration: dict,
    receipt: dict,
    result_artifact_ref: dict[str, str],
) -> dict[str, Any]:
    """Persist one immutable terminal result for a durable pre-run claim."""

    root_path = _root_directory(root)
    registration, context = _load_canonical_registration(root_path, registration)
    experiment_id, registration_hash, max_trials, _, period_ids, registered_at = context
    plan = registration["plan"]
    observation_window = _observation_window(plan)
    receipt = _validate_receipt(
        receipt,
        experiment_id=experiment_id,
        registration_hash=registration_hash,
        registered_at=registered_at,
        expected_period_ids=period_ids,
        observation_start=observation_window[0] if observation_window is not None else None,
    )
    # Validate the result and capture its identity before acquiring the store
    # lock. It is rechecked under the lock before publication.
    _, result = _root_json_artifact(root_path, result_artifact_ref, label="trial result artifact")
    receipt_by_id = {receipt["trial_id"]: receipt}
    provisional = {
        "schema_version": OUTCOME_SCHEMA,
        "trial_id": receipt["trial_id"],
        "receipt_hash": receipt["receipt_hash"],
        "status": result.get("status"),
        "started_at": result.get("started_at"),
        "finished_at": result.get("finished_at"),
        "result_artifact": _json_copy(result_artifact_ref),
        "recorded_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    provisional["outcome_hash"] = _digest(provisional)
    _validate_outcome(root_path, provisional, receipt_by_id=receipt_by_id, plan=plan)

    directory = _store_directory(root_path, experiment_id, create=False)
    if directory is None:
        raise ValueError("trial receipt has no durable store")
    with _store_lock(directory, create=False, recover_staging=True):
        receipts = _read_manifest(
            directory,
            experiment_id=experiment_id,
            registration_hash=registration_hash,
            registered_at=registered_at,
            max_trials=max_trials,
            expected_period_ids=period_ids,
            plan=plan,
        )
        persisted = next((item for item in receipts if item["trial_id"] == receipt["trial_id"]), None)
        if persisted is None or persisted != receipt:
            raise ValueError("trial result has no matching durable claim")
        seal = _read_seal(
            directory,
            experiment_id=experiment_id,
            registration_hash=registration_hash,
            registered_at=registered_at,
            max_trials=max_trials,
            expected_period_ids=period_ids,
            plan=plan,
        )
        if seal is not None:
            raise ValueError("trial receipt store is sealed; terminal results are closed")
        outcomes = _read_outcomes(
            root_path,
            directory,
            experiment_id=experiment_id,
            registration_hash=registration_hash,
            receipts=receipts,
            plan=plan,
        )
        existing = next((item for item in outcomes if item["trial_id"] == receipt["trial_id"]), None)
        if existing is not None:
            stable_keys = ("schema_version", "trial_id", "receipt_hash", "status", "started_at", "finished_at", "result_artifact")
            if any(existing[key] != provisional[key] for key in stable_keys):
                raise ValueError("trial already has a conflicting terminal outcome")
            return _json_copy(existing)

        outcomes.append(provisional)
        order = {item["trial_id"]: item["ordinal"] for item in receipts}
        outcomes.sort(key=lambda item: order[item["trial_id"]])
        _validate_outcome(
            root_path,
            provisional,
            receipt_by_id={item["trial_id"]: item for item in receipts},
            plan=plan,
        )
        # Re-read prior entries immediately before replacement so a changed
        # file/hash cannot be carried forward into the terminal store.
        _read_outcomes(
            root_path,
            directory,
            experiment_id=experiment_id,
            registration_hash=registration_hash,
            receipts=receipts,
            plan=plan,
        )
        _write_outcomes(
            directory,
            experiment_id=experiment_id,
            registration_hash=registration_hash,
            outcomes=outcomes,
        )
        return _json_copy(provisional)


def claim_trial(
    root: os.PathLike[str] | str,
    registration: dict,
    trial_id: str,
    *,
    strategy_identity_hash: str,
    parameter_hash: str,
    candidate_family: str,
    evaluated_periods: list[dict],
) -> dict:
    """Persist a unique, budget-counted claim before a trial is run."""

    root_path = _root_directory(root)
    registration, context = _load_canonical_registration(root_path, registration)
    experiment_id, registration_hash, max_trials, plan_periods, period_ids, registered_at = context
    trial_id = _nonempty_text(trial_id, "trial_id")
    for name, value in (
        ("strategy_identity_hash", strategy_identity_hash),
        ("parameter_hash", parameter_hash),
    ):
        if not isinstance(value, str) or not _HASH_RE.fullmatch(value):
            raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    candidate_family = _nonempty_text(candidate_family, "candidate_family")
    plan = registration["plan"]
    observation_window = _observation_window(plan)
    if "trial_specs" in plan:
        trial_specs = plan.get("trial_specs")
        if not isinstance(trial_specs, list):
            raise ValueError("registered trial_specs must be a list")
        trial_spec = next(
            (
                spec
                for spec in trial_specs
                if isinstance(spec, dict) and spec.get("trial_id") == trial_id
            ),
            None,
        )
        if trial_spec is None:
            raise ValueError("trial_id is not registered in trial_specs")
        expected_parameter_hash = trial_spec.get("trial_config_hash")
    else:
        expected_parameter_hash = plan["selection"].get("parameter_hash")
    for name, actual, expected in (
        ("strategy_identity_hash", strategy_identity_hash, plan.get("strategy_identity", {}).get("identity_hash")),
        ("parameter_hash", parameter_hash, expected_parameter_hash),
        ("candidate_family", candidate_family, plan.get("candidate_family")),
    ):
        if actual != expected:
            raise ValueError(f"{name} does not match the registered plan")
    if not isinstance(evaluated_periods, list) or not evaluated_periods:
        raise ValueError("evaluated_periods must be a non-empty list of objects")
    if any(not isinstance(item, dict) for item in evaluated_periods):
        raise ValueError("evaluated_periods must be a non-empty list of objects")
    _canonical_json(evaluated_periods)
    if _canonical_json(evaluated_periods) != _canonical_json(plan_periods):
        raise ValueError("evaluated_periods do not exactly match the registered plan")

    directory = _store_directory(root_path, experiment_id, create=True)
    assert directory is not None
    with _store_lock(directory, recover_staging=True):
        receipts = _read_manifest(
            directory,
            experiment_id=experiment_id,
            registration_hash=registration_hash,
            registered_at=registered_at,
            max_trials=max_trials,
            expected_period_ids=period_ids,
            plan=plan,
        )
        seal = _read_seal(
            directory,
            experiment_id=experiment_id,
            registration_hash=registration_hash,
            registered_at=registered_at,
            max_trials=max_trials,
            expected_period_ids=period_ids,
            plan=plan,
        )
        _check_sealed_receipts(receipts, seal)
        outcomes = _read_outcomes(
            root_path,
            directory,
            experiment_id=experiment_id,
            registration_hash=registration_hash,
            receipts=receipts,
            plan=plan,
        )
        _check_sealed_manifest(receipts, outcomes, seal)
        if seal is not None:
            raise ValueError("trial receipts are sealed; claims are closed")
        if any(receipt["trial_id"] == trial_id for receipt in receipts):
            raise ValueError("trial_id has already been claimed")
        if len(receipts) >= max_trials:
            raise ValueError("registered trial budget is exhausted")

        receipt_model = TrialReceipt(
            experiment_id=experiment_id,
            registration_hash=registration_hash,
            trial_id=trial_id,
            ordinal=len(receipts) + 1,
            strategy_identity_hash=strategy_identity_hash,
            parameter_hash=parameter_hash,
            candidate_family=candidate_family,
            evaluated_periods=period_ids,
            claimed_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        )
        receipt = receipt_model.to_dict()
        receipt = _validate_receipt(
            receipt,
            experiment_id=experiment_id,
            registration_hash=registration_hash,
            registered_at=registered_at,
            expected_period_ids=period_ids,
            observation_start=observation_window[0] if observation_window is not None else None,
        )
        _write_manifest(
            directory,
            experiment_id=experiment_id,
            registration_hash=registration_hash,
            receipts=[*receipts, receipt],
        )
        return _json_copy(receipt)


def list_trial_receipts(
    root: os.PathLike[str] | str,
    registration: dict,
) -> list[dict]:
    """Return every validated claim for a v2 registration in ordinal order."""

    root_path = _root_directory(root)
    _, context = _load_canonical_registration(root_path, registration)
    experiment_id, registration_hash, max_trials, _, period_ids, registered_at = context
    plan = registration["plan"]
    directory = _store_directory(root_path, experiment_id, create=False)
    if directory is None:
        return []
    with _store_lock(directory):
        receipts = _read_manifest(
            directory,
            experiment_id=experiment_id,
            registration_hash=registration_hash,
            registered_at=registered_at,
            max_trials=max_trials,
            expected_period_ids=period_ids,
            plan=plan,
        )
        seal = _read_seal(
            directory,
            experiment_id=experiment_id,
            registration_hash=registration_hash,
            registered_at=registered_at,
            max_trials=max_trials,
            expected_period_ids=period_ids,
            plan=plan,
        )
        _check_sealed_receipts(receipts, seal)
        outcomes = _read_outcomes(
            root_path,
            directory,
            experiment_id=experiment_id,
            registration_hash=registration_hash,
            receipts=receipts,
            plan=plan,
        )
        _check_sealed_manifest(receipts, outcomes, seal)
        return _json_copy(receipts)


def get_trial_execution_state(
    root: os.PathLike[str] | str,
    registration: dict,
) -> dict[str, Any]:
    """Read validated execution state without creating or repairing its store.

    The result contains ``claims`` (validated receipts), ``outcomes`` (validated
    terminal outcomes), ``seal_status`` (``UNSEALED``, ``SEALED``, or
    ``LEGACY_CLAIM_ONLY``), and ``seal_hash`` (or ``None``). A missing store is
    a valid empty, unsealed state. Malformed or inconsistent data raises
    ``ValueError``. Recognized staging files raise a recovery-required error;
    this reader never removes or publishes them.
    """

    root_path = _root_directory(root)
    _, context = _load_canonical_registration(root_path, registration)
    experiment_id, registration_hash, max_trials, _, period_ids, registered_at = context
    plan = registration["plan"]
    directory = _store_directory(root_path, experiment_id, create=False)
    if directory is None:
        return {
            "claims": [],
            "outcomes": [],
            "seal_status": "UNSEALED",
            "seal_hash": None,
        }

    with _store_lock(directory, create=False):
        # Validate names and file types before treating staging as recoverable.
        # A staging entry can represent a write interrupted before publication,
        # so reporting the committed files alone would present an ambiguous state.
        _check_store_entries(directory)
        try:
            with os.scandir(directory) as entries:
                has_staging = any(_STAGING_RE.fullmatch(entry.name) is not None for entry in entries)
        except OSError as exc:
            raise ValueError("receipt store directory is not readable") from exc
        if has_staging:
            raise ValueError("trial execution recovery required: orphan staging file is present")

        receipts = _read_manifest(
            directory,
            experiment_id=experiment_id,
            registration_hash=registration_hash,
            registered_at=registered_at,
            max_trials=max_trials,
            expected_period_ids=period_ids,
            plan=plan,
        )
        seal = _read_seal(
            directory,
            experiment_id=experiment_id,
            registration_hash=registration_hash,
            registered_at=registered_at,
            max_trials=max_trials,
            expected_period_ids=period_ids,
            plan=plan,
        )
        _check_sealed_receipts(receipts, seal)
        outcomes = _read_outcomes(
            root_path,
            directory,
            experiment_id=experiment_id,
            registration_hash=registration_hash,
            receipts=receipts,
            plan=plan,
        )
        _check_sealed_manifest(receipts, outcomes, seal)

        if seal is None:
            seal_status = "UNSEALED"
        elif seal.get("legacy_claim_only"):
            seal_status = "LEGACY_CLAIM_ONLY"
        else:
            seal_status = "SEALED"
        return {
            "claims": _json_copy(receipts),
            "outcomes": _json_copy(outcomes),
            "seal_status": seal_status,
            "seal_hash": seal["seal_hash"] if seal is not None else None,
        }


def recover_trial_execution_state(
    root: os.PathLike[str] | str,
    registration: dict,
) -> dict[str, Any]:
    """Recover only recognized interrupted writes, then return validated state.

    Recovery runs under the same interprocess lock as receipt writers, so an
    active writer is allowed to finish before orphan staging files are
    removed. Committed claims, outcomes, and seals are never rewritten here.
    """

    root_path = _root_directory(root)
    canonical, context = _load_canonical_registration(root_path, registration)
    experiment_id = context[0]
    directory = _store_directory(root_path, experiment_id, create=False)
    if directory is not None:
        with _store_lock(directory, create=False, recover_staging=True):
            pass
    return get_trial_execution_state(root_path, canonical)


def verify_trial_receipt(
    root: os.PathLike[str] | str,
    registration: dict,
    receipt: dict,
) -> dict:
    """Verify a receipt's hashes and exact match to its durable claim."""

    root_path = _root_directory(root)
    _, context = _load_canonical_registration(root_path, registration)
    experiment_id, registration_hash, max_trials, _, period_ids, registered_at = context
    plan = registration["plan"]
    observation_window = _observation_window(plan)
    receipt = _validate_receipt(
        receipt,
        experiment_id=experiment_id,
        registration_hash=registration_hash,
        registered_at=registered_at,
        expected_period_ids=period_ids,
        observation_start=observation_window[0] if observation_window is not None else None,
    )
    directory = _store_directory(root_path, experiment_id, create=False)
    if directory is None:
        raise ValueError("trial receipt has no durable store")
    with _defer_result_validation() as deferred:
        with _store_lock(directory):
            persisted = _verify_receipt_locked(directory, root_path, receipt, experiment_id=experiment_id,
                registration_hash=registration_hash, registered_at=registered_at, max_trials=max_trials,
                period_ids=period_ids, plan=plan)
        _run_deferred_results(deferred)
    return {"status": "TRIAL_RECEIPT_VALID", "receipt": _json_copy(persisted)}


def _verify_receipt_locked(directory, root_path, receipt, *, experiment_id, registration_hash, registered_at,
                           max_trials, period_ids, plan):
    receipts = _read_manifest(
        directory,
        experiment_id=experiment_id,
        registration_hash=registration_hash,
        registered_at=registered_at,
        max_trials=max_trials,
        expected_period_ids=period_ids,
        plan=plan,
    )
    seal = _read_seal(
        directory,
        experiment_id=experiment_id,
        registration_hash=registration_hash,
        registered_at=registered_at,
        max_trials=max_trials,
        expected_period_ids=period_ids,
        plan=plan,
    )
    _check_sealed_receipts(receipts, seal)
    outcomes = _read_outcomes(
        root_path,
        directory,
        experiment_id=experiment_id,
        registration_hash=registration_hash,
        receipts=receipts,
        plan=plan,
    )
    _check_sealed_manifest(receipts, outcomes, seal)
    persisted = next((item for item in receipts if item["trial_id"] == receipt["trial_id"]), None)
    if persisted is None or persisted != receipt:
        raise ValueError("trial receipt does not match its durable claim")
    return persisted


def _sealed_result(seal: dict[str, Any]) -> dict[str, Any]:
    return {
        "receipts": _json_copy(seal["receipts"]),
        "outcomes": _json_copy(seal.get("outcomes", [])),
        "seal_hash": seal["seal_hash"],
        "terminal": not bool(seal.get("legacy_claim_only")),
    }


def seal_trial_receipts(
    root: os.PathLike[str] | str,
    registration: dict,
) -> dict[str, Any]:
    """Freeze the durable claim set and return its receipts and seal hash.

    Sealing is idempotent. A claim racing with this operation is either
    durably included before the seal or rejected after the seal commits.
    """

    root_path = _root_directory(root)
    _, context = _load_canonical_registration(root_path, registration)
    experiment_id, registration_hash, max_trials, _, period_ids, registered_at = context
    plan = registration["plan"]
    directory = _store_directory(root_path, experiment_id, create=True)
    assert directory is not None
    with _store_lock(directory, recover_staging=True):
        receipts = _read_manifest(
            directory,
            experiment_id=experiment_id,
            registration_hash=registration_hash,
            registered_at=registered_at,
            max_trials=max_trials,
            expected_period_ids=period_ids,
            plan=plan,
        )
        existing = _read_seal(
            directory,
            experiment_id=experiment_id,
            registration_hash=registration_hash,
            registered_at=registered_at,
            max_trials=max_trials,
            expected_period_ids=period_ids,
            plan=plan,
        )
        _check_sealed_receipts(receipts, existing)
        outcomes = _read_outcomes(
            root_path,
            directory,
            experiment_id=experiment_id,
            registration_hash=registration_hash,
            receipts=receipts,
            plan=plan,
        )
        _check_sealed_manifest(receipts, outcomes, existing)
        if existing is not None:
            return _sealed_result(existing)

        if not receipts:
            raise ValueError("cannot seal an empty trial receipt set")
        if len(outcomes) != len(receipts):
            missing = sorted({item["trial_id"] for item in receipts} - {item["trial_id"] for item in outcomes})
            raise ValueError(f"cannot seal trials without terminal outcomes: {missing}")

        seal: dict[str, Any] = {
            "schema_version": SEAL_SCHEMA,
            "experiment_id": experiment_id,
            "registration_hash": registration_hash,
            "receipts": _json_copy(receipts),
            "outcomes": _json_copy(outcomes),
        }
        seal["seal_hash"] = _digest(seal)
        _write_document(
            directory,
            name=SEAL_NAME,
            document=seal,
            replace_existing=False,
            label="trial receipt seal",
        )
        return _sealed_result(seal)


def get_sealed_trial_receipts(
    root: os.PathLike[str] | str,
    registration: dict,
) -> dict[str, Any]:
    """Read a previously sealed claim set without changing the receipt store."""

    root_path = _root_directory(root)
    _, context = _load_canonical_registration(root_path, registration)
    experiment_id, registration_hash, max_trials, _, period_ids, registered_at = context
    plan = registration["plan"]
    directory = _store_directory(root_path, experiment_id, create=False)
    if directory is None:
        raise ValueError("trial receipts have not been sealed")
    with _defer_result_validation() as deferred:
        with _store_lock(directory, create=False):
            receipts = _read_manifest(
                directory,
                experiment_id=experiment_id,
                registration_hash=registration_hash,
                registered_at=registered_at,
                max_trials=max_trials,
                expected_period_ids=period_ids,
                plan=plan,
            )
            seal = _read_seal(
                directory,
                experiment_id=experiment_id,
                registration_hash=registration_hash,
                registered_at=registered_at,
                max_trials=max_trials,
                expected_period_ids=period_ids,
                plan=plan,
            )
            if seal is None:
                raise ValueError("trial receipts have not been sealed")
            _check_sealed_receipts(receipts, seal)
            outcomes = _read_outcomes(
                root_path,
                directory,
                experiment_id=experiment_id,
                registration_hash=registration_hash,
                receipts=receipts,
                plan=plan,
            )
            _check_sealed_manifest(receipts, outcomes, seal)
            sealed = _sealed_result(seal)
        _run_deferred_results(deferred)
    return sealed


def get_sealed_trial_receipt_artifacts(
    root: os.PathLike[str] | str,
    registration: dict,
) -> dict[str, Any]:
    """Return root-relative paths and file hashes for a validated sealed store."""

    root_path = _root_directory(root)
    _, context = _load_canonical_registration(root_path, registration)
    experiment_id, registration_hash, max_trials, _, period_ids, registered_at = context
    plan = registration["plan"]
    directory = _store_directory(root_path, experiment_id, create=False)
    if directory is None:
        raise ValueError("trial receipts have not been sealed")

    with _store_lock(directory, create=False):
        manifest_path = directory / MANIFEST_NAME
        _regular_file_info(manifest_path, allow_missing=False)
        artifact_bytes: dict[str, bytes] = {}
        receipts = _read_manifest(
            directory,
            experiment_id=experiment_id,
            registration_hash=registration_hash,
            registered_at=registered_at,
            max_trials=max_trials,
            expected_period_ids=period_ids,
            plan=plan,
            artifact_bytes=artifact_bytes,
        )
        seal = _read_seal(
            directory,
            experiment_id=experiment_id,
            registration_hash=registration_hash,
            registered_at=registered_at,
            max_trials=max_trials,
            expected_period_ids=period_ids,
            plan=plan,
            artifact_bytes=artifact_bytes,
        )
        if seal is None:
            raise ValueError("trial receipts have not been sealed")
        _check_sealed_receipts(receipts, seal)
        outcomes = _read_outcomes(
            root_path,
            directory,
            experiment_id=experiment_id,
            registration_hash=registration_hash,
            receipts=receipts,
            plan=plan,
            artifact_bytes=artifact_bytes,
        )
        _check_sealed_manifest(receipts, outcomes, seal)

        seal_path = directory / SEAL_NAME
        manifest_payload = artifact_bytes[MANIFEST_NAME]
        seal_payload = artifact_bytes[SEAL_NAME]
        names_to_validate = [
            (MANIFEST_NAME, manifest_payload),
            (SEAL_NAME, seal_payload),
        ]
        if OUTCOMES_NAME in artifact_bytes:
            names_to_validate.append((OUTCOMES_NAME, artifact_bytes[OUTCOMES_NAME]))
        for name, payload in names_to_validate:
            document = json.loads(
                payload.decode("utf-8"),
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_json_constant,
            )
            if payload != (_canonical_json(document) + "\n").encode("utf-8"):
                raise ValueError(f"{name} is not in canonical immutable store format")
        result = {
            "manifest": {
                "path": manifest_path.relative_to(root_path).as_posix(),
                "sha256": hashlib.sha256(manifest_payload).hexdigest(),
            },
            "seal": {
                "path": seal_path.relative_to(root_path).as_posix(),
                "sha256": hashlib.sha256(seal_payload).hexdigest(),
            },
        }
        if OUTCOMES_NAME in artifact_bytes:
            outcomes_path = directory / OUTCOMES_NAME
            result["outcomes"] = {
                "path": outcomes_path.relative_to(root_path).as_posix(),
                "sha256": hashlib.sha256(artifact_bytes[OUTCOMES_NAME]).hexdigest(),
            }
        result["terminal"] = not bool(seal.get("legacy_claim_only"))
        return result
