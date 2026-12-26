"""First-load Linux/glibc isolation for highspy beside the legacy v5 bridge.

This changes symbol lookup priority, not the loader namespace or the outer
CPU/memory/deadline policy. No numerical solver function is called here.
The documented loader rule remains a hypothesis until company-native probes
confirm the actual highspy call path and numerical result.
"""
from __future__ import annotations

from copy import deepcopy
import ctypes
import hashlib
import importlib
import importlib.util
import os
from pathlib import Path
import sys
import threading


SCHEMA = "frontier-highspy-deepbind-runtime-v1"
_RUN_SYMBOL = "_ZN5Highs3runEv"
_LOCK = threading.RLock()
_STATE = None
_POISONED = None


class HighsRuntimeIsolationError(RuntimeError):
    """A worker cannot establish a fresh, auditable highspy load."""

    def __init__(self, code, message):
        self.code = code
        super().__init__(f"{code}: {message}")


def _fail(code, message):
    raise HighsRuntimeIsolationError(code, message)


def legacy_bridge_active():
    return os.environ.get("ORPICK_NATIVE_BUDGET") == "1" or bool(os.environ.get("ORPICK_NATIVE_BRIDGE"))


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _native_files(package):
    roots = [package, package.parent / "highspy.libs"]
    files = {p.resolve() for root in roots if root.is_dir() for p in root.rglob("*")
             if p.is_file() and (".so" in p.name or p.suffix in (".dylib", ".dll"))}
    if not files:
        _fail("native_binary_missing", "highspy has no discoverable native binaries")
    return sorted(files)


def _loaded_native_paths():
    # A failed/direct import can leave a DSO resident after sys.modules cleanup.
    paths = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) == 6 and parts[5].startswith("/"):
            paths.add(str(Path(parts[5].removesuffix(" (deleted)")).resolve()))
    return paths


def _assert_fresh(native_files):
    names = [name for name in sys.modules if name == "highspy" or name.startswith("highspy.")]
    loaded = _loaded_native_paths() & {str(p) for p in native_files}
    if names or loaded:
        _fail("highspy_already_loaded_without_isolation", "start a fresh worker; native modules must not be hot-unloaded")


class _DlInfo(ctypes.Structure):
    _fields_ = [("dli_fname", ctypes.c_char_p), ("dli_fbase", ctypes.c_void_p),
                ("dli_sname", ctypes.c_char_p), ("dli_saddr", ctypes.c_void_p)]


def _symbol_owner(handle, symbol):
    """Inspect an exported definition, without invoking the symbol."""
    try:
        function = getattr(handle, symbol)
    except AttributeError:
        return None
    address = ctypes.cast(function, ctypes.c_void_p).value
    dl = ctypes.CDLL(None)
    dladdr = dl.dladdr
    dladdr.argtypes, dladdr.restype = [ctypes.c_void_p, ctypes.POINTER(_DlInfo)], ctypes.c_int
    info = _DlInfo()
    if not address or not dladdr(address, ctypes.byref(info)) or not info.dli_fname:
        _fail("native_symbol_owner_unknown", f"dladdr could not attribute {symbol}")
    owner = Path(os.fsdecode(info.dli_fname)).resolve(strict=True)
    return {"symbol": symbol, "address_hex": hex(address), "owner_path": str(owner),
            "owner_sha256": _sha(owner),
            "definition_symbol": os.fsdecode(info.dli_sname) if info.dli_sname else None}


def _bind_symbols(module, native_files):
    core = sys.modules.get("highspy._core")
    if core is None or not getattr(core, "__file__", None):
        _fail("highspy_core_missing", "native highspy._core module was not loaded")
    core_path = Path(core.__file__).resolve(strict=True)
    if core_path not in native_files:
        _fail("highspy_core_outside_package", "the imported core is not in the preflight binary inventory")
    # NOLOAD prevents this attribution step from introducing another copy.
    handle = ctypes.CDLL(str(core_path), mode=os.RTLD_NOW | os.RTLD_NOLOAD)
    own = _symbol_owner(handle, _RUN_SYMBOL)
    if own is None or own["owner_path"] not in {str(p) for p in native_files}:
        _fail("highspy_run_definition_not_owned", "explicit core handle did not find highspy's own Highs::run")
    return {"own_handle": own, "global_scope": _symbol_owner(ctypes.CDLL(None), _RUN_SYMBOL),
            "scope": "dlsym definitions only; actual pybind call relocation requires native numerical probe",
            "actual_call_relocation_proven": False}


def _bridge_binding():
    if not legacy_bridge_active():
        return {"active": False, "path": None, "sha256": None, "version": None}
    raw_path = os.environ.get("ORPICK_NATIVE_BRIDGE")
    if not raw_path:
        _fail("legacy_bridge_path_missing", "native budget is active without its bridge path")
    path = Path(raw_path).resolve(strict=True)
    handle = ctypes.CDLL(None)
    owner = _symbol_owner(handle, "orpick_native_budget_version")
    if owner is None or owner["owner_path"] != str(path):
        _fail("legacy_bridge_not_preloaded", "v5 bridge symbol does not belong to the declared preloaded bridge")
    version = handle.orpick_native_budget_version
    version.argtypes, version.restype = [], ctypes.c_int
    actual_version = version()  # Version accessor only; no optimizer call.
    if actual_version != 5:
        _fail("legacy_bridge_version_mismatch", "this bridge requires the unchanged v5 outer runtime")
    return {"active": True, "path": str(path), "sha256": _sha(path), "version": actual_version,
            "version_symbol": owner}


def _verify_pins(receipt, expected_native_sha256, expected_legacy_bridge_sha256):
    if expected_native_sha256 is not None:
        expected = {str(Path(p).resolve()): h for p, h in expected_native_sha256.items()}
        actual = {p: entry["sha256"] for p, entry in receipt["native_binaries"].items()}
        if expected != actual:
            _fail("highspy_binary_pin_mismatch", "expected native inventory differs from the loaded package")
    if expected_legacy_bridge_sha256 is not None and receipt["legacy_bridge"]["sha256"] != expected_legacy_bridge_sha256:
        _fail("legacy_bridge_pin_mismatch", "legacy bridge bytes differ from the frozen binding")


def import_highspy_isolated(*, expected_native_sha256=None, expected_legacy_bridge_sha256=None):
    """Load highspy once with temporary RTLD_DEEPBIND, then restore flags.

    Call this before any highspy import in a fresh, single Python-thread Linux
    worker. Optional expected SHA inventories must come from its frozen manifest.
    A pre-imported module, resident DSO, or failed first load is never repaired by
    deleting sys.modules entries or unloading native libraries.
    """
    global _STATE, _POISONED
    with _LOCK:
        if _POISONED:
            _fail("previous_isolation_attempt_failed", _POISONED)
        if _STATE is not None:
            module, receipt = _STATE
            if sys.modules.get("highspy") is not module:
                _fail("highspy_module_identity_changed", "the isolated module was replaced")
            _verify_pins(receipt, expected_native_sha256, expected_legacy_bridge_sha256)
            return module
        if sys.platform != "linux" or not all(hasattr(os, key) for key in ("RTLD_DEEPBIND", "RTLD_NOLOAD")):
            _fail("unsupported_isolation_platform", "RTLD_DEEPBIND isolation requires Linux/glibc")
        if not all(hasattr(sys, key) for key in ("getdlopenflags", "setdlopenflags")):
            _fail("python_loader_flags_unavailable", "CPython loader flags are unavailable")
        if threading.active_count() != 1:
            _fail("concurrent_python_threads", "first highspy load requires a single Python-thread worker")
        try:
            glibc = os.confstr("CS_GNU_LIBC_VERSION")
        except (ValueError, OSError):
            glibc = None
        if not glibc or not glibc.startswith("glibc "):
            _fail("unsupported_libc", "the DEEPBIND contract is limited to glibc")
        _assert_fresh(())
        spec = importlib.util.find_spec("highspy")
        if spec is None or not spec.origin:
            _fail("highspy_package_missing", "no highspy package is installed")
        package = Path(spec.origin).resolve(strict=True).parent
        native_files = _native_files(package)
        _assert_fresh(native_files)
        # Keep NumPy and ctypes normal loads outside the modified flag window.
        importlib.import_module("numpy")
        _assert_fresh(native_files)
        if threading.active_count() != 1:
            _fail("concurrent_python_threads", "dependency import introduced another Python thread")
        bridge = _bridge_binding()
        binaries = {str(p): {"bytes": p.stat().st_size, "sha256": _sha(p)} for p in native_files}
        receipt = {"schema": SCHEMA, "glibc": glibc, "package_root": str(package),
                   "native_binaries": binaries, "legacy_bridge": bridge,
                   "legacy_runtime_modified": False, "namespace_isolation_claimed": False,
                   "outer_cpu_deadline_rss_guard_required": True,
                   "loader_policy": "first-load old_flags | RTLD_DEEPBIND; finally restore old_flags",
                   "documentation": ["https://docs.python.org/3.11/library/sys.html#sys.setdlopenflags",
                                     "https://man7.org/linux/man-pages/man3/dlopen.3.html"]}
        _verify_pins(receipt, expected_native_sha256, expected_legacy_bridge_sha256)
        old_flags = sys.getdlopenflags()
        if old_flags & os.RTLD_GLOBAL:
            _fail("global_extension_loader_flags", "start a worker with local extension loader flags")
        isolated_flags = old_flags | os.RTLD_DEEPBIND
        receipt["loader_flags"] = {"before": old_flags, "during": isolated_flags,
                                   "RTLD_DEEPBIND": os.RTLD_DEEPBIND, "after": None}
        try:
            try:
                sys.setdlopenflags(isolated_flags)
                if sys.getdlopenflags() != isolated_flags:
                    _fail("isolation_flags_not_applied", "temporary loader flags failed readback")
                module = importlib.import_module("highspy")
            finally:
                sys.setdlopenflags(old_flags)
                receipt["loader_flags"]["after"] = sys.getdlopenflags()
                if receipt["loader_flags"]["after"] != old_flags:
                    _fail("loader_flags_not_restored", "terminate this worker before any further native use")
            if Path(module.__file__).resolve(strict=True).parent != package:
                _fail("highspy_package_identity_changed", "loaded package differs from preflight")
            receipt["native_version"] = ".".join(str(getattr(module, "HIGHS_VERSION_" + part)) for part in ("MAJOR", "MINOR", "PATCH"))
            receipt["symbol_definitions"] = _bind_symbols(module, native_files)
            if bridge["active"]:
                global_run = receipt["symbol_definitions"]["global_scope"]
                if global_run is None or global_run["owner_path"] != bridge["path"]:
                    _fail("legacy_global_interposer_identity_changed", "global Highs::run does not belong to the bound v5 bridge")
            _STATE = module, receipt
            return module
        except BaseException as exc:
            _POISONED = f"{type(exc).__name__}: {exc}"
            raise


def highspy_runtime_receipt():
    """Return the successful loader receipt; never import or optimize implicitly."""
    if _STATE is None:
        _fail("isolated_runtime_not_loaded", "call import_highspy_isolated in a fresh worker first")
    if sys.modules.get("highspy") is not _STATE[0]:
        _fail("highspy_module_identity_changed", "the isolated module was replaced")
    return deepcopy(_STATE[1])


def require_isolated_highspy(module):
    """Validate an explicitly supplied real module in the v5 numerical path."""
    if _STATE is None or _STATE[0] is not module:
        _fail("highspy_already_loaded_without_isolation", "explicit highspy module has no first-load isolation receipt")
    highspy_runtime_receipt()
    return module
