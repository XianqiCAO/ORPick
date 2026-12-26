"""Explicit tools, loaded only when used by a caller.

Process supervisors and artifact readers live in this package too.  Importing
those helpers must not first load every numerical interface and its dependencies.
"""
from importlib import import_module

__all__ = ["Problem", "ToolResult", "verify", "catalog", "run", "availability",
           "describe","preflight","execute","contract_schema","prepare_instance","input_schemas","parameter_schema",
           "POOL_ID","benchmark_pool"]

_EXPORTS = {
    "Problem": ("core", "Problem"),
    "ToolResult": ("core", "ToolResult"),
    "verify": ("core", "verify"),
    "catalog": ("registry", "catalog"),
    "run": ("registry", "run"),
    "availability": ("registry", "availability"),
    "describe": ("interface", "describe"),
    "preflight": ("interface", "preflight"),
    "execute": ("interface", "execute"),
    "contract_schema": ("interface", "contract_schema"),
    "prepare_instance": ("inputs", "prepare_instance"),
    "input_schemas": ("inputs", "input_schemas"),
    "parameter_schema": ("parameters", "parameter_schema"),
    "POOL_ID": ("pool", "POOL_ID"),
    "benchmark_pool": ("pool", "definition"),
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = _EXPORTS[name]
    value = getattr(import_module("." + module_name, __name__), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
