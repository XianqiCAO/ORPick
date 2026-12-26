"""Interpret the source checker with only candidate/instance JSON capabilities.

This module never imports, compiles, or executes the downloaded Python program.
The separate restricted AST runtime evaluates its allowlisted statements.  The
original CLI flow is retained: calling a two-argument helper alone can omit
source preprocessing, release-contract checks, or final objective checks.

Passing this gate means the original source checker accepted the candidate.  It
does not certify global optimality or substitute for the independently checked
mathematical model.  A reference solution may be passed by an offline audit, but
the production API has no reference-result path or reference-answer capability.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field
import decimal
import hashlib
import heapq
import itertools
import json
import math
from pathlib import PurePosixPath
import posixpath
import random
import re
from typing import Any

from .ast_runtime import ASTError


class SourceVerificationError(ASTError, ValueError):
    pass


class _StopVirtualCLI(BaseException):
    def __init__(self, code=0):
        self.code = code


@dataclass
class SourceVerificationResult:
    status: str
    feasible: bool | None
    checked_scope: str
    violations: list[str] = field(default_factory=list)
    objective: float | None = None
    reported_objective: float | None = None
    original_checker_feasible: bool | None = None
    source_contract_checked: bool = False
    blocked_capabilities: list[str] = field(default_factory=list)
    original_result: dict | None = None
    provenance: dict = field(default_factory=dict)
    interpreted_source_functions: list[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def _strict_json(value, *, label):
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False,
                             sort_keys=True, separators=(",", ":"))
        result = json.loads(encoded)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SourceVerificationError(f"{label} is not finite JSON: {exc}") from exc
    return result, encoded


def _hash_bytes(value: bytes):
    return hashlib.sha256(value).hexdigest()


def _original_instance_json(instance, raw):
    """Validate a raw JSON document without discarding dictionary order.

    This opt-in contract is stricter than the legacy canonicalizing path:
    JSON object keys must be strings, arrays must be lists, and scalar types
    must be ordinary finite JSON values. Duplicate source keys are ambiguous.
    """
    if type(raw) is not bytes:
        raise SourceVerificationError("raw_instance_bytes must be original bytes")

    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise SourceVerificationError("raw instance JSON contains duplicate keys")
            result[key] = value
        return result

    def nonfinite(value):
        raise SourceVerificationError("raw instance JSON contains a nonfinite constant: " + value)

    def ordinary(value):
        pending, seen = [value], set()
        while pending:
            item = pending.pop()
            if type(item) in (dict, list):
                if id(item) in seen:
                    continue
                seen.add(id(item))
                if type(item) is dict:
                    if any(type(key) is not str for key in item):
                        raise SourceVerificationError("raw-instance contract requires string JSON object keys")
                    pending.extend(item.values())
                else:
                    pending.extend(item)
            elif item is None or type(item) in (str, bool, int):
                continue
            elif type(item) is float and math.isfinite(item):
                continue
            else:
                raise SourceVerificationError("raw-instance contract requires ordinary finite JSON values")

    try:
        text = raw.decode("utf-8", errors="strict")
        parsed = json.loads(text, object_pairs_hook=object_pairs, parse_constant=nonfinite)
        ordinary(instance)
        ordinary(parsed)
        if type(instance) is not dict or type(parsed) is not dict:
            raise SourceVerificationError("raw instance JSON must be an object")
        supplied_ordered = json.dumps(instance, ensure_ascii=False, allow_nan=False,
                                      sort_keys=False, separators=(",", ":")).encode("utf-8")
        parsed_ordered = json.dumps(parsed, ensure_ascii=False, allow_nan=False,
                                    sort_keys=False, separators=(",", ":")).encode("utf-8")
    except (UnicodeError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise SourceVerificationError("invalid original instance JSON: " + str(exc)) from exc
    if supplied_ordered != parsed_ordered:
        raise SourceVerificationError("raw instance JSON differs in typed values or dictionary order")
    return text, _hash_bytes(raw), _hash_bytes(parsed_ordered)


def checker_profile(source: str | bytes) -> dict:
    """Static description, not a claim that every advertised path is runnable."""
    tree = ast.parse(source)
    functions = {node.name: node for node in tree.body
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append(node.module or "")
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name.startswith("_FRONTIEROR_") or name.startswith("_REQUIRED_"):
                try:
                    constants[name] = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    pass
    return {"main_available": "main" in functions,
            "function_signatures": {name: [arg.arg for arg in node.args.args]
                                    for name, node in functions.items()},
            "imports": sorted(set(imports)),
            "release_contract_constants": constants,
            "potential_weak_checker_functions": [name for name in functions
                                                   if name in {"check_efficient_solution"}],
            "external_asset_or_solver_signals": sorted({
                name for name in imports
                if name == "solverless_witness" or name.startswith("scipy")
                or name == "gurobipy"}),
            "scope": "Static source structure only; actual execution remains fail-closed"}


class _VirtualFile:
    """An in-memory handle which cannot be used to access host files."""
    def __init__(self, fs, path, mode):
        self.fs, self.path, self.mode = fs, path, mode
        self.position, self.closed = 0, False

    def read(self, size=-1):
        if self.closed or "r" not in self.mode:
            raise SourceVerificationError("virtual file is not open for reading")
        text = self.fs.contents[self.path]
        stop = len(text) if size is None or size < 0 else min(len(text), self.position + int(size))
        result, self.position = text[self.position:stop], stop
        return result

    def readline(self, size=-1):
        text = self.fs.contents[self.path]
        stop = text.find("\n", self.position)
        stop = len(text) if stop < 0 else stop + 1
        if size is not None and size >= 0:
            stop = min(stop, self.position + int(size))
        return self.read(stop - self.position)

    def write(self, text):
        if self.closed or self.path != self.fs.result_path or "w" not in self.mode:
            raise SourceVerificationError("only the virtual result JSON is writable")
        if not isinstance(text, str):
            raise SourceVerificationError("virtual checker output must be text")
        current = self.fs.contents.get(self.path, "")
        if len(current) + len(text) > self.fs.max_output_chars:
            raise SourceVerificationError("checker output exceeds explicit size bound")
        self.fs.contents[self.path] = current + text
        return len(text)

    def close(self):
        self.closed = True

    def flush(self):
        return None

    def __safe_getattr__(self, name):
        from .ast_runtime import SafeCallable
        methods = {"read": self.read, "readline": self.readline,
                   "write": self.write, "close": self.close, "flush": self.flush}
        if name in methods:
            return SafeCallable(methods[name], name="virtual_file." + name)
        if name == "closed":
            return self.closed
        raise SourceVerificationError("virtual file attribute is not allowed: " + name)


class _VirtualFiles:
    instance_path = "/instance.json"
    candidate_path = "/candidate.json"
    result_path = "/result.json"

    def __init__(self, instance_text, candidate_text, *, max_output_chars=4 * 1024 * 1024):
        self.contents = {self.instance_path: instance_text, self.candidate_path: candidate_text}
        self.max_output_chars = max_output_chars
        self.accesses = []

    def open(self, path, mode="r", *args, **kwargs):
        from .ast_runtime import SafeContext
        if isinstance(path, _VirtualPath):
            path = str(path)
        if not isinstance(path, str) or "\x00" in path or "\\" in path:
            raise SourceVerificationError("checker requested an unsupported virtual path")
        path = str(PurePosixPath(path))
        if args or set(kwargs) - {"encoding", "errors", "newline"}:
            raise SourceVerificationError("unsupported virtual open options")
        if mode in {"r", "rt"} and path in {self.instance_path, self.candidate_path}:
            pass
        elif mode in {"w", "wt"} and path == self.result_path:
            self.contents[path] = ""
        else:
            raise SourceVerificationError("checker file access is not allowlisted: " + path)
        self.accesses.append({"path": path, "mode": mode})
        return SafeContext(value=_VirtualFile(self, path, mode))


class _VirtualParser:
    def __init__(self, fs):
        self.fs = fs
        self.arguments = {}

    def add_argument(self, *names, **options):
        dest = options.get("dest")
        if dest is None:
            selected = next((name for name in names if isinstance(name, str) and name.startswith("--")), None)
            dest = selected[2:].replace("-", "_") if selected else (names[0] if names else None)
        if not isinstance(dest, str) or dest.startswith("_"):
            raise SourceVerificationError("unsupported checker CLI argument")
        self.arguments[dest] = options.get("default")
        return None

    def parse_args(self, arguments=None, **kwargs):
        from .ast_runtime import SafeObject
        if arguments is not None or kwargs:
            raise SourceVerificationError("checker may only use the fixed virtual CLI")
        values = dict(self.arguments)
        aliases = {"instance_path": self.fs.instance_path, "solution_path": self.fs.candidate_path,
                   "result_path": self.fs.result_path, "instance": self.fs.instance_path,
                   "solution": self.fs.candidate_path, "output": self.fs.result_path}
        for name in values:
            if name in aliases:
                values[name] = aliases[name]
            elif values[name] is None:
                raise SourceVerificationError("unbound required checker CLI argument: " + name)
        return SafeObject(attributes=values)

    def __safe_getattr__(self, name):
        from .ast_runtime import SafeCallable
        if name in {"add_argument", "parse_args"}:
            return SafeCallable(getattr(self, name), name="virtual_parser." + name)
        raise SourceVerificationError("unsupported checker parser attribute: " + name)


class _SafeIterator:
    def __init__(self, iterator):
        self.iterator = iterator

    def __safe_iter__(self):
        return self.iterator


class _SafeDeque:
    def __init__(self, values=(), maxlen=None):
        if maxlen is not None and (type(maxlen) is not int or not 0 <= maxlen <= 2_000_000):
            raise SourceVerificationError("deque size exceeds capability limit")
        self.values = deque(values, maxlen=maxlen)
        if len(self.values) > 2_000_000:
            raise SourceVerificationError("deque size exceeds capability limit")

    def __len__(self):
        return len(self.values)

    def __safe_iter__(self):
        return iter(self.values)

    def __safe_getitem__(self, key):
        return self.values[key]

    def __safe_getattr__(self, name):
        from .ast_runtime import SafeCallable
        if name not in {"append", "appendleft", "pop", "popleft", "clear", "extend", "extendleft"}:
            raise SourceVerificationError("deque attribute unavailable: " + name)
        def invoke(*args):
            result = getattr(self.values, name)(*args)
            if len(self.values) > 2_000_000:
                raise SourceVerificationError("deque size exceeds capability limit")
            return result
        return SafeCallable(invoke, name="deque." + name)


class _VirtualPath:
    def __init__(self, value, fs):
        if not isinstance(value, (str, _VirtualPath)):
            raise SourceVerificationError("virtual Path only accepts text paths")
        self.value, self.fs = posixpath.normpath(str(value)), fs

    def __str__(self):
        return self.value

    def __truediv__(self, value):
        return _VirtualPath(posixpath.join(self.value, str(value)), self.fs)

    def __safe_getattr__(self, name):
        from .ast_runtime import SafeCallable
        if name == "parent":
            return _VirtualPath(posixpath.dirname(self.value), self.fs)
        if name in {"name", "stem", "suffix", "parts"}:
            return getattr(PurePosixPath(self.value), name)
        if name == "resolve":
            return SafeCallable(lambda **kwargs: self, name="virtual_path.resolve")
        if name == "joinpath":
            return SafeCallable(lambda *values: _VirtualPath(posixpath.join(self.value, *map(str, values)), self.fs),
                                name="virtual_path.joinpath")
        raise SourceVerificationError("virtual Path attribute unavailable: " + name)


_REGEX_PATTERNS = {r"^([A-Za-z_]+)\[([^]]+)\]$",
                   r"X_item(\d+)_machine(\d+)_period(\d+)",
                   r"I_item(\d+)_period(\d+)", r"Y_item(\d+)_machine(\d+)_period(\d+)"}


class _SafeMatch:
    def __init__(self, value):
        self.value = value

    def __safe_getattr__(self, name):
        from .ast_runtime import SafeCallable
        if name in {"group", "groups", "start", "end", "span"}:
            return SafeCallable(getattr(self.value, name), name="regex_match." + name)
        raise SourceVerificationError("regex match attribute unavailable: " + name)


class _SafeRegex:
    def __init__(self, pattern):
        if pattern not in _REGEX_PATTERNS:
            raise SourceVerificationError("regex pattern is not in the reviewed checker whitelist")
        self.pattern = re.compile(pattern)

    def match(self, value):
        if not isinstance(value, str) or len(value) > 4096:
            raise SourceVerificationError("regex input exceeds the reviewed name bound")
        result = self.pattern.match(value)
        return None if result is None else _SafeMatch(result)

    def __safe_getattr__(self, name):
        from .ast_runtime import SafeCallable
        if name == "match":
            return SafeCallable(self.match, name="reviewed_regex.match")
        raise SourceVerificationError("regex attribute unavailable: " + name)


class _SafeRandom:
    def __init__(self, seed=None):
        if seed is None or not isinstance(seed, (int, float, str, bytes)):
            raise SourceVerificationError("unsupported deterministic random seed")
        self.random = random.Random(seed)

    def __safe_getattr__(self, name):
        from .ast_runtime import SafeCallable
        if name in {"randint", "uniform", "random", "choice", "shuffle", "sample", "choices", "randrange"}:
            return SafeCallable(getattr(self.random, name), name="seeded_random." + name)
        raise SourceVerificationError("random capability unavailable: " + name)


class _SafeDecimal:
    def __init__(self, value=0):
        self.value = value.value if isinstance(value, _SafeDecimal) else decimal.Decimal(value)

    @staticmethod
    def unwrap(value):
        return value.value if isinstance(value, _SafeDecimal) else value

    def __add__(self, other): return _SafeDecimal(self.value + self.unwrap(other))
    def __radd__(self, other): return _SafeDecimal(self.unwrap(other) + self.value)
    def __sub__(self, other): return _SafeDecimal(self.value - self.unwrap(other))
    def __rsub__(self, other): return _SafeDecimal(self.unwrap(other) - self.value)
    def __mul__(self, other): return _SafeDecimal(self.value * self.unwrap(other))
    def __rmul__(self, other): return _SafeDecimal(self.unwrap(other) * self.value)
    def __truediv__(self, other): return _SafeDecimal(self.value / self.unwrap(other))
    def __rtruediv__(self, other): return _SafeDecimal(self.unwrap(other) / self.value)
    def __abs__(self): return _SafeDecimal(abs(self.value))
    def __neg__(self): return _SafeDecimal(-self.value)
    def __float__(self): return float(self.value)
    def __str__(self): return str(self.value)
    def __bool__(self): return bool(self.value)
    def __eq__(self, other): return self.value == self.unwrap(other)
    def __lt__(self, other): return self.value < self.unwrap(other)
    def __le__(self, other): return self.value <= self.unwrap(other)
    def __gt__(self, other): return self.value > self.unwrap(other)
    def __ge__(self, other): return self.value >= self.unwrap(other)

    def __safe_getattr__(self, name):
        from .ast_runtime import SafeCallable
        if name == "sqrt":
            return SafeCallable(lambda: _SafeDecimal(self.value.sqrt()), name="decimal.sqrt")
        if name in {"is_finite", "is_nan", "is_zero"}:
            return SafeCallable(getattr(self.value, name), name="decimal." + name)
        raise SourceVerificationError("decimal attribute unavailable: " + name)


class _DecimalContext:
    def __init__(self, context):
        self.context = context

    def __safe_getattr__(self, name):
        if name == "prec": return self.context.prec
        raise SourceVerificationError("decimal context attribute unavailable")

    def __safe_setattr__(self, name, value):
        if name != "prec" or type(value) is not int or not 1 <= value <= 4096:
            raise SourceVerificationError("decimal precision exceeds reviewed bound")
        self.context.prec = value


def _capabilities(source, fs, numeric_capabilities=None, source_modules=None):
    from .ast_runtime import SafeCallable, SafeObject
    wrap = lambda fn, name: SafeCallable(fn, name=name)
    identity_objects, identity_keys = [], {}

    def object_identity(value):
        key = id(value)
        if key not in identity_keys:
            if len(identity_objects) >= 2_000_000:
                raise SourceVerificationError("opaque object-identity capability limit exceeded")
            identity_objects.append(value)  # retain references to prevent ID reuse
            identity_keys[key] = len(identity_objects)
        return identity_keys[key]

    def json_load(handle, **kwargs):
        if not isinstance(handle, _VirtualFile) or kwargs:
            raise SourceVerificationError("json.load requires an allowlisted virtual input")
        return json.loads(handle.read())

    def json_dump(value, handle, **kwargs):
        if not isinstance(handle, _VirtualFile) or handle.path != fs.result_path:
            raise SourceVerificationError("json.dump only writes the virtual result")
        if set(kwargs) - {"indent", "ensure_ascii", "sort_keys", "allow_nan", "separators"}:
            raise SourceVerificationError("unsupported JSON serialization option")
        kwargs["allow_nan"] = False
        return handle.write(json.dumps(value, **kwargs))

    def json_loads(value, **kwargs):
        if kwargs:
            raise SourceVerificationError("JSON hooks are not available")
        return json.loads(value)

    def json_dumps(value, **kwargs):
        if set(kwargs) - {"indent", "ensure_ascii", "sort_keys", "allow_nan", "separators"}:
            raise SourceVerificationError("JSON hooks are not available")
        kwargs["allow_nan"] = False
        return json.dumps(value, **kwargs)

    def parser(*args, **kwargs):
        return _VirtualParser(fs)

    def exit_cli(code=0):
        raise _StopVirtualCLI(code)

    def default_dict(factory=None, *args, **kwargs):
        if isinstance(factory, SafeCallable):
            factory = factory.function
        return defaultdict(factory, *args, **kwargs)

    def counter(values=(), **kwargs):
        return Counter(values, **kwargs)

    def literal(value):
        if not isinstance(value, str) or len(value) > 4096:
            raise SourceVerificationError("literal-key parser requires bounded text")
        tree = ast.parse(value, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 1024:
            raise SourceVerificationError("literal-key parser node bound exceeded")
        return ast.literal_eval(tree)

    def local_context():
        from .ast_runtime import SafeContext
        context = decimal.localcontext()
        return SafeContext(enter=lambda: _DecimalContext(context.__enter__()), exit=context.__exit__)

    math_attributes = {name: getattr(math, name) for name in ("pi", "e", "inf", "nan", "tau")}
    for name in ("sqrt", "hypot", "floor", "ceil", "fabs", "isfinite", "isclose", "isnan", "isinf",
                 "exp", "log", "log2", "log10", "pow", "sin", "cos", "tan", "atan2", "fsum", "factorial", "comb"):
        math_attributes[name] = wrap(getattr(math, name), "math." + name)
    numeric = dict(numeric_capabilities or {})
    if numeric_capabilities is None:
        try:
            from .capture import build_numeric_capabilities
            numeric = dict(build_numeric_capabilities())
        except (ImportError, AttributeError):
            numeric = {}
    modules = {
        "math": SafeObject(attributes=math_attributes),
        "json": SafeObject(attributes={"load": wrap(json_load, "json.load"), "dump": wrap(json_dump, "json.dump"),
                                      "loads": wrap(json_loads, "json.loads"), "dumps": wrap(json_dumps, "json.dumps")}),
        "argparse": SafeObject(attributes={"ArgumentParser": wrap(parser, "argparse.ArgumentParser")}),
        "sys": SafeObject(attributes={"argv": ["checker.py", "--instance_path", fs.instance_path,
                                              "--solution_path", fs.candidate_path, "--result_path", fs.result_path],
                                     "exit": wrap(exit_cli, "sys.exit"),
                                     "float_info": SafeObject(attributes={"max": float.fromhex("0x1.fffffffffffffp+1023")})}),
        "pathlib": SafeObject(attributes={"Path": wrap(lambda value: _VirtualPath(value, fs), "virtual.Path")}),
        "ast": SafeObject(attributes={"literal_eval": wrap(literal, "data.literal_eval")}),
        "re": SafeObject(attributes={"compile": wrap(_SafeRegex, "reviewed_regex.compile"),
                                     "match": wrap(lambda pattern, value: _SafeRegex(pattern).match(value), "reviewed_regex.match")}),
        "random": SafeObject(attributes={"Random": wrap(_SafeRandom, "seeded_random.Random")}),
        "decimal": SafeObject(attributes={"Decimal": wrap(_SafeDecimal, "decimal.Decimal"),
                                          "localcontext": wrap(local_context, "decimal.localcontext")}),
        "collections": SafeObject(attributes={"Counter": wrap(counter, "collections.Counter"),
                                             "defaultdict": wrap(default_dict, "collections.defaultdict"),
                                             "deque": wrap(_SafeDeque, "collections.deque")}),
        "heapq": SafeObject(attributes={name: wrap(getattr(heapq, name), "heapq." + name)
                                        for name in ("heappush", "heappop", "heapify", "heappushpop", "heapreplace", "nlargest", "nsmallest")}),
        "itertools": SafeObject(attributes={name: wrap(lambda *args, _name=name, **kwargs:
                                                       _SafeIterator(getattr(itertools, _name)(*args, **kwargs)), "itertools." + name)
                                            for name in ("product", "combinations", "permutations", "chain", "repeat", "compress")}),
    }
    for alias in ("np", "numpy"):
        if alias in numeric:
            modules["numpy"] = numeric[alias]
            break
    for name, capability in (source_modules or {}).items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", name):
            raise SourceVerificationError("invalid additional checker module name")
        if name in modules or not isinstance(capability, SafeObject):
            raise SourceVerificationError("additional checker modules must be distinct explicit SafeObject namespaces")
        modules[name] = capability
    caps = {"open": wrap(fs.open, "virtual.open"),
            "print": wrap(lambda *args, **kwargs: None, "virtual.print"),
            "id": wrap(object_identity, "opaque_object_identity"),
            "__name__": "frontier_checker_restricted", "__file__": fs.checker_path}
    caps.update(modules)
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in modules:
                    caps[alias.asname or alias.name] = modules[alias.name]
        elif isinstance(node, ast.ImportFrom) and node.module in modules:
            module = modules[node.module]
            for alias in node.names:
                if alias.name == "*":
                    raise SourceVerificationError("wildcard imports are not a checker capability")
                try:
                    value = module.__safe_getattr__(alias.name)
                except Exception:
                    continue
                caps[alias.asname or alias.name] = value
    # Two source checkers precompile reviewed variable-name regexes at module
    # level. The generic AST loader deliberately skips call-valued globals;
    # provide only this narrow, literal reviewed capability without running it.
    for node in ast.parse(source).body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                and isinstance(node.value.func.value, ast.Name) and node.value.func.value.id == "re"
                and node.value.func.attr == "compile" and len(node.value.args) == 1
                and not node.value.keywords and isinstance(node.value.args[0], ast.Constant)):
            caps[node.targets[0].id] = _SafeRegex(node.value.args[0].value)
    return caps, modules


def verify_source_solution(checker_source: str | bytes, instance: dict, candidate: dict, *,
                           expected_source_sha256: str, task_id: str | None = None,
                           limits=None, numeric_capabilities: dict | None = None,
                           source_modules: dict[str, Any] | None = None,
                           capability_bindings: dict | None = None,
                           numerical_context=None,
                           raw_instance_bytes: bytes | None = None) -> SourceVerificationResult:
    """Run the complete source CLI in the restricted interpreter, never Python.

    Unknown imports/calls, missing external witnesses, unsupported numerical
    subsolvers, invalid output and resource exhaustion all remain unverified.
    The caller must bind ``expected_source_sha256`` to the acquisition manifest.
    ``raw_instance_bytes`` optionally preserves original UTF-8 text, whitespace
    and object order. Its parsed typed values and every object order must match
    the supplied instance. The default continues to use canonical JSON.
    """
    payload = checker_source if isinstance(checker_source, bytes) else checker_source.encode("utf-8")
    digest = _hash_bytes(payload)
    if not isinstance(expected_source_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_source_sha256):
        raise SourceVerificationError("a pinned source checker SHA-256 is required")
    if digest != expected_source_sha256:
        raise SourceVerificationError("source checker SHA-256 mismatch")
    checker_source = payload.decode("utf-8-sig")
    inst, inst_text = _strict_json(instance, label="instance")
    cand, cand_text = _strict_json(candidate, label="candidate")
    if not isinstance(inst, dict) or not isinstance(cand, dict):
        raise SourceVerificationError("instance and candidate must be JSON objects")
    instance_io_text, raw_instance_sha, ordered_instance_sha = inst_text, None, None
    if raw_instance_bytes is not None:
        instance_io_text, raw_instance_sha, ordered_instance_sha = _original_instance_json(instance, raw_instance_bytes)
    if task_id is not None and (not isinstance(task_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", task_id)):
        raise SourceVerificationError("task_id must be a source identifier")
    bindings, _ = _strict_json(capability_bindings or {}, label="capability bindings")
    if bindings.get("numerical_source_checker_enabled") is True and numerical_context is None:
        raise SourceVerificationError("enabled numerical source checker requires its deadline/evidence context")
    if numerical_context is not None:
        from .verification_numerical import NumericalCheckerSession
        if not isinstance(numerical_context, NumericalCheckerSession):
            raise SourceVerificationError("numerical checker context must be the actual capability session")
        if any(bindings.get(key) != value for key, value in numerical_context.bindings.items()):
            raise SourceVerificationError("numerical checker context differs from declared capability binding")
    bound_sparse_instance = bindings.get("source_sparse_instance_canonical_sha256")
    if bound_sparse_instance is not None and bound_sparse_instance != _hash_bytes(inst_text.encode("utf-8")):
        raise SourceVerificationError("sparse checker capability is bound to a different source instance")
    provenance = {"task_id": task_id, "checker_sha256": digest,
                  "instance_sha256": _hash_bytes(inst_text.encode()),
                  "candidate_sha256": _hash_bytes(cand_text.encode()),
                  "upstream_python_imported_or_executed": False,
                  "reference_AST_interpreted": True,
                  "evaluation": "restricted_AST_original_main",
                  "reference_result_capability_available": False,
                  "additional_capability_bindings": bindings}
    if raw_instance_bytes is not None:
        provenance.update(instance_raw_sha256=raw_instance_sha,
                          instance_ordered_sha256=ordered_instance_sha,
                          instance_canonical_sha256=_hash_bytes(inst_text.encode("utf-8")),
                          instance_virtual_input="original_utf8_json_text")
    fs = _VirtualFiles(instance_io_text, cand_text)
    fs.checker_path = "/frontier/" + (task_id or "task") + "/feasibility_check.py"
    interpreter = None
    try:
        profile = checker_profile(checker_source)
        paths_signature = profile["function_signatures"].get("check_feasibility") == ["instance_path", "solution_path", "result_path"]
        if not profile["main_available"] and not paths_signature:
            return SourceVerificationResult("unsupported", None, "none", ["source checker has no supported main entry"],
                                            blocked_capabilities=["checker_main_entry"], provenance=provenance)
        from .ast_runtime import Interpreter
        capabilities, allowed_imports = _capabilities(checker_source, fs, numeric_capabilities, source_modules)
        kwargs = {"capabilities": capabilities, "allowed_imports": allowed_imports}
        if limits is not None:
            kwargs["limits"] = limits
        interpreter = Interpreter(**kwargs).load(checker_source)
        try:
            if profile["main_available"]:
                interpreter.call("main")
            else:
                interpreter.call("check_feasibility", fs.instance_path, fs.candidate_path, fs.result_path)
        except _StopVirtualCLI as stop:
            if stop.code not in (None, 0):
                raise SourceVerificationError("source checker exited nonzero: " + str(stop.code))
        text = fs.contents.get(fs.result_path)
        if text is None:
            raise SourceVerificationError("source checker did not write a result")
        result = json.loads(text)
        if not isinstance(result, dict) or type(result.get("feasible")) is not bool:
            raise SourceVerificationError("source checker result needs an explicit boolean feasible field")
        # A checker which emits NaN/Inf or arbitrary objects is not an accepted
        # result even when it happens to include feasible=true.
        result, _ = _strict_json(result, label="checker result")
        violations = result.get("violations", [])
        if not isinstance(violations, list):
            raise SourceVerificationError("checker violations must be a list")
        if result["feasible"] and (violations or result.get("violated_constraints")):
            raise SourceVerificationError("source checker emitted inconsistent feasible/violation fields")
        calls = getattr(interpreter, "called_functions", {})
        call_names = sorted(calls if isinstance(calls, (dict, set, list, tuple)) else [])
        weak = set(profile["potential_weak_checker_functions"])
        weak_called = weak.intersection(call_names)
        if weak and not call_names:
            weak_called = weak
        reported = cand.get("objective_value")
        reported = float(reported) if type(reported) in (int, float) and math.isfinite(reported) else None
        objective = next((result[key] for key in ("objective_recomputed", "recomputed_objective", "true_objective")
                          if type(result.get(key)) in (int, float) and math.isfinite(result[key])), None)
        provenance["virtual_file_accesses"] = fs.accesses
        provenance["ast_steps"] = interpreter.steps
        provenance["ast_operation_limit"] = interpreter.limits.max_steps
        contract_checked = any(name in call_names for name in ("_frontieror_validate_solution_contract", "_validate_solution_contract"))
        if not contract_checked:
            # Interpreter versions without call audit may still execute the
            # original main; make the narrower unknown explicit.
            contract_checked = False
        # Keep the legacy result field for callers, but state its exact scope:
        # inline contract checks do not call either named guard, while calling
        # a guard does not prove that its schema is complete.
        provenance["named_contract_guard_observed"] = contract_checked
        provenance["source_contract_checked_scope"] = "named_release_guard_call_observed_only"
        if numerical_context is not None:
            numerical = numerical_context.snapshot()
            provenance["numerical_source_verification"] = numerical
            if numerical["unknown"]:
                return SourceVerificationResult("numerical_unknown", None,
                                                "source_verification_numerical_subproblem_unresolved",
                                                ["source verification subproblem or total deadline is unresolved"],
                                                objective=objective, reported_objective=reported,
                                                original_checker_feasible=result["feasible"],
                                                source_contract_checked=contract_checked,
                                                blocked_capabilities=["completed_numerical_source_verification"],
                                                original_result=result, provenance=provenance,
                                                interpreted_source_functions=call_names)
            if (numerical["numerical_calls"] and
                    numerical_context.bindings["numerical_source_checker_native_binding"].get("mode") == "fixture"):
                return SourceVerificationResult("fixture_only", None, "pure_fake_numerical_source_execution",
                                                ["injected numerical fixtures do not verify or refute a source candidate"],
                                                objective=objective, reported_objective=reported,
                                                original_checker_feasible=result["feasible"],
                                                source_contract_checked=contract_checked,
                                                original_result=result, provenance=provenance,
                                                interpreted_source_functions=call_names)
        if weak_called and result["feasible"]:
            return SourceVerificationResult("scope_incomplete", None, "original_checker_weak_path",
                                            ["source checker used a decision-incomplete acceptance path"],
                                            reported_objective=reported, original_checker_feasible=True,
                                            source_contract_checked=contract_checked,
                                            blocked_capabilities=["full_primal_source_verification"],
                                            original_result=result, provenance=provenance,
                                            interpreted_source_functions=call_names)
        return SourceVerificationResult("verified" if result["feasible"] else "rejected", result["feasible"],
                                        "original_source_checker_declared_rules", [str(item) for item in violations],
                                        objective=objective, reported_objective=reported,
                                        original_checker_feasible=result["feasible"],
                                        source_contract_checked=contract_checked,
                                        original_result=result, provenance=provenance,
                                        interpreted_source_functions=call_names)
    except Exception as exc:
        # No exception or unsupported operation is converted into a pass.  A
        # caller can distinguish this from a checker-confirmed rejection.
        label = type(exc).__name__ + ": " + str(exc)[:1000]
        if interpreter is not None:
            provenance["ast_steps"] = interpreter.steps
            provenance["ast_operation_limit"] = interpreter.limits.max_steps
        status = "unverified"
        if numerical_context is not None:
            numerical = numerical_context.snapshot()
            provenance["numerical_source_verification"] = numerical
            if numerical["unknown"]:
                status = "numerical_unknown"
        return SourceVerificationResult(status, None, "none", [label],
                                        blocked_capabilities=[type(exc).__name__], provenance=provenance)


# A short alias for callers which already establish the source-solution role.
verify_source = verify_source_solution
