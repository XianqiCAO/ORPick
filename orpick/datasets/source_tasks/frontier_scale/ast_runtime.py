"""A bounded interpreter for source mathematics, never a Python executor.

The source program is parsed with :mod:`ast`.  Imports, arbitrary attributes,
files, dynamic compilation and arbitrary Python calls are unavailable.  A
caller grants named capabilities explicitly, through ``SafeCallable`` and
``SafeObject`` or the small ``__safe_*__`` object protocol below.  Unknown
operations fail closed.  This is an adaptation primitive, not a claim that a
captured reference formulation faithfully solves its original business task.

Protocol objects are trusted, locally authored capabilities.  Source-defined
classes are unsupported.  Public attribute access goes through
``__safe_getattr__(name)`` / ``__safe_setattr__(name, value)``; item access and
iteration may use ``__safe_getitem__``, ``__safe_setitem__`` and
``__safe_iter__``.  Context managers may expose ``__safe_enter__`` and
``__safe_exit__``.  A method returned by an explicit safe attribute protocol is
automatically wrapped as a callable capability.  Every other Python callable
must be explicitly wrapped.
"""
from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
import math
import operator
import re
import string
from typing import Any, Callable, Mapping


class ASTError(RuntimeError):
    """A source adaptation rejection; source exception handlers cannot hide it."""


class ASTUnsupportedError(ASTError):
    pass


class ASTLimitError(ASTError):
    pass


class ASTExecutionError(ASTError):
    pass


class ASTBoundary(BaseException):
    """A deliberate trusted boundary (for example, first optimize capture)."""


def _fatal(exception):
    """Locally defined adaptation failures must not become source fallbacks."""
    return isinstance(exception, ASTError) or bool(getattr(type(exception), "__frontier_fatal__", False))


@dataclass(frozen=True)
class Limits:
    max_steps: int = 20_000_000
    max_collection: int = 2_000_000
    max_call_depth: int = 64
    max_while_iterations: int = 1_000_000
    max_int_bits: int = 4096
    max_string_length: int = 4_000_000

    def __post_init__(self):
        for name, value in self.__dict__.items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class SafeCallable:
    function: Callable
    name: str | None = None
    python_type: type | None = None
    fatal_errors: bool = False

    def __post_init__(self):
        if not callable(self.function):
            raise TypeError("SafeCallable needs a trusted Python callable")


class _FatalSafeCallable(SafeCallable):
    """Upgrade errors without erasing a trusted callable's object protocols."""

    __frontier_math_capability__ = True

    def __init__(self, capability, name):
        super().__init__(capability.function, capability.name or name,
                         capability.python_type, fatal_errors=True)
        object.__setattr__(self, "_capability", capability)


class SafeObject:
    """An explicit namespace; unspecified and private attributes are rejected."""

    def __init__(self, attributes: Mapping[str, Any] | None = None, *, writable=False, **extra):
        self._attributes = dict(attributes or {})
        self._attributes.update(extra)
        self._writable = writable

    def __safe_getattr__(self, name):
        if name.startswith("_") or name not in self._attributes:
            raise ASTUnsupportedError(f"capability attribute unavailable: {name}")
        return self._attributes[name]

    def __safe_hasattr__(self, name):
        if name.startswith("_"):
            raise ASTUnsupportedError(f"private capability attribute probe is forbidden: {name}")
        if name not in self._attributes and getattr(type(self), "__frontier_math_capability__", False):
            raise ASTUnsupportedError(f"mathematical capability attribute unavailable: {name}")
        return name in self._attributes

    def __safe_setattr__(self, name, value):
        allowed = self._writable is True or (
            isinstance(self._writable, (set, frozenset, tuple, list)) and name in self._writable)
        if name.startswith("_") or not allowed:
            raise ASTUnsupportedError(f"capability attribute is not writable: {name}")
        self._attributes[name] = value


class SafeContext:
    def __init__(self, value=None, *, enter=None, exit=None):
        self.value = value
        self.enter = enter
        self.exit = exit


class _Control(BaseException):
    pass


class _Return(_Control):
    def __init__(self, value):
        self.value = value


class _Break(_Control):
    pass


class _Continue(_Control):
    pass


class _Env:
    def __init__(self, values=None, parent=None, global_env=None):
        self.values = dict(values or {})
        self.parent = parent
        self.global_env = global_env or (parent.global_env if parent else self)
        self.global_names = set()
        self.nonlocal_names = set()

    def get(self, name):
        if name in self.global_names:
            if name in self.global_env.values:
                return self.global_env.values[name]
            raise NameError(name)
        if name in self.values:
            return self.values[name]
        if self.parent is not None:
            return self.parent.get(name)
        raise NameError(name)

    def set(self, name, value):
        if name in self.global_names:
            self.global_env.values[name] = value
        elif name in self.nonlocal_names:
            scope = self.parent
            while scope is not None and scope is not self.global_env:
                if name in scope.values:
                    scope.values[name] = value
                    return
                scope = scope.parent
            raise ASTExecutionError(f"unbound nonlocal: {name}")
        else:
            self.values[name] = value


class InterpretedFunction:
    def __init__(self, interpreter, node, closure):
        self.interpreter, self.node, self.closure = interpreter, node, closure
        self.defaults = [interpreter._expr(x, closure) for x in node.args.defaults]
        self.kw_defaults = [None if x is None else interpreter._expr(x, closure)
                            for x in node.args.kw_defaults]
        self.name = getattr(node, "name", "<lambda>")

    def __call__(self, *args, **kwargs):
        # Trusted adapters such as sorting keys may call this object.  The body
        # still runs through the same bounded interpreter.
        return self.interpreter._function_call(self, args, kwargs)


_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
           ast.Mod: operator.mod, ast.Pow: operator.pow, ast.BitOr: operator.or_,
           ast.BitAnd: operator.and_, ast.BitXor: operator.xor,
           ast.LShift: operator.lshift, ast.RShift: operator.rshift,
           ast.MatMult: operator.matmul}
_AUGMENTED = {ast.Add: operator.iadd, ast.Sub: operator.isub, ast.Mult: operator.imul,
              ast.Div: operator.itruediv, ast.FloorDiv: operator.ifloordiv,
              ast.Mod: operator.imod, ast.Pow: operator.ipow, ast.BitOr: operator.ior,
              ast.BitAnd: operator.iand, ast.BitXor: operator.ixor,
              ast.LShift: operator.ilshift, ast.RShift: operator.irshift,
              ast.MatMult: operator.imatmul}
_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
            ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
            ast.Is: operator.is_, ast.IsNot: operator.is_not,
            ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}
_CONTAINERS = (list, tuple, dict, set, frozenset, range, str, bytes)
_DICT_VIEWS = (type({}.keys()), type({}.values()), type({}.items()))


class Interpreter:
    def __init__(self, capabilities: Mapping[str, Any] | None = None, limits: Limits | None = None,
                 *, filename="<source>", allowed_imports: Mapping[str, Any] | None = None):
        self.limits = limits or Limits()
        self.filename = filename
        self.steps = 0
        self.call_depth = 0
        self.functions: dict[str, InterpretedFunction] = {}
        self.called_functions = Counter()
        self.skipped_top_level: list[dict] = []
        self.injected_function_overrides: list[str] = []
        self._item_types: set[type] = set()
        self.allowed_imports = dict(allowed_imports or {})
        self._env = _Env(self._builtins())
        # Trusted replay adapters validate both names and identities before
        # reusing a runtime.  Capture the original builtins before any caller
        # capabilities override them; an identity set alone misses name swaps.
        self._initial_builtin_bindings = dict(self._env.values)
        self._initial_builtin_objects = tuple(self._env.values.values())
        self._capability_names = set(capabilities or {})
        self._env.values.update(dict(capabilities or {}))
        self.globals = self._env.values
        self.module = None

    def register_item_type(self, cls):
        """Grant trusted adapter-produced arrays indexing, assignment and iteration."""
        if not isinstance(cls, type):
            raise TypeError("item capability must be an explicit Python type")
        self._item_types.add(cls)
        return self

    def _tick(self, node=None, count=1):
        self.steps += count
        if self.steps > self.limits.max_steps:
            self._reject(ASTLimitError, "AST operation budget exhausted", node)

    def _reject(self, cls, message, node=None):
        where = f"{self.filename}:{getattr(node, 'lineno', '?')}"
        raise cls(f"{where}: {message}")

    def _checked(self, value):
        if type(value) is int and value.bit_length() > self.limits.max_int_bits:
            raise ASTLimitError("integer bit budget exceeded")
        if isinstance(value, (str, bytes)) and len(value) > self.limits.max_string_length:
            raise ASTLimitError("string length budget exceeded")
        if isinstance(value, _CONTAINERS + _DICT_VIEWS) and len(value) > self.limits.max_collection:
            raise ASTLimitError("collection length budget exceeded")
        return value

    @staticmethod
    def _protocol(value, name):
        # Look up protocol on the trusted type, not through instance-provided
        # arbitrary attribute access.  Source cannot define a class.
        if isinstance(value, _FatalSafeCallable):
            value = value._capability
        method = getattr(type(value), name, None)
        return None if method is None else lambda *args: method(value, *args)

    def _truth(self, value):
        if getattr(type(value), "__frontier_symbolic__", False):
            raise ASTUnsupportedError("symbolic expression cannot decide Python control flow")
        return bool(value)

    @staticmethod
    def _symbolic(value):
        return bool(getattr(type(value), "__frontier_symbolic__", False))

    def _iter(self, value):
        protocol = self._protocol(value, "__safe_iter__")
        if protocol is not None:
            iterator = iter(protocol())
        elif isinstance(value, _CONTAINERS + _DICT_VIEWS) or type(value) in self._item_types:
            self._checked(value)
            iterator = iter(value)
        elif isinstance(value, _SafeGenerator):
            iterator = iter(value)
        else:
            raise ASTUnsupportedError(f"iteration unavailable for {type(value).__name__}")
        for count, item in enumerate(iterator, 1):
            self._tick()
            if count > self.limits.max_collection:
                raise ASTLimitError("iteration length budget exceeded")
            yield item

    def _list(self, iterable=()):
        return self._checked(list(self._iter(iterable)))

    def _tuple(self, iterable=()):
        return self._checked(tuple(self._iter(iterable)))

    def _set(self, iterable=()):
        return self._checked(set(self._iter(iterable)))

    def _dict(self, iterable=(), **kwargs):
        if isinstance(iterable, dict):
            result = dict(iterable)
        else:
            result = dict(self._iter(iterable))
        result.update(kwargs)
        return self._checked(result)

    def _sum(self, iterable, start=0):
        value = start
        for term in self._iter(iterable):
            value = self._binary(ast.Add(), value, term)
        return value

    def _extreme(self, which, *values, key=None, default=...):
        if len(values) == 1:
            items = self._list(values[0])
        else:
            if default is not ...:
                raise TypeError("default is only valid for one iterable")
            items = list(values)
        if not items:
            if default is ...:
                raise ValueError("empty extreme")
            return default
        key_fn = None if key is None else lambda value: self._call(key, (value,), {})
        return which(items, key=key_fn)

    def _sorted(self, iterable, *, key=None, reverse=False):
        key_fn = None if key is None else lambda value: self._call(key, (value,), {})
        return sorted(self._list(iterable), key=key_fn, reverse=self._truth(reverse))

    def _isinstance(self, value, kinds):
        def unwrap(item):
            if isinstance(item, SafeCallable) and item.python_type is not None:
                return item.python_type
            if isinstance(item, tuple):
                return tuple(unwrap(x) for x in item)
            if isinstance(item, type) and issubclass(item, Exception):
                return item
            raise ASTUnsupportedError("isinstance type is not an allowed builtin")
        return isinstance(value, unwrap(kinds))

    def _hasattr(self, value, name):
        """Probe only granted public attributes, never hide a math rejection.

        Mathematical providers may explicitly distinguish absent optional
        snapshot fields with ``__safe_hasattr__``.  Their unknown APIs and all
        other adaptation failures remain fatal, rather than selecting a source
        branch that silently omits mathematical work.
        """
        if not isinstance(name, str):
            raise TypeError("hasattr attribute name must be a string")
        if name.startswith("_"):
            raise ASTUnsupportedError(f"private attribute probe is forbidden: {name}")
        mathematical = bool(getattr(type(value), "__frontier_math_capability__", False))
        protocol = self._protocol(value, "__safe_hasattr__")
        if protocol is not None:
            try:
                result = protocol(name)
            except Exception as error:
                if _fatal(error):
                    raise
                if mathematical:
                    raise ASTUnsupportedError(f"mathematical attribute probe rejected: {name}: {error}") from error
                raise
            if type(result) is not bool:
                raise ASTUnsupportedError("safe attribute probe must return a boolean")
            return result
        try:
            self._attribute(value, name)
        except ASTUnsupportedError:
            if not mathematical and (isinstance(value, _CONTAINERS) or value is None or type(value) in (bool, int, float)):
                return False
            raise
        except AttributeError:
            if mathematical:
                raise ASTUnsupportedError(f"mathematical attribute unavailable: {name}")
            return False
        return True

    def _builtins(self):
        def safe_range(*args):
            return self._checked(range(*args))

        def safe_enumerate(iterable, start=0):
            return _SafeGenerator(lambda: enumerate(self._iter(iterable), start))

        def safe_zip(*iterables, strict=False):
            return _SafeGenerator(lambda: zip(*(self._iter(x) for x in iterables), strict=strict))

        def safe_reversed(iterable):
            return _SafeGenerator(lambda: reversed(self._list(iterable)))

        def safe_all(iterable):
            return all(self._truth(x) for x in self._iter(iterable))

        def safe_any(iterable):
            return any(self._truth(x) for x in self._iter(iterable))

        def safe_next(iterator, default=...):
            if not isinstance(iterator, _SafeGenerator):
                raise ASTUnsupportedError("next needs an explicitly safe iterator")
            self._tick()
            try:
                value = next(iter(iterator))
            except StopIteration:
                if default is ...:
                    raise
                return default
            iterator.taken += 1
            if iterator.taken > self.limits.max_collection:
                raise ASTLimitError("iterator length budget exceeded")
            return self._checked(value)

        def safe_map(function, *iterables):
            if not iterables:
                raise TypeError("map needs at least one iterable")
            return _SafeGenerator(lambda: (self._call(function, values, {}) for values in
                                          zip(*(self._iter(x) for x in iterables))))

        result = {
            "abs": SafeCallable(abs), "round": SafeCallable(round), "len": SafeCallable(len),
            "sum": SafeCallable(self._sum), "min": SafeCallable(lambda *a, **k: self._extreme(min, *a, **k)),
            "max": SafeCallable(lambda *a, **k: self._extreme(max, *a, **k)),
            "range": SafeCallable(safe_range), "enumerate": SafeCallable(safe_enumerate),
            "zip": SafeCallable(safe_zip), "reversed": SafeCallable(safe_reversed),
            "iter": SafeCallable(lambda values: _SafeGenerator(lambda: self._iter(values))),
            "next": SafeCallable(safe_next), "map": SafeCallable(safe_map),
            "sorted": SafeCallable(self._sorted), "all": SafeCallable(safe_all), "any": SafeCallable(safe_any),
            "list": SafeCallable(self._list, python_type=list),
            "tuple": SafeCallable(self._tuple, python_type=tuple),
            "dict": SafeCallable(self._dict, python_type=dict),
            "set": SafeCallable(self._set, python_type=set),
            "frozenset": SafeCallable(lambda x=(): frozenset(self._iter(x)), python_type=frozenset),
            "int": SafeCallable(int, python_type=int), "float": SafeCallable(float, python_type=float),
            "bool": SafeCallable(self._truth, python_type=bool), "str": SafeCallable(str, python_type=str),
            "isinstance": SafeCallable(self._isinstance), "hasattr": SafeCallable(self._hasattr),
        }
        for cls in (Exception, ValueError, TypeError, KeyError, IndexError, ZeroDivisionError,
                    ArithmeticError, AssertionError, RuntimeError, FileNotFoundError, OSError,
                    NotImplementedError, StopIteration):
            result[cls.__name__] = cls
        return result

    def load(self, source: str, *, filename=None):
        if filename is not None:
            self.filename = filename
        self.module = ast.parse(source, filename=self.filename)
        # Definitions and declarative constants retain source order so defaults
        # see their earlier constants.  Function bodies remain unevaluated and
        # mutually referenced helpers resolve after module loading completes.
        # Only declarative, call-free constants are evaluated at module level.
        # Repository path discovery, logging boilerplate and __main__ are not
        # executed.  A needed but unavailable global will reject at call time.
        for node in self.module.body:
            if isinstance(node, ast.FunctionDef):
                if node.decorator_list:
                    self._reject(ASTUnsupportedError, "source decorators are unsupported", node)
                function = InterpretedFunction(self, node, self._env)
                self.functions[node.name] = function
                if node.name in self._capability_names:
                    self.injected_function_overrides.append(node.name)
                else:
                    self._env.values[node.name] = function
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                try:
                    self._import(node, self._env)
                except ASTUnsupportedError as exc:
                    self.skipped_top_level.append({"line": node.lineno, "kind": type(node).__name__,
                                                   "reason": str(exc)})
                continue
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                value = node.value
                if value is not None and not any(isinstance(x, (ast.Call, ast.Await, ast.Yield,
                                                                 ast.NamedExpr, ast.Lambda)) for x in ast.walk(value)):
                    try:
                        self._stmt(node, self._env)
                    except ASTLimitError:
                        raise
                    except (ASTUnsupportedError, NameError, AttributeError) as exc:
                        self.skipped_top_level.append({"line": node.lineno, "kind": type(node).__name__,
                                                       "reason": str(exc)})
                    continue
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue
            self.skipped_top_level.append({"line": getattr(node, "lineno", None),
                                           "kind": type(node).__name__, "reason": "module execution disabled"})
        return self

    def _import(self, node, env):
        """Bind pre-granted namespaces; never invoke Python import machinery."""
        if isinstance(node, ast.Import):
            staged = {}
            for alias in node.names:
                if alias.name not in self.allowed_imports:
                    self._reject(ASTUnsupportedError, f"module capability unavailable: {alias.name}", node)
                if "." in alias.name and not alias.asname:
                    self._reject(ASTUnsupportedError, "dotted module binding needs an explicit alias", node)
                staged[alias.asname or alias.name] = self.allowed_imports[alias.name]
            for name, value in staged.items():
                env.set(name, value)
            return
        if node.level or node.module not in self.allowed_imports:
            self._reject(ASTUnsupportedError, f"module capability unavailable: {node.module}", node)
        namespace = self.allowed_imports[node.module]
        staged = {}
        for alias in node.names:
            if alias.name == "*":
                self._reject(ASTUnsupportedError, "star imports are unavailable", node)
            staged[alias.asname or alias.name] = self._attribute(namespace, alias.name)
        for name, value in staged.items():
            env.set(name, value)

    def call(self, entry: str, *args, **kwargs):
        if entry not in self.functions:
            raise ASTUnsupportedError(f"source function unavailable: {entry}")
        return self._function_call(self.functions[entry], args, kwargs)

    def invoke(self, function, *args, **kwargs):
        """Invoke an interpreted closure or explicit trusted capability."""
        return self._call(function, args, kwargs)

    def _function_call(self, function, args, kwargs):
        self._tick(function.node)
        if self.call_depth >= self.limits.max_call_depth:
            raise ASTLimitError("function call depth budget exhausted")
        node = function.node
        self.called_functions[function.name] += 1
        arguments = node.args
        parameters = list(arguments.posonlyargs) + list(arguments.args)
        names = [p.arg for p in parameters]
        posonly = {p.arg for p in arguments.posonlyargs}
        bound = {}
        if len(args) > len(names) and arguments.vararg is None:
            raise TypeError(f"{function.name}: too many positional arguments")
        bound.update(zip(names, args))
        extras = {}
        for key, value in kwargs.items():
            if key in names and key not in posonly:
                if key in bound:
                    raise TypeError(f"{function.name}: duplicate argument {key}")
                bound[key] = value
            elif key in {p.arg for p in arguments.kwonlyargs}:
                bound[key] = value
            else:
                extras[key] = value
        first_default = len(names) - len(function.defaults)
        for index, name in enumerate(names):
            if name not in bound:
                if index < first_default:
                    raise TypeError(f"{function.name}: missing argument {name}")
                bound[name] = function.defaults[index - first_default]
        for index, parameter in enumerate(arguments.kwonlyargs):
            if parameter.arg not in bound:
                if arguments.kw_defaults[index] is None:
                    raise TypeError(f"{function.name}: missing keyword argument {parameter.arg}")
                bound[parameter.arg] = function.kw_defaults[index]
        if arguments.vararg:
            bound[arguments.vararg.arg] = tuple(args[len(names):])
        if arguments.kwarg:
            bound[arguments.kwarg.arg] = extras
        elif extras:
            raise TypeError(f"{function.name}: unknown keyword {next(iter(extras))}")
        env = _Env(bound, parent=function.closure)
        self.call_depth += 1
        try:
            if isinstance(node, ast.Lambda):
                return self._expr(node.body, env)
            self._block(node.body, env)
        except _Return as result:
            return result.value
        finally:
            self.call_depth -= 1
        return None

    def _call(self, function, args, kwargs):
        self._tick()
        if isinstance(function, SafeCallable):
            try:
                result = function.function(*args, **kwargs)
            except Exception as error:
                if _fatal(error):
                    raise
                owner = getattr(function.function, "__self__", None)
                mathematical = bool(getattr(type(owner), "__frontier_math_capability__", False))
                if function.fatal_errors or mathematical or any(self._symbolic(value) for value in (*args, *kwargs.values())):
                    raise ASTUnsupportedError(f"mathematical capability rejected: {function.name or 'call'}: {error}") from error
                raise
        elif isinstance(function, InterpretedFunction):
            result = self._function_call(function, args, kwargs)
        elif isinstance(function, type) and issubclass(function, Exception) and function in self._builtins().values():
            result = function(*args, **kwargs)
        else:
            raise ASTUnsupportedError("call target is not an explicitly granted capability")
        return self._checked(result)

    def _attribute(self, value, name):
        if name.startswith("__"):
            raise ASTUnsupportedError(f"dunder attribute access is forbidden: {name}")
        protocol = self._protocol(value, "__safe_getattr__") or self._protocol(value, "__frontier_safe_getattr__")
        if protocol is not None:
            mathematical = bool(getattr(type(value), "__frontier_math_capability__", False))
            try:
                result = protocol(name)
            except Exception as error:
                if _fatal(error):
                    raise
                if mathematical:
                    raise ASTUnsupportedError(f"mathematical attribute unavailable: {name}: {error}") from error
                raise
            if isinstance(result, SafeCallable):
                # Callable capabilities can themselves expose explicit safe
                # attributes (for example numpy.subtract.outer).  Rebuilding
                # them as the base dataclass would silently erase that API.
                return _FatalSafeCallable(result, name) if mathematical and not result.fatal_errors else result
            return SafeCallable(result, name=name, fatal_errors=mathematical) if callable(result) and not isinstance(result, InterpretedFunction) else result
        if name.startswith("_"):
            raise ASTUnsupportedError(f"private attribute access is forbidden: {name}")
        if isinstance(value, dict):
            methods = {"get": value.get, "keys": lambda: tuple(value.keys()),
                       "values": lambda: tuple(value.values()), "items": lambda: tuple(value.items()),
                       "copy": value.copy, "setdefault": value.setdefault, "pop": value.pop,
                       "update": value.update, "clear": value.clear}
        elif isinstance(value, list):
            methods = {"append": value.append, "extend": lambda x: value.extend(self._iter(x)),
                       "insert": value.insert, "pop": value.pop, "remove": value.remove,
                       "count": value.count, "index": value.index, "copy": value.copy,
                       "clear": value.clear, "reverse": value.reverse,
                       "sort": lambda **k: value.__setitem__(slice(None), self._sorted(value, **k))}
        elif isinstance(value, (set, frozenset)):
            methods = {"union": value.union, "intersection": value.intersection,
                       "difference": value.difference, "issubset": value.issubset,
                       "issuperset": value.issuperset, "copy": value.copy}
            if isinstance(value, set):
                methods.update(add=value.add, discard=value.discard, remove=value.remove,
                               pop=value.pop, clear=value.clear,
                               update=lambda x: value.update(self._iter(x)))
        elif isinstance(value, (str, bytes)):
            allowed = ("strip", "lstrip", "rstrip", "split", "rsplit", "splitlines", "join",
                       "replace", "lower", "upper", "startswith", "endswith", "find", "rfind",
                       "count", "index", "isdigit", "isalpha", "isalnum", "isspace", "encode", "decode")
            methods = {key: getattr(value, key) for key in allowed if hasattr(value, key)}
            if isinstance(value, str):
                methods["format"] = lambda *a, **k: self._safe_format(value, *a, **k)
        elif isinstance(value, tuple):
            methods = {"count": value.count, "index": value.index}
        elif isinstance(value, Exception) and name == "args":
            return value.args
        else:
            methods = {}
        if name not in methods:
            raise ASTUnsupportedError(f"attribute unavailable for {type(value).__name__}: {name}")

        def bounded_method(*args, **kwargs):
            result = methods[name](*args, **kwargs)
            self._checked(value)
            return self._checked(result)
        return SafeCallable(bounded_method, name=name)

    def _safe_format(self, template, *args, **kwargs):
        for _, field, spec, _ in string.Formatter().parse(template):
            if field is not None and field and not (field.isdigit() or field.isidentifier()):
                raise ASTUnsupportedError("format fields cannot traverse objects")
            if spec and ("{" in spec or "}" in spec):
                raise ASTUnsupportedError("nested format specification unsupported")
            if spec and any(int(width) > self.limits.max_string_length for width in re.findall(r"\d+", spec)):
                raise ASTLimitError("format width exceeds string budget")
        return self._checked(template.format(*args, **kwargs))

    def _getitem(self, value, index):
        protocol = self._protocol(value, "__safe_getitem__")
        if protocol is not None:
            return self._checked(protocol(index))
        if isinstance(value, _CONTAINERS) or type(value) in self._item_types:
            return self._checked(value[index])
        raise ASTUnsupportedError(f"indexing unavailable for {type(value).__name__}")

    def _setitem(self, value, index, item):
        protocol = self._protocol(value, "__safe_setitem__")
        if protocol is not None:
            protocol(index, item)
        elif isinstance(value, (dict, list)) or type(value) in self._item_types:
            value[index] = item
        else:
            raise ASTUnsupportedError(f"item assignment unavailable for {type(value).__name__}")
        self._checked(value)

    def _binary(self, op, left, right, *, augmented=False):
        self._tick()
        # Reject known explosive allocations before invoking Python operators.
        if isinstance(op, ast.Mult):
            sequence, count = (left, right) if isinstance(right, int) else (right, left)
            if isinstance(sequence, (str, bytes, list, tuple)) and isinstance(count, int):
                maximum = self.limits.max_string_length if isinstance(sequence, (str, bytes)) else self.limits.max_collection
                if count > 0 and len(sequence) > maximum // count:
                    raise ASTLimitError("sequence multiplication exceeds allocation budget")
        if isinstance(op, ast.Pow) and type(left) is int and type(right) is int and right > 0:
            if abs(left) > 1 and left.bit_length() * right > self.limits.max_int_bits * 2:
                raise ASTLimitError("integer exponent exceeds bit budget")
        if isinstance(op, (ast.LShift, ast.RShift)) and type(right) is int and right > self.limits.max_int_bits:
            raise ASTLimitError("integer shift exceeds bit budget")
        operation = (_AUGMENTED if augmented else _BINARY).get(type(op))
        if operation is None:
            raise ASTUnsupportedError(f"binary operator unsupported: {type(op).__name__}")
        try:
            return self._checked(operation(left, right))
        except (TypeError, ValueError) as error:
            if _fatal(error):
                raise
            if self._symbolic(left) or self._symbolic(right):
                raise ASTUnsupportedError(f"symbolic operator unavailable: {type(op).__name__}: {error}") from error
            raise

    def _expr(self, node, env):
        self._tick(node)
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (str, bytes, int, float, bool, type(None))):
                self._reject(ASTUnsupportedError, "unsupported literal", node)
            return self._checked(node.value)
        if isinstance(node, ast.Name):
            try:
                return env.get(node.id)
            except NameError:
                self._reject(ASTUnsupportedError, f"name unavailable: {node.id}", node)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            items = []
            for item in node.elts:
                if isinstance(item, ast.Starred):
                    items.extend(self._iter(self._expr(item.value, env)))
                else:
                    items.append(self._expr(item, env))
                self._checked(items)
            return items if isinstance(node, ast.List) else tuple(items) if isinstance(node, ast.Tuple) else set(items)
        if isinstance(node, ast.Dict):
            result = {}
            for key, item in zip(node.keys, node.values):
                if key is None:
                    extra = self._expr(item, env)
                    if not isinstance(extra, dict):
                        raise ASTUnsupportedError("dict expansion needs a plain mapping")
                    result.update(extra)
                else:
                    result[self._expr(key, env)] = self._expr(item, env)
                self._checked(result)
            return result
        if isinstance(node, ast.BinOp):
            return self._binary(node.op, self._expr(node.left, env), self._expr(node.right, env))
        if isinstance(node, ast.UnaryOp):
            value = self._expr(node.operand, env)
            if isinstance(node.op, ast.Not):
                return not self._truth(value)
            operation = {ast.UAdd: operator.pos, ast.USub: operator.neg, ast.Invert: operator.invert}.get(type(node.op))
            if operation is None:
                self._reject(ASTUnsupportedError, "unsupported unary operator", node)
            try:
                return self._checked(operation(value))
            except (TypeError, ValueError) as error:
                if _fatal(error):
                    raise
                if self._symbolic(value):
                    raise ASTUnsupportedError(f"symbolic unary operator unavailable: {error}") from error
                raise
        if isinstance(node, ast.BoolOp):
            result = self._expr(node.values[0], env)
            for item in node.values[1:]:
                truth = self._truth(result)
                if (isinstance(node.op, ast.And) and not truth) or (isinstance(node.op, ast.Or) and truth):
                    return result
                result = self._expr(item, env)
            return result
        if isinstance(node, ast.Compare):
            left = self._expr(node.left, env)
            for index, (op, item) in enumerate(zip(node.ops, node.comparators)):
                right = self._expr(item, env)
                operation = _COMPARE.get(type(op))
                if operation is None:
                    self._reject(ASTUnsupportedError, "unsupported comparison", node)
                try:
                    result = operation(left, right)
                except (TypeError, ValueError) as error:
                    if _fatal(error):
                        raise
                    if self._symbolic(left) or self._symbolic(right):
                        raise ASTUnsupportedError(f"symbolic comparison unavailable: {error}") from error
                    raise
                if index < len(node.ops) - 1 and not self._truth(result):
                    return False
                left = right
            return result
        if isinstance(node, ast.IfExp):
            return self._expr(node.body if self._truth(self._expr(node.test, env)) else node.orelse, env)
        if isinstance(node, ast.Attribute):
            return self._attribute(self._expr(node.value, env), node.attr)
        if isinstance(node, ast.Subscript):
            return self._getitem(self._expr(node.value, env), self._expr(node.slice, env))
        if isinstance(node, ast.Slice):
            return slice(*(None if x is None else self._expr(x, env) for x in (node.lower, node.upper, node.step)))
        if isinstance(node, ast.Call):
            function = self._expr(node.func, env)
            args, kwargs = [], {}
            for argument in node.args:
                if isinstance(argument, ast.Starred):
                    args.extend(self._iter(self._expr(argument.value, env)))
                else:
                    args.append(self._expr(argument, env))
            for keyword in node.keywords:
                if keyword.arg is None:
                    extra = self._expr(keyword.value, env)
                    if not isinstance(extra, dict) or any(not isinstance(k, str) for k in extra):
                        raise ASTUnsupportedError("keyword expansion needs string-keyed mapping")
                else:
                    extra = {keyword.arg: self._expr(keyword.value, env)}
                if kwargs.keys() & extra.keys():
                    raise TypeError("duplicate expanded keyword")
                kwargs.update(extra)
            return self._call(function, args, kwargs)
        if isinstance(node, ast.Lambda):
            return InterpretedFunction(self, node, env)
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            if any(generator.is_async for generator in node.generators):
                self._reject(ASTUnsupportedError, "async comprehension unsupported", node)
            local = _Env(parent=env)
            first_iterator = self._iter(self._expr(node.generators[0].iter, env))

            def walk(index):
                if index == len(node.generators):
                    if isinstance(node, ast.DictComp):
                        yield self._expr(node.key, local), self._expr(node.value, local)
                    else:
                        yield self._expr(node.elt, local)
                    return
                generator = node.generators[index]
                values = first_iterator if index == 0 else self._iter(self._expr(generator.iter, local))
                for value in values:
                    self._assign(generator.target, value, local)
                    if all(self._truth(self._expr(condition, local)) for condition in generator.ifs):
                        yield from walk(index + 1)
            values = _SafeGenerator(lambda: walk(0))
            if isinstance(node, ast.GeneratorExp):
                return values
            return self._dict(values) if isinstance(node, ast.DictComp) else self._set(values) if isinstance(node, ast.SetComp) else self._list(values)
        if isinstance(node, ast.JoinedStr):
            parts = []
            for item in node.values:
                if isinstance(item, ast.Constant):
                    parts.append(item.value)
                else:
                    value = self._expr(item.value, env)
                    if item.conversion == 114:
                        value = repr(value)
                    elif item.conversion == 115:
                        value = str(value)
                    elif item.conversion == 97:
                        value = ascii(value)
                    spec = "" if item.format_spec is None else self._expr(item.format_spec, env)
                    if len(spec) > 64 or any(c in spec for c in "{}"):
                        raise ASTLimitError("format specification unavailable")
                    # Width bounds avoid an innocent-looking f'{x:1000000000}'.
                    for width in re.findall(r"\d+", spec):
                        if int(width) > self.limits.max_string_length:
                            raise ASTLimitError("format width exceeds string budget")
                    parts.append(format(value, spec))
            return self._checked("".join(parts))
        if isinstance(node, ast.NamedExpr):
            value = self._expr(node.value, env)
            self._assign(node.target, value, env)
            return value
        self._reject(ASTUnsupportedError, f"expression unsupported: {type(node).__name__}", node)

    def _assign(self, target, value, env):
        self._tick(target)
        if isinstance(target, ast.Name):
            env.set(target.id, self._checked(value))
        elif isinstance(target, (ast.Tuple, ast.List)):
            items = self._list(value)
            starred = [i for i, item in enumerate(target.elts) if isinstance(item, ast.Starred)]
            if not starred:
                if len(items) != len(target.elts):
                    raise ValueError("unpacking length mismatch")
                for item, content in zip(target.elts, items):
                    self._assign(item, content, env)
            else:
                if len(starred) != 1 or len(items) < len(target.elts) - 1:
                    raise ValueError("starred unpacking mismatch")
                index = starred[0]
                tail = len(target.elts) - index - 1
                for i, item in enumerate(target.elts[:index]):
                    self._assign(item, items[i], env)
                self._assign(target.elts[index].value, items[index:len(items)-tail if tail else None], env)
                for item, content in zip(target.elts[index+1:], items[len(items)-tail:]):
                    self._assign(item, content, env)
        elif isinstance(target, ast.Subscript):
            self._setitem(self._expr(target.value, env), self._expr(target.slice, env), value)
        elif isinstance(target, ast.Attribute):
            if target.attr.startswith("__"):
                raise ASTUnsupportedError("dunder attribute assignment forbidden")
            obj = self._expr(target.value, env)
            setter = self._protocol(obj, "__safe_setattr__")
            if setter is None:
                raise ASTUnsupportedError("attribute assignment needs explicit capability")
            setter(target.attr, value)
        else:
            self._reject(ASTUnsupportedError, "assignment target unsupported", target)

    def _block(self, statements, env):
        for statement in statements:
            self._stmt(statement, env)

    def _stmt(self, node, env):
        self._tick(node)
        if isinstance(node, ast.Assign):
            value = self._expr(node.value, env)
            for target in node.targets:
                self._assign(target, value, env)
        elif isinstance(node, ast.AnnAssign):
            if node.value is not None:
                self._assign(node.target, self._expr(node.value, env), env)
        elif isinstance(node, ast.AugAssign):
            # Resolve index/owner once, like Python augmented assignment.
            if isinstance(node.target, ast.Name):
                self._assign(node.target, self._binary(node.op, env.get(node.target.id), self._expr(node.value, env), augmented=True), env)
            elif isinstance(node.target, ast.Subscript):
                owner, index = self._expr(node.target.value, env), self._expr(node.target.slice, env)
                self._setitem(owner, index, self._binary(node.op, self._getitem(owner, index), self._expr(node.value, env), augmented=True))
            elif isinstance(node.target, ast.Attribute):
                owner = self._expr(node.target.value, env)
                setter = self._protocol(owner, "__safe_setattr__")
                if setter is None or node.target.attr.startswith("__"):
                    raise ASTUnsupportedError("augmented attribute assignment unavailable")
                setter(node.target.attr, self._binary(node.op, self._attribute(owner, node.target.attr), self._expr(node.value, env), augmented=True))
            else:
                self._reject(ASTUnsupportedError, "augmented target unsupported", node)
        elif isinstance(node, ast.Expr):
            self._expr(node.value, env)
        elif isinstance(node, ast.Return):
            raise _Return(None if node.value is None else self._expr(node.value, env))
        elif isinstance(node, ast.If):
            self._block(node.body if self._truth(self._expr(node.test, env)) else node.orelse, env)
        elif isinstance(node, ast.For):
            broken = False
            for value in self._iter(self._expr(node.iter, env)):
                self._assign(node.target, value, env)
                try:
                    self._block(node.body, env)
                except _Continue:
                    continue
                except _Break:
                    broken = True
                    break
            if not broken:
                self._block(node.orelse, env)
        elif isinstance(node, ast.While):
            count, broken = 0, False
            while self._truth(self._expr(node.test, env)):
                count += 1
                if count > self.limits.max_while_iterations:
                    raise ASTLimitError("while iteration budget exhausted")
                try:
                    self._block(node.body, env)
                except _Continue:
                    continue
                except _Break:
                    broken = True
                    break
            if not broken:
                self._block(node.orelse, env)
        elif isinstance(node, ast.Break):
            raise _Break()
        elif isinstance(node, ast.Continue):
            raise _Continue()
        elif isinstance(node, ast.Pass):
            return
        elif isinstance(node, ast.FunctionDef):
            if node.decorator_list:
                self._reject(ASTUnsupportedError, "decorators unsupported", node)
            env.set(node.name, InterpretedFunction(self, node, env))
        elif isinstance(node, ast.Global):
            env.global_names.update(node.names)
        elif isinstance(node, ast.Nonlocal):
            env.nonlocal_names.update(node.names)
        elif isinstance(node, ast.Assert):
            if not self._truth(self._expr(node.test, env)):
                raise AssertionError(None if node.msg is None else self._expr(node.msg, env))
        elif isinstance(node, ast.Raise):
            if node.exc is None:
                if "__caught_exception__" not in env.values:
                    raise ASTUnsupportedError("bare raise outside interpreted handler")
                raise env.values["__caught_exception__"]
            exception = self._expr(node.exc, env)
            if isinstance(exception, type) and issubclass(exception, Exception):
                exception = exception()
            if not isinstance(exception, Exception) or _fatal(exception):
                raise ASTUnsupportedError("source may only raise allowed ordinary exceptions")
            raise exception
        elif isinstance(node, ast.Try):
            self._try(node, env)
        elif isinstance(node, ast.With):
            self._with(node, env)
        elif isinstance(node, ast.Delete):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    if target.id not in env.values:
                        raise NameError(target.id)
                    del env.values[target.id]
                elif isinstance(target, ast.Subscript):
                    value, index = self._expr(target.value, env), self._expr(target.slice, env)
                    if not isinstance(value, (dict, list)):
                        raise ASTUnsupportedError("delete only available on plain containers")
                    del value[index]
                else:
                    raise ASTUnsupportedError("delete target unavailable")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            self._import(node, env)
        else:
            self._reject(ASTUnsupportedError, f"statement unsupported: {type(node).__name__}", node)

    def _try(self, node, env):
        pending = None
        try:
            self._block(node.body, env)
        except BaseException as exception:
            pending = exception
            if isinstance(exception, Exception) and not _fatal(exception):
                for handler in node.handlers:
                    kinds = Exception if handler.type is None else self._expr(handler.type, env)
                    kinds = kinds if isinstance(kinds, tuple) else (kinds,)
                    if any(not isinstance(k, type) or not issubclass(k, Exception) or issubclass(k, ASTError) for k in kinds):
                        raise ASTUnsupportedError("exception handler type unavailable")
                    if isinstance(exception, kinds):
                        pending = None
                        if handler.name:
                            env.set(handler.name, exception)
                        env.values["__caught_exception__"] = exception
                        try:
                            self._block(handler.body, env)
                        except BaseException as replacement:
                            pending = replacement
                        finally:
                            env.values.pop("__caught_exception__", None)
                        break
        else:
            try:
                self._block(node.orelse, env)
            except BaseException as exception:
                pending = exception
        # A source finally block cannot suppress security rejection/boundaries.
        if _fatal(pending) or (pending is not None and not isinstance(pending, (Exception, _Control))):
            raise pending
        try:
            self._block(node.finalbody, env)
        except BaseException as exception:
            pending = exception
        if pending is not None:
            raise pending

    def _with(self, node, env):
        exits = []
        pending = None
        try:
            for item in node.items:
                manager = self._expr(item.context_expr, env)
                if isinstance(manager, SafeContext):
                    enter = manager.enter
                    value = manager.value if enter is None else self._call(enter if isinstance(enter, SafeCallable) else SafeCallable(enter), (), {})
                    exit_fn = manager.exit
                    exit_fn = SafeCallable(lambda *_: False) if exit_fn is None else exit_fn if isinstance(exit_fn, SafeCallable) else SafeCallable(exit_fn)
                else:
                    enter = self._protocol(manager, "__safe_enter__")
                    exit = self._protocol(manager, "__safe_exit__")
                    if enter is None or exit is None:
                        raise ASTUnsupportedError("with needs a trusted safe context")
                    value, exit_fn = enter(), SafeCallable(exit)
                exits.append(exit_fn)
                if item.optional_vars is not None:
                    self._assign(item.optional_vars, value, env)
            self._block(node.body, env)
        except BaseException as exception:
            pending = exception
        for exit_fn in reversed(exits):
            protected = _fatal(pending) or isinstance(pending, _Control) or (pending is not None and not isinstance(pending, Exception))
            try:
                suppress = self._call(exit_fn, (type(pending), pending, None) if pending is not None else (None, None, None), {})
                if not protected and self._truth(suppress):
                    pending = None
            except BaseException as exception:
                if not protected:
                    pending = exception
        if pending is not None:
            raise pending


class _SafeGenerator:
    """Lazy iterable whose next operation always runs interpreted code."""
    def __init__(self, factory):
        self.factory = factory
        self.iterator = None
        self.taken = 0

    def __iter__(self):
        if self.iterator is None:
            self.iterator = iter(self.factory())
        return self.iterator


# Public alias for adapters that deliberately expose bounded lazy iteration.
SafeIterable = _SafeGenerator
