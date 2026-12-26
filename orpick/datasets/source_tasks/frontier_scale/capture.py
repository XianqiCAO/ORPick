"""Allowlisted mathematical construction from pinned FrontierOR source ASTs.

The interpreter never imports, compiles or execs source Python. A static capture
is only a formulation candidate. Source decoding/checking and numerical runtime
admission are separate gates. Unknown operations stay typed unsupported records.
"""
from __future__ import annotations

import ast
import copy
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import heapq
import io
import json
import math
from pathlib import Path
import posixpath
import random
import itertools
import re
import time
from typing import Any

from .ast_runtime import Interpreter, Limits, SafeCallable, SafeObject, ASTUnsupportedError
from .symbolic import GurobiAPI, CaptureComplete, CaptureNeedsCapability, SymbolicLimits, Var, Constr


class UnsupportedCapture(ASTUnsupportedError):
    pass


@dataclass(frozen=True)
class PreprocessingOptimizer:
    """Caller-granted reviewed primitive, never a source-provided callable."""
    function: Any
    implementation: str
    version: str
    review_sha256: str
    implementation_sha256: str | None = None
    implementation_artifact: str | None = None
    test_fixture_only: bool = True

    def __post_init__(self):
        if not callable(self.function) or not self.implementation or not self.version or not re.fullmatch(r'[0-9a-f]{64}',self.review_sha256):
            raise ValueError('preprocessing optimizer needs a callable and exact implementation/version/review binding')
        if type(self.test_fixture_only) is not bool or (self.implementation_sha256 is not None and not re.fullmatch(r'[0-9a-f]{64}',self.implementation_sha256)):
            raise ValueError('invalid preprocessing implementation artifact binding')
        if not self.test_fixture_only and (not self.implementation_sha256 or not self.implementation_artifact):
            raise ValueError('production preprocessing requires its actual implementation artifact SHA')


def scipy_lap_capability(*, review_sha256):
    """Factory only; constructing this handle does not optimize an instance."""
    import scipy
    from scipy.optimize import linear_sum_assignment
    from scipy.optimize import _lsap
    if linear_sum_assignment is not _lsap.linear_sum_assignment:
        raise ValueError('scipy LAP entry does not match the bound native implementation')
    artifact=Path(_lsap.__file__).resolve()
    return PreprocessingOptimizer(linear_sum_assignment,'scipy.optimize.linear_sum_assignment',scipy.__version__,review_sha256,
                                  _sha(artifact.read_bytes()),str(artifact),False)


@dataclass(frozen=True)
class SourceModuleCapability:
    """Explicit local translation of one exact downloaded helper module."""
    namespace: SafeObject
    source_sha256: str
    implementation_sha256: str

    def __post_init__(self):
        if not isinstance(self.namespace,SafeObject) or any(not re.fullmatch(r'[0-9a-f]{64}',digest) for digest in (self.source_sha256,self.implementation_sha256)):
            raise ValueError('source module capability requires an explicit namespace and exact source/translation SHA bindings')


def potthoff_source_module(source_bytes,source_sha256):
    """Use the independently reviewed local translation; never import the asset."""
    from . import release_contracts
    namespace=release_contracts.make_potthoff_capability(source_bytes,source_sha256)
    return SourceModuleCapability(namespace,source_sha256,_sha(Path(release_contracts.__file__).read_bytes()))


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def _semantic_sha(value) -> str:
    """Same canonical JSON hash without a second full string/bytes allocation."""
    digest = hashlib.sha256()
    encoder = json.JSONEncoder(sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    for block in encoder.iterencode(value):
        digest.update(block.encode())
    return digest.hexdigest()


def _ordered_sha(value) -> str:
    """Bind JSON object order because source Python may iterate dictionary keys."""
    digest=hashlib.sha256()
    encoder=json.JSONEncoder(sort_keys=False,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    for block in encoder.iterencode(value):digest.update(block.encode())
    return digest.hexdigest()


def _callable(function, name, *, fatal=False, python_type=None):
    return SafeCallable(function, name=name, fatal_errors=fatal, python_type=python_type)


def _dtype(value):
    import numpy as np
    if value is None:
        return float
    known = (int, float, bool, np.int32, np.int64, np.float32, np.float64, np.bool_)
    if value in known:
        return value
    for attribute in ("fn", "function", "func"):
        candidate = getattr(value, attribute, None)
        if candidate in known:
            return candidate
    if isinstance(value, str) and value in ("int", "float", "int32", "int64", "float32", "float64", "bool"):
        return value
    raise UnsupportedCapture("numpy dtype outside explicit numeric whitelist")


class SafeArray:
    """Trusted numeric arrays with no Python-object dtype or filesystem methods."""
    def __init__(self, value, *, max_elements=2_000_000):
        import numpy as np
        self._array = np.asarray(value)
        self._max_elements = max_elements
        if self._array.size > max_elements:
            raise UnsupportedCapture("numeric array exceeds explicit element limit")
        if self._array.dtype.kind not in "biuf":
            raise UnsupportedCapture("numpy object/complex/string arrays are not enabled")
        self._initialized = None

    def _wrap(self, value):
        import numpy as np
        if isinstance(value, np.ndarray):
            return SafeArray(value, max_elements=self._max_elements)
        if isinstance(value, np.generic):
            return value.item()
        return value

    def __safe_getitem__(self, key):
        if self._initialized is not None and not bool(self._initialized[_unwrap(key)].all()):
            raise UnsupportedCapture("source reads an uninitialized numeric array element")
        return self._wrap(self._array[_unwrap(key)])

    def __safe_setitem__(self, key, value):
        self._array[_unwrap(key)] = _unwrap(value)
        if self._initialized is not None: self._initialized[_unwrap(key)] = True

    def __safe_iter__(self):
        self._require_initialized()
        return iter(self._wrap(value) for value in self._array)

    def _require_initialized(self):
        if self._initialized is not None and not bool(self._initialized.all()):
            raise UnsupportedCapture("source reads an incompletely initialized numeric array")

    def __len__(self):
        return len(self._array)

    def __safe_getattr__(self, name):
        if name in ("shape", "ndim", "size"):
            return getattr(self._array, name)
        if name == "T":
            self._require_initialized()
            return self._wrap(self._array.T)
        if name == "tolist":
            return lambda: (_unwrap(self)).tolist()
        if name == 'fill':
            def fill(value):
                self._array.fill(value)
                if self._initialized is not None:self._initialized[:]=True
            return fill
        if name in ("sum", "min", "max", "argmin", "argmax", "any", "all", "flatten", "ravel", "copy"):
            def invoke(*args,**kwargs):
                self._require_initialized()
                return self._wrap(getattr(self._array, name)(*map(_unwrap, args), **{k: _unwrap(v) for k, v in kwargs.items()}))
            return invoke
        if name == "astype":
            return lambda dtype: self._wrap(_unwrap(self).astype(_dtype(dtype)))
        if name == 'reshape':
            def reshape(*shape,**kwargs):
                shape=shape[0] if len(shape)==1 and isinstance(shape[0],(tuple,list)) else shape
                if any(type(x) is not int or x < -1 for x in shape) or sum(x==-1 for x in shape)>1:
                    raise UnsupportedCapture('numeric reshape requires bounded integer dimensions')
                if set(kwargs)-{'order'} or kwargs.get('order','C') not in ('C','F','A'):
                    raise UnsupportedCapture('numeric reshape order not allowlisted')
                if -1 not in shape and math.prod(shape)>self._max_elements:
                    raise UnsupportedCapture('numeric reshape exceeds explicit element limit')
                return self._wrap(_unwrap(self).reshape(shape,**kwargs))
            return reshape
        raise UnsupportedCapture("numeric array attribute is not allowlisted: " + name)

    def _binary(self, other, name):
        import numpy as np
        self._require_initialized()
        other=_unwrap(other)
        if name in ('__matmul__','__rmatmul__'):
            left,right=(other,self._array) if name=='__rmatmul__' else (self._array,other)
            _guard_dot_output(left,right,self._max_elements)
        else:
            shape=np.broadcast_shapes(self._array.shape,np.shape(other))
            if math.prod(shape)>self._max_elements:raise UnsupportedCapture('numeric broadcast exceeds explicit element limit')
        return self._wrap(getattr(self._array, name)(other))

    def __add__(self, other): return self._binary(other, "__add__")
    def __radd__(self, other): return self._binary(other, "__radd__")
    def __sub__(self, other): return self._binary(other, "__sub__")
    def __rsub__(self, other): return self._binary(other, "__rsub__")
    def __mul__(self, other): return self._binary(other, "__mul__")
    def __rmul__(self, other): return self._binary(other, "__rmul__")
    def __truediv__(self, other): return self._binary(other, "__truediv__")
    def __pow__(self, other): return self._binary(other, "__pow__")
    def __rpow__(self, other): return self._binary(other, "__rpow__")
    def __neg__(self): return self._wrap(-_unwrap(self))
    def __bool__(self): return bool(_unwrap(self))
    def __matmul__(self, other): return self._binary(other, "__matmul__")
    def __rmatmul__(self, other): return self._binary(other, "__rmatmul__")
    def __lt__(self, other): return self._binary(other, "__lt__")
    def __le__(self, other): return self._binary(other, "__le__")
    def __gt__(self, other): return self._binary(other, "__gt__")
    def __ge__(self, other): return self._binary(other, "__ge__")
    def __eq__(self, other): return self._binary(other, "__eq__")
    def __ne__(self, other): return self._binary(other, "__ne__")


class _SafeUFunc(SafeCallable):
    def __init__(self, function, outer, name):
        super().__init__(function, name=name)
        object.__setattr__(self, "outer_function", outer)

    def __safe_getattr__(self, name):
        if name == "outer": return _callable(self.outer_function, self.name + ".outer")
        raise UnsupportedCapture("numeric ufunc method not allowlisted")


class _SafeNumpyRandom:
    def __init__(self, seed, *, generator=False, max_elements=2_000_000):
        import numpy as np
        if seed is None or isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise UnsupportedCapture("numpy RNG needs an explicit nonnegative integer seed")
        self.rng = np.random.default_rng(seed) if generator else np.random.RandomState(seed)
        self.max_elements = max_elements

    def __safe_getattr__(self, name):
        if name not in ("normal", "uniform", "random", "random_sample", "rand", "randn", "randint", "integers", "choice", "shuffle", "permutation") or not hasattr(self.rng,name):
            raise UnsupportedCapture("random distribution method not allowlisted")
        def sample(*args, **kwargs):
            import numpy as np
            size=kwargs.get('size')
            if name in ('rand','randn'): size=args
            elif name in ('random','random_sample','permutation') and args: size=args[0] if name!='permutation' else len(args[0]) if hasattr(args[0],'__len__') else args[0]
            elif name in ('normal','uniform') and len(args)>2: size=args[2]
            elif name in ('randint','integers') and len(args)>2: size=args[2]
            elif name=='choice' and len(args)>1: size=args[1]
            if size is not None:
                shape=(size,) if isinstance(size,int) else size
                if not isinstance(shape,(list,tuple)) or any(type(n) is not int or n<0 for n in shape) or math.prod(shape)>self.max_elements:
                    raise UnsupportedCapture("random allocation exceeds explicit element limit")
            if name=='shuffle' and args and isinstance(args[0],SafeArray):
                return self.rng.shuffle(args[0]._array)
            value=getattr(self.rng,name)(*map(_unwrap,args),**{k:_unwrap(v) for k,v in kwargs.items()})
            return SafeArray(value,max_elements=self.max_elements) if isinstance(value,np.ndarray) else value.item() if isinstance(value,np.generic) else value
        return _callable(sample, "numpy.seeded_random."+name)


def _unwrap(value):
    if isinstance(value, SafeArray):
        value._require_initialized()
        return value._array
    if isinstance(value, tuple):
        return tuple(_unwrap(x) for x in value)
    if isinstance(value, list):
        return [_unwrap(x) for x in value]
    if isinstance(value, dict):
        return {key:_unwrap(item) for key,item in value.items()}
    return value


def _guard_data_size(value,maximum):
    remaining=maximum
    stack=[value]
    while stack:
        item=stack.pop()
        if isinstance(item,SafeArray):remaining-=item._array.size
        elif isinstance(item,(list,tuple)):
            if len(item)>remaining:raise UnsupportedCapture('numeric data exceeds explicit element limit')
            stack.extend(item)
            continue
        else:remaining-=1
        if remaining<0:raise UnsupportedCapture('numeric data exceeds explicit element limit')


def _guard_dot_output(left,right,maximum):
    import numpy as np
    a,b=np.shape(left),np.shape(right)
    if len(a)>2 or len(b)>2:raise UnsupportedCapture('higher-dimensional numeric dot requires explicit review')
    shape=() if len(a)==len(b)==1 else (a[0],b[1]) if len(a)==len(b)==2 else (a[0],) if len(a)==2 else (b[1],) if len(b)==2 else a or b
    if math.prod(shape)>maximum:raise UnsupportedCapture('numeric dot exceeds explicit output element limit')


def build_numeric_capabilities(*, max_array_elements=2_000_000, preprocessing_seed=None):
    """Return explicit math/numpy capabilities for construction and checkers."""
    import numpy as np

    def wrap(value):
        if isinstance(value, np.ndarray): return SafeArray(value, max_elements=max_array_elements)
        if isinstance(value, np.generic): return value.item()
        if isinstance(value, tuple): return tuple(wrap(x) for x in value)
        return value

    def numeric(name):
        function = getattr(np, name)
        def call(*args, **kwargs):
            if name in ('array','asarray') and args:_guard_data_size(args[0],max_array_elements)
            args = tuple(_unwrap(x) for x in args)
            kwargs = {k: _unwrap(v) for k, v in kwargs.items()}
            if "dtype" in kwargs: kwargs["dtype"] = _dtype(kwargs["dtype"])
            if name=='dot' and len(args)>=2:_guard_dot_output(args[0],args[1],max_array_elements)
            if name in ('concatenate','stack','vstack','hstack') and args and sum(np.size(x) for x in args[0])>max_array_elements:
                raise UnsupportedCapture('numeric concatenation exceeds explicit element limit')
            if name in ("zeros", "ones", "empty", "full"):
                shape = args[0]
                shape = (shape,) if isinstance(shape, int) else shape
                if not isinstance(shape, (tuple, list)) or any(type(x) is not int or x < 0 for x in shape) or math.prod(shape) > max_array_elements:
                    raise UnsupportedCapture("numeric allocation exceeds explicit element limit")
            if name == 'empty':
                # Preserve the requirement to initialize, without exposing
                # arbitrary bytes from the host allocator through source AST.
                target=SafeArray(np.zeros(*args,**kwargs),max_elements=max_array_elements)
                target._initialized=np.zeros(target._array.shape,dtype=bool)
                return target
            if name in ("arange", "linspace"):
                # Check an allocation-independent upper bound before calling numpy.
                if name == "linspace" and int(kwargs.get("num", args[2] if len(args) > 2 else 50)) > max_array_elements:
                    raise UnsupportedCapture("linspace exceeds explicit element limit")
                if name == "arange":
                    start, stop = (0, args[0]) if len(args) == 1 else args[:2]
                    step = args[2] if len(args) > 2 else kwargs.get("step", 1)
                    if step == 0 or abs((stop - start) / step) > max_array_elements:
                        raise UnsupportedCapture("arange exceeds explicit element limit")
            return wrap(function(*args, **kwargs))
        return _callable(call, "numpy." + name)

    names = ("array", "asarray", "zeros", "ones", "empty", "full", "arange", "linspace", "diag", "sum", "min", "max",
             "argmin", "argmax", "mean", "median", "std", "sqrt", "square", "abs", "exp", "log", "log1p", "log2", "log10",
             "ceil", "floor", "round", "rint", "clip", "minimum", "maximum", "where", "nonzero", "all",
             "any", "isfinite", "isnan", "isclose", "allclose", "dot", "subtract", "compress", "concatenate", "stack", "vstack", "hstack", "unique", "sort")
    np_attributes = {name: numeric(name) for name in names}
    for name in ("subtract", "minimum", "maximum"):
        def outer(left,right,_name=name):
            left,right=_unwrap(left),_unwrap(right)
            if np.size(left)*np.size(right)>max_array_elements:
                raise UnsupportedCapture("numeric outer product exceeds explicit element limit")
            return wrap(getattr(np,_name).outer(left,right))
        np_attributes[name]=_SafeUFunc(numeric(name).function,outer,"numpy."+name)
    random_state={'value':_SafeNumpyRandom(preprocessing_seed,max_elements=max_array_elements) if preprocessing_seed is not None else None}
    def seed_numpy(seed):random_state['value']=_SafeNumpyRandom(seed,max_elements=max_array_elements)
    def global_random_method(name):
        def call(*args,**kwargs):
            if random_state['value'] is None:raise UnsupportedCapture('unseeded numpy preprocessing requires explicit review')
            return random_state['value'].__safe_getattr__(name).function(*args,**kwargs)
        return _callable(call,'numpy.random.seeded.'+name)
    np_attributes["random"] = SafeObject({"RandomState": _callable(lambda seed: _SafeNumpyRandom(seed,max_elements=max_array_elements),"numpy.random.RandomState"),
                                          "default_rng": _callable(lambda seed: _SafeNumpyRandom(seed,generator=True,max_elements=max_array_elements),"numpy.random.default_rng"),
                                          'seed':_callable(seed_numpy,'numpy.random.seed'),
                                          **{name:global_random_method(name) for name in ['normal','uniform','random','random_sample','rand','randn','randint','choice','shuffle','permutation']}})
    np_attributes.update({"pi": math.pi, "inf": math.inf, "nan": math.nan})
    for name in ("int32", "int64", "float32", "float64", "bool_"):
        np_attributes[name] = _callable(getattr(np, name), "numpy." + name, python_type=getattr(np, name))
    math_names = ("sqrt", "ceil", "floor", "hypot", "exp", "log", "log1p", "log2", "log10", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "fabs", "fsum", "isfinite", "isnan", "isclose", "comb", "factorial")
    math_attributes = {name: _callable(getattr(math, name), "math." + name) for name in math_names}
    math_attributes.update({"pi": math.pi, "e": math.e, "inf": math.inf})
    return {"np": SafeObject(np_attributes), "numpy": SafeObject(np_attributes), "math": SafeObject(math_attributes)}


class VirtualFile:
    def __init__(self, session, path, mode):
        self.session, self.path, self.mode = session, path, mode
        self.stream = io.StringIO(session.inputs[path] if "r" in mode else "")

    def __safe_enter__(self): return self

    def __safe_exit__(self, *unused):
        if "w" in self.mode:
            self.session.outputs[self.path] = self.stream.getvalue()
        return False

    def __safe_getattr__(self, name):
        if name in ("read", "readline", "readlines", "seek", "tell") and "r" in self.mode:
            return getattr(self.stream, name)
        if name in ("write", "writelines", "flush") and "w" in self.mode:
            return getattr(self.stream, name)
        if name == "close":
            return lambda: self.__safe_exit__()
        raise UnsupportedCapture("virtual file method not allowed")


class SafeArgumentParser:
    def __init__(self, session, *unused, **ignored):
        self.session, self.defaults = session, {}

    def __safe_getattr__(self, name):
        if name == "add_argument": return self.add_argument
        if name == "set_defaults": return lambda **kwargs: self.defaults.update(kwargs)
        if name in ("parse_args", "parse_known_args"):
            def parse(*unused, **ignored):
                values = {**self.defaults, **self.session.argument_bindings}
                for key in self.defaults:
                    lowered=key.lower()
                    if ('instance' in lowered or lowered.startswith('input')) and ('path' in lowered or 'file' in lowered or lowered in ('instance','input')):
                        values[key]=self.session.input_path
                    elif ('solution' in lowered or lowered.startswith('output')) and ('path' in lowered or 'file' in lowered or lowered in ('solution','output')):
                        values[key]=self.session.output_path
                args = SafeObject(values)
                return (args, []) if name == "parse_known_args" else args
            return parse
        raise UnsupportedCapture("argparse operation not allowlisted")

    def add_argument(self, *flags, **options):
        key = options.get("dest") or next((x[2:].replace("-", "_") for x in flags if x.startswith("--")), flags[0])
        self.defaults[key] = options.get("default")


class CaptureSession:
    def __init__(self, instance_data, *, bound_instance_path="instance.json", bound_output_path="solution.json", time_limit=300, api=None, max_input_bytes=64 * 1024 * 1024):
        self.instance = copy.deepcopy(instance_data)
        self.input_path, self.output_path = str(bound_instance_path), str(bound_output_path)
        self.inputs, self.outputs, self.io_events = {}, {}, []
        self.temporary_paths, self.temporary_handles = set(), []
        self.temporary_counter = 0
        self.identity_objects, self.identity_keys = [], {}
        self.api = api or GurobiAPI()
        self.max_input_bytes = max_input_bytes
        self.add_json_input(self.input_path, self.instance)
        self.argument_bindings = {"instance_path": self.input_path, "input_path": self.input_path,
                                 "instance_file": self.input_path, "input_file": self.input_path,
                                 "instance": self.input_path, "input": self.input_path,
                                 "solution_path": self.output_path, "output_path": self.output_path,
                                 "solution_file": self.output_path, "output_file": self.output_path,
                                 "solution": self.output_path, "output": self.output_path,
                                 "time_limit": time_limit, "time_limit_seconds": time_limit,
                                 "timelimit": time_limit, "log_path": None}
        self.interpreter = None
        self.preprocessing_optimizer_calls=[]
        self.preprocessing_optimizer_results=[]
        self.preprocessing_optimizers={}

    def add_json_input(self, path, value):
        # Unlike semantic digests, source input must retain insertion order.
        # Source preprocessing can explicitly use first-key/default ordering.
        payload = json.dumps(value,sort_keys=False,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
        if len(payload) > self.max_input_bytes:
            raise UnsupportedCapture("bound JSON exceeds explicit input-byte limit")
        self.inputs[str(path)] = payload.decode()

    def open(self, path, mode="r", *unused, **kwargs):
        path = str(path)
        if kwargs.get("encoding") not in (None, "utf-8", "utf-8-sig"):
            raise UnsupportedCapture("unsupported virtual JSON encoding")
        if mode not in ("r", "rt", "w", "wt"):
            raise UnsupportedCapture("only virtual text JSON read/output write enabled")
        if "r" in mode and path not in self.inputs:
            raise UnsupportedCapture("read is not an exact bound input: " + path)
        if "w" in mode and path != self.output_path and path not in self.temporary_paths:
            raise UnsupportedCapture("write is not the exact virtual output: " + path)
        self.io_events.append({"path": path, "mode": mode, "virtual_only": True})
        return VirtualFile(self, path, mode)

    def temporary_file(self, prefix='',suffix='',dir=None,**kwargs):
        if kwargs or (dir is not None and posixpath.normpath(str(dir))!=posixpath.normpath(posixpath.dirname(self.output_path) or '.')):
            raise UnsupportedCapture('temporary output must stay inside exact virtual output directory')
        if len(self.temporary_paths)>=8:raise UnsupportedCapture('temporary output handle limit')
        path=self.output_path+'.virtual-temp-'+str(self.temporary_counter)
        self.temporary_counter += 1
        self.temporary_paths.add(path)
        handle=self.open(path,'w');self.temporary_handles.append(handle)
        return handle,path

    def fdopen(self,descriptor,mode='w',**kwargs):
        if descriptor not in self.temporary_handles or mode not in ('w','wt') or kwargs:
            raise UnsupportedCapture('only own virtual temporary descriptor can be reopened')
        return descriptor

    def replace(self,source,destination):
        if source not in self.temporary_paths or str(destination)!=self.output_path or source not in self.outputs:
            raise UnsupportedCapture('only completed virtual temporary output can replace exact output')
        self.outputs[self.output_path]=self.outputs[source]
        # Retire only this own in-memory temporary file. Repeated atomic source
        # output updates must not exhaust the concurrent descriptor guard.
        self.temporary_paths.remove(source)
        self.outputs.pop(source)
        self.temporary_handles[:]=[handle for handle in self.temporary_handles if handle.path!=source]

    def make_output_directory(self,path,**kwargs):
        if set(kwargs)-{'exist_ok'} or posixpath.normpath(str(path) or '.')!=posixpath.normpath(posixpath.dirname(self.output_path) or '.'):
            raise UnsupportedCapture('only declared virtual output parent directory is available')

    def exists(self,path):
        if str(path) not in self.inputs and str(path) not in self.outputs and str(path) not in self.temporary_paths:
            raise UnsupportedCapture('filesystem existence queries require a pre-bound virtual path')
        return True

    def opaque_identity(self,value):
        key=id(value)
        if key not in self.identity_keys:
            if len(self.identity_objects)>=2_000_000:raise UnsupportedCapture('opaque identity capability limit')
            self.identity_objects.append(value)
            self.identity_keys[key]=len(self.identity_objects)
        return self.identity_keys[key]


def make_capabilities(instance_data, bound_instance_path="instance.json", bound_output_path="solution.json", time_limit=300, api=None, *, max_array_elements=2_000_000, max_input_bytes=64 * 1024 * 1024, preprocessing_seed=None, preprocessing_optimizers=None, preprocessing_replay=None, source_modules=None):
    session = CaptureSession(instance_data, bound_instance_path=bound_instance_path, bound_output_path=bound_output_path, time_limit=time_limit, api=api, max_input_bytes=max_input_bytes)
    caps = build_numeric_capabilities(max_array_elements=max_array_elements,preprocessing_seed=preprocessing_seed)
    session.preprocessing_seed=preprocessing_seed
    api_names = ("Model", "quicksum", "LinExpr", "QuadExpr", "tupledict", "tuplelist", "multidict", "Column")
    gp = {}
    for name in api_names:
        try:
            function = getattr(session.api, name, None) or session.api.__safe_getattr__(name)
        except (AttributeError, ValueError):
            continue
        gp[name] = _callable(function, "gurobi-math." + name, fatal=True)
    def no_direct_constructor(*args, **kwargs):
        raise UnsupportedCapture("variable/constraint type handles are for isinstance, not direct construction")
    gp["Var"] = _callable(no_direct_constructor, "gurobi-math.Var-type", fatal=True, python_type=Var)
    gp["Constr"] = _callable(no_direct_constructor, "gurobi-math.Constr-type", fatal=True, python_type=Constr)
    grb = session.api.GRB
    constants = {name: getattr(grb, name) for name in ("BINARY", "INTEGER", "CONTINUOUS", "MINIMIZE", "MAXIMIZE", "INFINITY", "OPTIMAL", "TIME_LIMIT", "INFEASIBLE", "UNBOUNDED", "INF_OR_UNBD") if hasattr(grb, name)}
    gp["GRB"] = grb
    caps.update({"gp": SafeObject(gp), "gurobipy": SafeObject(gp), "GRB": grb,
                 **{name: value for name, value in gp.items() if name != "GRB"},
                 "open": _callable(session.open, "bound-json.open"),
                 "json": SafeObject({"load": _callable(lambda file, **kwargs: json.loads(file.stream.read(), **kwargs), "json.load"),
                                     "loads": _callable(json.loads, "json.loads"),
                                     "dump": _callable(lambda value, file, **kwargs: file.stream.write(json.dumps(value, **kwargs)), "json.dump"),
                                     "dumps": _callable(json.dumps, "json.dumps")}),
                 "argparse": SafeObject({"ArgumentParser": _callable(lambda *args, **kwargs: SafeArgumentParser(session, *args, **kwargs), "argparse.bound-parser")}),
                 "time": SafeObject({name: _callable(getattr(time, name), "time." + name) for name in ("time", "perf_counter", "monotonic")}),
                 "install_gurobi_logger": _callable(lambda *args, **kwargs: None, "omitted-reference-logging-hook"),
                 "print": _callable(lambda *args, **kwargs: None, "captured-noop-print"),
                 "_GUROBI_CODE_START_TIME": time.time()})
    # These are trusted local wrappers, not imported source modules. Reuse the
    # same bounded iterator/deque contracts as the independent checker bridge.
    from .verification import _SafeDeque, _SafeIterator, _SafeRandom, _VirtualPath
    def default_dict(factory=None, *args, **kwargs):
        if isinstance(factory, SafeCallable):
            factory = factory.function
        elif factory is not None:
            from .ast_runtime import InterpretedFunction
            if not isinstance(factory, InterpretedFunction):
                raise UnsupportedCapture("defaultdict factory is not an interpreted function or builtin capability")
            function = factory
            factory = lambda: session.interpreter.invoke(function)
        return defaultdict(factory, *args, **kwargs)
    collections = SafeObject({"defaultdict": _callable(default_dict, "collections.defaultdict"),
                              "Counter": _callable(Counter, "collections.Counter"),
                              "deque": _callable(_SafeDeque, "collections.deque")})
    itertools_caps = SafeObject({name: _callable(lambda *args, _name=name, **kwargs: _SafeIterator(getattr(itertools, _name)(*args, **kwargs)), "itertools." + name)
                                for name in ("product", "combinations", "permutations", "combinations_with_replacement", "chain", "islice", "repeat", "compress")})
    caps.update({"collections": collections, "itertools": itertools_caps,
                 "defaultdict": collections.__safe_getattr__("defaultdict"),
                 "Counter": collections.__safe_getattr__("Counter"), "deque": collections.__safe_getattr__("deque"),
                 **{name: itertools_caps.__safe_getattr__(name) for name in ("product", "combinations", "permutations")},
                 "sys": SafeObject({"setrecursionlimit": _callable(lambda value: None, "bounded-interpreter-ignores-host-recursion-limit")})})
    rng_state={'value':None}
    def set_seed(seed):rng_state['value']=_SafeRandom(seed)
    if preprocessing_seed is not None:set_seed(preprocessing_seed)
    def seeded_method(name):
        def invoke(*args,**kwargs):
            if rng_state['value'] is None:raise UnsupportedCapture('unseeded reference random preprocessing requires explicit review')
            return rng_state['value'].__safe_getattr__(name).function(*args,**kwargs)
        return _callable(invoke,'random.seeded.'+name)
    random_caps=SafeObject({'Random':_callable(_SafeRandom,'random.Random'),'seed':_callable(set_seed,'random.seed'),
                            **{name:seeded_method(name) for name in ['randint','uniform','random','choice','shuffle','sample','choices','randrange']}})
    path_values={name:_callable(getattr(posixpath,name),'virtual_os.path.'+name) for name in ['basename','dirname','join','normpath','splitext','split','isabs']}
    path_values['abspath']=_callable(lambda value:posixpath.normpath(str(value)),'virtual_os.path.abspath')
    path_values['exists']=_callable(session.exists,'virtual_os.path.exists')
    path_values['isfile']=_callable(session.exists,'virtual_os.path.isfile')
    path_caps=SafeObject(path_values)
    def virtual_environment_get(name,default=None):
        if name!='NODEFILE_DIR':
            raise UnsupportedCapture('environment reads require an explicitly declared solver-storage key')
        return default
    virtual_environment=SafeObject({'get':_callable(virtual_environment_get,'virtual_os.environ.get')})
    os_caps=SafeObject({'path':path_caps,'fdopen':_callable(session.fdopen,'virtual_os.fdopen'),
                        'environ':virtual_environment,
                        'replace':_callable(session.replace,'virtual_os.replace'),
                        'makedirs':_callable(session.make_output_directory,'virtual_os.makedirs')})
    path_factory=_callable(lambda value:_VirtualPath(value,session),'virtual_path.Path',python_type=_VirtualPath)
    def heap_operation(name):
        def invoke(values,*args):
            if not isinstance(values,list):raise UnsupportedCapture('heap requires a source-owned list')
            if len(values)+(1 if name=='heappush' else 0)>2_000_000:raise UnsupportedCapture('heap capability element limit')
            return getattr(heapq,name)(values,*args)
        return _callable(invoke,'heapq.'+name)
    heap_caps=SafeObject({name:heap_operation(name) for name in ('heapify','heappush','heappop','heappushpop','heapreplace')})
    caps.update({'random':random_caps,'os':os_caps,'_os':os_caps,'Path':path_factory,'pathlib':SafeObject({'Path':path_factory}),
                 'tempfile':SafeObject({'mkstemp':_callable(session.temporary_file,'virtual_tempfile.mkstemp'),
                                        'gettempdir':_callable(lambda:posixpath.dirname(session.output_path) or '.', 'virtual_tempfile.gettempdir')}),
                 'heapq':heap_caps,'id':_callable(session.opaque_identity,'opaque-source-object-id')})
    session.allowed_imports = {name: caps[key] for name, key in [("gurobipy", "gurobipy"), ("numpy", "np"), ("math", "math"), ("json", "json"), ("time", "time"), ("argparse", "argparse"), ("collections", "collections"), ("itertools", "itertools"), ("sys", "sys"),('random','random'),('os','os'),('pathlib','pathlib'),('tempfile','tempfile'),('heapq','heapq')]}
    optimizers=dict(preprocessing_optimizers or {})
    if set(optimizers)-{'linear_sum_assignment'} or any(not isinstance(value,PreprocessingOptimizer) for value in optimizers.values()):
        raise ValueError('only explicit reviewed preprocessing optimizer handles may be registered')
    session.preprocessing_optimizers=optimizers
    if 'linear_sum_assignment' in optimizers:
        capability=optimizers['linear_sum_assignment']
        def lap(cost_matrix,*,maximize=False):
            import numpy as np
            _guard_data_size(cost_matrix,max_array_elements)
            matrix=np.array(_unwrap(cost_matrix),copy=True)
            if matrix.ndim!=2 or matrix.dtype.kind not in 'biuf' or not np.isfinite(matrix).all() or type(maximize) is not bool:
                raise UnsupportedCapture('LAP preprocessing requires a finite numeric matrix and explicit bool sense')
            matrix_sha=_sha(matrix.tobytes(order='C'))
            identity={'primitive':'linear_sum_assignment','shape':list(matrix.shape),'dtype':str(matrix.dtype),
                      'matrix_bytes_sha256':matrix_sha,'maximize':maximize,'implementation':capability.implementation,
                      'version':capability.version,'review_sha256':capability.review_sha256,
                      'implementation_sha256':capability.implementation_sha256,
                      'test_fixture_only':capability.test_fixture_only}
            index=len(session.preprocessing_optimizer_results)
            call_record={**identity,'elapsed_s':0.0,'replayed_not_optimized':preprocessing_replay is not None,
                         'implementation_artifact':capability.implementation_artifact,
                         'outcome':'started','cost_scope':'Reviewed assignment optimization primitive; every actual call belongs to chain cost, including a source branch that directly returns a LAP solution'}
            session.preprocessing_optimizer_calls.append(call_record)
            if preprocessing_replay is not None:
                if index>=len(preprocessing_replay) or preprocessing_replay[index]['identity']!=identity:
                    raise UnsupportedCapture('preprocessing replay input/binding differs from captured model')
                rows,columns=preprocessing_replay[index]['rows'],preprocessing_replay[index]['columns']
                elapsed=0.0;replayed=True
            else:
                start=time.perf_counter()
                try:
                    rows,columns=capability.function(matrix,maximize=maximize)
                finally:
                    call_record['elapsed_s']=time.perf_counter()-start
                    call_record['outcome']='provider_returned_or_raised'
                elapsed=call_record['elapsed_s'];replayed=False
                rows,columns=np.asarray(rows),np.asarray(columns)
                if rows.ndim!=1 or columns.ndim!=1 or rows.dtype.kind not in 'iu' or columns.dtype.kind not in 'iu':
                    raise UnsupportedCapture('reviewed LAP provider indices must be integer vectors')
                rows,columns=list(map(int,rows)),list(map(int,columns))
            if (len(rows)!=min(matrix.shape) or len(columns)!=len(rows) or len(set(rows))!=len(rows) or len(set(columns))!=len(columns)
                    or any(type(row) is not int or not 0<=row<matrix.shape[0] for row in rows)
                    or any(type(column) is not int or not 0<=column<matrix.shape[1] for column in columns)):
                raise UnsupportedCapture('reviewed LAP provider returned an invalid index assignment')
            session.preprocessing_optimizer_results.append({'identity':identity,'rows':rows,'columns':columns})
            call_record.update(elapsed_s=elapsed,replayed_not_optimized=replayed,outcome='validated_assignment')
            return SafeArray(rows,max_elements=max_array_elements),SafeArray(columns,max_elements=max_array_elements)
        optimizer_space=SafeObject({'linear_sum_assignment':_callable(lap,'reviewed-preprocessing.linear_sum_assignment',fatal=True)})
        caps['linear_sum_assignment']=optimizer_space.__safe_getattr__('linear_sum_assignment')
        caps['scipy']=SafeObject({'optimize':optimizer_space})
        session.allowed_imports.update({'scipy':caps['scipy'],'scipy.optimize':optimizer_space})
    modules=dict(source_modules or {})
    for name,capability in modules.items():
        if not re.fullmatch(r'[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*',name) or name in session.allowed_imports or name in caps or not isinstance(capability,SourceModuleCapability):
            raise ValueError('source helper modules require distinct explicit source-bound local translations')
        session.allowed_imports[name]=capability.namespace
    session.source_modules=modules
    from .callback import seal_callback_capability_factory
    seal_callback_capability_factory(session,caps)
    return caps, session


def _static_screen(tree):
    """Conservative workflow screen, including indirect solve-in-loop helpers."""
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    calls = {name: {node.func.id for node in ast.walk(function) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)} for name, function in functions.items()}
    solves = {name for name, function in functions.items() if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "optimize" for n in ast.walk(function))}
    reachable = set(solves)
    while True:
        updated = reachable | {name for name, targets in calls.items() if targets & reachable}
        if updated == reachable: break
        reachable = updated
    reasons, optimize_nodes, model_nodes = [], [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "optimize":
                optimize_nodes.append(node)
                if node.args or node.keywords: reasons.append({"capability": "callback_or_optimize_arguments", "line": node.lineno})
            if node.func.attr in ("cbLazy", "cbCut", "cbGet", "cbGetSolution"):
                reasons.append({"capability": "solver_callback", "line": node.lineno})
            if node.func.attr == "Model": model_nodes.append(node)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Model":
            model_nodes.append(node)
        if isinstance(node, (ast.For, ast.While)):
            for inner in ast.walk(node):
                if isinstance(inner, ast.Call) and ((isinstance(inner.func, ast.Attribute) and inner.func.attr == "optimize") or (isinstance(inner.func, ast.Name) and inner.func.id in reachable)):
                    reasons.append({"capability": "iterative_optimization_workflow", "line": inner.lineno})
    if len(optimize_nodes) != 1: reasons.append({"capability": "multiple_or_missing_optimize_sites", "count": len(optimize_nodes)})
    if len(model_nodes) != 1: reasons.append({"capability": "multiple_or_missing_model_sites", "count": len(model_nodes)})
    return functions, optimize_nodes, reasons


@dataclass
class CaptureResult:
    complete: bool
    model: Any = None
    entrypoint: str | None = None
    capabilities: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    unsupported: list[dict] = field(default_factory=list)
    session: Any = field(default=None, repr=False)

    @property
    def model_ir(self):
        return self.model.to_ir() if self.model is not None else None

    def to_dict(self):
        return {"schema": "frontier-source-capture-v1", "complete_static_model": self.complete,
                "model": self.model_ir, "entrypoint": self.entrypoint, "capabilities": self.capabilities,
                "provenance": self.provenance, "unsupported": self.unsupported,
                "source_verified": False, "numerically_runnable": False,
                "counting_scope": "Captured mathematical formulation only; independent source-output gate and runtime binding still required"}


def capture_model(source, instance, source_sha, entry=None, limits=None, *, preprocessing_optimizers=None,source_modules=None):
    path = source if isinstance(source, Path) else None
    if isinstance(source, str) and "\n" not in source and Path(source).is_file(): path = Path(source)
    raw = path.read_bytes() if path is not None else source.encode() if isinstance(source, str) else source
    if not isinstance(raw, bytes): raise TypeError("source must be text, bytes or caller-owned source path")
    actual = _sha(raw)
    if actual != source_sha: raise ValueError("source SHA mismatch")
    text = raw.decode("utf-8-sig")
    provenance = {"source_code_sha256": actual, "source_path": str(path) if path else None,
                  "instance_semantic_payload_sha256": _semantic_sha(instance),
                  "instance_ordered_payload_sha256": _ordered_sha(instance),
                  "upstream_module_imported_or_executed": False,
                  "reference_logging_hooks_omitted": True,
                  "source_top_level_statements_not_executed": True}
    tree = ast.parse(text)
    functions, optimize_nodes, reasons = _static_screen(tree)
    callback_only = reasons and all(reason["capability"] in ("callback_or_optimize_arguments", "solver_callback") for reason in reasons)
    if reasons and not callback_only:
        return CaptureResult(False, provenance=provenance, unsupported=reasons)
    if entry is None:
        if 'main' in functions:
            # Main owns pre-model input normalization in several real tasks.
            # Picking only the optimization helper can silently omit it.
            entry='main'
        else:
            location = optimize_nodes[0].lineno
            owners = [name for name, function in functions.items() if function.lineno <= location <= function.end_lineno]
            if len(owners) != 1:
                return CaptureResult(False, provenance=provenance, unsupported=[{"capability": "explicit_entry_required"}])
            entry = owners[0]
    if entry not in functions:
        return CaptureResult(False, entrypoint=entry, provenance=provenance, unsupported=[{"capability": "entry_not_found"}])
    configuration = dict(limits or {}) if not isinstance(limits, Limits) else {}
    numeric_limit = configuration.pop("max_array_elements", 2_000_000)
    input_limit = configuration.pop("max_input_bytes", 64 * 1024 * 1024)
    instance_path = configuration.pop("bound_instance_path", "instance.json")
    output_path = configuration.pop("bound_output_path", "solution.json")
    source_time_limit = configuration.pop("source_time_limit", 300)
    preprocessing_seed = configuration.pop('preprocessing_seed',None)
    symbolic_names = ("max_variables", "max_constraints", "max_terms", "max_addvars_entries", "max_source_name_bytes")
    symbolic_values = dict(configuration.pop("symbolic", {}))
    for name in symbolic_names:
        if name in configuration: symbolic_values[name] = configuration.pop(name)
    api = GurobiAPI(limits=SymbolicLimits(**symbolic_values))
    interpreter_limits = limits if isinstance(limits, Limits) else Limits(**configuration)
    caps, session = make_capabilities(instance, bound_instance_path=instance_path, bound_output_path=output_path,
                                      time_limit=source_time_limit, max_array_elements=numeric_limit, max_input_bytes=input_limit, api=api,
                                      preprocessing_seed=preprocessing_seed,preprocessing_optimizers=preprocessing_optimizers,source_modules=source_modules)
    provenance['preprocessing_seed_chosen']=preprocessing_seed
    # Keep attempts visible even when source takes its direct-LAP branch or
    # later construction fails; absence of a model is not zero optimizer cost.
    provenance['preprocessing_optimizer_calls']=session.preprocessing_optimizer_calls
    provenance['source_helper_modules']={name:{'source_sha256':value.source_sha256,'implementation_sha256':value.implementation_sha256} for name,value in session.source_modules.items()}
    imports = session.allowed_imports
    try:
        interpreter = Interpreter(capabilities=caps, limits=interpreter_limits, allowed_imports=imports).load(text, filename=str(path or "<bound-source>"))
    except Exception as error:
        return CaptureResult(False, entrypoint=entry, provenance=provenance,
                             unsupported=[{"capability": "module_definition_or_default", "error_type": type(error).__name__, "detail": str(error)}], session=session)
    session.interpreter = interpreter
    session.source_text, session.source_bytes, session.source_sha = text, raw, actual
    session.interpreter_limits, session.max_array_elements = interpreter_limits, numeric_limit
    function = functions[entry]
    parameters = [x.arg for x in function.args.posonlyargs + function.args.args]
    required = len(parameters) - len(function.args.defaults)
    data_names = {"instance", "data", "inst", "instance_data", "input_data"}
    bindings = {**session.argument_bindings, **{name: session.instance for name in data_names}}
    if any(name not in bindings for name in parameters[:required]) and "main" in functions:
        entry, function, parameters, required = "main", functions["main"], [], 0
    kwargs = {name: bindings[name] for name in parameters if name in bindings}
    session.entrypoint, session.entry_kwargs = entry, kwargs
    try:
        interpreter.call(entry, **kwargs)
    except CaptureNeedsCapability as boundary:
        model = getattr(boundary, "model", None)
        session.pending_model = model
        session.pending_callback = getattr(boundary, "callback", None)
        provenance.update({'preprocessing_optimizer_calls':session.preprocessing_optimizer_calls,
                           'preprocessing_optimizer_results_sha256':_semantic_sha(session.preprocessing_optimizer_results)})
        try:
            from .callback import seal_callback_capture
            seal_callback_capture(session)
        except Exception as error:
            reasons = list(reasons) + [{"capability": "callback_binding_requires_review", "error_type": type(error).__name__, "detail": str(error)}]
        return CaptureResult(False, model, entry, {"static_single_model": len(session.api.models) == 1,
                                                  "callback_required": True}, provenance,
                             reasons or [{"capability": getattr(boundary, "capability", "callback")}], session)
    except CaptureComplete as boundary:
        model = getattr(boundary, "model", None)
        if model is None and len(session.api.models) == 1: model = session.api.models[0]
        if model is None or len(session.api.models) != 1:
            return CaptureResult(False, entrypoint=entry, provenance=provenance, unsupported=[{"capability": "non_single_model_boundary"}], session=session)
        try:
            encoded=model.to_ir()
        except Exception as error:
            return CaptureResult(False, model, entry, {}, provenance,
                                 [{"capability":"mathematical_ir_incomplete","error_type":type(error).__name__,"detail":str(error)}],session)
        if not encoded.get('construction_complete'):
            return CaptureResult(False, model, entry, {}, provenance,
                                 [{"capability":"unconsumed_model_capabilities","required":encoded.get('required_capabilities')}],session)
        provenance.update({"entrypoint": entry, "virtual_io_events": session.io_events,
                           'preprocessing_optimizer_calls':session.preprocessing_optimizer_calls,
                           'preprocessing_optimizer_results_sha256':_semantic_sha(session.preprocessing_optimizer_results),
                           "interpreter_limits":vars(interpreter_limits),"symbolic_limits":vars(api.limits),
                           "max_array_elements":numeric_limit,"max_input_bytes":input_limit,
                           "instance_isolation":"deepcopy plus exact virtual JSON; engineering memory overhead belongs to preparation, not solver budget",
                           "skipped_top_level": getattr(interpreter, "skipped_top_level", None)})
        return CaptureResult(True, model, entry, {"static_single_model": True, "first_optimize_boundary": True,
                                                "independent_source_verifier_required": True}, provenance, [], session)
    except Exception as error:
        return CaptureResult(False, entrypoint=entry, provenance=provenance,
                             unsupported=[{"capability": "ast_or_symbolic_operation", "error_type": type(error).__name__, "detail": str(error)}], session=session)
    return CaptureResult(False, entrypoint=entry, provenance=provenance, unsupported=[{"capability": "no_capture_boundary"}], session=session)


@dataclass
class SourceDecodeResult:
    complete: bool
    solution: Any = None
    unsupported: list[dict] = field(default_factory=list)
    provenance: dict = field(default_factory=dict)
    model_variables: dict = field(default_factory=dict)

    def to_dict(self):
        return {"schema":"frontier-source-decode-v1","complete":self.complete,"solution":self.solution,
                "unsupported":self.unsupported,"provenance":self.provenance,
                "complete_source_model_variables":self.model_variables,
                "source_verified":False,"solver_executed":False}


def decode_source_solution(captured, assignments, snapshot=None, *, callback_session=None):
    """Rerun safe source output logic using an explicitly supplied solver result.

    The symbolic solve call injects a snapshot; it never runs an optimizer. Raw
    reported objective/status/bound/gap are preserved. Missing metadata remains
    unavailable, so source code that genuinely requires it may reject.
    """
    callback_mode=(not captured.complete and callback_session is not None and captured.capabilities.get('callback_required') is True)
    if captured.session is None or captured.model is None or (not captured.complete and not callback_mode):
        return SourceDecodeResult(False,unsupported=[{"capability":"complete_static_capture_required"}])
    if captured.complete and callback_session is not None:
        return SourceDecodeResult(False,unsupported=[{'capability':'callback_session_requires_its_dynamic_capture'}])
    if snapshot is None and isinstance(assignments,dict) and {'values','status'}<=set(assignments):
        snapshot=dict(assignments);assignments=snapshot['values']
    if not isinstance(snapshot,dict) or 'status' not in snapshot:
        return SourceDecodeResult(False,unsupported=[{"capability":"explicit_solver_status_required"}])
    if not isinstance(assignments,dict):
        return SourceDecodeResult(False,unsupported=[{'capability':'exact_complete_canonical_assignment_required'}])
    try:
        if any(isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) for value in assignments.values()):
            raise ValueError('candidate values must be finite JSON numbers')
        _json_bytes(assignments)
    except (ValueError,TypeError,OverflowError) as error:
        return SourceDecodeResult(False,unsupported=[{'capability':'finite_canonical_assignment_required','detail':str(error)}])
    snapshot={**snapshot,'values':dict(assignments)}
    expected_names={v.name for v in captured.model.variables}
    if set(assignments)!=expected_names:
        return SourceDecodeResult(False,unsupported=[{"capability":"exact_complete_canonical_assignment_required"}])
    original=captured.session
    if _sha(original.source_bytes)!=captured.provenance.get('source_code_sha256') or original.source_bytes.decode('utf-8-sig')!=original.source_text:
        return SourceDecodeResult(False,unsupported=[{'capability':'captured_source_bytes_changed'}])
    if _semantic_sha(json.loads(original.inputs[original.input_path]))!=captured.provenance.get('instance_semantic_payload_sha256'):
        return SourceDecodeResult(False,unsupported=[{'capability':'captured_instance_payload_changed'}])
    if _ordered_sha(json.loads(original.inputs[original.input_path]))!=captured.provenance.get('instance_ordered_payload_sha256'):
        return SourceDecodeResult(False,unsupported=[{'capability':'captured_instance_object_order_changed'}])
    if _semantic_sha(original.preprocessing_optimizer_results)!=captured.provenance.get('preprocessing_optimizer_results_sha256'):
        return SourceDecodeResult(False,unsupported=[{'capability':'captured_preprocessing_result_changed'}])
    current_modules={name:{'source_sha256':value.source_sha256,'implementation_sha256':value.implementation_sha256} for name,value in original.source_modules.items()}
    if current_modules!=captured.provenance.get('source_helper_modules',{}):
        return SourceDecodeResult(False,unsupported=[{'capability':'captured_source_helper_binding_changed'}])
    expected_ir=_semantic_sha(captured.model_ir)
    injected=[]
    def handler(model,*args,**kwargs):
        if injected:
            raise UnsupportedCapture('source decoder may inject exactly one solve snapshot')
        if callback_mode:
            from .callback import validate_decoder_replay
            if len(args)==1 and not kwargs:
                callback=args[0]
            elif not args and set(kwargs)=={'callback'}:
                callback=kwargs['callback']
            else:
                raise UnsupportedCapture('callback decoder requires exactly the original source callback')
            replay_ir=validate_decoder_replay(captured,callback_session,model,callback,interpreter,
                                             replay_session=session,assignments=assignments,snapshot=snapshot)
        else:
            if args or kwargs:raise UnsupportedCapture('static source decoder does not consume optimize arguments')
            replay_ir=model.to_ir()
        if _semantic_sha(replay_ir)!=expected_ir:
            raise UnsupportedCapture('source model changed during candidate decoding')
        injected.append(True)
        return snapshot
    api=GurobiAPI(limits=original.api.limits,solve_handler=handler)
    original_instance=json.loads(original.inputs[original.input_path])
    caps,session=make_capabilities(original_instance,bound_instance_path=original.input_path,
                                  bound_output_path=original.output_path,
                                  time_limit=original.argument_bindings['time_limit'],api=api,
                                  max_array_elements=original.max_array_elements,max_input_bytes=original.max_input_bytes,
                                  preprocessing_seed=original.preprocessing_seed,
                                  preprocessing_optimizers=original.preprocessing_optimizers,
                                  preprocessing_replay=original.preprocessing_optimizer_results,source_modules=original.source_modules)
    provenance={'source_code_sha256':original.source_sha,'captured_model_ir_sha256':expected_ir,
                'instance_ordered_payload_sha256':captured.provenance['instance_ordered_payload_sha256'],
                'canonical_assignment_sha256':_semantic_sha(assignments),'provider_status_preserved':snapshot['status'],
                'reported_objective_preserved':snapshot.get('objective'),
                'callback_candidate_native_consumption_required':callback_mode,
                'numerical_solver_called':False,'source_runtime_metadata_scope':'source rebuild/output time; never substituted for canonical Observation.t'}
    try:
        interpreter=Interpreter(capabilities=caps,limits=original.interpreter_limits,allowed_imports=session.allowed_imports)
        session.interpreter=interpreter
        session.source_text,session.source_bytes,session.source_sha=original.source_text,original.source_bytes,original.source_sha
        if callback_mode:
            from .callback import seal_callback_replay_runtime
            seal_callback_replay_runtime(session,interpreter)
        interpreter.load(original.source_text,filename='<bound-source-decode>')
        entry='main' if 'main' in interpreter.functions else original.entrypoint
        kwargs={} if entry=='main' else dict(original.entry_kwargs)
        for key in ('instance','data','inst','instance_data','input_data'):
            if key in kwargs:kwargs[key]=session.instance
        returned=interpreter.call(entry,**kwargs)
        if len(injected)!=1:raise UnsupportedCapture('source output path did not consume exactly one candidate snapshot')
        if len(session.preprocessing_optimizer_results)!=len(original.preprocessing_optimizer_results):
            raise UnsupportedCapture('source decoder did not replay every captured preprocessing optimization')
        solution=json.loads(session.outputs[session.output_path]) if session.output_path in session.outputs else returned
        _json_bytes(solution)
        if not isinstance(solution,(dict,list)):
            raise UnsupportedCapture('source builder produced no structured source solution')
        model_variables={}
        for variable in captured.model.variables:
            if variable.source_name in model_variables:
                raise UnsupportedCapture('duplicate source variable names cannot form a complete witness map')
            model_variables[variable.source_name]=assignments[variable.name]
        provenance.update({'entrypoint':entry,'virtual_io_events':session.io_events,
                           'preprocessing_optimizer_calls':session.preprocessing_optimizer_calls,
                           'interpreted_functions':sorted(interpreter.called_functions),
                           'complete_source_model_variables_sha256':_semantic_sha(model_variables),
                           'complete_vector_scope':'Current candidate canonical values exported with captured source variable names; never copied from a reference result'})
        if callback_mode:
            # Preserve native termination separately from the status code that
            # the original Gurobi-shaped source consumes (e.g. configured gap).
            provenance['callback_native_candidate_consumption']=callback_session.receipt()['consumed_candidate']
        return SourceDecodeResult(True,solution,[],provenance,model_variables)
    except Exception as error:
        return SourceDecodeResult(False,unsupported=[{'capability':'source_output_decoder','error_type':type(error).__name__,'detail':str(error)}],provenance=provenance)
