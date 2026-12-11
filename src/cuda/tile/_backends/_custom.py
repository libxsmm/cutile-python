# SPDX-FileCopyrightText: Copyright (c) <2026> Intel Corporation. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
"""Backend registry and launch dispatch for non-CUDA backends."""

from __future__ import annotations

from collections import OrderedDict
import contextlib
from dataclasses import dataclass
import gc
import importlib
import logging
import sys
import threading
import time
from types import MappingProxyType
from typing import Any, Hashable, Mapping, Protocol

from cuda.tile._cext import _synchronize_context, default_tile_context
from cuda.tile._cext import launch as _cext_launch
from cuda.tile.compilation import ConstantConstraint, KernelSignature, mangle_kernel_name
from cutile_cache._cache import cache_key, cache_lookup, cache_store, evict_lru

from ._signature import (
    DEFAULT_BASE_ADDRESS_ALIGNMENT, ArrayArgument, array_metadata, build_signature,
    constant_key, constant_parameters,
)

logger = logging.getLogger(__name__)


class Backend(Protocol):
    """A backend module or object, as accepted by :func:`set_backend`.

    An optional ``resolve_options(options, kernel, args, launch)`` may replace
    normalized options. On a launch cache miss it receives ``(stream, grid)``
    and runs outside the compile lock, serialized per kernel. Compile-only
    calls and benchmarks pass ``None`` and must not launch candidates.
    ``launch_cache_key(options, grid)`` may add a hashable specialization to
    both Python and native launch caches. Binaries remain grid-independent.
    """

    #: Target name, e.g. ``"cpu"``; part of the disk cache key.
    name: str
    #: TileIR bytecode version that ``compile`` reads, e.g. ``"13.3"``.
    bytecode_version: str

    def normalize_options(self, options: Mapping[str, Any]) -> Hashable:
        """Validate the options of a :func:`backend_options` block, rejecting
        unknown keys, into a value with a stable ``repr`` that covers everything
        affecting ``compile``."""

    def compiler_identity(self, options: Hashable) -> str | None:
        """Identify everything besides the bytecode that affects ``compile``;
        ``None`` disables the disk cache."""

    def compile(self, bytecode: bytes, signature: KernelSignature,
                options: Hashable) -> bytes:
        """Compile TileIR bytecode into a binary."""

    def load(self, binary: bytes, signature: KernelSignature, options: Hashable) -> Any:
        """Prepare a binary for launching; called once per binary."""

    def launch(self, loaded: Any, stream: Any, grid: Any, args: tuple) -> None:
        """Run ``load``'s result synchronously. ``args`` holds the kernel arguments
        without compile-time constants, with each array as an :class:`ArrayArgument`.

        A backend may also define ``launch_flat(loaded, stream, grid, values)``,
        which receives each array as its pointer, shape and strides, inline. It is
        used only for argument layouts that ``launch`` has accepted before.

        A backend may also define ``make_launch_cache(constants, limit)`` to
        provide a native cache for repeated launches. Its ``launch`` returns
        ``True`` on execution, ``None`` for unsupported arguments, or an opaque
        layout token on a miss. ``insert(args, loaded, token)`` must reject
        layouts that changed since that lookup. By default the cache receives
        the scoped options mapping; ``prepare_native_launch_options(options)``
        may provide a launch-only value instead."""

    def synchronize(self, stream: Any) -> None:
        """Wait for work queued on ``stream``."""


_BACKEND_ATTRIBUTES = (*Backend.__annotations__,
                       *(name for name, value in vars(Backend).items()
                         if callable(value) and not name.startswith("_")))

# Per kernel, at most this many argument layouts and binaries stay cached.
_CACHE_LIMIT = 256

_NO_OPTIONS = MappingProxyType({})

_backend = None


class _ThreadState(threading.local):
    options = None
    normalized = None


_tls = _ThreadState()


def _import_backend_module(module: str):
    # Support shorthand names (e.g. "xpu") for built-in backends.
    candidates = [module]
    if "." not in module:
        candidates.insert(0, f"cuda.tile._backends.{module}")

    for name in candidates:
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as exc:
            # Only ignore "module not found" for the candidate itself.
            if exc.name != name:
                raise
    raise ModuleNotFoundError(
        f"Could not import backend module '{module}'. "
        f"Tried: {', '.join(candidates)}"
    )


def set_backend(backend) -> None:
    """Select the backend that runs :func:`cuda.tile.launch`.

    The selection is process-wide and is not inferred from kernel arguments.
    Callers must coordinate backend changes across threads.
    :func:`backend_options` blocks apply to the current thread.

    Args:
        backend: A :class:`Backend` module (or object) or its name. Short names
            such as ``"cpu"`` or ``"xpu"`` select the built-in backends. ``None``
            restores the default CUDA path.
    """
    global _backend
    if isinstance(backend, str):
        backend = _import_backend_module(backend)
    if backend is not None:
        missing = [name for name in _BACKEND_ATTRIBUTES
                   if not hasattr(backend, name)]
        if missing:
            raise TypeError(
                f"{backend!r} is not a cuTile backend; it lacks "
                f"{', '.join(missing)}")
        hash(backend)  # identifies cached binaries
    _backend = backend


def get_backend():
    """Return the active backend, or ``None`` for CUDA."""
    return _backend


@contextlib.contextmanager
def backend_options(options):
    """Scope options of the active backend for the compiles and launches in the block.

    The backend's ``normalize_options`` validates them. Options that affect
    code generation select the compiled binary; the others, such as the CPU
    backend's ``num_cpu_threads``, only apply when launching.
    """
    previous = getattr(_tls, "options", None)
    _tls.options = MappingProxyType(dict(options or {}))
    try:
        yield
    finally:
        _tls.options = previous


def current_options():
    """Options of the innermost enclosing :func:`backend_options` block."""
    return getattr(_tls, "options", None) or _NO_OPTIONS


def _backend_options(backend):
    options = current_options()
    memo = getattr(_tls, "normalized", None)
    if memo is not None and memo[0] is backend and memo[1] is options:
        return memo
    normalized = backend.normalize_options(options)
    prepare = getattr(backend, "prepare_native_launch_options", None)
    memo = (backend, options, normalized, options if prepare is None else prepare(options))
    _tls.normalized = memo
    return memo


def _normalized_options(backend):
    return _backend_options(backend)[2]


@dataclass(frozen=True, eq=False)
class CompiledKernel:
    """A backend binary with everything needed to launch it."""

    backend: Any
    binary: bytes
    signature: KernelSignature
    options: Hashable
    loaded: Any
    constants: tuple[bool, ...]

    @property
    def symbol(self) -> str:
        return self.signature.symbol


class _KernelCache:
    __slots__ = ("constants", "launches", "flat_launches", "native_launch",
                 "native_launches", "binaries", "lock",
                 "compile_lock", "resolve_lock")

    def __init__(self, constants: tuple[bool, ...]):
        # Whether each kernel parameter is a compile-time constant.
        self.constants = constants
        # (backend, options, launch specialization, builder, layouts) -> CompiledKernel.
        self.launches = OrderedDict()
        # Layouts that `launch` accepted, keyed by _flat_arguments -> CompiledKernel.
        self.flat_launches = OrderedDict()
        self.native_launch = None
        self.native_launches = OrderedDict()
        # (backend, options, mangled name, symbol) -> CompiledKernel; only
        # accessed under compile_lock.
        self.binaries = OrderedDict()
        # Guards `launches`; held only briefly so that cache hits never wait
        # for a compile.
        self.lock = threading.Lock()
        # Serializes the compiles of this kernel.
        self.compile_lock = threading.Lock()
        self.resolve_lock = threading.RLock()


def _kernel_cache(kernel) -> _KernelCache:
    try:
        return kernel._cutile_backend_cache
    except AttributeError:
        return kernel.__dict__.setdefault(
            "_cutile_backend_cache", _KernelCache(constant_parameters(kernel)))


def _lru_get(cache: OrderedDict, key):
    value = cache.get(key)
    if value is not None:
        cache.move_to_end(key)
    return value


def _lru_put(cache: OrderedDict, key, value) -> None:
    cache[key] = value
    if len(cache) > _CACHE_LIMIT:
        cache.popitem(last=False)


def _describe(constants, args) -> tuple:
    """Return each argument's :class:`ArrayArgument`, or ``None`` if it is none."""
    if len(args) != len(constants):
        raise TypeError(
            f"kernel expects {len(constants)} arguments, got {len(args)}")
    arrays = []
    for value, constant in zip(args, constants):
        array = None
        if not constant:
            try:
                array = array_metadata(value)
            except TypeError:
                pass
        arrays.append(array)
    return tuple(arrays)


def _argument_key(value, constant: bool, array: ArrayArgument | None):
    """The dependencies of the default signature builder."""
    if constant:
        return constant_key(value)
    if array is None:
        return type(value)
    return (array.dtype, array.shape, array.strides,
            array.pointer % DEFAULT_BASE_ADDRESS_ALIGNMENT == 0)


_SCALAR_TYPES = (int, float, bool)


def _flat_arguments(backend, constants, args, variant):
    """Return a layout key and ``launch_flat`` values for ``args``, or ``None`` if
    an argument is neither a builtin scalar nor an array with ``data_ptr()``.

    The key covers everything ``_argument_key`` and ``check_argument`` depend on.
    """
    if len(args) != len(constants):
        return None
    key = [backend, _normalized_options(backend), variant]
    values = []
    tensor_type = getattr(sys.modules.get("torch"), "Tensor", None)
    for value, constant in zip(args, constants):
        if constant:
            key.append(constant_key(value))
        elif type(value) in _SCALAR_TYPES:
            key.append(type(value))
            values.append(value)
        else:
            data_ptr = getattr(value, "data_ptr", None)
            if not callable(data_ptr):
                return None
            pointer = int(data_ptr())
            if type(value) is tensor_type:
                shape = value.shape
                strides = value.stride()
            else:
                shape = tuple(map(int, value.shape))
                strides = tuple(map(int, value.stride()))
            key.append((value.dtype, getattr(value, "device", "cpu"), shape, strides,
                          pointer % DEFAULT_BASE_ADDRESS_ALIGNMENT == 0))
            values.append(pointer)
            values += shape
            values += strides
    return tuple(key), values


def _runtime_arguments(args, constants, arrays) -> tuple:
    """The arguments a backend's ``launch`` receives; see :class:`Backend`."""
    return tuple(value if array is None else array
                 for value, constant, array in zip(args, constants, arrays)
                 if not constant)


def _compile_for_launch(backend, kernel, cache, args, arrays, signature_builder,
                        launch=None, variant=None):
    options = _normalized_options(backend)
    resolve = getattr(backend, "resolve_options", None)
    if resolve is not None and launch is None:
        options = resolve(options, kernel, args, None)
    key = (backend, options, variant, signature_builder,
           tuple(map(_argument_key, args, cache.constants, arrays)),
           # A custom builder may assume divisibility by a non-power of two.
           tuple(array.pointer if array is not None else None for array in arrays)
           if signature_builder is not build_signature else None)
    with cache.lock:
        compiled = _lru_get(cache.launches, key)
    if compiled is not None:
        return compiled
    if resolve is not None and launch is not None:
        with cache.resolve_lock:
            with cache.lock:
                compiled = _lru_get(cache.launches, key)
            if compiled is not None:
                return compiled
            options = resolve(options, kernel, args, launch)
            return _compile_launch_miss(backend, kernel, cache, args, signature_builder,
                                        key, options)
    return _compile_launch_miss(backend, kernel, cache, args, signature_builder, key, options)


def _compile_launch_miss(backend, kernel, cache, args, signature_builder, key, options):
    with cache.compile_lock:
        with cache.lock:
            compiled = _lru_get(cache.launches, key)
        if compiled is None:
            compiled = _compile(kernel, cache, backend,
                                signature_builder(kernel, args), options)
            with cache.lock:
                _lru_put(cache.launches, key, compiled)
    return compiled


def _active_backend():
    backend = _backend
    if backend is None:
        raise RuntimeError("no backend is active; see cuda.tile.set_backend()")
    return backend


def compile_for_launch(kernel, args, *, signature_builder=build_signature):
    """Return the active backend's :class:`CompiledKernel` for ``args``.

    ``signature_builder(kernel, args)`` may add assumptions to the signature,
    as long as they only depend on constants, scalar types and array
    dtypes, shapes, strides and alignment.
    """
    backend = _active_backend()
    args = tuple(args)
    cache = _kernel_cache(kernel)
    arrays = _describe(cache.constants, args)
    return _compile_for_launch(
        backend, kernel, cache, args, arrays, signature_builder)


def _compile(kernel, cache, backend, signature, options, prepared=None):
    name = kernel._annotated_function.pyfunc.__name__
    key = (backend, options, mangle_kernel_name(name, signature), signature.symbol)
    compiled = _lru_get(cache.binaries, key)
    if compiled is None:
        binary, signature = _compile_binary(kernel, backend, signature, options, prepared)
        loaded = backend.load(binary, signature, options)
        constants = tuple(isinstance(parameter, ConstantConstraint)
                          for parameter in signature.parameters)
        compiled = CompiledKernel(
            backend, binary, signature, options, loaded, constants)
        _lru_put(cache.binaries, key, compiled)
    return compiled


def _compile_prepared(kernel, backend, signature, options, prepared):
    cache = _kernel_cache(kernel)
    with cache.compile_lock:
        return _compile(kernel, cache, backend, signature, options, prepared)


def compile_bytecode(kernel, backend, signature) -> tuple[bytes, KernelSignature]:
    """Compile ``kernel`` to architecture-independent TileIR bytecode for ``backend``."""
    from cuda.tile._compile import compile_tile, parse_bytecode_version

    result = compile_tile(
        kernel._annotated_function, (signature,), None,
        kernel._compiler_options, default_tile_context,
        bytecode_version=parse_bytecode_version(backend.bytecode_version),
        return_bytecode=True, return_cubin=False)
    [signature] = result.kernel_signatures
    return bytes(result.bytecode), signature


def _compile_binary(kernel, backend, signature, options, prepared):
    bytecode, signature = (compile_bytecode(kernel, backend, signature)
                           if prepared is None else prepared)

    context = default_tile_context
    cache_dir = context.config.cache_dir
    disk_key = None
    if cache_dir is not None:
        identity = backend.compiler_identity(options)
        if identity is None:
            logger.warning("disk cache disabled: backend compiler identity is unknown")
        else:
            # Backends ignore the kernel's opt_level, so it is not part of the key.
            disk_key = cache_key(f"cutile-backend-v3:{identity}", backend.name, 0, bytecode)
            binary = cache_lookup(cache_dir, disk_key)
            if binary is not None:
                return binary, signature

    binary = backend.compile(bytecode, signature, options)
    if not isinstance(binary, bytes):
        raise TypeError("backend compile() must return bytes")
    if disk_key is not None:
        cache_store(cache_dir, disk_key, binary)
        evict_lru(cache_dir, context.config.cache_size_limit)
    return binary, signature


def launch(stream, grid, kernel, kernel_args, /, **options):
    """Launch a cuTile kernel.

    Runs on the backend selected with :func:`cuda.tile.set_backend`, or on CUDA
    if no backend is selected. Arguments never override the selection.

    Args:
        stream: The stream to execute the |kernel| on.
        grid: Tuple of up to 3 grid dimensions to execute the |kernel| over.
        kernel: The |kernel| to execute.
        kernel_args: Positional arguments to pass to the kernel.
        **options: CUDA launch options, such as ``programmatic_dependent_launch``.
    """
    backend = _backend
    if backend is None:
        # Calls without options avoid the slower keyword-argument call.
        if options:
            return _cext_launch(stream, grid, kernel, kernel_args, **options)
        return _cext_launch(stream, grid, kernel, kernel_args)
    if options:
        raise TypeError(f"launch options {', '.join(map(repr, options))} are only "
                        f"supported on CUDA")
    args = tuple(kernel_args)
    cache = _kernel_cache(kernel)
    specialize = getattr(backend, "launch_cache_key", None)
    variant = None if specialize is None else specialize(_normalized_options(backend), grid)
    native = None
    factory = getattr(backend, "make_launch_cache", None)
    if factory is not None:
        _, _, normalized, launch_options = _backend_options(backend)
        native_key = (backend, normalized, variant)
        memo = cache.native_launch
        if memo is not None and memo[0] == native_key:
            native = memo[1]
        else:
            with cache.lock:
                native = _lru_get(cache.native_launches, native_key)
                if native is None:
                    native = factory(cache.constants, _CACHE_LIMIT)
                    _lru_put(cache.native_launches, native_key, native)
                    if len(cache.native_launches) > 4:
                        cache.native_launches.popitem(last=False)
                cache.native_launch = (native_key, native)
        native_result = native.launch(args, stream, grid, launch_options)
        if native_result is True:
            return
        if native_result is None:
            native = None
    launch_flat = getattr(backend, "launch_flat", None)
    flat = launch_flat and _flat_arguments(backend, cache.constants, args, variant)
    if flat:
        key, values = flat
        try:
            with cache.lock:
                compiled = _lru_get(cache.flat_launches, key)
        except TypeError:  # an unhashable argument property
            flat = None
        else:
            if compiled is not None:
                launch_flat(compiled.loaded, stream, grid, values)
                if native is not None:
                    native.insert(args, compiled.loaded, native_result)
                return
    arrays = _describe(cache.constants, args)
    compiled = _compile_for_launch(
        backend, kernel, cache, args, arrays, build_signature, (stream, grid), variant)
    backend.launch(compiled.loaded, stream, grid,
                   _runtime_arguments(args, cache.constants, arrays))
    if native is not None:
        native.insert(args, compiled.loaded, native_result)
    if flat:
        with cache.lock:
            _lru_put(cache.flat_launches, key, compiled)


def launch_compiled(stream, grid, compiled: CompiledKernel, kernel_args, /):
    """Launch ``compiled`` without dispatch lookups.

    ``kernel_args`` must match the arguments ``compiled`` was built for.
    """
    args = tuple(kernel_args)
    arrays = _describe(compiled.constants, args)
    compiled.backend.launch(compiled.loaded, stream, grid,
                            _runtime_arguments(args, compiled.constants, arrays))


def _synchronize(stream):
    if _backend is None:
        _synchronize_context()
    else:
        _backend.synchronize(stream)


def benchmark_callable(stream, fn, args=()) -> float:
    """Time one synchronous call of ``fn(*args)`` in microseconds."""
    _synchronize(stream)
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        start = time.perf_counter_ns()
        fn(*args)
        _synchronize(stream)
        elapsed_ns = time.perf_counter_ns() - start
    finally:
        if gc_was_enabled:
            gc.enable()
    return elapsed_ns / 1_000.0


def benchmark(stream, grid, kernel, args) -> float:
    """Time one launch on the active backend in microseconds."""
    args = tuple(args)
    compiled = compile_for_launch(kernel, args)
    return benchmark_callable(
        stream, launch_compiled, (stream, grid, compiled, args))
