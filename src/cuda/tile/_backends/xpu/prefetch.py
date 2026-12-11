# SPDX-FileCopyrightText: Copyright (c) <2026> Intel Corporation. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
"""Find and tune cache prefetches of the loads in XPU kernel loops.

The ``prefetch`` backend option maps prefetch groups, numbered as
:func:`groups` lists them, to a distance in loop iterations. In-loop
prefetches go immediately before their loads. An empty mapping prepares
the loops like any policy but inserts no prefetch, so it is the baseline
to tune against.

``prefetch="auto"``, or ``CUTILE_XPU_PREFETCH=auto`` when the option is not
set, tunes each kernel specialization at its first launch with :func:`select`.
With the disk cache enabled, later processes reuse that choice without tuning.
Set ``CUTILE_XPU_PREFETCH_REPORT=1`` to print each choice to stderr.
"""
import dataclasses
import inspect
import json
import math
import operator
import os
import sys
import warnings
from itertools import product
from typing import Any, Callable, Sequence

from cuda.tile.compilation import ConstantConstraint
from cuda.tile.tune import TuningResult, exhaustive_search
from cuda.tile.tune._tune import _benchmark_launch
from cutile_cache._cache import cache_key, cache_lookup, cache_store, evict_lru

from .. import _custom
from .._native import file_fingerprint
from .._signature import DEFAULT_BASE_ADDRESS_ALIGNMENT, _elements_disjoint, build_signature
from .._util import normalize_dims


@dataclasses.dataclass(frozen=True)
class PrefetchGroup:
    """Loads in one kernel loop that read tiles of one shape from one array."""

    id: int
    """Key of the group in the ``prefetch`` option."""
    loop: int
    """Pre-order index of the loop among the kernel's loops."""
    parameter: str | None
    """Kernel parameter the tiles are read from, if known."""
    shape: tuple[int, ...]
    element_bits: int
    loads: int
    """Loads per iteration; more than one in an unrolled loop."""
    trip_count: int | None
    """Static trip count of the loop, if known."""


def groups(kernel, args: Sequence[Any]) -> tuple[PrefetchGroup, ...]:
    """The prefetch groups of ``kernel`` compiled for ``args``.

    The active backend options apply as for a launch; ``prefetch`` is ignored.
    """
    _, prepared = _bytecode(kernel, tuple(args))
    return _groups(kernel, *prepared)


def _bytecode(kernel, args):
    backend = _custom._active_backend()
    if backend.name != "xpu":
        raise RuntimeError("prefetch groups require the XPU backend")
    signature = build_signature(kernel, args)
    return signature, _custom.compile_bytecode(kernel, backend, signature)


def _groups(kernel, bytecode, signature) -> tuple[PrefetchGroup, ...]:
    backend = _custom._active_backend()
    names = [name for name, parameter in zip(
        inspect.signature(kernel._pyfunc).parameters, signature.parameters)
        if not isinstance(parameter, ConstantConstraint)]
    found = backend.prefetch_groups(bytecode, signature, _custom._normalized_options(backend))
    return tuple(PrefetchGroup(
        id=index,
        loop=group["loop"],
        parameter=names[group["argument"]] if 0 <= group["argument"] < len(names) else None,
        shape=tuple(group["shape"]),
        element_bits=group["element_bits"],
        loads=group["loads"],
        trip_count=None if group["trip_count"] < 0 else group["trip_count"],
    ) for index, group in enumerate(found))


def _fits(group: PrefetchGroup, distance: int) -> bool:
    return group.trip_count is None or distance < group.trip_count


def search_space(groups: Sequence[PrefetchGroup], *, max_groups: int = 4) -> list[dict]:
    """Initial policies, including the no-prefetch baseline.

    For up to two eligible groups within ``max_groups``, try every valid
    combination of off, one ahead, and two ahead. Otherwise, try the
    ``max_groups`` largest groups alone and all eligible groups together,
    one iteration ahead.
    """
    return _search_space(groups, max_groups)[0]


def _search_space(groups: Sequence[PrefetchGroup], max_groups: int) -> tuple[list[dict], bool]:
    eligible = [group for group in groups if _fits(group, 1)]
    if len(eligible) <= min(2, max_groups):
        distances = [(0, 1, 2) if _fits(group, 2) else (0, 1) for group in eligible]
        return [
            {group.id: distance for group, distance in zip(eligible, policy) if distance}
            for policy in product(*distances)
        ], False

    largest = sorted(eligible, reverse=True, key=lambda group: (
        math.prod(group.shape) * group.element_bits * group.loads))[:max_groups]
    space = [{}] + [{group.id: 1} for group in largest]
    if len(eligible) > 1:
        space.append({group.id: 1 for group in eligible})
    return space, True


def refinements(
    groups: Sequence[PrefetchGroup], policy: dict[int, int]
) -> list[dict]:
    """Try each group and all groups in ``policy`` one iteration further ahead."""
    if not policy:
        return []
    by_id = {group.id: group for group in groups}
    space = [{**policy, group: distance + 1} for group, distance in policy.items()
             if _fits(by_id[group], distance + 1)]
    if len(policy) > 1 and all(_fits(by_id[group], distance + 1)
                               for group, distance in policy.items()):
        space.append({group: distance + 1 for group, distance in policy.items()})
    return space


def tune(stream, grid, kernel, args: Sequence[Any], *,
         args_fn: Callable[[dict], tuple] | None = None, max_groups: int = 4,
         quiet: bool = True) -> TuningResult[dict]:
    """Benchmark prefetch policies for launching ``kernel`` on ``args``.

    Measures :func:`search_space`. If there are too many groups for the direct
    search, also measures :func:`refinements` of the fastest policy against it
    and no prefetch. ``result.best.config`` is the
    ``prefetch`` option to launch with; the other active backend options apply
    to every candidate. By default, candidates run on scratch copies of the arrays.
    ``args_fn(policy)`` may instead supply fresh arguments per run.
    """
    args = tuple(args)
    signature, prepared = _bytecode(kernel, args)
    found = _groups(kernel, *prepared)
    if args_fn is None:
        args = _scratch_arguments(stream, args, _argument_arrays(kernel, args))
    return _tune(stream, grid, kernel, args, found, args_fn=args_fn,
                 max_groups=max_groups, quiet=quiet,
                 prepared=(signature, prepared) if args_fn is None else None)


def _tune(stream, grid, kernel, args, found, *, args_fn=None, max_groups=4, quiet=True,
          prepared=None):
    options = dict(_custom.current_options())
    warnings.warn("XPU prefetch tuning does not flush L2 between measurements; "
                  "warm-cache timings may not reflect streaming workloads.", stacklevel=2)

    def benchmark(stream, grid, _, launch_args, flush_l2):
        if prepared is None:
            return _benchmark_launch(stream, grid, kernel, launch_args, flush_l2)
        backend = _custom._active_backend()
        compiled = _custom._compile_prepared(
            kernel, backend, prepared[0], _custom._normalized_options(backend), prepared[1])
        return _custom.benchmark_callable(
            stream, _custom.launch_compiled, (stream, grid, compiled, launch_args))

    def search(policies):
        return exhaustive_search(
            policies, stream, lambda _: grid, None, args_fn or (lambda _: args),
            quiet=quiet, benchmark_fn=benchmark,
            context_fn=lambda policy: _custom.backend_options({**options, "prefetch": policy}))

    policies, refine = _search_space(found, max_groups)
    result = search(policies)
    if not refine:
        return result
    refined = refinements(found, result.best.config)
    if not refined:
        return result
    return search([{}, result.best.config, *refined])


def _argument_arrays(kernel, args):
    return _custom._describe(_custom._kernel_cache(kernel).constants, args)


def _scratch_arguments(stream, args, arrays):
    import torch

    allocations = {}
    aliases = {}
    for index, (value, array) in enumerate(zip(args, arrays)):
        if array is None:
            continue
        if (not isinstance(value, torch.Tensor) or array.device != "xpu"
                or array.device_index != 0 or not _elements_disjoint(array.shape, array.strides)):
            raise ValueError("tuning requires non-overlapping PyTorch tensors on xpu:0")
        storage = value.untyped_storage().data_ptr()
        previous = allocations.get(storage) if storage else None
        if previous is not None:
            if array != arrays[previous]:
                raise ValueError("tuning does not support distinct views that share storage")
            aliases[index] = previous
        else:
            allocations[storage] = index

    if not allocations:
        return args
    alignment = DEFAULT_BASE_ADDRESS_ALIGNMENT
    if stream is None or (isinstance(stream, int) and stream == 0):
        stream = torch.xpu.current_stream(0)
    scratch = list(args)
    with torch.xpu.stream(stream), torch.no_grad():
        for index, (value, array) in enumerate(zip(args, arrays)):
            if array is None:
                continue
            if index in aliases:
                scratch[index] = scratch[aliases[index]]
                continue
            copied = torch.empty_strided(array.shape, array.strides, dtype=value.dtype,
                                         device=value.device)
            if (copied.data_ptr() % alignment == 0) != (array.pointer % alignment == 0):
                raise ValueError("tuning could not preserve the tensor's address alignment")
            scratch[index] = copied.copy_(value)
    return tuple(scratch)


def select(stream, grid, kernel, args: Sequence[Any]) -> dict | None:
    """Return the fastest measured policy, or None when there is nothing to tune.

    A cached choice also depends on the argument layouts and the launch grid.
    When tuning is necessary, only scratch arrays are passed to candidates.
    """
    args = tuple(args)
    signature, prepared = _bytecode(kernel, args)
    arrays = _argument_arrays(kernel, args)
    key = _record_key(prepared[0], arrays, grid)
    record = _load_record(key)
    cached = record is not None
    if not cached:
        try:
            found = _groups(kernel, *prepared)
            result = None
            if any(_fits(group, 1) for group in found):
                scratch = _scratch_arguments(stream, args, arrays)
                result = _tune(stream, grid, kernel, scratch, found,
                               prepared=(signature, prepared))
        except (RuntimeError, TypeError, ValueError) as error:
            _report(kernel, args, f"tuning failed; using prefetch off: {error}")
            return None
        policy = None if result is None else result.best.config
        record = {
            "policy": None if policy is None else sorted(policy.items()),
            "summary": _summary(found, policy, result),
        }
        _store_record(key, record)
    _report(kernel, args, record["summary"], cached=cached)
    policy = record["policy"]
    return None if policy is None else dict(policy)


def _report(kernel, args, summary, *, cached=False) -> None:
    if os.environ.get("CUTILE_XPU_PREFETCH_REPORT", "0") not in ("", "0"):
        print(f"{_head(kernel, args)}{' (cached)' if cached else ''}: {summary}",
              file=sys.stderr, flush=True)


def _record_key(bytecode, arrays, grid) -> str | None:
    """Disk cache key of an auto choice, or None without a disk cache."""
    import torch

    backend = _custom._active_backend()
    if _custom.default_tile_context.config.cache_dir is None:
        return None
    identity = backend.compiler_identity(_custom._normalized_options(backend))
    if identity is None:
        return None
    layouts = tuple(None if array is None else (
        str(array.dtype), array.shape, array.strides, array.device, array.device_index,
        array.pointer % DEFAULT_BASE_ADDRESS_ALIGNMENT == 0) for array in arrays)
    grid = tuple(map(operator.index, normalize_dims(grid)))
    return cache_key(
        f"cutile-xpu-prefetch-v3:{identity}:{torch.xpu.get_device_name(0)}:"
        f"{file_fingerprint(__file__)}:{json.dumps((layouts, grid))}",
        backend.name, 0, bytecode)


def _load_record(key) -> dict | None:
    if key is None:
        return None
    data = cache_lookup(_custom.default_tile_context.config.cache_dir, key)
    try:
        record = json.loads(data) if data is not None else None
    except ValueError:
        return None
    if not isinstance(record, dict) or record.keys() != {"policy", "summary"}:
        return None
    policy = record["policy"]
    if not isinstance(record["summary"], str) or (policy is not None and (
        not isinstance(policy, list) or not all(
            isinstance(entry, list) and len(entry) == 2
            and all(type(value) is int and 0 <= value < 1 << 63 for value in entry)
            for entry in policy
        )
    )):
        return None
    return record


def _store_record(key, record) -> None:
    if key is None:
        return
    config = _custom.default_tile_context.config
    cache_store(config.cache_dir, key, json.dumps(record).encode())
    evict_lru(config.cache_dir, config.cache_size_limit)


def _head(kernel, args) -> str:
    constants = _custom._kernel_cache(kernel).constants
    values = ", ".join(
        f"{name}={value}" if constant else
        f"{name}={tuple(value.shape)}" if hasattr(value, "shape") else name
        for name, value, constant in zip(
            inspect.signature(kernel._pyfunc).parameters, args, constants))
    return f"cuTile XPU prefetch: {kernel._pyfunc.__name__}({values})"


def _summary(found, policy, result) -> str:
    if result is None:
        return "no prefetchable loads"
    by_id = {group.id: group for group in found}
    settings = []
    for group, distance in sorted(policy.items()):
        name = by_id[group].parameter or f"group {group}"
        settings.append(f"{name} {distance} ahead")

    baseline = next((m.mean_us for m in result.successes if m.config == {}), None)
    baseline_time = "unavailable" if baseline is None else f"{baseline:.1f} us"
    chosen = ", ".join(settings) or "no prefetch"
    return (f"{chosen} {policy}; {result.best.mean_us:.1f} us, "
            f"no prefetch {baseline_time}")
