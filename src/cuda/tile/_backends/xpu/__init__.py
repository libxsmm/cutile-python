# SPDX-FileCopyrightText: Copyright (c) <2026> Intel Corporation. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
"""Compile Intel GPU kernels with XeVM and launch in PyTorch's Level Zero context."""
import dataclasses
import functools
import operator
import os
import struct
from typing import Any, Mapping, NamedTuple

from cuda.tile.compilation import ArrayConstraint

from .._native import BYTECODE_VERSION
from .._native import compiler as native_compiler
from .._native import file_fingerprint, identity_digest, invoke
from .._signature import (
    DEFAULT_BASE_ADDRESS_ALIGNMENT, ArrayArgument, argument_packer, check_argument,
    runtime_parameters, scalar_format,
)
from .._util import bool_option, check_options, normalize_dims
from ._level_zero import Kernel as _LevelZeroKernel
from ._level_zero import chip_for_architecture as _chip_for_architecture
from ._level_zero import synchronize as synchronize

name = "xpu"
bytecode_version = BYTECODE_VERSION

_DEFAULT_BLOCK = (512, 1, 1)
_OPTIONS = ("block_threads", "assume_in_bounds",
            "xegpu_op_level", "large_register_file", "prefetch", "xegpu_layout")
_XEGPU_OP_LEVELS = ("workgroup", "subgroup", "lane")


@functools.lru_cache(maxsize=1)
def _detected_chip() -> str:
    import torch

    if not torch.xpu.is_available():
        raise RuntimeError("XPU backend: set CUTILE_XPU_ARCH to compile without a GPU")
    architecture = torch.xpu.get_device_properties(0).architecture
    chip = _chip_for_architecture(architecture)
    if chip:
        return chip
    raise RuntimeError(f"XPU backend: unknown device architecture {architecture:#x}; "
                       "set CUTILE_XPU_ARCH to a compatible XeGPU target")


class _LayoutConfig(NamedTuple):
    subgroup_tile: tuple[int, int]
    load_tiles: tuple[tuple[int, int, int], ...]
    prefetch_tiles: tuple[tuple[int, int, int], ...]


class _PrefetchSetting(NamedTuple):
    group: int
    distance: int
    loop_start: bool
    issue_order: int


@dataclasses.dataclass(frozen=True)
class Options:
    """Validated compile options; ``block`` is baked into the binary."""

    block: tuple[int, int, int]
    assume_in_bounds: bool
    xegpu_op_level: str
    large_register_file: bool
    chip: str | None
    prefetch: tuple[_PrefetchSetting, ...] | str | None = None
    xegpu_layout: _LayoutConfig | None = None


def _integer_option(value, name, lower, upper) -> int:
    if isinstance(value, bool):
        raise TypeError(f"XPU backend: {name} must be an integer, not bool")
    value = operator.index(value)
    if not lower <= value < upper:
        raise ValueError(f"XPU backend: {name} must be in [{lower}, {upper})")
    return value


def _prefetch_settings(value) -> tuple[_PrefetchSetting, ...] | str | None:
    """Normalize ``"off"``, ``"auto"``, or a per-group prefetch policy."""
    if value is None:
        value = os.environ.get("CUTILE_XPU_PREFETCH") or "off"
        if value not in ("off", "auto"):
            raise ValueError("XPU backend: CUTILE_XPU_PREFETCH must be 'off' or 'auto'")
    if isinstance(value, str):
        if value == "off":
            return None
        if value == "auto":
            return value
        raise ValueError("XPU backend: prefetch must be 'off', 'auto', or a mapping")
    if not isinstance(value, Mapping):
        raise TypeError("XPU backend: prefetch must be 'off', 'auto', or a mapping")
    settings = []
    for group, policy in value.items():
        group = _integer_option(group, "prefetch group", 0, 1 << 63)
        placement, order = "near_load", 0
        distance = policy
        if isinstance(policy, Mapping):
            check_options("XPU prefetch", policy, ("distance", "placement", "issue_order"))
            if "distance" not in policy:
                raise ValueError("XPU backend: prefetch policy requires distance")
            distance = policy["distance"]
            placement = policy.get("placement", "near_load")
            if placement not in ("loop_start", "near_load"):
                raise ValueError("XPU backend: invalid prefetch placement")
            if "issue_order" in policy:
                if placement != "loop_start":
                    raise ValueError("XPU backend: issue_order requires loop_start placement")
                order = _integer_option(policy["issue_order"], "issue_order", -(1 << 63), 1 << 63)
        distance = _integer_option(distance, "prefetch distance", 0, 1 << 63)
        if distance:
            settings.append(_PrefetchSetting(group, distance, placement == "loop_start", order))
    return tuple(sorted(settings))


def _layout_config(value) -> _LayoutConfig | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("XPU backend: xegpu_layout must be a mapping")
    check_options("XPU layout", value, ("subgroup_tile", "load_tiles", "prefetch_tiles"))
    if "subgroup_tile" not in value:
        raise ValueError("XPU backend: xegpu_layout requires subgroup_tile")

    def tile(shape):
        dims = tuple(shape)
        if len(dims) != 2:
            raise ValueError("XPU backend: layout tiles must have two positive int32 dimensions")
        return tuple(_integer_option(dim, "layout tile dimension", 1, 1 << 31) for dim in dims)

    def tiles_by_argument(option):
        tiles = value.get(option, {})
        if not isinstance(tiles, Mapping):
            raise TypeError(f"XPU backend: {option} must map runtime argument indices to tiles")
        overrides = []
        for argument, shape in tiles.items():
            index = _integer_option(argument, f"{option} argument index", 0, 1 << 31)
            overrides.append((index, *tile(shape)))
        return tuple(sorted(overrides))

    return _LayoutConfig(tile(value["subgroup_tile"]), tiles_by_argument("load_tiles"),
                         tiles_by_argument("prefetch_tiles"))


def normalize_options(options: Mapping[str, Any]) -> Options:
    """Validate compiler options and the baked-in launch block."""
    check_options("XPU", options, _OPTIONS)
    block = tuple(operator.index(dim) for dim in
                  normalize_dims(options.get("block_threads", _DEFAULT_BLOCK)))
    if any(not 0 < dim < 1 << 31 for dim in block):
        raise ValueError("XPU backend: block dimensions must be positive int32 values")
    xegpu_op_level = options.get("xegpu_op_level", "workgroup")
    if xegpu_op_level not in _XEGPU_OP_LEVELS:
        raise ValueError(
            f"XPU backend: xegpu_op_level must be one of "
            f"{', '.join(_XEGPU_OP_LEVELS)}, got {xegpu_op_level!r}")
    prefetch = _prefetch_settings(options.get("prefetch"))
    if prefetch == "auto" and xegpu_op_level != "workgroup":
        prefetch = None
    if prefetch is not None and xegpu_op_level != "workgroup":
        raise ValueError("XPU backend: prefetch requires xegpu_op_level 'workgroup'")
    return Options(
        block=block,
        assume_in_bounds=bool_option("XPU", options, "assume_in_bounds", False),
        xegpu_op_level=xegpu_op_level,
        large_register_file=bool_option(
            "XPU", options, "large_register_file", True),
        chip=os.environ.get("CUTILE_XPU_ARCH") or None,
        prefetch=prefetch,
        xegpu_layout=_layout_config(options.get("xegpu_layout")),
    )


@functools.lru_cache(maxsize=1)
def _ocloc_identity(_compiler_fingerprint: str) -> str:
    """Cache successful version queries until the compiler file changes."""
    return native_compiler("xpu").xpu_identity()


def compiler_identity(options: Options):
    """Build the XPU compiler identity for normalized effective options."""

    try:
        compiler = native_compiler("xpu")
        fingerprint = file_fingerprint(compiler.__file__)
        identity = {
            "schema": 5,
            "options": {**dataclasses.asdict(options), "chip": options.chip or _detected_chip()},
            "compiler": fingerprint,
            "ocloc": _ocloc_identity(fingerprint),
            "cutile_xpu_backend": file_fingerprint(__file__),
        }
    except OSError:
        return None
    return identity_digest(identity)


def compile(bytecode: bytes, signature, options: Options) -> bytes:
    """Compile TileIR bytecode into an Xe binary without command-line tools."""
    if options.prefetch == "auto":
        raise ValueError("XPU backend: prefetch 'auto' is resolved when launching")
    return invoke(
        "xpu", "compile_xpu", bytecode, options.block, options.assume_in_bounds,
        options.xegpu_op_level, options.large_register_file, options.chip or _detected_chip(),
        os.environ.get("CUTILE_XPU_DUMP_MLIR", ""), _parameter_ranks(signature), options.prefetch,
        options.xegpu_layout)


def prefetch_groups(bytecode: bytes, signature, options: Options) -> list[dict]:
    """Describe the groups of loop loads that the ``prefetch`` option can select.

    Each group's index in the list is its key in the ``prefetch`` option. A
    group lists its ``loop`` (pre-order index among the kernel's loops), the
    runtime ``argument`` index it reads from (or -1), the tile ``shape`` and
    ``element_bits``, its number of ``loads``, and the loop's static
    ``trip_count`` (or -1).
    """
    groups = invoke(
        "xpu", "xpu_prefetch_groups", bytecode, options.block, options.assume_in_bounds,
        options.xegpu_op_level, options.chip or _detected_chip(), _parameter_ranks(signature),
        options.xegpu_layout, json_result=True)
    fields = ("loop", "argument", "shape", "element_bits", "loads", "trip_count")
    return [dict(zip(fields, group, strict=True)) for group in groups]


def _parameter_ranks(signature) -> tuple[int, ...]:
    return tuple(parameter.ndim if isinstance(parameter, ArrayConstraint) else -1
                 for parameter in runtime_parameters("XPU", signature))


def launch_cache_key(options: Options, grid):
    if options.prefetch == "auto":
        return tuple(map(operator.index, normalize_dims(grid)))


def resolve_options(options: Options, kernel, args, launch) -> Options:
    """Replace prefetch "auto" by the policy tuned for this launch, or off."""
    if options.prefetch != "auto":
        return options
    policy = None
    if launch is not None:
        from . import prefetch

        policy = prefetch.select(*launch, kernel, args)
    return dataclasses.replace(options, prefetch=_prefetch_settings(
        "off" if policy is None else policy))


def _flatten_arguments(parameters, args) -> list:
    values = []
    for parameter, argument in zip(parameters, args, strict=True):
        check_argument("XPU", "xpu", parameter, argument)
        if isinstance(argument, ArrayArgument):
            if argument.device_index != 0:
                raise ValueError(
                    f"XPU backend: array is on xpu:{argument.device_index}, but kernels "
                    f"run on xpu:0; select the device with ZE_AFFINITY_MASK")
            if len(argument.strides) != len(argument.shape) or any(
                    value < 0 for value in (*argument.shape, *argument.strides)):
                raise ValueError("XPU backend: invalid memref shape or strides")
            values.extend((argument.pointer, argument.pointer, 0,
                           *argument.shape, *argument.strides))
        else:
            values.append(argument)
    return values


class _Loaded(NamedTuple):
    kernel: _LevelZeroKernel
    parameters: tuple
    packer: struct.Struct
    native_plan: tuple


def make_launch_cache(constants, limit):
    from ._level_zero import LaunchCache

    return LaunchCache(constants, limit, DEFAULT_BASE_ADDRESS_ALIGNMENT)


def load(binary: bytes, signature, options: Options) -> _Loaded:
    """Wrap a binary for Level Zero, bound to the block it was compiled for."""
    parameters = runtime_parameters("XPU", signature)
    native_plan = tuple(
        (parameter.ndim, "q")
        if isinstance(parameter, ArrayConstraint)
        else scalar_format("XPU", parameter.dtype)
        for parameter in parameters)
    formats = []
    for entry in native_plan:
        if isinstance(entry, tuple):
            formats.extend(("Q", "Q", "q"))
            formats.extend(("q",) * (2 * entry[0]))
        else:
            formats.append(entry)
    sizes = tuple(struct.calcsize(fmt) for fmt in formats)
    kernel = _LevelZeroKernel(binary, signature.symbol, options.block, sizes)
    return _Loaded(kernel, parameters, argument_packer(formats), native_plan)


def launch(loaded: _Loaded, stream, grid, args):
    """Run a loaded kernel synchronously through checked Level Zero calls."""
    values = _flatten_arguments(loaded.parameters, args)
    loaded.kernel.launch(loaded.packer.pack(*values), normalize_dims(grid), stream)
