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
from ._level_zero import synchronize as synchronize

name = "xpu"
bytecode_version = BYTECODE_VERSION

_DEFAULT_BLOCK = (512, 1, 1)
_OPTIONS = ("block_threads", "assume_in_bounds",
            "xegpu_op_level", "large_register_file")
_XEGPU_OP_LEVELS = ("workgroup", "subgroup", "lane")
_DEVICE_IDS = {
    "bmg": (0xE202, 0xE20B, 0xE20C, 0xE20D, 0xE212),
    "pvc": (0x0B69, 0x0B6E, *range(0x0BD4, 0x0BDC), 0x0BE0, 0x0BE1, 0x0BE5),
}


@functools.lru_cache(maxsize=1)
def _detected_chip() -> str:
    import torch

    if not torch.xpu.is_available():
        raise RuntimeError("XPU backend: set CUTILE_XPU_ARCH to compile without a GPU")
    device_id = torch.xpu.get_device_properties(0).device_id
    for chip, ids in _DEVICE_IDS.items():
        if device_id in ids:
            return chip
    raise RuntimeError(f"XPU backend: unknown PCI device ID {device_id:#06x}; "
                       "set CUTILE_XPU_ARCH to a compatible XeGPU target")


@dataclasses.dataclass(frozen=True)
class Options:
    """Validated compile options; ``block`` is baked into the binary."""

    block: tuple[int, int, int]
    assume_in_bounds: bool
    xegpu_op_level: str
    large_register_file: bool
    chip: str | None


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
    return Options(
        block=block,
        assume_in_bounds=bool_option("XPU", options, "assume_in_bounds", False),
        xegpu_op_level=xegpu_op_level,
        large_register_file=bool_option(
            "XPU", options, "large_register_file", True),
        chip=os.environ.get("CUTILE_XPU_ARCH") or None,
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
    ranks = tuple(parameter.ndim if isinstance(parameter, ArrayConstraint) else -1
                  for parameter in runtime_parameters("XPU", signature))
    return invoke(
        "xpu", "compile_xpu", bytecode, options.block, options.assume_in_bounds,
        options.xegpu_op_level, options.large_register_file, options.chip or _detected_chip(),
        os.environ.get("CUTILE_XPU_DUMP_MLIR", ""), ranks)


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
