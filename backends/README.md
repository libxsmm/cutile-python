<!--- SPDX-FileCopyrightText: Copyright (c) <2026> Intel Corporation. All rights reserved. -->
<!--- SPDX-License-Identifier: Apache-2.0 -->

# Non-CUDA backends

The built-in CPU backend runs cuTile kernels on Linux host arrays and CPU
PyTorch tensors. The Intel XPU backend runs kernels on Intel GPU tensors
through Level Zero. Both are experimental and support Linux; see the
[CPU guide](cpu/README.md) and [XPU guide](xpu/README.md) for requirements,
installation, and samples.

## Select a backend

```python
import cuda.tile as ct

ct.set_backend("cpu")
ct.launch(None, grid, kernel, args)
ct.set_backend(None)  # Restore the CUDA launch path.
```

Backend selection applies to the whole process and is not inferred from the
arguments. Coordinate changes between threads. CPU launches are synchronous;
pass CPU arrays and `None` for the stream. CUDA-only launch options are not
available on the CPU path.

Select `"xpu"` and pass XPU tensors and their stream for Intel GPU launches.
CPU and XPU launches are synchronous. Each environment supports one build
variant, which must be installed before selecting it.
Runtime selection does not change the installed compiler or build variant.

## Options and limits

Use `ct.backend_options({...})` to scope backend options to a block of code.
Options apply to the current thread, and unknown options are rejected. The CPU
backend supports `num_cpu_threads` and `assume_in_bounds`; see the
[CPU guide](cpu/README.md#use-in-a-program).

Compiled kernels are cached. Changing a code-generation option selects a
different compiled kernel; changing the CPU thread count does not recompile.
CUDA-specific hints such as `num_ctas` and `occupancy` do not apply.

## Tests

Run the backend tests from the repository root with `python -m pytest backends`.
The backend-specific guides explain test dependencies and running only CPU or
XPU tests. Shared tests live in `backends/test`.

## Implement a backend

Native sources are organized by backend: `cpu/` and `xpu/` each contain
`compiler_<backend>.cpp`, `launcher_<backend>.cpp`, and a `test/` directory.
Shared MLIR compiler sources live in `mlir/`, compiler build rules
(`compiler.cmake`) live directly in this directory, and shared tests live in
`test/`. The launchers share native argument extraction and cache handling in
`launch.h`; each supplies its own ABI packing and execution adapter.

Measure warmed CPU launch overhead with
`python backends/cpu/test/bench_launch.py --compare`. The benchmark alternates
Python and native dispatch in one process, includes real vector-add execution,
and reports medians after compilation and warmup.

Run all backend tests with `python -m pytest backends`, or select
`backends/cpu/test`, `backends/xpu/test`, or `backends/test` for a subset.

A custom backend is a module or object implementing the
[`Backend` protocol](../src/cuda/tile/_backends/_custom.py), selected with
`ct.set_backend(backend)`. Signature construction and binary caching are shared;
the backend supplies option validation, compilation, loading, launching, and
synchronization.

Implementation details are documented in the
[CPU entry module](../src/cuda/tile/_backends/cpu/__init__.py),
[XPU entry module](../src/cuda/tile/_backends/xpu/__init__.py), and
[shared native compiler module](../src/cuda/tile/_backends/_native.py).
