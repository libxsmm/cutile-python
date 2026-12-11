<!--- SPDX-FileCopyrightText: Copyright (c) <2026> Intel Corporation. All rights reserved. -->
<!--- SPDX-License-Identifier: Apache-2.0 -->

# Intel XPU backend

Use the XPU backend to run cuTile kernels on Intel GPUs through Level Zero.
This is experimental: operation coverage and performance are limited, and some
examples may fail to compile or produce incorrect results. Run correctness
checks for the kernels and shapes you intend to use.

The [backend overview](../README.md) explains selection, caching, and limitations
shared with CPU.

## Prerequisites

- Linux x86-64 and Python 3.12 for the XPU dependency group.
- Git and [uv](https://docs.astral.sh/uv/getting-started/installation/).
- Clang and LLD for LLVM/MLIR. The cuTile extensions can use Clang or GCC.
- Intel GPU software: Level Zero development headers and loader, the offline
  compiler libraries (`libocloc`) and `ocloc_api.h` development header.
- SYCL headers with the experimental BMG G21/G31 and PVC architecture enums,
  and a SYCL runtime compatible with the PyTorch XPU build.
- An Intel GPU and its driver to run kernels; a device is not required to build.

No NVIDIA GPU, CUDA driver, or system CUDA Toolkit is required. The build group
supplies CUDA headers for cuTile's `_cext` extension, CMake, Ninja, and Python
build packages.

## Build and install

From the repository root:

```bash
uv venv --python 3.12
source .venv/bin/activate
. <path-to>/intel/setvars.sh --force
. <path-to>/intel-gpu/latest/intel_gpu_vars.sh
CUTILE_BUILD_VARIANT=xpu uv sync --group xpu --no-build-isolation-package cuda-tile
```

Replace the Intel script paths with your installation paths. Initialize the
Intel environment once in each fresh shell. Without these scripts, set
`LEVEL_ZERO_DIR` and `CMPLR_ROOT` to the Level Zero and SYCL SDK roots. Put
`ocloc` on `PATH`, add the directory containing `ocloc_api.h` to `CPATH`,
and add the directory containing `libocloc.so` to `LIBRARY_PATH` or
`LD_LIBRARY_PATH`. The loader must be able to find the shared libraries at runtime.

Configuration fetches pinned, SHA-256-verified archives of TileIRToMLIR and its
CUDA Tile dependency. No submodule setup is needed.

The first build also builds LLVM/MLIR and TileIRToMLIR. Later runs reuse those
builds. Keep `--no-build-isolation-package cuda-tile`: the persistent build trees
refer to tools in this environment.

## Run a sample

On a node with an Intel GPU, activate the environment and initialize the Intel
software in a fresh shell:

```bash
source .venv/bin/activate
. <path-to>/intel/setvars.sh --force
. <path-to>/intel-gpu/latest/intel_gpu_vars.sh
python -u samples/xpu/MatMul-xpu.py --correctness-check
```

Run from the repository root. Intel's offline compiler libraries, Level Zero
loader, and GPU driver are external runtime dependencies. No MLIR `PYTHONPATH`
setup is needed. More examples are in [samples/xpu](../../samples/xpu).

## Use in a program

Select the backend and pass XPU tensors to your kernel:

```python
import cuda.tile as ct
import torch

ct.set_backend("xpu")
ct.launch(torch.xpu.current_stream(), grid, kernel, xpu_args)
```

Here, `kernel` is your decorated cuTile kernel, `grid` is its block grid, and
`xpu_args` contains its arguments.

When adapting a CUDA program:

1. Allocate tensors on `xpu:0` and replace `tensor.is_cuda` checks with
   `tensor.is_xpu`.
2. Replace CUDA streams with `torch.xpu.current_stream()`.
3. Validate tile-alignment requirements. Reshape or pad inputs when necessary.
4. Avoid CAS spin loops and lock-based atomic accumulation.

Launches use the PyTorch stream's Level Zero context. They wait for the stream
and complete before returning. Pass `None` or `0` to use the current `xpu:0`
stream. Only `xpu:0` is supported; select the visible device with
`ZE_AFFINITY_MASK` before starting Python.
`ct.set_backend(None)` explicitly restores the CUDA launch path.

### Configure the launch

Use `ct.backend_options({...})` around launches:

| Option | Default | Effect |
| --- | --- | --- |
| `block_threads` | `(512, 1, 1)` | Launch block dimensions. |
| `assume_in_bounds` | `False` | Skip tile load/store bounds checks; requires all accesses to be in bounds. |
| `xegpu_op_level` | `"workgroup"` | Initial XeGPU level: `"workgroup"`, `"subgroup"`, or `"lane"`. |
| `large_register_file` | `True` | Enable the large register file. |
| `prefetch` | `CUTILE_XPU_PREFETCH` or `"off"` | Cache prefetch of loop loads: `"off"`, `"auto"`, or a policy; see below. |
| `xegpu_layout` | `None` | Layout configuration with `subgroup_tile` and optional `load_tiles` and `prefetch_tiles`. Supports rank-2 BF16 DPAS loops on BMG with a 1D power-of-two launch. |

The compiler selects `bmg` or `pvc` from the architecture of `xpu:0`. For offline
compilation or to override detection, set `CUTILE_XPU_ARCH` to the XeGPU product
name before the first compile or launch.

### Tune cache prefetch

Prefetching the tiles of later loop iterations can hide memory latency, but
whether it helps, and for which loads, depends on the kernel and its tile
configuration. With `"auto"`, the first launch for each argument layout and
grid times several policies on scratch copies of the tensors. The real launch
uses the original arguments. If copies cannot preserve the layout or tuning
fails, the launch falls back to `"off"`. Measurements do not flush L2 and
may not reflect streaming workloads. The disk cache reuses the choice for
the same kernel, options, argument layout, grid, compiler and device.
`CUTILE_XPU_PREFETCH=auto` enables this for workgroup launches without an
explicit policy. `CUTILE_XPU_PREFETCH_REPORT=1` reports choices and fallbacks.
Compile-only calls and general kernel tuning benchmarks treat `"auto"` as `"off"`.

To inspect or tune prefetching explicitly:

```python
from cuda.tile._backends.xpu import prefetch

print(prefetch.groups(kernel, args))  # loads that can be prefetched
result = prefetch.tune(stream, grid, kernel, args)
with ct.backend_options({**options, "prefetch": result.best.config}):
    ct.launch(stream, grid, kernel, args)
```

A prefetch group is the set of loads in one loop that read tiles of one shape
from one array, such as the A or B operand of a GEMM, including all copies in
an unrolled loop. The `prefetch` option maps group numbers to a distance in loop
iterations. By default in-loop prefetches are inserted immediately before
their loads. To issue group 1 before group 0 at the start of the loop, use
`prefetch={0: {"distance": 1, "placement": "loop_start", "issue_order": 1},
1: {"distance": 1, "placement": "loop_start", "issue_order": 0}}`.
`xegpu_layout` only controls layouts. The workgroup and K tiles come from the
kernel. The K tile must be a multiple of 16. The subgroup tile must divide
the workgroup tile in both dimensions, and the 1D launch must supply one
16-lane subgroup per subgroup tile. The layout supports
row-major operands or a single physical transpose (K-by-M A or N-by-K B),
loaded and transposed in registers. Subgroup grids are derived from the
workgroup, subgroup, and prefetch tiles in their respective axes. For example,
`xegpu_layout={"subgroup_tile": (32, 64), "load_tiles": {0: (32, 32)}}`
overrides the block-load instruction tile for runtime argument 0. Instruction
tiles use physical operand axes; a transposed load currently requires
`(16, 16)`. Constants are not counted in the runtime argument indices.
`prefetch_tiles` uses the same indices and physical axes, and selects the
data tile per participating subgroup, not the instruction tile or lookahead.
Explicit prefetch tiles must divide the physical operand tile and fit the
launch subgroup count. For operands without an override, XeGPU infers the
prefetch layout independently of the load tile override.
An empty `prefetch` policy prepares the loops but inserts no prefetch;
it is the baseline that tuning compares against.
With up to two eligible groups, tuning tries every valid combination of off,
one iteration ahead, and two iterations ahead. With more groups, it first
tries the largest groups individually and all groups together at distance one,
then tests longer distances for the winning policy.
Explicit policies require the `"workgroup"` level; other levels treat `"auto"`
as `"off"`.
In-loop prefetches can go past the loop's end. The hardware drops block
prefetches outside the tensor descriptor's shape.

### Diagnose a problem

If a kernel fails, first check its input alignment and tile sizes against the
corresponding sample. Set `CUTILE_XPU_DUMP_MLIR` to a file path to save the MLIR
before XeVM lowering on a compiler cache miss.
Driver and launch errors raise `RuntimeError`, with module build logs when
available. A successful launch is not a substitute for checking the output.

## Run tests

From the repository root, install the test runner and plugins, then run the
backend tests:

```bash
uv pip install pytest pytest-benchmark pytest-env
python -m pytest backends/xpu backends/test/test_native_compiler.py
```

These tests require no GPU and skip cases for other build variants.
