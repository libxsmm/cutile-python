# SPDX-FileCopyrightText: Copyright (c) <2026> Intel Corporation. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from typing import Annotated

import numpy as np
import pytest
import torch

import cuda.tile as ct
from cuda.tile._backends import _custom

TM, TN, TK = 256, 256, 32
M, N, K = 512, 512, 1024
StaticArray = Annotated[ct.Array, ct.ArrayAnnotation(static_shape_dims=(0, 1))]
SMALL_LAYOUT_CASES = [(16, False), (16, True), (32, False), (64, False)]


@pytest.fixture(autouse=True)
def _xpu_compiler(native, monkeypatch):
    if native.backend != "xpu":
        pytest.skip("requires the XPU compiler")
    monkeypatch.setenv("CUTILE_XPU_ARCH", "bmg")


@pytest.fixture
def xpu_backend():
    previous = _custom.get_backend()
    ct.set_backend("xpu")
    try:
        yield
    finally:
        ct.set_backend(previous)


@pytest.fixture
def xpu_device(monkeypatch, xpu_backend):
    if not torch.xpu.is_available():
        pytest.skip("requires an XPU device")
    monkeypatch.delenv("CUTILE_XPU_ARCH")


@ct.kernel
def _matmul(A, B, C, TM: ct.Constant[int], TN: ct.Constant[int], TK: ct.Constant[int]):
    tiles_n = ct.num_tiles(C, axis=1, shape=(TM, TN))
    bm, bn = ct.bid(0) // tiles_n, ct.bid(0) % tiles_n
    acc = ct.full((TM, TN), 0, dtype=ct.float32)
    for k in range(ct.num_tiles(A, axis=1, shape=(TM, TK))):
        a = ct.load(A, (bm, k), (TM, TK), padding_mode=ct.PaddingMode.ZERO)
        b = ct.load(B, (k, bn), (TK, TN), padding_mode=ct.PaddingMode.ZERO)
        acc = ct.mma(a, b, acc)
    ct.store(C, (bm, bn), acc)


def _host_arguments():
    return (np.zeros((M, K), np.float16), np.zeros((K, N), np.float16),
            np.zeros((M, N), np.float32), TM, TN, TK)


def test_xpu_prefetch_option_is_normalized(monkeypatch):
    from cuda.tile._backends import xpu

    monkeypatch.delenv("CUTILE_XPU_PREFETCH", raising=False)
    options = xpu.normalize_options({"prefetch": {1: 2, 0: 1, 3: 0}})
    assert options.prefetch == ((0, 1, False, 0), (1, 2, False, 0))
    assert xpu.normalize_options({}).prefetch is None
    assert xpu.normalize_options({"prefetch": {}}).prefetch == ()
    assert xpu.normalize_options({"prefetch": "auto"}).prefetch == "auto"
    for value, error in (([(0, 1)], TypeError), ("sometimes", ValueError),
                         ({0: -1}, ValueError), ({-1: 1}, ValueError),
                         ({True: 1}, TypeError), ({0: False}, TypeError),
                         ({0: 1 << 63}, ValueError), ({0: (1, "loop_top")}, TypeError),
                         ({0: {"distance": 1, "issue_order": 0}}, ValueError)):
        with pytest.raises(error):
            xpu.normalize_options({"prefetch": value})
    with pytest.raises(ValueError, match="workgroup"):
        xpu.normalize_options({"prefetch": {}, "xegpu_op_level": "subgroup"})
    assert xpu.normalize_options(
        {"prefetch": "auto", "xegpu_op_level": "subgroup"}).prefetch is None

    monkeypatch.setenv("CUTILE_XPU_PREFETCH", "auto")
    assert xpu.normalize_options({}).prefetch == "auto"
    assert xpu.normalize_options({"prefetch": "off"}).prefetch is None
    monkeypatch.setenv("CUTILE_XPU_PREFETCH", "on")
    with pytest.raises(ValueError, match="CUTILE_XPU_PREFETCH"):
        xpu.normalize_options({})


def _inserted_prefetch_ir(ir_dump):
    return next((dump for dump in ir_dump.split("// -----// IR Dump ")
                 if "xegpu.prefetch_nd" in dump), "")


@pytest.mark.parametrize("timeout", [None, 30])
def test_xpu_prefetch_groups_of_a_gemm(xpu_backend, monkeypatch, timeout):
    from cuda.tile._backends.xpu import prefetch

    monkeypatch.setattr(_custom.default_tile_context.config, "compiler_timeout_sec", timeout)
    found = prefetch.groups(_matmul, _host_arguments())
    assert [(group.id, group.loop, group.parameter, group.shape, group.element_bits,
             group.loads) for group in found] == [
        (0, 0, "A", (TM, TK), 16, 1), (1, 0, "B", (TK, TN), 16, 1)]
    assert {group.trip_count for group in found} <= {None, K // TK}
    space = prefetch.search_space(found)
    assert space == [{}, {1: 1}, {1: 2}, {0: 1}, {0: 1, 1: 1}, {0: 1, 1: 2},
                     {0: 2}, {0: 2, 1: 1}, {0: 2, 1: 2}]
    assert prefetch.refinements(found, {}) == []
    assert prefetch.refinements(found, {1: 1}) == [{1: 2}]
    assert prefetch.refinements(found, {0: 1, 1: 1}) == [
        {0: 2, 1: 1}, {0: 1, 1: 2}, {0: 2, 1: 2}]


@ct.kernel
def _layout_gemm(
    lhs: StaticArray, rhs: StaticArray, out: StaticArray,
    transpose_a: ct.Constant[bool], transpose_b: ct.Constant[bool],
    store_accumulator: ct.Constant[bool],
    tile_m: ct.Constant[int], tile_n: ct.Constant[int], tile_k: ct.Constant[int],
    trip_count,
):
    row, col = ct.bid(0), ct.bid(1)
    acc = ct.full((tile_m, tile_n), 0, dtype=ct.float32)
    for depth in range(trip_count):
        if transpose_a:
            lhs_tile = ct.load(lhs, (depth, row), (tile_k, tile_m),
                               padding_mode=ct.PaddingMode.ZERO)
            lhs_tile = ct.transpose(lhs_tile, 0, 1)
        else:
            lhs_tile = ct.load(lhs, (row, depth), (tile_m, tile_k),
                               padding_mode=ct.PaddingMode.ZERO)
        if transpose_b:
            rhs_tile = ct.load(rhs, (col, depth), (tile_n, tile_k),
                               padding_mode=ct.PaddingMode.ZERO)
            rhs_tile = ct.transpose(rhs_tile, 0, 1)
        else:
            rhs_tile = ct.load(rhs, (depth, col), (tile_k, tile_n),
                               padding_mode=ct.PaddingMode.ZERO)
        acc = ct.mma(lhs_tile, rhs_tile, acc)
    if store_accumulator:
        value = ct.astype(acc + 1.0, out.dtype)
    else:
        row += ct.astype(ct.extract(acc, (0, 0), ()), ct.int32).item()
        value = ct.full((tile_m, tile_n), 1, dtype=out.dtype)
    ct.store(out, (row, col), value)


def test_xpu_layout_config(bytecode, monkeypatch, capfd):
    from cuda.tile._backends import xpu

    assert xpu.normalize_options({}).xegpu_layout is None
    with pytest.raises(ValueError, match="requires subgroup_tile"):
        xpu.normalize_options({"xegpu_layout": {"load_tiles": {0: (32, 32)}}})
    with pytest.raises(ValueError, match="layout tile dimension"):
        xpu.normalize_options({"xegpu_layout": {"subgroup_tile": (32, 0)}})

    def compile(
        load_tiles, *, transpose_a=False, transpose_b=False,
        subgroup_tile=(32, 64), prefetch_tiles=None, prefetch=None,
        store_accumulator=True, tile_shape=(TM, TN, TK), block_threads=512,
    ):
        args = (
            torch.empty((K, M) if transpose_a else (M, K), dtype=torch.bfloat16),
            torch.empty((N, K) if transpose_b else (K, N), dtype=torch.bfloat16),
            torch.empty((M, N), dtype=torch.bfloat16), transpose_a, transpose_b,
            store_accumulator, *tile_shape, K // tile_shape[2],
        )
        data, signature = bytecode(_layout_gemm, args, xpu)
        options = xpu.normalize_options({
            "block_threads": block_threads,
            "prefetch": {0: 1, 1: 1} if prefetch is None else prefetch,
            "xegpu_layout": {
                "subgroup_tile": subgroup_tile, "load_tiles": load_tiles,
                "prefetch_tiles": prefetch_tiles or {},
            },
        })
        return xpu.compile(data, signature, options)

    monkeypatch.setenv("MLIR_ENABLE_DUMP", "1")
    for load_tiles, expected in (({}, 8), ({0: (32, 32)}, 32)):
        assert compile(load_tiles).startswith(b"\x7fELF")
        ir_dump = capfd.readouterr().err
        assert any("xegpu.load_nd" in line and "sg_data = [32, 32]" in line and
                   f"inst_data = [{expected}, 32]" in line
                   for line in ir_dump.splitlines())
    assert compile({1: (16, 16)}, subgroup_tile=(64, 32)).startswith(b"\x7fELF")
    assert any("xegpu.load_nd" in line and "sg_layout = [4, 8]" in line and
               "sg_data = [32, 32]" in line and "inst_data = [16, 16]" in line
               for line in capfd.readouterr().err.splitlines())
    with pytest.raises(ValueError, match="instruction tile does not fit"):
        compile({0: (32, 32)}, transpose_a=True)
    with pytest.raises(ValueError, match="load_tiles argument is not a DPAS input"):
        compile({2: (32, 32)})
    with pytest.raises(ValueError, match="subgroup grid must match the launch block size"):
        compile({}, subgroup_tile=(32, 32))
    with pytest.raises(ValueError, match="requires BMG workgroup IR and a 1D launch"):
        compile({}, block_threads=(256, 2))
    capfd.readouterr()
    tiles = {0: (16, 16), 1: (32, 16)}
    ordered = {group: {"distance": 1, "placement": "loop_start", "issue_order": 1 - group}
               for group in range(2)}
    assert compile({}, transpose_a=True, prefetch_tiles=tiles, prefetch=ordered).startswith(b"\x7fELF")
    ir_dump = capfd.readouterr().err
    assert any("xegpu.load_nd" in line and "sg_layout = [4, 8]" in line and
               "sg_data = [32, 32]" in line and "order = [0, 1]" in line
               for line in ir_dump.splitlines())
    after_insertion = _inserted_prefetch_ir(ir_dump)
    loop_start = after_insertion.split("scf.for", 1)[1].split("xegpu.load_nd", 1)[0]
    prefetch_b, prefetch_a = (line for line in loop_start.splitlines() if "xegpu.prefetch_nd" in line)
    assert "sg_layout = [1, 16], sg_data = [32, 16]" in prefetch_b
    assert "sg_layout = [2, 16], sg_data = [16, 16]" in prefetch_a
    assert "arith.minsi" not in loop_start and "arith.minui" not in loop_start
    assert compile({}, transpose_a=True, prefetch_tiles=tiles).startswith(b"\x7fELF")
    loop = _inserted_prefetch_ir(capfd.readouterr().err).split("scf.for", 1)[1]
    assert "sg_layout = [2, 16], sg_data = [16, 16]" in loop.split("xegpu.load_nd", 1)[0]
    assert "xegpu.prefetch_nd" in loop.split("xegpu.load_nd", 1)[1]
    assert compile({}, transpose_b=True).startswith(b"\x7fELF")
    assert any("xegpu.load_nd" in line and "sg_layout = [4, 8]" in line and
               "sg_data = [64, 32]" in line and "order = [0, 1]" in line
               for line in capfd.readouterr().err.splitlines())
    with pytest.raises(ValueError, match="prefetch_tiles argument is not a DPAS input"):
        compile({}, prefetch_tiles={2: (16, 16)})
    with pytest.raises(ValueError, match="prefetch tile does not fit"):
        compile({}, prefetch_tiles={0: (64, 16)})
    with pytest.raises(ValueError, match="prefetch tile requires too many subgroups"):
        compile({}, prefetch_tiles={0: (8, 16)})
    with pytest.raises(RuntimeError, match="requires a store derived from the DPAS result"):
        compile({}, store_accumulator=False)
    for tile_k, transpose_a in SMALL_LAYOUT_CASES:
        assert compile({}, transpose_a=transpose_a, tile_shape=(128, 128, tile_k),
                       subgroup_tile=(32, 32), block_threads=256).startswith(b"\x7fELF")
    assert compile({}, tile_shape=(128, 128, 64), subgroup_tile=(32, 32),
                   block_threads=256, prefetch={}).startswith(b"\x7fELF")


@pytest.mark.parametrize("winner", [{}, {0: 2, 1: 1}])
def test_xpu_prefetch_tune_searches_mixed_distances_directly(monkeypatch, winner):
    from cuda.tile._backends.xpu import prefetch

    found = [prefetch.PrefetchGroup(0, 0, "A", (32, 32), 16, 1, 4),
             prefetch.PrefetchGroup(1, 1, "B", (32, 32), 16, 1, 2)]

    def benchmark(stream, grid, kernel, args, flush_l2):
        policy = _custom.current_options()["prefetch"]
        return 1.0 if policy == winner else 2.0 if not policy else 3.0

    monkeypatch.setattr(prefetch, "_benchmark_launch", benchmark)
    with pytest.warns(UserWarning, match="does not flush L2"):
        result = prefetch._tune(None, (1,), None, (), found)
    assert not result.failures
    assert result.best.config == winner
    assert [measurement.config for measurement in result.successes] == [
        {}, {1: 1}, {0: 1}, {0: 1, 1: 1}, {0: 2}, {0: 2, 1: 1}]


def test_xpu_prefetch_policy_reaches_the_compiler(bytecode, monkeypatch, capfd):
    from cuda.tile._backends import xpu

    data, signature = bytecode(_matmul, _host_arguments(), xpu)

    def compile(prefetch):
        return xpu.compile(data, signature, xpu.normalize_options({"prefetch": prefetch}))

    monkeypatch.setenv("MLIR_ENABLE_DUMP", "1")
    assert compile({}).startswith(b"\x7fELF")
    assert "xegpu.prefetch_nd" not in capfd.readouterr().err
    for policy in ({0: 1, 1: 2}, {1: 2}):
        assert compile(policy).startswith(b"\x7fELF")
        before, loop = _inserted_prefetch_ir(capfd.readouterr().err).split("scf.for", 1)
        assert before.count("xegpu.prefetch_nd") == sum(policy.values())
        assert loop.count("xegpu.prefetch_nd") == len(policy)
    with pytest.raises(ValueError, match="invalid prefetch setting: group 2"):
        compile({2: 1})
    with pytest.raises(ValueError, match="resolved when launching"):
        compile("auto")
    auto = xpu.normalize_options({"prefetch": "auto"})
    assert xpu.resolve_options(auto, _matmul, _host_arguments(), None).prefetch is None


@pytest.mark.parametrize("policy, expected", [(None, None), ({}, ())])
def test_xpu_prefetch_auto_preserves_prepared_baseline(monkeypatch, policy, expected):
    from cuda.tile._backends import xpu
    from cuda.tile._backends.xpu import prefetch

    monkeypatch.setattr(prefetch, "select", lambda *args: policy)
    auto = xpu.normalize_options({"prefetch": "auto"})
    assert xpu.resolve_options(auto, _matmul, _host_arguments(),
                               (None, (1, 1, 1))).prefetch == expected


def test_xpu_prefetch_auto_falls_back_when_tuning_fails(monkeypatch, capsys):
    from cuda.tile._backends.xpu import prefetch

    def fail(*args, **kwargs):
        raise ValueError("No valid config found")

    group = prefetch.PrefetchGroup(0, 0, "A", (32, 32), 16, 1, 4)
    monkeypatch.setattr(prefetch, "_bytecode", lambda *args: (None, (b"", None)))
    monkeypatch.setattr(prefetch, "_record_key", lambda *args: None)
    monkeypatch.setattr(prefetch, "_groups", lambda *args: (group,))
    monkeypatch.setattr(prefetch, "_scratch_arguments", lambda stream, args, arrays: args)
    monkeypatch.setattr(prefetch, "_tune", fail)
    monkeypatch.setattr(prefetch, "_store_record", lambda *args: pytest.fail("cached a failure"))
    monkeypatch.setenv("CUTILE_XPU_PREFETCH_REPORT", "1")

    assert prefetch.select(None, (1,), _matmul, _host_arguments()) is None
    assert "tuning failed; using prefetch off: No valid config found" in capsys.readouterr().err


def test_xpu_prefetch_scratch_preserves_strides_and_isolates_writes(monkeypatch):
    from cuda.tile._backends.xpu import prefetch

    tensor = torch.arange(24).reshape(4, 6).T
    array = _custom.array_metadata(tensor)._replace(device="xpu")
    monkeypatch.setattr(torch.xpu, "stream", lambda stream: nullcontext())
    copied, alias, scalar = prefetch._scratch_arguments(
        object(), (tensor, tensor, 2), (array, array, None))

    assert copied.stride() == tensor.stride()
    assert torch.equal(tensor, copied)
    assert copied is alias
    copied.fill_(-1)
    assert tensor.min() == 0 and scalar == 2
    view = tensor.T
    view_array = _custom.array_metadata(view)._replace(device="xpu")
    with pytest.raises(ValueError, match="distinct views that share storage"):
        prefetch._scratch_arguments(object(), (tensor, view), (array, view_array))


def test_xpu_prefetch_record_key_includes_layout_and_grid(monkeypatch, tmp_path, xpu_backend):
    from cuda.tile._backends import xpu
    from cuda.tile._backends.xpu import prefetch

    monkeypatch.setattr(_custom.default_tile_context.config, "cache_dir", str(tmp_path))
    monkeypatch.setattr(xpu, "compiler_identity", lambda options: "compiler")
    monkeypatch.setattr(torch.xpu, "get_device_name", lambda device: "test device")
    array = _custom.array_metadata(_host_arguments()[0])
    key = prefetch._record_key(b"tileir", (array,), (2,))

    assert key == prefetch._record_key(b"tileir", (array,), (2, 1, 1))
    assert key != prefetch._record_key(b"tileir", (array,), (3,))
    changed = array._replace(shape=(array.shape[0] * 2, array.shape[1]))
    assert key != prefetch._record_key(b"tileir", (changed,), (2,))


def test_xpu_prefetch_summary_with_failed_baseline():
    from cuda.tile._backends.xpu import prefetch
    from cuda.tile.tune import exhaustive_search

    policy = {0: 1}

    def benchmark(stream, grid, kernel, args, flush_l2):
        if not args[0]:
            raise RuntimeError("baseline failed")
        return 2.0

    result = exhaustive_search([{}, policy], None, lambda _: (1,), None,
                               lambda candidate: (candidate,), quiet=True,
                               benchmark_fn=benchmark)
    group = prefetch.PrefetchGroup(0, 0, "A", (32, 32), 16, 1, 4)
    assert result.best.config == policy
    assert prefetch._summary([group], policy, result) == (
        "A 1 ahead {0: 1}; 2.0 us, no prefetch unavailable")


def _device_arguments():
    torch.manual_seed(0)
    return (torch.randn((M, K), dtype=torch.float16, device="xpu"),
            torch.randn((K, N), dtype=torch.float16, device="xpu"),
            torch.empty((M, N), dtype=torch.float32, device="xpu"), TM, TN, TK)


def test_xpu_prefetch_keeps_results(xpu_device):
    a, b, _, *tiles = _device_arguments()
    grid = (M // TM * (N // TN), 1, 1)

    def run(options):
        c = torch.empty((M, N), dtype=torch.float32, device="xpu")
        with ct.backend_options(options):
            ct.launch(None, grid, _matmul, (a, b, c, *tiles))
        return c

    expected = run({})
    for policy in ({}, {0: 1, 1: 1}, {1: 2}, {0: 1, 1: 2}):
        assert torch.equal(run({"prefetch": policy}), expected), policy


@pytest.mark.parametrize("tile_k,transpose_a", SMALL_LAYOUT_CASES)
def test_xpu_layout_varied_tiles_keeps_results(xpu_device, tile_k, transpose_a):
    from cuda.tile._backends import xpu

    if xpu._detected_chip() != "bmg":
        pytest.skip("requires a BMG device")
    torch.manual_seed(0)
    lhs = torch.randint(-2, 3, (M, K)).to(torch.bfloat16)
    rhs = torch.randint(-2, 3, (K, N)).to(torch.bfloat16)
    expected = (lhs.float() @ rhs.float() + 1).to(torch.bfloat16)
    if transpose_a:
        lhs = lhs.T.contiguous()
    lhs, rhs = lhs.xpu(), rhs.xpu()
    grid = (M // 128, N // 128)
    for policy in ({}, {0: 1, 1: 1}):
        out = torch.full_like(expected, float("nan"), device="xpu")
        with ct.backend_options({
            "block_threads": 256,
            "xegpu_layout": {"subgroup_tile": (32, 32)},
            "prefetch": policy,
        }):
            ct.launch(None, grid, _layout_gemm,
                      (lhs, rhs, out, transpose_a, False, True, 128, 128, tile_k,
                       K // tile_k))
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_xpu_prefetch_tune(xpu_device):
    from cuda.tile._backends.xpu import prefetch

    grid = (M // TM * (N // TN), 1, 1)
    result = prefetch.tune(None, grid, _matmul, _device_arguments())
    assert not result.failures
    assert {} in [measurement.config for measurement in result.successes]
    assert isinstance(result.best.config, dict)


def test_xpu_prefetch_auto_tunes_once_and_reports(xpu_device, monkeypatch, capfd, tmp_path):
    from cuda.tile._backends import xpu
    from cuda.tile._backends.xpu import prefetch

    tuned, compiled = [], []
    tune, xpu_compile = prefetch._tune, xpu.compile
    monkeypatch.setattr(prefetch, "_tune",
                        lambda *args, **kwargs: tuned.append(1) or tune(*args, **kwargs))
    monkeypatch.setattr(xpu, "compile",
                        lambda *args: compiled.append(1) or xpu_compile(*args))
    monkeypatch.setattr(_custom.default_tile_context.config, "cache_dir", str(tmp_path))
    monkeypatch.delitem(_matmul.__dict__, "_cutile_backend_cache", raising=False)
    monkeypatch.setenv("CUTILE_XPU_PREFETCH_REPORT", "1")
    monkeypatch.setenv("CUTILE_XPU_PREFETCH", "auto")
    a, b, _, *tiles = _device_arguments()
    grid = (M // TM * (N // TN), 1, 1)

    def run(options):
        c = torch.empty((M, N), dtype=torch.float32, device="xpu")
        with ct.backend_options(options):
            ct.launch(None, grid, _matmul, (a, b, c, *tiles))
        return c

    expected = run({"prefetch": "off"})
    assert torch.equal(run({}), expected)
    assert torch.equal(run({}), expected)
    assert len(tuned) == 1
    # A new process starts without in-memory caches.
    _matmul.__dict__.pop("_cutile_backend_cache")
    compiles = len(compiled)
    assert torch.equal(run({}), expected)
    assert len(tuned) == 1 and len(compiled) == compiles
    report = [line for line in capfd.readouterr().err.splitlines()
              if line.startswith("cuTile XPU prefetch: _matmul(A=")]
    assert len(report) == 2 and "no prefetch" in report[0]
    assert report[1] == report[0].replace("TK=32): ", "TK=32) (cached): ")
