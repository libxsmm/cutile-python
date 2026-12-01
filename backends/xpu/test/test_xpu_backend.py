# SPDX-FileCopyrightText: Copyright (c) <2026> Intel Corporation. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import struct
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("cuda.tile._backends.xpu._level_zero",
                    reason="needs the Level Zero extension")

import cuda.tile as ct  # noqa: E402
from cuda.tile._backends import xpu  # noqa: E402
from cuda.tile._backends import _custom  # noqa: E402
from cuda.tile._backends._signature import (  # noqa: E402
    build_signature, constant_parameters,
)


@pytest.mark.parametrize("stream_kind", ["none", "zero", "explicit"])
def test_selected_backend_synchronizes_xpu_stream(monkeypatch, stream_kind):
    calls = []
    requested_devices = []

    class Stream:
        device = torch.device("xpu:0")

        def synchronize(self):
            calls.append("wait")

    stream = Stream()

    def current_stream(device):
        requested_devices.append(device)
        return stream

    monkeypatch.setattr(torch.xpu, "Stream", Stream)
    monkeypatch.setattr(torch.xpu, "current_stream", current_stream)
    previous = _custom.get_backend()
    ct.set_backend("xpu")
    try:
        argument = {"none": None, "zero": 0, "explicit": stream}[stream_kind]
        _custom.benchmark_callable(argument, lambda: calls.append("run"))
    finally:
        ct.set_backend(previous)

    assert calls == ["wait", "run", "wait"]
    assert requested_devices == ([] if stream_kind == "explicit" else [0, 0])


@ct.kernel
def _scaled(x, count: int, TILE: ct.Constant[int]):
    pass


@ct.kernel
def _counter(count: int, TILE: ct.Constant[int]):
    pass


def _mock_toolchain(monkeypatch):
    xpu._ocloc_identity.cache_clear()
    monkeypatch.setenv("CUTILE_XPU_ARCH", "bmg")
    monkeypatch.setattr(xpu, "native_compiler", lambda _: SimpleNamespace(
        __file__="/compiler", xpu_identity=lambda: "ocloc-1.0:igc"))
    monkeypatch.setattr(
        xpu, "file_fingerprint", lambda path: f"fingerprint:{path}")


def test_compiler_identity_caches_versions_but_tracks_rebuilds(monkeypatch):
    _mock_toolchain(monkeypatch)
    calls = []
    fingerprint = ["first"]

    def query():
        calls.append(True)
        return "ocloc-1.0:igc"

    monkeypatch.setattr(xpu, "native_compiler", lambda _: SimpleNamespace(
        __file__="/compiler", xpu_identity=query))
    monkeypatch.setattr(xpu, "file_fingerprint", lambda path:
                        fingerprint[0] if path == "/compiler" else path)
    options = xpu.normalize_options({})
    first = xpu.compiler_identity(options)
    assert xpu.compiler_identity(options) == first
    monkeypatch.setenv("CUTILE_XPU_ARCH", "pvc")
    other_target = xpu.normalize_options({})
    assert other_target != options
    assert xpu.compiler_identity(other_target) != first
    assert len(calls) == 1
    fingerprint[0] = "rebuilt"
    assert xpu.compiler_identity(options) != first
    assert len(calls) == 2


@pytest.mark.parametrize("architecture, chip", [
    (0x500400400, "bmg"), (0x500800000, "bmg"),
    (0x30F000700, "pvc"), (0, None),
])
def test_target_detection_uses_xpu0_architecture(monkeypatch, architecture, chip):
    monkeypatch.setattr(torch.xpu, "is_available", lambda: True)

    def properties(device):
        assert device == 0
        return SimpleNamespace(architecture=architecture)

    monkeypatch.setattr(torch.xpu, "get_device_properties", properties)
    xpu._detected_chip.cache_clear()
    try:
        if chip is None:
            with pytest.raises(RuntimeError, match="unknown device architecture 0x0"):
                xpu._detected_chip()
        else:
            assert xpu._detected_chip() == chip
    finally:
        xpu._detected_chip.cache_clear()


def test_launch_packs_ranked_memref_and_scalar(monkeypatch):
    calls = []

    class Kernel:
        def __init__(self, *args):
            calls.append(args)

        def launch(self, *args):
            calls.append(args)

    monkeypatch.setattr(xpu, "_LevelZeroKernel", Kernel)
    tensor = torch.empty((4, 6))[:, ::2]
    signature = build_signature(_scaled, (tensor, 3, 16))
    options = xpu.normalize_options({"block_threads": 64})
    loaded = xpu.load(b"binary", signature, options)
    metadata = _custom.array_metadata(tensor)._replace(device="xpu")
    xpu.launch(loaded, None, (2,), (metadata, 3))

    assert calls == [
        (b"binary", signature.symbol, (64, 1, 1), (8,) * 7 + (4,)),
        (struct.pack("@QQqqqqqi4x", tensor.data_ptr(), tensor.data_ptr(),
                     0, 4, 3, 6, 2, 3), (2, 1, 1), None),
    ]


def test_runtime_arguments_reject_devices_other_than_xpu0():
    x = torch.empty(16)
    signature = build_signature(_scaled, (x, 3, 16))

    with pytest.raises(ValueError, match="xpu:1, but kernels run on xpu:0"):
        xpu._flatten_arguments(
            xpu.runtime_parameters("XPU", signature),
            (_custom.array_metadata(x)._replace(device="xpu", device_index=1), 3))


def test_native_cache_scalar_launch_without_device():
    args = (7, 16)
    signature = build_signature(_counter, args)
    loaded = xpu.load(b"unused", signature, xpu.normalize_options({}))
    cache = xpu.make_launch_cache(constant_parameters(_counter), 2)
    cache.insert(args, loaded)
    assert cache.launch((8, 16), None, (0,), {})
    assert isinstance(cache.launch((8, 32), None, (0,), {}), bytes)
    with pytest.raises(ValueError, match="grid"):
        cache.launch(args, None, (-1,), {})


def test_native_cache_does_not_accept_cpu_tensors():
    cache = xpu.make_launch_cache((False, False, True), 2)
    args = (torch.empty(16), 7, 16)
    cache.insert(args, SimpleNamespace(native_plan=()))
    assert cache.launch(args, None, (0,), {}) is None
    assert len(cache) == 0
