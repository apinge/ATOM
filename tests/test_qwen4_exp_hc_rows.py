# SPDX-License-Identifier: MIT
"""The real row-range hyper-connection kernels the SDMA sequence-parallel path
uses: `mix_fused_rows` and the `out=` / `h_out=` of `hc_gated_mean` /
`hc_combine_norm` write exactly their rows of a larger buffer, bit-identical
to the allocating calls."""

import itertools
import types

import pytest
import torch
from conftest import gpu_stack_import

pytestmark = pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires a ROCm GPU"
)

# Qwen3.8-Flash-Next.
HIDDEN, HC, LOWRANK = 2560, 4, 320
BF16 = torch.bfloat16


def _hc(monkeypatch, has_block_inject=True):
    linear = gpu_stack_import("atom.model_ops.linear")
    hyperconnection = gpu_stack_import("atom.model_ops.qwen4_exp.hyperconnection")
    group = types.SimpleNamespace(rank_in_group=0, world_size=1)
    monkeypatch.setattr(linear, "get_tp_group", lambda: group)
    torch.manual_seed(0)
    hc = hyperconnection.Qwen4ExpHyperConnection(
        HIDDEN, HC, LOWRANK, has_block_inject=has_block_inject
    ).to(device="cuda", dtype=BF16)
    with torch.no_grad():
        hc.hc_norm.weight.normal_(0, 0.1)
        for p in hc.parameters():
            if p.dim() == 2:
                p.normal_(0, 0.02)
    hc.process_weights_after_loading()
    return hc


def _nan(*shape):
    return torch.full(shape, float("nan"), dtype=BF16, device="cuda")


def _same(a, b):
    assert a.shape == b.shape
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))


# Chunks across `hc_rows` (<= 2 rows), both `hc_combine_norm` kernels (below
# and above 256 rows) and the tiled `hc_gated_mean`.
BOUNDS = [0, 2, 3, 200, 457, 1700, 3001]


@pytest.mark.parametrize("combine", [False, True])
def test_mix_fused_rows_writes_its_rows(monkeypatch, combine):
    hc = _hc(monkeypatch)
    t = BOUNDS[-1]
    streams = torch.randn(t, HC * HIDDEN, dtype=BF16, device="cuda")
    block_out = torch.randn(t, HIDDEN, dtype=BF16, device="cuda")
    raw_prev = torch.randn(t, HC, dtype=BF16, device="cuda")
    h_out, raw_out = _nan(t, HC * HIDDEN), _nan(t, HC)
    mixed_all = _nan(t, HIDDEN)
    for r0, r1 in itertools.pairwise(BOUNDS):
        rows = slice(r0, r1)
        pending = (block_out[rows], raw_prev) if combine else None
        mixed_out = mixed_all[rows]
        hc.mix_fused_rows(
            streams,
            pending,
            rows,
            mixed_out=mixed_out,
            h_out=h_out,
            raw_out=raw_out,
        )
        # Rows past this chunk are untouched.
        assert mixed_all[r1:].isnan().all() and raw_out[r1:].isnan().all()
        if combine:
            assert h_out[r1:].isnan().all()
        ref_pending = (block_out[rows], raw_prev[rows]) if combine else None
        ref_mixed, (ref_h, ref_raw) = hc.mix_fused(streams[rows], ref_pending)
        _same(mixed_out, ref_mixed)
        _same(raw_out[rows], ref_raw)
        if combine:
            _same(h_out[rows], ref_h)
    assert not h_out.isnan().any() if combine else h_out.isnan().all()
    # Chunked vs one call: the HC GEMMs pick per-M kernels, so close, not equal.
    pending = (block_out, raw_prev) if combine else None
    ref_mixed, _ = hc.mix_fused(streams, pending)
    torch.testing.assert_close(mixed_all, ref_mixed, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("m", [3, 200, 1700])
@pytest.mark.parametrize("hidden", [HIDDEN, 96])  # tiled kernel / torch fallback
def test_hc_gated_mean_out_rows(m, hidden):
    ops = gpu_stack_import("atom.model_ops.qwen4_exp.ops.hc_fused")
    normed = torch.randn(m, HC * hidden, dtype=BF16, device="cuda")
    gate = torch.randn(m, HC * hidden, dtype=BF16, device="cuda")
    ref = ops.hc_gated_mean(normed, gate, HC)
    # Rows of a wider buffer: the row stride is not `hidden`.
    big = _nan(m + 7, hidden + 64)
    out = ops.hc_gated_mean(normed, gate, HC, out=big[5 : 5 + m, :hidden])
    assert out.data_ptr() == big[5:].data_ptr()
    _same(big[5 : 5 + m, :hidden], ref)
    assert big[:5].isnan().all() and big[5 + m :].isnan().all()
    assert big[:, hidden:].isnan().all()


@pytest.mark.parametrize("m", [3, 200, 1700])  # both combine-norm kernels
def test_hc_combine_norm_h_out_rows(m):
    ops = gpu_stack_import("atom.model_ops.qwen4_exp.ops.hc_fused")
    full = torch.randn(m + 7, HC * HIDDEN, dtype=BF16, device="cuda")
    h = full[5 : 5 + m]
    weight = torch.randn(HC * HIDDEN, dtype=BF16, device="cuda") * 0.1
    block_out = torch.randn(m, HIDDEN, dtype=BF16, device="cuda")
    raw = torch.randn(m, HC, dtype=BF16, device="cuda")
    ref_h, ref_normed = ops.hc_combine_norm(h, weight, 1e-6, HC, block_out, raw)
    big = _nan(m + 7, HC * HIDDEN)
    h_new, normed = ops.hc_combine_norm(
        h, weight, 1e-6, HC, block_out, raw, h_out=big[5 : 5 + m]
    )
    assert h_new.data_ptr() == big[5:].data_ptr()
    _same(big[5 : 5 + m], ref_h)
    _same(normed, ref_normed)
    assert big[:5].isnan().all() and big[5 + m :].isnan().all()
    with pytest.raises(AssertionError, match="strides"):
        ops.hc_combine_norm(
            h, weight, 1e-6, HC, block_out, raw, h_out=_nan(m, 2 * HC * HIDDEN)[:, ::2]
        )


def _gr_read_hc(monkeypatch, has_block_inject=True):
    if torch.cuda.get_device_properties().gcnArchName.split(":", 1)[0] != "gfx942":
        pytest.skip("requires gfx942")
    pytest.importorskip("aiter.ops.flydsl.gr_read")
    monkeypatch.setenv("ATOM_QWEN4_EXP_AITER_GR_READ", "1")
    hc = _hc(monkeypatch, has_block_inject=has_block_inject)
    assert hc._aiter_gr_read is not None
    return hc


@pytest.mark.parametrize("m", [2, 10, 12, 40, 48, 64, 65, 128])
@torch.inference_mode()
def test_aiter_gr_read_fused_and_unfused(monkeypatch, m):
    monkeypatch.setenv("ATOM_QWEN4_EXP_AITER_GR_READ", "0")
    native = _hc(monkeypatch)
    assert native._gr_read_down is None
    hc = _gr_read_hc(monkeypatch)
    assert hc._gr_read_down is not None and hc._gr_read_up is not None
    assert not any(name.startswith("_gr_read_") for name in hc.state_dict())

    x = torch.randn(m, HC * HIDDEN, dtype=BF16, device="cuda")
    block = torch.randn(m, HIDDEN, dtype=BF16, device="cuda")
    pending = (block, torch.randn(m, HC, dtype=BF16, device="cuda"))
    ref, (ref_h, ref_raw) = native.mix_fused(x, pending)
    actual, (actual_h, actual_raw) = hc.mix_fused(x, pending)
    _same(actual_h, ref_h)
    torch.testing.assert_close(actual, ref, atol=0.02, rtol=0.02)
    torch.testing.assert_close(actual_raw, ref_raw, atol=0.02, rtol=0.02)

    native_mixed, native_residual = native.mix(x)
    mixed, residual = hc.mix(x)
    torch.testing.assert_close(mixed, native_mixed, atol=0.02, rtol=0.02)
    _same(hc.combine(block, residual), native.combine(block, native_residual))
    assert hc._can_use_gr_read(x) == (m > 2)


@torch.inference_mode()
def test_aiter_gr_read_quant_graph_and_weight_refresh(monkeypatch):
    from aiter import dtypes

    hc = _gr_read_hc(monkeypatch, has_block_inject=False)
    x = torch.randn(48, HC * HIDDEN, dtype=BF16, device="cuda")
    mixed, (q, scale), (h, raw) = hc.mix_fused_quant(x, None, dtypes.fp8)
    assert h is x and raw is None
    assert q.shape == mixed.shape and q.dtype == dtypes.fp8
    assert scale.shape == (x.shape[0], 1) and scale.dtype == torch.float32
    torch.testing.assert_close(q.float() * scale, mixed.float(), atol=0.005, rtol=0.07)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured, _, _ = hc.mix_fused_quant(x, None, dtypes.fp8)

    buffers = (hc._gr_read_down.data_ptr(), hc._gr_read_up.data_ptr())
    hc.input_mix_weight_down.weight.zero_()
    hc.process_weights_after_loading()
    assert buffers == (hc._gr_read_down.data_ptr(), hc._gr_read_up.data_ptr())
    x.normal_()
    graph.replay()
    eager, _ = hc.mix_fused(x)
    _same(captured, eager)


@torch.inference_mode()
def test_aiter_gr_read_fused_row_output(monkeypatch):
    hc = _gr_read_hc(monkeypatch)
    x = torch.randn(52, HC * HIDDEN, dtype=BF16, device="cuda")
    block = torch.randn(52, HIDDEN, dtype=BF16, device="cuda")
    raw = torch.randn(52, HC, dtype=BF16, device="cuda")
    rows = slice(2, 50)
    mixed = _nan(52, HIDDEN + 64)
    h_out, raw_out = _nan(52, HC * HIDDEN), _nan(52, HC)
    hc.mix_fused_rows(
        x,
        (block[rows], raw),
        rows,
        mixed_out=mixed[rows, :HIDDEN],
        h_out=h_out,
        raw_out=raw_out,
    )
    expected, (expected_h, expected_raw) = hc.mix_fused(
        x[rows], (block[rows], raw[rows])
    )
    _same(mixed[rows, :HIDDEN], expected)
    _same(h_out[rows], expected_h)
    _same(raw_out[rows], expected_raw)
    assert mixed[:, HIDDEN:].isnan().all()
    assert mixed[:2].isnan().all() and mixed[50:].isnan().all()
