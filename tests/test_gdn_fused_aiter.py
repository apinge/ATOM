"""ATOM glue for the opt-in AITER gfx942 GDN kernels (`fla_ops/gdn_fused.py`).

The references are ATOM's current Qwen3.8 path for each step:
- prefill: ATOM conv + split, then the FlyDSL prefill with its two L2 norms and
  ATOM's chunk_o; against the AITER front + the prefill without the L2 norms +
  AITER chunk_o;
- decode: ATOM's conv update + FlyDSL decode, against the fused decode;
- verify: that decode applied one draft token at a time, against the fused
  chain verify, which must leave the live SSM state untouched.
The GPU cases need gfx942 and an AITER with the ops (ROCm/aiter#8791, #8792,
#8804); the rest run anywhere.
"""

import itertools
from types import SimpleNamespace

import pytest
import torch

from atom.model_ops.fla_ops import gdn_fused

D = 128
TP = 2
H, HV = 16 // TP, 48 // TP  # Qwen3.8 per-rank GDN heads at TP2
KD, VD = H * D, HV * D
C = 2 * KD + VD


def _gfx942_with_ops():
    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() != "gfx942":
        return False
    try:
        for m, n in (
            ("aiter.ops.flydsl.gdn_prefill", "flydsl_gdn_prefill_front"),
            ("aiter.ops.flydsl.gdn_decode", "gdn_fused_decode_supported"),
            (
                "aiter.ops.triton._triton_kernels.gated_delta_net.prefill.chunk_o",
                "chunk_fwd_o_opt_vk",
            ),
        ):
            gdn_fused._aiter_op(m, n)
    except (ImportError, AttributeError):
        return False
    return True


gpu = pytest.mark.skipif(
    not _gfx942_with_ops(), reason="needs gfx942 and AITER's GDN fused ops"
)


_FLAG_READERS = (
    gdn_fused.prefill_front_enabled,
    gdn_fused.chunk_o_backend,
    gdn_fused.fused_decode_enabled,
)


def _clear_flags():
    for read in _FLAG_READERS:
        read.cache_clear()


@pytest.fixture
def flags(monkeypatch):
    def set_flags(front="0", chunk_o="atom", fused="0"):
        monkeypatch.setenv("ATOM_GDN_PREFILL_FRONT", front)
        monkeypatch.setenv("ATOM_GDN_CHUNK_O", chunk_o)
        monkeypatch.setenv("ATOM_GDN_FUSED_DECODE", fused)
        _clear_flags()

    yield set_flags
    _clear_flags()


def _rows(tokens, device="cpu", merged=True, gen=None):
    """`mixed_qkv`, `b`, `a` as Qwen4Exp splits them: one [qkv|z|b|a] row, or
    a [qkv|z] row plus a separate [b|a] row (the per-token FP8 projection)."""
    g = torch.Generator(device="cpu").manual_seed(0) if gen is None else gen

    def rnd(*s):
        return (torch.randn(*s, generator=g) * 0.1).to(torch.bfloat16).to(device)

    if merged:
        mixed, z, b, a = rnd(tokens, C + VD + 2 * HV).split([C, VD, HV, HV], -1)
    else:
        mixed, z = rnd(tokens, C + VD).split([C, VD], -1)
        b, a = rnd(tokens, 2 * HV).chunk(2, dim=-1)
    return mixed, z, b, a


@pytest.mark.parametrize("merged", [True, False])
def test_flat_rows_recovers_the_in_proj_rows(merged):
    mixed, z, b, a = _rows(5, merged=merged)
    qkvz, ba = gdn_fused.flat_rows(mixed, b, a, VD)
    assert torch.equal(qkvz, torch.cat([mixed, z], -1))
    assert torch.equal(ba, torch.cat([b, a], -1))
    assert qkvz.data_ptr() == mixed.data_ptr() and ba.data_ptr() == b.data_ptr()


def test_flat_rows_rejects_tensors_that_are_not_row_views():
    mixed, _, b, a = _rows(5)
    assert gdn_fused.flat_rows(mixed.contiguous(), b, a, VD) is None  # no z
    assert gdn_fused.flat_rows(mixed, b.contiguous(), a, VD) is None  # a not after b
    assert gdn_fused.flat_rows(mixed, a, b, VD) is None  # [a|b] order
    # A row view whose z would read past the end of storage.
    short = torch.zeros(5, C + VD - 1, dtype=torch.bfloat16)[:, :C]
    assert gdn_fused.flat_rows(short, b, a, VD) is None


def test_flags_default_off(monkeypatch, flags):
    for name in (
        "ATOM_GDN_PREFILL_FRONT",
        "ATOM_GDN_CHUNK_O",
        "ATOM_GDN_FUSED_DECODE",
    ):
        monkeypatch.delenv(name, raising=False)
    _clear_flags()
    assert not gdn_fused.prefill_front_enabled()
    assert not gdn_fused.fused_decode_enabled()
    assert gdn_fused.chunk_o_backend() == "atom"
    layer = SimpleNamespace(fused_qkvz_rows=True)
    assert not gdn_fused.fused_decode(layer, *([None] * 7))
    assert gdn_fused.prefill_front(*([None] * 8), H, HV) is None
    monkeypatch.setenv("ATOM_GDN_CHUNK_O", "triton")
    gdn_fused.chunk_o_backend.cache_clear()
    with pytest.raises(ValueError, match="ATOM_GDN_CHUNK_O"):
        gdn_fused.chunk_o_backend()


def test_prefill_front_keeps_separate_read_write_slots_on_the_conv_path(flags):
    flags(front="1")
    idx = torch.arange(2, dtype=torch.int32)
    assert (
        gdn_fused.prefill_front(None, None, None, idx, idx.clone(), None, None, H, HV)
        is None
    )


def test_an_enabled_op_missing_from_aiter_raises(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "6.4")
    gdn_fused._aiter_op.cache_clear()
    try:
        with pytest.raises(ImportError):
            gdn_fused._aiter_op("aiter.ops.no_such_gdn_module", "op")
    finally:
        gdn_fused._aiter_op.cache_clear()


def test_weight_reload_refreshes_the_fp32_a_log_in_place():
    model = torch.nn.Module()
    model.gdn = torch.nn.Module()
    model.gdn.A_log = torch.nn.Parameter(
        torch.ones(HV, dtype=torch.bfloat16), requires_grad=False
    )
    buffer = gdn_fused.fp32_a_log(model.gdn)
    assert buffer.dtype == torch.float32 and torch.equal(buffer, torch.ones(HV))
    # ATOM's weight loader writes through `.data`, which leaves `_version` alone.
    model.gdn.A_log.data.copy_(torch.full((HV,), 2.0))
    gdn_fused.refresh_fp32_a_log(model)
    assert gdn_fused.fp32_a_log(model.gdn) is buffer
    assert torch.equal(buffer, torch.full((HV,), 2.0))


def _layer(device, a_log_dtype=torch.bfloat16):
    g = torch.Generator(device="cpu").manual_seed(1)
    weight = (torch.randn(C, 1, 4, generator=g) * 0.5).to(torch.bfloat16)
    return SimpleNamespace(
        A_log=(torch.rand(HV, generator=g) * 2).to(a_log_dtype).to(device),
        dt_bias=(torch.randn(HV, generator=g) * 0.1).to(torch.bfloat16).to(device),
        conv1d=SimpleNamespace(weight=weight.to(device)),
        num_k_heads=16,
        num_v_heads=48,
        tp_size=TP,
        value_dim=48 * D,
        fused_qkvz_rows=True,
    )


def _close(actual, expected, rtol=2e-2, atol=2e-3):
    actual, expected = actual.float(), expected.float()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


def _state_close(actual, expected, tol=1e-4):
    """ROCm/aiter#8792's state criterion: every element within 4x the tolerance
    (a skipped or wrong update is off by the size of the update) and at most
    0.1% beyond it. The fused decode rounds beta to bf16 and the FlyDSL decode
    keeps it fp32: up to 2**-8 relative in the update."""
    err = (actual.float() - expected.float()).abs()
    bound = tol + tol * expected.float().abs()
    assert torch.isfinite(actual).all()
    assert (err <= 4 * bound).all(), err.max().item()
    assert (err > bound).float().mean().item() <= 1e-3


@gpu
@pytest.mark.parametrize("lens", [[2048], [300, 64, 1, 1000], [12, 129, 3]])
def test_prefill_front_and_aiter_chunk_o_match_the_atom_prefill(flags, lens):
    from atom.model_ops.attention_gdn import fused_gdn_gating
    from atom.model_ops.fla_ops import gdn_flydsl
    from atom.model_ops.mamba_ops.causal_conv1d import causal_conv1d_fn

    dev = "cuda"
    layer = _layer(dev)
    w = layer.conv1d.weight.view(C, 4)
    T, N = sum(lens), len(lens)
    mixed, _, b, a = _rows(T, dev)
    cu = torch.tensor([0, *itertools.accumulate(lens)], dtype=torch.int32, device=dev)
    idx = torch.arange(1, N + 1, dtype=torch.int32, device=dev)
    has_init = torch.arange(N, device=dev) % 2 == 1
    g0 = torch.Generator(device="cpu").manual_seed(2)
    conv0 = (torch.randn(N + 2, C, 3, generator=g0) * 0.1).to(torch.bfloat16).to(dev)
    ssm0 = (torch.randn(N + 2, HV, D, D, generator=g0) * 0.05).to(dev)  # VK storage
    g, beta = fused_gdn_gating(layer.A_log, a, b, layer.dt_bias)
    schedule = gdn_flydsl.build_prefill_metadata(lens, cu)

    def run(front):
        conv, ssm = conv0.clone(), ssm0.clone()
        if front:
            q, k, v = gdn_fused.prefill_front(
                mixed,
                w,
                conv,
                idx,
                idx,
                has_init,
                cu,
                H,
                HV,
                gdn_fused.build_prefill_front_metadata(lens, cu),
            )
        else:
            q, k, v = causal_conv1d_fn(
                mixed.transpose(0, 1),
                w,
                None,
                activation="silu",
                conv_states=conv,
                has_initial_state=has_init,
                cache_indices=idx,
                cache_indices_in=idx,
                query_start_loc=cu,
                k_dim_size=KD,
                v_dim_size=VD,
            )
            q, k = (t.reshape(1, T, H, D) for t in (q, k))
            v = v.reshape(1, T, HV, D)
        out, final, _ = gdn_flydsl.prefill(
            q,
            k,
            v,
            g,
            beta,
            ssm.transpose(-1, -2),
            cu,
            schedule,
            state_indices=idx,
            has_initial_state=has_init,
            qk_normalized=front,
        )
        return out, final, conv

    flags()
    ref_out, ref_final, ref_conv = run(front=False)
    flags(front="1", chunk_o="aiter")
    out, final, conv = run(front=True)
    assert torch.equal(conv, ref_conv)  # the last raw inputs, bit-exact
    _close(out, ref_out)
    _close(final, ref_final, rtol=1e-2, atol=1e-3)


def _decode_ref(layer, mixed, b, a, conv, ssm_vk, idx):
    """ATOM's decode today: conv update + FlyDSL decode, in place."""
    from atom.model_ops.fla_ops import gdn_flydsl
    from atom.model_ops.mamba_ops.causal_conv1d import causal_conv1d_update

    rows = mixed.shape[0]
    q, k, v = causal_conv1d_update(
        mixed,
        conv,
        layer.conv1d.weight.view(C, 4),
        KD,
        VD,
        None,
        "silu",
        conv_state_indices=idx,
        conv_state_indices_in=idx,
        validate_data=False,
    )
    out, _ = gdn_flydsl.decode(
        q.reshape(1, rows, H, D),
        k.reshape(1, rows, H, D),
        v.reshape(1, rows, HV, D),
        a.contiguous(),
        b.contiguous(),
        ssm_vk.transpose(-1, -2),
        layer.A_log,
        layer.dt_bias,
        idx,
        idx,
    )
    return out[0]


def _pools(slots, dev):
    g = torch.Generator(device="cpu").manual_seed(3)
    conv = (torch.randn(slots, C, 3, generator=g) * 0.1).to(torch.bfloat16).to(dev)
    ssm = (torch.randn(slots, HV, D, D, generator=g) * 0.05).to(dev)
    return conv, ssm


@gpu
@pytest.mark.parametrize("merged", [True, False])
@pytest.mark.parametrize("a_log_dtype", [torch.bfloat16, torch.float32])
def test_fused_decode_matches_the_atom_decode(flags, merged, a_log_dtype):
    dev = "cuda"
    layer = _layer(dev, a_log_dtype)
    mixed, _, b, a = _rows(8, dev, merged=merged)
    idx = torch.tensor([3, 1, -1, 7, 2, 9, 4, 6], dtype=torch.int32, device=dev)
    conv0, ssm0 = _pools(12, dev)
    conv_ref, ssm_ref = conv0.clone(), ssm0.clone()
    ref = _decode_ref(layer, mixed, b, a, conv_ref, ssm_ref, idx)

    flags(fused="1")
    conv, ssm = conv0.clone(), ssm0.clone()
    out = torch.full((8, HV, D), float("nan"), dtype=torch.bfloat16, device=dev)
    assert gdn_fused.fused_decode(layer, mixed, b, a, conv, ssm, idx, out)
    live = idx >= 0
    _close(out[live], ref[live])
    assert torch.equal(out[~live], torch.zeros_like(out[~live]))
    assert torch.equal(conv, conv_ref)
    _state_close(ssm, ssm_ref)


@gpu
def test_fused_decode_declines_without_the_row_layout(flags):
    dev = "cuda"
    layer = _layer(dev)
    mixed, _, b, a = _rows(4, dev)
    conv, ssm = _pools(4, dev)
    idx = torch.arange(4, dtype=torch.int32, device=dev)
    out = torch.empty(4, HV, D, dtype=torch.bfloat16, device=dev)
    flags(fused="1")
    assert not gdn_fused.fused_decode(
        layer, mixed.contiguous(), b, a, conv, ssm, idx, out
    )
    layer.fused_qkvz_rows = False
    assert not gdn_fused.fused_decode(layer, mixed, b, a, conv, ssm, idx, out)


@gpu
@pytest.mark.parametrize("draft", [2, 4])
def test_fused_verify_matches_stepwise_atom_decode(flags, draft):
    dev = "cuda"
    layer = _layer(dev)
    bs = 4
    mixed, _, b, a = _rows(bs * draft, dev)
    idx = torch.tensor([5, -1, 2, 8], dtype=torch.int32, device=dev)
    conv0, ssm0 = _pools(10, dev)

    # Reference: one decode step per draft token on copies of the live states.
    conv_ref, ssm_ref = conv0.clone(), ssm0.clone()
    ref_out = torch.zeros(bs, draft, HV, D, dtype=torch.bfloat16, device=dev)
    ref_states = torch.zeros(bs, draft, HV, D, D, device=dev)
    ref_windows = torch.zeros(bs, draft, C, 3, dtype=torch.bfloat16, device=dev)

    def view(t):
        return t.view(bs, draft, -1)

    for t in range(draft):
        out_t = _decode_ref(
            layer,
            view(mixed)[:, t],
            view(b)[:, t],
            view(a)[:, t],
            conv_ref,
            ssm_ref,
            idx,
        )
        ref_out[:, t] = out_t
        live = idx >= 0
        ref_states[live, t] = ssm_ref[idx[live].long()]
        ref_windows[live, t] = conv_ref[idx[live].long()]

    flags(fused="1")
    conv, ssm = conv0.clone(), ssm0.clone()
    states = torch.zeros(bs, draft, HV, D, D, device=dev)
    # SGLang's deduplicated conv window: one [C, draft + 2] history per row,
    # step t reading taps t..t+2.
    phys = torch.zeros(bs, C, draft + 2, dtype=torch.bfloat16, device=dev)
    windows = phys.as_strided((bs, draft, C, 3), (C * (draft + 2), 1, draft + 2, 1))
    out = torch.full(
        (bs * draft, HV, D), float("nan"), dtype=torch.bfloat16, device=dev
    )
    rows = torch.arange(bs, dtype=torch.int32, device=dev)
    assert gdn_fused.fused_verify(
        layer, mixed, b, a, conv, ssm, idx, states, rows, windows, draft, out
    )
    assert torch.equal(ssm, ssm0)  # the SSM state is only read
    live = idx >= 0
    # The conv state is shifted by the draft tokens, as T decode steps would;
    # pad and unused slots are untouched.
    slots = idx[live].long()
    assert torch.equal(conv[slots], conv_ref[slots])
    others = torch.ones(conv.shape[0], dtype=torch.bool, device=dev)
    others[slots] = False
    assert torch.equal(conv[others], conv0[others])
    out = out.view(bs, draft, HV, D)
    _close(out[live], ref_out[live])
    assert torch.equal(out[~live], torch.zeros_like(out[~live]))
    _state_close(states[live], ref_states[live])
    assert torch.equal(windows[live], ref_windows[live])
