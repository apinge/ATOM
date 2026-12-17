"""Opt-in AITER gfx942 GDN kernels for Qwen3.8.

Binds three AITER ops to ATOM's GDN layer (``atom/model_ops/attention_gdn.py``)
and the SGLang plugin's target verify:

- ``ATOM_GDN_PREFILL_FRONT=1``: ``flydsl_gdn_prefill_front`` runs the prefill
  causal conv1d + SiLU, the q/k/v split and the q/k L2 norm in one launch
  (ROCm/aiter#8804); the chunked delta rule then skips its own L2 norm.
- ``ATOM_GDN_CHUNK_O=aiter``: the FlyDSL prefill's chunk_o runs AITER's
  ``chunk_fwd_o_opt_vk``, which carries the 80-CU gfx942 tile for the Qwen3.8
  shapes (ROCm/aiter#8791), instead of ATOM's autotuned ``chunk_fwd_o``.
- ``ATOM_GDN_FUSED_DECODE=1``: decode and chain MTP verify run
  ``fused_qkvzba_conv1d_gated_delta_rule_{decode,verify}_flydsl``: conv update,
  gating, q/k L2 norm and recurrence in one launch (ROCm/aiter#8792).

Every op runs only where AITER's own probe accepts the tensors; otherwise the
caller keeps its current path. An enabled flag needs an AITER with the op: a
missing op raises instead of silently keeping the old path. The fused
decode/verify kernels read the full ``[q|k|v|z]`` in_proj row and the ``[b|a]``
row; ``flat_rows`` recovers them from the ``mixed_qkv`` / ``b`` / ``a`` views the
model passes, for layers that declare that layout (``fused_qkvz_rows``).

The flags are read once per process. Only the SGLang plugin reaches the kernels:
native ATOM and RTP-LLM read the prefill conv state from a separate slot table
and decode from a separate read buffer, which both paths decline.
"""

from __future__ import annotations

import functools
import importlib
import logging

import torch

from atom.utils import envs

logger = logging.getLogger(__name__)

QKVZ_LAYOUT = "flat"


@functools.cache
def _aiter_op(module: str, name: str):
    """An AITER callable; None without HIP. Called only behind an enabled flag,
    so an AITER without the op raises here."""
    if torch.version.hip is None:
        return None
    return getattr(importlib.import_module(module), name)


@functools.cache
def _log_once(message: str) -> None:
    logger.info(message)


@functools.cache
def prefill_front_enabled() -> bool:
    return bool(envs.ATOM_GDN_PREFILL_FRONT)


@functools.cache
def fused_decode_enabled() -> bool:
    return bool(envs.ATOM_GDN_FUSED_DECODE)


@functools.cache
def chunk_o_backend() -> str:
    value = envs.ATOM_GDN_CHUNK_O
    if value not in ("atom", "aiter"):
        raise ValueError(f"Invalid ATOM_GDN_CHUNK_O: {value!r} (atom or aiter)")
    return value


def _describe(**tensors) -> str:
    return ", ".join(
        f"{n}={tuple(t.shape)}/{tuple(t.stride())}/{t.dtype}"
        for n, t in tensors.items()
        if isinstance(t, torch.Tensor)
    )


# --------------------------------------------------------------------------
# Prefill front (ROCm/aiter#8804)


def build_prefill_front_metadata(lengths, query_start_loc):
    """The batch's causal-conv prefill metadata with the front's 128-token grid.

    Built once per scheduler step from host lengths and shared by every layer;
    without it the op copies the sequence lengths to the host in every layer.
    """
    build = _aiter_op(
        "aiter.ops.prefill_batch_metadata", "build_causal_conv_prefill_metadata"
    )
    if build is None or not prefill_front_enabled():
        return None
    return build(
        [int(n) for n in lengths], query_start_loc=query_start_loc, block_sizes=(128,)
    )


def prefill_front(
    mixed_qkv: torch.Tensor,
    conv_weights: torch.Tensor,
    conv_state: torch.Tensor,
    cache_indices: torch.Tensor,
    cache_indices_in: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    query_start_loc: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    metadata=None,
):
    """q, k (L2-normalised) ``[1, T, H, 128]`` and v ``[1, T, HV, 128]``, with the
    conv state updated in place; or None to keep the conv + split + L2 norm path.

    ``mixed_qkv`` is ``[T, conv_dim]`` (a view of the in_proj rows is fine: the op
    reads the first conv_dim channels of each row).
    """
    if not prefill_front_enabled():
        return None
    op = _aiter_op("aiter.ops.flydsl.gdn_prefill", "flydsl_gdn_prefill_front")
    supported = _aiter_op("aiter.ops.flydsl.gdn_prefill", "gdn_prefill_front_supported")
    if op is None or supported is None:
        return None
    # The op reads each sequence's state from its source slot and writes the
    # final state to its destination. ATOM passes separate tables only for a
    # resumed checkpoint; keep those on the current path (it never wrote a
    # destination that is another sequence's source in one launch).
    if cache_indices_in is not None and cache_indices_in is not cache_indices:
        _log_once("GDN prefill front: separate read/write slots; keeping conv + split")
        return None
    if not supported(
        mixed_qkv,
        conv_weights,
        conv_state,
        num_k_heads,
        num_v_heads,
        qkvz_layout=QKVZ_LAYOUT,
    ):
        _log_once(
            "GDN prefill front: unsupported by AITER, keeping conv + split ("
            + _describe(
                mixed_qkv=mixed_qkv, conv_weights=conv_weights, conv_state=conv_state
            )
            + f", heads={num_k_heads}/{num_v_heads})"
        )
        return None
    _log_once(
        "Qwen4Exp GDN prefill front (conv + split + q/k L2 norm): using AITER FlyDSL"
    )
    return op(
        mixed_qkv,
        conv_weights,
        conv_state,
        cache_indices,
        has_initial_state,
        query_start_loc,
        num_k_heads,
        num_v_heads,
        metadata,
        qkvz_layout=QKVZ_LAYOUT,
    )


# --------------------------------------------------------------------------
# chunk_o (ROCm/aiter#8791)


def chunk_o(q, k, v, h, g, cu_seqlens, prefill_metadata):
    """AITER ``chunk_fwd_o_opt_vk`` output ``[1, T, H, V]``, or None for ATOM's
    ``chunk_fwd_o``. Inputs are the FlyDSL prefill's: head-major ``v``
    ``[1, H, T, V]``, VK ``h`` ``[1, NT, H, V, K]`` and a log2 cumulative gate."""
    if chunk_o_backend() != "aiter":
        return None
    module = "aiter.ops.triton._triton_kernels.gated_delta_net.prefill.chunk_o"
    op = _aiter_op(module, "chunk_fwd_o_opt_vk")
    if op is None:
        return None
    B, T, Hg, _ = q.shape
    H, V = v.shape[1], v.shape[-1]
    o = torch.empty((B, T, H, V), dtype=v.dtype, device=v.device)
    op(
        q,
        k,
        v,
        o,
        h,
        g=g,
        cu_seqlens=cu_seqlens,
        chunk_size=64,
        use_exp2=True,
        prefill_metadata=prefill_metadata,
    )
    _log_once(
        f"Qwen4Exp GDN prefill chunk_o: using AITER chunk_fwd_o_opt_vk (H={H}, Hg={Hg})"
    )
    return o


# --------------------------------------------------------------------------
# Fused decode / verify (ROCm/aiter#8792)


def flat_rows(
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    value_dim: int,
):
    """The ``[q|k|v|z]`` and ``[b|a]`` row views behind ``mixed_qkv``, ``b`` and
    ``a``, or None when they are not views of such rows.

    The caller guarantees the model layout (z follows v in each in_proj row);
    this checks what the tensors themselves show: unit-stride rows wide enough
    for z, ``a`` right after ``b`` with the same pitch, and storage that holds
    every element of both views. Only host metadata is read (graph-safe).
    """
    if mixed_qkv.dim() != 2 or b.dim() != 2 or b.shape != a.shape:
        return None
    rows, conv_dim = mixed_qkv.shape
    hv = b.shape[1]
    width = conv_dim + value_dim
    if (
        rows == 0
        or a.shape[0] != rows
        or mixed_qkv.stride(-1) != 1
        or b.stride(-1) != 1
        or a.stride(-1) != 1
        or (rows > 1 and mixed_qkv.stride(0) < width)
        or a.stride(0) != b.stride(0)
        or (rows > 1 and b.stride(0) < 2 * hv)
        or a.dtype != b.dtype
        or a.data_ptr() != b.data_ptr() + hv * b.element_size()
        or a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr()
    ):
        return None

    def fits(t: torch.Tensor, cols: int) -> bool:
        last = t.storage_offset() + (rows - 1) * t.stride(0) + cols
        return last * t.element_size() <= t.untyped_storage().nbytes()

    if not fits(mixed_qkv, width) or not fits(b, 2 * hv):
        return None
    qkvz = mixed_qkv.as_strided((rows, width), (mixed_qkv.stride(0), 1))
    ba = b.as_strided((rows, 2 * hv), (b.stride(0), 1))
    return qkvz, ba


def fp32_a_log(layer) -> torch.Tensor | None:
    """The layer's ``A_log`` as a contiguous fp32 tensor (what the fused kernels
    read), cached on the layer. Not built during CUDA graph capture, where a new
    tensor holds no value until the graph replays; the SGLang plugin builds it
    before capture. A weight reload refreshes it in place
    (``refresh_fp32_a_log``), so captured graphs read the new values."""
    a_log = layer.A_log
    if a_log.dtype == torch.float32 and a_log.is_contiguous():
        return a_log
    cached = getattr(layer, "_gdn_fused_a_log", None)
    if cached is not None and cached.device == a_log.device:
        return cached
    if a_log.is_cuda and torch.cuda.is_current_stream_capturing():
        logger.warning(
            "GDN fused kernels: fp32 A_log was not built before graph capture; "
            "this graph keeps the current path"
        )
        return None
    cached = a_log.detach().to(torch.float32).contiguous()
    layer._gdn_fused_a_log = cached
    return cached


def refresh_fp32_a_log(model: torch.nn.Module) -> None:
    """Copy reloaded ``A_log`` weights into the cached fp32 buffers."""
    for layer in model.modules():
        cached = getattr(layer, "_gdn_fused_a_log", None)
        if cached is not None:
            cached.copy_(layer.A_log.detach())


def _fused_probe(
    qkvz, ba, conv_state, conv_weights, a_log, dt_bias, ssm_vk, num_k_heads
):
    supported = _aiter_op("aiter.ops.flydsl.gdn_decode", "gdn_fused_decode_supported")
    if supported is None:
        return False
    if supported(
        qkvz,
        ba,
        conv_state,
        conv_weights,
        a_log,
        dt_bias,
        ssm_vk,
        num_k_heads,
        qkvz_layout=QKVZ_LAYOUT,
    ):
        return True
    _log_once(
        "GDN fused decode/verify: unsupported by AITER; keeping the current path ("
        + _describe(qkvz=qkvz, ba=ba, conv_state=conv_state, ssm_state=ssm_vk)
        + f", A_log={a_log.dtype}, num_k_heads={num_k_heads})"
    )
    return False


def fused_decode(
    layer,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_vk: torch.Tensor,
    state_indices: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    """One fused decode launch into ``out`` ``[B, HV, V]``; False to keep the
    conv update + FlyDSL decode path.

    ``ssm_vk`` is the physical VK pool ``[slots, HV, V, K]`` and
    ``state_indices`` the request slots, read and written in place (-1 = pad).
    """
    if not fused_decode_enabled() or not getattr(layer, "fused_qkvz_rows", False):
        return False
    op = _aiter_op(
        "aiter.ops.flydsl.gdn_decode",
        "fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl",
    )
    rows = flat_rows(mixed_qkv, b, a, layer.value_dim // layer.tp_size)
    a_log = fp32_a_log(layer)
    if op is None or rows is None or a_log is None:
        if rows is None:
            _log_once("GDN fused decode: in_proj rows are not flat [q|k|v|z]/[b|a]")
        return False
    qkvz, ba = rows
    batch = qkvz.shape[0]
    conv_weights = layer.conv1d.weight.view(layer.conv1d.weight.size(0), -1)
    num_k_heads = layer.num_k_heads // layer.tp_size
    if (
        state_indices.dtype != torch.int32
        or state_indices.dim() != 1
        or state_indices.stride(0) != 1
        or state_indices.numel() < batch
        or not out.is_contiguous()
        or out.dtype != torch.bfloat16
        or out.numel() != batch * ssm_vk.shape[1] * ssm_vk.shape[2]
        or not _fused_probe(
            qkvz,
            ba,
            conv_state,
            conv_weights,
            a_log,
            layer.dt_bias,
            ssm_vk,
            num_k_heads,
        )
    ):
        return False
    _log_once(
        "Qwen4Exp GDN decode (fused conv + gating + recurrence): using AITER FlyDSL"
    )
    op(
        qkvz,
        ba,
        conv_state,
        conv_weights,
        a_log,
        layer.dt_bias,
        ssm_vk,
        out,
        state_indices,
        num_k_heads,
        qkvz_layout=QKVZ_LAYOUT,
    )
    return True


def fused_verify(
    layer,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_vk: torch.Tensor,
    state_indices: torch.Tensor,
    intermediate_ssm_vk: torch.Tensor,
    intermediate_rows: torch.Tensor,
    intermediate_conv_window: torch.Tensor,
    num_draft_tokens: int,
    out: torch.Tensor,
) -> bool:
    """One fused chain-verify launch into ``out`` ``[B * T, HV, V]``; False to
    keep the conv update + batched recurrence path.

    The live SSM state is only read; the kernel shifts the live conv state by
    the T draft tokens in place, which SGLang's post-verify commit
    (``scatter_mamba_states_after_mtp_verify``) rewrites from the accepted
    step's window for every request it keeps. Step ``t`` of request ``i`` writes
    its state to ``intermediate_ssm_vk[intermediate_rows[i], t]`` (VK) and its
    conv window to ``intermediate_conv_window[intermediate_rows[i], t]``; a pad
    request (``state_indices < 0``) gets zero output and writes no cache.
    """
    if not fused_decode_enabled() or not getattr(layer, "fused_qkvz_rows", False):
        return False
    op = _aiter_op(
        "aiter.ops.flydsl.gdn_decode",
        "fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl",
    )
    rows = flat_rows(mixed_qkv, b, a, layer.value_dim // layer.tp_size)
    a_log = fp32_a_log(layer)
    if op is None or rows is None or a_log is None:
        if rows is None:
            _log_once("GDN fused verify: in_proj rows are not flat [q|k|v|z]/[b|a]")
        return False
    qkvz, ba = rows
    conv_weights = layer.conv1d.weight.view(layer.conv1d.weight.size(0), -1)
    num_k_heads = layer.num_k_heads // layer.tp_size
    # The probe has no draft count; its docstring caps verify at 8 draft tokens.
    if not 1 <= num_draft_tokens <= 8 or not _fused_probe(
        qkvz, ba, conv_state, conv_weights, a_log, layer.dt_bias, ssm_vk, num_k_heads
    ):
        return False
    if state_indices.dtype != torch.int32 or not state_indices.is_contiguous():
        state_indices = state_indices.to(torch.int32).contiguous()
    _log_once(
        "Qwen4Exp GDN MTP verify (fused conv + gating + recurrence): using AITER FlyDSL"
    )
    op(
        qkvz,
        ba,
        conv_state,
        conv_weights,
        a_log,
        layer.dt_bias,
        ssm_vk,
        out,
        state_indices,
        intermediate_ssm_vk,
        intermediate_rows,
        intermediate_conv_window,
        num_k_heads,
        num_draft_tokens,
        torch.empty_like(out),  # z_out: the op always writes z; ATOM reads its own
        qkvz_layout=QKVZ_LAYOUT,
    )
    return True
