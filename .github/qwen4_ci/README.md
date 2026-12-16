# Qwen3.8 ATOM MI308X CI

The Qwen3.8 cases of apinge/sglang's Qwen4 CI
([`qwen4_v0.5.21` `.github/workflows/qwen4-ci.yml`](https://github.com/apinge/sglang/blob/qwen4_v0.5.21/.github/workflows/qwen4-ci.yml)),
served by SGLang with the ATOM model backend (`SGLANG_PLUGINS=atom_sglang`) instead of
SGLang's native Qwen4 model. Workflow: [`../workflows/qwen4-atom-ci.yml`](../workflows/qwen4-atom-ci.yml).

## Cases

| Case | Launch | GSM8K reference / minimum |
|---|---|---:|
| `Qwen3.8-Flash-TP2-Base` | `launch_atom_sglang_qwen4_tp2.sh`, `MTP=0` | 98.0% / 191 of 200 |
| `Qwen3.8-Flash-TP2-MTP` | `launch_atom_sglang_qwen4_tp2.sh`, `MTP=1` (EAGLE, 3 steps, 4 draft tokens) | 98.0% / 191 of 200 |

References were measured through ATOM on MI308X (Base 196/200; MTP 191/200 and 196/200).
The SGLang native-model CI uses 98.0% and 98.5%.

Each case starts one server on two idle MI308X GPUs and, as in the SGLang CI, runs:

1. `run_qwen4_pure_text_bench.sh` — random 12000-in / 350-out, 128 prompts, concurrency 1.
   All requests must complete with exactly 350 tokens; MTP must report an accept length.
   Performance numbers are advisory.
2. `run_gsm8k.sh` — 200 examples, 5-shot chat; fails on a relative drop of more than 3%
   from the case's reference.
3. `run_multimodal_test.sh` — one image request; needs a non-empty assistant answer and reported image tokens.
4. Server-log checks proving the ATOM path ran: the ATOM `Qwen4Exp` external model,
   FlyDSL GDN prefill, the SP SDMA (mori) collectives, the ATOM MTP draft for the MTP case,
   and the AITER gfx942 GDN kernels the launch script enables (below).

### AITER gfx942 GDN kernels

The launch script turns on three opt-in ATOM switches (`atom/model_ops/fla_ops/gdn_fused.py`)
for the AITER kernels of ROCm/aiter #8804, #8791 and #8792:

| Switch (launch default) | Kernel | Required log line |
|---|---|---|
| `ATOM_GDN_PREFILL_FRONT=1` | FlyDSL prefill front: conv + split + q/k L2 norm in one launch | `GDN prefill front (...): using AITER` (both cases) |
| `ATOM_GDN_CHUNK_O=aiter` | AITER `chunk_fwd_o_opt_vk` with its 80-CU Qwen3.8 tile | `prefill chunk_o: using AITER chunk_fwd_o_opt_vk (..., published tile: BK...` (both cases) |
| `ATOM_GDN_FUSED_DECODE=1` | fused decode / chain MTP verify (conv update, gating, L2 norm, recurrence) | `GDN decode (fused ...)` (Base), `GDN MTP verify (fused ...)` (MTP) |

The fused MTP verify runs on the batched verify path, so the MTP case also sets
`ATOM_ENABLE_REPLAYSSM=0`; on MI308X it measured faster than the ReplaySSM ring for this
workload. Override any switch in the environment to compare with the previous path.

These kernels are in `apinge/aiter` only once the port of the three PRs lands on
`qwen_atom_sglang_1216`; with an AITER that lacks them, ATOM keeps its previous path (one
warning) and the log checks above fail the case. To test before that, dispatch the workflow
with `aiter_ref: refs/pull/<N>/head`, where `<N>` is the port's PR against `apinge/aiter`.

The daily schedule (or the `pressure` dispatch input) replaces steps 1-2 with the
concurrency pressure client (`benchmark_example-20261013-363695ea/concurrency`,
concurrency 1-32) and also fails on any error or GPU fault in the final server log.

PRs from forks run the GPU cases only with the `run-qwen38-ci` label.

## Runner prerequisites

Same self-hosted runner and repository variables as the SGLang Qwen4 CI:

| Variable | Default | Use |
|---|---|---|
| `QWEN4_RUNNER_LABELS` | `["self-hosted"]` | MI308X runner labels |
| `QWEN4_MODELS_ROOT` | `/raid/models` | mounted read-only as `/models` |
| `QWEN4_WORK_ROOT` | `/tmp` | results and Docker config |
| `QWEN38_ATOM_BASE_IMAGE` | `rocm/atom-dev@sha256:3072d3ac…` | base image; must already be in the runner's Docker cache |

`/models` must contain `Qwen3.8-Flash-Next-PTPC-FP8-PLE-BF16`, `benchmark_datasets/`
(GSM8K and ShareGPT, checked by SHA-256) and, for the daily run,
`benchmark_example-20261013-363695ea/`. Both CIs take `/tmp/qwen4-mi308x.lock`, so they
never share GPUs.

The image build replaces the base image's `/app/ATOM` with the candidate and
`/app/aiter-test` with the pinned `apinge/aiter` ref (default `qwen_atom_sglang_1216`),
keeps the base image's SGLang, and fails if any other installed package changes. It
replaces the base image's `amd-mori-nightly` with the mori the SGLang Qwen4 CI pins,
`apinge/mori@addc8bb` (Dockerfile `MORI_REF`), built for gfx942.

## Running locally

Inside a container built from the base image, with `/models` mounted:

```bash
git clone https://github.com/apinge/sglang.git /tmp/client
git -C /tmp/client checkout --detach e41e8cf0a07b9e2759806ce9f6a060ef50abe656
python3 .github/qwen4_ci/qwen4_ci.py --output /tmp/qwen38-results \
  --client-root /tmp/client --gpus 0,1,2,3 [--case Qwen3.8-Flash-TP2-MTP] [--smoke]
python3 -m pytest .github/qwen4_ci/test_qwen4_ci.py -q   # driver unit tests, CPU only
```
