ARG BASE_IMAGE=rocm/atom-dev@sha256:3072d3acc56203c8f2d22029f982a03cc58ce21a29267400e6b0d0e34e896184
FROM ${BASE_IMAGE}

# Standalone concurrency (pressure) client; add its missing packages without
# resolving or upgrading the base image's serving runtime dependencies.
RUN python3 -m pip install --no-deps --no-cache-dir \
    aliyun-python-sdk-core==2.16.1 aliyun-python-sdk-kms==2.16.5 \
    crcmod==1.7 jmespath==1.1.0 oss2==2.19.1 pycryptodome==4.2.0

ENV AITER_USE_SYSTEM_TRITON=1 GPU_ARCHS=gfx942 PYTORCH_ROCM_ARCH=gfx942 PYTHONPATH=""

# The mori of the SGLang Qwen4 CI (apinge/sglang qwen4_v0.5.21 evaluation/Dockerfile.ci
# and its srt_hip extras), in place of the base image's unpinned amd-mori-nightly. It
# runs the sequence-parallel collectives over SDMA; its build needs the ibverbs headers.
ARG MORI_REF=addc8bb63540d669540d66ece35a04578da970a8
RUN apt-get update && apt-get install -y --no-install-recommends libibverbs-dev && \
    rm -rf /var/lib/apt/lists/* && \
    python3 -m pip uninstall -y amd-mori-nightly && \
    MORI_GPU_ARCHS=gfx942 python3 -m pip install --no-deps --no-cache-dir \
      "amd_mori @ git+https://github.com/apinge/mori.git@${MORI_REF}"

# CI resolves companion branches once per run; build from the pinned revisions.
ARG AITER_REF=qwen_atom_sglang_1216
RUN rm -rf /app/aiter-test && git init /app/aiter-test && \
    git -C /app/aiter-test remote add origin https://github.com/apinge/aiter.git && \
    git -C /app/aiter-test fetch --depth=1 origin "$AITER_REF" && \
    git -C /app/aiter-test checkout --detach FETCH_HEAD && \
    git -C /app/aiter-test submodule update --init --recursive
ARG CLIENT_SHA=e41e8cf0a07b9e2759806ce9f6a060ef50abe656
RUN git init /ci/client && \
    git -C /ci/client remote add origin https://github.com/apinge/sglang.git && \
    git -C /ci/client fetch --depth=1 origin "$CLIENT_SHA" && \
    git -C /ci/client checkout --detach FETCH_HEAD

ARG ATOM_SOURCE=candidate
RUN rm -rf /app/ATOM
COPY ${ATOM_SOURCE} /app/ATOM
# Keep the current CI recipes when testing an older candidate revision.
COPY .github/qwen4_ci /ci/qwen4_ci
RUN python3 /ci/qwen4_ci/qwen4_ci.py install
WORKDIR /ci/qwen4_ci
ENTRYPOINT []
CMD ["python3", "qwen4_ci.py", "--output", "/results"]
