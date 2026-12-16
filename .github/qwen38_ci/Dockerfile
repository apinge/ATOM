ARG BASE_IMAGE=rocm/atom-dev@sha256:3072d3acc56203c8f2d22029f982a03cc58ce21a29267400e6b0d0e34e896184
FROM ${BASE_IMAGE}

# Standalone concurrency (pressure) client; add its missing packages without
# resolving or upgrading the base image's serving runtime dependencies.
RUN python3 -m pip install --no-deps --no-cache-dir \
    aliyun-python-sdk-core==2.16.1 aliyun-python-sdk-kms==2.16.5 \
    crcmod==1.7 jmespath==1.1.0 oss2==2.19.1 pycryptodome==4.2.0

ENV AITER_USE_SYSTEM_TRITON=1 GPU_ARCHS=gfx942 PYTORCH_ROCM_ARCH=gfx942 PYTHONPATH=""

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
COPY .github/qwen38_ci /ci/qwen38_ci
RUN python3 /ci/qwen38_ci/qwen38_ci.py install
WORKDIR /ci/qwen38_ci
ENTRYPOINT []
CMD ["python3", "qwen38_ci.py", "--output", "/results"]
