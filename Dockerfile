# CUDA training image for sort-by-LM (PyTorch + project scripts).
# Requires NVIDIA Container Toolkit on the remote GPU host.
#
# Remote build (recommended — no repo copy on the GPU machine):
#   REMOTE=ssh://user@gpu-host ./scripts/remote-gpu.sh setup
#   ./scripts/remote-gpu.sh build
#
# Local build (only if Docker runs on the same machine as the GPU):
#   docker build -t myllm:cuda .

FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

COPY pyproject.toml .
COPY lm.py device.py cli.py timing.py profiler.py sort_data.py sort_eval.py checkpoint.py train_sort.py eval_sort.py infer_sort.py bench_step.py ./

RUN pip install --upgrade pip setuptools \
    && pip install .

ENTRYPOINT ["train-sort"]
CMD ["--help"]
