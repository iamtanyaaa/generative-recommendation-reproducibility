# Official Python on Debian 12; the digest pins the base image.
FROM python:3.11-slim-bookworm@sha256:8a00ecb83ed9d0864dfd102a1bdb2067fda907ceb30bb86d09da9ee558b19590 AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PIP_CONFIG_FILE=/dev/null PIP_INDEX_URL=https://pypi.org/simple \
    PIP_EXTRA_INDEX_URL="" PIP_DISABLE_PIP_VERSION_CHECK=1
# Triton compiles CUDA driver helpers when GPU training starts.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git libgomp1 build-essential \
    && rm -rf /var/lib/apt/lists/*

# Keep Poetry in a separate build-stage environment.
FROM base AS build
RUN python -m venv /opt/poetry \
    && /opt/poetry/bin/pip install --no-cache-dir poetry==1.8.3 \
    && python -m venv /opt/venv
ENV VIRTUAL_ENV=/opt/venv PATH="/opt/venv/bin:$PATH" POETRY_VIRTUALENVS_CREATE=false
WORKDIR /opt/sidrec
COPY pyproject.toml poetry.lock README.md LICENSES.md ./
RUN /opt/poetry/bin/poetry check --lock \
    && /opt/poetry/bin/poetry install --only main --no-root --no-interaction --no-ansi \
    && rm -rf /root/.cache
COPY src/ src/
COPY requirements/analysis.txt requirements/analysis.txt
COPY reproduced/ reproduced/
COPY benchmark/ benchmark/
COPY configs/ configs/
COPY docker/smoke.py docker/smoke.py
RUN /opt/poetry/bin/poetry install --only-root --no-interaction --no-ansi \
    && python -m pip check && python docker/smoke.py

FROM base AS runtime
ENV VIRTUAL_ENV=/opt/venv PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/cache/huggingface XDG_CACHE_HOME=/cache TRITON_CACHE_DIR=/cache/triton \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
WORKDIR /opt/sidrec
COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/sidrec /opt/sidrec
RUN groupadd --gid 10001 researcher \
    && useradd --uid 10001 --gid 10001 --create-home researcher \
    && mkdir /work /cache && chown researcher:researcher /work /cache
USER researcher
# Open a shell by default; pass an explicit Python command for batch runs.
CMD ["bash"]
