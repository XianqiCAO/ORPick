# Portable ORPick Solver Execution Container (x86_64 / ARM64 Linux)
# Packages open-source solvers only: SCIP/GCG (pyscipopt), HiGHS (highspy),
# CBC (coinor-cbc), Google OR-Tools CP-SAT, and optional MiniZinc/Chuffed.
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONNOUSERSITE=1 \
    PYTHONPATH=/opt/orpick \
    OMP_NUM_THREADS=8 \
    MKL_NUM_THREADS=8 \
    OPENBLAS_NUM_THREADS=8 \
    NUMEXPR_NUM_THREADS=8 \
    ORPICK_CPU_LIMIT_POLICY=cgroup-vcpu8-v1

RUN apt-get update && apt-get install -y --no-install-recommends \
      libgomp1 \
      coinor-cbc \
      coinor-libcbc-dev \
      ca-certificates \
      curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/orpick
COPY requirements-runtime.txt /opt/orpick/
RUN python -m pip install --no-cache-dir -r /opt/orpick/requirements-runtime.txt \
    && python -m pip check

COPY orpick /opt/orpick/orpick
COPY assets /opt/orpick/assets
COPY scripts /opt/orpick/scripts
COPY configs /opt/orpick/configs

ENTRYPOINT ["python"]
