FROM python:3.12-slim AS data
WORKDIR /service
COPY checkpoint3-laya-repro.tar.gz checkpoint3-laya-repro.tar.gz.sha256 ./
RUN sha256sum -c checkpoint3-laya-repro.tar.gz.sha256

FROM data AS encoder
COPY fetch_laya.py .
RUN python fetch_laya.py

FROM python:3.12-slim AS base
WORKDIR /service
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
RUN pip install --no-cache-dir --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

FROM base AS train
COPY --from=data /service/checkpoint3-laya-repro.tar.gz .
COPY train.py .
RUN python train.py

FROM base AS runtime
COPY --from=encoder /service/laya ./laya
COPY --from=train /service/*.joblib ./
COPY app/ ./app/
COPY alembic.ini ./
COPY migrations/ ./migrations/
RUN useradd --create-home --uid 10001 service
USER service
EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]

FROM base AS checks
COPY requirements-dev.txt .
RUN pip install --no-cache-dir -r requirements-dev.txt
COPY --from=runtime /service/ ./
COPY tests/ ./tests/
COPY train.py fetch_laya.py pyproject.toml ./
RUN useradd --create-home --uid 10001 service
ENV RUFF_CACHE_DIR=/tmp/ruff MYPY_CACHE_DIR=/tmp/mypy
USER service
CMD ["sh", "-c", "ruff check . && mypy && pytest -q -p no:cacheprovider"]

FROM runtime AS api
