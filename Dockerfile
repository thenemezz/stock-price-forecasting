FROM python:3.12-slim AS base
WORKDIR /service
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

FROM base AS train
COPY train.py checkpoint3-laya-repro.tar.gz checkpoint3-laya-repro.tar.gz.sha256 ./
RUN sha256sum -c checkpoint3-laya-repro.tar.gz.sha256 && python train.py

FROM base
COPY --from=train /service/model.joblib .
COPY app/ ./app/
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
