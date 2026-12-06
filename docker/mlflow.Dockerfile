# Step 6.2: MLflow tracking server + model registry for the stack.
# Same MLflow version as the client libraries (pinned in requirements.txt): a server
# and client of different versions can disagree on the registry format.

FROM python:3.11-slim
WORKDIR /build
COPY requirements.txt .
RUN sed -i '/^pywin32==/d' requirements.txt \
    && pip install --no-cache-dir -c requirements.txt mlflow \
    && rm requirements.txt \
    && useradd --create-home --uid 10001 mlflow \
    && mkdir -p /mlflow && chown mlflow /mlflow

USER mlflow
WORKDIR /mlflow
EXPOSE 5000

# MLflow 3 starts a background job system by default (~10 extra Python processes,
# ~2 GB RAM measured) for its GenAI evaluation features. A model registry needs none of it.
ENV MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health', timeout=4)"

# Registry metadata in SQLite and model files on the /mlflow volume. --serve-artifacts
# makes clients upload/download model files THROUGH the server (http), so the API
# container needs no shared disk with it.
# --allowed-hosts: MLflow 3 rejects Host headers it does not know (DNS-rebinding
# protection); "mlflow:5000" is how other containers address it, and "127.0.0.1:*"
# allows publishing a model through an SSH tunnel on any local port (docs/deployment.md).
# One worker: the registry is only called at API startup and when publishing a model.
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", "--workers", "1", \
     "--backend-store-uri", "sqlite:////mlflow/mlflow.db", \
     "--artifacts-destination", "/mlflow/artifacts", "--serve-artifacts", \
     "--allowed-hosts", "mlflow,mlflow:5000,localhost,localhost:*,127.0.0.1,127.0.0.1:*"]
