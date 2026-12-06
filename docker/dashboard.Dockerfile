# Step 6.2: the dashboard image. It only needs Streamlit + an HTTP client, not the ML
# stack, so it installs just those, at the SAME pinned versions (-c requirements.txt).

FROM python:3.11-slim AS builder
WORKDIR /build
COPY requirements.txt .
RUN sed -i '/^pywin32==/d' requirements.txt \
    && pip wheel --no-cache-dir --wheel-dir /wheels -c requirements.txt \
        streamlit plotly httpx pydantic-settings pandas

FROM python:3.11-slim
RUN useradd --create-home --uid 10001 appuser
WORKDIR /app
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir --no-index /wheels/* && rm -rf /wheels

COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install --no-cache-dir --no-deps -e .

ENV PYTHONUNBUFFERED=1
USER appuser
EXPOSE 8501

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"

CMD ["streamlit", "run", "src/fraud/dashboard/Home.py", \
     "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
