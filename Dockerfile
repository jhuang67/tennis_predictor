# ---- base: Python + our package (shared by the trainer and the server) ----
FROM python:3.13-slim AS base
# libgomp1 = the OpenMP runtime LightGBM needs on Linux
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir ".[lightgbm]"

# ---- trainer: download the pinned data and build the model artifacts ----
# Training inside the image guarantees the server loads the model with the exact
# same library versions that created it (pickled models break across versions).
FROM base AS trainer
ARG BACKEND=lightgbm
RUN tennis-predictor download \
    && tennis-predictor build --backend ${BACKEND} --out /app/artifacts

# ---- server: small runtime image with only the code and the artifacts ----
FROM base AS server
COPY --from=trainer /app/artifacts /app/artifacts
ENV TP_ARTIFACT_DIR=/app/artifacts
RUN useradd --create-home appuser
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "tennis_predictor.api:app", "--host", "0.0.0.0", "--port", "8000"]
