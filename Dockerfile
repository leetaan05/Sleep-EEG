# syntax=docker/dockerfile:1
FROM node:22-bookworm-slim@sha256:4b150b48b4116e2a22f2c39cc27025fbf4f153e2078fd3b14d159fdb5c7279da AS frontend
WORKDIR /src
COPY package.json package-lock.json ./
RUN npm ci
COPY tsconfig.json vite.config.ts ./
COPY frontend/index.html ./frontend/index.html
COPY frontend/src ./frontend/src
COPY frontend/public ./frontend/public
RUN npm run build

FROM python:3.12-slim-bookworm@sha256:e697c81897302a4c4333bade000d98038fbb21eb064f8ee1fd42d02ebcd9d337 AS dependencies
WORKDIR /build
COPY requirements.txt ./
RUN python -m pip wheel --no-cache-dir --wheel-dir /wheels -r requirements.txt

FROM python:3.12-slim-bookworm@sha256:e697c81897302a4c4333bade000d98038fbb21eb064f8ee1fd42d02ebcd9d337 AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080
WORKDIR /app
COPY requirements.txt ./
RUN --mount=type=bind,from=dependencies,source=/wheels,target=/wheels \
    python -m pip install --no-cache-dir --no-index --find-links=/wheels -r requirements.txt \
    && groupadd --gid 10001 sleepcare \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin sleepcare
COPY backend/__init__.py backend/app.py backend/catalog.py backend/inference.py backend/dinov3_onnx.py backend/web.py backend/server.py ./backend/
COPY backend/models/slarda-subject.onnx backend/models/source-subject.onnx backend/models/sleep-cnn-source.onnx ./backend/models/
COPY backend/models/slarda-subject-metadata.json backend/models/source-subject-metadata.json backend/models/metadata.json ./backend/models/
COPY tools/container_manifest.py ./tools/container_manifest.py
COPY --from=frontend /src/dist ./dist
ARG GIT_SHA=unknown
ARG APP_VERSION=1.0.0
LABEL org.opencontainers.image.title="SleepCare" \
      org.opencontainers.image.source="https://github.com/leetaan05/Sleep-EEG" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      org.opencontainers.image.version="${APP_VERSION}"
RUN python -m tools.container_manifest --git-sha "${GIT_SHA}" --output release-manifest.json
USER 10001:10001
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8080')+'/api/health',timeout=8).close()"
CMD ["python", "-m", "backend.server"]
