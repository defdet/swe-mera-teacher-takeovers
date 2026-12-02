# Orchestrator for datagen stages 5-8 (env build, E2E, emit, Harbor gate): python + git + docker CLI (talks to the
# host daemon through the mounted socket, see the repository README) + Harbor 0.21.0 (the evaluator's version) +
# pytest. CPU only. Runs as the host uid without a passwd entry, hence the writable HOME.
FROM docker:29.8.1-cli AS dockercli

FROM python:3.12.12-slim-bookworm
COPY --from=dockercli /usr/local/bin/docker /usr/local/bin/docker
COPY --from=dockercli /usr/local/libexec/docker/cli-plugins /usr/local/libexec/docker/cli-plugins

RUN apt-get update \
 && apt-get install -y --no-install-recommends git zip curl ca-certificates zstd patch \
 && rm -rf /var/lib/apt/lists/*

COPY requirements-harbor.txt /opt/harbor/requirements.txt
RUN pip install --no-cache-dir -r /opt/harbor/requirements.txt pytest==8.4.2 \
 && harbor --version

ENV HOME=/tmp/home PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 GIT_TERMINAL_PROMPT=0
RUN mkdir -m 1777 /tmp/home
