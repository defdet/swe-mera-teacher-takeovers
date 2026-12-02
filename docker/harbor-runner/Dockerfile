# Harbor 0.21.0 runner. Harbor launches the task containers through the host's
# docker socket, which remote/harbor mounts; see that script for the run flags.
FROM docker:29.8.1-cli AS dockercli

FROM python:3.12.12-slim-bookworm
COPY --from=dockercli /usr/local/bin/docker /usr/local/bin/docker
COPY --from=dockercli /usr/local/libexec/docker/cli-plugins /usr/local/libexec/docker/cli-plugins

RUN apt-get update \
 && apt-get install -y --no-install-recommends git zip curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /opt/harbor/requirements.txt
RUN pip install --no-cache-dir -r /opt/harbor/requirements.txt \
 && harbor --version

# Runs as the host uid without a passwd entry; give it a writable HOME.
ENV HOME=/tmp/home PYTHONUNBUFFERED=1
RUN mkdir -m 1777 /tmp/home
