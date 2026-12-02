# CPU-only image for datagen/ (SWE-MERA task collection stages 1-4): GitHub API client + git for the
# optional `spotcheck --git`. Runs as the host uid; see the repository README for invocation.
FROM python:3.12.12-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir requests==2.32.5 pytest==8.4.2

# Runs as the host uid without a passwd entry; give it a writable HOME.
ENV HOME=/tmp/home PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN mkdir -m 1777 /tmp/home
