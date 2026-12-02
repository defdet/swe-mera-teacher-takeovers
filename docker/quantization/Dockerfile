# Keep the known local Turing-compatible torch/runtime, add the pinned quantizer.
FROM swemera/grpo-trainer:fla0.6.0
ARG MODELOPT_VERSION=0.48.0
RUN pip install --no-cache-dir "nvidia-modelopt[torch]==${MODELOPT_VERSION}" \
    && python3 -c "import importlib.metadata; print(importlib.metadata.version('nvidia-modelopt'))"
ENTRYPOINT []
WORKDIR /swe-mera
