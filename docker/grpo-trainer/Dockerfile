# Trainer image for the Qwen3.8-27B-FP8 LoRA GRPO stack (grpo/): our tuned vLLM image (torch 2.13, triton 3.7.1,
# CUDA 13.0 runtime without the forward-compat libcuda, so it runs on the 2080 Ti driver) plus upstream
# flash-linear-attention's ops (chunk_gated_delta_rule forward AND backward; vLLM only vendors the forward).
# --no-deps: torch/triton/transformers stay exactly as in the base image.
ARG BASE_TAG=v0.31.0-tune
FROM swemera/vllm-openai:${BASE_TAG}
ARG FLA_VERSION=0.6.0
RUN pip install --no-cache-dir --no-deps "fla-core==${FLA_VERSION}" \
    && python3 -c "import fla, einops; from fla.ops.gated_delta_rule import chunk_gated_delta_rule; print('fla', fla.__version__)"
# vLLM image entrypoint is `vllm serve`; the trainer runs plain python3
ENTRYPOINT []
WORKDIR /swe-mera
