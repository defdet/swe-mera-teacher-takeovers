# Our vLLM image (docker/vllm) with Triton attention launch parameters tunable via env vars,
# for benchmarking on Turing. Not for the competition: organizers serve with their own vLLM.
ARG VLLM_TAG=v0.31.0
FROM swemera/vllm-openai:${VLLM_TAG}
COPY patch_triton_attn.py /tmp/patch_triton_attn.py
RUN python3 /tmp/patch_triton_attn.py "$(python3 -c 'import os, vllm; print(os.path.dirname(vllm.__file__))')" \
    && rm /tmp/patch_triton_attn.py
