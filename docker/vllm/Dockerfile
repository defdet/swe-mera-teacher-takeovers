# Official vLLM image minus the CUDA forward-compat libcuda.
# The official images register /usr/local/cuda-*/compat with ldconfig; forward compatibility
# only works on datacenter GPUs, so on our GeForce/RTX cards CUDA init fails with
# "Error 803: unsupported display driver / cuda driver combination". The hosts' driver
# (580, CUDA 13.0) runs the image's CUDA natively, so the compat libs are not needed.
ARG VLLM_TAG=v0.31.0
FROM vllm/vllm-openai:${VLLM_TAG}
RUN grep -l compat /etc/ld.so.conf.d/* | xargs -r rm -f && ldconfig
