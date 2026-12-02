# Inference and competition packaging

`custom_agent/react_bash_agent.py` implements the competition import path. `scripts/package-submission.sh LABEL VARIANT [ADAPTER_DIR] [MTP_SAFETENSORS]` selects the matching Dockerfile and YAML, stages the harness modules, and verifies that the default uses wall time. For the original organizer runner and tool gate, use the public challenge checkout under `external/SWE-MERA-CHALLENGE/example_stage2`. Its runner and task data are obtained from that project.

The packaged Blackwell recipe (`step121-hf-lora-blackwell`) uses one tensor-parallel rank per inference replica, a 262,144-token context, the packed mixed checkpoint, and an explicit LoRA adapter. The optional MTP checkpoint is installed by `inference/apply_mtp.py`; the recipe checks the split file's SHA-256 before applying it. Inspect the Dockerfile to set the data-parallel replica count for your GPU allocation. Use calibrated FP8 KV only with a compatible model export and runtime, following [the KV calibration instructions](../evaluation/kv/README.md).

For Hub-based recipes, place `checkpoint.json` in the staged inference directory. It contains `repo`, `revision` (the immutable Hub commit) and `files` (a mapping of checkpoint-relative filenames to SHA-256 digests). The build downloads and verifies only the declared files. Use a Docker BuildKit secret for access to a private model. The token stays outside the build context and ZIP.

~~~bash
docker build --secret id=hf_token,env=HF_TOKEN -t swemera-policy ./inference
~~~

The `step121` variant expects split local model weights under `model_parts/`. `scripts/validate-step121-submission.py` verifies reconstructed weight digests and ZIP file sizes for that layout. Model files, adapter weights, MTP weights and API credentials are supplied by the operator.
