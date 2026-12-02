# Training a SWE-MERA coding agent with teacher takeovers

This repository accompanies *Training a SWE-MERA Coding Agent with Teacher Takeovers*. It contains the code for building multilingual issue environments, collecting teacher demonstrations, training Qwen adapters and a speculative head, and evaluating the resulting policies. The student and teacher use the same Harbor environment. The teacher takes over once and inherits the conversation and current checkout. Only successful teacher continuations contribute takeover targets.

## Qwen policies on Hugging Face

| Policy | Weights | How to load |
| --- | --- | --- |
| Supervised fine-tuning (SFT), step 121 | [SFT adapter](https://huggingface.co/Defetya/swe-mera-sft-step121-adapter) | Load on `Qwen/Qwen3.8-27B-FP8` to use the original supervised adapter. |
| SFT, merged and quantized | [Mixed NVFP4/FP8 checkpoint](https://huggingface.co/Defetya/swe-mera-step121-mixed-nvfp4-fp8) | Load directly for the SFT policy in the 54-issue comparison. This checkpoint also serves as the frozen base for both takeover rounds. |
| Teacher takeover, Round 1, step 42 | [Round 1 adapter](https://huggingface.co/Defetya/swe-mera-dagger-round1-step42-adapter) | Load this adapter on the mixed SFT checkpoint. |
| Teacher takeover, Round 2, step 11 | [Round 2 adapter](https://huggingface.co/Defetya/swe-mera-dagger-round2-step11-adapter) | Load this adapter on the same mixed SFT checkpoint. It includes the continued Round 1 weights. |

The final competition entry also used a [five-token speculative head](https://huggingface.co/Defetya/swe-mera-stage3-dagger-round2-replay10-mtp) for Round 2. The head is optional for running the policy.

## Code map

| Directory | Responsibility |
| --- | --- |
| [datagen](datagen/README.md) | GitHub issue and pull request mining, task construction, positive and negative grading controls, judging, pool admission, demonstration collection and trace checks |
| [harness](harness/swemera_agents) | Harbor agent, shell and editor tools, submission gate, time accounting, DAgger controller and provider wire-format conversion |
| [sft](sft/README.md) | Demonstration conversion, data splits, replay and takeover eligibility, SFT merge, MTP data preparation and training |
| [grpo](grpo/README.md) | PyTorch model and adapter trainer with supervised, preference and policy-gradient objectives |
| [quantization](quantization/README.md) | Mixed NVFP4/FP8 weight calibration and export, plus FP8 KV calibration hooks |
| [evaluation](evaluation/README.md) | Held-out protocol, paired results, token and time accounting, and KV validation |
| [submission](submission/README.md) | Competition agent adapter, vLLM build recipes and packaging |
| [remote](remote/README.md), [tools](tools) | Local Docker launchers, logged experiment runner, proxy, trajectory summaries and optional Vast instance lifecycle tools |

## Start locally

The launchers use Bash, Python 3.12 or newer and a local Linux Docker daemon. The task builder and CPU harness tests work without a model GPU. Training and serving require CUDA-capable GPUs and the architecture-specific dependencies in [docker](docker). Choose the GPU IDs and local paths before launching a GPU workload.

~~~bash
git clone https://github.com/MERA-Evaluation/SWE-MERA-CHALLENGE.git external/SWE-MERA-CHALLENGE
bash remote/build-images.sh runner
bash remote/build-images.sh datagen
bash remote/build-images.sh datagen-e2e

# The upstream smoke task needs its declared base image.
docker pull "$(awk '/^FROM / {print $2; exit}' \
  external/SWE-MERA-CHALLENGE/tasks/go-001/environment/Dockerfile)"
bash remote/mock-suite.sh
~~~

Run commands from the release root. The upstream checkout supplies the generic task scaffold and the public smoke task. The runner bind-mounts this checkout at its current absolute path. Put generated inputs and outputs beneath this directory, or set `SWE_ROOT` to the absolute path of a workspace laid out like this checkout. See [local runner details](remote/README.md) for optional authentication and proxy setup.

For CPU unit tests, install the dependencies from `docker/harbor-runner/requirements.txt` in a virtual environment and add `pytest`. The training tests additionally need PyTorch, Transformers, safetensors and einops. GPU and real-provider tests have their own setup requirements.

~~~bash
export PYTHONPATH="$PWD/harness:$PWD/tools:$PWD/grpo:$PWD/sft:$PWD/datagen"
python -m pytest harness/tests/test_editor.py harness/tests/test_dagger_wire.py tools/tests/test_dagger_vast.py
~~~

## Reproduce the workflow

1. **Build and admit tasks.** Mine merged GitHub issue/PR pairs, separate reference source changes from verifier changes, and generate Harbor tasks. Validate each task with its reference fix and its unchanged checkout. Apply the quality judge, solvability review and identity exclusions before freezing collection and evaluation pools.
2. **Collect and fit SFT.** Run the gated agent with the teacher, retain complete binary-reward-one traces and convert them to model token records. Hold out the evaluation identities. Train the supervised adapter, merge the final SFT checkpoint into the base, and calibrate the merged model for mixed NVFP4/FP8 inference.
3. **Collect takeovers and train corrections.** Freeze disjoint round plans. The student gets one attempt per task. The teacher inherits pending tool results and the workspace after the seeded cutoff of 9–18 turns. Filter for successful, valid teacher suffixes. The loss supervises assistant tokens in those suffixes; student context and tool observations remain in the sequence. Mix in original replay episodes. Round 2 continues the Round 1 adapter on the same frozen mixed base and starts a fresh optimizer schedule.
4. **Evaluate on the same tasks.** Qualify environments before scoring, run one attempt per task and policy with a common harness and virtual budget, and pair outcomes by task. Keep infrastructure failures visible. Use the timing and token utilities to distinguish accepted turns from responses discarded at the deadline.
5. **Measure serving and build inference.** Train and apply the MTP head, then measure speculative decoding and per-layer FP8 KV scaling with task-disjoint validation. The submission adapter uses wall time.

The code release excludes internal infrastructure identifiers and site-specific orchestration. It retains local task and experiment launchers, the training and evaluation algorithms, and credential-free Vast lifecycle code. Credentials are supplied at runtime. Historical logs, task payloads, model weights and checkpoints are outside this release. The frozen exclusion manifests contain task identities only. The single-machine trainer and launchers adapt the original deployment. Reproducing the paper's reported scores and timings also requires equivalent inputs, model artifacts and compute.
