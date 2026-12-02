# Task mining and demonstration curation

`mine.py` searches GitHub for issue/PR pairs and extracts candidate metadata. Supply a read-only GitHub token with `--token-file`; run `python datagen/mine.py --help` for options. `pipeline.py` builds candidate environments, runs before/after/gold tests, generates verifier lists and applies the Harbor oracle/nop gate. `judge.py` scores and decides tasks, and `distill_pool.py` prepares demonstration pools. `dagger_admit.py` provides the additional audit/judge/review admission workflow. These commands require the container images, Harbor, generic upstream task scaffold, exclusion list, and other project interfaces; the public exclusion list and held-out identities live under configs/. Supply or build your own generated task environments. Supply independently verified exclusions for public, held-out and training identities before mining.

The builder expects `DG_ROOT` to point to the project root mounted at the same path inside its Docker orchestrator; see `pipeline.py --help`. The builder runs untrusted repository code inside Docker and generates task-specific patches and tests locally. Use a local Docker daemon and a compatible network configuration. Invoke `pipeline.py jit` in the orchestrator to rebuild an emitted task image. Review disk capacity and Docker isolation before use.

`collect-one.sh RUN_DIR TASK_ID LAUNCH_NUMBER` is a minimal single-machine launch through `remote/experiment.sh`. Set `TEACHER_UPSTREAM`, `TEACHER_MODEL`, `TEACHER_AUTH_FILE` (a local key file), `PROXY_PORT` and optionally `N_ATTEMPTS`; configure provider-specific parameters via the proxy. The task image must already be built and validated. Create the run's `tasks.txt` and `config.env` in the format expected by `distill_collect.py`, then run `distill_collect.py scan RUN_DIR` and `traces RUN_DIR` to classify and verify trajectories. This driver does not implement automatic retries, pool admission, storage gates or process adoption; inspect results before any subsequent launch. Only graded successful complete trajectories qualify for training.

Python tests under `tests/` exercise individual filters and helpers. Some integration tests require Docker, upstream scaffolding or external fixtures and are not self-contained. No datasets, generated tasks, credentials, or run logs are shipped.

## Local builder container

When using the E2E image, bind the checkout at the same absolute path and provide the Docker socket. `DG_UPSTREAM_TASKS` can point to an alternate scaffold. Inspect `pipeline.py one --help` and start with a single candidate before running the pool.

~~~bash
docker run --rm --network host -v /var/run/docker.sock:/var/run/docker.sock \
  -v "$PWD:$PWD" -w "$PWD" -e DG_ROOT="$PWD" \
  swemera/datagen-e2e:1 python datagen/pipeline.py --help
~~~

The discovery CLI can run in the CPU image with the same workspace mount. Mount your GitHub token file read-only as `/run/secrets/github` and pass that path to `mine.py --token-file`. Use `judge.py score --help` to set the judge endpoint, and `distill_pool.py --help` for the ordered `train`, `script`, `dossiers` and `final` stages.
