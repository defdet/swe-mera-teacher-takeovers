# Training and data conversion

`dagger_convert.py` converts takeover traces; `dagger_plan.py`, `dagger_freshness.py`, and `dagger_qualify.py` implement planning and eligibility checks. Run each with `--help` for inputs. Conversion uses local files and Python; model rendering additionally requires vLLM and a local model configured with `SFT_MODEL_DIR`. `ds_records.py` prepares supervised records, `dpo_build.py` builds preference pairs, and `prepare_mtp_spans.py`, `extract_mtp_features.py`, and `train_mtp_pilot.py` prepare and train the MTP head. These expect locally supplied data and checkpoints; none are included.

Freeze an approved sample plan with `dagger_plan.py`, and launch the planned IDs through the [local collection runner](../remote/README.md). Use `dagger_status.py` to write the collection manifest, then pass it to `dagger_convert.py` to filter successful takeovers and build training records.

Prepare an optimizer phase from a converted SFT or DAgger dataset and run it in the trainer environment.

~~~bash
python sft/prepare_step.py --data runs/training-data --out runs/phase --batch-size 16
Q38_MODEL_DIR=/path/to/model python grpo/grpo_step.py \
  --step-dir runs/phase --loss-mode sft --minibatch-assign step --r 32 --alpha 32 --lr 2e-4
~~~

For Round 2, prepare a new phase with `--adapter-in` pointing to the Round 1 PEFT checkpoint. The new phase starts a fresh optimizer. For supervised continuation with optimizer history, copy the previous phase's `optim_out` to the new phase's `optim_in`. Each phase writes an adapter, optimizer state and training metrics. The paper's replay caps are `--replay-per-language 50` for Round 1 and `--replay-per-language 10` for Round 2. Exact sampling depends on the supplied manifests and seeds.
