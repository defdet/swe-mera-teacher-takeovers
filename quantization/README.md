# Quantization

`prepare.py`, `calibration.py` and `quantize.py` implement checkpoint preparation, calibration-window selection and mixed NVFP4/FP8 quantization. Run each with `--help` for input paths; no checkpoints or calibration data are included. Quantization requires the compatible NVIDIA ModelOpt, PyTorch and Transformers environment and GPUs. The calibration selection checks depend on the SFT identity and exclusion metadata supplied by the caller.

## Calibrated FP8 KV cache

The `kv_runtime` loader is specific to the NVIDIA vLLM 26.10 inference stack used by the study. Run the weight/adapter/MTP configuration you intend to evaluate. Add this checkout’s `quantization/kv_runtime` directory to `PYTHONPATH` inside the serving environment, so Python loads the hook at startup. Use its `probe` mode to check that the backend exposes the attention input and works with FP16 queries. Use `observe` with an eager FP16-KV server and prefix caching disabled to gather per-layer K/V absmax statistics on the calibration split. Replay the calibration rows through the vLLM endpoint as described in [KV replay evaluation](../evaluation/kv/README.md).

`SWEMERA_KV_MODE` selects `probe`, `observe` or `load`. `SWEMERA_KV_DIR` points at the observation or readback output directory. Follow `kv_runtime/manage.py --help` for merging worker observations into a JSON scale map and checking layer readback. Setting `SWEMERA_KV_SCALES` to that map in `load` mode injects scales for the `fp8_e4m3` serving arm. Keep query scales at unity with the `merge --fp16-queries` option for the measured backend. Validate the target and MTP attention layers with `manage.py check` and run the evaluation's disjoint loss, tool and prefix-reuse checks before using the export.
