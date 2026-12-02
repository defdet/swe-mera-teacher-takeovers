"""Deterministic FLA autotune configurations for DPO reference and policy passes.

Autotune benchmarks can select different kernels on identical GPUs, shifting long
sequence log-probability sums. Select from the installed kernel's fixed candidate
list on every call, overriding any host-local cache. Reject runtime-dependent
pruning: its candidate set can depend on a shape omitted from Triton's cache key.
"""


def _config_key(config):
    # Prefer ordinary launch sizes, then use the full stable representation to
    # break ties independently of candidate enumeration and benchmark timings.
    warps = config.num_warps
    return (abs(warps - 4), warps, abs(config.num_stages - 2), str(config))


def install(autotuner_class):
    """Wrap Triton's base Autotuner after q38model installs its process lock."""
    orig = autotuner_class.run
    if getattr(orig, '_swemera_canonical', False):
        return
    lock = getattr(orig, "_swemera_autotune_lock", None)
    if lock is None:
        raise RuntimeError("canonical autotune requires the shared serialization lock")
    logged = set()

    def run(self, *args, **kwargs):
        fn = self.base_fn
        name = getattr(fn, '__module__', '') + '.' + getattr(fn, '__name__', '')
        if not name.startswith('fla.'):
            return orig(self, *args, **kwargs)
        with lock:
            if self.early_config_prune is not None or self.perf_model is not None:
                raise RuntimeError(f'canonical FLA autotune does not support runtime pruning: {name}')
            if not self.configs:
                raise RuntimeError(f'canonical FLA autotune has no configs: {name}')
            selected = min(self.configs, key=_config_key)
            all_args = {**dict(zip(self.arg_names, args)), **kwargs}
            keyed = {k: v for k, v in all_args.items() if k in self.arg_names}
            key = [keyed[k] for k in self.keys if k in keyed]
            key.extend(str(v.dtype) for v in keyed.values() if hasattr(v, 'dtype'))
            if len(self.configs) > 1:
                self.cache[tuple(key)] = selected
            result = orig(self, *args, **kwargs)
            if str(self.best_config) != str(selected):
                raise RuntimeError(f'canonical FLA autotune selection was not used: {name}')
            identity = (name, str(selected))
            if identity not in logged:
                logged.add(identity)
                print(f'canonical FLA autotune: {name}: {selected}', flush=True)
            return result

    run._swemera_autotune_lock = lock
    run._swemera_canonical = True
    run.__wrapped__ = orig
    autotuner_class.run = run
