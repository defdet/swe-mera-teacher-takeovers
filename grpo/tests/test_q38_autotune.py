"""Canonical FLA selection is independent of host cache and call history."""
import sys
import threading
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from q38_autotune import install


class Config:
    def __init__(self, warps, stages, label):
        self.num_warps, self.num_stages, self.label = warps, stages, label
    def __str__(self):
        return self.label


class Kernel:
    __module__ = 'fla.example'
    __name__ = 'kernel'


class Tuner:
    def __init__(self, configs):
        self.configs = configs
        self.cache = {}
        self.keys = ['K']
        self.arg_names = ['K', 'T']
        self.base_fn = Kernel
        self.early_config_prune = self.perf_model = None
    def run(self, *args, **kwargs):
        key = (args[0],)
        self.best_config = self.cache.get(key, self.configs[0])
        return str(self.best_config)


# Model the installed Triton and FLA hierarchy: Cached.run takes the same
# serialization lock before delegating to the base class.
lock = threading.RLock()
raw_run = Tuner.run
def serialized(self, *args, **kwargs):
    with lock:
        return raw_run(self, *args, **kwargs)
serialized._swemera_autotune_lock = lock
Tuner.run = serialized

class Cached(Tuner):
    def run(self, *args, **kwargs):
        with lock:
            return super().run(*args, **kwargs)

install(Tuner)
configs = [Config(8, 3, 'eight'), Config(4, 2, 'four'), Config(1, 2, 'one')]
a, b = Tuner(configs), Tuner(list(reversed(configs)))
a.cache[(7,)] = configs[0]
b.cache[(7,)] = configs[2]
assert a.run(7, 100) == b.run(7, 200) == 'four'
a.cache[(7,)] = configs[0]
assert a.run(7, 200) == 'four'
assert a.run(8, 100) == 'four'
a.early_config_prune = lambda *a, **k: []
try:
    a.run(7, 100)
    raise AssertionError('runtime pruning should fail')
except RuntimeError as e:
    assert 'runtime pruning' in str(e)
a.early_config_prune = None
a.perf_model = object()
try:
    a.run(7, 100)
    raise AssertionError('performance-model pruning should fail')
except RuntimeError as e:
    assert 'runtime pruning' in str(e)
print('canonical autotune tests passed')

# A cached call holds the outer lock before entering the canonical wrapper. A
# plain call races it repeatedly with warm caches; distinct locks deadlock.
assert Tuner.run._swemera_autotune_lock is lock
cached, plain = Cached(configs), Tuner(configs)
barrier = threading.Barrier(2)
errors = []
def exercise(tuner):
    try:
        barrier.wait(timeout=2)
        for _ in range(1000):
            assert tuner.run(7, 100) == 'four'
    except BaseException as exc:
        errors.append(exc)
threads = [threading.Thread(target=exercise, args=(t,), daemon=True) for t in (cached, plain)]
for thread in threads: thread.start()
for thread in threads: thread.join(timeout=5)
assert not any(thread.is_alive() for thread in threads), 'mixed autotuners deadlocked'
assert not errors, errors
