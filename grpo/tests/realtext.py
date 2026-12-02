"""Deterministic real text for numerics tests: source files of the packages in the trainer image (transformers, vllm,
torch, numpy, ...), sorted by path, tokenized with the model's tokenizer. Never touches tasks/*/tests or solutions."""
import glob
import os
import random


def real_ids(model_dir, n, seed=0, skip=0):
    """n token ids of concatenated real source text; `seed` picks the package files, `skip` tokens are dropped first."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    import site
    roots = [p for p in site.getsitepackages() + ["/usr/local/lib/python3.12/dist-packages", "/usr/lib/python3/dist-packages"]
             if os.path.isdir(p)]
    files = []
    for r in roots:
        for pkg in ("transformers", "numpy", "scipy", "triton", "fla", "vllm", "torch"):
            files += glob.glob(os.path.join(r, pkg, "**", "*.py"), recursive=True)
    files = sorted(set(f for f in files if 2000 < os.path.getsize(f) < 200000))
    random.Random(seed).shuffle(files)
    ids, total = [], 0
    for f in files:
        try:
            t = open(f, encoding="utf-8").read()
        except Exception:
            continue
        e = tok.encode("\n\n# file: " + os.path.relpath(f, "/") + "\n" + t).ids
        ids += e
        total += len(e)
        if total >= n + skip:
            break
    assert len(ids) >= n + skip, f"only {len(ids)} tokens of real text found"
    return ids[skip:skip + n]
