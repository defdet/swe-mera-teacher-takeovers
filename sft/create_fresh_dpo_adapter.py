"""Create and validate the fresh zero-B DPO adapter without loading model weights."""
import hashlib, json, os
from pathlib import Path
from types import SimpleNamespace
import torch
import q38model as M
import peft_io
base = Path(os.environ['Q38_MODEL_DIR'])
out = Path(os.environ['DPO_ADAPTER_OUT'])
if out.exists():
    raise SystemExit(f'refusing existing output: {out}')
cfg = json.loads((base / 'config.json').read_text())['text_config']
hw = SimpleNamespace(cfg=cfg, layers=range(cfg['num_hidden_layers']))
p = M.init_lora(hw, 32, M.MLP_MODULES, seed=0)
peft_io.save_adapter(p, str(out), 32, 32, base_model=str(base))
q, r, alpha = peft_io.load_adapter(str(out))
assert (r, alpha) == (32, 32) and len(q) == cfg['num_hidden_layers']
for i in q:
    for n, (a, b) in q[i].items():
        assert torch.equal(a, p[i][n][0]) and torch.count_nonzero(a) > 0
        assert torch.count_nonzero(b) == 0
        x = torch.randn(2, a.shape[1])
        assert torch.count_nonzero((x @ a.T) @ b.T) == 0
print(json.dumps({'layers': len(q), 'modules': sum(map(len,q.values())), 'zero_B': True, 'nonzero_A': True, 'zero_effect': True, 'sha256': hashlib.sha256((out / 'adapter_model.safetensors').read_bytes()).hexdigest()}))
