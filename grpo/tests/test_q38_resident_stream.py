"""CUDA parity check for optional GPU residual stream and mixed-device head.

Run before enabling Q38_GPU_STREAM_GIB on a real Worker. No task data used.
"""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import q38model as M

if not torch.cuda.is_available():
    raise RuntimeError("requires allocated CUDA GPU")
torch.manual_seed(391)
device = torch.device("cuda:0")
w = M.Worker.__new__(M.Worker)
w.dev, w.cpu = device, False
w.hw = SimpleNamespace(cfg={"hidden_size": 32}, eps=1e-6, is_mixed=False,
                       lm_head=torch.randn(67, 32, dtype=M.H))
w.final_norm = torch.rand(32, device=device, dtype=torch.float32) + 0.5
w.cfg = M.Cfg(head_chunk=3)
w.gpu_checkpoint_limit, w.gpu_stream_limit, w.gpu_scratch = 0, 4096, True
w._bufs, w.bnd, w._resident, w._decoded = {}, {}, {}, {}
w.resident_bytes = w.decoded_bytes = 0
try:
    residual = w._host_view("R", 1, 7)[0]
    scratch = w._host_view("scratch", 2, 7)
    assert residual.device == device and scratch.device == device
    x = torch.randn(7, 32, dtype=M.H)
    pos = torch.tensor([0, 2, 2, 6])  # duplicate positions exercise accumulation
    tgt = torch.tensor([1, 4, 3, 6])
    def loss(lp, s, e):
        return -lp.sum() / len(pos)
    host_g, host_lp, host_loss = w.head(x.clone(), pos, tgt, loss, 1.0)
    gpu_g, gpu_lp, gpu_loss = w.head(x.to(device), pos, tgt, loss, 1.0)
    torch.testing.assert_close(gpu_lp, host_lp, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(gpu_g.cpu(), host_g, atol=1e-5, rtol=1e-5)
    assert abs(gpu_loss-host_loss) < 1e-5
    try:
        w._host_view("scratch", 9, 7)
    except ValueError as error:
        assert "budget" in str(error)
    else:
        raise AssertionError("stream budget was not enforced")
    print("PASS resident R/scratch, budget, and head loss/gradient parity")
finally:
    w.close()
