"""Sanity-check dense QLinear LoRA backward and optimizer step on GPU."""
import torch
import q38model as m
torch.manual_seed(3)
device='cuda:0'; x=torch.randn(7,16,device=device,dtype=torch.float16,requires_grad=True); w=torch.randn(12,16,device=device,dtype=torch.float16); a=torch.nn.Parameter(torch.randn(4,16,device=device)*.1); b=torch.nn.Parameter(torch.zeros(12,4,device=device)); opt=torch.optim.AdamW([a,b],lr=.01,weight_decay=0)
y=m.QLinear(w,None,(a,b,1.))(x); expected=x@w.T
assert torch.equal(y,expected)
loss=y.float().square().mean();loss.backward()
assert torch.isfinite(x.grad).all() and torch.isfinite(b.grad).all() and b.grad.norm()>0 and a.grad.count_nonzero()==0
before=b.detach().clone(); opt.step(); assert not torch.equal(before,b) and torch.isfinite(b).all()
print('dense QLinear zero-B forward, backward, and AdamW B update passed; B grad norm',b.grad.norm().item())
