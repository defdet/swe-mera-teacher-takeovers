"""Short, full-prefix Qwen3.5 native MTP head-only pilot.

Uses the same decoder/rotary implementation as the installed pinned Transformers.
Inputs are independent target-model prefixes starting at position zero. For index i,
hidden[i] and embedding(input_ids[i+1]) predict input_ids[i+2].
The effective dense head approximates a quantized head's weights; it does not
reproduce a quantized head's activation quantization.
"""
import argparse
from contextlib import nullcontext
import copy
import json
from pathlib import Path
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint
from transformers import AttentionInterface, AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer, Qwen3_5RMSNorm, Qwen3_5TextRotaryEmbedding,
)


def causal_attention(_module, query, key, value, attention_mask, dropout=0.0, scaling=None, **_kwargs):
    groups = query.shape[1] // key.shape[1]
    batch_size, query_heads, query_len, head_dim = query.shape
    # For a masked draft append, the GQA heads for a KV head can occupy the
    # query axis since every one sees the same mask. Avoid copying full KV
    # across query heads for each branch and each recurrent position.
    grouped_append = attention_mask is not None and query_len == 1
    if grouped_append:
        query = query.reshape(batch_size, key.shape[1], groups, head_dim)
    else:
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
    backend = sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION) if query.is_cuda else nullcontext()
    with backend:
        x = F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask,
                                           dropout_p=dropout, scale=scaling,
                                           is_causal=attention_mask is None)
    if grouped_append:
        x = x.reshape(batch_size, query_heads, query_len, head_dim)
    return x.transpose(1, 2).contiguous(), None


AttentionInterface.register('swemera_mtp_causal', causal_attention)


class Predictor(nn.Module):
    def __init__(self, config):
        super().__init__()
        c = copy.deepcopy(config)
        c.layer_types = ['full_attention']
        c._attn_implementation = 'swemera_mtp_causal'
        self.fc = nn.Linear(c.hidden_size * 2, c.hidden_size, bias=False)
        self.layers = nn.ModuleList([Qwen3_5DecoderLayer(c, 0)])
        self.norm = Qwen3_5RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.rotary = Qwen3_5TextRotaryEmbedding(c)

    def forward(self, hidden, embedding, positions=None, cache=None, attention_mask=None):
        n = hidden.shape[1]
        if positions is None:
            positions = torch.arange(n, device=hidden.device)[None, :]
        x = self.fc(torch.cat((self.pre_fc_norm_embedding(embedding),
                               self.pre_fc_norm_hidden(hidden)), dim=-1))
        rope = self.rotary(x, positions[None].expand(3, -1, -1))
        kwargs = {} if cache is None else {'past_key_values': cache}
        x = self.layers[0](x, position_embeddings=rope, attention_mask=attention_mask,
                           position_ids=positions, **kwargs)
        return self.norm(x)


class BranchCache:
    """Single-layer, differentiable cache; never detach or mutate tensors in place."""
    def __init__(self, key=None, value=None):
        self.key, self.value = key, value

    def update(self, key, value, layer_idx, *args, **kwargs):
        if layer_idx != 0:
            raise ValueError('only one predictor layer supported')
        self.key = key if self.key is None else torch.cat((self.key, key), dim=2)
        self.value = value if self.value is None else torch.cat((self.value, value), dim=2)
        return self.key, self.value


def read_mtp(path):
    if path.is_dir():
        index = json.loads((path / 'model.safetensors.index.json').read_text())['weight_map']
        keys = {k: path / v for k, v in index.items() if k.startswith('mtp.')}
    else:
        with safe_open(path, framework='pt', device='cpu') as f:
            keys = {k: path for k in f.keys() if k.startswith('mtp.')}
    if len(keys) != 15:
        raise ValueError(f'expected 15 mtp keys, got {len(keys)}')
    out = {}
    for k, p in keys.items():
        with safe_open(p, framework='pt', device='cpu') as f:
            out[k[4:]] = f.get_tensor(k)
        if out[k[4:]].dtype != torch.float16:
            raise ValueError(f'{k} must be FP16')
    return out


def load_features(path, hidden_size, vocab, limit):
    f = torch.load(path, map_location='cpu', weights_only=True)
    if set(f) != {'input_ids', 'hidden_states', 'loss_mask'}:
        raise ValueError(f'{path}: require input_ids, hidden_states, loss_mask only')
    ids, hidden, mask = f['input_ids'], f['hidden_states'], f['loss_mask']
    if (ids.ndim != 1 or ids.dtype not in (torch.int32, torch.int64) or
        hidden.shape != (len(ids), hidden_size) or hidden.dtype != torch.float16 or
        mask.shape != ids.shape or mask.dtype != torch.bool or len(ids) < 3 or
        ids.min() < 0 or ids.max() >= vocab or not torch.isfinite(hidden).all()):
        raise ValueError(f'{path}: invalid feature tensor')
    n = min(len(ids), limit)
    if n < 3 or not mask[2:n].any():
        raise ValueError(f'{path}: no assistant labels in first {n} tokens')
    return ids[:n].long(), hidden[:n], mask[:n]


def batch(model, embedding, head, sample):
    ids, hidden, mask = sample
    # The input at target position i uses hidden[i] and token[i+1] to predict token[i+2].
    selected = mask[2:].cuda()
    target = ids[2:].cuda()[selected].to(head.device)
    emb = embedding[ids[1:-1]].unsqueeze(0).cuda()
    h = hidden[:-2].unsqueeze(0).cuda()
    with torch.autocast('cuda', dtype=torch.float16):
        out = model(h, emb)[0, selected]
        logits = F.linear(out.to(head.device), head)
        loss = F.cross_entropy(logits.float(), target)
    return loss, logits, target


def anchor_indices(sample, positions):
    """Anchors need every intervening label: no crossing a non-assistant span."""
    ids, _, mask = sample
    return [i for i in range(len(ids) - positions - 1)
            if bool(mask[i + 2:i + 2 + positions].all())]


def spaced_anchors(available, count, visit=0):
    """Sample one anchor from each part of the assistant span at each visit."""
    count = min(count, len(available))
    if count == 0:
        return []
    chosen = []
    for index in range(count):
        start = index * len(available) // count
        stop = (index + 1) * len(available) // count
        width = stop - start
        chosen.append(available[start + (width // 2 + visit) % width])
    return chosen


def recurrent_group(model, embedding, head, sample, anchors, positions, backward=None):
    """Prefill once; each branch sees only its own causal prefix and draft KV."""
    ids, hidden, _ = sample
    device = next(model.parameters()).device
    n = max(anchors) + 1
    anchor_tensor = torch.tensor(anchors, device=device, dtype=torch.long)
    context = torch.autocast('cuda', dtype=torch.float16) if device.type == 'cuda' else nullcontext()
    with context:
        def prefix_forward(h, e):
            prefix = BranchCache()
            result = model(h, e, cache=prefix)
            if prefix.key is None:
                raise RuntimeError('predictor layer did not populate the KV cache')
            return result, prefix.key, prefix.value

        prefix_inputs = hidden[:n].unsqueeze(0).to(device), embedding[ids[1:n + 1]].unsqueeze(0).to(device)
        if backward is not None:
            prefill, key, value = checkpoint(prefix_forward, *prefix_inputs, use_reentrant=False)
        else:
            prefill, key, value = prefix_forward(*prefix_inputs)
        out = prefill[0, anchor_tensor].unsqueeze(1)
        # Expand the shared prefix; cat in update materializes only bounded branches.
        cache = BranchCache(key.expand(len(anchors), -1, -1, -1),
                            value.expand(len(anchors), -1, -1, -1))
        losses, hits = [], []
        for offset in range(positions):
            logits = F.linear(out[:, 0].to(head.device), head).float()
            target = ids[torch.tensor([a + 2 + offset for a in anchors])].to(head.device)
            losses.append(F.cross_entropy(logits, target, reduction='none'))
            hits.append(logits.argmax(dim=-1).detach() == target)
            if offset + 1 < positions:
                token_ids = ids[torch.tensor([a + 2 + offset for a in anchors])]
                emb = embedding[token_ids].unsqueeze(1).to(device)
                branch_pos = (anchor_tensor + offset + 1).unsqueeze(1)
                prefix_mask = torch.arange(n, device=device)[None, :] <= anchor_tensor[:, None]
                branch_mask = torch.ones((len(anchors), offset + 1), dtype=torch.bool, device=device)
                mask = torch.cat((prefix_mask, branch_mask), dim=1)[:, None, None, :]
                out = model(out, emb, positions=branch_pos, cache=cache, attention_mask=mask)
        loss_matrix = torch.stack(losses, dim=1)
        if backward is not None:
            backward(loss_matrix.mean())
    match_matrix = torch.stack(hits, dim=1)
    cumulative = match_matrix.cumprod(dim=1)
    return [{'position': j + 1, 'labels': len(anchors),
             'nll': loss_matrix[:, j].detach().mean().item(),
             'top1': match_matrix[:, j].float().mean().item(),
             'cumulative_top1': cumulative[:, j].float().mean().item()}
            for j in range(positions)]


@torch.no_grad()
def evaluate(model, embedding, head, samples, stage):
    model.eval()
    loss_sum, matches, tokens = 0.0, 0, 0
    for sample in samples:
        loss, logits, target = batch(model, embedding, head, sample)
        count = target.numel()
        loss_sum += loss.item() * count
        matches += int((logits.argmax(dim=-1) == target).sum())
        tokens += count
    model.train()
    return dict(stage=stage, labels=tokens, nll=loss_sum / tokens, top1_matches=matches, top1=matches / tokens)


@torch.no_grad()
def evaluate_recurrent(model, embedding, head, paths, samples, positions, group_size, limit, stage):
    model.eval()
    reports = []
    for path, sample in zip(paths, samples, strict=True):
        candidates = anchor_indices(sample, positions)
        if limit:
            candidates = spaced_anchors(candidates, limit)
        if not candidates:
            raise ValueError(f'{path}: no complete draft span')
        sums = None
        count = 0
        for start in range(0, len(candidates), group_size):
            group = candidates[start:start + group_size]
            rows = recurrent_group(model, embedding, head, sample, group, positions)
            if sums is None:
                sums = [[0.0, 0.0, 0.0] for _ in rows]
            for j, row in enumerate(rows):
                for k, key in enumerate(('nll', 'top1', 'cumulative_top1')):
                    sums[j][k] += row[key] * len(group)
            count += len(group)
        rows = [{'position': j + 1, 'labels': count, 'nll': values[0] / count,
                 'top1': values[1] / count, 'cumulative_top1': values[2] / count}
                for j, values in enumerate(sums)]
        reports.append({'stage': stage, 'feature': str(path), 'positions': rows})
    model.train()
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'mtp', 'embedding', 'lm-head', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--features', type=Path, nargs='+', required=True)
    p.add_argument('--validation', type=Path, nargs='+', default=[])
    p.add_argument('--max-tokens', type=int, required=True)
    p.add_argument('--steps', type=int, default=1)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--loss-scale', type=float, default=128.0)
    p.add_argument('--draft-positions', type=int, choices=(1, 2, 3, 4, 5), default=1)
    p.add_argument('--anchors-per-step', type=int, default=1)
    p.add_argument('--checkpoint-every', type=int, default=0)
    p.add_argument('--validation-anchors', type=int, default=0, help='per sample; 0 means all')
    p.add_argument('--first-tranche', type=int, default=0,
                   help='train and validate on this many initial feature files before using the full set')
    p.add_argument('--head-device', default='cuda:0')
    p.add_argument('--optimizer-device', default='cuda:0')
    args = p.parse_args()
    if args.max_tokens < 3 or args.steps < 1 or args.lr <= 0 or args.loss_scale <= 0 or args.anchors_per_step < 1 or args.checkpoint_every < 0 or args.validation_anchors < 0:
        p.error('invalid pilot parameters')
    if args.first_tranche and not (
        0 < args.first_tranche < len(args.features)
        and args.steps >= args.first_tranche + len(args.features)
        and args.draft_positions > 1 and args.validation
    ):
        p.error('first tranche needs five-position validation and enough steps for all features')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for FP16 pilot')
    if args.output.exists():
        raise FileExistsError(args.output)
    cfg_path = args.config if args.config.is_dir() else args.config.parent
    config = AutoConfig.from_pretrained(cfg_path, local_files_only=True).text_config
    if getattr(config, 'mtp_num_hidden_layers', 1) != 1:
        raise ValueError('only one MTP layer supported')
    source = read_mtp(args.mtp)
    model = Predictor(config)
    model.load_state_dict(source, strict=True)
    del source
    model = model.cuda().float().train()
    embedding = torch.load(args.embedding, map_location='cpu', weights_only=True)
    head = torch.load(args.lm_head, map_location='cpu', weights_only=True)
    expected = (config.vocab_size, config.hidden_size)
    if any(not isinstance(t, torch.Tensor) or t.dtype != torch.float16 or tuple(t.shape) != expected
           for t in (embedding, head)):
        raise ValueError(f'embedding and effective head must be FP16 tensors of shape {expected}')
    head = head.to(args.head_device).requires_grad_(False)
    samples = [load_features(path, config.hidden_size, config.vocab_size, args.max_tokens)
               for path in args.features]
    validation = [load_features(path, config.hidden_size, config.vocab_size, args.max_tokens)
                  for path in args.validation]
    model_params = tuple(model.parameters())
    optimizer_device = torch.device(args.optimizer_device)
    offload = model_params[0].device != optimizer_device
    master = (tuple(nn.Parameter(p.detach().to(optimizer_device)) for p in model_params)
              if offload else model_params)
    optimizer = torch.optim.AdamW(master, lr=args.lr, foreach=False)
    scaler = torch.amp.GradScaler('cuda', init_scale=args.loss_scale)
    args.output.mkdir(parents=True)
    anchors = [anchor_indices(sample, args.draft_positions) for sample in samples]
    if args.draft_positions > 1 and any(not a for a in anchors):
        raise ValueError('each feature needs at least one complete assistant draft span')
    cursors = [0] * len(samples)
    scores = []
    if validation and args.draft_positions > 1:
        scores.extend(evaluate_recurrent(model, embedding, head, args.validation, validation,
                                         args.draft_positions, args.anchors_per_step,
                                         args.validation_anchors, 'stock'))
        print(json.dumps(scores), flush=True)
    if validation and args.draft_positions == 1:
        scores.append(evaluate(model, embedding, head, validation, 'stock'))
        print(json.dumps(scores[-1]), flush=True)
    with (args.output / 'metrics.jsonl').open('w', buffering=1) as log:
        for step in range(1, args.steps + 1):
            started = time.monotonic()
            index = step - 1 if step <= args.first_tranche else (step - args.first_tranche - 1) % len(samples)
            ids, _, mask = samples[index]
            for retry in range(4):
                optimizer.zero_grad(set_to_none=True)
                if offload:
                    model.zero_grad(set_to_none=True)
                if args.draft_positions == 1:
                    loss, logits, target = batch(model, embedding, head, samples[index])
                    del logits
                    if not torch.isfinite(loss):
                        raise RuntimeError('nonfinite forward loss')
                    scaler.scale(loss).backward()
                    position_scores = None
                    label_count = len(target)
                else:
                    chosen = spaced_anchors(anchors[index], args.anchors_per_step,
                                            cursors[index] * args.draft_positions)
                    position_scores = recurrent_group(model, embedding, head, samples[index], chosen,
                                                      args.draft_positions,
                                                      backward=lambda x: scaler.scale(x).backward())
                    loss = torch.tensor(sum(x['nll'] for x in position_scores) / args.draft_positions)
                    if not torch.isfinite(loss):
                        raise RuntimeError('nonfinite forward loss')
                    label_count = len(chosen) * args.draft_positions
                if offload:
                    for param, fp32 in zip(model_params, master, strict=True):
                        fp32.grad = param.grad.to(optimizer_device)
                        param.grad = None
                scaler.unscale_(optimizer)
                grad = torch.nn.utils.clip_grad_norm_(master, 1.0)
                old_scale = scaler.get_scale()
                if torch.isfinite(grad):
                    scaler.step(optimizer)
                    scaler.update()
                    if offload:
                        with torch.no_grad():
                            for param, fp32 in zip(model_params, master, strict=True):
                                param.copy_(fp32)
                    break
                scaler.update(old_scale / 4.0)
            else:
                raise RuntimeError(f'nonfinite gradient after four attempts at step {step}')
            if args.draft_positions > 1:
                cursors[index] += 1
            row = {'step': step, 'feature': str(args.features[index]),
                   'prefix_tokens': len(ids) if position_scores is None else 1 + max(chosen),
                   'anchors': [] if position_scores is None else chosen,
                   'draft_positions': args.draft_positions,
                   'positions': position_scores, 'labels': label_count, 'first_label_index': int(mask[2:].nonzero()[0]) + 2,
                   'loss': loss.item(), 'gradient_norm': grad.item(), 'lr': args.lr,
                   'loss_scale': old_scale, 'scale_retries': retry,
                   'seconds': time.monotonic() - started,
                   'peak_model_bytes': torch.cuda.max_memory_allocated(),
                   'peak_head_bytes': torch.cuda.max_memory_allocated(head.device),
                   'peak_optimizer_bytes': torch.cuda.max_memory_allocated(optimizer_device)}
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + '\n')
            if step == args.first_tranche or (args.checkpoint_every and step % args.checkpoint_every == 0):
                snapshot = {k: v.detach().to(device='cpu', dtype=torch.float16).contiguous()
                            for k, v in model.state_dict().items()}
                save_file({'mtp.' + k: v for k, v in snapshot.items()},
                          str(args.output / f'mtp-step-{step}.safetensors'))
            if step == args.first_tranche:
                optimizer.zero_grad(set_to_none=True)
                model.zero_grad(set_to_none=True)
                scores.extend(evaluate_recurrent(model, embedding, head, args.validation, validation,
                                                 args.draft_positions, args.anchors_per_step,
                                                 args.validation_anchors, 'first_tranche'))
    optimizer.zero_grad(set_to_none=True)
    del optimizer, master
    state = {k: v.detach().to(device='cpu', dtype=torch.float16).contiguous()
             for k, v in model.state_dict().items()}
    if len(state) != 15:
        raise RuntimeError(f'wrong export key count {len(state)}')
    if validation and args.draft_positions > 1:
        model.load_state_dict(state, strict=True)
        scores.extend(evaluate_recurrent(model, embedding, head, args.validation, validation,
                                         args.draft_positions, args.anchors_per_step,
                                         args.validation_anchors, 'tuned'))
        (args.output / 'validation.json').write_text(json.dumps(scores, indent=2) + '\n')
    if validation and args.draft_positions == 1:
        model.load_state_dict(state, strict=True)
        scores.append(evaluate(model, embedding, head, validation, 'tuned'))
        print(json.dumps(scores[-1]), flush=True)
        (args.output / 'validation.json').write_text(json.dumps(scores, indent=2) + '\n')
    save_file({'mtp.' + k: v for k, v in state.items()}, str(args.output / 'mtp.safetensors'))


if __name__ == '__main__':
    main()
