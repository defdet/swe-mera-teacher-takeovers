"""CPU synthetic test of causal prefix, target offsets and trainable MTP keys."""
import sys
from pathlib import Path
import tempfile
import torch
from transformers import Qwen3_5TextConfig
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_mtp_pilot import Predictor, load_features, anchor_indices, recurrent_group


def main():
    torch.manual_seed(17)
    cfg = Qwen3_5TextConfig(hidden_size=64, intermediate_size=128,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, vocab_size=256, linear_num_key_heads=2,
        linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
        max_position_embeddings=4096, layer_types=['full_attention'],
        partial_rotary_factor=0.5)
    model = Predictor(cfg).eval()
    assert len(model.state_dict()) == 15
    hidden = torch.randn(1, 8, 64)
    embedding = torch.randn(1, 8, 64)
    out = model(hidden, embedding)
    altered = embedding.clone()
    altered[:, 5:] += 20
    changed = model(hidden, altered)
    torch.testing.assert_close(out[:, :5], changed[:, :5])
    assert not torch.allclose(out[:, 5:], changed[:, 5:])
    out.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / 'f.pt'
        torch.save({'input_ids': torch.arange(8), 'hidden_states': hidden[0].half(),
                    'loss_mask': torch.tensor([0, 0, 1, 0, 1, 0, 0, 1], dtype=torch.bool)}, path)
        ids, h, mask = load_features(path, 64, 256, 8)
        assert ids[1:-1][mask[2:]].tolist() == [1, 3, 6]
        assert ids[2:][mask[2:]].tolist() == [2, 4, 7]
        assert h[:-2].shape[0] == 6
    # A branch sees its prefix and prior teacher-forced draft inputs only.
    sample = (torch.arange(10), torch.randn(10, 64), torch.ones(10, dtype=torch.bool))
    embed = torch.randn(256, 64)
    head = torch.randn(256, 64)
    assert anchor_indices(sample, 5) == [0, 1, 2, 3]
    losses = recurrent_group(model, embed, head, sample, [2], 5)
    altered_ids, altered_hidden, altered_mask = (x.clone() for x in sample)
    altered_hidden[3:] += 100
    altered_ids[9:] += 20
    other = recurrent_group(model, embed, head, (altered_ids, altered_hidden, altered_mask), [2], 5)
    assert losses == other
    model.zero_grad(set_to_none=True)
    scores = recurrent_group(model, embed, head, sample, [1, 2], 5,
                             backward=lambda loss: loss.backward())
    assert len(scores) == 5 and all(row['labels'] == 2 for row in scores)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(scores[i]['cumulative_top1'] >= scores[i+1]['cumulative_top1'] for i in range(4))
    broken_mask = sample[2].clone()
    broken_mask[4] = False
    assert anchor_indices((sample[0], sample[1], broken_mask), 5) == [3]
    print('synthetic MTP CPU smoke passed')


if __name__ == '__main__':
    main()
