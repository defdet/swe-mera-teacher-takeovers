"""Check grouped cached drafts against independently recomputed causal prefixes."""
import copy
import unittest

import torch
import torch.nn.functional as F
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from sft.train_mtp_pilot import Predictor, recurrent_group


class CachedDraftTest(unittest.TestCase):
    def test_output_and_gradient_parity(self):
        torch.manual_seed(5)
        cfg = Qwen3_5TextConfig(hidden_size=32, intermediate_size=64,
                                num_attention_heads=4, num_key_value_heads=2,
                                head_dim=8, num_hidden_layers=1,
                                attention_dropout=0.0)
        grouped = Predictor(cfg).train()
        reference = copy.deepcopy(grouped)
        ids = torch.randint(0, 29, (14,))
        hidden = torch.randn(14, 32)
        sample = (ids, hidden, torch.ones(14, dtype=torch.bool))
        embedding, head = torch.randn(29, 32), torch.randn(29, 32)
        anchors, positions = [1, 4, 7], 5
        rows = recurrent_group(grouped, embedding, head, sample, anchors, positions,
                               backward=lambda loss: loss.backward())
        losses = []
        for anchor in anchors:
            h = hidden[:anchor + 1].unsqueeze(0)
            e = embedding[ids[1:anchor + 2]].unsqueeze(0)
            branch = []
            for j in range(positions):
                out = reference(h, e)[:, -1:]
                logits = F.linear(out[0, 0], head)
                branch.append(F.cross_entropy(logits[None], ids[anchor + 2 + j][None]))
                if j + 1 < positions:
                    h = torch.cat((h, out), dim=1)
                    e = torch.cat((e, embedding[ids[anchor + 2 + j]].view(1, 1, -1)), dim=1)
            losses.append(torch.stack(branch))
        expected = torch.stack(losses)
        expected.mean().backward()
        torch.testing.assert_close(torch.tensor([r['nll'] for r in rows]),
                                   expected.detach().mean(0), rtol=1e-5, atol=1e-5)
        for (name, param), (other_name, other) in zip(grouped.named_parameters(), reference.named_parameters()):
            self.assertEqual(name, other_name)
            torch.testing.assert_close(param.grad, other.grad, rtol=3e-4, atol=3e-5, msg=name)


if __name__ == '__main__':
    unittest.main()
