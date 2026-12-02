"""CPU unit checks; real ModelOpt terminal/export and GPU checks are separate."""
import copy
import unittest

import torch
from torch import nn

from quantization.mixed_lora import attach


class FakeQuant(nn.Module):
    def __init__(self):
        super().__init__()
        self.is_enabled = True
        self.register_buffer('_amax', torch.tensor(2.0))

    def forward(self, x):
        # A differentiable stand-in proves the base branch remains in the graph.
        return x * 0.75


class QuantLinear(nn.Linear):
    def __init__(self):
        super().__init__(4, 4, bias=False)
        self.input_quantizer = FakeQuant()
        self.weight_quantizer = FakeQuant()

    def forward(self, x):
        return nn.functional.linear(self.input_quantizer(x), self.weight_quantizer(self.weight))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([nn.Module()])
        mlp = self.model.language_model.layers[0].mlp = nn.Module()
        for name in ('gate_proj', 'up_proj', 'down_proj'):
            setattr(mlp, name, QuantLinear())


class Tests(unittest.TestCase):
    def test_identity_gradient_and_frozen_base(self):
        torch.manual_seed(123)
        model = Model()
        original = copy.deepcopy(model.model.language_model.layers[0].mlp.gate_proj)
        parameters = attach(model)
        adapted = model.model.language_model.layers[0].mlp.gate_proj
        self.assertEqual(len(parameters), 6)
        x = torch.randn(3, 4, requires_grad=True)
        torch.testing.assert_close(adapted(x), original(x), rtol=0, atol=0)
        with torch.no_grad():
            adapted.lora_B.normal_()
        x2 = x.detach().clone().requires_grad_()
        a = adapted.lora_A.detach().clone().requires_grad_()
        b = adapted.lora_B.detach().clone().requires_grad_()
        expected = original(x2) + (x2 @ a.t()) @ b.t()
        actual = adapted(x)
        torch.testing.assert_close(actual, expected)
        actual.square().sum().backward()
        expected.square().sum().backward()
        for left, right in ((x.grad, x2.grad), (adapted.lora_A.grad, a.grad), (adapted.lora_B.grad, b.grad)):
            torch.testing.assert_close(left, right)
        self.assertFalse(adapted.base.weight.requires_grad)
        self.assertIsNone(adapted.base.weight.grad)
        torch.testing.assert_close(adapted.base.input_quantizer._amax, torch.tensor(2.0))

    def test_failed_validation_does_not_attach(self):
        model = Model()
        mlp = model.model.language_model.layers[0].mlp
        mlp.down_proj.input_quantizer.is_enabled = False
        with self.assertRaises(ValueError):
            attach(model)
        self.assertIsInstance(mlp.gate_proj, QuantLinear)
        self.assertTrue(mlp.gate_proj.weight.requires_grad)


if __name__ == '__main__':
    unittest.main()
