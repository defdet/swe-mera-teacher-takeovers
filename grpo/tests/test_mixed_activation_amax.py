"""Check both packed activation paths against two exact step-121 calibration maxima."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mixed_primitives as mixed


class CalibratedActivationTest(unittest.TestCase):
    def test_exported_scales_recover_terminal_amax(self):
        cases = [
            # Layer 0 in_proj_qkv, then lm_head.
            ('fp8', 0.1120954304933548, 448, 50.21875),
            ('nvfp4', 0.0226236991584301, 2688, 60.8125),
        ]
        x = torch.ones(1, 16)
        for algorithm, exported, factor, expected in cases:
            with self.subTest(algorithm=algorithm):
                scale = torch.tensor(exported, dtype=torch.float32)
                self.assertNotEqual((scale * factor).item(), expected)
                with patch.object(mixed, '_modelopt_functions') as kernels:
                    fp8, fp4 = kernels.return_value = (unittest.mock.Mock(), unittest.mock.Mock())
                    mixed.activation_qdq(x, scale, algorithm)
                    if algorithm == 'fp8':
                        actual = fp8.call_args.args[1]
                        linear = mixed.MixedLinear(torch.ones(1, 16).to(torch.float8_e4m3fn),
                                                   torch.ones(1), scale, algorithm)
                    else:
                        actual = fp4.call_args.args[2]
                        linear = mixed.MixedLinear(torch.zeros(1, 8, dtype=torch.uint8),
                                                   torch.ones(1, 1).to(torch.float8_e4m3fn),
                                                   scale, algorithm, global_scale=torch.ones(1))
                for maximum in (actual, linear.amax):
                    self.assertEqual(maximum.dtype, torch.float32)
                    self.assertEqual(maximum.item(), expected)


if __name__ == '__main__':
    unittest.main()
