"""CPU checks for layer selection and unconditional warmup cleanup."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import q38model
from warmup_policy import partial_layers


class WarmupPartialTest(unittest.TestCase):
    def test_selection_covers_ordinary_gdn_backward(self):
        kinds = ['linear_attention', 'linear_attention', 'linear_attention', 'full_attention']
        self.assertEqual(partial_layers([0, 1, 2, 3], kinds), [0, 1, 3])
        with self.assertRaises(ValueError):
            partial_layers([0, 3], kinds)

    def test_restore_and_clear_on_success_and_failure(self):
        for fail in (False, True):
            params = [SimpleNamespace(grad='dirty'), SimpleNamespace(grad='dirty')]
            released = []
            wk = SimpleNamespace(order=[0, 1, 2, 3], hw=SimpleNamespace(types=[
                'linear_attention', 'linear_attention', 'linear_attention', 'full_attention']),
                dev=SimpleNamespace(type='cpu'), params=lambda: params, release_host=lambda: released.append(True),
                fwd_finite=False, block_stats={'x': 1}, _loss_scale=2)
            def run(worker, T, strict):
                self.assertEqual(worker.order, [0, 1, 3])
                self.assertTrue(strict)
                worker.head_aux = {'temporary': True}
                if fail:
                    raise RuntimeError('failure')
            with mock.patch.object(q38model, 'warmup', run):
                if fail:
                    with self.assertRaises(RuntimeError):
                        q38model.warmup_partial(wk)
                else:
                    q38model.warmup_partial(wk)
            self.assertEqual(wk.order, [0, 1, 2, 3])
            self.assertEqual(released, [True])
            self.assertTrue(wk.fwd_finite)
            self.assertEqual(wk.block_stats, {})
            self.assertEqual(wk._loss_scale, 1.0)
            self.assertFalse(hasattr(wk, 'head_aux'))
            self.assertTrue(all(p.grad is None for p in params))


if __name__ == '__main__':
    unittest.main()
