"""Run inside the quantization image: python3 quantization/test_weight_store.py."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from accelerate.utils.offload import OffloadedWeightsLoader, PrefixedDataset
from safetensors.torch import save_file
from weight_store import DiskWeightOverlay, install_disk_weight_writeback


class WeightStoreTest(unittest.TestCase):
    def test_disk_cpu_buffer_and_repeated_updates(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.safetensors"
            initial = torch.arange(64, dtype=torch.float16).reshape(8, 8)
            save_file({"block.weight": initial}, str(source))
            source_bytes = source.read_bytes()
            loader = OffloadedWeightsLoader(state_dict={"block.bias": torch.zeros(8)}, index={
                "block.weight": {"safetensors_file": str(source), "weight_name": "block.weight"}})
            hook = SimpleNamespace(weights_map=PrefixedDataset(loader, "block."), offload_buffers=True)
            module = torch.nn.Linear(8, 8, dtype=torch.float16)
            module.register_buffer("scale", torch.tensor(0.125))
            overlay = DiskWeightOverlay(root / "overlay")
            for step in range(20):
                with torch.no_grad():
                    module.weight.copy_(initial + step)
                    module.bias.fill_(step)
                overlay.writeback(module, hook)
                torch.testing.assert_close(loader["block.weight"], module.weight)
                self.assertEqual(loader["block.weight"].dtype, torch.float16)
                torch.testing.assert_close(loader["block.scale"], module.scale)
                self.assertNotIn("block.weight", loader.state_dict)
                self.assertNotIn("block.scale", loader.state_dict)
                self.assertEqual(set(loader.state_dict), {"block.bias"})
                self.assertEqual(loader["block.bias"].dtype, torch.float32)
            self.assertEqual(source.read_bytes(), source_bytes)
            self.assertEqual(len(list((root / "overlay").glob("*.safetensors"))), 2)
            self.assertIn("block.scale", list(loader))
            # A fresh loader can consume the terminal overlay index unchanged.
            restored = OffloadedWeightsLoader(index=dict(loader.index))
            torch.testing.assert_close(restored["block.weight"], module.weight)

    def test_guard_and_lifetime(self):
        import modelopt.torch.quantization.plugins.accelerate as integration
        original = integration._writeback_params_to_weights_map
        with TemporaryDirectory() as directory:
            with install_disk_weight_writeback(directory) as overlay:
                self.assertEqual(integration._writeback_params_to_weights_map, overlay.writeback)
            self.assertIs(integration._writeback_params_to_weights_map, original)
            self.assertTrue((Path(directory) / "owner.json").exists())


if __name__ == "__main__":
    unittest.main()
