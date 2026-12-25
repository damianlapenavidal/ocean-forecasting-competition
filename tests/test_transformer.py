import unittest
import torch
from src.model import build_model
from src.train import expand_grid


class TransformerTests(unittest.TestCase):
    def test_depth_sweep_and_checkpoint(self):
        config = {"model": {"type": "transformer"}, "grid_search": {"num_layers": [1, 3]}}
        x = torch.randn(2, 14, 12, 14)
        for depth, (_, trial) in zip([1, 3], expand_grid(config), strict=True):
            model = build_model("transformer", num_layers=trial["model"]["num_layers"]).eval()
            self.assertEqual(len(model.encoder.layers), depth)
            clone = build_model("transformer", num_layers=depth).eval()
            clone.load_state_dict(model.state_dict())
            with torch.no_grad():
                self.assertEqual(model(x).shape, (2, 3, 12, 14))
                torch.testing.assert_close(clone(x), model(x))
